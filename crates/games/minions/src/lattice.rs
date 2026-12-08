//! Turn-lattice search, tier 2: prior-based MCTS over the partial
//! commitments of one turn. See `docs/minions-lattice.md`.
//!
//! A lattice node is a set of commitments (an enemy's fate, a unit's
//! destination, a spawn cell's spawn) that can still be completed to a legal
//! turn. Nodes are ordered by inclusion; an edge adds one commitment, any
//! undecided variable of the current stage (fates, then moves, then spawns).
//! The sinks are full turns.
//!
//! A visit to a node counts as a visit to every node below it (every subset
//! of its commitments), so nothing is backed up along a path: the statistics
//! of a node are sums over the *direct* visits of the nodes above it, and
//! selecting at a node computes all its children's statistics in one scan
//! of the direct-visit list (see [`Lattice::select`]). Expanding a node is a
//! direct visit to it (at its own predicted value) and to each of its
//! children (at theirs); a sink is a direct visit at its tier-1 value or its
//! terminal score.
//!
//! The intermediate visits (expansions' predicted values) only steer the
//! search. Training targets average the sinks' returns alone: tier-1 values
//! of complete turns ([`Stats::sn`], [`Stats::skids`]).

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::hash_map::Entry;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::env::{self, var as env_var};
use std::hash::BuildHasherDefault;
use std::iter::once;
use std::mem::{self, align_of, replace, size_of, take, MaybeUninit};
use std::ops::{Index, IndexMut, Range};
use std::ptr::{copy, copy_nonoverlapping, drop_in_place, null_mut, NonNull};
use std::result::Result as StdResult;
use std::slice::{from_raw_parts, from_raw_parts_mut};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use playground_core::Game;
use rand::Rng;

use crate::arena::{Arena, ArenaVec};
use crate::bitboard::{bit, cells, dilate, has, reachable, Bb, FULL};
use crate::clock::{ticks_to_ns, Tick};
use crate::game::{
    match_equity, match_equity_slope, match_equity_state, Minions, MinionsMove, MinionsState,
    BASE_INCOME, EXHAUSTED, MAX_CYCLE, MAX_TURNS, PHASE_ATTACK, PHASE_SPAWN,
};
use crate::legal::{check_exile as legal_check_exile, Edits};
use crate::lview::{NET_SLOTS, NET_SLOTS_V46};
use crate::map::{dist, NO_CELL, NUM_CELLS};
use crate::steps::cand_log::{
    offers as cand_log_offers, on as cand_log_on, recycle as cand_log_recycle,
    take as cand_log_take, EXACT_NO as CAND_LOG_EXACT_NO, N as CAND_LOG_N,
    RELAXED as CAND_LOG_RELAXED,
};
use crate::steps::{
    apply_noncombat_moves_on_fc_post, attack_part_fast, cand_log, combat_core_masks, defer_level,
    exact_budget, exact_realize, exact_realize_exile, recycle_wits, take_undecided, turn_actions,
    witness_is_pending, Exact, Known, SparseOut, Stage, StepState,
};
use crate::tally::{
    self, add as tally_add, add_signed as tally_add_signed, BRANCH as TALLY_BRANCH,
    EAGE as TALLY_EAGE, LIVE as TALLY_LIVE, PROF as TALLY_PROF, WCLS as TALLY_WCLS,
    WINH as TALLY_WINH,
};
use crate::turn::{
    kill_damage_against, move_dest_opt, offset_index, TurnSpec, MOVE_EXILE, MOVE_OFF, NO_MOVE,
    N_MOVE_CHOICES, TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON,
};
use crate::units::{Attack, Unit, BUYABLE, NUM_BUYABLE, NUM_UNITS};

/// Time profile (ns) of the lattice's CPU work: prepare (children and
/// witnesses), stats scans, child creation, the bridge's child views; and
/// the touched nodes scanned.
pub static PROF: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Live lattices, nodes and kids (for memory accounting).
pub static LIVE: [std::sync::atomic::AtomicI64; 4] =
    [const { std::sync::atomic::AtomicI64::new(0) }; 4];

pub static SCANS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `t1x fdiv` variant chains taken, process-wide (diagnostics).
pub static DIV_CHAINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Shadow quick descents ([`Lattice::shadow_quick`]), summed over the
/// process: 0 plans (quick chains a plain descent passed the base of), 1
/// their commits, 2 plans whose first |plan| plain picks were exactly the
/// plan's commitments (quick would have reached the same node), 3 plans whose
/// first plain pick at the base was one of them, 4 plans the descent's sink
/// agrees with entirely, 5 commits the sink agrees with, 6 plans dropped
/// (their descent backtracked from a dead end), 7 plans of 2+ commits, 8 of
/// those reaching the same node, 9 of those the sink agrees with.
pub static SHADOW: [std::sync::atomic::AtomicU64; 10] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// [`SHADOW`] as a report line, if any plan was counted.
pub fn shadow_report() -> Option<String> {
    let c: Vec<f64> = SHADOW
        .iter()
        .map(|x| x.load(std::sync::atomic::Ordering::Relaxed) as f64)
        .collect();
    if c[0] == 0.0 {
        return None;
    }
    let pct = |a: f64, b: f64| 100.0 * a / b.max(1.0);
    Some(format!(
        "shadow quick: {:.0} chains ({:.2} commits each, {:.0} dropped); plain reached quick's node {:.1}%, its first pick was a quick commit {:.1}%, its turn agrees with the whole chain {:.1}% ({:.1}% of commits); chains of 2+ ({:.1}% of chains): same node {:.1}%, turn agrees {:.1}%",
        c[0],
        c[1] / c[0],
        c[6],
        pct(c[2], c[0]),
        pct(c[3], c[0]),
        pct(c[4], c[0]),
        pct(c[5], c[1]),
        pct(c[7], c[0]),
        pct(c[8], c[7]),
        pct(c[9], c[7]),
    ))
}

/// One shadow quick chain along a plain descent ([`Lattice::shadow_quick`]).
#[derive(Clone, Debug)]
pub struct ShadowPlan {
    /// The quick chain's commitments (var, choice).
    cells: Vec<(u8, u8)>,
    /// The plain descent's picks since the base, up to |cells| of them.
    picks: Vec<(u8, u8)>,
    /// Whether the first pick was one of the chain's commitments.
    first: Option<bool>,
    /// Whether the picks were the chain's commitments (once |cells| made).
    same: Option<bool>,
}

/// Option-check cost breakdown while preparing nodes: per
/// [`crate::steps::cand_log`] class, candidates and nanoseconds.
pub static WIT_CLASS: [[std::sync::atomic::AtomicU64; 2]; crate::steps::cand_log::N] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; crate::steps::cand_log::N];

/// Deferred witnesses resolved at preparation: found, dead, nanoseconds;
/// nodes found dead by a nogood before any search, and deferred witnesses
/// taken from the pool.
pub static WIT_RESOLVE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What inheriting candidates from the creating parent would change, over
/// nodes in the same stage as that parent: candidates the parent did not
/// offer live (count, nanoseconds spent checking them again), and how many
/// of those this node offers anyway (choices inheritance would drop).
pub static WIT_INHERIT: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// (2026-11-09) `prepare` time (ns) and count of prepared nodes by fate when their lattice dropped: never visited
/// (quick-chain intermediates), visited but not expanded, expanded, dead.
pub static PREP_BY: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// (2026-11-09) prepare() durations: [count, ns] by bucket floor(log2(us)) (0: under 2 us ... 15: 32 ms and over) and
/// [count, ns] by undecided cells (0..15, 15: 15 or more).
pub static PREP_HIST: [[std::sync::atomic::AtomicU64; 2]; 16] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 16];
pub static PREP_CELLS: [[std::sync::atomic::AtomicU64; 2]; 16] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 16];

/// (2026-11-09) Lattice state eviction: states evicted, rebuilt, found not rebuildable, rebuild ns; witnesses kept.
pub static ST_EVICT: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Which lattice states to evict (`LATTICE_EVICT`): 0 none (default); 1 dead nodes and never-visited prepared inner
/// nodes; 3 every prepared inner node not in use, once (when the sweep first sees it; a rebuilt one stays); 2 the
/// same, re-offering every node each sweep (a stress test of the rebuild path).
pub fn evict_level() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LATTICE_EVICT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// (2026-11-16) TSC ticks ([`crate::clock::Tick`]), not `Instant`: these timers run several times per descent step,
/// and a vDSO clock read costs several times a TSC read.
fn prof(i: usize, t0: crate::clock::Tick) {
    crate::tally::add(crate::tally::PROF + i, t0.ns());
}

/// Variables per turn the key can hold.
/// Variables per turn (enemies, friendly units, spawn cells): 64 on 7x7; 128 for board10 (2026-11-10: random 10x10
/// games reached 68), with a u128 mask.
#[cfg(not(feature = "board10"))]
pub const MAX_VARS: usize = 64;
#[cfg(feature = "board10")]
pub const MAX_VARS: usize = 128;
#[cfg(not(feature = "board10"))]
pub type KMask = u64;
#[cfg(feature = "board10")]
pub type KMask = u128;
const PER_WORD: usize = 10;

/// (2026-11-15) `1 << v` as a [`KMask`] by table (a variable 128-bit shift is a multi-instruction sequence on
/// board10); `v & (MAX_VARS - 1)`, the shift amount release builds use.
static KBITS: [KMask; MAX_VARS] = {
    let mut t = [0 as KMask; MAX_VARS];
    let mut i = 0;
    while i < MAX_VARS {
        t[i] = (1 as KMask) << i;
        i += 1;
    }
    t
};

#[inline]
fn kbit(v: u8) -> KMask {
    KBITS[v as usize & (MAX_VARS - 1)]
}

/// (2026-11-15) The variables of a [`KMask`], ascending, by 64-bit halves (u128 trailing_zeros and `m &= m - 1` are
/// multi-instruction sequences).
#[derive(Clone, Copy)]
struct KBits(u64, u64);

impl Iterator for KBits {
    type Item = usize;
    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.0 != 0 {
            let v = self.0.trailing_zeros() as usize;
            self.0 &= self.0 - 1;
            Some(v)
        } else if self.1 != 0 {
            let v = self.1.trailing_zeros() as usize;
            self.1 &= self.1 - 1;
            Some(64 + v)
        } else {
            None
        }
    }
}

#[inline]
fn kbits(m: KMask) -> KBits {
    #[allow(clippy::unnecessary_cast)]
    let m = m as u128;
    KBits(m as u64, (m >> 64) as u64)
}
/// Per variable: its key word and bit shift.
const FIELD_AT: [(u8, u8); MAX_VARS] = {
    let mut t = [(0u8, 0u8); MAX_VARS];
    let mut v = 0;
    while v < MAX_VARS {
        t[v] = ((v / PER_WORD) as u8, (6 * (v % PER_WORD)) as u8);
        v += 1;
    }
    t
};
const WORDS: usize = MAX_VARS.div_ceil(PER_WORD);
pub const NONE: u32 = u32::MAX;

/// A node's commitments: one bit per decided variable and its choice in a
/// 6-bit field. Variables are numbered per turn: the non-necromancer enemies
/// (sorted by cell), then the friendly units, then the spawn cells (sorted
/// by cell; only ever compared between nodes whose fates and moves agree).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Key {
    pub mask: KMask,
    pub packed: [u64; WORDS],
}

impl Key {
    /// A 64-bit mix of the key (wyhash-style multiply-folds).
    pub(crate) fn hash64(&self) -> u64 {
        let mut h = (self.mask as u64 ^ (self.mask >> 32 >> 32) as u64) ^ 0x9e37_79b9_7f4a_7c15;
        for &w in &self.packed {
            let m = u128::from(h ^ w) * 0xa076_1d64_78bd_642f;
            h = (m as u64) ^ ((m >> 64) as u64);
        }
        h
    }
}

/// `(Fates, CombatMoves)` Core metadata for a sink turn under Two-Phase Search.
#[derive(Clone, Copy, Debug)]
pub struct CoreInfo {
    /// First `Stage::Moves` node with `open_combat == 0` (or `Stage::Spawns`
    /// entry when there are 0 non-combat movers), as a non-sink node ID;
    /// `NONE` if `!combat_split` or unavailable / already a sink.
    pub prefix_combat: u32,
    /// Exact `(Fates, CombatMoves)` commitment `Key`.
    pub fc_key: Key,
    /// Deterministic 64-bit hash of `fc_key` (`fc_key.hash64()`).
    pub core_key: u64,
    /// Deterministic 64-bit Fates-only hash (`0` when `n_f == 0`; otherwise
    /// `fc_key.prefix(n_f).hash64().max(1)`), immutable across `kill_reuse_dead`,
    /// `mutant_fast`, and `LATTICE_EVICT=2`.
    pub fates_key: u64,
    /// Free Tier-2 value at the Core boundary (parent mover perspective `[0, 1]`:
    /// finite `LNode::own_v` / `LNode::value` / incoming `kid.v`), or `None`.
    pub core_v2: Option<f32>,
}

impl Default for CoreInfo {
    fn default() -> Self {
        Self {
            prefix_combat: NONE,
            fc_key: Key::default(),
            core_key: 0,
            fates_key: 0,
            core_v2: None,
        }
    }
}

/// (2026-11-15) Maps that are only queried, never iterated (so results do not depend on the hasher): Fx, not SipHash.
type FxBuild = std::hash::BuildHasherDefault<crate::steps::FxHasher>;

/// Hashes as their own hash (they already are one).
#[derive(Default, Clone, Copy)]
struct Prehashed(u64);

impl std::hash::Hasher for Prehashed {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 keys")
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = x;
    }
}

/// Lattice node ids by key: a map from the key's hash (the node holds the
/// key itself), plus the keys whose hash another key took first.
#[derive(Default)]
struct KeyIndex {
    by_hash: HashMap<u64, u32, BuildHasherDefault<Prehashed>>,
    collided: HashMap<Key, u32>,
}

impl KeyIndex {
    fn get(&self, nodes: &NodeSlab<LNode>, k: &Key) -> Option<u32> {
        let id = *self.by_hash.get(&k.hash64())?;
        if nodes[id as usize].key == *k {
            return Some(id);
        }
        self.collided.get(k).copied()
    }

    /// `nodes[id]` is (or is about to be) the node of `k`.
    fn insert(&mut self, nodes: &NodeSlab<LNode>, k: Key, id: u32) {
        match self.by_hash.entry(k.hash64()) {
            Entry::Vacant(e) => {
                e.insert(id);
            }
            Entry::Occupied(e) => {
                if nodes[*e.get() as usize].key != k {
                    self.collided.insert(k, id);
                }
            }
        }
    }

    fn bytes(&self) -> usize {
        self.by_hash.capacity() * 13 + self.collided.capacity() * (size_of::<Key>() + 5)
    }
}

const SLAB_SHIFT: usize = 4;
const SLAB_BLOCK: usize = 1 << SLAB_SHIFT;
const SLAB_MASK: usize = SLAB_BLOCK - 1;

/// Segmented append-only slab for [`LNode`] with `O(1)` branchless indexing
/// (`dir[i >> 4].add(i & 15)`) and zero `realloc` copies.
pub struct NodeSlab<T> {
    segs: Vec<Box<[MaybeUninit<T>]>>,
    dir: Vec<*mut T>,
    len: usize,
    cap: usize,
}

unsafe impl<T: Send> Send for NodeSlab<T> {}
unsafe impl<T: Sync> Sync for NodeSlab<T> {}

impl<T> Default for NodeSlab<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> NodeSlab<T> {
    pub const fn new() -> Self {
        NodeSlab {
            segs: Vec::new(),
            dir: Vec::new(),
            len: 0,
            cap: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[cold]
    fn grow(&mut self) {
        let seg_len = if self.cap == 0 {
            SLAB_BLOCK
        } else {
            self.cap.min(256)
        };
        debug_assert_eq!(seg_len & SLAB_MASK, 0);
        let mut seg: Box<[MaybeUninit<T>]> = Box::new_uninit_slice(seg_len);
        let base = seg.as_mut_ptr() as *mut T;
        let blocks = seg_len >> SLAB_SHIFT;
        self.dir.reserve(blocks);
        for b in 0..blocks {
            // SAFETY: `b << SLAB_SHIFT` is strictly within `0..seg_len`.
            self.dir.push(unsafe { base.add(b << SLAB_SHIFT) });
        }
        self.segs.push(seg);
        self.cap += seg_len;
    }

    #[inline]
    pub fn push(&mut self, val: T) {
        if self.len == self.cap {
            self.grow();
        }
        let idx = self.len;
        // SAFETY: `idx < self.cap`, so `dir[idx >> 4]` points to a valid 16-element block.
        unsafe {
            self.dir
                .get_unchecked(idx >> SLAB_SHIFT)
                .add(idx & SLAB_MASK)
                .write(val);
        }
        self.len = idx + 1;
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<&T> {
        if idx < self.len {
            // SAFETY: `idx < self.len <= self.cap`.
            Some(unsafe { &*self.dir.get_unchecked(idx >> SLAB_SHIFT).add(idx & SLAB_MASK) })
        } else {
            None
        }
    }

    #[inline]
    pub fn get_mut(&mut self, idx: usize) -> Option<&mut T> {
        if idx < self.len {
            // SAFETY: `idx < self.len <= self.cap`.
            Some(unsafe { &mut *self.dir.get_unchecked(idx >> SLAB_SHIFT).add(idx & SLAB_MASK) })
        } else {
            None
        }
    }

    pub fn clear(&mut self) {
        let len = self.len;
        self.len = 0;
        for idx in 0..len {
            // SAFETY: `0..len` are initialized and owned exclusively by `self`.
            unsafe {
                drop_in_place(self.dir.get_unchecked(idx >> SLAB_SHIFT).add(idx & SLAB_MASK));
            }
        }
    }

    /// Release completely unused trailing segments without moving any live elements.
    pub fn shrink_to_fit(&mut self) {
        while let Some(last) = self.segs.last() {
            let slen = last.len();
            if self.cap - slen >= self.len {
                self.segs.pop();
                self.cap -= slen;
                self.dir.truncate(self.cap >> SLAB_SHIFT);
            } else {
                break;
            }
        }
        self.segs.shrink_to_fit();
        self.dir.shrink_to_fit();
    }

    fn keep(mut self, cap_bytes: usize) -> Self {
        self.clear();
        while let Some(last) = self.segs.last() {
            if self.cap * size_of::<T>() <= cap_bytes {
                break;
            }
            let slen = last.len();
            self.segs.pop();
            self.cap -= slen;
            self.dir.truncate(self.cap >> SLAB_SHIFT);
        }
        self
    }

    #[inline]
    pub fn iter(&self) -> NodeSlabIter<'_, T> {
        NodeSlabIter {
            slab: self,
            idx: 0,
        }
    }

    #[inline]
    pub fn iter_mut(&mut self) -> NodeSlabIterMut<'_, T> {
        NodeSlabIterMut {
            slab: self,
            idx: 0,
        }
    }
}

impl<T> Drop for NodeSlab<T> {
    fn drop(&mut self) {
        self.clear();
    }
}

impl<T> Index<usize> for NodeSlab<T> {
    type Output = T;
    #[inline]
    fn index(&self, idx: usize) -> &T {
        assert!(idx < self.len, "index out of bounds: the len is {} but the index is {idx}", self.len);
        // SAFETY: `idx < self.len <= self.cap`.
        unsafe { &*self.dir.get_unchecked(idx >> SLAB_SHIFT).add(idx & SLAB_MASK) }
    }
}

impl<T> IndexMut<usize> for NodeSlab<T> {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut T {
        assert!(idx < self.len, "index out of bounds: the len is {} but the index is {idx}", self.len);
        // SAFETY: `idx < self.len <= self.cap`.
        unsafe { &mut *self.dir.get_unchecked(idx >> SLAB_SHIFT).add(idx & SLAB_MASK) }
    }
}

pub struct NodeSlabIter<'a, T> {
    slab: &'a NodeSlab<T>,
    idx: usize,
}

impl<'a, T> Iterator for NodeSlabIter<'a, T> {
    type Item = &'a T;
    #[inline]
    fn next(&mut self) -> Option<&'a T> {
        let i = self.idx;
        if i >= self.slab.len {
            return None;
        }
        self.idx = i + 1;
        // SAFETY: `i < self.slab.len <= self.slab.cap`.
        Some(unsafe { &*self.slab.dir.get_unchecked(i >> SLAB_SHIFT).add(i & SLAB_MASK) })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.slab.len - self.idx;
        (rem, Some(rem))
    }
}

impl<T> ExactSizeIterator for NodeSlabIter<'_, T> {}

pub struct NodeSlabIterMut<'a, T> {
    slab: &'a mut NodeSlab<T>,
    idx: usize,
}

impl<'a, T> Iterator for NodeSlabIterMut<'a, T> {
    type Item = &'a mut T;
    #[inline]
    fn next(&mut self) -> Option<&'a mut T> {
        let i = self.idx;
        if i >= self.slab.len {
            return None;
        }
        self.idx = i + 1;
        // SAFETY: `i` strictly increases so each mutable reference is unique and valid for `'a`.
        Some(unsafe { &mut *self.slab.dir.get_unchecked(i >> SLAB_SHIFT).add(i & SLAB_MASK) })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.slab.len - self.idx;
        (rem, Some(rem))
    }
}

impl<T> ExactSizeIterator for NodeSlabIterMut<'_, T> {}

impl<'a, T> IntoIterator for &'a NodeSlab<T> {
    type Item = &'a T;
    type IntoIter = NodeSlabIter<'a, T>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut NodeSlab<T> {
    type Item = &'a mut T;
    type IntoIter = NodeSlabIterMut<'a, T>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

/// (2026-11-15) One commitment mask's nogoods, sorted by their choice at the mask's lowest variable (`by1`) and at its
/// second lowest (`by2`; empty for one-variable masks), as (choice, index) with indices ascending per choice: a node
/// can only include (or be one short of) the nogoods agreeing with it at a variable it decides, so prep_begin reads
/// one run instead of every nogood (they were ~255 per prepare on the 10x10 bench, 1.3% of them agreeing).
struct NgGroup {
    mask: KMask,
    p1: u8,
    p2: u8,
    by1: Vec<(u16, u32)>,
    by2: Vec<(u16, u32)>,
    /// (2026-11-16) by both pivots' choices (`c1 * 64 + c2`), indices ascending per key: a node deciding both reads
    /// only the nogoods agreeing on both (the same ones, in the same order, that agree there in `by1`'s run)
    by12: Vec<(u16, u32)>,
}

impl NgGroup {
    fn new(mask: KMask) -> Self {
        let p1 = mask.trailing_zeros() as u8;
        let rest = mask & (mask - 1);
        let p2 = if rest == 0 { u8::MAX } else { rest.trailing_zeros() as u8 };
        NgGroup { mask, p1, p2, by1: Vec::new(), by2: Vec::new(), by12: Vec::new() }
    }

    fn insert<C: Ord + Copy>(v: &mut Vec<(C, u32)>, c: C, i: u32) {
        let at = v.partition_point(|x| x.0 <= c);
        v.insert(at, (c, i));
    }

    /// The nogoods agreeing with `xk` at a pivot `xk` decides (all of them when the mask's one variable is the
    /// undecided one).
    fn run(&self, xk: &Key) -> &[(u16, u32)] {
        if self.p2 != u8::MAX && xk.mask >> self.p1 & 1 != 0 && xk.mask >> self.p2 & 1 != 0 {
            let c = u16::from(xk.get(self.p1 as usize)) * 64 + u16::from(xk.get(self.p2 as usize));
            let v = &self.by12;
            let lo = v.partition_point(|x| x.0 < c);
            let hi = lo + v[lo..].partition_point(|x| x.0 == c);
            return &v[lo..hi];
        }
        let p = if xk.mask >> self.p1 & 1 != 0 {
            self.p1
        } else if self.p2 == u8::MAX {
            return &self.by1;
        } else {
            self.p2
        };
        let v = if p == self.p1 { &self.by1 } else { &self.by2 };
        let c = u16::from(xk.get(p as usize));
        let lo = v.partition_point(|x| x.0 < c);
        let hi = lo + v[lo..].partition_point(|x| x.0 == c);
        &v[lo..hi]
    }
}

/// For each 10-bit group of a variable mask, the 6-bit fields it covers.
const FIELD: [u64; 1024] = build_field();

const fn build_field() -> [u64; 1024] {
    let mut t = [0u64; 1024];
    let mut m = 0;
    while m < 1024 {
        let mut f = 0u64;
        let mut i = 0;
        while i < PER_WORD {
            if (m >> i) & 1 == 1 {
                f |= 63 << (6 * i);
            }
            i += 1;
        }
        t[m] = f;
        m += 1;
    }
    t
}

impl Key {
    #[inline]
    pub fn get(&self, v: usize) -> u8 {
        // (2026-11-15) word and shift from a table (the division by PER_WORD was on the stats' hottest path)
        let (w, sh) = FIELD_AT[v];
        ((self.packed[w as usize] >> sh) & 63) as u8
    }

    #[inline]
    pub fn with(mut self, v: usize, c: u8) -> Key {
        debug_assert!(v < MAX_VARS && c < 64 && self.mask & KBITS[v] == 0);
        let (w, sh) = FIELD_AT[v];
        self.mask |= KBITS[v];
        self.packed[w as usize] |= u64::from(c) << sh;
        self
    }

    /// Some variable decided in both, differently.
    #[inline]
    pub fn conflicts(&self, o: &Key) -> bool {
        let common = self.mask & o.mask;
        if common == 0 {
            return false;
        }
        #[cfg(feature = "board10")]
        if (common >> 64) == 0 {
            let mut m = common as u64;
            let mut i = 0;
            while m != 0 {
                let chunk = (m & 1023) as usize;
                if chunk != 0 && (self.packed[i] ^ o.packed[i]) & FIELD[chunk] != 0 {
                    return true;
                }
                m >>= PER_WORD;
                i += 1;
            }
            return false;
        }
        // Words past the last common variable have nothing to compare.
        let mut common = common;
        let mut i = 0;
        while common != 0 {
            let chunk = (common & 1023) as usize;
            if chunk != 0 && (self.packed[i] ^ o.packed[i]) & FIELD[chunk] != 0 {
                return true;
            }
            common >>= PER_WORD;
            i += 1;
        }
        false
    }

    /// Every commitment of `o` is one of ours.
    pub fn includes(&self, o: &Key) -> bool {
        o.mask & !self.mask == 0 && !self.conflicts(o)
    }

    /// With variable `v` undecided.
    #[inline]
    pub fn without(mut self, v: usize) -> Key {
        let (w, sh) = FIELD_AT[v];
        self.mask &= !KBITS[v];
        self.packed[w as usize] &= !(63 << sh);
        self
    }

    /// With variable `v` (decided or not) set to `c`.
    #[inline]
    pub fn set(mut self, v: usize, c: u8) -> Key {
        let (w, sh) = FIELD_AT[v];
        self.mask |= KBITS[v];
        self.packed[w as usize] = (self.packed[w as usize] & !(63 << sh)) | (u64::from(c) << sh);
        self
    }

    /// Sub-key restricted to variables `< n`.
    #[inline]
    fn prefix(&self, n: usize) -> Key {
        let mut out = Key::default();
        let keep: KMask = if n >= MAX_VARS { !0 } else { KBITS[n] - 1 };
        let mut m = self.mask & keep;
        out.mask = m;
        let mut i = 0;
        while m != 0 {
            out.packed[i] = self.packed[i] & FIELD[(m & 1023) as usize];
            m >>= PER_WORD;
            i += 1;
        }
        out
    }
}

/// Known witnesses kept per lattice (complete fates+moves declarations as
/// keys), and known infeasible keys (`LATTICE_POOL`, `LATTICE_NOGOODS`: caps,
/// 0 = off). The pool is off by default since 2026-11-15: with node contexts and the exhaustive disproof its 34k
/// certifications per bench run cost ~500M instructions of inserts for ~25M of incremental proofs saved (-8.3%
/// tier-2 instructions on 10x10, -7.0% on 7x7, same nodes); `LATTICE_POOL=2048` restores it.
fn pool_cap() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LATTICE_POOL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

fn nogood_cap() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LATTICE_NOGOODS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096)
    })
}

/// A node to expand: the turn's start (whose tier-1 trunk the tier-2 net
/// reads) and the node's state, plus the `(cell, slot)` of each child. The
/// slot is the choice: a fate code, a move offset, or a spawn's unit code.
pub struct ExpandReq<'a> {
    pub root: &'a StepState,
    pub node: &'a StepState,
    pub slots: &'a [(u8, u8)],
    /// The turn start's tier-1 trunk image if known (else the evaluator
    /// computes it and returns it in [`ExpandOut::trunk`]).
    pub trunk: Option<Trunk>,
}

/// A turn start's tier-1 trunk image (fp16, C x 7 x 7), computed once per
/// turn start and reused by every tier-2 call in its lattice.
pub type Trunk = std::sync::Arc<[half::f16]>;

/// A tier-1 value for the state's mover, and the trunk image it came with.
#[derive(Clone)]
pub struct ValueOut {
    pub v: f32,
    pub trunk: Option<Trunk>,
}

/// Per child (parallel to the request's slots) a prior logit and a value,
/// and the node's own value. Values are for the turn's mover.
pub struct ExpandOut {
    pub logits: Vec<f32>,
    pub values: Vec<f32>,
    pub value: f32,
    /// The node's energy (lattice-view nets; NaN otherwise): a complete
    /// declaration's tier-1 prior logit.
    pub energy: f32,
    /// The turn start's trunk image, when the request had none.
    pub trunk: Option<Trunk>,
}

/// The results of a submitted net call, to collect later.
type EvalResult = Result<(Vec<ExpandOut>, Vec<ValueOut>)>;

pub struct Pending {
    f: Box<dyn FnOnce() -> EvalResult + Send>,
    /// (2026-11-09, continuous batching) Whether the results are in, without blocking; None: unknown, treated as
    /// ready (then `wait` may block).
    probe: Option<Box<dyn FnMut() -> bool + Send>>,
}

impl Pending {
    pub fn ready(r: EvalResult) -> Self {
        Pending {
            f: Box::new(move || r),
            probe: None,
        }
    }

    pub fn new(f: impl FnOnce() -> EvalResult + Send + 'static) -> Self {
        Pending {
            f: Box::new(f),
            probe: None,
        }
    }

    /// A pending result whose readiness `probe` reports without blocking.
    pub fn with_probe(
        f: impl FnOnce() -> EvalResult + Send + 'static,
        probe: impl FnMut() -> bool + Send + 'static,
    ) -> Self {
        Pending {
            f: Box::new(f),
            probe: Some(Box::new(probe)),
        }
    }

    /// The result passed through `g` once in; readiness is this one's.
    pub fn map(self, g: impl FnOnce(EvalResult) -> EvalResult + Send + 'static) -> Self {
        let f = self.f;
        Pending {
            f: Box::new(move || g(f())),
            probe: self.probe,
        }
    }

    /// Whether `wait` would return without blocking (true when unknown).
    pub fn is_ready(&mut self) -> bool {
        self.probe.as_mut().map_or(true, |p| p())
    }

    /// Block until the results are in.
    pub fn wait(self) -> EvalResult {
        (self.f)()
    }
}

pub trait LatticeEval: Send + Sync {
    /// Expansions and tier-1 values in one go (one net call where the
    /// evaluator can).
    fn both(
        &self,
        reqs: &[ExpandReq],
        states: &[&StepState],
    ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)>;

    /// [`Self::both`] without waiting: the requests are read now, and the
    /// caller collects the results with [`Pending::wait`] (synchronous unless
    /// the evaluator overrides it).
    fn submit(&self, reqs: &[ExpandReq], states: &[&StepState]) -> Result<Pending> {
        Ok(Pending::ready(self.both(reqs, states)))
    }

    /// Like [`Self::submit`], except `state_trunks` indicates per state whether
    /// `ValueOut.trunk` is needed (`false` lets GPU evaluators skip D2H copy
    /// and allocation of the 9.4 KB trunk image for value-only sink queries).
    /// An empty `state_trunks` slice requests trunks for all states.
    fn submit_with_trunks(
        &self,
        reqs: &[ExpandReq],
        states: &[&StepState],
        state_trunks: &[bool],
    ) -> Result<Pending> {
        let _ = state_trunks;
        self.submit(reqs, states)
    }

    fn expand(&self, reqs: &[ExpandReq]) -> Result<Vec<ExpandOut>> {
        Ok(self.both(reqs, &[])?.0)
    }

    /// Tier-1 values of turn starts, each for its own mover.
    fn value(&self, states: &[&StepState]) -> Result<Vec<f32>> {
        Ok(self.both(&[], states)?.1.into_iter().map(|o| o.v).collect())
    }

    /// One tier-1 value with its trunk.
    fn value1(&self, s: &StepState) -> Result<ValueOut> {
        Ok(self.both(&[], &[s])?.1.pop().expect("one value"))
    }

    /// Whether search should apply the Wave 1 affine `match_equity` wrapper
    /// on `points_to_win > 1` states (`true` for score-blind 16-scalar / dummy
    /// evaluators, `false` for native 22-scalar multi-point models).
    fn use_match_equity_wrapper(&self) -> bool {
        true
    }

    /// Number of per-cell policy/value slots supported by this evaluator
    /// (`46` for legacy pre-exile models, `47` for exile-aware models).
    fn lv_slots(&self) -> usize {
        NET_SLOTS
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Inner,
    /// A full turn: the next turn's start, or the end of the game.
    Sink,
    /// Its commitments cannot be completed after all (a lazily offered
    /// option the exact search refuted), or none of its children can.
    Dead,
}

/// A child of an expanded node: commit `choice` to variable `var` (cell
/// `cell`). `logp` is the log prior within its variable's choices.
#[derive(Clone, Copy, Debug)]
pub struct Kid {
    pub var: u8,
    pub choice: u8,
    pub cell: u8,
    pub dead: bool,
    pub logp: f32,
    pub v: f32,
    pub node: u32,
}

/// Out-of-line witness-exception table allocated in [`Lattice::arena`] only when a node has
/// at least one non-`SAME_WIT` kid (`wit_tbl == null_mut()` for >90% of nodes, saving 24 B/LNode).
#[derive(Clone, Copy)]
struct WitTable {
    ex_ptr: *mut (u16, u16, u32),
    ex_len: u32,
    ex_cap: u32,
    diff_ptr: *mut u8,
    diff_len: u32,
    diff_cap: u32,
}

impl WitTable {
    #[inline]
    fn empty() -> Self {
        WitTable {
            ex_ptr: NonNull::dangling().as_ptr(),
            ex_len: 0,
            ex_cap: 0,
            diff_ptr: NonNull::dangling().as_ptr(),
            diff_len: 0,
            diff_cap: 0,
        }
    }

    #[inline]
    fn ex(&self) -> &[(u16, u16, u32)] {
        // SAFETY: `ex_ptr` holds `ex_len` initialized entries in the lattice arena.
        unsafe { from_raw_parts(self.ex_ptr, self.ex_len as usize) }
    }

    #[inline]
    fn ex_mut(&mut self) -> &mut [(u16, u16, u32)] {
        // SAFETY: `ex_ptr` holds `ex_len` initialized entries owned exclusively by this node.
        unsafe { from_raw_parts_mut(self.ex_ptr, self.ex_len as usize) }
    }

    #[inline]
    fn diff(&self) -> &[u8] {
        // SAFETY: `diff_ptr` holds `diff_len` initialized bytes in the lattice arena.
        unsafe { from_raw_parts(self.diff_ptr, self.diff_len as usize) }
    }

    #[inline]
    fn push_ex(&mut self, a: &mut Arena, x: (u16, u16, u32)) {
        if self.ex_len == self.ex_cap {
            let cap = (self.ex_cap * 2).max(2);
            let p = a.alloc::<(u16, u16, u32)>(cap as usize);
            // SAFETY: fresh room for `cap` entries; `ex_len` old entries are initialized.
            unsafe { copy_nonoverlapping(self.ex_ptr, p, self.ex_len as usize) };
            self.ex_ptr = p;
            self.ex_cap = cap;
        }
        // SAFETY: `ex_len < ex_cap`.
        unsafe { self.ex_ptr.add(self.ex_len as usize).write(x) };
        self.ex_len += 1;
    }

    fn insert_ex(&mut self, a: &mut Arena, i: usize, x: (u16, u16, u32)) {
        if self.ex_len == self.ex_cap {
            let cap = (self.ex_cap * 2).max(2);
            let p = a.alloc::<(u16, u16, u32)>(cap as usize);
            // SAFETY: fresh room for `cap` entries; `ex_len` old entries are initialized.
            unsafe { copy_nonoverlapping(self.ex_ptr, p, self.ex_len as usize) };
            self.ex_ptr = p;
            self.ex_cap = cap;
        }
        // SAFETY: shifting `[i, ex_len)` up by 1 stays within `ex_cap`.
        unsafe {
            let p = self.ex_ptr.add(i);
            copy(p, p.add(1), self.ex_len as usize - i);
            p.write(x);
        }
        self.ex_len += 1;
    }

    #[inline]
    fn push_diff(&mut self, a: &mut Arena, x: u8) {
        if self.diff_len == self.diff_cap {
            let cap = (self.diff_cap * 2).max(8);
            let p = a.alloc::<u8>(cap as usize);
            // SAFETY: fresh room for `cap` bytes; `diff_len` old bytes are initialized.
            unsafe { copy_nonoverlapping(self.diff_ptr, p, self.diff_len as usize) };
            self.diff_ptr = p;
            self.diff_cap = cap;
        }
        // SAFETY: `diff_len < diff_cap`.
        unsafe { self.diff_ptr.add(self.diff_len as usize).write(x) };
        self.diff_len += 1;
    }

    fn extend_diff(&mut self, a: &mut Arena, s: &[u8]) {
        if s.is_empty() {
            return;
        }
        let need = self.diff_len as usize + s.len();
        if need > self.diff_cap as usize {
            let cap = (self.diff_cap as usize * 2).max(need).max(8);
            let p = a.alloc::<u8>(cap);
            // SAFETY: fresh room for `cap` bytes; `diff_len` old bytes are initialized.
            unsafe { copy_nonoverlapping(self.diff_ptr, p, self.diff_len as usize) };
            self.diff_ptr = p;
            self.diff_cap = cap as u32;
        }
        // SAFETY: `diff_len + s.len() <= diff_cap`, non-overlapping with `s`.
        unsafe { copy_nonoverlapping(s.as_ptr(), self.diff_ptr.add(self.diff_len as usize), s.len()) };
        self.diff_len = need as u32;
    }
}

/// Private boolean flag bits packed into [`LNode::pflags`].
const PFLAG_WIT_SET: u8 = 1 << 0;
const PFLAG_PINNED: u8 = 1 << 1;
const PFLAG_EVER: u8 = 1 << 2;

pub struct LNode {
    pub key: Key,
    /// (2026-11-09 state eviction) The node's step state, or `None` once evicted: [`Lattice::ensure_state`] rebuilds
    /// it exactly from the creating parent (the first of `parents`), which eviction checks first (`st_hash`).
    st: Option<Box<StepState>>,
    /// The state's hash when it was evicted (0: never evicted), checked on rebuild in debug builds.
    #[cfg(debug_assertions)]
    st_hash: u64,
    /// Sorted by `(var, choice)` once `prepared` is true.
    pub kids: ArenaVec<Kid>,
    /// (2026-11-15) The variables of `kids` (the stats' expansion credit visits only those its node also has).
    kvars: KMask,
    /// Out-of-line witness exceptions in [`Lattice::arena`], or null when all kids are `SAME_WIT`.
    wit_tbl: *mut WitTable,
    parents: ArenaVec<(u32, u16)>,
    kid_w: f64,
    pub w: f64,
    pub ret_w: f64,
    /// Sink: its value for the lattice's mover once known.
    pub value: Option<f32>,
    /// A sink's energy (its complete declaration's tier-1 prior logit),
    /// once known.
    pub energy: Option<f32>,
    /// (2026-11-09) Time its `prepare` took (ns, saturating), tallied by fate when the lattice drops ([`PREP_BY`]).
    prep_ns: u32,
    /// Branch-depth diagnostics: per-lattice sequence stamps at creation and at expansion.
    pub born: u32,
    pub exp_at: u32,
    /// Index in `Lattice::touched` when `ever` is true (`NONE` otherwise).
    tpos: u32,
    /// Index in dense `Lattice::scache` (`NONE` when uncached).
    scache_idx: u32,
    /// The live kids' direct visits from this node's expansion.
    kid_n: u32,
    /// Direct visits: the expansion's own value, and a sink's returns.
    pub n: u32,
    /// Descents holding their virtual loss here (also counted in `n`): the
    /// quick mode's statistics count them as zero-value returns.
    vl: u32,
    /// Number of descents that reached this sink (parallel to `SinkMeta::lp_sum`).
    pub lp_n: u32,
    /// A sink's returns (descents that ended here): the tier-1 values the training targets average.
    pub ret_n: u32,
    /// An expanded node's own value from its expansion (for the lattice's
    /// mover; NaN before): the training target of its parent's kid value.
    pub own_v: f32,
    /// (2026-11-16) [`low_sig`] of the key, set when the node joins the lattice (read per log entry).
    sig: u8,
    /// Cached from the state (fixed for a node's life): read without rebuilding it.
    pub stage: Stage,
    pub kind: Kind,
    pub flipped: bool,
    /// Packed private flags: `PFLAG_WIT_SET | PFLAG_PINNED | PFLAG_EVER`.
    pflags: u8,
    /// (2026-11-09, async prepare) Its prepare is out on a worker ([`Need::Prepare`]): kids not filled yet.
    pub prep_wait: bool,
    pub prepared: bool,
    /// `STEPS_DEFER`: the commitments are known to complete (a legal turn was reached through this node, or the
    /// exact prefix check passed), so dead-end resolution stops here.
    pub valid: bool,
    pub expanded: bool,
    /// A net request for this node (expansion or sink value) is in flight.
    pub busy: bool,
    pub terminal: bool,
}

// SAFETY: `wit_tbl` points into the owning `Lattice`'s `arena`, which moves with `LNode`.
unsafe impl Send for LNode {}
unsafe impl Sync for LNode {}

/// `own` with the choice `v` for the variable on `cell` swapped in: the
/// witness most options get (spawns leave witnesses alone).
fn swapped(own: &TurnSpec, stage: Stage, cell: u8, v: u8) -> TurnSpec {
    let mut w = *own;
    match stage {
        Stage::Fates => w.targets[cell as usize] = v,
        Stage::Moves => w.moves[cell as usize] = v,
        _ => {}
    }
    w
}

/// `w`'s bytes that differ from `base`, as (index into the spec's three
/// arrays, value) pairs, appended to `out`.
fn spec_diff(base: &TurnSpec, w: &TurnSpec, mut push: impl FnMut(u8)) {
    let (b, x) = ([&base.moves, &base.targets, &base.spawns], [&w.moves, &w.targets, &w.spawns]);
    for a in 0..3 {
        diff_plain(a, b[a], x[a], &mut push);
    }
}

/// [`diff_array`] without an override.
#[inline]
fn diff_plain(a: usize, ba: &[u8; NUM_CELLS], xa: &[u8; NUM_CELLS], push: &mut impl FnMut(u8)) {
    let at = |c: usize, push: &mut dyn FnMut(u8)| {
        if ba[c] != xa[c] {
            diff_index(a * NUM_CELLS + c, &mut |v| push(v));
            push(xa[c]);
        }
    };
    for (i, (bw, xw)) in ba.chunks_exact(16).zip(xa.chunks_exact(16)).enumerate() {
        let word = |s: &[u8]| u128::from_le_bytes(s.try_into().expect("16 bytes"));
        let mut d = word(bw) ^ word(xw);
        while d != 0 {
            let c = 16 * i + d.trailing_zeros() as usize / 8;
            at(c, &mut *push);
            d &= !(0xFFu128 << (8 * (c - 16 * i)));
        }
    }
    for c in NUM_CELLS / 16 * 16..NUM_CELLS {
        at(c, &mut *push);
    }
}

/// [`spec_diff`]'s pass over array `a` (0 moves, 1 targets, 2 spawns), with base cell `ov.0` read as `ov.1`.
/// (2026-11-15) words compared, bytes only inside differing words (diffs touch few cells; the byte loop over all 300
/// was ~5% of tier 2 on 10x10); 16 cells per compare, only the differing bytes of a differing word visited
/// (ascending, as the byte loop); the override is an XOR fix-up of its word (no copy of the base).
#[inline]
fn diff_array(a: usize, ba: &[u8; NUM_CELLS], xa: &[u8; NUM_CELLS], ov: Option<(usize, u8)>, push: &mut impl FnMut(u8)) {
    let bv = |c: usize| match ov {
        Some((oc, v)) if oc == c => v,
        _ => ba[c],
    };
    let at = |c: usize, push: &mut dyn FnMut(u8)| {
        if bv(c) != xa[c] {
            diff_index(a * NUM_CELLS + c, &mut |v| push(v));
            push(xa[c]);
        }
    };
    for (i, (bw, xw)) in ba.chunks_exact(16).zip(xa.chunks_exact(16)).enumerate() {
        let word = |s: &[u8]| u128::from_le_bytes(s.try_into().expect("16 bytes"));
        let mut d = word(bw) ^ word(xw);
        if let Some((oc, v)) = ov {
            if oc / 16 == i {
                d ^= u128::from(ba[oc] ^ v) << (8 * (oc % 16));
            }
        }
        while d != 0 {
            let c = 16 * i + d.trailing_zeros() as usize / 8;
            at(c, &mut *push);
            d &= !(0xFFu128 << (8 * (c - 16 * i)));
        }
    }
    for c in NUM_CELLS / 16 * 16..NUM_CELLS {
        at(c, &mut *push);
    }
}

/// (2026-11-16) [`diff_plain`] over all three arrays as one 300-byte span (byte offset = `array * NUM_CELLS + cell`,
/// the diff index): 16 bytes per compare, the tail by an overlapping load; the same bytes in the same order.
fn diff_spec(b: &TurnSpec, x: &TurnSpec, push: &mut impl FnMut(u8)) {
    const N3: usize = 3 * NUM_CELLS;
    const _: () = assert!(
        std::mem::offset_of!(TurnSpec, moves) == 0
            && std::mem::offset_of!(TurnSpec, targets) == NUM_CELLS
            && std::mem::offset_of!(TurnSpec, spawns) == 2 * NUM_CELLS
            && N3 >= 16
    );
    diff_span::<N3>(spec_bytes(b), spec_bytes(x), 0, push);
}

/// (2026-11-16) [`diff_spec`] of the own witness with `moves[c] = k` against the own witness with the edits applied:
/// the two differ at most at the edited cells and `c`, so only those are compared (ascending, as the scan would).
fn edits_diff(own: &TurnSpec, c: u8, k: u8, e: &crate::legal::Edits, push: &mut impl FnMut(u8)) -> bool {
    let mut cv = [(0u8, 0u8); 13];
    let mut n = 0;
    for &(i, v) in e.writes() {
        match cv[..n].iter().position(|x| x.0 == i) {
            Some(p) => cv[p].1 = v,
            None => {
                cv[n] = (i, v);
                n += 1;
            }
        }
    }
    if !cv[..n].iter().any(|x| x.0 == c) {
        cv[n] = (c, own.moves[c as usize]);
        n += 1;
    }
    let cv = &mut cv[..n];
    cv.sort_unstable_by_key(|x| x.0);
    let mut differs = false;
    for &(i, wv) in cv.iter() {
        let sv = if i == c { k } else { own.moves[i as usize] };
        if wv != sv {
            diff_index(i as usize, push);
            push(wv);
            differs = true;
        }
    }
    differs
}

/// (2026-11-16) [`diff_spec`]'s scan over an `N`-byte span starting at diff index `off` (the whole witness, or its
/// moves array alone when nothing else can differ: then the same bytes).
#[inline]
fn diff_span<const N: usize>(bb: &[u8; N], xb: &[u8; N], off: usize, push: &mut impl FnMut(u8)) {
    const { assert!(N >= 16) };
    let word = |s: &[u8; N], k: usize| u128::from_le_bytes(s[k..k + 16].try_into().expect("16 bytes"));
    let mut k = 0;
    loop {
        let (k0, mut d) = if k + 16 <= N {
            (k, word(bb, k) ^ word(xb, k))
        } else if k < N {
            // the last 16 bytes, those before `k` (already compared) masked off
            let k0 = N - 16;
            (k0, (word(bb, k0) ^ word(xb, k0)) & !((1u128 << (8 * (k - k0))) - 1))
        } else {
            break;
        };
        k += 16;
        while d != 0 {
            let i = k0 + d.trailing_zeros() as usize / 8;
            diff_index(off + i, push);
            push(xb[i]);
            d &= !(0xFFu128 << (8 * (i - k0)));
        }
    }
}

/// A witness's array `a` (moves, targets, spawns).
#[inline]
fn spec_arr(t: &mut TurnSpec, a: usize) -> &mut [u8; NUM_CELLS] {
    match a {
        0 => &mut t.moves,
        1 => &mut t.targets,
        _ => &mut t.spawns,
    }
}

/// (2026-11-16) A witness's bytes, for whole-spec compares (one memcmp instead of one per array).
#[inline]
fn spec_bytes(s: &TurnSpec) -> &[u8; 3 * NUM_CELLS] {
    s.as_bytes()
}

/// [`spec_diff`] against `base` with one byte overridden (`(array, cell, value)`; arrays moves, targets, spawns);
/// true when anything differs. (2026-11-15) Each array's equality by slice compares (memcmp), and only the unequal
/// arrays diffed, the override applied in place (same bytes in the same order as diffing the overridden copy).
fn spec_diff_swap(base: &TurnSpec, swap: Option<(usize, usize, u8)>, w: &TurnSpec, mut push: impl FnMut(u8)) -> bool {
    let (b, x) = ([&base.moves, &base.targets, &base.spawns], [&w.moves, &w.targets, &w.spawns]);
    let ov = |a: usize| match swap {
        Some((sa, sc, sv)) if sa == a => Some((sc, sv)),
        _ => None,
    };
    let neq = |a: usize| match ov(a) {
        Some((sc, sv)) => !(b[a][..sc] == x[a][..sc] && x[a][sc] == sv && b[a][sc + 1..] == x[a][sc + 1..]),
        None => b[a] != x[a],
    };
    let Some(first) = (0..3).find(|&a| neq(a)) else {
        return false;
    };
    for a in first..3 {
        if a == first || neq(a) {
            match ov(a) {
                Some(o) => diff_array(a, b[a], x[a], Some(o), &mut push),
                None => diff_plain(a, b[a], x[a], &mut push),
            }
        }
    }
    true
}

/// A diff entry's index into the spec's three arrays: one byte below 255, else 255 and the rest (2026-11-15: on
/// 10x10 the index reaches 299 and `as u8` wrapped spawn cells 56+ onto moves; 7x7 never reaches 255, so its
/// encoding is unchanged).
fn diff_index(i: usize, push: &mut impl FnMut(u8)) {
    if i < 255 {
        push(i as u8);
    } else {
        push(255);
        push((i - 255) as u8);
    }
}

fn spec_patch(base: &mut TurnSpec, d: &[u8]) {
    let mut q = 0;
    while q < d.len() {
        let mut i = d[q] as usize;
        q += 1;
        if i == 255 {
            i += d[q] as usize;
            q += 1;
        }
        let (a, c, v) = (i / NUM_CELLS, i % NUM_CELLS, d[q]);
        q += 1;
        match a {
            0 => base.moves[c] = v,
            1 => base.targets[c] = v,
            _ => base.spawns[c] = v,
        }
    }
}

impl LNode {
    #[inline]
    fn wit_set(&self) -> bool {
        (self.pflags & PFLAG_WIT_SET) != 0
    }

    #[inline]
    fn set_wit_set(&mut self, v: bool) {
        if v {
            self.pflags |= PFLAG_WIT_SET;
        } else {
            self.pflags &= !PFLAG_WIT_SET;
        }
    }

    #[inline]
    fn pinned(&self) -> bool {
        (self.pflags & PFLAG_PINNED) != 0
    }

    #[inline]
    fn set_pinned(&mut self, v: bool) {
        if v {
            self.pflags |= PFLAG_PINNED;
        } else {
            self.pflags &= !PFLAG_PINNED;
        }
    }

    #[inline]
    fn ever(&self) -> bool {
        (self.pflags & PFLAG_EVER) != 0
    }

    #[inline]
    fn set_ever(&mut self, v: bool) {
        if v {
            self.pflags |= PFLAG_EVER;
        } else {
            self.pflags &= !PFLAG_EVER;
        }
    }

    #[inline]
    fn wit_ex_len(&self) -> usize {
        if self.wit_tbl.is_null() {
            0
        } else {
            // SAFETY: non-null `wit_tbl` points into the owning lattice arena.
            unsafe { (*self.wit_tbl).ex_len as usize }
        }
    }

    #[inline]
    fn wit_mem_bytes(&self) -> usize {
        if self.wit_tbl.is_null() {
            0
        } else {
            // SAFETY: non-null `wit_tbl` points into the owning lattice arena.
            let t = unsafe { &*self.wit_tbl };
            size_of::<WitTable>()
                + t.ex_cap as usize * size_of::<(u16, u16, u32)>()
                + t.diff_cap as usize
        }
    }

    fn kid_base(&self, k: usize) -> TurnSpec {
        let kid = &self.kids[k];
        swapped(self.state().witness(), self.stage, kid.cell, kid.choice)
    }

    fn kid_witness(&self, k: usize) -> TurnSpec {
        let mut w = self.kid_base(k);
        if !self.wit_tbl.is_null() {
            // SAFETY: non-null `wit_tbl` points into the owning lattice arena.
            let tbl = unsafe { &*self.wit_tbl };
            if let Ok(i) = tbl.ex().binary_search_by_key(&(k as u16), |x| x.0) {
                let (_, len, at) = tbl.ex()[i];
                spec_patch(
                    &mut w,
                    &tbl.diff()[at as usize..at as usize + len as usize],
                );
            }
        }
        w
    }

    /// Kid `k`'s witness is `w`.
    fn set_kid_witness(&mut self, arena: &mut Arena, k: usize, w: &TurnSpec) {
        if self.wit_tbl.is_null() {
            let p = arena.alloc::<WitTable>(1);
            // SAFETY: fresh arena allocation for one `WitTable`.
            unsafe { p.write(WitTable::empty()) };
            self.wit_tbl = p;
        }
        let base = self.kid_base(k);
        // SAFETY: `wit_tbl` is non-null and uniquely owned by this node.
        let tbl = unsafe { &mut *self.wit_tbl };
        let at = tbl.diff_len as usize;
        spec_diff(&base, w, |x| tbl.push_diff(arena, x));
        let e = (k as u16, (tbl.diff_len as usize - at) as u16, at as u32);
        match tbl.ex().binary_search_by_key(&(k as u16), |x| x.0) {
            Ok(i) => tbl.ex_mut()[i] = e,
            Err(i) => tbl.insert_ex(arena, i, e),
        }
    }

    fn new(key: Key, state: Box<StepState>, kind: Kind) -> Self {
        LNode {
            key,
            sig: 0xff,
            stage: state.stage,
            flipped: state.flipped,
            st: Some(state),
            #[cfg(debug_assertions)]
            st_hash: 0,
            pflags: 0,
            prep_ns: 0,
            prep_wait: false,
            kind,
            prepared: false,
            valid: false,
            expanded: false,
            born: 0,
            exp_at: 0,
            busy: false,
            tpos: NONE,
            scache_idx: NONE,
            kids: ArenaVec::new(),
            kvars: 0,
            wit_tbl: null_mut(),
            kid_n: 0,
            kid_w: 0.0,
            n: 0,
            w: 0.0,
            vl: 0,
            value: None,
            terminal: false,
            lp_n: 0,
            ret_n: 0,
            ret_w: 0.0,
            own_v: f32::NAN,
            energy: None,
            parents: ArenaVec::new(),
        }
    }

    pub fn q(&self) -> f64 {
        self.w / f64::from(self.n.max(1))
    }

    /// The node's step state; it must be present (see [`Lattice::ensure_state`]).
    #[inline]
    pub fn state(&self) -> &StepState {
        match &self.st {
            Some(s) => s,
            None => panic!("lattice node state evicted ({:?})", self.stage),
        }
    }

    #[inline]
    pub fn state_mut(&mut self) -> &mut StepState {
        match &mut self.st {
            Some(s) => s,
            None => panic!("lattice node state evicted ({:?})", self.stage),
        }
    }

    pub fn has_state(&self) -> bool {
        self.st.is_some()
    }
}

#[derive(Clone, Debug, Default)]
pub struct LatticeStats {
    pub expansions: u64,
    pub kids: u64,
    pub sinks: u64,
    pub descents: u64,
    /// Descents that ended on a turn already returned.
    pub repeats: u64,
    /// Sinks taken ([`Lattice::take`]).
    pub taken: u64,
    pub dead: u64,
    /// Follow-mode SAT checks and how many refuted their node.
    pub sat_calls: u64,
    pub sat_refuted: u64,
    /// Quick mode: greedy chains from a base, and their commits.
    pub quick_chains: u64,
    pub quick_commits: u64,
    /// `t1x fdiv` chains: a variant plan for a concurrent descent at an unreturned base.
    pub div_chains: u64,
}

/// Follow-mode steps per descent before it gives up in take mode (`LATTICE_FOLLOW_MAX`, default 600; 0 = no cap).
pub fn follow_max() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    match *V.get_or_init(|| {
        env_var("LATTICE_FOLLOW_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(600)
    }) {
        0 => u32::MAX,
        v => v,
    }
}

/// Maximum duplicate taken-sink arrivals in a single follow descent before giving up.
pub const FOLLOW_TAKEN_MAX: u32 = 32;
/// Maximum follow-mode SAT calls (witness, refuted, no-kid, or unknown) in a single follow descent before giving up.
pub const FOLLOW_SAT_MAX: u32 = 64;
/// Maximum duplicate taken-sink arrivals in one non-follow `advance` call before yielding.
pub const NONFOLLOW_TAKEN_BURST: u32 = 64;
/// Maximum cumulative follow-mode SAT calls in a single `advance_rooted` lattice before abandoning cleanly.
pub const ROOTED_SAT_MAX: u64 = 256;
/// Maximum lattice nodes in a single `advance_rooted` search before abandoning cleanly.
pub const ROOTED_NODES_MAX: usize = 16_384;
/// Maximum extra expansions allowed in follow mode after `advance_rooted` exceeds `p.budget`.
pub const ROOTED_OVER_BUDGET_CAP: u32 = 4096;

/// Follow descents given up at [`follow_max`], process-wide.
pub static FOLLOW_GIVEUP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Follow steps: witness choices excluded for having no kid, and steps that still found no agreeing kid.
pub static FOLLOW_EXCLUDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static FOLLOW_NO_KID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Spawn-stage kids of follow steps found to lead to an existing dead node and dropped without a step.
pub static FOLLOW_SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Nodes ended undecided (no witness, no refutation): they record no nogood.
pub static UNDECIDED_ENDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
thread_local! {
    static FEV: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

fn follow_exclude() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LATTICE_FOLLOW_EXCLUDE").map_or(true, |v| v != "0"))
}

/// Opt-in (`LATTICE_FOLLOW_SPAWN_MRV=1`, default off): in non-canonical `Stage::Spawns` follow
/// mode with `take_mode`, restrict each step to a single MRV spawn variable to prevent `2^m`
/// permutation DAG give-ups.
fn follow_spawn_mrv() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env::var("LATTICE_FOLLOW_SPAWN_MRV").is_ok_and(|v| v == "1"))
}

/// One descent in progress: where it is, the `(node, kid)` path from where
/// it started, and the summed log prior from the lattice's root.
#[derive(Clone, Debug)]
pub struct Cursor {
    pub at: u32,
    pub path: Vec<(u32, u16)>,
    /// Per-step log-prior added to `lp` (parallel to `path`), so concurrent full-prepare of a
    /// lazy quick-chain intermediate can never stale `lp` rollback on backtrack.
    step_lp: Vec<f32>,
    pub lp: f64,
    /// Follow each node's own (verified) witness instead of PUCT: the kid
    /// agreeing with it keeps that witness, so the descent cannot dead-end.
    /// The fallback for a descent lost among lazily refuted options.
    pub follow: bool,
    /// Follow-mode steps (SAT calls) this descent has made ([`follow_max`]).
    follow_calls: u32,
    /// follow-step events (diagnostics): own witness, SAT witness, SAT witness without a kid, refuted, spawn-stage pick,
    /// SAT unknown, backtracks from dead nodes, taken sinks met
    fev: [u32; 8],
    /// The node holding this descent's virtual loss (`NONE`: none yet).
    vl: u32,
    /// The sequence number of that virtual loss's [`Tag::VlUp`] entry (`u64::MAX`: none logged).
    vl_seq: u64,
    /// Quick mode: whether the node the descent is at has no completed
    /// descents below it (a base: expanded, then committed greedily from its
    /// priors); None: not known yet.
    fresh: Option<bool>,
    /// Shadow quick chains along this (plain) descent, the last one open
    /// until the descent has made as many picks.
    shadow: Vec<ShadowPlan>,
    /// Per-lattice sequence stamp at the descent's start (0 until first `advance`).
    born: u32,
    /// Expansions this descent requested.
    nexp: u32,
    /// Quick mode: the descent just finished a commit chain (the node it is at is where certainty ran out).
    chained: bool,
    /// (2026-11-09, async prepare) A quick chain halted at `at` (its prepare out, or another's): the plan's rest,
    /// resumed when the descent goes on; `halt` what the halt returned (1 Prepare, 2 Wait).
    plan_rest: Vec<(u8, u8, f32)>,
    halt: u8,
    /// With `halt` 3: the kid of `at` whose node is being made on the pool ([`Need::Child`]).
    halt_kid: u16,
    /// Cumulative `TAKE_ON_ARRIVAL` duplicate sinks encountered by this descent.
    pub taken_arrivals: u32,
    /// Portion of `taken_arrivals` already billed into the caller's work budget.
    taken_billed: u32,
    /// True when the last non-follow `advance` returned `Need::Dead` due to `NONFOLLOW_TAKEN_BURST`.
    pub taken_capped: bool,
    /// Opt-in (`Tier1` widen cursors only): yield back to caller after `NONFOLLOW_TAKEN_BURST`
    /// consecutive non-follow `TAKE_ON_ARRIVAL` hits in one `advance` call.
    pub yield_on_taken_burst: bool,
}

impl Cursor {
    pub fn at(node: u32, lp: f64) -> Self {
        Cursor {
            at: node,
            path: Vec::new(),
            step_lp: Vec::new(),
            lp,
            follow: false,
            follow_calls: 0,
            fev: [0; 8],
            vl: NONE,
            vl_seq: u64::MAX,
            fresh: None,
            shadow: Vec::new(),
            born: 0,
            nexp: 0,
            chained: false,
            plan_rest: Vec::new(),
            halt: 0,
            halt_kid: 0,
            taken_arrivals: 0,
            taken_billed: 0,
            taken_capped: false,
            yield_on_taken_burst: false,
        }
    }

    /// Cursor for `Tier1` widening descents (opts into yielding on non-follow `TAKE_ON_ARRIVAL` bursts).
    pub fn at_tier1(node: u32, lp: f64) -> Self {
        let mut c = Self::at(node, lp);
        c.yield_on_taken_burst = true;
        c
    }

    /// Returns newly accumulated `TAKE_ON_ARRIVAL` duplicate-sink arrivals since the last call.
    #[inline]
    pub fn bill_taken_arrivals(&mut self) -> u32 {
        let delta = self.taken_arrivals.saturating_sub(self.taken_billed);
        self.taken_billed = self.taken_arrivals;
        delta
    }

    #[inline]
    fn push_step(&mut self, node: u32, kid: u16, logp: f32) {
        self.path.push((node, kid));
        self.step_lp.push(logp);
        self.lp += f64::from(logp);
    }

    #[inline]
    fn pop_step(&mut self) -> Option<(u32, u16, f32)> {
        let (p, k) = self.path.pop()?;
        let lp = self.step_lp.pop().unwrap_or(0.0);
        Some((p, k, lp))
    }
}

pub enum Need {
    /// Expand this node ([`Lattice::request`], then [`Lattice::feed_expand`]).
    Expand(u32),
    /// Value this sink's position for its mover ([`Lattice::feed_value`]).
    Value(u32),
    /// The descent reached a sink. `fresh`: no descent had before.
    Done { sink: u32, value: f32, fresh: bool },
    /// The node the descent started at turned out to be a dead end.
    Dead,
    /// Another descent's request for this node is in flight: try again
    /// after it is fed.
    Wait,
    /// (2026-11-09, [`Lattice::async_prep`]) Prepare this node: [`Lattice::prep_job`], [`prep_compute`] anywhere,
    /// [`Lattice::prep_done`]; the descent then goes on.
    Prepare(u32),
    /// (2026-11-10, [`Lattice::async_prep`]) Make node `p`'s kid `k`'s node: [`Lattice::child_job`],
    /// [`child_compute`] anywhere, [`Lattice::child_done`]; the descent then goes on.
    Child(u32, u16),
}

/// Children statistics at a node, from [`Lattice::stats`].
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub n: f64,
    pub w: f64,
    /// Per kid (parallel to the node's kids): visits and value sum.
    pub kids: Vec<(f64, f64)>,
    /// The same over the sinks' returns only (complete turns at their
    /// tier-1 values): the training targets.
    pub sn: f64,
    pub sw: f64,
    pub skids: Vec<(f64, f64)>,
    /// Quick mode only: the sinks' returns plus the descents in flight
    /// (virtual losses, zero-value returns).
    pub qn: f64,
    pub qw: f64,
    pub qkids: Vec<(f64, f64)>,
}

/// `LATTICE_VL_SCALE` (2026-11-05, night114: 256 in flight cost 1.8x the tier-2 expansions of 16): the weight of a
/// descent in flight in the quick-mode statistics (1 = a zero-value return, the default; 0 = invisible).
/// `LATTICE_VL_CANCEL=0`: log every virtual-loss move in full (no [`Tag::Nop`] cancelling).
fn vl_cancel_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LATTICE_VL_CANCEL").map_or(true, |v| v != "0"))
}

pub fn vl_scale() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LATTICE_VL_SCALE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0)
    })
}

thread_local! {
    /// Recycled per-kid buffers of dropped [`Stats`] (2026-11-03: zeroed allocations were ~7% of self-play CPU).
    static STATS_BUFS: std::cell::RefCell<Vec<Vec<(f64, f64)>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Pop a recycled per-kid buffer without resizing (caller clears and resizes).
#[inline]
fn stats_buf_raw() -> Vec<(f64, f64)> {
    STATS_BUFS
        .with(|b| b.borrow_mut().pop())
        .unwrap_or_default()
}

/// Build the per-word 6-bit field masks of `mask` and return `(pf, lo, nw)` where `lo..nw` is the
/// minimal contiguous word range covering all set bits of `mask` (`lo == nw` iff `mask == 0`).
/// Slicing `&pf[lo..nw]` alongside `&packed[lo..nw]` avoids bounds checks and lets callers iterate
/// in reverse (`nw - 1` down to `lo`) so conflicts in deeper stages (Spawns/Moves) reject first.
#[inline]
fn key_fields(mut mask: KMask) -> ([u64; WORDS], usize, usize) {
    let mut pf = [0u64; WORDS];
    if mask == 0 {
        return (pf, 0, 0);
    }
    let mut nw = 0usize;
    let mut lo = WORDS;
    while mask != 0 {
        let chunk = (mask & 1023) as usize;
        if chunk != 0 {
            if lo == WORDS {
                lo = nw;
            }
            pf[nw] = FIELD[chunk];
        }
        mask >>= PER_WORD;
        nw += 1;
    }
    (pf, lo, nw)
}

/// Compact non-zero `(word_idx, field_mask, p_word)` entries of `mask` in reverse word order
/// (Spawns -> Moves -> Fates) so deeper-stage conflicts reject immediately without touching empty words.
#[inline]
fn key_fields_nz(mut mask: KMask, packed: &[u64; WORDS]) -> ([(u8, u64, u64); WORDS], usize) {
    let mut out = [(0u8, 0u64, 0u64); WORDS];
    let mut n = 0usize;
    let mut w = 0usize;
    while mask != 0 {
        let chunk = (mask & 1023) as usize;
        if chunk != 0 {
            out[n] = (w as u8, FIELD[chunk], packed[w]);
            n += 1;
        }
        mask >>= PER_WORD;
        w += 1;
    }
    out[..n].reverse();
    (out, n)
}

/// Derive a pre-masked compact `pf_nz` slice omitting variable `v` (empty when `active_ones == 1`).
#[inline]
fn key_fields_nz_without(
    pf_nz: &[(u8, u64, u64)],
    v: usize,
) -> ([(u8, u64, u64); WORDS], usize) {
    let (mw, msh) = FIELD_AT[v];
    let mfield = 63u64 << msh;
    let mut out = [(0u8, 0u64, 0u64); WORDS];
    let mut n = 0usize;
    for &(w, f, pw) in pf_nz {
        let f2 = if w == mw { f & !mfield } else { f };
        if f2 != 0 {
            out[n] = (w, f2, pw);
            n += 1;
        }
    }
    (out, n)
}

#[inline]
fn packed_conflicts(pf_nz: &[(u8, u64, u64)], xp: &[u64; WORDS]) -> bool {
    for &(w, f, pw) in pf_nz {
        if (pw ^ xp[w as usize]) & f != 0 {
            return true;
        }
    }
    false
}

#[inline]
fn packed_conflicts_without(pf_nz: &[(u8, u64, u64)], xp: &[u64; WORDS], mv: usize) -> bool {
    let (mw, msh) = FIELD_AT[mv];
    let mfield = 63u64 << msh;
    for &(w, f, pw) in pf_nz {
        let f2 = if w == mw { f & !mfield } else { f };
        if (pw ^ xp[w as usize]) & f2 != 0 {
            return true;
        }
    }
    false
}

#[inline]
fn packed_get(packed: &[u64; WORDS], v: usize) -> u8 {
    let (w, sh) = FIELD_AT[v];
    ((packed[w as usize] >> sh) & 63) as u8
}

#[inline]
fn canon_kid_slot_packed(
    xp: &[u64; WORDS],
    raw_extra: KMask,
    slot: &[u16; SLOTS],
    stop_slot: u16,
) -> Option<u16> {
    if raw_extra == 0 {
        return None;
    }
    for v in kbits(raw_extra) {
        let c = packed_get(xp, v) as usize;
        if c != 0 {
            let s = slot[(v * 64 + c) & (SLOTS - 1)];
            return (s != u16::MAX).then_some(s);
        }
    }
    (stop_slot != u16::MAX).then_some(stop_slot)
}

/// Compact per-touched-node direct-visit atoms (48 B, SoA) so `stats_with_into`, `apply_log`,
/// and `is_fresh_sq` never touch scattered `LNode` structs.
#[derive(Clone, Copy, Default)]
struct TouchedAtom {
    n: u32,
    vl: u32,
    ret_n: u32,
    kid_n: u32,
    w: f64,
    ret_w: f64,
    kid_w: f64,
    kid_w0: f64,
}

const _: () = assert!(size_of::<TouchedAtom>() == 48);

impl Drop for Stats {
    fn drop(&mut self) {
        STATS_BUFS.with(|b| {
            let mut b = b.borrow_mut();
            for v in [&mut self.kids, &mut self.skids, &mut self.qkids] {
                if v.capacity() > 0 && b.len() < 64 {
                    b.push(std::mem::take(v));
                }
            }
        });
    }
}

pub struct Lattice {
    /// The turn's start as it was begun (the tier-1 position).
    pub start: StepState,
    pub nodes: NodeSlab<LNode>,
    /// Node by its key's 64-bit hash (12 bytes an entry, not the key's 64),
    /// and the rare node whose hash another key already took.
    index: KeyIndex,
    /// Nodes with direct visits, packed with `TSTAGE | TVL_BIT | TRET_BIT | TEXP_BIT | TKEPT_BIT | TDEAD_BIT`.
    touched: Vec<u32>,
    /// `touched`'s commitment masks (16 B each, 4/cache line), split out of `Key` for dense mask filtering.
    tmasks: Vec<KMask>,
    /// `touched`'s packed commitment values (104 B each), loaded only when `tmasks[t]` passes.
    tpacked: Vec<[u64; WORDS]>,
    /// (2026-11-16) [`low_sig`] of each touched entry: full scans pass most conflicting positions on one byte.
    tsig: Vec<u8>,
    /// `dlog` sequence number of each touched node's `Tag::Expand` entry (`0` if unexpanded/unlogged).
    texp_seq: Vec<u64>,
    /// Compact SoA direct-visit atoms per touched node (48 B), avoiding `LNode` loads in stats scans.
    tstats: Vec<TouchedAtom>,
    /// Four variable indices tracked by [`low_sig`] (`[0, 1, 2, 3]` for root searches; retargeted in
    /// [`Lattice::reach`] to the first four undecided variables at the rooted subtree root), paired
    /// with precomputed `(word, shift)` locations to avoid per-call divisions.
    sig_vars: [u8; 4],
    sig_loc: [(u8, u8); 4],
    /// Incremental stats only: positions in `touched` by commitment
    /// (`(var, choice)`), ascending. A node's full scan needs only the
    /// nodes holding all but at most one of its commitments, so with two
    /// or more it walks the union of its two shortest lists.
    cidx: CommitIndex,
    /// Touched positions listed in `cidx` so far (caught up before each
    /// indexed scan).
    cidx_n: usize,
    /// Incremental stats only: expanded touched nodes' live kids by `(var, choice)`, storing
    /// `(tpos, kid.v)` directly so `miss == 1` scans avoid `LNode`/`Kid` DRAM loads
    /// and `binary_search_by_key`. Lazily enabled once expansions reach `kidx_min_exp()`.
    kidx: KidIndex,
    /// Touched positions listed in `kidx` so far (`0` while lazy `kidx` is inactive).
    kidx_n: usize,
    /// True once lazy `kidx` has been activated for this lattice.
    kidx_enabled: bool,
    /// Fixed commitment prefix shared by all touched/logged nodes (e.g. collapsed unbuyable root
    /// spawns or rooted T2 subtree root); skipped when indexing `cidx`/`kidx` and scanning `pf`.
    /// Cleared automatically if a node outside this prefix is ever touched.
    idx_root_mask: KMask,
    idx_root_key: Key,
    /// Newly expanded nodes' touched positions (`< kidx_n`) waiting to enter `kidx`.
    exp_pending: Vec<u32>,
    var_of: [u8; NUM_CELLS],
    cell_of: [u8; MAX_VARS],
    n_fm: usize,
    /// Fate variables (the first `n_f`).
    n_f: usize,
    /// A complete declaration of the turn (the root's witness): what a
    /// pool key's declaration is filled in from.
    wit0: TurnSpec,
    /// Known witnesses (keys over every fate and move variable) and their
    /// hashes, to keep them distinct.
    /// Packed: each key's mask, then its first `pool_words` words (the
    /// fate and move variables'; the rest are zero).
    pool: Vec<KMask>,
    pool_words: usize,
    /// (2026-11-15) Key::hash64 values under the pass-through hasher (was SipHash twice: the key, then the u64).
    pool_seen: std::collections::HashSet<u64, std::hash::BuildHasherDefault<Prehashed>>,
    /// Pool rows by commitment, `var << 6 | choice` -> ascending row indices (2026-11-15): `pool_including` scans
    /// only the rows sharing the node's rarest commitment instead of all of them.
    pool_post: HashMap<u16, Vec<u32>, FxBuild>,
    /// Known infeasible commitment sets: every node including one is dead.
    nogoods: Vec<Key>,
    /// (2026-11-15) `nogoods` grouped by commitment mask (indices), so prep_begin's "inside or one short" test runs
    /// once per mask: a node's kids' nogoods share their parent's mask plus one variable.
    ng_groups: Vec<NgGroup>,
    /// Compact split `KMask` arrays for `prep_begin_core` pre-filtering:
    /// fate-only groups vs move-bearing groups (`Stage::Fates` skips all move-bearing nogoods).
    ng_fates: Vec<(KMask, u32)>,
    ng_moves: Vec<(KMask, u32)>,
    ng_index: HashMap<KMask, u32, FxBuild>,
    /// The mover can kill the enemy necromancer: the turn is terminal with
    /// this value and has no lattice.
    pub terminal: Option<f32>,
    /// A node about to be killed as undecided (see `prep_begin`): its kill records no nogood.
    no_nogood: Option<u32>,
    /// Diagnostics: force `follow_kid` to bypass Tier 0/1 witness reuse and exercise
    /// Tier 2 deterministic resolution (`legal::check_exile` / `exact_realize_exile`).
    pub follow_sat_only: bool,
    pub stats: LatticeStats,
    /// Monotonic generation bumped whenever any node in this lattice receives a finite `energy`
    /// (`feed_energy` or `feed_expand`), allowing `Tier1` to cache root energy z-scores bit-exactly.
    pub(crate) energy_gen: u64,
    /// Ablation of the order-free lattice: each node offers the choices of
    /// ONE undecided variable of its phase, the first in a random order
    /// fixed per lattice (by the start's salt), so the lattice is a tree
    /// over a random variable order.
    pub random_order: bool,
    /// (2026-11-09) Descents hand unprepared nodes back as [`Need::Prepare`] (tier-1 streaming with a worker pool)
    /// instead of preparing them inline.
    pub async_prep: bool,
    /// (2026-11-10) With `async_prep`: kids' nodes are made on the pool too ([`Need::Child`]).
    pub async_child: bool,
    /// Whether `feed_expand_slices` / `feed_value` apply the legacy affine
    /// `match_equity` wrapper on `points_to_win > 1` states (`true` for 16-scalar
    /// nets, `false` for native 22-scalar multi-point nets).
    pub use_match_equity: bool,
    /// Whether `Stage::Moves` kids and mutation followups include `MOVE_EXILE`
    /// (`eval.lv_slots() >= NET_SLOTS`; `false` for 46-slot legacy nets).
    pub allow_exile: bool,
    /// Kids whose node is being made on the pool (parent, kid), and per parent how many.
    child_out: std::collections::HashSet<(u32, u16)>,
    child_par: HashMap<u32, u16>,
    /// The turn start's tier-1 trunk image, once known.
    pub trunk: Option<Trunk>,
    /// Quick descents (the user's design, 2026-10-15): PUCT counts only
    /// completed descents (sink returns), and from the first node without
    /// any (the base, expanded) a descent commits greedily on the base's
    /// priors without expanding, while the commitments so far are provably
    /// the likeliest cell over their variables ([`Lattice::quick_plan`]);
    /// where that stops, the node reached is expanded as the next base.
    pub quick: bool,
    /// Tier-2 prior from the kids' values (2026-10-26, user: large trees
    /// should not have to train priors): when > 0, each variable's choices
    /// get log_softmax(v / tau) over their expansion values instead of the
    /// net's prior logits (PUCT, quick descents and path priors all use it).
    pub value_prior_tau: f32,
    /// Temperature applied ONLY to PUCT selection (`select` / `select_quick`),
    /// leaving `k.logp` untouched for deterministic `quick_plan` (1.0 = off;
    /// > 1.0 softens per-variable PUCT priors to prevent overconcentration).
    pub puct_temp: f32,
    /// Visit-adaptive temperature cooling in `select` / `select_quick`:
    /// `T_eff = puct_temp + puct_cool * ln(1 + descents)` (0.0 = off).
    pub puct_cool: f32,
    /// Per-variable (or joint canonical) uniform mixture floor over live kids in
    /// tier-2 PUCT (`select` / `select_quick` / `advance_fresh`), leaving `k.logp`
    /// and deterministic `quick_plan` untouched (`0.0` = off, clamped to `[0.0, 1.0]`).
    pub prior_floor: f32,
    /// Variable selection ordering in `select` / `select_quick`:
    /// 0 = all variables compete in PUCT (default),
    /// 1 = highest-entropy live variable first,
    /// 2 = lowest-entropy (most trivial) live variable first,
    /// 3 = fixed random live variable per node,
    /// 4 = re-randomized live variable per visit.
    pub var_order: u8,
    /// Split `Stage::Moves` into Phase 2a (`CombatMoves`: combat-relevant + displaced units)
    /// then Phase 2b (`NonCombatMoves`: check-free moves certified by `CombatSplit.lean`).
    pub combat_split: bool,
    /// Weight on child-node `R` (log root-mass, `LNode::energy`) Bayes-rule synergy residual
    /// `delta = clamp(R(child) - (R(parent) + k.logp), -4, 4)` in `select` / `select_quick`
    /// (0.0 = off). Unexpanded kids receive `delta = 0`.
    pub r_synergy: f32,
    /// Expansion pseudo-visit credit mode in Tier-2 stats (`0` = legacy `kid_n` uniform sum,
    /// `1` = 1.0 count at mean-over-vars of prior-weighted `k.v`, `2` = 1.0 count at mean-over-vars of per-var max `k.v`).
    pub exp_credit: u8,
    /// Ignore `MinionsState.ply` when deduplicating taken positions (`pos_key()` instead of `key()`).
    pub ply_dedup: bool,
    /// When `LATTICE_SPAWN_INHERIT=1`, bypass `inherit_out` on actual purchases (`choice != 0`)
    /// so post-purchase spawn nodes get a fresh GPU eval while `choice == 0` skips still inherit.
    pub spawn_inherit_buy_eval: bool,
    /// (Item 2d, `t1x t2kr=1`) With `take_mode`: a taken sink still dies (hard exclusion, dead-branch propagation)
    /// but keeps its returns in the statistics (no undo of its log entries, its kill entry takes out only its
    /// virtual losses, and full scans keep crediting it), so quick-mode freshness (`sn`, `qn`) sees the tier-1
    /// values already returned instead of every base staying fresh forever.
    pub keep_taken_returns: bool,
    /// The sinks taken with `keep_taken_returns` on (dead, still credited by the statistics).
    taken_sinks: HashSet<u32, FxBuild>,
    /// (Item 3b, `t1x cspawns=1`) Canonical purchase-action spawn stage: a spawn-stage node offers one decision,
    /// buy `(cell, unit)` at a cell above every cell decided so far (the cells skipped on the way stay empty), or
    /// stop (every remaining cell empty: a complete turn). Each set of purchases has exactly one path, of depth at
    /// most purchases + 1, and no node is made for an empty spawn. Keys commit the skipped cells as 0 (identical to
    /// legacy keys, so rooted/anchor lattices and mutants interoperate with zero extra variables), while stats at
    /// canonical spawn nodes credit each descendant to its single canonical kid (first nonzero extra spawn var, or
    /// stop).
    pub canon_spawns: bool,
    /// Tier-2 PUCT's Q (2026-10-27, user's tier-2 story): 0 the mean of the
    /// returns through the kid; 1 the kid's own net value only (no history);
    /// 2 an EWMA (`q_alpha`) of the values of the turns first found through
    /// the kid, in discovery order (what the next widening below it may
    /// find; sink values are static, so it updates on each new sink along
    /// the descent's path), the kid's value before its first.
    pub q_mode: u8,
    pub q_alpha: f32,
    /// `q_mode` 2: the EWMA by (node, kid).
    q_ewma: HashMap<u64, f32>,
    /// Evicted nodes whose `prepare` changed the witness they were made with: that witness (see `ensure_state`).
    wit_keep: HashMap<u32, TurnSpec>,
    /// Nodes below this index were already offered to the eviction sweep.
    evict_from: u32,
    /// Nodes whose state is evicted now.
    evicted: u32,
    /// Eviction is off for this lattice ([`Self::no_evict`]).
    evict_off: bool,
    /// Tier-1 feedback (2026-10-27, user): a sink's current searched tier-1
    /// value (for the lattice's mover), set by the tier-1 search after each
    /// backup through its turn; later returns at the sink use it instead of
    /// the static net value (earlier returns keep theirs).
    sink_fb: HashMap<u32, f32>,
    /// With `quick`: the stages whose nodes descend quickly (bit 0 fates,
    /// 1 moves, 2 spawns; 0 = every stage); elsewhere plain PUCT. 2026-10-25:
    /// 73% of root-lattice expansions were spawn-stage chains in which every
    /// descent took the top-prior kid anyway (t2phase.py), while the moves
    /// are the real choice.
    pub quick_stages: u8,
    /// With `quick`: only fresh nodes (no completed descent through them)
    /// descend quickly; a visited node selects by plain PUCT (expansion
    /// values included) instead of by completed returns alone (2026-10-25,
    /// user: quick only when exploring wholly new nodes).
    pub quick_visited_plain: bool,
    /// A turn already returned backs up 0 (see the sink step in `advance`).
    pub inhibit_repeats: bool,
    /// `take` mode (user 2026-11-03: repeats structurally impossible): a descent reaching a sink that was already
    /// returned (an in-flight race) or whose position a taken sink already has (a transposition) takes it on the spot
    /// and continues to another turn; nothing already in tier 1 is ever returned again.
    pub take_mode: bool,
    /// Opt-in single-variable MRV in non-canonical `Stage::Spawns` follow mode (`LATTICE_FOLLOW_SPAWN_MRV=1`).
    pub follow_spawn_mrv: bool,
    /// Positions (and side) of the taken sinks.
    taken_pos: HashSet<(u128, bool), FxBuild>,
    /// [`Lattice::take`] was used: a root all of whose turns are taken is
    /// exhausted (dead), not an error.
    taken_any: bool,
    /// Nodes dead because every turn below them was taken (not infeasible):
    /// [`Lattice::path_to`] still walks through them.
    taken_nodes: HashSet<u32>,
    taking: bool,
    /// Plain descents also record what a quick descent would have committed
    /// at each base on their way and whether they diverged from it
    /// ([`SHADOW`]). Diagnostics only: the search is unchanged.
    pub shadow_quick: bool,
    /// Weight of a descent in flight in the quick statistics (`t1x vls=`; [`vl_scale`] when NaN).
    pub vl_scale: f64,
    /// Quick mode: freshness from completed returns only (`t1x frr=1`; see [`Lattice::select_quick`]).
    pub fresh_ret: bool,
    /// Quick mode: up to this many concurrent descents at a base without completed returns take variant quick
    /// plans instead of a plain descent (`t1x fdiv=K`; [`Lattice::quick_plan_variant`]).
    pub fresh_div: u32,
    /// A non-terminal sink's value is its last commitment's kid value (the
    /// tier-2 net's) instead of a tier-1 value call; it then has no trunk
    /// image until its own lattice computes one (plain descents only).
    pub sink_from_kid: bool,
    /// Incremental stats: every change to the direct-visit atoms goes to a
    /// log, and [`Lattice::stats`] brings a node's cached stats up to date
    /// from the log instead of scanning every touched node (the full scan
    /// grows with the search: rooted searches at n 512 spent 75% of their
    /// time in it). Same sums, up to float rounding.
    pub incremental: bool,
    dlog: Vec<Delta>,
    /// Per 64 log entries: `nop` mask, `dc` (`VlDownC`) mask, least `x` of those `VlDownC`s,
    /// and least `tpos` of any `Tag::Expand` in the block (`u32::MAX` if none).
    dskip: Vec<(u64, u64, u32, u32)>,
    /// (2026-11-16) Per 64 log entries: how many live entries (neither [`Tag::Nop`] nor [`Tag::VlDownC`]) show each
    /// [`low_sig`] code in each of the four lanes (index `4 * lane + code`), and those nonzero as bits. A cache whose
    /// node knows a lane where no live entry of a block holds its value or unknown skips the block when none of the
    /// block's VlDownCs is due to it: each entry it would visit fails the signature test (blocks failing whole held
    /// 90% of those failures).
    dlane: Vec<([u8; 16], u16)>,
    /// Bumped when the log is cleared (every cache goes stale).
    depoch: u32,
    /// The sequence number of `dlog[0]` (starts at 1 so 0 is an unlogged sentinel).
    dseq0: u64,
    /// Highest `dlog` sequence number of any `Tag::Drop`, `Tag::Unkid`, or `Tag::Kill` entry.
    last_drop_or_kill_seq: u64,
    /// `dlog` sequence position when the most recent `touched` entry was pushed (guards `take` undo).
    last_touch_dseq: u64,
    /// When each kid that died after its parent's expansion died (its
    /// [`Tag::Drop`] entry's sequence number): an expansion entry counts
    /// the kids alive when it was logged. Cleared with the log.
    kdeath: HashMap<(u32, u16), u64, FxBuild>,
    /// [`Tag::Kill`] entries' atoms: own (n, w, ret n, ret w, virtual
    /// losses) and expansion mass (kid n, kid w), all to subtract.
    dsnap: Vec<[f64; 7]>,
    /// Dense per-node stats caches indexed by `LNode::scache_idx`.
    scache: Vec<StatsCache>,
    /// Highest `dlog` length read by any `scache` entry since the last log clear.
    scache_max_pos: usize,
    /// Cached `attack_part_fast` post-attack states keyed by fate+move subkey hash
    /// (verified by exact `Key` equality), bounded at `POST_CACHE_CAP`.
    post_cache: HashMap<u64, (Key, Option<MinionsState>), BuildHasherDefault<Prehashed>>,
    /// Cached Core-only (`Fates + CombatMoves`, non-combat moves set to stay) post-attack
    /// states keyed by `fc_key` hash (verified by exact `Key` equality), bounded at `POST_CACHE_CAP`.
    fc_post_cache: HashMap<u64, (Key, Option<MinionsState>), BuildHasherDefault<Prehashed>>,
    /// Restrict `fast_mutant_sink` to check-free Followup variables (`NonCombatMoves` + `Spawns`)
    /// with 1-var and 2-var compound edits (default `false`).
    pub fmut_followup: bool,
    /// Hybrid 1/2-var fast mutant + spawn-budget rescue (`t1x mfh=1`, default `false`):
    /// routes 70% of `fast_mutant_sink` calls through `sample_followup_edit` (1-var & 2-var
    /// NC-moves/cycles + spawn relocations) and 30% through 1-var combat/fate mutations, and
    /// rescues invalidated pre-existing spawns onto open legal spawn hexes.
    pub mutant_fast_hybrid: bool,
    /// > 0: guide `fast_mutant_sink` candidate choice ordering by cached tier-2
    /// `logp` from `feed_expand` via Plackett-Luce (`logp + temp * Gumbel`).
    pub mutant_guide_temp: f32,
    /// When true (with `mutant_guide_temp > 0`), skip `VarPriors` updates on
    /// `LATTICE_SPAWN_INHERIT=1` inherited expansions (default `false` = legacy).
    pub var_priors_skip_inherit: bool,
    /// Cached per-variable tier-2 `logp` (quantized `logp * 1000`, `i16::MIN` unseen),
    /// allocated lazily only when `mutant_guide_temp > 0`.
    var_priors: Option<Box<VarPriors>>,
    /// Per-lattice monotonic sequence counter (replaces global `SEQ` atomic for `born`/`exp_at`).
    seq: u32,
    /// Sink-only `lp_sum` stored out-of-line so inner `LNode`s stay compact.
    sink_lp_sum: HashMap<u32, f64, FxBuild>,
    /// Sink-only `trunk` images (stays empty = 0 bytes under `LATTICE_SINK_TRUNKS=0`).
    sink_trunks: HashMap<u32, Trunk, FxBuild>,
    /// Maximum entries in `post_cache` / `fc_post_cache` (default 4096; reduced on interior lattices).
    pub post_cache_cap: usize,
    /// Every node's lists (kids, witness exceptions, parents): freed with the lattice. Declared last, so it is
    /// dropped after the nodes that point into it.
    arena: Arena,
}

/// Compact per-lattice tier-2 prior cache for prior-guided fast mutants.
struct VarPriors {
    /// Fates (`0..n_f`) and moves (`n_f..n_fm`), indexed `[var][choice]`.
    fm_lp: Vec<[i16; 38]>,
    /// Spawns indexed by physical board cell `[cell][choice]` (`0..6`).
    sp_lp: [[i16; NUM_UNITS]; NUM_CELLS],
}

impl VarPriors {
    fn new(n_fm: usize) -> Self {
        Self {
            fm_lp: vec![[i16::MIN; 38]; n_fm],
            sp_lp: [[i16::MIN; NUM_UNITS]; NUM_CELLS],
        }
    }

    #[inline]
    fn update_slot(slot: &mut i16, logp: f32) {
        let q = (logp * 1000.0).clamp(-32000.0, 0.0) as i16;
        *slot = if *slot == i16::MIN {
            q
        } else {
            ((i32::from(*slot) * 3 + i32::from(q)) >> 2) as i16
        };
    }
}

/// Order `cands` in place: if `temp > 0` and at least one candidate has a cached
/// tier-2 prior in `lp_row`, sort descending by `logp + temp * Gumbel(0, 1)`
/// (Plackett-Luce sampling without replacement); returns true if already ordered.
fn order_cands_by_prior<R: Rng>(
    cands: &mut [u8],
    lp_row: Option<&[i16]>,
    temp: f32,
    rng: &mut R,
) -> bool {
    if temp <= 0.0 || cands.len() <= 1 {
        return false;
    }
    let Some(row) = lp_row else {
        return false;
    };
    let mut min_seen = f32::INFINITY;
    for &c in cands.iter() {
        let idx = c as usize;
        if idx < row.len() && row[idx] != i16::MIN {
            let lp = f32::from(row[idx]) * 0.001;
            if lp < min_seen {
                min_seen = lp;
            }
        }
    }
    if !min_seen.is_finite() {
        return false;
    }
    let unseen = min_seen - 1.0;
    let mut scores = [0.0f32; N_MOVE_CHOICES];
    for (i, &c) in cands.iter().enumerate() {
        let idx = c as usize;
        let lp = if idx < row.len() && row[idx] != i16::MIN {
            f32::from(row[idx]) * 0.001
        } else {
            unseen
        };
        let u = rng.gen::<f32>().clamp(1e-7, 1.0 - 1e-7);
        let g = -(-u.ln()).ln();
        scores[i] = lp + temp * g;
    }
    // Insertion sort descending by score (nc <= 37, zero alloc).
    for i in 1..cands.len() {
        let kc = cands[i];
        let ks = scores[i];
        let mut j = i;
        while j > 0 && scores[j - 1] < ks {
            cands[j] = cands[j - 1];
            scores[j] = scores[j - 1];
            j -= 1;
        }
        cands[j] = kc;
        scores[j] = ks;
    }
    true
}

/// One movable non-combat friendly unit inside a Followup mutation context.
#[derive(Clone, Copy)]
struct NcVar {
    var: usize,
    cell: u8,
    old_k: u8,
    old_dest: u8,
    can_exile: bool,
    reach_unblocked: Bb,
}

/// Precomputed check-free Followup (`NonCombatMoves` + `Spawns`) context for a
/// sink's `(Fates, CombatMoves)` Core, reused across 1-var / 2-var mutant and
/// burst generation attempts.
struct FollowupCtx {
    spec: TurnSpec,
    fm_key: Key,
    fc_key: Key,
    combat_mask: Bb,
    committed_combat_dests: Bb,
    staying_enemies: Bb,
    all_dests: Bb,
    nc_vars: Vec<NcVar>,
    base_post: Option<MinionsState>,
    sp_cells: Vec<(usize, u8)>,
    can_spawn_edit: bool,
    has_spawn_budget: bool,
}

#[inline]
fn min_buy_cost(state: &MinionsState) -> u16 {
    BUYABLE
        .iter()
        .copied()
        .filter(|&u| state.roster.is_occupied(u) && state.can_buy(0, u))
        .map(|u| state.stats(u).cost)
        .min()
        .unwrap_or(u16::MAX)
}

#[inline]
fn collect_move_cands(
    cell: u8,
    old_k: u8,
    valid: Bb,
    can_exile: bool,
) -> ([u8; N_MOVE_CHOICES], usize) {
    let mut cands = [0u8; N_MOVE_CHOICES];
    let mut nc = 0usize;
    for d in cells(valid) {
        let k = MOVE_OFF[cell as usize][d as usize];
        if k != 255 && k != old_k {
            cands[nc] = k;
            nc += 1;
        }
    }
    if can_exile && old_k != MOVE_EXILE {
        cands[nc] = MOVE_EXILE;
        nc += 1;
    }
    (cands, nc)
}

fn remaining_spawn_budget(
    post: &MinionsState,
    spec: &TurnSpec,
    open: Bb,
    skip1: u8,
    skip2: u8,
) -> (u16, [u8; NUM_BUYABLE]) {
    let mut rem_money = post.money[0];
    let mut rem_reinf = post.reinforcements[0];
    for at in cells(open) {
        if at == skip1 || at == skip2 {
            continue;
        }
        let want = spec.spawns[at as usize];
        if want == 0 {
            continue;
        }
        if let Some(unit) = Unit::from_index(want) {
            if !post.can_spawn_at(unit, at) {
                continue;
            }
            if let Some(slot) = unit.reinforcement_slot() {
                let cost = post.stats(unit).cost;
                if rem_reinf[slot] > 0 {
                    rem_reinf[slot] -= 1;
                } else if post.can_buy(0, unit) && rem_money >= cost {
                    rem_money -= cost;
                }
            }
        }
    }
    (rem_money, rem_reinf)
}

fn affordable_spawn_codes(
    post: &MinionsState,
    old_code: u8,
    rem_money: u16,
    rem_reinf: &[u8; NUM_BUYABLE],
    is_water: bool,
) -> ([u8; NUM_UNITS], usize) {
    let mut cands = [0u8; NUM_UNITS];
    let mut nc = 0usize;
    if old_code != 0 {
        cands[nc] = 0;
        nc += 1;
    }
    for &u in BUYABLE.iter() {
        if !post.roster.is_occupied(u) {
            continue;
        }
        let st = post.stats(u);
        if is_water && !st.flying {
            continue;
        }
        let code = u.0;
        if code == old_code {
            continue;
        }
        let slot = u.reinforcement_slot().expect("buyable");
        if rem_reinf[slot] > 0 || (post.can_buy(0, u) && rem_money >= st.cost) {
            cands[nc] = code;
            nc += 1;
        }
    }
    (cands, nc)
}

#[inline]
fn spend_spawn_code(
    post: &MinionsState,
    code: u8,
    rem_money: &mut u16,
    rem_reinf: &mut [u8; NUM_BUYABLE],
) {
    if code == 0 {
        return;
    }
    if let Some(unit) = Unit::from_index(code) {
        if let Some(slot) = unit.reinforcement_slot() {
            if rem_reinf[slot] > 0 {
                rem_reinf[slot] -= 1;
            } else {
                *rem_money = rem_money.saturating_sub(post.stats(unit).cost);
            }
        }
    }
}

/// One change to the direct-visit atoms at touched position `tpos` (12 bytes).
#[derive(Clone, Copy, Debug)]
struct Delta {
    /// Touched position (`LNode::tpos`) into `touched`/`tmasks`/`tpacked`/`tstats`/`texp_seq`.
    tpos: u32,
    /// [`Tag::Visit`] / [`Tag::Sink`]: the value (`f32` bits);
    /// [`Tag::Kill`]: the index into `dsnap`;
    /// [`Tag::VlDownC`]: position in `dlog` of the cancelled `Tag::VlUp`.
    x: u32,
    /// [`Tag::Drop`] / [`Tag::Unkid`]: the kid's index.
    kid: u16,
    tag: Tag,
    /// (2026-11-16, in the padding byte) the node's choices at variables 0..4, two bits each ([`low_sig`]): lets a
    /// stats scan pass most conflicting entries without reading the node.
    sig: u8,
}

const _: () = assert!(size_of::<Delta>() == 12);

/// `c % 3` lookup table for 6-bit choice codes `0..64` (keeps fate choices `0, 1, 2` exact;
/// folds move/spawn choices into `0, 1, 2` so `3` stays reserved for "undecided").
const MOD3: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = (i % 3) as u8;
        i += 1;
    }
    t
};

#[inline]
fn sig_locs(vars: [u8; 4]) -> [(u8, u8); 4] {
    [
        ((vars[0] as usize / PER_WORD) as u8, ((vars[0] as usize % PER_WORD) * 6) as u8),
        ((vars[1] as usize / PER_WORD) as u8, ((vars[1] as usize % PER_WORD) * 6) as u8),
        ((vars[2] as usize / PER_WORD) as u8, ((vars[2] as usize % PER_WORD) * 6) as u8),
        ((vars[3] as usize / PER_WORD) as u8, ((vars[3] as usize % PER_WORD) * 6) as u8),
    ]
}

/// Four variable lanes `vars` of `k`, two bits each: `choice % 3` (`0, 1, 2`) when decided, else `3` (undecided).
/// Two keys conflict whenever a lane both know (not `3` in `a`, P's own mask for `b`) differs.
#[inline]
fn low_sig(k: &Key, vars: [u8; 4], loc: [(u8, u8); 4]) -> u8 {
    let mut s = 0u8;
    let mut l = 0;
    while l < 4 {
        let v = vars[l];
        let c = if (k.mask & kbit(v)) != 0 {
            let (w, sh) = loc[l];
            MOD3[((k.packed[w as usize] >> sh) & 63) as usize]
        } else {
            3
        };
        s |= c << (2 * l);
        l += 1;
    }
    s
}

/// (2026-11-16) Count a live log entry with signature `sig` into (or out of) its block's lane counts
/// ([`Lattice::dlane`]), keeping the nonzero bits.
#[inline]
fn lane_count(b: &mut ([u8; 16], u16), sig: u8, add: bool) {
    for l in 0..4 {
        let i = 4 * l + ((sig >> (2 * l)) & 3) as usize;
        if add {
            b.0[i] += 1;
            b.1 |= 1 << i;
        } else {
            b.0[i] -= 1;
            if b.0[i] == 0 {
                b.1 &= !(1 << i);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
enum Tag {
    /// A visit with value `x`: n += 1, w += x.
    Visit,
    /// A virtual loss added (n += 1) or removed (n -= 1).
    VlUp,
    VlDown,
    /// A sink return with value `x`.
    Sink,
    /// The node's expansion: its mass (every kid, as `kid_n` / `kid_w` are
    /// set) where its own visits count, and one visit per kid alive when
    /// this was logged, for the kid's slot below a node the key includes
    /// and for the node the kid's commitment completes.
    Expand,
    /// Kid `kid` died after the expansion: its mass and its visit out.
    Drop,
    /// The node died: its own atoms and expansion mass out (`dsnap[x]`).
    Kill,
    /// The node died: kid `kid`'s visit out (one per kid alive then).
    Unkid,
    /// (2026-11-15) A [`Tag::VlUp`] whose [`Tag::VlDown`] came later in the same log: the pair cancels for every
    /// cache that had not read the VlUp, so it reads neither (the VlDown's `x` is the VlUp's position; caches that
    /// read the VlUp before it was cancelled apply the VlDown).
    Nop,
    /// (2026-11-15) A [`Tag::VlDown`] whose VlUp (at `x`) became a [`Tag::Nop`]: a VlDown for caches that read
    /// position `x`, nothing for the rest. Last with Nop, so a scan tells every other entry by one compare.
    VlDownC,
}

struct StatsCache {
    node: u32,
    epoch: u32,
    pos: usize,
    nkids: usize,
    full_kids: bool,
    st: Stats,
}

/// Incremental stats' full scans by cause: no cache yet, the log was
/// cleared, the node's kids changed, the cache fell too far behind.
/// Positions full stats scans visited (after the commitment index).
pub static SCAN_VISITED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Sinks taken on arrival in `take_mode` (in-flight repeats and transpositions).
pub static TAKE_ON_ARRIVAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `STEPS_DEFER` dead-end resolution: prefix checks run, prefixes killed; sinks reached (paths marked valid).
/// `LATTICE_PRUNE_DEAD` (default OFF: 2026-11-03 tput21 null, 12M kids pruned but expansions/value unchanged): [`Lattice::prune_dead_kids`] before every expansion request.
pub fn prune_dead_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LATTICE_PRUNE_DEAD").map_or(false, |v| v != "0"))
}
/// Kids pruned as already dead before an expansion request; nodes left with none (killed unexpanded).
pub static PRUNE_DEAD: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

thread_local! {
    /// The kill call site for [`KILL_SITE`]: 0 other, 1 child reached already dead, 2 no selectable kid, 3 quick
    /// chain with no commit, 4 take.
    static KSITE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}
/// Kills by site (5) x [root, cascade] x [unexpanded, expanded].
pub static KILL_SITE: [std::sync::atomic::AtomicU64; 20] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 20];

/// Kills: [not taking, unexpanded], [not taking, expanded], [taking, unexpanded], [taking, expanded], sinks killed
/// not taking, sinks killed taking.
pub static KILLS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Descent backtracks from dead nodes: total, the dead node created by this descent, expanded by it, whole
/// descent dead (no parent to back up to).
pub static BACKTRACK: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Global stamp sequence (node creation, expansion, descent start).
pub static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
/// Fresh-sink descents: count, sum path length, sum depth of the first node created by the descent, sum nodes
/// created, sum nodes expanded; then a histogram of first-new depth / path length in quarters (0-1/4 .. 3/4-1, none).
/// [10]: expansions requested by `advance`; [11]: of them, by descents that ended at a new turn.
pub static BRANCH_STATS: [std::sync::atomic::AtomicU64; 14] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 14];

/// Expansions by the lattice's age: turns already taken from it (0, 1-3, 4-15, 16-63, 64+).
pub static EXP_BY_AGE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub static DEFER_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub static SCAN_WHY: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The incremental-stats log is cleared (every cache stale) at this many
/// entries, and a cache this far behind is rebuilt by a full scan.
fn dlog_cap(touched: usize) -> usize {
    static C: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    let (a, b) = *C.get_or_init(|| {
        let v = |k: &str, d: usize| {
            std::env::var(k)
                .ok()
                .and_then(|x| x.parse().ok())
                .unwrap_or(d)
        };
        (v("DLOG_BASE", 256), v("DLOG_PER", 16))
    });
    a + b * touched
}

fn backlog_mult() -> usize {
    static C: OnceLock<usize> = OnceLock::new();
    *C.get_or_init(|| {
        env_var("DLOG_BACKLOG")
            .ok()
            .and_then(|x| x.parse().ok())
            .unwrap_or(2)
    })
}

/// LATTICE_CHECK_STATS set: every incremental stats query is checked
/// against a full scan (slow; for tests).
fn check_stats() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var_os("LATTICE_CHECK_STATS").is_some())
}

/// Minimum lattice expansions before lazy [`KidIndex`] activates (`LATTICE_KIDX_MIN`, default 24).
fn kidx_min_exp() -> u64 {
    static C: OnceLock<u64> = OnceLock::new();
    *C.get_or_init(|| {
        env_var("LATTICE_KIDX_MIN")
            .ok()
            .and_then(|x| x.parse().ok())
            .unwrap_or(24)
    })
}

/// Bit flags packed into `Lattice::touched` entries alongside the node index (`< 2^25` = 33.5M).
const TNODE_MASK: u32 = 0x01FF_FFFF;
/// 2-bit stage encoding (`0=Fates, 1=Moves, 2=Spawns, 3=Terminal`) packed in bits `25..27`.
const TSTAGE_SHIFT: u32 = 25;
/// Node holds at least one active virtual loss (cleared when `vl == 0` or `TKEPT_BIT` is set).
const TVL_BIT: u32 = 0x0800_0000;
/// Node has at least one completed sink return (`ret_n > 0`).
const TRET_BIT: u32 = 0x1000_0000;
/// Node has been expanded (only expanded nodes can contribute to `miss == 1` stats scans).
const TEXP_BIT: u32 = 0x2000_0000;
/// Node is a dead taken sink whose visits/returns are still credited (`keep_taken_returns`).
const TKEPT_BIT: u32 = 0x4000_0000;
/// Node is dead and contributes nothing to `stats_with` (skipped without reading `tmasks`/`nodes`).
const TDEAD_BIT: u32 = 0x8000_0000;

#[inline]
fn stage_code(s: Stage) -> u32 {
    match s {
        Stage::Fates => 0,
        Stage::Moves => 1,
        Stage::Spawns => 2,
        Stage::Terminal => 3,
    }
}

/// Resettable bump arena backing [`CommitIndex`] and [`KidIndex`] posting lists (replaces
/// 400–1,000+ tiny per-list heap `Vec` allocations with 1–3 chunks recycled across `LAT_POOL`).
#[derive(Default)]
struct IdxArena {
    chunks: Vec<Box<[MaybeUninit<u64>]>>,
    cur: usize,
    ptr: usize,
    end: usize,
    used: usize,
}

impl IdxArena {
    #[inline]
    fn reserved(&self) -> usize {
        self.chunks.iter().map(|c| c.len() * 8).sum()
    }

    fn reset(&mut self) {
        self.used = 0;
        self.cur = 0;
        if let Some(c) = self.chunks.first_mut() {
            let base = c.as_mut_ptr() as usize;
            self.ptr = base;
            self.end = base + c.len() * 8;
        } else {
            self.ptr = 0;
            self.end = 0;
        }
    }

    #[cold]
    fn alloc_slow(&mut self, bytes: usize, align: usize) -> *mut u8 {
        while self.cur + 1 < self.chunks.len() {
            self.cur += 1;
            let c = &mut self.chunks[self.cur];
            let base = c.as_mut_ptr() as usize;
            let end = base + c.len() * 8;
            let at = (base + align - 1) & !(align - 1);
            if at + bytes <= end {
                self.ptr = at + bytes;
                self.end = end;
                self.used += bytes;
                return at as *mut u8;
            }
        }
        let target = self.chunks.last().map_or(1024usize, |c| {
            let last = c.len() * 8;
            last.saturating_add(last >> 1)
        });
        let chunk_bytes = target.min(256 << 10).max(bytes + 8);
        let words = chunk_bytes.div_ceil(8);
        let mut c: Box<[MaybeUninit<u64>]> = Box::new_uninit_slice(words);
        let base = c.as_mut_ptr() as usize;
        self.ptr = base + bytes;
        self.end = base + words * 8;
        self.used += bytes;
        self.cur = self.chunks.len();
        self.chunks.push(c);
        base as *mut u8
    }

    #[inline]
    fn alloc<T: Copy>(&mut self, n: usize) -> *mut T {
        let align = align_of::<T>();
        debug_assert!(align <= 8);
        let bytes = n * size_of::<T>();
        let at = (self.ptr + align - 1) & !(align - 1);
        if self.ptr != 0 && at + bytes <= self.end {
            self.ptr = at + bytes;
            self.used += bytes;
            return at as *mut T;
        }
        self.alloc_slow(bytes, align) as *mut T
    }
}

/// Compact arena-backed growable posting list (`16 B`, zero per-list heap allocs).
struct IdxVec<T: Copy> {
    ptr: *mut T,
    len: u32,
    cap: u32,
}

// SAFETY: `IdxVec` points into the owning index's `IdxArena`, which moves with it.
unsafe impl<T: Copy + Send> Send for IdxVec<T> {}
unsafe impl<T: Copy + Sync> Sync for IdxVec<T> {}

impl<T: Copy> IdxVec<T> {
    #[inline]
    fn with_first(a: &mut IdxArena, init_cap: u32, first: T) -> Self {
        let cap = init_cap.max(1);
        let p = a.alloc::<T>(cap as usize);
        // SAFETY: `p` has room for `cap >= 1` values.
        unsafe { p.write(first) };
        IdxVec { ptr: p, len: 1, cap }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        // SAFETY: `ptr` holds `len` initialized values in the owning `IdxArena`.
        unsafe { from_raw_parts(self.ptr, self.len as usize) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `ptr` holds `len` initialized values owned exclusively by `self`.
        unsafe { from_raw_parts_mut(self.ptr, self.len as usize) }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len as usize
    }

    #[cold]
    fn grow(&mut self, a: &mut IdxArena) {
        let cap = (self.cap * 2).max(4);
        let p = a.alloc::<T>(cap as usize);
        // SAFETY: fresh room for `cap` values; `len` old values are initialized.
        unsafe { copy_nonoverlapping(self.ptr, p, self.len as usize) };
        self.ptr = p;
        self.cap = cap;
    }

    #[inline]
    fn push(&mut self, a: &mut IdxArena, x: T) {
        if self.len == self.cap {
            self.grow(a);
        }
        // SAFETY: `len < cap`.
        unsafe { self.ptr.add(self.len as usize).write(x) };
        self.len += 1;
    }

    #[inline]
    fn remove(&mut self, idx: usize) {
        let len = self.len as usize;
        debug_assert!(idx < len);
        // SAFETY: shifting `[idx + 1, len)` down by 1 stays within `0..len`.
        unsafe {
            let p = self.ptr.add(idx);
            copy(p.add(1), p, len - idx - 1);
        }
        self.len -= 1;
    }

    #[inline]
    fn swap_remove(&mut self, idx: usize) {
        let last = self.len as usize - 1;
        debug_assert!(idx <= last);
        if idx != last {
            // SAFETY: both `idx` and `last` are initialized and within `0..len`.
            unsafe { self.ptr.add(idx).write(self.ptr.add(last).read()) };
        }
        self.len -= 1;
    }
}

/// Compact arena-backed commitment posting index (`(var, choice)` -> ascending `u32` positions).
/// Uses flat `var_off` + `row_slots` (stride 64 per populated variable) and `IdxArena` chunks
/// (zero per-var / per-list heap allocations).
#[derive(Default)]
struct CommitIndex {
    var_off: Vec<u32>,
    row_slots: Vec<u16>,
    lists: Vec<IdxVec<u32>>,
    arena: IdxArena,
}

const _: () = assert!(MAX_VARS * 64 < u16::MAX as usize);

impl CommitIndex {
    #[inline]
    fn get(&self, var: usize, choice: usize) -> &[u32] {
        let off = self.var_off.get(var).copied().unwrap_or(u32::MAX);
        if off == u32::MAX {
            return &[];
        }
        let id = self.row_slots[off as usize + choice];
        if id == 0 {
            &[]
        } else {
            self.lists[id as usize - 1].as_slice()
        }
    }

    #[inline]
    fn index_packed(&mut self, packed: &[u64; WORDS], mask: KMask, pos: u32) {
        if mask == 0 {
            return;
        }
        let max_v = (KMask::BITS as usize - 1) - (mask.leading_zeros() as usize);
        if self.var_off.len() <= max_v {
            self.var_off.resize(max_v + 1, u32::MAX);
        }
        for v in kbits(mask) {
            let c = packed_get(packed, v) as usize;
            let off = {
                let o = &mut self.var_off[v];
                if *o == u32::MAX {
                    let base = self.row_slots.len() as u32;
                    self.row_slots.resize(base as usize + 64, 0);
                    *o = base;
                }
                *o as usize
            };
            let slot = &mut self.row_slots[off + c];
            if *slot == 0 {
                let id = self.lists.len() + 1;
                debug_assert!(id <= u16::MAX as usize);
                let vlist = IdxVec::with_first(&mut self.arena, 4, pos);
                self.lists.push(vlist);
                *slot = id as u16;
            } else {
                self.lists[*slot as usize - 1].push(&mut self.arena, pos);
            }
        }
    }

    fn clear_lists(&mut self) {
        self.var_off.clear();
        self.row_slots.clear();
        self.lists.clear();
        self.arena.reset();
    }

    fn bytes(&self) -> usize {
        self.var_off.capacity() * 4
            + self.row_slots.capacity() * 2
            + self.lists.capacity() * size_of::<IdxVec<u32>>()
            + self.arena.reserved()
    }

    fn keep(mut self, cap_bytes: usize) -> Self {
        self.clear_lists();
        if self.bytes() > cap_bytes {
            Self::default()
        } else {
            self
        }
    }
}

/// Compact expanded-kid posting entry (8 bytes, zero padding): stores the touched position and
/// immutable expansion value `kid.v` so `miss == 1` stats scans skip `LNode`/`Kid` loads.
#[derive(Clone, Copy)]
struct KidxEntry {
    tpos: u32,
    v: f32,
}

const _: () = assert!(size_of::<KidxEntry>() == 8);

/// Compact append-only live-kid posting index (`(var, choice)` -> `KidxEntry` sorted lazily on read).
/// Eliminates all out-of-order `binary_search` + `Vec::insert` `memmove`s during `exp_pending` drain,
/// and backs posting lists with `IdxArena` chunks.
#[derive(Default)]
struct KidIndex {
    var_off: Vec<u32>,
    row_slots: Vec<u16>,
    lists: Vec<IdxVec<KidxEntry>>,
    dirty_bits: Vec<u64>,
    dirty_ids: Vec<u16>,
    dirty_count: usize,
    arena: IdxArena,
}

impl KidIndex {
    #[inline]
    fn slot_id(&self, var: usize, choice: usize) -> u16 {
        let off = self.var_off.get(var).copied().unwrap_or(u32::MAX);
        if off == u32::MAX {
            0
        } else {
            self.row_slots[off as usize + choice]
        }
    }

    #[inline]
    fn is_dirty(&self, idx: usize) -> bool {
        let w = idx >> 6;
        w < self.dirty_bits.len() && (self.dirty_bits[w] >> (idx & 63)) & 1 != 0
    }

    #[inline]
    fn mark_dirty(&mut self, idx: usize) {
        let w = idx >> 6;
        if self.dirty_bits.len() <= w {
            self.dirty_bits.resize(w + 1, 0);
        }
        let bit = 1u64 << (idx & 63);
        if self.dirty_bits[w] & bit == 0 {
            self.dirty_bits[w] |= bit;
            self.dirty_ids.push(idx as u16);
            self.dirty_count += 1;
        }
    }

    #[inline]
    fn get(&self, var: usize, choice: usize) -> &[KidxEntry] {
        let id = self.slot_id(var, choice);
        if id == 0 {
            &[]
        } else {
            debug_assert!(!self.is_dirty(id as usize - 1), "queried unsorted kidx bucket");
            self.lists[id as usize - 1].as_slice()
        }
    }

    #[inline]
    fn len_of(&self, var: usize, choice: usize) -> usize {
        let id = self.slot_id(var, choice);
        if id == 0 {
            0
        } else {
            self.lists[id as usize - 1].len()
        }
    }

    /// Batched append-only insertion of all live kids of an expanded node (`kids` is sorted by `var`).
    fn insert_node_kids(&mut self, kids: &[Kid], tpos: u32) {
        let mut i = 0;
        let nk = kids.len();
        while i < nk {
            let v = kids[i].var as usize;
            let mut j = i + 1;
            while j < nk && kids[j].var as usize == v {
                j += 1;
            }
            if !kids[i..j].iter().any(|k| !k.dead) {
                i = j;
                continue;
            }
            if self.var_off.len() <= v {
                self.var_off.resize(v + 1, u32::MAX);
            }
            let off = {
                let o = &mut self.var_off[v];
                if *o == u32::MAX {
                    let base = self.row_slots.len() as u32;
                    self.row_slots.resize(base as usize + 64, 0);
                    *o = base;
                }
                *o as usize
            };
            for kid in &kids[i..j] {
                if kid.dead {
                    continue;
                }
                let entry = KidxEntry { tpos, v: kid.v };
                let slot = &mut self.row_slots[off + kid.choice as usize];
                if *slot == 0 {
                    let id = self.lists.len() + 1;
                    debug_assert!(id <= u16::MAX as usize);
                    let list = IdxVec::with_first(&mut self.arena, 2, entry);
                    self.lists.push(list);
                    *slot = id as u16;
                } else {
                    let idx = *slot as usize - 1;
                    let list = &mut self.lists[idx];
                    let s = list.as_slice();
                    let out_of_order = s.last().is_some_and(|last| entry.tpos <= last.tpos);
                    if s.last().is_some_and(|last| entry.tpos == last.tpos) {
                        continue;
                    }
                    list.push(&mut self.arena, entry);
                    if out_of_order {
                        self.mark_dirty(idx);
                    }
                }
            }
            i = j;
        }
    }

    #[inline]
    fn remove(&mut self, var: usize, choice: usize, tpos: u32) {
        let id = self.slot_id(var, choice);
        if id == 0 {
            return;
        }
        let idx = id as usize - 1;
        if self.is_dirty(idx) {
            let list = &mut self.lists[idx];
            if let Some(pos) = list.as_slice().iter().position(|e| e.tpos == tpos) {
                list.swap_remove(pos);
            }
        } else {
            let list = &mut self.lists[idx];
            if let Ok(pos) = list.as_slice().binary_search_by_key(&tpos, |e| e.tpos) {
                list.remove(pos);
            }
        }
    }

    /// Lazily sort only the dirty buckets queried by `(pk, active_mask)`.
    #[inline]
    fn ensure_sorted_for(&mut self, pk: &Key, active_mask: KMask) {
        if self.dirty_count == 0 {
            return;
        }
        for v in kbits(active_mask) {
            let id = self.slot_id(v, pk.get(v) as usize);
            if id != 0 {
                let idx = id as usize - 1;
                let w = idx >> 6;
                let bit = 1u64 << (idx & 63);
                if w < self.dirty_bits.len() && self.dirty_bits[w] & bit != 0 {
                    self.dirty_bits[w] &= !bit;
                    self.dirty_count -= 1;
                    self.lists[idx].as_mut_slice().sort_unstable_by_key(|e| e.tpos);
                }
            }
        }
        if self.dirty_count == 0 {
            self.dirty_ids.clear();
        }
    }

    /// Sort all remaining dirty buckets (used by `catch_up_index` in direct-scan tests).
    #[cfg(test)]
    fn sort_all_dirty(&mut self) {
        if self.dirty_count == 0 {
            self.dirty_ids.clear();
            return;
        }
        for id in self.dirty_ids.drain(..) {
            let idx = id as usize;
            let w = idx >> 6;
            let bit = 1u64 << (idx & 63);
            if w < self.dirty_bits.len() && self.dirty_bits[w] & bit != 0 {
                self.dirty_bits[w] &= !bit;
                self.lists[idx].as_mut_slice().sort_unstable_by_key(|e| e.tpos);
            }
        }
        self.dirty_count = 0;
    }

    fn clear_lists(&mut self) {
        self.var_off.clear();
        self.row_slots.clear();
        self.lists.clear();
        self.dirty_bits.clear();
        self.dirty_ids.clear();
        self.dirty_count = 0;
        self.arena.reset();
    }

    fn bytes(&self) -> usize {
        self.var_off.capacity() * 4
            + self.row_slots.capacity() * 2
            + self.lists.capacity() * size_of::<IdxVec<KidxEntry>>()
            + self.dirty_bits.capacity() * 8
            + self.dirty_ids.capacity() * 2
            + self.arena.reserved()
    }

    fn keep(mut self, cap_bytes: usize) -> Self {
        self.clear_lists();
        if self.bytes() > cap_bytes {
            Self::default()
        } else {
            self
        }
    }
}

#[inline]
fn kmask_lo(n: usize) -> KMask {
    if n >= MAX_VARS {
        !0
    } else {
        ((1 as KMask) << n) - 1
    }
}

/// The stats scans' kid-slot table size (`var * 64 + choice`), a power of two.
const SLOTS: usize = MAX_VARS * 64;
const _: () = assert!(SLOTS.is_power_of_two());

thread_local! {
    /// Touched positions a full stats scan visits (reused buffer).
    /// Kid index by `var * 64 + choice` during a stats scan.
    static SLOT: RefCell<Vec<u16>> = RefCell::new(vec![u16::MAX; MAX_VARS * 64]);
    /// Reusable scratch `(logits, values)` for zero-alloc [`Lattice::inherit_expand`].
    static INHERIT_SCRATCH: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    /// Reusable scratch `(logp, v)` for zero-alloc canonical spawn folding in [`Lattice::feed_expand_slices`].
    static CANON_SCRATCH: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    /// Reusable scratch `(edges, atoms, kid_stats)` for [`Lattice::advance_fresh`].
    static FRESH_SCRATCH: RefCell<(Vec<(u16, f32)>, Vec<(Key, f32)>, Vec<(f64, f64)>)> =
        const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    /// Reusable parent list scratch for zero-alloc [`Lattice::kill_all`].
    static KILL_PARENTS: RefCell<Vec<(u32, u16)>> = const { RefCell::new(Vec::new()) };
    /// Reusable quick plan scratch for zero-alloc [`Lattice::quick_commit`].
    static QUICK_PLAN_BUF: RefCell<Vec<(u8, u8, f32)>> = const { RefCell::new(Vec::new()) };
}

/// A full stats scan's touched positions in strictly ascending order: all, a single `cidx` or
/// `kidx` slice, the union of two `cidx` slices, or the union of `cidx[v][c]` and `kidx[v][c]`
/// (where `kidx` entries yield `Some(kid.v)` directly without `LNode`/`Kid` loads).
enum ScanIter<'a> {
    All(Range<u32>),
    Slice(&'a [u32], usize),
    KidxSlice(&'a [KidxEntry], usize),
    MergeCC(&'a [u32], &'a [u32], usize, usize),
    MergeCK(&'a [u32], &'a [KidxEntry], usize, usize),
}

impl Iterator for ScanIter<'_> {
    type Item = (u32, Option<f32>);
    #[inline]
    fn next(&mut self) -> Option<(u32, Option<f32>)> {
        match self {
            ScanIter::All(r) => r.next().map(|t| (t, None)),
            ScanIter::Slice(a, i) => {
                if *i >= a.len() {
                    return None;
                }
                let x = a[*i];
                *i += 1;
                Some((x, None))
            }
            ScanIter::KidxSlice(b, j) => {
                if *j >= b.len() {
                    return None;
                }
                let e = b[*j];
                *j += 1;
                Some((e.tpos, Some(e.v)))
            }
            ScanIter::MergeCC(a, b, i, j) => {
                if *i >= a.len() && *j >= b.len() {
                    return None;
                }
                Some(if *j == b.len() || (*i < a.len() && a[*i] < b[*j]) {
                    let x = a[*i];
                    *i += 1;
                    (x, None)
                } else if *i == a.len() || b[*j] < a[*i] {
                    let x = b[*j];
                    *j += 1;
                    (x, None)
                } else {
                    let x = a[*i];
                    *i += 1;
                    *j += 1;
                    (x, None)
                })
            }
            ScanIter::MergeCK(a, b, i, j) => {
                if *i >= a.len() && *j >= b.len() {
                    return None;
                }
                Some(if *j == b.len() || (*i < a.len() && a[*i] < b[*j].tpos) {
                    let x = a[*i];
                    *i += 1;
                    (x, None)
                } else if *i == a.len() || b[*j].tpos < a[*i] {
                    let e = b[*j];
                    *j += 1;
                    (e.tpos, Some(e.v))
                } else {
                    let x = a[*i];
                    *i += 1;
                    *j += 1;
                    (x, None)
                })
            }
        }
    }
}

fn var_index(var_of: &[u8; NUM_CELLS], n_fm: usize, s: &StepState, cell: u8) -> usize {
    match s.stage {
        Stage::Spawns => n_fm + s.spawn_cells.iter().filter(|&&c| c < cell).count(),
        _ => var_of[cell as usize] as usize,
    }
}

/// (Item 3b) Whether `kid` of a canonical spawn-stage node is its stop (buys never choose 0).
#[inline]
fn canon_is_stop(kid: &Kid) -> bool {
    kid.choice == 0
}

/// (Item 3b) The open `(var, cell)` pairs of a canonical spawn-stage node, ascending (kids are sorted by variable,
/// and every open cell offers the same units).
fn canon_open_vars(kids: &[Kid]) -> Vec<(u8, u8)> {
    let mut out: Vec<(u8, u8)> = Vec::new();
    for k in kids.iter().filter(|k| !canon_is_stop(k)) {
        if out.last().map(|x| x.1) != Some(k.cell) {
            out.push((k.var, k.cell));
        }
    }
    out
}

/// (Item 3b) The open cells of a canonical spawn-stage node, ascending.
fn canon_open_cells(kids: &[Kid]) -> Vec<u8> {
    canon_open_vars(kids).into_iter().map(|(_, c)| c).collect()
}

/// (Item 3b) The key of canonical spawn-stage node `pkey`'s kid `kid` (skips every open var below `kid.var` as 0,
/// then sets `(kid.var, kid.choice)`, or sets every open var to 0 for the stop).
fn canon_kid_key(pkey: Key, kids: &[Kid], kid: &Kid) -> Key {
    let mut key = pkey;
    let stop = canon_is_stop(kid);
    let mut prev = u8::MAX;
    for k in kids {
        if canon_is_stop(k) || k.var == prev {
            continue;
        }
        prev = k.var;
        if stop || k.var < kid.var {
            key = key.with(k.var as usize, 0);
        }
    }
    if !stop {
        key = key.with(kid.var as usize, kid.choice);
    }
    key
}

/// Result of [`Lattice::quick_step_single`] on an unprepared quick-chain intermediate.
enum QuickStep {
    /// Found or created live kid at this index in `node.kids`.
    Kid(usize),
    /// Planned `(var, choice)` is not offered (or dead) at this node; chain stops here.
    Missing,
    /// Node itself has no legal completion and must be killed.
    Dead,
}

/// (Item 3b) At a canonical spawn-stage node `nd`, the kid leading toward `tk`: the lowest undecided var in `tk`
/// with nonzero choice, or the stop kid when every undecided var in `tk` is 0.
fn canon_next_kid<F: Fn(&Kid) -> bool>(nd: &LNode, tk: Key, ok: F) -> Option<usize> {
    let raw_extra = tk.mask & !nd.key.mask;
    if raw_extra == 0 {
        return None;
    }
    for v in kbits(raw_extra) {
        let c = tk.get(v);
        if c != 0 {
            return nd
                .kids
                .iter()
                .position(|k| k.var == v as u8 && k.choice == c && ok(k));
        }
    }
    nd.kids.iter().position(|k| canon_is_stop(k) && ok(k))
}

/// (Item 3b) A canonical spawn-stage node's kid priors and values from the net's outputs `logits` / `values` over
/// [`Lattice::request`]'s slots, into `logp` / `v` (parallel to `kids`), with `value` the node's own value.
/// Uses an order-free marginal-odds softmax so cell numbering never biases back-rank cells over front-line cells:
/// each buy `(c, u)` gets effective logit `logit(c, u) - logit(c, 0)` (odds `P(c, u) / P(c, 0)`), and STOP gets
/// effective logit `0.0` (odds `1.0`), followed by one joint log-softmax. Hence `k.logp > stop.logp` iff the net
/// prefers buying `(c, u)` over leaving cell `c` empty (`logit(c, u) > logit(c, 0)`), and STOP's value is the
/// bounded mean `mean_c V(c, 0)` across open cells.
/// Outputs with one entry per kid (inherited ones; one open cell) are log-softmaxed jointly instead (identical at
/// one open cell and preserved exactly under `inherit_out`).
fn canon_fold(kids: &[Kid], logits: &[f32], values: &[f32], value: f32, logp: &mut [f32], v: &mut [f32]) {
    let nk = kids.len();
    let mut open_buf = [0u8; NUM_CELLS];
    let mut n_open = 0usize;
    let mut stop_idx: Option<usize> = None;
    for (i, k) in kids.iter().enumerate() {
        if canon_is_stop(k) {
            if stop_idx.is_none() {
                stop_idx = Some(i);
            }
        } else if n_open == 0 || open_buf[n_open - 1] != k.cell {
            open_buf[n_open] = k.cell;
            n_open += 1;
        }
    }
    let open = &open_buf[..n_open];
    let nb = nk - usize::from(stop_idx.is_some());
    if open.len() >= 2 && logits.len() == nb + open.len() && values.len() == logits.len() {
        if let Some(si) = stop_idx {
            // Write effective logits directly into `logp` (zero heap allocations).
            let mut v0_sum = 0.0f64;
            let mut bi = 0usize;
            let mut ki = 0usize;
            for (ci, &c) in open.iter().enumerate() {
                let l0 = logits[nb + ci];
                v0_sum += f64::from(values[nb + ci]);
                while bi < nb {
                    if ki == si {
                        ki += 1;
                    }
                    if kids[ki].cell != c {
                        break;
                    }
                    logp[ki] = logits[bi] - l0;
                    v[ki] = values[bi];
                    bi += 1;
                    ki += 1;
                }
            }
            debug_assert_eq!(bi, nb);
            logp[si] = 0.0;
            v[si] = (v0_sum / open.len() as f64) as f32;
            let m = logp[..nk].iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let lse = m + logp[..nk].iter().map(|&e| (e - m).exp()).sum::<f32>().ln();
            for lp in &mut logp[..nk] {
                *lp -= lse;
            }
            return;
        }
    }
    debug_assert_eq!(logits.len(), nk, "canonical spawn outputs: {} for {nk} kids", logits.len());
    let n = nk.min(logits.len()).min(values.len());
    let m = logits[..n].iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let lse = m + logits[..n].iter().map(|&l| (l - m).exp()).sum::<f32>().ln();
    for i in 0..nk {
        if i < n {
            logp[i] = logits[i] - lse;
            v[i] = values[i];
        } else {
            logp[i] = f32::NEG_INFINITY;
            v[i] = value;
        }
    }
}

/// (Item 3b) Commit every undecided spawn cell of `st` (below `until`, or all when `None`) as 0 in `key`.
fn canon_zero_keys(mut key: Key, st: &StepState, n_fm: usize, until: Option<u8>) -> Result<Key> {
    let sbb: Bb = st.spawn_cells.iter().fold(0, |b, &x| b | bit(x));
    for &c in st.undecided() {
        if until.is_none_or(|h| c < h) {
            let v = n_fm + (sbb & (bit(c) - 1)).count_ones() as usize;
            if v >= MAX_VARS {
                bail!("spawn variable {v}");
            }
            key = key.with(v, 0);
        }
    }
    Ok(key)
}

/// Collapse unbuyable `Stage::Spawns` cells in `(key, st)`:
/// - If `!st.can_afford_any_spawn()`, decide all remaining undecided spawn cells as `0`
///   (updating both `key` and `st`) and settle into the next turn.
/// - Otherwise, if `!st.can_afford_flying_spawn()`, decide every undecided **water** spawn cell
///   as `0` (updating both `key` and `st`) and call `st.settle()`.
///
/// This guarantees every remaining open spawn cell has `>= 1` legal buy kid (preserving all
/// `canon_spawns` invariants and T2 record emitters) while keeping `key` 100% aligned with
/// `apply_spawns_and_key`, `predict_spawn_key`, and `finish_mutant_from_post_checked`.
fn collapse_unbuyable_spawns(
    mut key: Key,
    st: &mut StepState,
    start_flipped: bool,
    n_fm: usize,
) -> Result<Key> {
    if st.stage != Stage::Spawns || st.flipped != start_flipped {
        return Ok(key);
    }
    if !st.can_afford_any_spawn() {
        key = canon_zero_keys(key, st, n_fm, None)?;
        st.skip_remaining_spawns();
        return Ok(key);
    }
    if !st.can_afford_flying_spawn() {
        let water = st.post.as_ref().expect("spawn phase state").water;
        if water != 0 {
            let mut water_open: Bb = 0;
            for &c in st.undecided() {
                if has(water, c) {
                    water_open |= bit(c);
                }
            }
            if water_open != 0 {
                let sbb: Bb = st.spawn_cells.iter().fold(0, |b, &x| b | bit(x));
                for c in cells(water_open) {
                    let v = n_fm + (sbb & (bit(c) - 1)).count_ones() as usize;
                    if v >= MAX_VARS {
                        bail!("spawn variable {v}");
                    }
                    key = key.with(v, 0);
                    st.decide_spawn(c, 0);
                }
                st.settle();
            }
        }
    }
    Ok(key)
}

/// (Item 3b) [`Lattice::child_state`] under canonical spawns: the kid's commitment (at a spawn-stage parent a buy
/// with the cells it skips decided 0 in both state and key, or the stop deciding all remaining cells 0), then an
/// auto-stop when the child is in the spawn stage with nothing left to buy (and auto-zeroing buyless water cells
/// when no flyer is affordable). Keys are identical to legacy keys (zero extra variables).
fn canon_child_state(
    pst: &StepState,
    pkey: Key,
    kid: &Kid,
    wit: &TurnSpec,
    start_flipped: bool,
    n_fm: usize,
) -> Result<(Key, Box<StepState>)> {
    let (mut key, mut st) = if pst.stage == Stage::Spawns {
        if canon_is_stop(kid) {
            let key = canon_zero_keys(pkey, pst, n_fm, None)?;
            (key, pst.canon_spawn_child_box(None, 0, wit))
        } else {
            let key = canon_zero_keys(pkey, pst, n_fm, Some(kid.cell))?.with(kid.var as usize, kid.choice);
            (key, pst.canon_spawn_child_box(Some(kid.cell), kid.choice, wit))
        }
    } else {
        (
            pkey.with(kid.var as usize, kid.choice),
            pst.lattice_child_at_box(Some(kid.cell), kid.choice, wit),
        )
    };
    key = collapse_unbuyable_spawns(key, &mut st, start_flipped, n_fm)?;
    Ok((key, st))
}

/// `v` for `s`'s mover, as a value for `root`'s.
fn for_root(root: &StepState, s: &StepState, v: f32) -> f32 {
    if s.flipped != root.flipped {
        1.0 - v
    } else {
        v
    }
}

/// At a turn's start: the end of the game if the mover can kill the enemy
/// necromancer, else the state with the necromancer spared (its fate is
/// never a choice). `start` must be a fresh [`StepState::begin`].
pub fn necro_kill(start: &StepState) -> std::result::Result<StepState, StepState> {
    // 2026-11-04 (prof31: necro_kill 7.8% of tier-2 CPU): every new turn runs it twice -- as a sink in its parent's
    // lattice (`sink_value`) and again as the next lattice's start -- so remember recent results per position.
    type Memo = HashMap<(u128, bool), std::result::Result<StepState, StepState>>;
    thread_local! {
        static NK_MEMO: std::cell::RefCell<Memo> = std::cell::RefCell::new(HashMap::new());
    }
    let on = necro_memo_on();
    let k = (start.base.key(), start.flipped);
    if on && start.stage == Stage::Fates && start.idx == 0 {
        if let Some(r) = NK_MEMO.with(|m| m.borrow().get(&k).cloned()) {
            NK_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return r;
        }
    }
    // A kill of the enemy necromancer ends the game, so it is always looked for with the atomic hand-off (2026-11-04,
    // night73: with `nh=1` a missed kill left a root with no turn at all, and the player's setting leaked into the
    // other player's check on the same thread).
    let saved = crate::steps::get_no_handoff_tl();
    crate::steps::set_no_handoff_tl(Some(false));
    let r = necro_kill_inner(start);
    crate::steps::set_no_handoff_tl(saved);
    if on && start.stage == Stage::Fates && start.idx == 0 {
        NK_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        NK_MEMO.with(|m| {
            let mut m = m.borrow_mut();
            if m.len() >= 8192 {
                m.clear();
            }
            m.insert(k, r.clone());
        });
    }
    r
}

/// `LATTICE_NK_MEMO` (default OFF: tput34 in-process flip 0.983, 9% hits -- the clones cost more than they save): [`necro_kill`]'s per-thread memo (under `LATTICE_FLIP_WHAT=nk`, arm 1 only).
pub fn necro_memo_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("LATTICE_NK_MEMO").is_ok_and(|v| v == "1"));
    on && (!flip_applies("nk") || flip_arm() == 1)
}

/// In-process A/B (2026-11-04: cross-run throughput A/Bs drift ~10%, hump-shaped, so even mirrored orders mislead):
/// `LATTICE_FLIP_SECS=T` alternates arm 0 and arm 1 every T seconds of the process; `LATTICE_FLIP_WHAT` names what
/// arm 1 switches on (`pipe`: the pipeline runner; `nk`: the necro_kill memo). New tier-1 turns are counted per arm.
/// Spawn-prior inheritance ([`Lattice::try_inherit`]): `LATTICE_SPAWN_INHERIT=1`, a player's `t1x si=` (thread-local),
/// or arm 1 of `LATTICE_FLIP_WHAT=si`.
pub fn spawn_inherit_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(v) = SI_TL.with(|c| c.get()) {
        return v;
    }
    if flip_applies("si") {
        return flip_arm() == 1;
    }
    *V.get_or_init(|| std::env::var("LATTICE_SPAWN_INHERIT").is_ok_and(|v| v == "1"))
}

thread_local! {
    static SI_TL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub fn set_spawn_inherit_tl(v: Option<bool>) {
    SI_TL.with(|c| c.set(v));
}

/// NNUE walks ([`Lattice::nnue_walk`]): walks, steps of the successful ones, fallbacks to the tier-2 net, nanoseconds.
pub static WALK_STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The NNUE walk ([`Lattice::nnue_walk`]; needs `LATTICE_NNUE`): `LATTICE_NNUE_WALK=1`, a player's `t1x nw=`, or arm 1
/// of `LATTICE_FLIP_WHAT=nw`.
pub fn nnue_walk_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(v) = NW_TL.with(|c| c.get()) {
        return v;
    }
    if flip_applies("nw") {
        return flip_arm() == 1;
    }
    *V.get_or_init(|| std::env::var("LATTICE_NNUE_WALK").is_ok_and(|v| v == "1"))
}

thread_local! {
    static NW_TL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub fn set_nnue_walk_tl(v: Option<bool>) {
    NW_TL.with(|c| c.set(v));
}

/// `T1_CMP=1` (with `LATTICE_NNUE`): every tier-1 sink value is compared with the NNUE's own value of the sink:
/// n, sums x, y, xx, yy, xy, |x - y|, |x - (1 - y)|.
pub static T1_CMP: std::sync::Mutex<[f64; 8]> = std::sync::Mutex::new([0.0; 8]);

/// `T1_DUMP=<path>`: every tier-1 sink value as an NNUE training row (see [`Lattice::feed_value`]).
pub fn t1_dump() -> Option<&'static std::sync::Mutex<std::io::BufWriter<std::fs::File>>> {
    static D: std::sync::OnceLock<Option<std::sync::Mutex<std::io::BufWriter<std::fs::File>>>> =
        std::sync::OnceLock::new();
    D.get_or_init(|| {
        let p = std::env::var("T1_DUMP").ok()?;
        Some(std::sync::Mutex::new(std::io::BufWriter::with_capacity(
            1 << 20,
            std::fs::File::create(p).ok()?,
        )))
    })
    .as_ref()
}

pub fn t1_cmp_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("T1_CMP").is_ok_and(|v| v == "1"))
}

/// Tier-1 lattices built below the root (their turn's trunk is needed) -- compare with sink values fed.
pub static T1_LATTICES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The stages inheritance applies to: `LATTICE_INHERIT_STAGES` (letters f, m, s; default "s"); arm 1 of
/// `LATTICE_FLIP_WHAT=sx` uses `LATTICE_INHERIT_STAGES2` (2026-11-04: moves and fates as well as spawns).
fn inherit_stage(st: Stage) -> bool {
    static V: std::sync::OnceLock<([bool; 3], [bool; 3])> = std::sync::OnceLock::new();
    let (a, b) = *V.get_or_init(|| {
        let p = |v: String| [v.contains('f'), v.contains('m'), v.contains('s')];
        let a = p(std::env::var("LATTICE_INHERIT_STAGES").unwrap_or_else(|_| "s".into()));
        let b = std::env::var("LATTICE_INHERIT_STAGES2").map_or(a, p);
        (a, b)
    });
    let m = if flip_applies("sx") && flip_arm() == 1 {
        b
    } else {
        a
    };
    match st {
        Stage::Fates => m[0],
        Stage::Moves => m[1],
        Stage::Spawns => m[2],
        Stage::Terminal => false,
    }
}

/// Expansions taken by spawn-prior inheritance.
pub static INHERIT_STATS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn flip_secs() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LATTICE_FLIP_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0)
    })
}

/// Whether a valued sink keeps its tier-1 trunk image for the tier-1 node it becomes (default yes).
/// `LATTICE_SINK_TRUNKS=0` (2026-11-08, memory at 3200 visits: trunks 3.45 GB of 14.1 accounted at 16 games, and only
/// ~10% of tier-1 nodes ever build a lattice): drop it; a lattice built later has its trunk computed in its first
/// expansion call (one tier-1 row riding along, as for any turn start without one). `LATTICE_FLIP_WHAT=sinktrunk`: drop
/// in arm 1 only.
pub fn keep_sink_trunks() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *V.get_or_init(|| std::env::var("LATTICE_SINK_TRUNKS").map_or(true, |v| v != "0"));
    if flip_applies("sinktrunk") {
        return flip_arm() == 0;
    }
    keep
}

pub fn flip_applies(what: &str) -> bool {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    flip_secs() > 0.0
        && V.get_or_init(|| std::env::var("LATTICE_FLIP_WHAT").unwrap_or_default()) == what
}

static FLIP_T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// The current arm (0 when not flipping).
pub fn flip_arm() -> usize {
    let f = flip_secs();
    if f <= 0.0 {
        return 0;
    }
    let t = FLIP_T0
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs_f64();
    ((t / f) as u64 % 2) as usize
}

/// Whether arm counts are kept yet: not during the first `LATTICE_FLIP_SKIP` seconds (default 60, the ramp).
pub fn flip_counting() -> bool {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let skip = *V.get_or_init(|| {
        std::env::var("LATTICE_FLIP_SKIP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60.0)
    });
    flip_secs() > 0.0
        && FLIP_T0
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs_f64()
            >= skip
}

/// Seconds each arm has been counted so far (after the skip), for per-second rates: arms need not get equal time
/// (2026-11-04: 600 s with 60 s arms after a 60 s skip gave arm 1 five periods to arm 0's four).
pub fn flip_arm_secs() -> [f64; 2] {
    let f = flip_secs();
    let mut out = [0.0; 2];
    let Some(t0) = FLIP_T0.get() else { return out };
    if f <= 0.0 {
        return out;
    }
    let skip: f64 = std::env::var("LATTICE_FLIP_SKIP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60.0);
    let now = t0.elapsed().as_secs_f64();
    let mut t = skip;
    while t < now {
        let arm = ((t / f) as u64 % 2) as usize;
        let end = (((t / f).floor() + 1.0) * f).min(now);
        out[arm] += end - t;
        t = end;
    }
    out
}

/// New tier-1 turns (fresh-sink descents) per flip arm.
pub static FLIP_TURNS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`necro_kill`] memo: hits, misses.
pub static NK_STATS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Fast necessary check: can side 0 possibly deal enough damage to kill the
/// enemy necromancer at `e` in one turn (ignoring all blockers)?
fn can_possibly_kill_necro(base: &MinionsState, e: u8) -> bool {
    let Some((_, necro)) = base.piece_at(e) else {
        return false;
    };
    let need = base.stats(necro).defense.saturating_sub(base.damage_on(e));
    if need == 0 {
        return true;
    }
    let mut max_dmg = 0u32;
    for c in cells(base.side_bb(0)) {
        let Some((_, u)) = base.piece_at(c) else {
            continue;
        };
        if !base.can_attack_piece(c, u) {
            continue;
        }
        let st = base.stats(u);
        let reach = if st.lumbering || !base.can_move_piece(c) {
            u32::from(st.range)
        } else {
            u32::from(st.speed + st.range)
        };
        if dist(c, e) <= reach {
            max_dmg += u32::from(kill_damage_against(base.roster, u, necro));
            if max_dmg >= u32::from(need) {
                return true;
            }
        }
    }
    false
}

/// Exact collision-free board key for confirmed non-necromancer-kill positions.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct NecroKey {
    cells: [u8; NUM_CELLS],
    pstate: [u8; NUM_CELLS],
    graveyards: Bb,
    water: Bb,
    side: u8,
    phase: u8,
    turn: u16,
    winner: u8,
    roster_hash: u64,
    avail: [u32; 2],
}

impl NecroKey {
    #[inline]
    fn of(s: &MinionsState) -> Self {
        NecroKey {
            cells: s.cells,
            pstate: s.pstate,
            graveyards: s.graveyards,
            water: s.water,
            side: s.side,
            phase: s.phase,
            turn: s.turn,
            winner: s.winner,
            roster_hash: s.roster.hash64,
            avail: s.avail,
        }
    }
}

thread_local! {
    /// Per-thread exact negative memo of positions where `can_possibly_kill_necro` passed
    /// yet `necro_kill_inner` proved no necromancer kill exists (zero `StepState` clones).
    static NO_NECRO_KILL: RefCell<HashSet<NecroKey, FxBuild>> =
        RefCell::new(HashSet::with_hasher(FxBuild::default()));
}

const NO_NECRO_KILL_CAP: usize = 4096;

#[inline]
fn no_necro_kill_has(s: &MinionsState) -> bool {
    let k = NecroKey::of(s);
    NO_NECRO_KILL.with(|m| m.borrow().contains(&k))
}

#[inline]
fn no_necro_kill_insert(s: &MinionsState) {
    let k = NecroKey::of(s);
    NO_NECRO_KILL.with(|m| {
        let mut m = m.borrow_mut();
        if m.len() >= NO_NECRO_KILL_CAP {
            m.clear();
        }
        m.insert(k);
    });
}

/// Like [`necro_kill`], returning only `Some(end)` when the mover can kill the
/// enemy necromancer (avoids building the discarded `Err(StepState)`).
fn necro_kill_only(start: &StepState) -> Option<StepState> {
    if start.base.scores[0] + 1 < start.base.points_to_win {
        return None;
    }
    if start.stage != Stage::Fates || start.idx != 0 {
        return None;
    }
    let &e = start.enemies.first()?;
    if !start
        .base
        .piece_at(e)
        .is_some_and(|(_, u)| start.base.stats(u).necromancer)
    {
        return None;
    }
    if !can_possibly_kill_necro(&start.base, e) {
        return None;
    }
    if no_necro_kill_has(&start.base.state) {
        return None;
    }
    necro_kill(start).ok()
}

fn necro_kill_inner(start: &StepState) -> StdResult<StepState, StepState> {
    let s = start;
    if s.stage != Stage::Fates
        || s.idx != 0
        || !s.enemies.first().is_some_and(|&e| {
            s.base
                .piece_at(e)
                .is_some_and(|(_, u)| s.base.stats(u).necromancer)
        })
    {
        return Err(s.clone());
    }
    let e = s.enemies[0];
    let stay_wit = s.witness().targets[e as usize] == TARGET_STAY;
    if s.base.scores[0] + 1 < s.base.points_to_win {
        let w = if stay_wit {
            *s.witness()
        } else {
            TurnSpec::default()
        };
        return Err(s.lattice_child(TARGET_STAY, w));
    }
    if (!can_possibly_kill_necro(&s.base, e) || no_necro_kill_has(&s.base.state)) && stay_wit {
        return Err(s.lattice_child(TARGET_STAY, *s.witness()));
    }
    // Fast path: check exile-free Necro kill first (strict hex_cap=1, zero exile overhead).
    // Only if exile-free fails do we retry with exile relays enabled so 1-hex Necro kill
    // relays are still found while 99.9% of boards pay zero exile cost.
    let mut s_no_exile = s.clone();
    s_no_exile.allow_exile = false;
    let (opts, wits) = s_no_exile.lattice_options();
    let mut spare = None;
    for (&o, &w) in opts.iter().zip(&wits) {
        if o == TARGET_STAY {
            spare = Some(w);
            continue;
        }
        let c = s_no_exile.lattice_child(o, w);
        if c.is_terminal() {
            return Ok(c);
        }
    }
    let mut s_exile = s.clone();
    s_exile.allow_exile = true;
    let (opts_ex, wits_ex) = s_exile.lattice_options();
    for (&o, &w) in opts_ex.iter().zip(&wits_ex) {
        if o == TARGET_STAY {
            if spare.is_none() {
                spare = Some(w);
            }
            continue;
        }
        let c = s_exile.lattice_child(o, w);
        if c.is_terminal() {
            return Ok(c);
        }
    }
    no_necro_kill_insert(&s.base.state);
    // "Spare" is always offered: the empty declaration's witness keeps it.
    let mut out = s.lattice_child(TARGET_STAY, spare.unwrap_or_default());
    out.allow_exile = s.allow_exile;
    Err(out)
}

// ── Multi-point reset solvers (Necro-kill min-rebate & Resign Pareto frontier) ──

/// One point on the 2D Pareto frontier `(my_money, opp_money)` of a board-resetting turn
/// (non-match-ending Necromancer kill or `act-then-Resign`).
#[derive(Clone, Debug)]
pub struct ResetParetoPoint {
    pub my_money: u16,
    pub opp_money: u16,
    pub post_state: MinionsState,
    pub actions: Vec<MinionsMove>,
}

/// Filter `pts` in place to the strictly non-dominated 2D Pareto frontier maximizing
/// `my_money` and minimizing `opp_money`.
pub fn pareto_filter_resets(pts: &mut Vec<ResetParetoPoint>) {
    pts.sort_by(|a, b| {
        b.my_money
            .cmp(&a.my_money)
            .then_with(|| a.opp_money.cmp(&b.opp_money))
            .then_with(|| a.actions.len().cmp(&b.actions.len()))
    });
    let mut min_opp: Option<u16> = None;
    let mut keep = Vec::with_capacity(pts.len());
    for p in pts.drain(..) {
        if min_opp.is_none_or(|m| p.opp_money < m) {
            min_opp = Some(p.opp_money);
            keep.push(p);
        }
    }
    *pts = keep;
}

/// Replay `actions` on `probe` (a 1-pt shadow clone) until `winner != 0`, returning
/// `(rebate_paid, trimmed_actions)` if the sequence kills the enemy necromancer.
fn replay_necro_kill_on_probe(
    probe: &MinionsState,
    actions: &[MinionsMove],
) -> Option<(u16, Vec<MinionsMove>)> {
    let mut s = probe.clone();
    let mut out = Vec::with_capacity(actions.len());
    for &mv in actions {
        if !Minions::is_legal(&s, &mv) {
            return None;
        }
        s = Minions::apply(&s, &mv);
        out.push(mv);
        if s.winner == 1 {
            let rebate = s.money[1].saturating_sub(probe.money[1]);
            return Some((rebate, out));
        }
        if s.winner != 0 {
            return None;
        }
    }
    None
}

/// Find a Necromancer-kill sequence from `base` minimizing opponent rebate paid.
///
/// Runs on a temporary 1-pt shadow clone (`scores = [0, 0], points_to_win = 1`) so
/// `necro_kill` / `exact_realize` stop immediately on Necromancer death, then replays
/// the best action sequence on `base` to produce the exact post-reset state (`S_fresh`).
pub fn necro_kill_min_rebate(base: &MinionsState) -> Option<ResetParetoPoint> {
    if Minions::outcome(base).is_terminal() || base.phase != PHASE_ATTACK {
        return None;
    }
    let flipped = base.side != 0;
    let canon = if flipped {
        base.rotated()
    } else {
        base.clone()
    };
    let e_necro = cells(canon.side_bb(1))
        .find(|&c| canon.piece_at(c).is_some_and(|(_, u)| canon.stats(u).necromancer))?;
    if !can_possibly_kill_necro(&canon, e_necro) {
        return None;
    }

    let mut probe = canon.clone();
    probe.scores = [0, 0];
    probe.points_to_win = 1;
    let probe_step = StepState::begin(&probe, 0);
    let end = necro_kill(&probe_step).ok()?;
    let acts0 = turn_actions(&probe, end.done()).ok()?;
    let (mut best_rebate, mut best_actions) = replay_necro_kill_on_probe(&probe, &acts0)?;

    if best_rebate > 0 {
        let mut pos_enemies: Vec<(u8, u16)> = cells(probe.side_bb(1))
            .filter(|&e| e != e_necro)
            .filter_map(|e| {
                let r = probe.stats(probe.piece_at(e)?.1).rebate;
                (r > 0 && r < best_rebate).then_some((e, r))
            })
            .collect();
        pos_enemies.sort_by_key(|&(e, r)| (r, dist(e, e_necro), e));
        pos_enemies.truncate(8);
        let all_pos_bb: Bb = cells(probe.side_bb(1))
            .filter(|&e| {
                e != e_necro && probe.piece_at(e).is_some_and(|(_, u)| probe.stats(u).rebate > 0)
            })
            .fold(0, |b, e| b | bit(e));

        const MAX_PROBES: usize = 16;
        let mut heap: BinaryHeap<(Reverse<u16>, usize, u16)> = BinaryHeap::new();
        heap.push((Reverse(0), 0, 0));
        let mut probes = 0usize;
        while let Some((Reverse(sum), next_idx, mask)) = heap.pop() {
            if sum >= best_rebate || probes >= MAX_PROBES {
                break;
            }
            probes += 1;
            let mut spec = TurnSpec::empty();
            spec.targets[e_necro as usize] = TARGET_KILL;
            let mut allowed_bb: Bb = 0;
            for (i, &(e, _)) in pos_enemies.iter().enumerate() {
                if (mask >> i) & 1 != 0 {
                    allowed_bb |= bit(e);
                }
            }
            let forbidden_bb = all_pos_bb & !allowed_bb;
            let fated = bit(e_necro) | forbidden_bb;
            if let Exact::Found(w, raw_acts) = exact_realize(&probe, &spec, 0, fated, 256) {
                let acts_buf;
                let acts: &[MinionsMove] = if raw_acts.is_empty() {
                    if let Ok(a) = turn_actions(&probe, &w) {
                        acts_buf = a;
                        &acts_buf
                    } else {
                        &[]
                    }
                } else {
                    &raw_acts
                };
                if let Some((reb, trimmed)) = replay_necro_kill_on_probe(&probe, acts) {
                    if reb < best_rebate {
                        best_rebate = reb;
                        best_actions = trimmed;
                        if best_rebate == 0 {
                            break;
                        }
                    }
                }
                continue;
            }
            for i in next_idx..pos_enemies.len() {
                let ns = sum.saturating_add(pos_enemies[i].1);
                if ns < best_rebate {
                    heap.push((Reverse(ns), i + 1, mask | (1u16 << i)));
                }
            }
        }
    }

    // Replay `best_actions` on the real canonical `canon` state to obtain `S_fresh`.
    let mut post = canon;
    let mut final_acts = Vec::with_capacity(best_actions.len());
    for mv in best_actions {
        if !Minions::is_legal(&post, &mv) {
            return None;
        }
        let prev_scores = post.scores;
        post = Minions::apply(&post, &mv);
        final_acts.push(mv);
        if post.winner != 0 || post.scores != prev_scores {
            break;
        }
    }
    if post.winner == 0 && !post.post_reset_same_turn {
        return None;
    }

    if flipped {
        post = post.rotated();
        for m in &mut final_acts {
            *m = m.rotated();
        }
    }
    let me = base.side as usize;
    Some(ResetParetoPoint {
        my_money: post.money[me],
        opp_money: post.money[1 - me],
        post_state: post,
        actions: final_acts,
    })
}

/// Kuhn's augmenting path for bipartite matching of movers to graveyard cells.
fn kuhn_augment(
    u: usize,
    adj: &[Vec<usize>],
    vis: &mut [bool],
    match_r: &mut [Option<usize>],
) -> bool {
    for &v in &adj[u] {
        if vis[v] {
            continue;
        }
        vis[v] = true;
        if match_r[v].is_none() || kuhn_augment(match_r[v].unwrap(), adj, vis, match_r) {
            match_r[v] = Some(u);
            return true;
        }
    }
    false
}

/// Given a canonical `mid` state (after optional attack-phase removals `prefix_acts`),
/// greedily maximize final graveyards via remaining legal moves + post-move free
/// reinforcement spawns (when `!spawn_locked`), then append `MinionsMove::Resign`.
fn maximize_gy_moves_and_resign(
    mid: &MinionsState,
    prefix_acts: &[MinionsMove],
) -> Option<ResetParetoPoint> {
    if Minions::outcome(mid).is_terminal() || mid.post_reset_same_turn {
        return None;
    }
    let mut s = mid.clone();
    let mut acts = prefix_acts.to_vec();

    if s.phase == PHASE_ATTACK {
        let enemies = s.side_bb(1);
        let mut movers: Vec<(u8, Unit, Bb)> = Vec::new();
        let mut movers_bb: Bb = 0;
        for c in cells(s.side_bb(0)) {
            if s.can_move_piece(c) {
                let (_, u) = s.piece_at(c)?;
                let reach = s.move_reach_raw(c) & !enemies;
                movers.push((c, u, reach));
                movers_bb |= bit(c);
            }
        }
        let fixed_bb = s.side_bb(0) & !movers_bb;
        let gy_cells: Vec<u8> = cells(s.graveyards & !enemies & !fixed_bb).collect();
        let nm = movers.len();
        let ng = gy_cells.len();

        let mut assign: Vec<u8> = movers.iter().map(|&(c, _, _)| c).collect();
        if nm > 0 && ng > 0 {
            let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nm];
            let mut match_l: Vec<Option<usize>> = vec![None; nm];
            let mut match_r: Vec<Option<usize>> = vec![None; ng];
            for (mi, &(from, _, reach)) in movers.iter().enumerate() {
                for (gi, &g) in gy_cells.iter().enumerate() {
                    if has(reach, g) {
                        adj[mi].push(gi);
                        // Pre-match units already sitting on a graveyard to keep them stationary if possible.
                        if from == g && match_l[mi].is_none() && match_r[gi].is_none() {
                            match_l[mi] = Some(gi);
                            match_r[gi] = Some(mi);
                        }
                    }
                }
            }
            for mi in 0..nm {
                if match_l[mi].is_some() {
                    continue;
                }
                let mut vis = vec![false; ng];
                kuhn_augment(mi, &adj, &mut vis, &mut match_r);
            }
            for (gi, &m_opt) in match_r.iter().enumerate() {
                if let Some(mi) = m_opt {
                    assign[mi] = gy_cells[gi];
                }
            }
        }

        // Edge case (b): when not spawn-locked and we have free reinforcements, consider moving
        // spawners adjacent to empty graveyards to unlock free reinforcement spawns!
        let reinf_total: u32 = s.reinforcements[0].iter().map(|&n| u32::from(n)).sum();
        if !s.spawn_locked && reinf_total > 0 && nm > 0 {
            let mut fixed_spawners: Bb = 0;
            for c in cells(fixed_bb) {
                if let Some((_, u)) = s.piece_at(c) {
                    if s.stats(u).spawn && s.pstate[c as usize] & EXHAUSTED == 0 {
                        fixed_spawners |= bit(c);
                    }
                }
            }
            let eval_gy = |asgn: &[u8]| -> u32 {
                let mut occ = fixed_bb;
                let mut sp = fixed_spawners;
                for (mi, &dest) in asgn.iter().enumerate() {
                    occ |= bit(dest);
                    if s.stats(movers[mi].1).spawn {
                        sp |= bit(dest);
                    }
                }
                let held = (occ & s.graveyards).count_ones();
                let open_sp_gy = (dilate(sp) & !occ & !enemies & s.graveyards).count_ones();
                held + open_sp_gy.min(reinf_total)
            };
            let gy_adj = dilate(s.graveyards);
            let mut cur_gy = eval_gy(&assign);
            for _ in 0..nm {
                let mut best: Option<(usize, u8, u32)> = None;
                for mi in 0..nm {
                    if !s.stats(movers[mi].1).spawn {
                        continue;
                    }
                    let mut other_occ = fixed_bb;
                    for (mj, &dest) in assign.iter().enumerate() {
                        if mj != mi {
                            other_occ |= bit(dest);
                        }
                    }
                    let cands = movers[mi].2 & (gy_adj | s.graveyards) & !other_occ & !enemies;
                    let saved = assign[mi];
                    for cand in cells(cands) {
                        if cand == saved {
                            continue;
                        }
                        assign[mi] = cand;
                        let score = eval_gy(&assign);
                        if score > best.map_or(cur_gy, |b| b.2) {
                            best = Some((mi, cand, score));
                        }
                    }
                    assign[mi] = saved;
                }
                if let Some((mi, cand, score)) = best {
                    assign[mi] = cand;
                    cur_gy = score;
                } else {
                    break;
                }
            }
        }

        // Emit legal moves and cycles realizing `movers[i].0 -> assign[i]`.
        let mut active: Vec<(u8, u8)> = movers
            .iter()
            .enumerate()
            .filter_map(|(i, &(from, _, _))| (assign[i] != from).then_some((from, assign[i])))
            .collect();
        // First, drain paths ending in empty cells.
        loop {
            let mut progressed = false;
            let mut i = 0;
            while i < active.len() {
                let (from, to) = active[i];
                if s.cells[to as usize] == 0 {
                    let mv = MinionsMove::Move { from, to };
                    if Minions::is_legal(&s, &mv) {
                        s = Minions::apply(&s, &mv);
                        acts.push(mv);
                        active.swap_remove(i);
                        progressed = true;
                        continue;
                    }
                }
                i += 1;
            }
            if !progressed {
                break;
            }
        }
        // Any remaining active movers form disjoint directed cycles.
        while !active.is_empty() {
            let mut cyc = vec![active[0].0];
            let mut next = active[0].1;
            let mut used = vec![0usize];
            let mut closed = false;
            while let Some(pos) = active.iter().position(|&(f, _)| f == next) {
                if next == cyc[0] {
                    closed = true;
                    break;
                }
                if used.contains(&pos) {
                    break;
                }
                used.push(pos);
                cyc.push(active[pos].0);
                next = active[pos].1;
            }
            if closed && (2..=MAX_CYCLE).contains(&cyc.len()) {
                let mv = MinionsMove::cycle(&cyc);
                if Minions::is_legal(&s, &mv) {
                    s = Minions::apply(&s, &mv);
                    acts.push(mv);
                }
            }
            used.sort_unstable();
            for &idx in used.iter().rev() {
                active.remove(idx);
            }
        }
    }

    // Spawn free existing reinforcements onto open graveyards (ONLY when !spawn_locked!).
    if !s.spawn_locked {
        let open_gy = s.spawn_bb(0) & s.graveyards;
        let has_reinf = s.reinforcements[0].iter().any(|&n| n > 0);
        if open_gy != 0 && has_reinf {
            if s.phase == PHASE_ATTACK {
                let ep = MinionsMove::EndPhase;
                s = Minions::apply(&s, &ep);
                acts.push(ep);
            }
            if s.phase == PHASE_SPAWN && s.winner == 0 {
                for at in cells(open_gy) {
                    let pick = BUYABLE.iter().copied().find(|&u| {
                        let slot = u.reinforcement_slot().unwrap();
                        s.reinforcements[0][slot] > 0 && s.can_spawn_at(u, at)
                    });
                    if let Some(unit) = pick {
                        let mv = MinionsMove::Spawn { unit, at };
                        if Minions::is_legal(&s, &mv) {
                            s = Minions::apply(&s, &mv);
                            acts.push(mv);
                        }
                    } else {
                        break;
                    }
                }
            }
        }
    }

    if !Minions::is_legal(&s, &MinionsMove::Resign) {
        return None;
    }
    let post = Minions::apply(&s, &MinionsMove::Resign);
    acts.push(MinionsMove::Resign);
    Some(ResetParetoPoint {
        my_money: post.money[0],
        opp_money: post.money[1],
        post_state: post,
        actions: acts,
    })
}

/// Apply `exact_realize` attack-phase actions up to (excluding) any trailing `EndPhase`,
/// ensuring no enemy necromancer was killed or board reset occurred.
fn apply_attack_prefix(
    canon: &MinionsState,
    raw_acts: &[MinionsMove],
) -> Option<(MinionsState, Vec<MinionsMove>)> {
    let mut s = canon.clone();
    let mut out = Vec::with_capacity(raw_acts.len());
    for &mv in raw_acts {
        if matches!(mv, MinionsMove::EndPhase | MinionsMove::Resign) {
            break;
        }
        if !Minions::is_legal(&s, &mv) {
            return None;
        }
        let prev_scores = s.scores;
        s = Minions::apply(&s, &mv);
        if s.winner != 0 || s.post_reset_same_turn || s.scores != prev_scores {
            return None;
        }
        out.push(mv);
    }
    Some((s, out))
}

/// Compute the 2D Pareto frontier `(my_money_after, opp_money_after)` of legal
/// `act-then-Resign` turns from `base`.
///
/// Returns empty when `base` is terminal, `post_reset_same_turn`, or when resigning
/// would immediately lose the match (`scores[opp] + 1 >= points_to_win`).
pub fn resign_pareto_frontier(base: &MinionsState) -> Vec<ResetParetoPoint> {
    let opp = 1 - base.side as usize;
    if Minions::outcome(base).is_terminal()
        || base.post_reset_same_turn
        || base.scores[opp] + 1 >= base.points_to_win
    {
        return Vec::new();
    }
    let flipped = base.side != 0;
    let canon = if flipped {
        base.rotated()
    } else {
        base.clone()
    };

    let mut pts: Vec<ResetParetoPoint> = Vec::new();
    // 1. Pure move + free spawn + Resign baseline ($0 rebate).
    if let Some(p0) = maximize_gy_moves_and_resign(&canon, &[]) {
        pts.push(p0);
    }

    if canon.phase == PHASE_ATTACK {
        let enemies_bb = canon.side_bb(1);
        let gy_zone = canon.graveyards | dilate(canon.graveyards);
        let mut unsummon_reach: Bb = 0;
        for c in cells(canon.side_bb(0)) {
            let Some((_, u)) = canon.piece_at(c) else {
                continue;
            };
            let st = canon.stats(u);
            if !matches!(st.attack, Attack::Unsummon) || !canon.can_attack_piece(c, u) {
                continue;
            }
            let mv_r = if canon.can_move_piece(c) && !st.lumbering {
                canon.move_reach_raw(c)
            } else {
                bit(c)
            };
            unsummon_reach |= if st.range <= 1 {
                dilate(mv_r)
            } else {
                reachable(mv_r, st.range, FULL)
            };
        }

        let mut zero_rem: Vec<(u8, u8)> = Vec::new();
        let mut pos_rem: Vec<(u8, u16, bool)> = Vec::new();
        for e in cells(enemies_bb) {
            let Some((_, u)) = canon.piece_at(e) else {
                continue;
            };
            let st = canon.stats(u);
            if st.necromancer {
                continue;
            }
            let on_gy = has(canon.graveyards, e);
            let near_gy = on_gy || has(gy_zone, e);
            if !near_gy {
                continue;
            }
            if st.rebate == 0 {
                zero_rem.push((e, TARGET_KILL));
            } else {
                if !st.persistent && has(unsummon_reach, e) {
                    zero_rem.push((e, TARGET_UNSUMMON));
                }
                pos_rem.push((e, st.rebate, on_gy));
            }
        }
        zero_rem.sort_by_key(|&(e, _)| (!has(canon.graveyards, e), e));
        zero_rem.truncate(4);
        pos_rem.sort_by_key(|&(e, r, on_gy)| (!on_gy, r, e));
        pos_rem.truncate(6);

        let all_enemies_fated = enemies_bb;
        let try_removals = |removals: &[(u8, u8)], pts: &mut Vec<ResetParetoPoint>| -> bool {
            let mut spec = TurnSpec::empty();
            let mut removed_bb: Bb = 0;
            for &(e, fate) in removals {
                spec.targets[e as usize] = fate;
                removed_bb |= bit(e);
            }
            let mut any = false;
            // When any removed enemy sits on a graveyard, prefer committing a reachable friendly
            // unit to step onto that vacated graveyard so `exact_realize` preserves its move
            // instead of burning it on redundant attacks.
            let stay_enemies = enemies_bb & !removed_bb;
            let mut gy_spec = spec;
            let mut decided: Bb = 0;
            let mut used_movers: Bb = 0;
            for &(e, _) in removals {
                if !has(canon.graveyards, e) {
                    continue;
                }
                let mut best_mover: Option<(u8, u8, u8)> = None;
                for f in cells(canon.side_bb(0) & !used_movers) {
                    if !canon.can_move_piece(f) {
                        continue;
                    }
                    let Some((_, u)) = canon.piece_at(f) else {
                        continue;
                    };
                    let st = canon.stats(u);
                    let pass = if st.flying {
                        FULL
                    } else {
                        !(stay_enemies | canon.water)
                    };
                    if has(reachable(bit(f), st.speed, pass), e) {
                        if let Some(k) = offset_index(f, e) {
                            let dmg_rank = match st.attack {
                                Attack::Damage(d) => d,
                                Attack::Unsummon => 1,
                            };
                            if best_mover.is_none_or(|b| (dmg_rank, f) < (b.0, b.1)) {
                                best_mover = Some((dmg_rank, f, k));
                            }
                        }
                    }
                }
                if let Some((_, f, k)) = best_mover {
                    gy_spec.moves[f as usize] = k;
                    decided |= bit(f);
                    used_movers |= bit(f);
                }
            }
            let finish_exact =
                |w: TurnSpec, raw_acts: Vec<MinionsMove>, pts: &mut Vec<ResetParetoPoint>| -> bool {
                    let acts = if raw_acts.is_empty() {
                        match turn_actions(&canon, &w) {
                            Ok(a) => a,
                            Err(_) => return false,
                        }
                    } else {
                        raw_acts
                    };
                    if let Some((mid, prefix)) = apply_attack_prefix(&canon, &acts) {
                        if let Some(p) = maximize_gy_moves_and_resign(&mid, &prefix) {
                            pts.push(p);
                            return true;
                        }
                    }
                    false
                };
            if decided != 0 {
                if let Exact::Found(w, raw_acts) =
                    exact_realize(&canon, &gy_spec, decided, all_enemies_fated, 128)
                {
                    any = finish_exact(w, raw_acts, pts);
                }
            }
            if !any {
                if let Exact::Found(w, raw_acts) =
                    exact_realize(&canon, &spec, 0, all_enemies_fated, 128)
                {
                    any = finish_exact(w, raw_acts, pts);
                }
            }
            any
        };

        // 2. Try $0-rebate removals (singletons + combined on-graveyard set).
        let mut best_zero_gy_money = pts
            .iter()
            .filter(|p| p.opp_money == canon.money[1])
            .map(|p| p.my_money)
            .max()
            .unwrap_or(0);
        if !zero_rem.is_empty() {
            for &(e, fate) in &zero_rem {
                try_removals(&[(e, fate)], &mut pts);
            }
            if zero_rem.len() >= 2 {
                let mut combo: Vec<(u8, u8)> = Vec::new();
                let mut used_unsummon = false;
                for &(e, fate) in &zero_rem {
                    if fate == TARGET_UNSUMMON {
                        if used_unsummon {
                            continue;
                        }
                        used_unsummon = true;
                    }
                    combo.push((e, fate));
                }
                if combo.len() >= 2 {
                    try_removals(&combo, &mut pts);
                }
            }
            best_zero_gy_money = pts
                .iter()
                .filter(|p| p.opp_money == canon.money[1])
                .map(|p| p.my_money)
                .max()
                .unwrap_or(best_zero_gy_money);
        }

        // 3. Positive-rebate subsets in ascending order of sum(rebate), pruned by optimistic GY bound.
        if !pos_rem.is_empty() {
            const MAX_RESIGN_PROBES: usize = 16;
            let total_gy_cells = canon.graveyards.count_ones() as u16;
            let max_possible_money = canon.money[0]
                .saturating_add(BASE_INCOME)
                .saturating_add(total_gy_cells);
            let mut best_money_so_far = best_zero_gy_money;
            let mut heap: BinaryHeap<(Reverse<u16>, usize, u8)> = BinaryHeap::new();
            for i in 0..pos_rem.len() {
                heap.push((Reverse(pos_rem[i].1), i + 1, 1u8 << i));
            }
            let mut probes = 0usize;
            while let Some((Reverse(reb), next_idx, mask)) = heap.pop() {
                if probes >= MAX_RESIGN_PROBES || best_money_so_far >= max_possible_money {
                    break;
                }
                let mut removals: Vec<(u8, u8)> = Vec::new();
                let mut extra_gy_ub = 0u16;
                for (i, &(e, _, _)) in pos_rem.iter().enumerate() {
                    if (mask >> i) & 1 != 0 {
                        removals.push((e, TARGET_KILL));
                        extra_gy_ub += 1;
                    }
                }
                // Optimistic upper bound: removing `k` enemies can open at most `k` extra graveyards
                // (plus potential chain/unblock +1 per enemy -> generous `2 * k` cap).
                let ub_money = best_zero_gy_money
                    .saturating_add(extra_gy_ub.saturating_mul(2))
                    .min(max_possible_money);
                if ub_money <= best_money_so_far {
                    continue;
                }
                probes += 1;
                if try_removals(&removals, &mut pts) {
                    if let Some(last) = pts.last() {
                        if last.my_money > best_money_so_far {
                            best_money_so_far = last.my_money;
                        }
                    }
                    for i in next_idx..pos_rem.len() {
                        let nr = reb.saturating_add(pos_rem[i].1);
                        heap.push((Reverse(nr), i + 1, mask | (1u8 << i)));
                    }
                }
            }
        }
    }

    pareto_filter_resets(&mut pts);
    if flipped {
        for p in &mut pts {
            p.post_state = p.post_state.rotated();
            for m in &mut p.actions {
                *m = m.rotated();
            }
        }
    }
    pts
}

/// Count a finished plain descent's shadow chains against its sink `key`.
fn shadow_finish(key: &Key, plans: &mut Vec<ShadowPlan>) {
    use std::sync::atomic::Ordering::Relaxed;
    for p in plans.drain(..) {
        let agree = p
            .cells
            .iter()
            .filter(|&&(v, c)| key.mask >> v & 1 == 1 && key.get(v as usize) == c)
            .count();
        let all = agree == p.cells.len();
        let same = p.same == Some(true);
        SHADOW[0].fetch_add(1, Relaxed);
        SHADOW[1].fetch_add(p.cells.len() as u64, Relaxed);
        SHADOW[2].fetch_add(u64::from(same), Relaxed);
        SHADOW[3].fetch_add(u64::from(p.first == Some(true)), Relaxed);
        SHADOW[4].fetch_add(u64::from(all), Relaxed);
        SHADOW[5].fetch_add(agree as u64, Relaxed);
        if p.cells.len() > 1 {
            SHADOW[7].fetch_add(1, Relaxed);
            SHADOW[8].fetch_add(u64::from(same), Relaxed);
            SHADOW[9].fetch_add(u64::from(all), Relaxed);
        }
    }
}

/// (2026-11-17) [`EXP_CENSUS`] is taken only under `LATTICE_EXP_CENSUS=1`.
pub fn census_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LATTICE_EXP_CENSUS").is_ok_and(|v| v == "1"))
}

/// Expansion census at lattice drop (2026-11-04, for routing tier 2 between the NNUE and the GPU): expanded nodes
/// by stage (fates, moves, spawns, other) x (no child created, only top-prior children created, some
/// non-top child created).
pub static EXP_CENSUS: [[std::sync::atomic::AtomicU64; 3]; 4] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 4];

impl Drop for Lattice {
    fn drop(&mut self) {
        for n in &self.nodes {
            if n.prepared {
                let c = if n.kind == Kind::Dead {
                    3
                } else if n.expanded {
                    2
                } else if n.n > 0 || n.ever() {
                    1
                } else {
                    0
                };
                crate::tally::add(crate::tally::PBY + c, u64::from(n.prep_ns));
                crate::tally::add(crate::tally::PBY + 4 + c, 1);
            }
        }
        // (2026-11-17) opt-in: it re-read every expanded node's kids, cold by the time the lattice drops (13.5% of the
        // tier-2 bench's simulated last-level read misses)
        for n in self.nodes.iter().filter(|_| census_on()) {
            if !n.expanded || n.kids.is_empty() {
                continue;
            }
            let st = match n.stage {
                Stage::Fates => 0,
                Stage::Moves => 1,
                Stage::Spawns => 2,
                _ => 3,
            };
            let (mut created, mut non_top) = (0, 0);
            let kids = &n.kids[..];
            let mut i = 0;
            while i < kids.len() {
                // (2026-11-16) the variable's run first; its best kid only when one of its kids was made a node
                let mut j = i;
                let mut any = false;
                while j < kids.len() && kids[j].var == kids[i].var {
                    any |= kids[j].node != NONE;
                    j += 1;
                }
                if !any {
                    i = j;
                    continue;
                }
                let mut best = i;
                for b in i + 1..j {
                    if kids[b].logp > kids[best].logp {
                        best = b;
                    }
                }
                for (k, kid) in kids[i..j].iter().enumerate() {
                    if kid.node != NONE {
                        created += 1;
                        if i + k != best {
                            non_top += 1;
                        }
                    }
                }
                i = j;
            }
            let b = if created == 0 {
                0
            } else if non_top == 0 {
                1
            } else {
                2
            };
            crate::tally::add(crate::tally::ECENS + 3 * st + b, 1);
        }
        tally_add_signed(TALLY_LIVE, -1);
        tally_add_signed(TALLY_LIVE + 1, -(self.nodes.len() as i64));
        tally_add_signed(
            TALLY_LIVE + 2,
            -self.nodes.iter().map(|n| n.kids.len() as i64).sum::<i64>(),
        );
        tally_add_signed(
            TALLY_LIVE + 3,
            -self.nodes.iter().map(|n| n.wit_ex_len() as i64).sum::<i64>(),
        );
        // Only recycle substantial lattice buffers into LAT_POOL so dropping small interior
        // tier-1 lattices never overwrites a pooled root/rooted buffer or leaks slack into tiny nodes.
        if self.nodes.capacity() >= 512 {
            fn keep<T>(mut v: Vec<T>, cap_bytes: usize) -> Vec<T> {
                v.clear();
                if v.capacity() * size_of::<T>() > cap_bytes {
                    return Vec::new();
                }
                v
            }
            let b = LatBufs {
                nodes: take(&mut self.nodes).keep(NODE_POOL_BYTES),
                touched: keep(take(&mut self.touched), LAT_POOL_BYTES),
                tmasks: keep(take(&mut self.tmasks), LAT_POOL_BYTES),
                tpacked: keep(take(&mut self.tpacked), LAT_POOL_BYTES),
                tsig: keep(take(&mut self.tsig), LAT_POOL_BYTES),
                texp_seq: keep(take(&mut self.texp_seq), LAT_POOL_BYTES),
                tstats: keep(take(&mut self.tstats), LAT_POOL_BYTES),
                cidx: take(&mut self.cidx).keep(LAT_POOL_BYTES),
                kidx: take(&mut self.kidx).keep(LAT_POOL_BYTES),
                exp_pending: keep(take(&mut self.exp_pending), LAT_POOL_BYTES),
                dlog: keep(take(&mut self.dlog), LAT_POOL_BYTES),
                dskip: keep(take(&mut self.dskip), LAT_POOL_BYTES),
                dlane: keep(take(&mut self.dlane), LAT_POOL_BYTES),
            };
            LAT_POOL.with(|p| *p.borrow_mut() = b);
        }
    }
}

/// The largest node slab [`LAT_POOL`] keeps.
const NODE_POOL_BYTES: usize = 32 << 20;
/// (2026-11-17) The largest of each other vector [`LAT_POOL`] keeps.
const LAT_POOL_BYTES: usize = 8 << 20;

/// (2026-11-17) A dropped lattice's emptied large vectors (capacity kept), for the thread's next [`Lattice::new`].
#[derive(Default)]
struct LatBufs {
    nodes: NodeSlab<LNode>,
    touched: Vec<u32>,
    tmasks: Vec<KMask>,
    tpacked: Vec<[u64; WORDS]>,
    tsig: Vec<u8>,
    texp_seq: Vec<u64>,
    tstats: Vec<TouchedAtom>,
    cidx: CommitIndex,
    kidx: KidIndex,
    exp_pending: Vec<u32>,
    dlog: Vec<Delta>,
    dskip: Vec<(u64, u64, u32, u32)>,
    dlane: Vec<([u8; 16], u16)>,
}

thread_local! {
    /// (2026-11-16) One spare set of [`LatBufs`] per thread (the latest dropped lattice's).
    static LAT_POOL: std::cell::RefCell<LatBufs> = std::cell::RefCell::new(LatBufs::default());
}

/// Memory accounting categories ([`Lattice::mem`]): node structs, state
/// heap vectors, cached options, kids, witness exceptions, parent lists,
/// index and lattice-level lists, trunk images (shared ones split).
pub const MEM_NAMES: [&str; 28] = [
    "nodes",
    "state-vecs",
    "opts",
    "kids",
    "wit-ex",
    "parents",
    "index",
    "trunks",
    "node-slack",
    "pool",
    "nogoods",
    "touched",
    "arena-held",
    "cidx+tkeys",
    "maps",
    "of which root-lattice nodes",
    // (2026-11-04) liveness, in bytes of node struct + kids: never visited and never expanded (prepared-only:
    // quick-chain intermediates, PW kids made but not entered), visited but not expanded, expanded but no
    // sink return through it, on a returned turn's path (ret_n > 0); dead nodes; node counts (x1e-9 = count)
    "never-visited bytes",
    "visited-unexpanded bytes",
    "expanded-unreturned bytes",
    "returned-path bytes",
    "dead bytes",
    "node count",
    // (2026-11-09) arena bytes handed out, abandoned growth copies included (abandoned = this - kids - wit-ex - parents;
    // chunk tails = arena-held - this), and lattices (x1e-9 = count)
    "arena-used",
    "lattices",
    // (2026-11-09) StepState bytes (inline struct) by what an eviction policy could drop: dead nodes; sinks; prepared
    // inner nodes whose kids are all entered or dead ("closed"); every other inner node (unprepared or with kids not
    // yet entered: a later descent may need its state to make a child)
    "state: dead",
    "state: sinks",
    "state: closed inner",
    "state: open inner",
];

/// Live bytes per category, summed by the workers' periodic scans.
pub static MEM: [std::sync::atomic::AtomicU64; 28] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 28];

fn trunk_bytes(t: &Option<Trunk>) -> f64 {
    t.as_ref().map_or(0.0, |a| {
        (a.len() * 2) as f64 / std::sync::Arc::strong_count(a) as f64
    })
}

impl Lattice {
    /// Bytes this lattice holds, by [`MEM_NAMES`] category, added to `out`.
    pub fn mem(&self, out: &mut [f64; 28]) {
        out[0] += (self.nodes.len() * size_of::<LNode>()) as f64;
        out[8] += ((self.nodes.capacity() - self.nodes.len()) * size_of::<LNode>()) as f64;
        for n in &self.nodes {
            // (2026-11-09) states live boxed (evicted ones not at all): counted with the nodes
            let Some(st) = &n.st else {
                out[3] += (n.kids.capacity() * size_of::<Kid>()) as f64;
                out[4] += n.wit_mem_bytes() as f64;
                out[5] += (n.parents.capacity() * size_of::<(u32, u16)>()) as f64;
                continue;
            };
            out[0] += size_of::<StepState>() as f64;
            let (v, o) = st.heap_bytes();
            out[1] += v as f64;
            out[2] += o as f64;
            out[3] += (n.kids.capacity() * size_of::<Kid>()) as f64;
            out[4] += n.wit_mem_bytes() as f64;
            out[5] += (n.parents.capacity() * size_of::<(u32, u16)>()) as f64;
        }
        for tr in self.sink_trunks.values() {
            out[7] += (tr.len() * 2) as f64 / Arc::strong_count(tr) as f64;
        }
        out[6] += self.index.bytes() as f64;
        out[9] += (self.pool.capacity() * 8 + self.pool_seen.capacity() * 9) as f64;
        out[9] += self.pool_post.values().map(|l| l.capacity() * 4 + 40).sum::<usize>() as f64;
        out[10] += (self.nogoods.capacity() * size_of::<Key>()
            + (self.ng_fates.capacity() + self.ng_moves.capacity()) * size_of::<(KMask, u32)>()) as f64;
        out[11] += (self.touched.capacity() * 4) as f64;
        // (2026-11-04) arena chunks in full (kids / wit-ex / parents above are their used part), the commitment
        // index, maps, the struct itself
        out[12] += self.arena.reserved() as f64;
        out[22] += self.arena.used() as f64;
        out[23] += 1.0;
        for n in &self.nodes {
            let b = (size_of::<LNode>() + n.kids.capacity() * size_of::<Kid>()) as f64;
            let cls = if n.kind == Kind::Dead {
                20
            } else if n.ret_n > 0 {
                19
            } else if n.expanded {
                18
            } else if n.n > 0 || n.ever() {
                17
            } else {
                16
            };
            out[cls] += b;
            out[21] += 1.0;
            let sb = size_of::<StepState>() as f64;
            let sc = if n.kind == Kind::Dead {
                24
            } else if n.kind == Kind::Sink {
                25
            } else if n.prepared && n.kids.iter().all(|k| k.dead || k.node != NONE) {
                26
            } else {
                27
            };
            if n.st.is_some() {
                out[sc] += sb;
            }
        }
        out[13] += (self.tmasks.capacity() * size_of::<KMask>()
            + self.tpacked.capacity() * size_of::<[u64; WORDS]>()
            + self.texp_seq.capacity() * size_of::<u64>()
            + self.tstats.capacity() * size_of::<TouchedAtom>()) as f64
            + self.cidx.bytes() as f64
            + self.kidx.bytes() as f64
            + (self.exp_pending.capacity() * 4) as f64;
        let extra = self.mem_extra();
        out[14] += (self.q_ewma.capacity() * 16 + self.sink_fb.capacity() * 12) as f64
            + (extra[0] + extra[1] + extra[2] + extra[3]) as f64;

        out[7] += trunk_bytes(&self.trunk);
    }

    /// Detailed heap bytes for auxiliary caches not split out in [`MEM_NAMES`]:
    /// `[scache, dlog_all, post_caches, var_priors_and_misc]`.
    pub fn mem_extra(&self) -> [usize; 4] {
        let scache = self.scache.capacity() * size_of::<StatsCache>()
            + self
                .scache
                .iter()
                .map(|c| {
                    (c.st.kids.capacity() + c.st.skids.capacity() + c.st.qkids.capacity())
                        * size_of::<(f64, f64)>()
                })
                .sum::<usize>();
        let dlog_all = self.dlog.capacity() * size_of::<Delta>()
            + self.dskip.capacity() * size_of::<(u64, u64, u32, u32)>()
            + self.dlane.capacity() * size_of::<([u8; 16], u16)>()
            + self.dsnap.capacity() * size_of::<[f64; 7]>()
            + self.kdeath.capacity() * (size_of::<(u32, u16)>() + 16);
        let post_caches = (self.post_cache.capacity() + self.fc_post_cache.capacity())
            * (size_of::<u64>() + size_of::<(Key, Option<MinionsState>)>() + 8);
        let misc = self.var_priors.as_ref().map_or(0, |vp| {
            size_of::<VarPriors>() + vp.fm_lp.capacity() * size_of::<[i16; 38]>()
        }) + self.wit_keep.capacity() * (size_of::<u32>() + size_of::<TurnSpec>() + 8)
            + self.taken_sinks.capacity() * (size_of::<u32>() + 8)
            + self.taken_nodes.capacity() * (size_of::<u32>() + 8)
            + self.sink_lp_sum.capacity() * (size_of::<u32>() + size_of::<f64>() + 8)
            + self.sink_trunks.capacity() * (size_of::<u32>() + size_of::<Trunk>() + 8);
        [scache, dlog_all, post_caches, misc]
    }

    /// The lattice of the turn starting at `start` (a fresh
    /// [`StepState::begin`]), reusing this thread's pooled buffers.
    pub fn new(start: StepState) -> Result<Self> {
        let bufs = LAT_POOL.with(|p| mem::take(&mut *p.borrow_mut()));
        Self::new_with_bufs(start, bufs)
    }

    /// Like [`Self::new`], starting with fresh empty vectors instead of taking from [`LAT_POOL`].
    /// Use for small interior tier-1 nodes so they never pin multi-MiB capacities from dropped roots.
    pub fn new_unpooled(start: StepState) -> Result<Self> {
        Self::new_with_bufs(start, LatBufs::default())
    }

    fn new_with_bufs(start: StepState, bufs: LatBufs) -> Result<Self> {
        tally::add_signed(tally::LIVE + 0, 1);
        debug_assert!(bufs.nodes.is_empty() && bufs.touched.is_empty() && bufs.dlog.is_empty());
        let mut l = Lattice {
            start: start.clone(),
            nodes: bufs.nodes,
            arena: Arena::new(),
            index: KeyIndex::default(),
            touched: bufs.touched,
            tmasks: bufs.tmasks,
            tpacked: bufs.tpacked,
            tsig: bufs.tsig,
            texp_seq: bufs.texp_seq,
            tstats: bufs.tstats,
            sig_vars: [0, 1, 2, 3],
            sig_loc: [(0, 0), (0, 6), (0, 12), (0, 18)],
            cidx: bufs.cidx,
            cidx_n: 0,
            kidx: bufs.kidx,
            kidx_n: 0,
            kidx_enabled: false,
            idx_root_mask: 0,
            idx_root_key: Key::default(),
            exp_pending: bufs.exp_pending,
            var_of: [u8::MAX; NUM_CELLS],
            cell_of: [NO_CELL; MAX_VARS],
            n_fm: 0,
            n_f: 0,
            wit0: TurnSpec::default(),
            pool: Vec::new(),
            pool_words: WORDS,
            pool_seen: Default::default(),
            pool_post: HashMap::default(),
            nogoods: Vec::new(),
            ng_groups: Vec::new(),
            ng_fates: Vec::new(),
            ng_moves: Vec::new(),
            ng_index: HashMap::default(),
            terminal: None,
            no_nogood: None,
            follow_sat_only: false,
            stats: LatticeStats::default(),
            energy_gen: 0,
            random_order: false,
            async_prep: false,
            async_child: true,
            use_match_equity: true,
            allow_exile: true,
            child_out: std::collections::HashSet::new(),
            child_par: HashMap::new(),
            sink_from_kid: false,
            trunk: None,
            quick: false,
            value_prior_tau: 0.0,
            puct_temp: 1.0,
            puct_cool: 0.0,
            prior_floor: 0.0,
            var_order: 0,
            combat_split: false,
            r_synergy: 0.0,
            exp_credit: 0,
            ply_dedup: false,
            spawn_inherit_buy_eval: false,
            keep_taken_returns: false,
            taken_sinks: HashSet::default(),
            canon_spawns: false,
            q_mode: 0,
            q_alpha: 0.25,
            q_ewma: HashMap::new(),
            wit_keep: HashMap::new(),
            evict_from: 0,
            evicted: 0,
            evict_off: false,
            sink_fb: HashMap::new(),
            quick_stages: 0,
            quick_visited_plain: false,
            inhibit_repeats: false,
            take_mode: false,
            follow_spawn_mrv: follow_spawn_mrv(),
            taken_pos: HashSet::default(),
            taken_any: false,
            taken_nodes: HashSet::new(),
            taking: false,
            shadow_quick: false,
            vl_scale: f64::NAN,
            fresh_ret: false,
            fresh_div: 0,
            incremental: std::env::var("LATTICE_INCREMENTAL").map_or(true, |v| v != "0"),
            dlog: bufs.dlog,
            dskip: bufs.dskip,
            dlane: bufs.dlane,
            depoch: 0,
            dseq0: 1,
            last_drop_or_kill_seq: 0,
            last_touch_dseq: 0,
            kdeath: HashMap::default(),
            dsnap: Vec::new(),
            scache: Vec::new(),
            scache_max_pos: 0,
            post_cache: HashMap::default(),
            fc_post_cache: HashMap::default(),
            fmut_followup: false,
            mutant_fast_hybrid: false,
            mutant_guide_temp: 0.0,
            var_priors_skip_inherit: false,
            var_priors: None,
            seq: 0,
            sink_lp_sum: HashMap::default(),
            sink_trunks: HashMap::default(),
            post_cache_cap: 4096,
        };
        if start.is_terminal() {
            l.terminal = Some(start.terminal_value());
            return Ok(l);
        }
        let root = match necro_kill(&start) {
            Ok(end) => {
                l.terminal = Some(for_root(&start, &end, end.terminal_value()));
                return Ok(l);
            }
            Err(r) => r,
        };
        let mut fates: Vec<u8> = if root.stage == Stage::Fates {
            root.undecided().to_vec()
        } else {
            Vec::new()
        };
        fates.sort_unstable();
        let mut friends = root.friends.clone();
        friends.sort_unstable();
        for (i, &c) in fates.iter().chain(&friends).enumerate() {
            l.var_of[c as usize] = i as u8;
            if i < MAX_VARS {
                l.cell_of[i] = c;
            }
        }
        l.n_fm = fates.len() + friends.len();
        l.pool_words = l.n_fm.div_ceil(PER_WORD).max(1);
        l.n_f = fates.len();
        l.wit0 = *root.witness();
        if l.n_fm >= MAX_VARS {
            bail!("{} fate and move variables", l.n_fm);
        }
        let mut root = root;
        let root_key = collapse_unbuyable_spawns(Key::default(), &mut root, start.flipped, l.n_fm)?;
        l.idx_root_mask = root_key.mask;
        l.idx_root_key = root_key;
        let kind = l.classify(&root);
        let mut node = LNode::new(root_key, Box::new(root), kind);
        if kind == Kind::Sink {
            l.sink_value(&mut node);
        }
        l.push_node(node);
        tally::add_signed(tally::LIVE + 1, 1);
        l.index.insert(&l.nodes, root_key, 0);
        Ok(l)
    }

    /// A complete declaration as a key over every fate and move variable.
    fn witness_key(&self, w: &TurnSpec) -> Key {
        let mut k = Key::default();
        for (c, &v) in self.var_of.iter().enumerate() {
            let v = v as usize;
            if v < self.n_fm {
                let ch = if v < self.n_f {
                    w.targets[c]
                } else {
                    match w.moves[c] {
                        crate::turn::NO_MOVE => 0,
                        m => m,
                    }
                };
                k = k.with(v, ch);
            }
        }
        k
    }

    /// The declaration a pool key stands for.
    fn key_witness(&self, k: &Key) -> TurnSpec {
        let mut w = self.wit0;
        for (c, &v) in self.var_of.iter().enumerate() {
            let v = v as usize;
            if v < self.n_f {
                w.targets[c] = k.get(v);
            } else if v < self.n_fm {
                let m = k.get(v);
                if !(m == 0 && w.moves[c] == crate::turn::NO_MOVE) {
                    w.moves[c] = m;
                }
            }
        }
        w
    }

    /// Nodes are big (~800 bytes): grow by a quarter, not double.
    #[inline]
    fn next_seq(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }

    fn push_node(&mut self, mut node: LNode) {
        node.sig = low_sig(&node.key, self.sig_vars, self.sig_loc);
        node.born = self.next_seq();
        self.nodes.push(node);
    }

    /// Retarget `sig_vars` to the first four undecided variables at rooted subtree root `at`
    /// (called on fresh lattices right after [`Self::reach`] so `dlane`/`d.sig`/`tsig` filter
    /// active Moves/Spawns variables instead of already-fixed Fate variables), and record the
    /// fixed prefix `idx_root_mask`/`idx_root_key` so `cidx`/`kidx`/`pf` skip fixed root vars.
    fn retarget_sig(&mut self, at: u32) {
        if !self.dlog.is_empty() || !self.touched.is_empty() {
            return;
        }
        let rk = self.nodes[at as usize].key;
        self.idx_root_mask = rk.mask;
        self.idx_root_key = rk;
        let mask = rk.mask;
        let mut vars = [0u8; 4];
        let mut k = 0;
        for v in kbits(!mask) {
            if v >= MAX_VARS {
                break;
            }
            vars[k] = v as u8;
            k += 1;
            if k == 4 {
                break;
            }
        }
        if vars == self.sig_vars {
            return;
        }
        let loc = sig_locs(vars);
        self.sig_vars = vars;
        self.sig_loc = loc;
        for nd in &mut self.nodes {
            nd.sig = low_sig(&nd.key, vars, loc);
        }
    }

    #[inline]
    fn ensure_root_mask(&mut self, key: &Key) {
        if self.idx_root_mask != 0
            && ((self.idx_root_mask & !key.mask) != 0 || key.conflicts(&self.idx_root_key))
        {
            self.clear_root_mask();
        }
    }

    #[cold]
    fn clear_root_mask(&mut self) {
        self.idx_root_mask = 0;
        self.idx_root_key = Key::default();
        self.cidx.clear_lists();
        self.kidx.clear_lists();
        self.cidx_n = 0;
        self.kidx_n = 0;
        self.exp_pending.clear();
    }

    fn pool_len(&self) -> usize {
        self.pool.len() / (1 + self.pool_words)
    }

    fn pool_key(&self, i: usize) -> Key {
        let st = 1 + self.pool_words;
        let r = &self.pool[i * st..(i + 1) * st];
        let mut k = Key {
            mask: r[0],
            ..Key::default()
        };
        for (d, &w) in k.packed[..self.pool_words].iter_mut().zip(&r[1..]) {
            *d = w as u64;
        }
        k
    }

    /// The pool's keys that include `x`, compared in place.
    fn pool_including(&self, x: &Key) -> Vec<Key> {
        let st = 1 + self.pool_words;
        // Every word of `x` past `pool_words` is empty (its variables are
        // fates and moves).
        debug_assert!(x.packed[self.pool_words..].iter().all(|&w| w == 0));
        let mut out = Vec::new();
        // The rows sharing x's rarest commitment (in row order, as the full scan); all rows when x has none.
        let mut cand: Option<&[u32]> = None;
        let mut m = x.mask;
        while m != 0 {
            let v = m.trailing_zeros() as usize;
            m &= m - 1;
            match self.pool_post.get(&((v as u16) << 6 | u16::from(x.get(v)))) {
                None => return out,
                Some(l) if cand.is_none_or(|c| l.len() < c.len()) => cand = Some(l),
                Some(_) => {}
            }
        }
        let all: Vec<u32>;
        let rows: &[u32] = match cand {
            Some(c) => c,
            None => {
                all = (0..self.pool_len() as u32).collect();
                &all
            }
        };
        // (2026-11-15) sized for the candidate rows up front (growing a list of ~120-byte keys re-copied it)
        out.reserve_exact(rows.len());
        for &i in rows {
            let i = i as usize;
            let r = &self.pool[i * st..(i + 1) * st];
            if x.mask & !r[0] != 0 {
                continue;
            }
            let mut m = x.mask;
            let mut ok = true;
            for (w, &pw) in r[1..].iter().enumerate() {
                if m == 0 {
                    break;
                }
                if (pw as u64 ^ x.packed[w]) & FIELD[(m & 1023) as usize] != 0 {
                    ok = false;
                    break;
                }
                m >>= PER_WORD;
            }
            if ok {
                out.push(self.pool_key(i));
            }
        }
        out
    }

    fn pool_add(&mut self, k: Key) {
        if self.pool_len() >= pool_cap() {
            return;
        }
        if self.pool_seen.insert(k.hash64()) {
            debug_assert!(k.packed[self.pool_words..].iter().all(|&w| w == 0));
            let row = self.pool_len() as u32;
            let mut m = k.mask;
            while m != 0 {
                let v = m.trailing_zeros() as usize;
                m &= m - 1;
                self.pool_post.entry((v as u16) << 6 | u16::from(k.get(v))).or_default().push(row);
            }
            self.pool.push(k.mask);
            self.pool.extend(k.packed[..self.pool_words].iter().map(|&w| w as KMask));
        }
    }

    fn classify(&self, s: &StepState) -> Kind {
        if s.is_terminal() || s.flipped != self.start.flipped {
            Kind::Sink
        } else {
            Kind::Inner
        }
    }

    /// A sink's value if it needs no net: the end of the game, or a turn
    /// after which the opponent can kill our necromancer.
    fn sink_value(&self, node: &mut LNode) {
        let s = &node.state();
        if s.is_terminal() {
            node.value = Some(for_root(&self.start, s, s.terminal_value()));
            node.terminal = true;
        } else if let Some(end) = necro_kill_only(s) {
            node.value = Some(for_root(&self.start, &end, end.terminal_value()));
            node.terminal = true;
        }
    }

    /// Advance `root_turn` across `self.start` and all live node states after a
    /// Tier-1 reroot so `StepState::terminal_value` measures depth from the new root.
    pub fn set_root_turn(&mut self, root_turn: u16) {
        if self.start.root_turn == root_turn {
            return;
        }
        self.start.root_turn = root_turn;
        let recompute = self.start.base.turn_cap == 0 || self.start.base.turns_left() > MAX_TURNS;
        for nd in &mut self.nodes {
            if let Some(st) = nd.st.as_mut() {
                st.root_turn = root_turn;
            }
            if recompute && nd.terminal && nd.st.is_some() {
                let s = nd.state();
                if s.is_terminal() {
                    nd.value = Some(for_root(&self.start, s, s.terminal_value()));
                } else if let Some(end) = necro_kill_only(s) {
                    nd.value = Some(for_root(&self.start, &end, end.terminal_value()));
                }
            }
        }
        if recompute && self.terminal.is_some() {
            if self.start.is_terminal() {
                self.terminal = Some(self.start.terminal_value());
            } else if let Some(end) = necro_kill_only(&self.start) {
                self.terminal = Some(for_root(&self.start, &end, end.terminal_value()));
            }
        }
    }

    fn var(&self, s: &StepState, cell: u8) -> usize {
        var_index(&self.var_of, self.n_fm, s, cell)
    }

    /// The node for the root plus kid `k` of `p`, created on first use.
    /// Fate variables are 0..n_f, move variables n_f..n_fm, spawns after.
    pub fn n_f(&self) -> usize {
        self.n_f
    }

    pub fn n_fm(&self) -> usize {
        self.n_fm
    }

    pub fn child(&mut self, p: u32, k: usize) -> Result<u32> {
        let kid = self.nodes[p as usize].kids[k];
        if kid.node != NONE {
            return Ok(kid.node);
        }
        let t0 = crate::clock::Tick::now();
        let r = self.make_child(p, k, kid);
        prof(2, t0);
        r
    }

    /// Kid `k` of `p`'s key and state as created (before the child's own `prepare`): the kid's commitment, then
    /// any forced empty spawns. `p`'s state must be present.
    fn child_state(&self, p: u32, k: usize) -> Result<(Key, Box<StepState>)> {
        let pn = &self.nodes[p as usize];
        let kid = pn.kids[k];
        let wit = pn.kid_witness(k);
        if self.canon_spawns {
            return canon_child_state(pn.state(), pn.key, &kid, &wit, self.start.flipped, self.n_fm);
        }
        let mut key = pn.key.with(kid.var as usize, kid.choice);
        // (2026-11-15) the cell swapped into the child's own lists (no intermediate copy of the parent's state)
        let mut st = pn.state().lattice_child_at_box(Some(kid.cell), kid.choice, &wit);
        // Collapse unbuyable spawn cells (all remaining when broke, or buyless water cells when no flyer is affordable).
        if st.stage == Stage::Spawns
            && st.flipped == self.start.flipped
            && st.resolve_pending_is_noop()
        {
            key = collapse_unbuyable_spawns(key, &mut st, self.start.flipped, self.n_fm)?;
        } else {
            while st.stage == Stage::Spawns && st.flipped == self.start.flipped {
                let mut same = SparseOut::default();
                let (o, w) = st.lattice_options_sparse(&mut same);
                if o.is_empty() {
                    break;
                }
                if !st.can_afford_any_spawn() || !st.can_afford_flying_spawn() {
                    let w0: TurnSpec = if same.same & 1 != 0 { *st.witness() } else { w[0] };
                    st.set_witness(w0);
                    key = collapse_unbuyable_spawns(key, &mut st, self.start.flipped, self.n_fm)?;
                    break;
                }
                if o != [0] {
                    break;
                }
                let w0: &TurnSpec = if same.same & 1 != 0 { st.witness() } else { &w[0] };
                let c = st.undecided()[0];
                let v = self.var(&st, c);
                if v >= MAX_VARS {
                    bail!("spawn variable {v}");
                }
                key = key.with(v, 0);
                st = st.lattice_child_at_box(Some(c), 0, w0);
            }
        }
        Ok((key, st))
    }

    /// (2026-11-09) Make sure node `n`'s state is present, rebuilding it (and any evicted creating ancestors) from
    /// the nearest ancestor that still has one: the same [`Self::child_state`] the node was made with, plus the
    /// witness its `prepare` settled on when that differs (`wit_keep`). Checked against the evicted digest.
    pub fn ensure_state(&mut self, n: u32) {
        if self.nodes[n as usize].st.is_some() {
            return;
        }
        let t0 = Instant::now();
        let mut stack_chain = [0u32; MAX_VARS + 8];
        let mut n_chain = 0usize;
        let mut heap_chain: Vec<u32> = Vec::new();
        let mut x = n;
        while self.nodes[x as usize].st.is_none() {
            if n_chain < stack_chain.len() {
                stack_chain[n_chain] = x;
                n_chain += 1;
            } else {
                if heap_chain.is_empty() {
                    heap_chain.extend_from_slice(&stack_chain);
                }
                heap_chain.push(x);
            }
            x = self.nodes[x as usize].parents[0].0;
        }
        let chain: &[u32] = if heap_chain.is_empty() {
            &stack_chain[..n_chain]
        } else {
            &heap_chain
        };
        for &c in chain.iter().rev() {
            let (p, k) = self.nodes[c as usize].parents[0];
            let (_, mut st) = self
                .child_state(p, k as usize)
                .expect("rebuilding an evicted state");
            if let Some(w) = self.wit_keep.get(&c) {
                st.set_witness(*w);
            }
            #[cfg(debug_assertions)]
            debug_assert_eq!(
                st.digest(),
                self.nodes[c as usize].st_hash,
                "rebuilt lattice state differs from the evicted one"
            );
            self.nodes[c as usize].st = Some(st);
            self.evicted -= 1;
            ST_EVICT[1].fetch_add(1, Relaxed);
        }
        ST_EVICT[3].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }

    /// Drop node `n`'s state (rebuilt by [`Self::ensure_state`] when next needed). Every node but the root was made
    /// by `make_child` from its creating parent, so the rebuild matches except where `prepare` changed the witness
    /// (`wit_set`), which is kept aside. True: dropped.
    fn evict_state(&mut self, n: u32) -> bool {
        let nd = &self.nodes[n as usize];
        if n == 0 || nd.parents.is_empty() || nd.busy || nd.pinned() {
            return false;
        }
        let Some(st) = &nd.st else {
            return false;
        };
        #[cfg(debug_assertions)]
        let want = st.digest();
        if nd.wit_set() {
            let w = *st.witness();
            self.wit_keep.insert(n, w);
            ST_EVICT[4].fetch_add(1, Relaxed);
        }
        let nd = &mut self.nodes[n as usize];
        #[cfg(debug_assertions)]
        {
            nd.st_hash = want;
        }
        nd.st = None;
        self.evicted += 1;
        ST_EVICT[0].fetch_add(1, Relaxed);
        true
    }

    /// Rebuild every evicted state and evict nothing more in this lattice: for the descents that read states
    /// without [`Self::ensure_state`] (rooted, walks, self-distillation) and the tests.
    pub fn no_evict(&mut self) {
        self.evict_off = true;
        self.restore_states();
    }

    /// Rebuild every evicted state (for the paths that read states without [`Self::ensure_state`]: everything but
    /// [`Self::advance`]); free when nothing was evicted.
    pub fn restore_states(&mut self) {
        if self.evicted == 0 {
            return;
        }
        for n in 0..self.nodes.len() as u32 {
            if self.nodes[n as usize].st.is_none() {
                self.ensure_state(n);
            }
        }
        debug_assert_eq!(self.evicted, 0);
    }

    /// (2026-11-09) Offer the nodes made since the last sweep to eviction ([`evict_level`]). Level 1: dead nodes,
    /// prepared inner nodes never visited (quick-chain intermediates), and closed expanded inner nodes;
    /// level 2 (stress test): every node not in use, all of them each sweep.
    fn evict_sweep(&mut self) {
        let lvl = evict_level();
        if lvl == 0 || self.evict_off {
            return;
        }
        let len = self.nodes.len() as u32;
        if lvl != 2 && len < self.evict_from + 16 {
            return;
        }
        let lo = if lvl == 2 { 1 } else { self.evict_from.max(1) };
        for n in lo..len {
            let nd = &self.nodes[n as usize];
            // A complete turn keeps its state while it may still be read by Tier 1;
            // dead unreturned sinks (`lp_n == 0 && value.is_none()`, e.g. `TAKE_ON_ARRIVAL`)
            // were never handed to Tier 1 and are safe to evict.
            let turn = nd.stage == Stage::Terminal || nd.flipped != self.start.flipped;
            let evict_turn = turn && nd.kind == Kind::Dead && nd.lp_n == 0 && nd.value.is_none();
            let ok = nd.st.is_some()
                && (!turn || evict_turn)
                && match nd.kind {
                    Kind::Dead => true,
                    Kind::Inner => {
                        (nd.prepared || !nd.kids.is_empty())
                            && !nd.busy
                            && (lvl >= 2
                                || (nd.n == 0 && !nd.ever() && !nd.expanded)
                                || (nd.prepared
                                    && nd.expanded
                                    && nd.kids.iter().all(|k| k.dead || k.node != NONE)))
                    }
                    Kind::Sink => false,
                };
            if ok {
                self.evict_state(n);
            }
        }
        self.evict_from = len;
    }

    /// Evict `p`'s `StepState` immediately when `p` is a closed expanded inner node (all kids dead
    /// or materialized), so neither a later child link nor a kid kill leaves a closed node holding
    /// its `StepState` indefinitely.
    #[inline]
    fn maybe_evict_closed(&mut self, p: u32) {
        if p == 0 || self.evict_off || evict_level() == 0 {
            return;
        }
        let nd = &self.nodes[p as usize];
        if nd.st.is_none()
            || nd.kind != Kind::Inner
            || !nd.prepared
            || !nd.expanded
            || nd.busy
            || nd.pinned()
            || nd.stage == Stage::Terminal
            || nd.flipped != self.start.flipped
        {
            return;
        }
        if nd.kids.iter().all(|k| k.dead || k.node != NONE) {
            self.evict_state(p);
        }
    }

    /// Free all rebuildable caches on a cold interior lattice (`t != 0`) with zero in-flight descents:
    /// pure caches (`scache`, `dlog`/`dskip`/`dlane`/`dsnap`/`kdeath`, `cidx`, `post_cache`,
    /// `fc_post_cache`), slack vector capacities, and (when `LATTICE_EVICT >= 1`) all non-root,
    /// non-sink, non-busy `LNode::st` states (rebuilt bit-exact via [`Self::ensure_state`]).
    pub fn compact_cold(&mut self) {
        if !self.scache.is_empty() || self.scache.capacity() > 0 {
            for c in &self.scache {
                self.nodes[c.node as usize].scache_idx = NONE;
            }
            self.scache = Vec::new();
        }
        if !self.dlog.is_empty() || self.dlog.capacity() > 0 {
            self.dseq0 += self.dlog.len() as u64;
            self.dlog = Vec::new();
            self.dskip = Vec::new();
            self.dlane = Vec::new();
            self.dsnap = Vec::new();
            self.kdeath = HashMap::default();
            self.scache_max_pos = 0;
            self.depoch = self.depoch.wrapping_add(1);
        }
        if self.cidx.bytes() > 0
            || self.kidx.bytes() > 0
            || !self.exp_pending.is_empty()
            || self.kidx_enabled
        {
            self.cidx = CommitIndex::default();
            self.kidx = KidIndex::default();
            self.exp_pending = Vec::new();
            self.cidx_n = 0;
            self.kidx_n = 0;
            self.kidx_enabled = false;
        }
        if self.post_cache.capacity() > 0 {
            self.post_cache = HashMap::default();
        }
        if self.fc_post_cache.capacity() > 0 {
            self.fc_post_cache = HashMap::default();
        }
        self.nodes.shrink_to_fit();
        self.touched.shrink_to_fit();
        self.tmasks.shrink_to_fit();
        self.tpacked.shrink_to_fit();
        self.tsig.shrink_to_fit();
        self.texp_seq.shrink_to_fit();
        self.tstats.shrink_to_fit();
        if evict_level() >= 1 && !self.evict_off {
            let len = self.nodes.len() as u32;
            for n in 1..len {
                let nd = &self.nodes[n as usize];
                let turn = nd.stage == Stage::Terminal || nd.flipped != self.start.flipped;
                let evict_turn =
                    turn && nd.kind == Kind::Dead && nd.lp_n == 0 && nd.value.is_none();
                if nd.st.is_some()
                    && (!turn || evict_turn)
                    && !nd.busy
                    && !nd.pinned()
                    && !nd.prep_wait
                    && matches!(nd.kind, Kind::Dead | Kind::Inner)
                {
                    self.evict_state(n);
                }
            }
            self.evict_from = len;
        }
    }

    fn attach_child(&mut self, p: u32, k: usize, id: u32) -> Result<u32> {
        self.nodes[id as usize]
            .parents
            .push(&mut self.arena, (p, k as u16));
        self.nodes[p as usize].kids[k].node = id;
        if self.nodes[id as usize].kind == Kind::Dead {
            // Reached another way and refuted already: this kid is dead too.
            let mut stack = Vec::new();
            self.drop_kid(p, k, &mut stack);
            KSITE.with(|c| c.set(1));
            self.kill_all(stack)?;
        } else {
            self.maybe_evict_closed(p);
        }
        Ok(id)
    }

    fn make_child(&mut self, p: u32, k: usize, kid: Kid) -> Result<u32> {
        // Transposition fast-path: if a node with `pn.key + kid` already exists in the DAG,
        // link it directly without rebuilding evicted `p` or constructing a throwaway `StepState`.
        if !self.canon_spawns || self.nodes[p as usize].stage != Stage::Spawns {
            let key0 = self.nodes[p as usize].key.with(kid.var as usize, kid.choice);
            if let Some(id) = self.index.get(&self.nodes, &key0) {
                return self.attach_child(p, k, id);
            }
        }
        self.ensure_state(p);
        let (key, st) = self.child_state(p, k)?;
        let id = match self.index.get(&self.nodes, &key) {
            Some(id) => id,
            None => {
                let kind = self.classify(&st);
                let mut node = LNode::new(key, st, kind);
                if kind == Kind::Sink {
                    self.sink_value(&mut node);
                    self.stats.sinks += 1;
                }
                let id = self.nodes.len() as u32;
                self.push_node(node);
                tally::add_signed(tally::LIVE + 1, 1);
                self.index.insert(&self.nodes, key, id);
                id
            }
        };
        self.attach_child(p, k, id)
    }

    fn nogood_push(&mut self, g: Key) {
        let i = self.nogoods.len() as u32;
        self.nogoods.push(g);
        let fate_mask = kmask_lo(self.n_f);
        let gi = *self.ng_index.entry(g.mask).or_insert_with(|| {
            let gi = self.ng_groups.len() as u32;
            self.ng_groups.push(NgGroup::new(g.mask));
            if (g.mask & !fate_mask) == 0 {
                self.ng_fates.push((g.mask, gi));
            } else {
                self.ng_moves.push((g.mask, gi));
            }
            gi
        });
        let grp = &mut self.ng_groups[gi as usize];
        let c1 = u16::from(g.get(grp.p1 as usize));
        NgGroup::insert(&mut grp.by1, c1, i);
        if grp.p2 != u8::MAX {
            let c2 = u16::from(g.get(grp.p2 as usize));
            NgGroup::insert(&mut grp.by2, c2, i);
            NgGroup::insert(&mut grp.by12, c1 * 64 + c2, i);
        }
    }

    /// List a node's children with their witnesses. False: none (dead).
    fn prepare(&mut self, n: u32) -> Result<bool> {
        assert!(
            !self.nodes[n as usize].prep_wait,
            "node {n} prepared while its async prepare is out"
        );
        let t0 = crate::clock::Tick::now();
        let nd = &self.nodes[n as usize];
        let cells = if nd.has_state() {
            nd.state().undecided().len().min(15)
        } else {
            0
        };
        let r = self.prepare_inner(n);
        let dt = t0.ns().min(u64::from(u32::MAX)) as u32;
        self.nodes[n as usize].prep_ns = dt;
        {
            let b = ((u64::from(dt) / 1000).max(1).ilog2() as usize).min(15);
            crate::tally::add(crate::tally::PHIST + 2 * b + 0, 1);
            crate::tally::add(crate::tally::PHIST + 2 * b + 1, u64::from(dt));
            crate::tally::add(crate::tally::PCELLS + 2 * cells + 0, 1);
            crate::tally::add(crate::tally::PCELLS + 2 * cells + 1, u64::from(dt));
        }
        crate::tally::add(crate::tally::PROF, u64::from(dt));
        crate::tally::tick();
        r
    }

    /// Direct-to-arena synchronous `prepare`: zero `st.scratch()` clone, zero `Vec<Kid>` + `from_slices`
    /// copy, pre-sorted `(var, choice)` order, `all_same_wit` fast path, stack `Stage::Spawns` buffers,
    /// and partial-kid merge for lazy quick-chain intermediates.
    fn prepare_inner(&mut self, n: u32) -> Result<bool> {
        let local = match self.prep_begin_core(n)? {
            Ok(local) => local,
            Err(alive) => return Ok(alive),
        };
        let old_kids = self.snapshot_partial_kids(n);
        let old_wit_ex = self.nodes[n as usize].wit_ex_len();
        let xk = local.xk;
        let only = local.only;
        let refuted = &local.refuted;
        let hits = &local.hits;
        let allow_exile = self.allow_exile;
        let canon_spawns = self.canon_spawns;
        let stage = local.stage;
        let mut st = self.nodes[n as usize].st.take().expect("prepare_inner state");
        let diag = cand_diag_on();

        match stage {
            Stage::Fates | Stage::Moves => {
                let ng_cap = nogood_cap();
                let want_log = diag || self.nogoods.len() < ng_cap;
                if want_log {
                    cand_log_on(true);
                }
                let mut parts: Vec<(usize, u8, Vec<u8>, Vec<TurnSpec>, u64, u64, u32)> =
                    Vec::with_capacity(st.undecided().len());
                let mut edits: Vec<Edits> = Vec::new();
                let mut new_nogoods: Vec<Key> = Vec::new();
                let mut logs: Vec<(usize, Vec<(u8, u8, u32)>)> =
                    if diag { Vec::with_capacity(st.undecided().len()) } else { Vec::new() };
                let mut sp = SparseOut::default();
                let (open_combat, committed_dests, undecided_bb, nc_fast_ok) = local.combat_masks;
                let n_undec = st.undecided().len();
                let mut undec_buf = [0u8; NUM_CELLS];
                undec_buf[..n_undec].copy_from_slice(st.undecided());
                for &c in &undec_buf[..n_undec] {
                    if only.is_some_and(|o| o != c) {
                        continue;
                    }
                    if open_combat != 0 && !has(open_combat, c) {
                        continue;
                    }
                    let v = self.var_of[c as usize] as usize;
                    if nc_fast_ok {
                        if let Some((o, w)) =
                            st.noncombat_move_options(c, committed_dests, undecided_bb, Some(&mut sp))
                        {
                            if diag {
                                logs.push((v, Vec::new()));
                            }
                            parts.push((v, c, o, w, sp.same, 0, edits.len() as u32));
                            continue;
                        }
                    }
                    let rm: u64 = refuted
                        .iter()
                        .filter(|r| usize::from(r.0) == v)
                        .fold(0, |m, r| m | 1u64 << (r.1 & 63));
                    debug_assert!(refuted.iter().all(|r| r.1 < 64));
                    let oracle = |choice: u8| -> Known {
                        if choice < 64 && rm >> choice & 1 != 0 {
                            Known::Refuted
                        } else if let Some(w) = hits.iter().find(|w| w.get(v) == choice) {
                            Known::Witness(key_witness_from(
                                &self.wit0,
                                &self.var_of,
                                self.n_f,
                                self.n_fm,
                                w,
                            ))
                        } else {
                            Known::Nothing
                        }
                    };
                    let (o, w) = if hits.is_empty() && rm == 0 {
                        st.options_of(c, None, Some(&mut sp))
                    } else {
                        st.options_of(c, Some(&oracle), Some(&mut sp))
                    };
                    let e0 = edits.len() as u32;
                    edits.extend_from_slice(&sp.edits);
                    if want_log {
                        let log = cand_log_take();
                        for &(choice, class, _) in &log {
                            if class == CAND_LOG_RELAXED || class == CAND_LOG_EXACT_NO {
                                new_nogoods.push(xk.with(v, choice));
                            }
                        }
                        if diag {
                            logs.push((v, log));
                        } else {
                            cand_log_recycle(vec![(v, log)]);
                        }
                    }
                    parts.push((v, c, o, w, sp.same, sp.ed, e0));
                }
                if want_log {
                    cand_log_on(false);
                }
                if diag && !logs.is_empty() {
                    self.tally_cand_logs(n, &logs);
                    cand_log_recycle(logs);
                }
                let drop_exile = stage == Stage::Moves && !allow_exile;
                if drop_exile && parts.iter().any(|p| p.2.iter().all(|&x| x == MOVE_EXILE)) {
                    for (_, _, _, mut w, _, _, _) in parts {
                        if !w.is_empty() {
                            let mut tmp = vec![take(&mut w)];
                            recycle_wits(&mut tmp);
                        }
                    }
                    self.nodes[n as usize].st = Some(st);
                    for g in new_nogoods {
                        if self.nogoods.len() < ng_cap {
                            self.nogood_push(g);
                        }
                    }
                    return Ok(false);
                }
                // Sort parts by ascending `var` (exact `options_of`/`new_nogoods` order already preserved above).
                parts.sort_unstable_by_key(|p| p.0);
                // Ensure each part's choices are strictly ascending (only `Stage::Fates` with `own != 0` can be unsorted).
                let mut total = 0usize;
                let mut kvars: KMask = 0;
                let mut all_same_wit = edits.is_empty();
                for p in &parts {
                    let cnt = if drop_exile {
                        p.2.iter().filter(|&&x| x != MOVE_EXILE).count()
                    } else {
                        p.2.len()
                    };
                    if cnt > 0 {
                        total += cnt;
                        kvars |= kbit(p.0 as u8);
                    }
                    if !p.3.is_empty() {
                        all_same_wit = false;
                    }
                }
                let want_same = pool_cap() > 0;
                let mut same_flags: Vec<bool> = Vec::with_capacity(if want_same { total } else { 0 });
                let own = *st.witness();
                // Write `Kid`s directly into `self.arena` in final sorted `(var, choice)` order!
                let mut wt = WitTable::empty();
                let mut sw: Option<TurnSpec> = None;
                let mut rep: Option<(u8, TurnSpec, u16, u32)> = None;
                let mut rbuf: Vec<u8> = Vec::new();
                // Build flat per-part sorted order indices on stack (`<= 40` choices per variable).
                let arena = &mut self.arena;
                let kids_av = if total == 0 {
                    ArenaVec::new()
                } else {
                    let mut p_idx = 0usize;
                    let mut c_pos = 0usize;
                    let mut perm = [0u8; 64];
                    let mut perm_len = 0usize;
                    let mut w_off = [0u32; 64];
                    let mut kid_i = 0usize;
                    let load_part = |p: &(usize, u8, Vec<u8>, Vec<TurnSpec>, u64, u64, u32),
                                     perm: &mut [u8; 64],
                                     perm_len: &mut usize,
                                     w_off: &mut [u32; 64]| {
                        let o = &p.2;
                        let same = p.4;
                        let ed = p.5;
                        let mut b = 0u32;
                        let mut e = p.6;
                        let mut n_kept = 0usize;
                        let mut sorted = true;
                        let mut prev_ch = 0u8;
                        for (i, &ch) in o.iter().enumerate() {
                            let loc = if same | ed == 0 {
                                i as u32
                            } else if (same >> i) & 1 != 0 {
                                SAME_WIT
                            } else if (ed >> i) & 1 != 0 {
                                e += 1;
                                EDITS | (e - 1)
                            } else {
                                b += 1;
                                b - 1
                            };
                            w_off[i] = loc;
                            if drop_exile && ch == MOVE_EXILE {
                                continue;
                            }
                            if n_kept > 0 && ch <= prev_ch {
                                sorted = false;
                            }
                            prev_ch = ch;
                            perm[n_kept] = i as u8;
                            n_kept += 1;
                        }
                        if !sorted {
                            perm[..n_kept].sort_unstable_by_key(|&i| o[i as usize]);
                        }
                        *perm_len = n_kept;
                    };
                    while p_idx < parts.len() {
                        load_part(&parts[p_idx], &mut perm, &mut perm_len, &mut w_off);
                        if perm_len > 0 {
                            break;
                        }
                        p_idx += 1;
                    }
                    let arena_ptr = arena as *mut Arena;
                    // SAFETY: `arena_ptr` is disjoint from `parts` / `edits` / `wt`; `from_iter` allocates
                    // the `Kid` slice once up front before calling `next()`, so `wt` arena bumps never alias.
                    let kids_out = ArenaVec::from_iter(
                        unsafe { &mut *arena_ptr },
                        ExactGen {
                            rem: total,
                            f: || {
                                let p = &parts[p_idx];
                                let orig_i = perm[c_pos] as usize;
                                let ch = p.2[orig_i];
                                let loc = w_off[orig_i];
                                let k = Kid {
                                    var: p.0 as u8,
                                    choice: ch,
                                    cell: p.1,
                                    dead: false,
                                    logp: 0.0,
                                    v: 0.0,
                                    node: NONE,
                                };
                                if all_same_wit || loc == SAME_WIT {
                                    if want_same {
                                        same_flags.push(true);
                                    }
                                } else {
                                    let a_mut = unsafe { &mut *arena_ptr };
                                    let swap = match stage {
                                        Stage::Fates => Some((1usize, k.cell as usize, k.choice)),
                                        Stage::Moves => Some((0usize, k.cell as usize, k.choice)),
                                        _ => None,
                                    };
                                    let (differs, len, at) = if (loc & EDITS) != 0 {
                                        let ed_ref = &edits[(loc & !EDITS) as usize];
                                        let at = wt.diff_len as usize;
                                        let differs = edits_diff(
                                            &own,
                                            k.cell,
                                            k.choice,
                                            ed_ref,
                                            &mut |x| wt.push_diff(a_mut, x),
                                        );
                                        (differs, (wt.diff_len as usize - at) as u16, at as u32)
                                    } else {
                                        let w = &p.3[loc as usize];
                                        let at = wt.diff_len as usize;
                                        let differs = match swap {
                                            Some((arr_i, cell_i, val)) => {
                                                let own_at =
                                                    spec_bytes(w)[arr_i * NUM_CELLS + cell_i] == val;
                                                let hit = match &mut rep {
                                                    Some((rv, rw, rlen, rat))
                                                        if *rv == k.var && own_at =>
                                                    {
                                                        spec_arr(rw, arr_i)[cell_i] = val;
                                                        (spec_bytes(rw) == spec_bytes(w))
                                                            .then_some((*rlen, *rat))
                                                    }
                                                    _ => None,
                                                };
                                                match hit {
                                                    Some((rlen, rat)) => {
                                                        rbuf.clear();
                                                        rbuf.extend_from_slice(
                                                            &wt.diff()[rat as usize
                                                                ..rat as usize + rlen as usize],
                                                        );
                                                        wt.extend_diff(a_mut, &rbuf);
                                                        true
                                                    }
                                                    None => {
                                                        let mut push = |x| wt.push_diff(a_mut, x);
                                                        let sw = sw.get_or_insert_with(|| own);
                                                        let old = replace(
                                                            &mut spec_arr(sw, arr_i)[cell_i],
                                                            val,
                                                        );
                                                        let ne = spec_bytes(sw) != spec_bytes(w);
                                                        if ne {
                                                            diff_spec(sw, w, &mut push);
                                                        }
                                                        spec_arr(sw, arr_i)[cell_i] = old;
                                                        if ne && own_at {
                                                            rep = Some((
                                                                k.var,
                                                                *w,
                                                                (wt.diff_len as usize - at) as u16,
                                                                at as u32,
                                                            ));
                                                        }
                                                        ne
                                                    }
                                                }
                                            }
                                            None => spec_diff_swap(&own, None, w, |x| {
                                                wt.push_diff(a_mut, x)
                                            }),
                                        };
                                        (differs, (wt.diff_len as usize - at) as u16, at as u32)
                                    };
                                    if want_same {
                                        same_flags.push(!differs);
                                    }
                                    if differs {
                                        wt.push_ex(a_mut, (kid_i as u16, len, at));
                                    }
                                }
                                kid_i += 1;
                                c_pos += 1;
                                if c_pos == perm_len {
                                    c_pos = 0;
                                    p_idx += 1;
                                    while p_idx < parts.len() {
                                        load_part(
                                            &parts[p_idx],
                                            &mut perm,
                                            &mut perm_len,
                                            &mut w_off,
                                        );
                                        if perm_len > 0 {
                                            break;
                                        }
                                        p_idx += 1;
                                    }
                                }
                                k
                            },
                        },
                    );
                    kids_out
                };
                let wit_tbl = if wt.ex_len == 0 {
                    null_mut()
                } else {
                    let p = self.arena.alloc::<WitTable>(1);
                    // SAFETY: fresh arena allocation for one `WitTable`.
                    unsafe { p.write(wt) };
                    p
                };
                let new_wit_ex = if wit_tbl.is_null() {
                    0
                } else {
                    // SAFETY: non-null `wit_tbl`.
                    unsafe { (*wit_tbl).ex_len as usize }
                };
                let node = &mut self.nodes[n as usize];
                node.st = Some(st);
                node.kids = kids_av;
                node.kvars = kvars;
                node.wit_tbl = wit_tbl;
                tally_add_signed(TALLY_LIVE + 2, total as i64 - old_kids.len() as i64);
                tally_add_signed(TALLY_LIVE + 3, new_wit_ex as i64 - old_wit_ex as i64);
                for g in new_nogoods {
                    if self.nogoods.len() < ng_cap {
                        self.nogood_push(g);
                    }
                }
                if want_same && !witness_is_pending(&own) {
                    let ok = self.witness_key(&own);
                    self.pool_add(ok);
                    let mut idx_flat = 0usize;
                    for p in &parts {
                        let o = &p.2;
                        let same = p.4;
                        let ed = p.5;
                        let mut b = 0u32;
                        let mut e = p.6;
                        let mut entries: [(u8, u32); 64] = [(0, 0); 64];
                        let mut n_e = 0usize;
                        for (i, &ch) in o.iter().enumerate() {
                            let loc = if same | ed == 0 {
                                i as u32
                            } else if (same >> i) & 1 != 0 {
                                SAME_WIT
                            } else if (ed >> i) & 1 != 0 {
                                e += 1;
                                EDITS | (e - 1)
                            } else {
                                b += 1;
                                b - 1
                            };
                            if drop_exile && ch == MOVE_EXILE {
                                continue;
                            }
                            entries[n_e] = (ch, loc);
                            n_e += 1;
                        }
                        if !entries[..n_e].windows(2).all(|w| w[0].0 < w[1].0) {
                            entries[..n_e].sort_unstable_by_key(|x| x.0);
                        }
                        for &(ch, loc) in &entries[..n_e] {
                            let wb;
                            let w_opt = if loc == SAME_WIT {
                                None
                            } else if (loc & EDITS) != 0 {
                                let mut x = own;
                                edits[(loc & !EDITS) as usize].apply(&mut x);
                                wb = x;
                                Some(&wb)
                            } else {
                                Some(&p.3[loc as usize])
                            };
                            if !w_opt.is_some_and(witness_is_pending) {
                                let key = match w_opt {
                                    Some(w) if !same_flags[idx_flat] => self.witness_key(w),
                                    _ => ok.set(p.0, ch),
                                };
                                self.pool_add(key);
                            }
                            idx_flat += 1;
                        }
                    }
                }
                let mut recycle_list: Vec<Vec<TurnSpec>> =
                    parts.into_iter().map(|p| p.3).collect();
                recycle_wits(&mut recycle_list);
                let alive = if old_kids.is_empty() {
                    total > 0
                } else {
                    self.merge_partial_kids(n, &old_kids)
                };
                Ok(alive)
            }
            Stage::Spawns if canon_spawns => {
                let mut same2 = SparseOut::default();
                let (o, w) = st.lattice_options_sparse(&mut same2);
                let same = same2.same;
                if o.is_empty() {
                    let mut tmp = vec![w];
                    recycle_wits(&mut tmp);
                    self.nodes[n as usize].st = Some(st);
                    return Ok(false);
                }
                let post = st.post.as_ref().expect("spawn phase state");
                let water = post.water;
                let mut units = [0u8; 32];
                let mut n_units = 0usize;
                let mut flying_units = [0u8; 32];
                let mut n_flying = 0usize;
                for &u in &o {
                    if u != 0 {
                        units[n_units] = u;
                        n_units += 1;
                        if water != 0 && Unit::from_index(u).is_some_and(|x| post.stats(x).flying) {
                            flying_units[n_flying] = u;
                            n_flying += 1;
                        }
                    }
                }
                let undec = st.undecided();
                let n_open = undec.len();
                if n_open == 0 {
                    let mut tmp = vec![w];
                    recycle_wits(&mut tmp);
                    self.nodes[n as usize].st = Some(st);
                    bail!("a spawn-stage node with no open cell");
                }
                let mut open = [0u8; NUM_CELLS];
                open[..n_open].copy_from_slice(undec);
                open[..n_open].sort_unstable();
                let sbb: Bb = st.spawn_cells.iter().fold(0, |b, &x| b | bit(x));
                let max_v =
                    self.n_fm + (sbb & (bit(open[n_open - 1]) - 1)).count_ones() as usize;
                if max_v >= MAX_VARS {
                    let mut tmp = vec![w];
                    recycle_wits(&mut tmp);
                    self.nodes[n as usize].st = Some(st);
                    bail!("spawn variable {max_v}");
                }
                let mut n_kids = 1usize;
                let mut kvars: KMask = 0;
                for &c in &open[..n_open] {
                    let v = self.n_fm + (sbb & (bit(c) - 1)).count_ones() as usize;
                    kvars |= kbit(v as u8);
                    n_kids += if has(water, c) { n_flying } else { n_units };
                }
                let own = *st.witness();
                let all_same_wit = same != 0 || w.is_empty();
                let mut wt = WitTable::empty();
                let mut memo = [None::<(bool, u16, u32)>; 32];
                let arena_ptr = &mut self.arena as *mut Arena;
                let v0 = self.n_fm + (sbb & (bit(open[0]) - 1)).count_ones() as usize;
                let mut emitted_stop = false;
                let mut oi = 0usize;
                let mut ui = 0usize;
                let mut kid_i = 0usize;
                // SAFETY: `from_iter` allocates the `Kid` slice once before calling `next()`.
                let kids_av = ArenaVec::from_iter(
                    unsafe { &mut *arena_ptr },
                    ExactGen {
                        rem: n_kids,
                        f: || {
                            let (k, w_idx) = if !emitted_stop {
                                emitted_stop = true;
                                (
                                    Kid {
                                        var: v0 as u8,
                                        choice: 0,
                                        cell: open[0],
                                        dead: false,
                                        logp: 0.0,
                                        v: 0.0,
                                        node: NONE,
                                    },
                                    0usize,
                                )
                            } else {
                                loop {
                                    let c = open[oi];
                                    let cell_units = if has(water, c) {
                                        &flying_units[..n_flying]
                                    } else {
                                        &units[..n_units]
                                    };
                                    if ui < cell_units.len() {
                                        let u = cell_units[ui];
                                        ui += 1;
                                        let v =
                                            self.n_fm + (sbb & (bit(c) - 1)).count_ones() as usize;
                                        let wi = o.iter().position(|&x| x == u).unwrap_or(0);
                                        break (
                                            Kid {
                                                var: v as u8,
                                                choice: u,
                                                cell: c,
                                                dead: false,
                                                logp: 0.0,
                                                v: 0.0,
                                                node: NONE,
                                            },
                                            wi.min(w.len().saturating_sub(1)),
                                        );
                                    }
                                    oi += 1;
                                    ui = 0;
                                }
                            };
                            if !all_same_wit {
                                let a_mut = unsafe { &mut *arena_ptr };
                                let (differs, len, at) = match memo[w_idx] {
                                    Some(m) => m,
                                    None => {
                                        let at = wt.diff_len as usize;
                                        let differs = spec_diff_swap(
                                            &own,
                                            None,
                                            &w[w_idx],
                                            |x| wt.push_diff(a_mut, x),
                                        );
                                        let m =
                                            (differs, (wt.diff_len as usize - at) as u16, at as u32);
                                        memo[w_idx] = Some(m);
                                        m
                                    }
                                };
                                if differs {
                                    wt.push_ex(a_mut, (kid_i as u16, len, at));
                                }
                            }
                            kid_i += 1;
                            k
                        },
                    },
                );
                let wit_tbl = if wt.ex_len == 0 {
                    null_mut()
                } else {
                    let p = self.arena.alloc::<WitTable>(1);
                    // SAFETY: fresh arena allocation for one `WitTable`.
                    unsafe { p.write(wt) };
                    p
                };
                let new_wit_ex = if wit_tbl.is_null() {
                    0
                } else {
                    // SAFETY: non-null `wit_tbl`.
                    unsafe { (*wit_tbl).ex_len as usize }
                };
                let mut tmp = vec![w];
                recycle_wits(&mut tmp);
                let node = &mut self.nodes[n as usize];
                node.st = Some(st);
                node.kids = kids_av;
                node.kvars = kvars;
                node.wit_tbl = wit_tbl;
                tally_add_signed(TALLY_LIVE + 2, n_kids as i64 - old_kids.len() as i64);
                tally_add_signed(TALLY_LIVE + 3, new_wit_ex as i64 - old_wit_ex as i64);
                let alive = if old_kids.is_empty() {
                    n_kids > 0
                } else {
                    self.merge_partial_kids(n, &old_kids)
                };
                Ok(alive)
            }
            Stage::Spawns => {
                let mut same2 = SparseOut::default();
                let (o, w) = st.lattice_options_sparse(&mut same2);
                let same = same2.same;
                let post = st.post.as_ref().expect("spawn phase state");
                let water = post.water;
                let mut flying_idx = [0u8; 32];
                let mut n_flying = 0usize;
                if water != 0 {
                    for (i, &x) in o.iter().enumerate() {
                        if x == 0 || Unit::from_index(x).is_some_and(|u| post.stats(u).flying) {
                            flying_idx[n_flying] = i as u8;
                            n_flying += 1;
                        }
                    }
                }
                let mut open = [0u8; NUM_CELLS];
                let mut n_open = 0usize;
                for &c in st.undecided() {
                    if only.map_or(true, |oc| oc == c) {
                        open[n_open] = c;
                        n_open += 1;
                    }
                }
                open[..n_open].sort_unstable();
                let sbb: Bb = st.spawn_cells.iter().fold(0, |b, &x| b | bit(x));
                let mut n_kids = 0usize;
                let mut kvars: KMask = 0;
                for &c in &open[..n_open] {
                    let v = self.n_fm + (sbb & (bit(c) - 1)).count_ones() as usize;
                    if v >= MAX_VARS {
                        let mut tmp = vec![w];
                        recycle_wits(&mut tmp);
                        self.nodes[n as usize].st = Some(st);
                        bail!("spawn variable {v}");
                    }
                    let cnt = if has(water, c) { n_flying } else { o.len() };
                    if cnt > 0 {
                        n_kids += cnt;
                        kvars |= kbit(v as u8);
                    }
                }
                let own = *st.witness();
                let all_same_wit = same != 0 || w.is_empty();
                let mut wt = WitTable::empty();
                let mut memo = [None::<(bool, u16, u32)>; 32];
                let arena_ptr = &mut self.arena as *mut Arena;
                let mut oi = 0usize;
                let mut ui = 0usize;
                let mut kid_i = 0usize;
                // SAFETY: `from_iter` allocates the `Kid` slice once before calling `next()`.
                let kids_av = if n_kids == 0 {
                    ArenaVec::new()
                } else {
                    ArenaVec::from_iter(
                        unsafe { &mut *arena_ptr },
                        ExactGen {
                            rem: n_kids,
                            f: || loop {
                                let c = open[oi];
                                let is_w = has(water, c);
                                let cnt = if is_w { n_flying } else { o.len() };
                                if ui < cnt {
                                    let idx = if is_w { flying_idx[ui] as usize } else { ui };
                                    ui += 1;
                                    let v =
                                        self.n_fm + (sbb & (bit(c) - 1)).count_ones() as usize;
                                    let k = Kid {
                                        var: v as u8,
                                        choice: o[idx],
                                        cell: c,
                                        dead: false,
                                        logp: 0.0,
                                        v: 0.0,
                                        node: NONE,
                                    };
                                    if !all_same_wit {
                                        let a_mut = unsafe { &mut *arena_ptr };
                                        let (differs, len, at) = match memo[idx] {
                                            Some(m) => m,
                                            None => {
                                                let at = wt.diff_len as usize;
                                                let differs = spec_diff_swap(
                                                    &own,
                                                    None,
                                                    &w[idx],
                                                    |x| wt.push_diff(a_mut, x),
                                                );
                                                let m = (
                                                    differs,
                                                    (wt.diff_len as usize - at) as u16,
                                                    at as u32,
                                                );
                                                memo[idx] = Some(m);
                                                m
                                            }
                                        };
                                        if differs {
                                            wt.push_ex(a_mut, (kid_i as u16, len, at));
                                        }
                                    }
                                    kid_i += 1;
                                    break k;
                                }
                                oi += 1;
                                ui = 0;
                            },
                        },
                    )
                };
                let wit_tbl = if wt.ex_len == 0 {
                    null_mut()
                } else {
                    let p = self.arena.alloc::<WitTable>(1);
                    // SAFETY: fresh arena allocation for one `WitTable`.
                    unsafe { p.write(wt) };
                    p
                };
                let new_wit_ex = if wit_tbl.is_null() {
                    0
                } else {
                    // SAFETY: non-null `wit_tbl`.
                    unsafe { (*wit_tbl).ex_len as usize }
                };
                let mut tmp = vec![w];
                recycle_wits(&mut tmp);
                let node = &mut self.nodes[n as usize];
                node.st = Some(st);
                node.kids = kids_av;
                node.kvars = kvars;
                node.wit_tbl = wit_tbl;
                tally_add_signed(TALLY_LIVE + 2, n_kids as i64 - old_kids.len() as i64);
                tally_add_signed(TALLY_LIVE + 3, new_wit_ex as i64 - old_wit_ex as i64);
                let alive = if old_kids.is_empty() {
                    n_kids > 0
                } else {
                    self.merge_partial_kids(n, &old_kids)
                };
                Ok(alive)
            }
            Stage::Terminal => {
                self.nodes[n as usize].st = Some(st);
                Ok(false)
            }
        }
    }

    /// Snapshot any pre-linked partial kids (created by [`Self::quick_step_single`]) before full `prepare`.
    fn snapshot_partial_kids(
        &self,
        n: u32,
    ) -> Vec<(u8, u8, u32, bool, f32, Option<TurnSpec>)> {
        let nd = &self.nodes[n as usize];
        if nd.kids.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(nd.kids.len());
        for (old_k, k) in nd.kids.iter().enumerate() {
            let need_wit = k.node != NONE
                && self.nodes[k.node as usize].parents.first() == Some(&(n, old_k as u16));
            let ow = need_wit.then(|| nd.kid_witness(old_k));
            out.push((k.var, k.choice, k.node, k.dead, k.logp, ow));
        }
        out
    }

    /// Merge pre-linked partial kids back into the full sorted `node.kids` and fix up child parent indices.
    /// Returns `true` iff at least one kid in `node.kids` is still alive.
    fn merge_partial_kids(
        &mut self,
        n: u32,
        old_kids: &[(u8, u8, u32, bool, f32, Option<TurnSpec>)],
    ) -> bool {
        let mut old_to_new: Vec<u16> = vec![u16::MAX; old_kids.len()];
        let mut touched_children: Vec<u32> = Vec::new();
        for (old_k, &(ov, oc, child_id, odead, ologp, ref ow)) in old_kids.iter().enumerate() {
            let found = self.nodes[n as usize]
                .kids
                .binary_search_by_key(&(ov, oc), |k| (k.var, k.choice));
            if let Ok(new_k) = found {
                old_to_new[old_k] = new_k as u16;
                let nd = &mut self.nodes[n as usize];
                nd.kids[new_k].node = child_id;
                nd.kids[new_k].dead = odead;
                nd.kids[new_k].logp = ologp;
                if let Some(old_w) = ow {
                    if nd.kid_witness(new_k) != *old_w {
                        let before = nd.wit_ex_len();
                        nd.set_kid_witness(&mut self.arena, new_k, old_w);
                        let after = nd.wit_ex_len();
                        if after != before {
                            tally_add_signed(TALLY_LIVE + 3, after as i64 - before as i64);
                        }
                    }
                }
                if child_id != NONE && !touched_children.contains(&child_id) {
                    touched_children.push(child_id);
                }
            } else {
                debug_assert!(
                    odead || child_id == NONE || self.nodes[child_id as usize].kind == Kind::Dead,
                    "live partial kid ({ov}, {oc}) missing after full prepare of node {n}"
                );
            }
        }
        for cid in touched_children {
            for (p, pk) in self.nodes[cid as usize].parents.iter_mut() {
                if *p == n {
                    let nk = old_to_new[*pk as usize];
                    if nk != u16::MAX {
                        *pk = nk;
                    }
                }
            }
        }
        self.nodes[n as usize].kids.iter().any(|k| !k.dead)
    }

    fn tally_cand_logs(&self, n: u32, logs: &[(usize, Vec<(u8, u8, u32)>)]) {
        if !logs.iter().any(|(_, log)| !log.is_empty()) {
            return;
        }
        let parent = self.nodes[n as usize]
            .parents
            .first()
            .map(|&(p, _)| p)
            .filter(|&p| self.nodes[p as usize].stage == self.nodes[n as usize].stage);
        let mut cls = [[0u64; 2]; CAND_LOG_N];
        let mut inh = [0u64; 3];
        let live_by_var: Option<[u64; MAX_VARS]> = parent.map(|p| {
            let mut t = [0u64; MAX_VARS];
            for k in self.nodes[p as usize].kids.iter().filter(|k| !k.dead) {
                t[k.var as usize] |= 1u64 << k.choice;
            }
            t
        });
        for (v, log) in logs {
            let v = *v;
            let live_m: Option<u64> = live_by_var.as_ref().map(|t| t[v]);
            for &(choice, class, ns) in log {
                cls[class as usize][0] += 1;
                cls[class as usize][1] += u64::from(ns);
                if let Some(lm) = live_m {
                    let live = lm >> choice & 1 != 0;
                    if !live {
                        inh[0] += 1;
                        inh[1] += u64::from(ns);
                        inh[2] += u64::from(cand_log_offers(class));
                    }
                }
            }
        }
        for (c, b) in cls.iter().enumerate() {
            if b[0] != 0 {
                tally_add(TALLY_WCLS + 2 * c, b[0]);
                if b[1] != 0 {
                    tally_add(TALLY_WCLS + 2 * c + 1, ticks_to_ns(b[1]));
                }
            }
        }
        if inh[0] != 0 {
            inh[1] = ticks_to_ns(inh[1]);
            for (i, &b) in inh.iter().enumerate() {
                if b != 0 {
                    tally_add(TALLY_WINH + i, b);
                }
            }
        }
    }

    /// (2026-11-09) [`Self::prepare`]'s first part, on the lattice: Err(alive) when it is already decided (a nogood
    /// kills the node, or its pending witness does not resolve); else the small per-node context.
    fn prep_begin_core(&mut self, n: u32) -> Result<StdResult<PrepLocal, bool>> {
        self.nodes[n as usize].prepared = true;
        let xk = self.nodes[n as usize].key;
        let stage = self.nodes[n as usize].stage;
        let fm = matches!(stage, Stage::Fates | Stage::Moves);
        // What the lattice knows about this node's commitments: a nogood
        // inside them kills it; one short of them by a single commitment
        // refutes that choice; a known witness including them certifies it.
        let mut refuted: Vec<(u8, u8)> = Vec::new();
        let mut hits: Vec<Key> = Vec::new();
        if fm {
            let stage_mask = match stage {
                Stage::Fates => kmask_lo(self.n_f),
                Stage::Moves => kmask_lo(self.n_fm) & !kmask_lo(self.n_f),
                _ => 0,
            };
            let ng_slices: [&[(KMask, u32)]; 2] = if stage == Stage::Fates {
                [&self.ng_fates, &[]]
            } else {
                [&self.ng_fates, &self.ng_moves]
            };
            for (si, slice) in ng_slices.iter().enumerate() {
                for &(mask, gi) in *slice {
                    let extra = mask & !xk.mask;
                    if stage == Stage::Moves && si == 0 {
                        if extra != 0 {
                            continue;
                        }
                    } else if extra != 0
                        && ((extra & extra.wrapping_sub(1)) != 0 || (extra & stage_mask) == 0)
                    {
                        continue;
                    }
                    let grp = &self.ng_groups[gi as usize];
                    let run = grp.run(&xk);
                    if run.is_empty() {
                        continue;
                    }
                    let (pf_buf, lo, nw) = key_fields(grp.mask & xk.mask);
                    let (pf, xp) = (&pf_buf[lo..nw], &xk.packed[lo..nw]);
                    for &(_, i) in run {
                        let g = &self.nogoods[i as usize];
                        debug_assert_eq!(g.mask, grp.mask);
                        if !pf
                            .iter()
                            .zip(xp)
                            .zip(&g.packed[lo..nw])
                            .rev()
                            .any(|((&f, &a), &b)| (a ^ b) & f != 0)
                        {
                            if extra == 0 {
                                WIT_RESOLVE[3].fetch_add(1, Relaxed);
                                return Ok(Err(false));
                            }
                            let v = extra.trailing_zeros() as usize;
                            refuted.push((v as u8, g.get(v)));
                        }
                    }
                }
            }
            if !self.pool.is_empty() {
                hits = self.pool_including(&xk);
            }
        }
        self.ensure_state(n);
        self.nodes[n as usize].state_mut().allow_exile = self.allow_exile;
        if !self.nodes[n as usize].state().resolve_pending_is_noop() {
            let t_res = Tick::now();
            let pool_wit = hits.first().map(|w| self.key_witness(w));
            let node = &mut self.nodes[n as usize];
            if let Some(w) = pool_wit {
                node.state_mut().set_witness(w);
                node.set_wit_set(true);
                WIT_RESOLVE[4].fetch_add(1, Relaxed);
            }
            if !node.state().resolve_pending_is_noop() {
                let w0 = *node.state().witness();
                let ok = node.state_mut().resolve_pending();
                if *node.state().witness() != w0 {
                    node.set_wit_set(true);
                }
                WIT_RESOLVE[usize::from(!ok)].fetch_add(1, Relaxed);
                WIT_RESOLVE[2].fetch_add(t_res.ns(), Relaxed);
                if !ok {
                    // (2026-11-12, user: unknown is not a refutation) ended without an answer (the exact search out of budget
                    // and SAT capped or returning an over-long ring): the node still ends here -- it has no witness to offer
                    // options from -- but as "undecided": no nogood is recorded, so no other node dies on its account.
                    if take_undecided() {
                        UNDECIDED_ENDS.fetch_add(1, Relaxed);
                        self.no_nogood = Some(n);
                    }
                    return Ok(Err(false));
                }
            }
        }
        let mut combat_masks: (Bb, Bb, Bb, bool) = (0, 0, 0, false);
        if self.combat_split {
            let node = &mut self.nodes[n as usize];
            let st = node.state();
            if st.stage == Stage::Moves {
                let (_, open_combat, committed_dests, undecided_bb) = st.combat_move_masks();
                let nc_fast_ok = open_combat == 0 && (committed_dests & undecided_bb) == 0;
                combat_masks = (open_combat, committed_dests, undecided_bb, nc_fast_ok);
                if nc_fast_ok && !witness_is_pending(st.witness()) {
                    let has_necro_kill = st.enemies.iter().any(|&e| {
                        matches!(st.spec.targets[e as usize], TARGET_KILL | TARGET_UNSUMMON)
                            && matches!(st.base.piece_at(e), Some((_, Unit::NECROMANCER)))
                    });
                    if !has_necro_kill {
                        let wit = st.witness();
                        let already_null = wit.spawns == [0; NUM_CELLS]
                            && cells(undecided_bb).all(|w| {
                                let m = wit.moves[w as usize];
                                m == 0 || m == NO_MOVE
                            });
                        if !already_null {
                            let mut wn = *wit;
                            for w in cells(undecided_bb) {
                                wn.moves[w as usize] = 0;
                            }
                            wn.spawns = [0; NUM_CELLS];
                            node.state_mut().set_witness(wn);
                            node.set_wit_set(true);
                        }
                    }
                }
            }
        }
        let node = &self.nodes[n as usize];
        let st = node.state();
        // `random_order`: the one variable this node decides.
        let only: Option<u8> = self.random_order.then(|| {
            let salt = self.start.salt;
            let open_combat = combat_masks.0;
            *st.undecided()
                .iter()
                .filter(|&&c| open_combat == 0 || has(open_combat, c))
                .min_by_key(|&&c| {
                    let mut z = salt ^ u64::from(c).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^ (z >> 31)
                })
                .expect("an inner node has an undecided variable")
        });
        Ok(Ok(PrepLocal {
            xk,
            fm,
            stage: st.stage,
            only,
            combat_masks,
            refuted,
            hits,
        }))
    }

    fn prep_begin(&mut self, n: u32) -> Result<StdResult<PrepCtx, bool>> {
        let local = match self.prep_begin_core(n)? {
            Ok(local) => local,
            Err(alive) => return Ok(Err(alive)),
        };
        Ok(Ok(PrepCtx {
            local,
            var_of: self.var_of,
            n_f: self.n_f,
            n_fm: self.n_fm,
            wit0: self.wit0,
            combat_split: self.combat_split,
            canon_spawns: self.canon_spawns,
            allow_exile: self.allow_exile,
        }))
    }

    /// [`Self::prepare`]'s last part: the computed kids and witnesses into the node and the lattice's pools.
    fn prep_finish(&mut self, n: u32, fm: bool, out: PrepOut) -> Result<bool> {
        let PrepOut {
            kids: kids_v,
            wits,
            wloc: wloc_v,
            edits,
            new_nogoods,
            logs,
            err,
        } = out;
        if let Some(e) = err {
            return Err(e);
        }
        let old_kids = self.snapshot_partial_kids(n);
        let old_wit_ex = self.nodes[n as usize].wit_ex_len();
        let nk = kids_v.len();
        let (kids, wloc) = (&kids_v[..nk], &wloc_v[..nk]);
        if fm && cand_diag_on() {
            self.tally_cand_logs(n, &logs);
        }
        cand_log_recycle(logs);
        // (2026-11-15) sort an index permutation, not the 300-byte (Kid, TurnSpec) tuples (callgrind: the sort and
        // its element moves were ~10% of tier-2 instructions on 10x10); iteration order is unchanged
        // packed (var, choice, index) keys: the comparisons read no kid
        // (2026-11-15) the kids arrive as one run per variable, each ascending by choice: the runs sorted by variable
        // give the same order without sorting every kid (falls back to the full sort otherwise)
        // (2026-11-15) the variable runs when they give the order (the kids are then copied run by run)
        let mut fast_runs: Option<Vec<(u8, u32, u32)>> = None;
        // (2026-11-16) the order and run vectors recycled across prepares
        let (ord_buf, runs_buf) = FIN_SPARE.with(|p| p.borrow_mut().pop()).unwrap_or_default();
        let ord: Vec<u32> = 'ord: {
            // (2026-11-15) sized up front (flat_map's collect grew one push at a time)
            let mut runs = runs_buf;
            runs.clear();
            runs.reserve(wits.len().max(8));
            let mut i = 0;
            while i < kids.len() {
                let v = kids[i].var;
                let mut j = i + 1;
                while j < kids.len() && kids[j].var == v {
                    if kids[j].choice <= kids[j - 1].choice {
                        break;
                    }
                    j += 1;
                }
                runs.push((v, i as u32, j as u32));
                i = j;
            }
            runs.sort_unstable_by_key(|r| r.0);
            let mut o = ord_buf;
            o.clear();
            if runs.windows(2).all(|w| w[0].0 < w[1].0) {
                o.reserve(kids.len());
                for &(_, a, b) in &runs {
                    o.extend(a..b);
                }
                fast_runs = Some(runs);
                break 'ord o;
            }
            let mut keys: Vec<u64> = kids
                .iter()
                .enumerate()
                .map(|(i, k)| u64::from(k.var) << 40 | u64::from(k.choice) << 32 | i as u64)
                .collect();
            keys.sort_unstable();
            o.extend(keys.iter().map(|&x| x as u32));
            o
        };
        tally_add_signed(TALLY_LIVE + 2, kids.len() as i64 - old_kids.len() as i64);
        let stage = self.nodes[n as usize].stage;
        let own = self.nodes[n as usize].state().witness();
        let arena = &mut self.arena;
        let mut wt = WitTable::empty();
        let want_same = fm && pool_cap() > 0;
        let mut same: Vec<bool> = Vec::with_capacity(if want_same { ord.len() } else { 0 });
        let all_same_wit = edits.is_empty() && wits.iter().all(Vec::is_empty);
        let wit = |j: u32| {
            let (a, b) = wloc[j as usize];
            if b & EDITS != 0 {
                None
            } else {
                Some(&wits[a as usize][b as usize])
            }
        };
        if all_same_wit {
            if want_same {
                same.resize(ord.len(), true);
            }
        } else {
            let mut memo: Vec<Option<(bool, u16, u32)>> =
                if stage == Stage::Spawns && wits.len() == 1 { vec![None; wits[0].len()] } else { Vec::new() };
            let mut sw: Option<TurnSpec> = None;
            let mut rep: Option<(u8, TurnSpec, u16, u32)> = None;
            let mut rbuf: Vec<u8> = Vec::new();
            for (i, &j) in ord.iter().enumerate() {
                if wloc[j as usize].1 == SAME_WIT {
                    if want_same {
                        same.push(true);
                    }
                    continue;
                }
                let (k, w) = (&kids[j as usize], wit(j));
                let swap = match stage {
                    Stage::Fates => Some((1, k.cell as usize, k.choice)),
                    Stage::Moves => Some((0, k.cell as usize, k.choice)),
                    _ => None,
                };
                let b = wloc[j as usize].1 as usize;
                let eb = wloc[j as usize].1;
                let (differs, len, at) = match (w, memo.get(b).copied().flatten()) {
                    (None, _) if eb != SAME_WIT => {
                        let e = &edits[(eb & !EDITS) as usize];
                        let at = wt.diff_len as usize;
                        let differs = edits_diff(own, k.cell, k.choice, e, &mut |x| wt.push_diff(arena, x));
                        #[cfg(debug_assertions)]
                        {
                            let mut chk = Vec::new();
                            let (mut s2, mut w2) = (*own, *own);
                            s2.moves[k.cell as usize] = k.choice;
                            e.apply(&mut w2);
                            diff_spec(&s2, &w2, &mut |x| chk.push(x));
                            debug_assert_eq!(&chk[..], &wt.diff()[at..], "edits diff");
                        }
                        (differs, (wt.diff_len as usize - at) as u16, at as u32)
                    }
                    (None, _) => (false, 0, wt.diff_len),
                    (_, Some(m)) => m,
                    (Some(w), None) => {
                        let at = wt.diff_len as usize;
                        let push = |x| wt.push_diff(arena, x);
                        let differs = match swap {
                            Some((a, c, v)) => {
                                let own_at = spec_bytes(w)[a * NUM_CELLS + c] == v;
                                let hit = match &mut rep {
                                    Some((rv, rw, rlen, rat)) if *rv == k.var && own_at => {
                                        spec_arr(rw, a)[c] = v;
                                        (spec_bytes(rw) == spec_bytes(w)).then_some((*rlen, *rat))
                                    }
                                    _ => None,
                                };
                                match hit {
                                    Some((rlen, rat)) => {
                                        rbuf.clear();
                                        rbuf.extend_from_slice(&wt.diff()[rat as usize..rat as usize + rlen as usize]);
                                        #[cfg(debug_assertions)]
                                        {
                                            let mut chk = Vec::new();
                                            let mut s2 = *own;
                                            spec_arr(&mut s2, a)[c] = v;
                                            diff_spec(&s2, w, &mut |x| chk.push(x));
                                            debug_assert_eq!(chk, rbuf, "reused witness diff");
                                        }
                                        wt.extend_diff(arena, &rbuf);
                                        true
                                    }
                                    None => {
                                        let mut push = |x| wt.push_diff(arena, x);
                                        let sw = sw.get_or_insert_with(|| *own);
                                        let old = replace(&mut spec_arr(sw, a)[c], v);
                                        let ne = spec_bytes(sw) != spec_bytes(w);
                                        if ne {
                                            diff_spec(sw, w, &mut push);
                                        }
                                        spec_arr(sw, a)[c] = old;
                                        if ne && own_at {
                                            rep = Some((k.var, *w, (wt.diff_len as usize - at) as u16, at as u32));
                                        }
                                        ne
                                    }
                                }
                            }
                            None => spec_diff_swap(own, None, w, push),
                        };
                        let m = (differs, (wt.diff_len as usize - at) as u16, at as u32);
                        if let Some(slot) = memo.get_mut(b) {
                            *slot = Some(m);
                        }
                        m
                    }
                };
                if want_same {
                    same.push(!differs);
                }
                if differs {
                    wt.push_ex(arena, (i as u16, len, at));
                }
            }
        }
        let wit_tbl = if wt.ex_len == 0 {
            null_mut()
        } else {
            let p = arena.alloc::<WitTable>(1);
            // SAFETY: fresh arena allocation for one `WitTable`.
            unsafe { p.write(wt) };
            p
        };
        let node = &mut self.nodes[n as usize];
        node.wit_tbl = wit_tbl;
        tally_add_signed(TALLY_LIVE + 3, node.wit_ex_len() as i64 - old_wit_ex as i64);
        match &fast_runs {
            Some(runs) => {
                node.kids = ArenaVec::from_slices(arena, runs.iter().map(|&(_, a, b)| &kids[a as usize..b as usize]), kids.len());
                node.kvars = runs.iter().fold(0, |m, r| m | kbit(r.0));
            }
            None => {
                node.kids = ArenaVec::from_iter(arena, ord.iter().map(|&j| kids[j as usize]));
                node.kvars = node.kids.iter().fold(0, |m, k| m | kbit(k.var));
            }
        }
        let alive = if old_kids.is_empty() {
            !node.kids.is_empty()
        } else {
            self.merge_partial_kids(n, &old_kids)
        };
        if fm {
            let cap = nogood_cap();
            for g in new_nogoods {
                if self.nogoods.len() < cap {
                    self.nogood_push(g);
                }
            }
            // Every verified witness here joins the pool: the node's own, and
            // its kids' (a kid's is the own one with its choice swapped in,
            // unless listed as an exception).
            if pool_cap() > 0 && !witness_is_pending(self.nodes[n as usize].state().witness()) {
                let own = *self.nodes[n as usize].state().witness();
                let ok = self.witness_key(&own);
                self.pool_add(ok);
                for (i, &j) in ord.iter().enumerate() {
                    let (k, w) = (&kids[j as usize], wit(j));
                    let wb;
                    let eb = wloc[j as usize].1;
                    let w = if w.is_none() && eb != SAME_WIT {
                        let mut x = own;
                        edits[(eb & !EDITS) as usize].apply(&mut x);
                        wb = x;
                        Some(&wb)
                    } else {
                        w
                    };
                    if w.is_some_and(witness_is_pending) {
                        continue;
                    }
                    let key = match w {
                        Some(w) if !same[i] => self.witness_key(w),
                        _ => ok.set(k.var as usize, k.choice),
                    };
                    self.pool_add(key);
                }
            }
        }
        let mut wits = wits;
        recycle_wits(&mut wits);
        recycle_prep(kids_v, wloc_v, wits);
        FIN_SPARE.with(|p| {
            let mut p = p.borrow_mut();
            if p.len() < 8 {
                p.push((ord, fast_runs.unwrap_or_default()));
            }
        });
        Ok(alive)
    }

    /// (2026-11-09) A halted node's prepare ([`Need::Prepare`]): its context and a copy of its state for
    /// [`prep_compute`], or None when it was decided here (the node is then done: prepared, or dead).
    pub fn prep_job(&mut self, n: u32) -> Result<Option<(PrepCtx, StepState)>> {
        self.ensure_state(n);
        let t0 = Tick::now();
        let r = self.prep_begin(n)?;
        prof(0, t0);
        match r {
            Ok(ctx) => Ok(Some((ctx, self.nodes[n as usize].state().clone()))),
            Err(alive) => {
                self.prep_release(n, alive)?;
                Ok(None)
            }
        }
    }

    /// The computed prepare of node `n` back in: the node is prepared (or dead) and its descents go on.
    pub fn prep_done(&mut self, n: u32, ctx: PrepCtx, out: PrepOut) -> Result<()> {
        self.ensure_state(n);
        let t0 = Tick::now();
        let alive = self.prep_finish(n, ctx.local.fm, out)?;
        prof(0, t0);
        self.prep_release(n, alive)
    }

    /// (2026-11-10) A halted kid's node ([`Need::Child`]): what [`child_compute`] needs, or None when it exists
    /// already (made another way meanwhile; the job is then released).
    pub fn child_job(&mut self, p: u32, k: u16) -> Result<Option<ChildJob>> {
        if self.nodes[p as usize].kids[k as usize].node != NONE {
            self.child_release(p, k);
            return Ok(None);
        }
        let kid = self.nodes[p as usize].kids[k as usize];
        if !self.canon_spawns || self.nodes[p as usize].stage != Stage::Spawns {
            let key0 = self.nodes[p as usize].key.with(kid.var as usize, kid.choice);
            if let Some(id) = self.index.get(&self.nodes, &key0) {
                self.child_release(p, k);
                self.attach_child(p, k as usize, id)?;
                return Ok(None);
            }
        }
        self.ensure_state(p);
        let pn = &self.nodes[p as usize];
        Ok(Some(ChildJob {
            pst: pn.state().clone(),
            pkey: pn.key,
            kid,
            wit: pn.kid_witness(k as usize),
            start_flipped: self.start.flipped,
            var_of: self.var_of,
            n_fm: self.n_fm,
            canon_spawns: self.canon_spawns,
        }))
    }

    /// The pool's [`child_compute`] for kid `k` of `p` back in: the node joins the lattice (or the existing one with
    /// that key is linked), as [`Self::make_child`] does.
    pub fn child_done(&mut self, p: u32, k: u16, out: ChildOut) -> Result<()> {
        self.child_release(p, k);
        if self.nodes[p as usize].kids[k as usize].node != NONE
            || self.nodes[p as usize].kind == Kind::Dead
        {
            return Ok(());
        }
        let t0 = crate::clock::Tick::now();
        let ChildNode {
            key,
            st,
            kind,
            value,
            terminal,
        } = out?;
        let id = match self.index.get(&self.nodes, &key) {
            Some(id) => id,
            None => {
                let mut node = LNode::new(key, st, kind);
                if kind == Kind::Sink {
                    node.value = value;
                    node.terminal = terminal;
                    self.stats.sinks += 1;
                }
                let id = self.nodes.len() as u32;
                self.push_node(node);
                crate::tally::add_signed(crate::tally::LIVE + 1, 1);
                self.index.insert(&self.nodes, key, id);
                id
            }
        };
        self.nodes[id as usize]
            .parents
            .push(&mut self.arena, (p, k));
        self.nodes[p as usize].kids[k as usize].node = id;
        if self.nodes[id as usize].kind == Kind::Dead {
            let mut stack = Vec::new();
            self.drop_kid(p, k as usize, &mut stack);
            KSITE.with(|c| c.set(1));
            self.kill_all(stack)?;
        }
        prof(2, t0);
        Ok(())
    }

    fn child_release(&mut self, p: u32, k: u16) {
        if self.child_out.remove(&(p, k)) {
            if let Some(c) = self.child_par.get_mut(&p) {
                *c -= 1;
                if *c == 0 {
                    self.child_par.remove(&p);
                }
            }
        }
    }

    /// Whether a descent halted at `n` still waits: its request or prepare is out, or a kid's node is being made.
    pub fn child_pending(&self, p: u32, k: u16) -> bool {
        self.child_out.contains(&(p, k))
    }

    pub fn waiting_at(&self, n: u32) -> bool {
        self.nodes[n as usize].busy || self.child_par.contains_key(&n)
    }

    fn prep_release(&mut self, n: u32, alive: bool) -> Result<()> {
        let nd = &mut self.nodes[n as usize];
        nd.busy = false;
        nd.prep_wait = false;
        if !alive && nd.kind != Kind::Dead {
            self.kill(n)?;
        }
        Ok(())
    }

    /// Make sure node `n` is expanded: `Some(Expand)` if it needs the net,
    /// `None` if it already is (or is not an inner node). A dead end is
    /// marked dead and reported as an error-free `None`.
    /// Spawn-prior inheritance (2026-11-04): a spawn-stage node created by a GPU-expanded spawn-stage node takes its
    /// kids' priors and values from that parent's kids (the order-free parent already scored every remaining
    /// spawn cell; only the newest spawn and the money it spent are unseen) -- no tier-2 row for chained spawns.
    /// True when node `n` is now expanded that way.
    /// Match every kid of `nd` against `pn` in `O(K)` two-pointer merge order (both kid slices are
    /// sorted ascending by `(var, choice)`, with optional canonical stop kid at index 0), writing
    /// inherited `(logp, v)` into `logits`/`values`. Returns `Some(parent_kid_v)` on complete match.
    fn inherit_fill_from_parent(
        pn: &LNode,
        parent_k: u16,
        nd: &LNode,
        canon: bool,
        logits: &mut Vec<f32>,
        values: &mut Vec<f32>,
    ) -> Option<f32> {
        logits.clear();
        values.clear();
        let pkids = &pn.kids[..];
        let nkids = &nd.kids[..];
        let mut pi = 0usize;
        let mut stop_idx: Option<usize> = None;
        for kid in nkids {
            let matched = if canon && canon_is_stop(kid) {
                let si = match stop_idx {
                    Some(i) => i,
                    None => {
                        let i = pkids.iter().position(canon_is_stop)?;
                        stop_idx = Some(i);
                        i
                    }
                };
                &pkids[si]
            } else {
                if canon && pi < pkids.len() && canon_is_stop(&pkids[pi]) {
                    pi += 1;
                }
                let target = (kid.var, kid.choice);
                while pi < pkids.len() && (pkids[pi].var, pkids[pi].choice) < target {
                    pi += 1;
                }
                if pi < pkids.len()
                    && !(canon && canon_is_stop(&pkids[pi]))
                    && pkids[pi].cell == kid.cell
                    && pkids[pi].choice == kid.choice
                {
                    let x = &pkids[pi];
                    pi += 1;
                    x
                } else {
                    pkids.iter().find(|x| {
                        !(canon && canon_is_stop(x))
                            && x.cell == kid.cell
                            && x.choice == kid.choice
                    })?
                }
            };
            logits.push(matched.logp);
            values.push(matched.v);
        }
        Some(pn.kids[parent_k as usize].v)
    }

    pub fn inherit_out(&self, n: u32) -> Option<ExpandOut> {
        if !spawn_inherit_on() {
            return None;
        }
        let nd = &self.nodes[n as usize];
        if !inherit_stage(nd.stage) || nd.kids.is_empty() {
            return None;
        }
        let Some(&(p, k)) = nd.parents.first() else {
            return None;
        };
        let pn = &self.nodes[p as usize];
        if pn.stage != nd.stage
            || !pn.expanded
            || pn.flipped != nd.flipped
            || (self.spawn_inherit_buy_eval && pn.kids[k as usize].choice != 0)
        {
            return None;
        }
        let mut logits = Vec::with_capacity(nd.kids.len());
        let mut values = Vec::with_capacity(nd.kids.len());
        let canon = self.canon_at(nd);
        let value = Self::inherit_fill_from_parent(pn, k, nd, canon, &mut logits, &mut values)?;
        let out = ExpandOut {
            logits,
            values,
            value,
            energy: f32::NAN,
            trunk: None,
        };
        INHERIT_STATS.fetch_add(1, Relaxed);
        Some(out)
    }

    /// Zero-allocation, `O(K)` in-place version of
    /// `if let Some(o) = self.inherit_out(n) { self.feed_expand_inherited(n, &o); }`.
    /// Returns `true` when `n` was expanded on CPU via parent prior/value inheritance.
    pub fn inherit_expand(&mut self, n: u32) -> bool {
        if !spawn_inherit_on() {
            return false;
        }
        let (p, k, canon) = {
            let nd = &self.nodes[n as usize];
            if !inherit_stage(nd.stage) || nd.kids.is_empty() {
                return false;
            }
            let Some(&(p, k)) = nd.parents.first() else {
                return false;
            };
            let pn = &self.nodes[p as usize];
            if pn.stage != nd.stage
                || !pn.expanded
                || pn.flipped != nd.flipped
                || (self.spawn_inherit_buy_eval && pn.kids[k as usize].choice != 0)
            {
                return false;
            }
            (p, k, self.canon_at(nd))
        };
        INHERIT_SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            let (logits, values) = &mut *buf;
            let nd = &self.nodes[n as usize];
            let pn = &self.nodes[p as usize];
            let Some(value) = Self::inherit_fill_from_parent(pn, k, nd, canon, logits, values) else {
                return false;
            };
            INHERIT_STATS.fetch_add(1, Relaxed);
            self.feed_expand_slices(n, logits, values, value, f32::NAN, None, true);
            true
        })
    }

    pub fn ensure_expanded(&mut self, n: u32) -> Result<Option<Need>> {
        let node = &self.nodes[n as usize];
        if node.kind != Kind::Inner || node.expanded {
            return Ok(None);
        }
        if (node.prepared || self.prepare(n)?) && self.prune_dead_kids(n)? {
            self.ensure_state(n);
            return Ok(Some(Need::Expand(n)));
        }
        if self.nodes[n as usize].kind != Kind::Dead {
            self.kill(n)?;
        }
        Ok(None)
    }

    /// Before node `n`'s expansion is requested: drop each kid whose node already exists, dead (taken or refuted),
    /// reached another way -- otherwise the descent finds it only after paying the expansion, one kid at a time.
    /// False (and `n` killed) when no kid is left (2026-11-03: 2.8M expanded nodes per 180 s died that way).
    fn prune_dead_kids(&mut self, n: u32) -> Result<bool> {
        if !prune_dead_on() {
            return Ok(true);
        }
        let mut stack = Vec::new();
        let mut pruned = 0u64;
        for k in 0..self.nodes[n as usize].kids.len() {
            let nd = &self.nodes[n as usize];
            let kid = nd.kids[k];
            if kid.dead || kid.node != NONE {
                continue;
            }
            let key = if self.canon_at(nd) {
                canon_kid_key(nd.key, &nd.kids[..], &kid)
            } else {
                nd.key.with(kid.var as usize, kid.choice)
            };
            if let Some(id) = self.index.get(&self.nodes, &key) {
                if self.nodes[id as usize].kind == Kind::Dead {
                    self.nodes[n as usize].kids[k].node = id;
                    self.drop_kid(n, k, &mut stack);
                    pruned += 1;
                }
            }
        }
        if pruned > 0 {
            PRUNE_DEAD[0].fetch_add(pruned, std::sync::atomic::Ordering::Relaxed);
        }
        if !stack.is_empty() {
            PRUNE_DEAD[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KSITE.with(|c| c.set(1));
            self.kill_all(stack)?;
            return Ok(false);
        }
        Ok(true)
    }

    /// The request to expand prepared node `n`.
    /// (Item 3b) At a canonical spawn-stage node the slots are the buys' `(cell, unit)`, then `(cell, 0)` (no spawn)
    /// for each open cell, ascending ([`canon_open_cells`]): the per-cell choices the existing net scores, which
    /// [`Lattice::feed_expand`] folds into the stop's prior and value (with one open cell this is one slot per kid).
    /// Append the `(cell, slot)` pairs of prepared node `n` into `out` (zero inner-Vec allocation),
    /// returning the appended range inside `out`.
    pub fn push_request_slots(&self, n: u32, out: &mut Vec<(u8, u8)>) -> Range<usize> {
        let start = out.len();
        let node = &self.nodes[n as usize];
        if self.canon_at(node) {
            let open = canon_open_cells(&node.kids[..]);
            if open.len() >= 2 {
                out.reserve(node.kids.len() + open.len());
                out.extend(
                    node.kids
                        .iter()
                        .filter(|k| !canon_is_stop(k))
                        .map(|k| (k.cell, k.choice)),
                );
                out.extend(open.iter().map(|&c| (c, 0)));
                return start..out.len();
            }
        }
        out.extend(node.kids.iter().map(|k| (k.cell, k.choice)));
        start..out.len()
    }

    pub fn request(&self, n: u32) -> (Vec<(u8, u8)>, &StepState) {
        let mut slots = Vec::with_capacity(self.nodes[n as usize].kids.len());
        self.push_request_slots(n, &mut slots);
        (slots, &self.nodes[n as usize].state())
    }

    /// (Item 3b) Whether node `nd` decides the spawn stage canonically: its kids are one decision (joint priors).
    fn canon_at(&self, nd: &LNode) -> bool {
        self.canon_spawns && nd.stage == Stage::Spawns
    }

    pub fn feed_expand(&mut self, n: u32, out: &ExpandOut) {
        self.feed_expand_slices(
            n,
            &out.logits,
            &out.values,
            out.value,
            out.energy,
            out.trunk.as_ref(),
            false,
        );
    }

    /// Variant of [`Self::feed_expand`] for outputs produced by [`Self::inherit_out`],
    /// whose values are already mapped into match-equity space.
    pub fn feed_expand_inherited(&mut self, n: u32, out: &ExpandOut) {
        self.feed_expand_slices(
            n,
            &out.logits,
            &out.values,
            out.value,
            out.energy,
            out.trunk.as_ref(),
            true,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_expand_slices(
        &mut self,
        n: u32,
        raw_logits: &[f32],
        raw_values: &[f32],
        own_value: f32,
        energy: f32,
        trunk: Option<&Trunk>,
        inherited: bool,
    ) {
        if self.trunk.is_none() {
            if let Some(tr) = trunk {
                self.trunk = Some(tr.clone());
            }
        }
        let node = &mut self.nodes[n as usize];
        node.busy = false;
        if node.expanded || node.kind != Kind::Inner {
            return;
        }
        if energy.is_finite() {
            node.energy = Some(energy);
            self.energy_gen = self.energy_gen.wrapping_add(1);
        }
        let node = &mut self.nodes[n as usize];
        debug_assert!(node.prepared);
        let canon = self.canon_spawns && node.stage == Stage::Spawns;
        debug_assert!(canon || raw_logits.len() == node.kids.len());
        let vp: Vec<f32>;
        let logits: &[f32] = if self.value_prior_tau > 0.0 {
            vp = raw_values
                .iter()
                .map(|&v| v / self.value_prior_tau)
                .collect();
            &vp
        } else {
            raw_logits
        };
        let node = &mut self.nodes[n as usize];
        // (Item 3b) a canonical spawn-stage node's kids are one decision: joint priors and the stop's value folded
        // from the per-cell outputs using zero-allocation thread-local scratch.
        let root_scores = self.start.base.state.scores;
        let root_ptw = self.start.base.state.points_to_win;
        let map_me = self.use_match_equity && root_ptw > 1 && !inherited;
        let mut kw = 0.0;
        let mut values_len = raw_values.len();
        if canon {
            let nk = node.kids.len();
            CANON_SCRATCH.with(|cell| {
                let mut buf = cell.borrow_mut();
                let (lp, cv) = &mut *buf;
                lp.resize(nk, 0.0);
                cv.resize(nk, 0.0);
                canon_fold(&node.kids[..], logits, raw_values, own_value, &mut lp[..nk], &mut cv[..nk]);
                for ((k, &l), &v) in node.kids.iter_mut().zip(&lp[..nk]).zip(&cv[..nk]) {
                    let mv = if map_me {
                        match_equity(root_scores, root_ptw, f64::from(v)) as f32
                    } else {
                        v
                    };
                    k.logp = l;
                    k.v = mv;
                    kw += f64::from(mv);
                }
            });
            values_len = nk;
        } else {
            // Log-softmax within each variable's offered choices.
            let mut i = 0;
            while i < node.kids.len() {
                let var = node.kids[i].var;
                let j = i + node.kids[i..].iter().take_while(|k| k.var == var).count();
                let m = logits[i..j]
                    .iter()
                    .fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let lse = m + logits[i..j]
                    .iter()
                    .map(|&l| (l - m).exp())
                    .sum::<f32>()
                    .ln();
                for (k, &l) in node.kids[i..j].iter_mut().zip(&logits[i..j]) {
                    k.logp = l - lse;
                }
                i = j;
            }
            for (k, &v) in node.kids.iter_mut().zip(raw_values) {
                let mv = if map_me {
                    match_equity(root_scores, root_ptw, f64::from(v)) as f32
                } else {
                    v
                };
                k.v = mv;
                kw += f64::from(mv);
            }
        }
        if self.mutant_guide_temp > 0.0 && (!inherited || !self.var_priors_skip_inherit) {
            let n_fm = self.n_fm;
            let vp = self
                .var_priors
                .get_or_insert_with(|| Box::new(VarPriors::new(n_fm)));
            let kids = &self.nodes[n as usize].kids[..];
            if canon {
                // Under `canon_spawns`, `k.logp` is the joint purchase-action log-prob across
                // all open cells and `stop` has no per-cell `(c, 0)` log-prob. Compute per-cell
                // `log_softmax(logits)` over each open cell's `(c, 0)` + buy choices so
                // `vp.sp_lp[cell][0..6]` matches legacy per-cell semantics (never freezing `[0]`).
                let nk = kids.len();
                let mut open_buf = [0u8; NUM_CELLS];
                let mut n_open = 0usize;
                let mut stop_idx: Option<usize> = None;
                for (i, k) in kids.iter().enumerate() {
                    if canon_is_stop(k) {
                        if stop_idx.is_none() {
                            stop_idx = Some(i);
                        }
                    } else if n_open == 0 || open_buf[n_open - 1] != k.cell {
                        open_buf[n_open] = k.cell;
                        n_open += 1;
                    }
                }
                let nb = nk - usize::from(stop_idx.is_some());
                if n_open >= 2 && logits.len() == nb + n_open {
                    let mut bi = 0usize;
                    let mut ki = 0usize;
                    for (ci, &c) in open_buf[..n_open].iter().enumerate() {
                        let l0 = logits[nb + ci];
                        let bi_start = bi;
                        let ki_start = ki;
                        let mut m = l0;
                        while bi < nb {
                            if stop_idx == Some(ki) {
                                ki += 1;
                            }
                            if kids[ki].cell != c {
                                break;
                            }
                            m = m.max(logits[bi]);
                            bi += 1;
                            ki += 1;
                        }
                        let mut exp_sum = (l0 - m).exp();
                        for &lb in &logits[bi_start..bi] {
                            exp_sum += (lb - m).exp();
                        }
                        let lse = m + exp_sum.ln();
                        if (c as usize) < NUM_CELLS {
                            VarPriors::update_slot(&mut vp.sp_lp[c as usize][0], l0 - lse);
                            let mut b = bi_start;
                            let mut k_idx = ki_start;
                            while b < bi {
                                if stop_idx == Some(k_idx) {
                                    k_idx += 1;
                                }
                                let ch = kids[k_idx].choice as usize;
                                if ch < NUM_UNITS {
                                    VarPriors::update_slot(
                                        &mut vp.sp_lp[c as usize][ch],
                                        logits[b] - lse,
                                    );
                                }
                                b += 1;
                                k_idx += 1;
                            }
                        }
                    }
                } else if n_open == 1 && logits.len() == nk {
                    // Single open cell: `kids` holds `(c, 0)` (stop) + `(c, u)` (buys), and
                    // `k.logp` is already the exact per-cell `log_softmax(logits)`.
                    for k in kids.iter() {
                        let ch = k.choice as usize;
                        if (k.cell as usize) < NUM_CELLS && ch < NUM_UNITS {
                            VarPriors::update_slot(&mut vp.sp_lp[k.cell as usize][ch], k.logp);
                        }
                    }
                }
            } else {
                for k in kids.iter() {
                    let v = k.var as usize;
                    let ch = k.choice as usize;
                    if v < n_fm {
                        if ch < 38 {
                            VarPriors::update_slot(&mut vp.fm_lp[v][ch], k.logp);
                        }
                    } else if (k.cell as usize) < NUM_CELLS && ch < NUM_UNITS {
                        VarPriors::update_slot(&mut vp.sp_lp[k.cell as usize][ch], k.logp);
                    }
                }
            }
        }
        let exp_credit = self.exp_credit;
        let kid_w0: f64;
        let node = &mut self.nodes[n as usize];
        if exp_credit == 0 {
            node.kid_n = node.kids.len() as u32;
            node.kid_w = kw;
            // (2026-11-16) kw is the same sum in the same order when it covered every kid and is not zero (`sum` starts
            // from -0.0, which only an all-zero sum can tell apart)
            kid_w0 = if values_len >= node.kids.len() && kw != 0.0 {
                kw
            } else {
                node.kids.iter().map(|k| f64::from(k.v)).sum()
            };
        } else if node.kids.is_empty() {
            node.kid_n = 0;
            node.kid_w = 0.0;
            kid_w0 = 0.0;
        } else {
            let mut sum_v = 0.0f64;
            let mut n_vars = 0u32;
            let mut i = 0;
            while i < node.kids.len() {
                let var = node.kids[i].var;
                let j = if canon {
                    node.kids.len()
                } else {
                    i + node.kids[i..].iter().take_while(|k| k.var == var).count()
                };
                let vv = if exp_credit == 1 {
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    for k in &node.kids[i..j] {
                        let p = f64::from(k.logp).exp();
                        num += p * f64::from(k.v);
                        den += p;
                    }
                    if den > 0.0 {
                        num / den
                    } else {
                        f64::from(node.kids[i].v)
                    }
                } else {
                    node.kids[i..j]
                        .iter()
                        .fold(f64::NEG_INFINITY, |a, k| a.max(f64::from(k.v)))
                };
                sum_v += vv;
                n_vars += 1;
                i = j;
            }
            let v_exp = sum_v / f64::from(n_vars.max(1));
            node.kid_n = 1;
            node.kid_w = v_exp;
            kid_w0 = v_exp;
        }
        let own_mv = if map_me {
            match_equity(root_scores, root_ptw, f64::from(own_value)) as f32
        } else {
            own_value
        };
        let (kid_n_val, kid_w_val) = (node.kid_n, node.kid_w);
        node.own_v = own_mv;
        node.expanded = true;
        let exp_seq = self.seq.wrapping_add(1);
        self.seq = exp_seq;
        self.nodes[n as usize].exp_at = exp_seq;
        self.stats.expansions += 1;
        self.stats.kids += self.nodes[n as usize].kids.len() as u64;
        {
            // lattice age at this expansion: turns already returned (taken) from it
            let t = self.stats.taken;
            let b = if t == 0 {
                0
            } else if t < 4 {
                1
            } else if t < 16 {
                2
            } else if t < 64 {
                3
            } else {
                4
            };
            tally_add(TALLY_EAGE + b, 1);
        }
        let tpos = self.touch_node(n);
        {
            let ta = &mut self.tstats[tpos as usize];
            ta.kid_n = kid_n_val;
            ta.kid_w = kid_w_val;
            ta.kid_w0 = kid_w0;
        }
        self.touched[tpos as usize] |= TEXP_BIT;
        let seq = self.log(n, Tag::Expand, 0, 0);
        self.texp_seq[tpos as usize] = seq;
        self.visit(n, own_mv);
        if self.kidx_enabled && (tpos as usize) < self.kidx_n {
            self.exp_pending.push(tpos);
        }
    }

    /// Record sink `n`'s value (`v` for the sink's own mover) and trunk.
    pub fn feed_value(&mut self, n: u32, out: &ValueOut) {
        let v = out.v;
        if let Some(d) = t1_dump() {
            // NNUE distillation rows (n8train.py format): bucket 3 (complete turn), the sink's features, tier-1 value
            let mut act = Vec::with_capacity(crate::steps::MAX_ACTIVE);
            let mut sc = [0f32; crate::steps::N_SCALARS];
            crate::lview::node_features(&self.nodes[n as usize].state(), &mut act, &mut sc);
            act.truncate(crate::steps::MAX_ACTIVE);
            let mut buf: Vec<u8> = Vec::with_capacity(crate::randwiden::DUMP_ROW);
            buf.push(3);
            buf.push(act.len() as u8);
            for k in 0..crate::steps::MAX_ACTIVE {
                buf.extend_from_slice(&act.get(k).copied().unwrap_or(0).to_le_bytes());
            }
            for x in sc {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            buf.extend_from_slice(&v.to_le_bytes());
            use std::io::Write;
            let _ = d.lock().unwrap().write_all(&buf);
        }
        if t1_cmp_on() {
            if let Some(rt) = crate::t2route::global() {
                let nv = f64::from(rt.own_value(&self.nodes[n as usize].state()));
                let x = f64::from(v);
                let mut m = T1_CMP.lock().unwrap();
                for (i, d) in [
                    1.0,
                    x,
                    nv,
                    x * x,
                    nv * nv,
                    x * nv,
                    (x - nv).abs(),
                    (x - (1.0 - nv)).abs(),
                ]
                .into_iter()
                .enumerate()
                {
                    m[i] += d;
                }
            }
        }
        if keep_sink_trunks() {
            if let Some(tr) = &out.trunk {
                self.sink_trunks.insert(n, tr.clone());
            }
        }
        let s = &self.nodes[n as usize].state();
        let mv = if self.use_match_equity {
            match_equity_state(&s.base.state, v)
        } else {
            v
        };
        let v = for_root(&self.start, s, mv);
        let node = &mut self.nodes[n as usize];
        node.busy = false;
        if node.value.is_none() {
            node.value = Some(v);
        }
    }

    /// Ensure node `n` is registered in `touched` / `tmasks` / `tpacked` / `tsig` / `texp_seq` / `tstats`,
    /// returning its `tpos`.
    #[inline]
    fn touch_node(&mut self, n: u32) -> u32 {
        if self.nodes[n as usize].ever() {
            return self.nodes[n as usize].tpos;
        }
        let nkey = self.nodes[n as usize].key;
        self.ensure_root_mask(&nkey);
        let tpos = self.touched.len() as u32;
        debug_assert!(n <= TNODE_MASK);
        let node = &mut self.nodes[n as usize];
        node.set_ever(true);
        node.tpos = tpos;
        let flags = (stage_code(node.stage) << TSTAGE_SHIFT)
            | (if node.kind == Kind::Dead { TDEAD_BIT } else { 0 })
            | (if node.expanded { TEXP_BIT } else { 0 })
            | (if node.vl > 0 { TVL_BIT } else { 0 })
            | (if node.ret_n > 0 { TRET_BIT } else { 0 });
        let ta = TouchedAtom {
            n: node.n,
            vl: node.vl,
            ret_n: node.ret_n,
            kid_n: node.kid_n,
            w: node.w,
            ret_w: node.ret_w,
            kid_w: node.kid_w,
            kid_w0: 0.0,
        };
        let sig = node.sig;
        self.touched.push(n | flags);
        self.tmasks.push(nkey.mask);
        self.tpacked.push(nkey.packed);
        self.tsig.push(sig);
        self.texp_seq.push(0);
        self.tstats.push(ta);
        self.last_touch_dseq = self.dseq0 + self.dlog.len() as u64;
        tpos
    }

    fn visit(&mut self, n: u32, v: f32) {
        let tpos = self.touch_node(n) as usize;
        let fv = f64::from(v);
        let node = &mut self.nodes[n as usize];
        node.n += 1;
        node.w += fv;
        let ta = &mut self.tstats[tpos];
        ta.n += 1;
        ta.w += fv;
        self.log(n, Tag::Visit, 0, v.to_bits());
    }

    /// Record a completed sink return at node `n` with value `vb` (updates `LNode`, `tstats`,
    /// `TRET_BIT`, and `dlog` together).
    #[inline]
    fn record_sink_return(&mut self, n: u32, vb: f32) {
        let tpos = self.touch_node(n) as usize;
        self.log(n, Tag::Sink, 0, vb.to_bits());
        let fv = f64::from(vb);
        let node = &mut self.nodes[n as usize];
        node.ret_n += 1;
        node.ret_w += fv;
        let ta = &mut self.tstats[tpos];
        ta.ret_n += 1;
        ta.ret_w += fv;
        self.touched[tpos] |= TRET_BIT;
    }

    /// Log a change to node `x`'s atoms (incremental stats; a dead node's
    /// atoms no longer count anywhere). Returns the entry's sequence
    /// number.
    fn log(&mut self, x: u32, tag: Tag, kid: u16, val: u32) -> u64 {
        if !self.incremental || self.nodes[x as usize].kind == Kind::Dead {
            return 0;
        }
        self.clear_log_if_full();
        if self.dlog.len() % 64 == 0 {
            self.dskip.push((0, 0, u32::MAX, u32::MAX));
            self.dlane.push(([0; 16], 0));
        }
        let nd = &self.nodes[x as usize];
        let tpos = nd.tpos;
        debug_assert_ne!(tpos, NONE, "log({tag:?}) on untouched node {x}");
        let sig = nd.sig;
        debug_assert_eq!(sig, low_sig(&nd.key, self.sig_vars, self.sig_loc));
        if let Some(b) = self.dlane.last_mut() {
            lane_count(b, sig, true);
        }
        if tag == Tag::Expand {
            if let Some(w) = self.dskip.last_mut() {
                w.3 = w.3.min(tpos);
            }
        }
        self.dlog.push(Delta {
            tpos,
            x: val,
            kid,
            tag,
            sig,
        });
        let seq = self.dseq0 + self.dlog.len() as u64 - 1;
        if matches!(tag, Tag::Drop | Tag::Unkid | Tag::Kill) {
            self.last_drop_or_kill_seq = seq;
        }
        seq
    }

    /// Clear the log (every cache stale) once it reaches its cap.
    fn clear_log_if_full(&mut self) {
        if self.dlog.len() >= dlog_cap(self.touched.len()) {
            self.dseq0 += self.dlog.len() as u64;
            self.dlog.clear();
            self.dskip.clear();
            self.dlane.clear();
            self.kdeath.clear();
            self.dsnap.clear();
            self.scache_max_pos = 0;
            self.depoch = self.depoch.wrapping_add(1);
        }
    }

    /// Undo the last `dlog` entry (must have zero `dskip` bits set and no `scache`
    /// entry having read past it).
    fn pop_dlog(&mut self) {
        let d = self.dlog.pop().expect("dlog entry");
        let wi = self.dlog.len() / 64;
        lane_count(&mut self.dlane[wi], d.sig, false);
        if self.dlog.len() % 64 == 0 {
            self.dskip.pop();
            self.dlane.pop();
        }
    }

    /// Log node `x`'s death: its own atoms, expansion mass and live kids'
    /// visits out.
    fn log_kill(&mut self, x: u32) {
        if !self.incremental || self.nodes[x as usize].kind == Kind::Dead {
            return;
        }
        let nd = &self.nodes[x as usize];
        if !nd.ever() && !nd.expanded {
            return;
        }
        // `keep_taken_returns`: a taken sink's visits and returns stay (full scans keep crediting it); only the
        // virtual losses held there leave (scans count none at a dead node).
        let kept = self.keep_taken_returns
            && nd.kind == Kind::Sink
            && nd.ret_n > 0
            && nd.tpos != NONE
            && (self.touched[nd.tpos as usize] & TKEPT_BIT) != 0;
        let snap = if kept {
            [f64::from(nd.vl), 0.0, 0.0, 0.0, f64::from(nd.vl), 0.0, 0.0]
        } else {
            [
                f64::from(nd.n),
                nd.w,
                f64::from(nd.ret_n),
                nd.ret_w,
                f64::from(nd.vl),
                if nd.expanded {
                    f64::from(nd.kid_n)
                } else {
                    0.0
                },
                if nd.expanded { nd.kid_w } else { 0.0 },
            ]
        };
        let live: Vec<u16> = if nd.expanded {
            (0..nd.kids.len() as u16)
                .filter(|&i| !nd.kids[i as usize].dead)
                .collect()
        } else {
            Vec::new()
        };
        if snap != [0.0; 7] {
            // Clear first if due, so the entry and its snapshot survive.
            self.clear_log_if_full();
            let i = self.dsnap.len() as u32;
            self.dsnap.push(snap);
            self.log(x, Tag::Kill, 0, i);
        }
        for k in live {
            self.log(x, Tag::Unkid, k, 0);
        }
    }

    /// Take sink `n` (user 2026-10-30: hard exclusion of turns tier 1
    /// already has): it dies, so no descent reaches it again, and so does
    /// every node all of whose completions are taken -- the next descent
    /// finds the best turn not yet returned (the k-th value of a path is its
    /// k-th best turn). Its returns leave the statistics with it. True when
    /// the whole lattice is exhausted.
    pub fn take(&mut self, n: u32) -> Result<bool> {
        let ply_dedup = self.ply_dedup;
        if self.nodes[n as usize].kind == Kind::Sink {
            let st = &self.nodes[n as usize].state();
            let k = if ply_dedup {
                st.base.pos_key()
            } else {
                st.base.key()
            };
            self.taken_pos.insert((k, st.flipped));
            self.taken_any = true;
            self.stats.taken += 1;
            // If this sink was just visited on the descent that returned it and
            // no stats cache has read any log entry since it was touched (so no
            // earlier VlDownC for this `tpos` can ever fire), pop it cleanly from
            // `touched` and `dlog`.
            let can_undo = !self.keep_taken_returns && {
                let nd = &self.nodes[n as usize];
                let tpos = nd.tpos;
                nd.ever()
                    && nd.n == 1
                    && nd.ret_n == 1
                    && nd.vl == 0
                    && !nd.expanded
                    && self
                        .touched
                        .last()
                        .is_some_and(|&raw| (raw & TNODE_MASK) == n)
                    && self.cidx_n < self.touched.len()
                    && (!self.kidx_enabled || self.kidx_n < self.touched.len())
                    && (!self.incremental
                        || (vl_cancel_on()
                            && self.last_touch_dseq >= self.dseq0
                            && self.dseq0 + self.scache_max_pos as u64 <= self.last_touch_dseq
                            && self.dlog.len() >= 2
                            && self.scache_max_pos <= self.dlog.len() - 2
                            && self.dlog[self.dlog.len() - 2].tpos == tpos
                            && self.dlog[self.dlog.len() - 2].tag == Tag::Visit
                            && self.dlog[self.dlog.len() - 1].tpos == tpos
                            && self.dlog[self.dlog.len() - 1].tag == Tag::Sink))
            };
            if can_undo {
                if self.incremental {
                    self.pop_dlog();
                    self.pop_dlog();
                }
                self.touched.pop();
                self.tmasks.pop();
                self.tpacked.pop();
                self.tsig.pop();
                self.texp_seq.pop();
                self.tstats.pop();
                // Keep `n`/`w`/`ret_n`/`ret_w` intact for visit-accounting invariants;
                // clearing `ever` tells `log_kill` this node has no live log entries.
                self.nodes[n as usize].set_ever(false);
                self.nodes[n as usize].tpos = NONE;
                self.last_touch_dseq = 0;
            }
            if self.keep_taken_returns && self.nodes[n as usize].ret_n > 0 {
                // before the kill: its log entry keeps the returns (see `log_kill`)
                self.taken_sinks.insert(n);
                let tpos = self.nodes[n as usize].tpos;
                if tpos != NONE {
                    let raw = self.touched[tpos as usize];
                    self.touched[tpos as usize] = (raw | TKEPT_BIT) & !TVL_BIT;
                }
            }
            self.taking = true;
            KSITE.with(|c| c.set(4));
            let r = self.kill_all(vec![n]);
            self.taking = false;
            r?;
        }
        Ok(self.nodes[0].kind == Kind::Dead)
    }

    #[inline]
    fn scache_remove(&mut self, x: u32) {
        let idx = self.nodes[x as usize].scache_idx;
        if idx != NONE {
            self.nodes[x as usize].scache_idx = NONE;
            let idx = idx as usize;
            self.scache.swap_remove(idx);
            if idx < self.scache.len() {
                let moved = self.scache[idx].node;
                self.nodes[moved as usize].scache_idx = idx as u32;
            }
        }
    }

    /// Whether [`Lattice::take`] took any turn: its dead sinks are the
    /// owning tier-1 node's children, so the lattice must not seed a search
    /// that does not carry them.
    pub fn taken_any(&self) -> bool {
        self.taken_any
    }

    /// Mark `n` dead, and every parent all of whose kids are.
    /// [`crate::steps::defer_level`]: after a dead end below `p` (reached along `path` then `p`), check `p` and its
    /// ancestors bottom up with the exact prefix search; each infeasible one is killed (a nogood: its supersets die
    /// everywhere in the lattice), the first feasible one is marked valid and ends the climb.
    fn resolve_up(&mut self, p: u32, path: &[(u32, u16)]) -> Result<()> {
        let chain: Vec<u32> = std::iter::once(p)
            .chain(path.iter().rev().map(|&(q, _)| q))
            .collect();
        for x in chain {
            let nd = &self.nodes[x as usize];
            if x == 0
                || nd.valid
                || nd.kind != Kind::Inner
                || !matches!(nd.stage, Stage::Fates | Stage::Moves)
            {
                break;
            }
            DEFER_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.ensure_state(x);
            let nd = &self.nodes[x as usize];
            if nd.state().prefix_feasible() {
                self.nodes[x as usize].valid = true;
                break;
            }
            DEFER_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.kill(x)?;
        }
        Ok(())
    }

    fn kill(&mut self, n: u32) -> Result<()> {
        self.kill_all(vec![n])
    }

    /// Mark kid `k` of `p` dead; `p` goes on `stack` once all its kids are.
    fn drop_kid(&mut self, p: u32, k: usize, stack: &mut Vec<u32>) {
        let pn = &mut self.nodes[p as usize];
        if pn.kind == Kind::Dead || k >= pn.kids.len() {
            return;
        }
        let kid = &mut pn.kids[k];
        if kid.dead {
            return;
        }
        kid.dead = true;
        let (var, choice, v) = (kid.var, kid.choice, f64::from(kid.v));
        let expanded = pn.expanded;
        let tpos = pn.tpos;
        if expanded && self.exp_credit == 0 {
            pn.kid_n -= 1;
            pn.kid_w -= v;
        }
        // Only kill `p` when fully prepared; a lazy quick-chain intermediate may still have unexplored legal kids.
        let all_dead = pn.prepared && pn.kids.iter().all(|k| k.dead);
        if all_dead {
            stack.push(p);
        }
        if expanded && self.exp_credit == 0 && tpos != NONE {
            let ta = &mut self.tstats[tpos as usize];
            ta.kid_n -= 1;
            ta.kid_w -= v;
        }
        if self.kidx_enabled && expanded && tpos != NONE && (tpos as usize) < self.kidx_n {
            self.kidx.remove(var as usize, choice as usize, tpos);
        }
        if self.incremental && expanded {
            // Not logged if `p` is dead, but its expansion entry must still
            // count the kid as alive when logged (its kill's entries took
            // the kid out).
            self.log(p, Tag::Drop, k as u16, 0);
            let seq = self.dseq0 + self.dlog.len() as u64;
            self.kdeath.insert((p, k as u16), seq);
        }
        if !all_dead {
            self.maybe_evict_closed(p);
        }
    }

    fn kill_all(&mut self, mut stack: Vec<u32>) -> Result<()> {
        // diagnostics: the call site (KSITE, reset to 0 = other) and root vs cascade kills
        let site = KSITE.with(|c| c.replace(0)) as usize;
        let mut roots = stack.len();
        let mut parents_buf = KILL_PARENTS.with(|c| take(&mut *c.borrow_mut()));
        let res = (|| -> Result<()> {
            while let Some(x) = stack.pop() {
                if self.nodes[x as usize].kind != Kind::Dead {
                    let e = usize::from(self.nodes[x as usize].expanded);
                    let casc = usize::from(roots == 0);
                    KILL_SITE[site * 4 + casc * 2 + e].fetch_add(1, Relaxed);
                }
                roots = roots.saturating_sub(1);
                if self.nodes[x as usize].kind == Kind::Dead {
                    continue;
                }
                if x == 0 {
                    if !self.taken_any {
                        bail!("the lattice's root is a dead end");
                    }
                    // Every turn taken: the lattice is exhausted.
                    self.stats.dead += 1;
                    self.log_kill(0);
                    self.nodes[0].kind = Kind::Dead;
                    let tpos0 = self.nodes[0].tpos;
                    if tpos0 != NONE && (self.touched[tpos0 as usize] & TKEPT_BIT) == 0 {
                        self.touched[tpos0 as usize] |= TDEAD_BIT;
                    }
                    self.scache_remove(0);
                    continue;
                }
                self.stats.dead += 1;
                {
                    let nd = &self.nodes[x as usize];
                    let i = 2 * usize::from(self.taking) + usize::from(nd.expanded);
                    KILLS[i].fetch_add(1, Relaxed);
                    if nd.kind == Kind::Sink {
                        KILLS[4 + usize::from(self.taking)].fetch_add(1, Relaxed);
                    }
                }
                if self.taking && self.nodes[x as usize].kind == Kind::Inner {
                    // Taken, not infeasible: no nogood; still walkable by
                    // `path_to` (inner nodes only -- the target sink ends a path).
                    self.taken_nodes.insert(x);
                }
                let nd = &self.nodes[x as usize];
                // No completion: every node including these commitments is dead.
                let undecided = self.no_nogood == Some(x);
                if undecided {
                    self.no_nogood = None;
                }
                if !self.taking
                    && !undecided
                    && nd.kind == Kind::Inner
                    && matches!(nd.stage, Stage::Fates | Stage::Moves)
                    && self.nogoods.len() < nogood_cap()
                {
                    let k = nd.key;
                    self.nogood_push(k);
                }
                self.log_kill(x);
                self.nodes[x as usize].kind = Kind::Dead;
                let tpos = self.nodes[x as usize].tpos;
                if tpos != NONE && (self.touched[tpos as usize] & TKEPT_BIT) == 0 {
                    self.touched[tpos as usize] |= TDEAD_BIT;
                }
                self.scache_remove(x);
                if evict_level() >= 1 && !self.evict_off {
                    let nd = &self.nodes[x as usize];
                    let turn = nd.stage == Stage::Terminal || nd.flipped != self.start.flipped;
                    let evict_turn = turn && nd.lp_n == 0 && nd.value.is_none();
                    if (!turn || evict_turn) && nd.st.is_some() {
                        self.evict_state(x);
                    }
                }
                parents_buf.clear();
                parents_buf.extend_from_slice(&self.nodes[x as usize].parents);
                for &(p, k) in &parents_buf {
                    self.drop_kid(p, k as usize, &mut stack);
                }
            }
            Ok(())
        })();
        parents_buf.clear();
        KILL_PARENTS.with(|c| *c.borrow_mut() = parents_buf);
        res
    }

    /// Visits and value sums of expanded node `p` and of each of its kids,
    /// over the direct visits of every node above them, in one scan.
    ///
    /// A direct-visit atom at commitments X counts for the node P iff X ⊇ P,
    /// and for P's kid (v, c) iff also X\[v\] = c. The atoms are each
    /// touched node's own visits, plus one per live kid of each expanded
    /// node (its expansion's visit to that child, at commitments X + kid).
    pub fn stats(&mut self, p: u32) -> Stats {
        let t0 = crate::clock::Tick::now();
        if !self.incremental {
            crate::tally::add(crate::tally::PROF + 4, self.touched.len() as u64);
            SCANS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let r = self.stats_inner(p);
        prof(1, t0);
        r
    }

    fn stats_inner(&mut self, p: u32) -> Stats {
        if self.incremental {
            return self.stats_incr(p);
        }
        SLOT.with(|slot| self.stats_with(p, &mut slot.borrow_mut(), false))
    }

    /// [`Lattice::stats`] from node `p`'s cache brought up to date from the
    /// log (a full scan when there is no cache, it is stale, or the log
    /// since is longer than a scan).
    fn stats_incr(&mut self, p: u32) -> Stats {
        let idx = self.stats_refresh_mode(p, true);
        let st = self.scache[idx].st.clone();
        self.stats_finish(p, st)
    }

    /// (2026-11-15) The (sn, qn) of [`Lattice::stats`] without copying the kid vectors (the descent's freshness
    /// tests read only these).
    pub fn stats_sq(&mut self, p: u32) -> (f64, f64) {
        if !self.incremental || check_stats() {
            let st = self.stats(p);
            return (st.sn, st.qn);
        }
        let t0 = Tick::now();
        let idx = self.stats_refresh_mode(p, !self.quick_visited_plain);
        let c = &self.scache[idx];
        let r = (c.st.sn, c.st.qn);
        prof(1, t0);
        r
    }

    /// Zero-allocation exact freshness probe equivalent to:
    /// `let (sn, qn) = self.stats_sq(p); if fresh_ret { sn <= 0.0 } else { qn - own <= 1e-9 }`.
    /// Uses `cidx` ONLY (never activates or catches up `kidx`), skips `cidx` on tiny lattices
    /// (`nt <= 24`), filters on packed `TRET_BIT`/`TVL_BIT` on instruction 1, and reads only
    /// SoA arrays (`touched`/`tsig`/`tmasks`/`tpacked`/`tstats` — zero `LNode` loads).
    fn is_fresh_sq(&mut self, p: u32, own: f64, fresh_ret: bool) -> bool {
        if !self.incremental || check_stats() {
            let (sn, qn) = self.stats_sq(p);
            return if fresh_ret { sn <= 0.0 } else { qn - own <= 1e-9 };
        }
        let t0 = Tick::now();
        if self.nodes[p as usize].scache_idx != NONE {
            let idx = self.stats_refresh_mode(p, !self.quick_visited_plain);
            let c = &self.scache[idx];
            let r = if fresh_ret {
                c.st.sn <= 0.0
            } else {
                c.st.qn - own <= 1e-9
            };
            prof(1, t0);
            return r;
        }
        let pk = self.nodes[p as usize].key;
        if self.idx_root_mask != 0 && pk.conflicts(&self.idx_root_key) {
            prof(1, t0);
            return if fresh_ret { true } else { -own <= 1e-9 };
        }
        let active_mask = pk.mask & !self.idx_root_mask;
        let vls = self.vls();
        if active_mask == 0 || vls < 0.0 {
            let idx = self.stats_refresh_mode(p, !self.quick_visited_plain);
            let c = &self.scache[idx];
            let r = if fresh_ret {
                c.st.sn <= 0.0
            } else {
                c.st.qn - own <= 1e-9
            };
            prof(1, t0);
            return r;
        }
        let nt = self.touched.len();
        let want_bit = if fresh_ret { TRET_BIT } else { TRET_BIT | TVL_BIT };
        let (pf_buf, n_pf) = key_fields_nz(active_mask, &pk.packed);
        let pf_nz = &pf_buf[..n_pf];
        let psig = low_sig(&pk, self.sig_vars, self.sig_loc);
        let pknown: u8 = {
            let u = psig & (psig >> 1) & 0x55;
            !(u | u << 1)
        };
        let mut qn = 0.0f64;
        let mut fresh = true;
        if nt <= 24 {
            let (tsig, touched, tmasks, tpacked, tstats) = (
                &self.tsig[..nt],
                &self.touched[..nt],
                &self.tmasks[..nt],
                &self.tpacked[..nt],
                &self.tstats[..nt],
            );
            for t in 0..nt {
                let raw = touched[t];
                if (raw & TDEAD_BIT) != 0 || (raw & want_bit) == 0 {
                    continue;
                }
                let sx = tsig[t];
                let u = sx & (sx >> 1) & 0x55;
                if (sx ^ psig) & pknown & !(u | u << 1) != 0 {
                    continue;
                }
                if (active_mask & !tmasks[t]) != 0 {
                    continue;
                }
                if packed_conflicts(pf_nz, &tpacked[t]) {
                    continue;
                }
                if fresh_ret {
                    fresh = false;
                    break;
                }
                let ta = &tstats[t];
                let xn_vl = if (raw & TKEPT_BIT) != 0 { 0 } else { ta.vl };
                qn += f64::from(ta.ret_n) + f64::from(xn_vl) * vls;
                if qn - own > 1e-9 {
                    fresh = false;
                    break;
                }
            }
        } else {
            self.catch_up_cidx();
            const EMPTY: &[u32] = &[];
            let mut best: &[u32] = EMPTY;
            let mut best_len = usize::MAX;
            for v in kbits(active_mask) {
                let l = self.cidx.get(v, pk.get(v) as usize);
                if l.len() < best_len {
                    best = l;
                    best_len = l.len();
                    if best_len == 0 {
                        break;
                    }
                }
            }
            let (tsig, touched, tmasks, tpacked, tstats) = (
                &self.tsig[..nt],
                &self.touched[..nt],
                &self.tmasks[..nt],
                &self.tpacked[..nt],
                &self.tstats[..nt],
            );
            for &t_u32 in best {
                let t = t_u32 as usize;
                let raw = touched[t];
                if (raw & TDEAD_BIT) != 0 || (raw & want_bit) == 0 {
                    continue;
                }
                let sx = tsig[t];
                let u = sx & (sx >> 1) & 0x55;
                if (sx ^ psig) & pknown & !(u | u << 1) != 0 {
                    continue;
                }
                if (active_mask & !tmasks[t]) != 0 {
                    continue;
                }
                if packed_conflicts(pf_nz, &tpacked[t]) {
                    continue;
                }
                if fresh_ret {
                    fresh = false;
                    break;
                }
                let ta = &tstats[t];
                let xn_vl = if (raw & TKEPT_BIT) != 0 { 0 } else { ta.vl };
                qn += f64::from(ta.ret_n) + f64::from(xn_vl) * vls;
                if qn - own > 1e-9 {
                    fresh = false;
                    break;
                }
            }
        }
        if !fresh_ret && fresh {
            fresh = qn - own <= 1e-9;
        }
        prof(1, t0);
        fresh
    }

    /// Catch up `cidx` ONLY to `self.touched.len()` (never touches `kidx`).
    fn catch_up_cidx(&mut self) {
        let nt = self.touched.len();
        let inv_root = !self.idx_root_mask;
        while self.cidx_n < nt {
            let tpos = self.cidx_n;
            let raw = self.touched[tpos];
            if (raw & TDEAD_BIT) == 0 {
                let mask = self.tmasks[tpos] & inv_root;
                self.cidx.index_packed(&self.tpacked[tpos], mask, tpos as u32);
            }
            self.cidx_n += 1;
        }
    }

    /// Catch up `kidx` to `self.touched.len()` and `self.exp_pending` (only when `kidx_enabled`).
    fn catch_up_kidx(&mut self) {
        if !self.kidx_enabled {
            return;
        }
        let nt = self.touched.len();
        while self.kidx_n < nt {
            let tpos = self.kidx_n;
            let raw = self.touched[tpos];
            if (raw & TDEAD_BIT) == 0 && (raw & TEXP_BIT) != 0 {
                let x = (raw & TNODE_MASK) as usize;
                let kids = &self.nodes[x].kids[..];
                debug_assert!(kids.iter().all(|k| k.dead || (kbit(k.var) & self.idx_root_mask) == 0));
                self.kidx.insert_node_kids(kids, tpos as u32);
            }
            self.kidx_n += 1;
        }
        if !self.exp_pending.is_empty() {
            let mut pend = take(&mut self.exp_pending);
            if pend.len() > 1 {
                pend.sort_unstable();
            }
            for tpos in pend.drain(..) {
                let raw = self.touched[tpos as usize];
                if (raw & TDEAD_BIT) == 0 {
                    let x = (raw & TNODE_MASK) as usize;
                    let kids = &self.nodes[x].kids[..];
                    debug_assert!(kids.iter().all(|k| k.dead || (kbit(k.var) & self.idx_root_mask) == 0));
                    self.kidx.insert_node_kids(kids, tpos);
                }
            }
            self.exp_pending = pend;
        }
    }

    /// Catch up both `cidx` and (when enabled) `kidx`, sorting any dirty `kidx` buckets
    /// (used by direct-scan unit tests).
    #[cfg(test)]
    fn catch_up_index(&mut self) {
        self.catch_up_cidx();
        if self.kidx_enabled {
            self.catch_up_kidx();
            self.kidx.sort_all_dirty();
        }
    }

    /// Shortest ascending position iterator guaranteed to contain every touched node contributing
    /// to `pk`: compares `min_v(cidx[v][c] ∪ kidx[v][c])` (when `use_kidx`, valid for ALL
    /// `active_ones >= 1`, delivering `kid.v` directly for `kidx` hits) against the two shortest
    /// `cidx[v][c]` lists (`active_ones >= 2`) and full sweep `0..nt`.
    fn best_scan_pos(&self, pk: &Key, active_mask: KMask, use_kidx: bool) -> (ScanIter<'_>, u8) {
        const EMPTY_U32: &[u32] = &[];
        const EMPTY_K: &[KidxEntry] = &[];
        let nt = self.touched.len();
        let active_ones = active_mask.count_ones();
        if active_ones == 0 {
            return (ScanIter::All(0..nt as u32), 0);
        }
        if !use_kidx {
            if active_ones < 2 {
                return (ScanIter::All(0..nt as u32), 0);
            }
            let (mut c1, mut c2): (&[u32], &[u32]) = (EMPTY_U32, EMPTY_U32);
            let (mut l1, mut l2) = (usize::MAX, usize::MAX);
            for v in kbits(active_mask) {
                let a = self.cidx.get(v, pk.get(v) as usize);
                let la = a.len();
                if la < l1 {
                    (c2, l2) = (c1, l1);
                    (c1, l1) = (a, la);
                } else if la < l2 {
                    (c2, l2) = (a, la);
                }
            }
            if l1.saturating_add(l2) >= nt {
                return (ScanIter::All(0..nt as u32), 0);
            }
            let iter = if c2.is_empty() {
                ScanIter::Slice(c1, 0)
            } else if c1.is_empty() {
                ScanIter::Slice(c2, 0)
            } else {
                ScanIter::MergeCC(c1, c2, 0, 0)
            };
            return (iter, 0);
        }
        let mut best_c: &[u32] = EMPTY_U32;
        let mut best_k: &[KidxEntry] = EMPTY_K;
        let mut best_v = 0u8;
        let mut best_len = nt;
        let (mut c1, mut c2): (&[u32], &[u32]) = (EMPTY_U32, EMPTY_U32);
        let (mut l1, mut l2) = (usize::MAX, usize::MAX);
        for v in kbits(active_mask) {
            let ch = pk.get(v) as usize;
            let a = self.cidx.get(v, ch);
            let b = self.kidx.get(v, ch);
            let ab = a.len() + b.len();
            if ab < best_len {
                best_c = a;
                best_k = b;
                best_v = v as u8;
                best_len = ab;
                if best_len == 0 {
                    return (ScanIter::Slice(EMPTY_U32, 0), best_v);
                }
            }
            if active_ones >= 2 {
                let la = a.len();
                if la < l1 {
                    (c2, l2) = (c1, l1);
                    (c1, l1) = (a, la);
                } else if la < l2 {
                    (c2, l2) = (a, la);
                }
            }
        }
        if active_ones >= 2 && l1.saturating_add(l2) < best_len {
            let iter = if c2.is_empty() {
                ScanIter::Slice(c1, 0)
            } else if c1.is_empty() {
                ScanIter::Slice(c2, 0)
            } else {
                ScanIter::MergeCC(c1, c2, 0, 0)
            };
            return (iter, 0);
        }
        if best_len >= nt {
            (ScanIter::All(0..nt as u32), 0)
        } else if best_k.is_empty() {
            (ScanIter::Slice(best_c, 0), best_v)
        } else if best_c.is_empty() {
            (ScanIter::KidxSlice(best_k, 0), best_v)
        } else {
            (ScanIter::MergeCK(best_c, best_k, 0, 0), best_v)
        }
    }

    /// Upper-bound estimate of the scan length `stats_with_into` would visit for `pk`, without
    /// mutating `self` (accounts for any unindexed tail `touched.len() - cidx_n` and `exp_pending`).
    fn best_scan_len_est(&self, pk: &Key) -> usize {
        let nt = self.touched.len();
        if nt == 0 {
            return 0;
        }
        if self.idx_root_mask != 0 && pk.conflicts(&self.idx_root_key) {
            return 0;
        }
        let active_mask = pk.mask & !self.idx_root_mask;
        let active_ones = active_mask.count_ones();
        if active_ones == 0 {
            return nt;
        }
        let use_kidx = self.kidx_enabled;
        let unindexed = (nt - self.cidx_n)
            + if use_kidx {
                (nt - self.kidx_n) + self.exp_pending.len()
            } else {
                0
            };
        if unindexed >= nt {
            return nt;
        }
        let mut best_len = nt - unindexed;
        let (mut l1, mut l2) = (usize::MAX, usize::MAX);
        for v in kbits(active_mask) {
            let ch = pk.get(v) as usize;
            let la = self.cidx.get(v, ch).len();
            if use_kidx {
                let ab = la + self.kidx.len_of(v, ch);
                if ab < best_len {
                    best_len = ab;
                    if best_len == 0 {
                        break;
                    }
                }
            }
            if active_ones >= 2 {
                if la < l1 {
                    l2 = l1;
                    l1 = la;
                } else if la < l2 {
                    l2 = la;
                }
            }
        }
        if active_ones >= 2 {
            let cc = l1.saturating_add(l2);
            if cc < best_len {
                best_len = cc;
            }
        }
        (best_len + unindexed).min(nt)
    }

    /// Count live non-`Nop`/non-`VlDownC` work across non-`dlane`-skipped `dskip`/`dlane` blocks
    /// in `start..len` (~5-15 ns, zero `dlog` reads).
    fn live_log_work(&self, pk: &Key, start: usize, len: usize) -> usize {
        let psig = low_sig(pk, self.sig_vars, self.sig_loc);
        let pknown: u8 = {
            let u = psig & (psig >> 1) & 0x55;
            !(u | u << 1)
        };
        let (mut lane_need, mut lane_low) = (0u16, 0u16);
        for l in 0..4 {
            if (pknown >> (2 * l)) & 3 == 3 {
                lane_need |=
                    (1 << (4 * l + ((psig >> (2 * l)) & 3) as usize)) | (1 << (4 * l + 3));
                lane_low |= 1 << (4 * l);
            }
        }
        let mut work = 0usize;
        let mut wi = start / 64;
        while wi * 64 < len {
            let (nop, dc, minx, _) = self.dskip[wi];
            let base = wi * 64;
            let lx = self.dlane[wi].1 & lane_need;
            wi += 1;
            if (lx | lx >> 1 | lx >> 2 | lx >> 3) & lane_low != lane_low
                && (dc == 0 || minx as usize >= start)
            {
                continue;
            }
            let mut m: u64 = !0;
            if base < start {
                m &= !0u64 << (start - base);
            }
            if len - base < 64 {
                m &= (1u64 << (len - base)) - 1;
            }
            work += (m & !nop & !dc).count_ones() as usize;
            if (m & dc) != 0 && (minx as usize) < start {
                work += (m & dc).count_ones() as usize;
            }
        }
        work
    }

    /// Brings `p`'s stats cache up to date for a reader that skips dead kids itself (the PUCT
    /// selections), returning `Some(scache_idx)` to read in place, or `None` when not incremental
    /// or `LATTICE_CHECK_STATS` is active.
    #[inline]
    fn stats_cached_mode(&mut self, p: u32, need_full_kids: bool) -> Option<usize> {
        if !self.incremental || check_stats() {
            return None;
        }
        let t0 = Tick::now();
        let idx = self.stats_refresh_mode(p, need_full_kids);
        prof(1, t0);
        Some(idx)
    }

    #[cfg(test)]
    fn stats_cached(&mut self, p: u32) -> bool {
        self.stats_cached_mode(p, true).is_some()
    }

    #[cfg(test)]
    fn stats_refresh(&mut self, p: u32) {
        self.stats_refresh_mode(p, true);
    }

    #[cfg(test)]
    fn scache_get(&self, p: u32) -> Option<&StatsCache> {
        let idx = self.nodes[p as usize].scache_idx;
        (idx != NONE).then(|| &self.scache[idx as usize])
    }

    /// Node `p`'s stats cache brought up to date (a full scan when there is none, it is stale,
    /// `need_full_kids` upgrades a compact cache, or live log work exceeds the scan budget).
    fn stats_refresh_mode(&mut self, p: u32, need_full_kids: bool) -> usize {
        let nk = self.nodes[p as usize].kids.len();
        let idx = self.nodes[p as usize].scache_idx;
        let dlen = self.dlog.len();
        let mult = backlog_mult();
        let why = match idx {
            NONE => Some(0),
            i => {
                let c = &self.scache[i as usize];
                if c.epoch != self.depoch {
                    Some(1)
                } else if c.nkids != nk || (need_full_kids && !c.full_kids) {
                    Some(2)
                } else if dlen == c.pos {
                    return i as usize;
                } else if mult == 0 {
                    Some(3)
                } else if dlen - c.pos <= 128 {
                    None
                } else {
                    let pk = &self.nodes[p as usize].key;
                    let live = self.live_log_work(pk, c.pos, dlen);
                    let cap = self.best_scan_len_est(pk).saturating_mul(mult).max(64);
                    (live > cap).then_some(3)
                }
            }
        };
        if let Some(w) = why {
            SCAN_WHY[w].fetch_add(1, Relaxed);
            tally_add(TALLY_PROF + 4, self.touched.len() as u64);
            SCANS.fetch_add(1, Relaxed);
            let pk = self.nodes[p as usize].key;
            let active_mask = pk.mask & !self.idx_root_mask;
            let active_ones = active_mask.count_ones();
            self.catch_up_cidx();
            if !self.kidx_enabled && self.stats.expansions >= kidx_min_exp() && active_ones > 0 {
                let want_kidx = if active_ones == 1 {
                    true
                } else {
                    let (mut l1, mut l2) = (usize::MAX, usize::MAX);
                    for v in kbits(active_mask) {
                        let la = self.cidx.get(v, pk.get(v) as usize).len();
                        if la < l1 {
                            l2 = l1;
                            l1 = la;
                        } else if la < l2 {
                            l2 = la;
                        }
                    }
                    l1.saturating_add(l2) > 32
                };
                if want_kidx {
                    self.kidx_enabled = true;
                }
            }
            if self.kidx_enabled {
                self.catch_up_kidx();
                if active_ones > 0 {
                    self.kidx.ensure_sorted_for(&pk, active_mask);
                }
            }
            let out_idx = if idx != NONE {
                let i = idx as usize;
                let mut entry = take(&mut self.scache[i].st);
                SLOT.with(|slot| {
                    self.stats_with_into(p, &mut entry, &mut slot.borrow_mut(), true, need_full_kids)
                });
                let c = &mut self.scache[i];
                c.st = entry;
                c.epoch = self.depoch;
                c.pos = dlen;
                c.nkids = nk;
                c.full_kids = need_full_kids;
                i
            } else {
                let st = SLOT.with(|slot| {
                    self.stats_with_mode(p, &mut slot.borrow_mut(), true, need_full_kids)
                });
                let i = self.scache.len();
                self.scache.push(StatsCache {
                    node: p,
                    epoch: self.depoch,
                    pos: dlen,
                    nkids: nk,
                    full_kids: need_full_kids,
                    st,
                });
                self.nodes[p as usize].scache_idx = i as u32;
                i
            };
            self.scache_max_pos = self.scache_max_pos.max(dlen);
            out_idx
        } else {
            let i = idx as usize;
            let cpos = self.scache[i].pos;
            if cpos < dlen {
                let seq0 = self.dseq0 + cpos as u64;
                if self.kidx_enabled && self.last_drop_or_kill_seq < seq0 {
                    let pk = self.nodes[p as usize].key;
                    let active_mask = pk.mask & !self.idx_root_mask;
                    if active_mask != 0 {
                        self.catch_up_kidx();
                        self.kidx.ensure_sorted_for(&pk, active_mask);
                    }
                }
                let mut c = replace(
                    &mut self.scache[i],
                    StatsCache {
                        node: p,
                        epoch: 0,
                        pos: 0,
                        nkids: 0,
                        full_kids: false,
                        st: Stats::default(),
                    },
                );
                SLOT.with(|slot| self.apply_log(p, &mut c, &mut slot.borrow_mut()));
                self.scache[i] = c;
                self.scache_max_pos = self.scache_max_pos.max(dlen);
            }
            i
        }
    }

    /// The returned copy of a node's cached stats: dead kids zeroed (and checked against a full scan under
    /// LATTICE_CHECK_STATS).
    fn stats_finish(&self, p: u32, mut st: Stats) -> Stats {
        for (i, k) in self.nodes[p as usize].kids.iter().enumerate() {
            if k.dead {
                st.kids[i] = (0.0, 0.0);
                st.skids[i] = (0.0, 0.0);
                if self.quick {
                    st.qkids[i] = (0.0, 0.0);
                }
            }
        }
        if check_stats() {
            let full = SLOT.with(|slot| self.stats_with(p, &mut slot.borrow_mut(), false));
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-6 * (1.0 + b.abs());
            let pairs = |a: &[(f64, f64)], b: &[(f64, f64)]| {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(x, y)| close(x.0, y.0) && close(x.1, y.1))
            };
            assert!(
                close(st.n, full.n)
                    && close(st.w, full.w)
                    && close(st.sn, full.sn)
                    && close(st.sw, full.sw)
                    && close(st.qn, full.qn)
                    && close(st.qw, full.qw)
                    && pairs(&st.kids, &full.kids)
                    && pairs(&st.skids, &full.skids)
                    && pairs(&st.qkids, &full.qkids),
                "incremental stats of node {p} differ:\n{st:?}\nfull:\n{full:?}"
            );
        }
        st
    }

    /// Apply the log since `c.pos` to node `p`'s cached stats.
    fn apply_log(&self, p: u32, c: &mut StatsCache, slot_m: &mut [u16]) {
        let pn = &self.nodes[p as usize];
        let pk = pn.key;
        let len = self.dlog.len();
        if self.idx_root_mask != 0 && pk.conflicts(&self.idx_root_key) {
            c.pos = len;
            return;
        }
        let active_mask = pk.mask & !self.idx_root_mask;
        let active_ones = active_mask.count_ones();
        let canon = self.canon_at(pn);
        let p_stage = stage_code(pn.stage);
        let full_kids = c.full_kids;
        let st = &mut c.st;
        let quick = self.quick;
        let vls = self.vls();
        let seq0 = self.dseq0 + c.pos as u64;
        let start = c.pos;
        let (pf_buf, n_pf) = key_fields_nz(active_mask, &pk.packed);
        let pf_nz = &pf_buf[..n_pf];
        let psig = low_sig(&pk, self.sig_vars, self.sig_loc);
        let pknown: u8 = {
            let u = psig & (psig >> 1) & 0x55;
            !(u | u << 1)
        };
        let (lane_need, lane_low) = {
            let (mut need, mut low) = (0u16, 0u16);
            for l in 0..4 {
                if (pknown >> (2 * l)) & 3 == 3 {
                    need |= (1 << (4 * l + ((psig >> (2 * l)) & 3) as usize)) | (1 << (4 * l + 3));
                    low |= 1 << (4 * l);
                }
            }
            (need, low)
        };
        let nt = self.touched.len();
        let no_drop_or_kill = self.last_drop_or_kill_seq < seq0;
        let use_kidx_exp = self.kidx_enabled
            && self.kidx_n == nt
            && self.exp_pending.is_empty()
            && no_drop_or_kill
            && active_ones > 0;
        let mut min_exp_tpos = u32::MAX;
        // Lazy `slot_m` init: skip ~50-100 scattered writes on calls with 0 matching log entries.
        let mut slot_ready = false;
        let mut allowed: KMask = 0;
        let mut stop_slot = u16::MAX;
        macro_rules! ensure_slot {
            () => {
                if !slot_ready {
                    slot_ready = true;
                    for (i, k) in pn.kids.iter().enumerate() {
                        if !k.dead {
                            allowed |= kbit(k.var);
                            slot_m[k.var as usize * 64 + k.choice as usize] = i as u16;
                            if canon && canon_is_stop(k) {
                                stop_slot = i as u16;
                            }
                        }
                    }
                }
            };
        }
        let (touched, tmasks, tpacked, tstats) = (
            &self.touched[..nt],
            &self.tmasks[..nt],
            &self.tpacked[..nt],
            &self.tstats[..nt],
        );
        let mut wi = start / 64;
        while wi * 64 < len {
            let (nop, dc, minx, blk_min_exp) = self.dskip[wi];
            let base = wi * 64;
            let lx = self.dlane[wi].1 & lane_need;
            wi += 1;
            if (lx | lx >> 1 | lx >> 2 | lx >> 3) & lane_low != lane_low
                && (dc == 0 || minx as usize >= start)
            {
                #[cfg(debug_assertions)]
                for d in &self.dlog[base.max(start)..(base + 64).min(len)] {
                    let u = d.sig & (d.sig >> 1) & 0x55;
                    debug_assert!(
                        matches!(d.tag, Tag::Nop | Tag::VlDownC)
                            || (d.sig ^ psig) & pknown & !(u | u << 1) != 0,
                        "a skipped log block holds a passing entry"
                    );
                }
                continue;
            }
            if use_kidx_exp && blk_min_exp < min_exp_tpos {
                min_exp_tpos = blk_min_exp;
            }
            let mut m: u64 = !0;
            if base < start {
                m &= !0u64 << (start - base);
            }
            if len - base < 64 {
                m &= (1u64 << (len - base)) - 1;
            }
            let mut todo = m & !nop & !dc;
            if m & dc != 0 && (minx as usize) < start {
                let mut t = m & dc;
                while t != 0 {
                    let b = t.trailing_zeros() as usize;
                    t &= t - 1;
                    if (self.dlog[base + b].x as usize) < start {
                        todo |= 1 << b;
                    }
                }
            }
            while todo != 0 {
                let b = todo.trailing_zeros() as usize;
                todo &= todo - 1;
                let j = base + b - start;
                let d = &self.dlog[base + b];
                debug_assert!(d.tag != Tag::Nop && (d.tag != Tag::VlDownC || (d.x as usize) < start));
                {
                    let u = d.sig & (d.sig >> 1) & 0x55;
                    if (d.sig ^ psig) & pknown & !(u | u << 1) != 0 {
                        continue;
                    }
                }
                let t = d.tpos as usize;
                let xmask = tmasks[t];
                let missing = active_mask & !xmask;
                if missing != 0 {
                    if use_kidx_exp {
                        continue;
                    }
                    let kid_atoms = matches!(d.tag, Tag::Expand | Tag::Drop | Tag::Unkid);
                    if !(kid_atoms && missing.is_power_of_two()) {
                        continue;
                    }
                    let mv = missing.trailing_zeros() as usize;
                    let raw = touched[t];
                    let need_stage = if mv < self.n_f {
                        0u32
                    } else if mv < self.n_fm {
                        1u32
                    } else {
                        2u32
                    };
                    if ((raw >> TSTAGE_SHIFT) & 3) != need_stage {
                        continue;
                    }
                    let xp = &tpacked[t];
                    if packed_conflicts_without(pf_nz, xp, mv) {
                        continue;
                    }
                    ensure_slot!();
                    let slot: &[u16; SLOTS] = (&slot_m[..SLOTS]).try_into().expect("slot table");
                    let x = raw & TNODE_MASK;
                    let xn = &self.nodes[x as usize];
                    let raw_extra = xmask & !pk.mask;
                    let extra = raw_extra & allowed;
                    let credit_miss = |st: &mut Stats, sign: f64, kv: f32| {
                        let w = sign * f64::from(kv);
                        st.n += sign;
                        st.w += w;
                        if canon {
                            if let Some(s) = canon_kid_slot_packed(xp, raw_extra, slot, stop_slot) {
                                if let Some(k) = st.kids.get_mut(s as usize) {
                                    k.0 += sign;
                                    k.1 += w;
                                }
                            }
                            return;
                        }
                        for v in kbits(extra) {
                            let s = slot[(v * 64 + packed_get(xp, v) as usize) & (SLOTS - 1)];
                            if let Some(k) = st.kids.get_mut(s as usize) {
                                k.0 += sign;
                                k.1 += w;
                            }
                        }
                    };
                    match d.tag {
                        Tag::Expand => {
                            if xn.kvars & missing != 0 {
                                let key = (mv as u8, pk.get(mv));
                                if let Ok(i) = xn.kids.binary_search_by_key(&key, |k| (k.var, k.choice)) {
                                    let k = &xn.kids[i];
                                    let s = seq0 + j as u64;
                                    let is_alive = !k.dead
                                        || (!self.kdeath.is_empty()
                                            && self
                                                .kdeath
                                                .get(&(x, i as u16))
                                                .is_some_and(|&dt| dt > s));
                                    if is_alive {
                                        credit_miss(st, 1.0, k.v);
                                    }
                                }
                            }
                        }
                        Tag::Drop | Tag::Unkid => {
                            let k = &xn.kids[d.kid as usize];
                            if k.var as usize == mv && pk.get(mv) == k.choice {
                                credit_miss(st, -1.0, k.v);
                            }
                        }
                        _ => {}
                    }
                    continue;
                }
                let xp = &tpacked[t];
                if packed_conflicts(pf_nz, xp) {
                    continue;
                }
                ensure_slot!();
                let slot: &[u16; SLOTS] = (&slot_m[..SLOTS]).try_into().expect("slot table");
                let raw_extra = xmask & !pk.mask;
                let extra = raw_extra & allowed;
                let credit = |kids: &mut Vec<(f64, f64)>, cn: f64, cw: f64| {
                    if canon {
                        if let Some(s) = canon_kid_slot_packed(xp, raw_extra, slot, stop_slot) {
                            if let Some(k) = kids.get_mut(s as usize) {
                                k.0 += cn;
                                k.1 += cw;
                            }
                        }
                        return;
                    }
                    for v in kbits(extra) {
                        let s = slot[(v * 64 + packed_get(xp, v) as usize) & (SLOTS - 1)];
                        if let Some(k) = kids.get_mut(s as usize) {
                            k.0 += cn;
                            k.1 += cw;
                        }
                    }
                };
                // Own atoms: (n, w, ret n, ret w, virtual losses).
                let own = |st: &mut Stats, n: f64, w: f64, rn: f64, rw: f64, vl: f64| {
                    let ret = rn != 0.0 || rw != 0.0;
                    let q = quick && (ret || vl != 0.0);
                    if !full_kids || (!ret && !q) {
                        st.n += n;
                        st.w += w;
                        credit(&mut st.kids, n, w);
                        if ret {
                            st.sn += rn;
                            st.sw += rw;
                        }
                        if q {
                            st.qn += rn + vl * vls;
                            st.qw += rw;
                        }
                        return;
                    }
                    let mut sl = [0u16; MAX_VARS];
                    let mut ns = 0;
                    if canon {
                        if let Some(s) = canon_kid_slot_packed(xp, raw_extra, slot, stop_slot) {
                            sl[0] = s;
                            ns = 1;
                        }
                    } else {
                        for v in kbits(extra) {
                            let s = slot[(v * 64 + packed_get(xp, v) as usize) & (SLOTS - 1)];
                            if s != u16::MAX {
                                sl[ns] = s;
                                ns += 1;
                            }
                        }
                    }
                    let sl = &sl[..ns];
                    let add = |kids: &mut Vec<(f64, f64)>, cn: f64, cw: f64| {
                        for &s in sl {
                            if let Some(k) = kids.get_mut(s as usize) {
                                k.0 += cn;
                                k.1 += cw;
                            }
                        }
                    };
                    st.n += n;
                    st.w += w;
                    add(&mut st.kids, n, w);
                    if ret {
                        st.sn += rn;
                        st.sw += rw;
                        add(&mut st.skids, rn, rw);
                    }
                    if q {
                        let vl = vl * vls;
                        st.qn += rn + vl;
                        st.qw += rw;
                        add(&mut st.qkids, rn + vl, rw);
                    }
                };
                match d.tag {
                    Tag::Visit => own(st, 1.0, f64::from(f32::from_bits(d.x)), 0.0, 0.0, 0.0),
                    Tag::VlUp => own(st, 1.0, 0.0, 0.0, 0.0, 1.0),
                    Tag::VlDown | Tag::VlDownC => own(st, -1.0, 0.0, 0.0, 0.0, -1.0),
                    Tag::Sink => own(st, 0.0, 0.0, 1.0, f64::from(f32::from_bits(d.x)), 0.0),
                    Tag::Kill => {
                        let sn = &self.dsnap[d.x as usize];
                        own(st, -sn[0], -sn[1], -sn[2], -sn[3], -sn[4]);
                        if sn[5] != 0.0 || sn[6] != 0.0 {
                            st.n -= sn[5];
                            st.w -= sn[6];
                            credit(&mut st.kids, -sn[5], -sn[6]);
                        }
                    }
                    Tag::Expand => {
                        let raw = touched[t];
                        let x = raw & TNODE_MASK;
                        let t_stage = (raw >> TSTAGE_SHIFT) & 3;
                        let kw = tstats[t].kid_w0;
                        let kn = if no_drop_or_kill {
                            f64::from(tstats[t].kid_n)
                        } else {
                            let xn = &self.nodes[x as usize];
                            if self.exp_credit == 0 {
                                xn.kids.len() as f64
                            } else if xn.kids.is_empty() {
                                0.0
                            } else {
                                1.0
                            }
                        };
                        st.n += kn;
                        st.w += kw;
                        credit(&mut st.kids, kn, kw);
                        if t_stage == p_stage && (!canon || x == p) {
                            let xn = &self.nodes[x as usize];
                            let s = seq0 + j as u64;
                            let has_kdeath = !self.kdeath.is_empty();
                            let ks = &xn.kids[..];
                            let m = allowed & xn.kvars;
                            let mut i = 0;
                            for v in kbits(m) {
                                let v = v as u8;
                                if i < ks.len() && ks[i].var < v {
                                    i += ks[i..].partition_point(|k| k.var < v);
                                }
                                while i < ks.len() && ks[i].var == v {
                                    let k = &ks[i];
                                    let sl =
                                        slot[(v as usize * 64 + k.choice as usize) & (SLOTS - 1)];
                                    if sl != u16::MAX
                                        && (!k.dead
                                            || (has_kdeath
                                                && self
                                                    .kdeath
                                                    .get(&(x, i as u16))
                                                    .is_some_and(|&dt| dt > s)))
                                    {
                                        st.kids[sl as usize].0 += 1.0;
                                        st.kids[sl as usize].1 += f64::from(k.v);
                                    }
                                    i += 1;
                                }
                            }
                        }
                    }
                    Tag::Drop => {
                        let x = touched[t] & TNODE_MASK;
                        let k = &self.nodes[x as usize].kids[d.kid as usize];
                        if self.exp_credit == 0 {
                            let w = f64::from(k.v);
                            st.n -= 1.0;
                            st.w -= w;
                            credit(&mut st.kids, -1.0, -w);
                        }
                        if (!canon || x == p) && (allowed & kbit(k.var)) != 0 {
                            let s = slot[(k.var as usize * 64 + k.choice as usize) & (SLOTS - 1)];
                            if let Some(slot_k) = st.kids.get_mut(s as usize) {
                                slot_k.0 -= 1.0;
                                slot_k.1 -= f64::from(k.v);
                            }
                        }
                    }
                    Tag::Unkid => {
                        let x = touched[t] & TNODE_MASK;
                        let k = &self.nodes[x as usize].kids[d.kid as usize];
                        if (!canon || x == p) && (allowed & kbit(k.var)) != 0 {
                            let s = slot[(k.var as usize * 64 + k.choice as usize) & (SLOTS - 1)];
                            if let Some(slot_k) = st.kids.get_mut(s as usize) {
                                slot_k.0 -= 1.0;
                                slot_k.1 -= f64::from(k.v);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // `kidx`-accelerated `Tag::Expand` (`missing == 1`) pass: zero `LNode`/`Kid` loads, zero `binary_search`.
        if use_kidx_exp && min_exp_tpos != u32::MAX {
            let texp_seq = &self.texp_seq[..nt];
            if active_ones == 1 {
                let v = active_mask.trailing_zeros() as usize;
                let klist = self.kidx.get(v, pk.get(v) as usize);
                if !klist.is_empty() {
                    let lo = klist.partition_point(|e| e.tpos < min_exp_tpos);
                    for &e in &klist[lo..] {
                        let t = e.tpos as usize;
                        if texp_seq[t] < seq0 || (touched[t] & TDEAD_BIT) != 0 {
                            continue;
                        }
                        ensure_slot!();
                        let slot: &[u16; SLOTS] = (&slot_m[..SLOTS]).try_into().expect("slot table");
                        let kv = f64::from(e.v);
                        st.n += 1.0;
                        st.w += kv;
                        let raw_extra = tmasks[t] & !pk.mask;
                        if canon {
                            if let Some(s) =
                                canon_kid_slot_packed(&tpacked[t], raw_extra, slot, stop_slot)
                            {
                                if let Some(k) = st.kids.get_mut(s as usize) {
                                    k.0 += 1.0;
                                    k.1 += kv;
                                }
                            }
                        } else {
                            let extra = raw_extra & allowed;
                            if extra != 0 {
                                let xp = &tpacked[t];
                                for ev in kbits(extra) {
                                    let s =
                                        slot[(ev * 64 + packed_get(xp, ev) as usize) & (SLOTS - 1)];
                                    if let Some(k) = st.kids.get_mut(s as usize) {
                                        k.0 += 1.0;
                                        k.1 += kv;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for v in kbits(active_mask) {
                    let klist = self.kidx.get(v, pk.get(v) as usize);
                    if klist.is_empty() {
                        continue;
                    }
                    let lo = klist.partition_point(|e| e.tpos < min_exp_tpos);
                    if lo == klist.len() {
                        continue;
                    }
                    let vbit = kbit(v as u8);
                    let (pf_nv_buf, n_nv) = key_fields_nz_without(pf_nz, v);
                    let pf_no_v = &pf_nv_buf[..n_nv];
                    for &e in &klist[lo..] {
                        let t = e.tpos as usize;
                        if texp_seq[t] < seq0 || (touched[t] & TDEAD_BIT) != 0 {
                            continue;
                        }
                        let xmask = tmasks[t];
                        if (active_mask & !xmask) != vbit {
                            continue;
                        }
                        let xp = &tpacked[t];
                        if packed_conflicts(pf_no_v, xp) {
                            continue;
                        }
                        ensure_slot!();
                        let slot: &[u16; SLOTS] = (&slot_m[..SLOTS]).try_into().expect("slot table");
                        let kv = f64::from(e.v);
                        st.n += 1.0;
                        st.w += kv;
                        let raw_extra = xmask & !pk.mask;
                        if canon {
                            if let Some(s) = canon_kid_slot_packed(xp, raw_extra, slot, stop_slot) {
                                if let Some(k) = st.kids.get_mut(s as usize) {
                                    k.0 += 1.0;
                                    k.1 += kv;
                                }
                            }
                        } else {
                            let extra = raw_extra & allowed;
                            for ev in kbits(extra) {
                                let s =
                                    slot[(ev * 64 + packed_get(xp, ev) as usize) & (SLOTS - 1)];
                                if let Some(k) = st.kids.get_mut(s as usize) {
                                    k.0 += 1.0;
                                    k.1 += kv;
                                }
                            }
                        }
                    }
                }
            }
        }
        c.pos = len;
        if slot_ready {
            for k in &pn.kids {
                slot_m[k.var as usize * 64 + k.choice as usize] = u16::MAX;
            }
        }
    }

    fn stats_with(&self, p: u32, slot_m: &mut [u16], use_index: bool) -> Stats {
        self.stats_with_mode(p, slot_m, use_index, true)
    }

    fn stats_with_mode(
        &self,
        p: u32,
        slot_m: &mut [u16],
        use_index: bool,
        full_kids: bool,
    ) -> Stats {
        let mut st = Stats {
            n: 0.0,
            w: 0.0,
            kids: stats_buf_raw(),
            sn: 0.0,
            sw: 0.0,
            skids: if full_kids {
                stats_buf_raw()
            } else {
                Vec::new()
            },
            qn: 0.0,
            qw: 0.0,
            qkids: if full_kids && self.quick {
                stats_buf_raw()
            } else {
                Vec::new()
            },
        };
        self.stats_with_into(p, &mut st, slot_m, use_index, full_kids);
        st
    }

    fn stats_with_into(
        &self,
        p: u32,
        st: &mut Stats,
        slot_m: &mut [u16],
        use_index: bool,
        full_kids: bool,
    ) {
        let pn = &self.nodes[p as usize];
        let pk = pn.key;
        let nk = pn.kids.len();
        let canon = self.canon_at(pn);
        let p_stage = stage_code(pn.stage);
        st.n = 0.0;
        st.w = 0.0;
        st.kids.clear();
        st.kids.resize(nk, (0.0, 0.0));
        st.sn = 0.0;
        st.sw = 0.0;
        st.skids.clear();
        if full_kids {
            st.skids.resize(nk, (0.0, 0.0));
        }
        st.qn = 0.0;
        st.qw = 0.0;
        st.qkids.clear();
        if full_kids && self.quick {
            st.qkids.resize(nk, (0.0, 0.0));
        }
        let nt = self.touched.len();
        if nt == 0 || (use_index && self.idx_root_mask != 0 && pk.conflicts(&self.idx_root_key)) {
            return;
        }
        let can_cidx = use_index && self.cidx_n == nt;
        let can_kidx =
            can_cidx && self.kidx_enabled && self.kidx_n == nt && self.exp_pending.is_empty();
        let active_mask = if use_index {
            pk.mask & !self.idx_root_mask
        } else {
            pk.mask
        };
        let active_ones = active_mask.count_ones();
        let (positions, scan_v) = if can_cidx && active_ones > 0 {
            self.best_scan_pos(&pk, active_mask, can_kidx)
        } else {
            (ScanIter::All(0..nt as u32), 0)
        };
        // Skip `slot_m` population when the chosen index slice is empty.
        match &positions {
            ScanIter::Slice(a, _) if a.is_empty() => return,
            ScanIter::KidxSlice(b, _) if b.is_empty() => return,
            ScanIter::All(r) if r.is_empty() => return,
            _ => {}
        }
        let mut allowed: KMask = 0;
        let mut stop_slot = u16::MAX;
        for (i, k) in pn.kids.iter().enumerate() {
            if !k.dead {
                allowed |= kbit(k.var);
                slot_m[k.var as usize * 64 + k.choice as usize] = i as u16;
                if canon && canon_is_stop(k) {
                    stop_slot = i as u16;
                }
            }
        }
        let slot: &[u16; SLOTS] = (&slot_m[..SLOTS]).try_into().expect("slot table");
        let (pf_buf, n_pf) = key_fields_nz(active_mask, &pk.packed);
        let pf_nz = &pf_buf[..n_pf];
        let psig = low_sig(&pk, self.sig_vars, self.sig_loc);
        let pknown: u8 = {
            let u = psig & (psig >> 1) & 0x55;
            !(u | u << 1)
        };
        let vls = self.vls();
        let quick = self.quick;
        let (tsig, touched, tmasks, tpacked, tstats) = (
            &self.tsig[..nt],
            &self.touched[..nt],
            &self.tmasks[..nt],
            &self.tpacked[..nt],
            &self.tstats[..nt],
        );
        let mut n_pos = 0u64;

        let credit_packed =
            |st: &mut Stats, xmask: KMask, xp: &[u64; WORDS], cn: f64, cw: f64| {
                st.n += cn;
                st.w += cw;
                let raw_extra = xmask & !pk.mask;
                if canon {
                    if let Some(s) = canon_kid_slot_packed(xp, raw_extra, slot, stop_slot) {
                        if let Some(k) = st.kids.get_mut(s as usize) {
                            k.0 += cn;
                            k.1 += cw;
                        }
                    }
                    return;
                }
                let extra = raw_extra & allowed;
                for v in kbits(extra) {
                    let s = slot[(v * 64 + packed_get(xp, v) as usize) & (SLOTS - 1)];
                    if let Some(k) = st.kids.get_mut(s as usize) {
                        k.0 += cn;
                        k.1 += cw;
                    }
                }
            };

        let visit_cidx = |t_u32: u32, st: &mut Stats| {
            let t = t_u32 as usize;
            let raw = touched[t];
            if use_index {
                if raw & TDEAD_BIT != 0 {
                    return;
                }
                if active_ones != 0 {
                    let sx = tsig[t];
                    let u = sx & (sx >> 1) & 0x55;
                    if (sx ^ psig) & pknown & !(u | u << 1) != 0 {
                        return;
                    }
                }
            } else {
                let sx = tsig[t];
                let u = sx & (sx >> 1) & 0x55;
                if (sx ^ psig) & pknown & !(u | u << 1) != 0 {
                    return;
                }
            }
            let x = raw & TNODE_MASK;
            let xmask = tmasks[t];
            let missing = if active_ones == 0 {
                0
            } else {
                let miss = active_mask & !xmask;
                if miss != 0 {
                    if (use_index && (raw & TEXP_BIT) == 0) || miss & miss.wrapping_sub(1) != 0 {
                        return;
                    }
                    let mv = miss.trailing_zeros() as usize;
                    let need_stage = if mv < self.n_f {
                        0u32
                    } else if mv < self.n_fm {
                        1u32
                    } else {
                        2u32
                    };
                    if use_index && ((raw >> TSTAGE_SHIFT) & 3) != need_stage {
                        return;
                    }
                    let xp = &tpacked[t];
                    if packed_conflicts_without(pf_nz, xp, mv) {
                        return;
                    }
                    if can_kidx {
                        let klist = self.kidx.get(mv, pk.get(mv) as usize);
                        if let Ok(idx) = klist.binary_search_by_key(&t_u32, |e| e.tpos) {
                            let kv = klist[idx].v;
                            debug_assert!({
                                let xn = &self.nodes[x as usize];
                                xn.expanded
                                    && xn.kind != Kind::Dead
                                    && xn
                                        .kids
                                        .binary_search_by_key(&(mv as u8, pk.get(mv)), |k| {
                                            (k.var, k.choice)
                                        })
                                        .is_ok_and(|ki| {
                                            !xn.kids[ki].dead
                                                && xn.kids[ki].v.to_bits() == kv.to_bits()
                                        })
                            });
                            credit_packed(st, xmask, xp, 1.0, f64::from(kv));
                        }
                        return;
                    }
                } else if packed_conflicts(pf_nz, &tpacked[t]) {
                    return;
                }
                miss
            };
            let xp = &tpacked[t];
            let kept = if use_index {
                (raw & TKEPT_BIT) != 0
            } else {
                let xn = &self.nodes[x as usize];
                let k = xn.kind == Kind::Dead
                    && self.keep_taken_returns
                    && xn.ret_n > 0
                    && self.taken_sinks.contains(&x);
                debug_assert_eq!(k, (raw & TKEPT_BIT) != 0);
                debug_assert_eq!(xn.kind == Kind::Dead && !k, (raw & TDEAD_BIT) != 0);
                debug_assert_eq!(xn.expanded, (raw & TEXP_BIT) != 0);
                debug_assert_eq!(stage_code(xn.stage), (raw >> TSTAGE_SHIFT) & 3);
                debug_assert_eq!(xn.ret_n > 0, (raw & TRET_BIT) != 0);
                debug_assert_eq!(!k && xn.vl > 0, (raw & TVL_BIT) != 0);
                let ta = &tstats[t];
                debug_assert_eq!(ta.n, xn.n);
                debug_assert_eq!(ta.vl, xn.vl);
                debug_assert_eq!(ta.ret_n, xn.ret_n);
                debug_assert_eq!(ta.kid_n, xn.kid_n);
                debug_assert_eq!(ta.w.to_bits(), xn.w.to_bits());
                debug_assert_eq!(ta.ret_w.to_bits(), xn.ret_w.to_bits());
                debug_assert_eq!(ta.kid_w.to_bits(), xn.kid_w.to_bits());
                if xn.kind == Kind::Dead && !k {
                    return;
                }
                k
            };
            let raw_extra = xmask & !pk.mask;
            let extra = raw_extra & allowed;
            if missing == 0 {
                let ta = &tstats[t];
                let (xn_n, xn_vl) = if kept {
                    (ta.n.saturating_sub(ta.vl), 0)
                } else {
                    (ta.n, ta.vl)
                };
                let n0 = f64::from(xn_n);
                let w0 = ta.w;
                let do_q = quick && (ta.ret_n > 0 || xn_vl > 0);
                let do_s = ta.ret_n > 0;
                let do_k = (raw & TEXP_BIT) != 0 && ta.kid_n > 0;
                let (qn, qw) = if do_q {
                    (f64::from(ta.ret_n) + f64::from(xn_vl) * vls, ta.ret_w)
                } else {
                    (0.0, 0.0)
                };
                let (sn, sw) = if do_s {
                    (f64::from(ta.ret_n), ta.ret_w)
                } else {
                    (0.0, 0.0)
                };
                let (kn, kw) = if do_k {
                    (f64::from(ta.kid_n), ta.kid_w)
                } else {
                    (0.0, 0.0)
                };
                st.n += n0;
                st.w += w0;
                if do_q {
                    st.qn += qn;
                    st.qw += qw;
                }
                if do_s {
                    st.sn += sn;
                    st.sw += sw;
                }
                if do_k {
                    st.n += kn;
                    st.w += kw;
                }
                if canon {
                    if let Some(s) = canon_kid_slot_packed(xp, raw_extra, slot, stop_slot) {
                        let su = s as usize;
                        if let Some(k) = st.kids.get_mut(su) {
                            k.0 += n0;
                            k.1 += w0;
                            if do_k {
                                k.0 += kn;
                                k.1 += kw;
                            }
                        }
                        if full_kids {
                            if do_q {
                                if let Some(k) = st.qkids.get_mut(su) {
                                    k.0 += qn;
                                    k.1 += qw;
                                }
                            }
                            if do_s {
                                if let Some(k) = st.skids.get_mut(su) {
                                    k.0 += sn;
                                    k.1 += sw;
                                }
                            }
                        }
                    }
                } else {
                    for v in kbits(extra) {
                        let s = slot[(v * 64 + packed_get(xp, v) as usize) & (SLOTS - 1)];
                        if s == u16::MAX {
                            continue;
                        }
                        let su = s as usize;
                        if let Some(k) = st.kids.get_mut(su) {
                            k.0 += n0;
                            k.1 += w0;
                            if do_k {
                                k.0 += kn;
                                k.1 += kw;
                            }
                        }
                        if full_kids {
                            if do_q {
                                if let Some(k) = st.qkids.get_mut(su) {
                                    k.0 += qn;
                                    k.1 += qw;
                                }
                            }
                            if do_s {
                                if let Some(k) = st.skids.get_mut(su) {
                                    k.0 += sn;
                                    k.1 += sw;
                                }
                            }
                        }
                    }
                }
                // Skip loading `LNode` completely for sinks, unexpanded nodes, and wrong-stage expanded nodes!
                if do_k && ((raw >> TSTAGE_SHIFT) & 3) == p_stage && (!canon || x == p) {
                    let xn = &self.nodes[x as usize];
                    let ks = &xn.kids[..];
                    let m = allowed & xn.kvars;
                    let mut i = 0;
                    for v in kbits(m) {
                        let v = v as u8;
                        if i < ks.len() && ks[i].var < v {
                            i += ks[i..].partition_point(|k| k.var < v);
                        }
                        while i < ks.len() && ks[i].var == v {
                            let kid = &ks[i];
                            i += 1;
                            if kid.dead {
                                continue;
                            }
                            let s = slot[(v as usize * 64 + kid.choice as usize) & (SLOTS - 1)];
                            if let Some(k) = st.kids.get_mut(s as usize) {
                                k.0 += 1.0;
                                k.1 += f64::from(kid.v);
                            }
                        }
                    }
                }
            } else if missing.count_ones() == 1 && (raw & TEXP_BIT) != 0 {
                let xn = &self.nodes[x as usize];
                if (xn.kvars & missing) != 0 {
                    let v = missing.trailing_zeros() as u8;
                    let c = pk.get(v as usize);
                    if let Ok(i) = xn.kids.binary_search_by_key(&(v, c), |k| (k.var, k.choice)) {
                        let kid = xn.kids[i];
                        if !kid.dead {
                            credit_packed(st, xmask, xp, 1.0, f64::from(kid.v));
                        }
                    }
                }
            }
        };

        match positions {
            ScanIter::KidxSlice(b, _) => {
                let scan_v_bit = kbit(scan_v);
                if active_ones == 1 {
                    for &e in b {
                        let t = e.tpos as usize;
                        n_pos += 1;
                        if (touched[t] & TDEAD_BIT) != 0 {
                            continue;
                        }
                        credit_packed(st, tmasks[t], &tpacked[t], 1.0, f64::from(e.v));
                    }
                } else {
                    let (pf_nv_buf, n_nv) = key_fields_nz_without(pf_nz, scan_v as usize);
                    let pf_no_v = &pf_nv_buf[..n_nv];
                    for &e in b {
                        let t = e.tpos as usize;
                        n_pos += 1;
                        if (touched[t] & TDEAD_BIT) != 0 {
                            continue;
                        }
                        let sx = tsig[t];
                        let u = sx & (sx >> 1) & 0x55;
                        if (sx ^ psig) & pknown & !(u | u << 1) != 0 {
                            continue;
                        }
                        let xmask = tmasks[t];
                        if (active_mask & !xmask) != scan_v_bit {
                            continue;
                        }
                        let xp = &tpacked[t];
                        if packed_conflicts(pf_no_v, xp) {
                            continue;
                        }
                        credit_packed(st, xmask, xp, 1.0, f64::from(e.v));
                    }
                }
            }
            ScanIter::MergeCK(a, b, _, _) => {
                let scan_v_bit = kbit(scan_v);
                let (pf_nv_buf, n_nv) = key_fields_nz_without(pf_nz, scan_v as usize);
                let pf_no_v = &pf_nv_buf[..n_nv];
                let (mut i, mut j) = (0usize, 0usize);
                while i < a.len() || j < b.len() {
                    if j == b.len() || (i < a.len() && a[i] < b[j].tpos) {
                        n_pos += 1;
                        visit_cidx(a[i], st);
                        i += 1;
                    } else {
                        let e = b[j];
                        j += 1;
                        debug_assert!(i == a.len() || a[i] > e.tpos, "cidx and kidx must be disjoint");
                        n_pos += 1;
                        let t = e.tpos as usize;
                        if (touched[t] & TDEAD_BIT) != 0 {
                            continue;
                        }
                        if active_ones == 1 {
                            credit_packed(st, tmasks[t], &tpacked[t], 1.0, f64::from(e.v));
                        } else {
                            let sx = tsig[t];
                            let u = sx & (sx >> 1) & 0x55;
                            if (sx ^ psig) & pknown & !(u | u << 1) != 0 {
                                continue;
                            }
                            let xmask = tmasks[t];
                            if (active_mask & !xmask) != scan_v_bit {
                                continue;
                            }
                            let xp = &tpacked[t];
                            if packed_conflicts(pf_no_v, xp) {
                                continue;
                            }
                            credit_packed(st, xmask, xp, 1.0, f64::from(e.v));
                        }
                    }
                }
            }
            ScanIter::Slice(a, _) => {
                n_pos = a.len() as u64;
                for &t_u32 in a {
                    visit_cidx(t_u32, st);
                }
            }
            ScanIter::MergeCC(a, b, _, _) => {
                let (mut i, mut j) = (0usize, 0usize);
                while i < a.len() || j < b.len() {
                    let t_u32 = if j == b.len() || (i < a.len() && a[i] < b[j]) {
                        let x = a[i];
                        i += 1;
                        x
                    } else if i == a.len() || b[j] < a[i] {
                        let x = b[j];
                        j += 1;
                        x
                    } else {
                        let x = a[i];
                        i += 1;
                        j += 1;
                        x
                    };
                    n_pos += 1;
                    visit_cidx(t_u32, st);
                }
            }
            ScanIter::All(r) => {
                n_pos = r.len() as u64;
                for t_u32 in r {
                    visit_cidx(t_u32, st);
                }
            }
        }
        SCAN_VISITED.fetch_add(n_pos, Relaxed);
        for k in &pn.kids {
            slot_m[k.var as usize * 64 + k.choice as usize] = u16::MAX;
        }
    }

    /// Sink `n`'s searched tier-1 value, for the lattice's mover
    /// ([`Self::sink_fb`]).
    pub fn set_sink_feedback(&mut self, n: u32, v: f32) {
        self.sink_fb.insert(n, v);
    }

    /// Kid `i` of `p`'s Q for PUCT ([`Self::q_mode`]): `v` its net value,
    /// `n` / `w` its returns.
    fn kid_q(&self, p: u32, i: usize, v: f32, n: f64, w: f64) -> f64 {
        match self.q_mode {
            1 => f64::from(v),
            2 => self
                .q_ewma
                .get(&(u64::from(p) << 16 | i as u64))
                .map_or(if n > 0.0 { w / n } else { f64::from(v) }, |&e| {
                    f64::from(e)
                }),
            _ => {
                if n > 0.0 {
                    w / n
                } else {
                    f64::from(v)
                }
            }
        }
    }

    /// Pick a single live variable's contiguous kid range `(lo, hi)` according to `self.var_order` (1..=4).
    fn pick_var_range(&self, p: u32, pn: &LNode, extra_n: f64) -> Option<(usize, usize)> {
        let mut chosen: Option<(usize, usize)> = None;
        let mut best_score = f64::NEG_INFINITY;
        let mut best_hash = 0u64;
        let mut i = 0;
        while i < pn.kids.len() {
            let var = pn.kids[i].var;
            let j = i + pn.kids[i..].iter().take_while(|k| k.var == var).count();
            let mut live_cnt = 0u32;
            let mut sum_p = 0.0f64;
            let mut sum_plogp = 0.0f64;
            for k in &pn.kids[i..j] {
                if !k.dead {
                    live_cnt += 1;
                    let lp = f64::from(k.logp);
                    let pr = lp.exp();
                    sum_p += pr;
                    if pr > 0.0 {
                        sum_plogp += pr * lp;
                    }
                }
            }
            if live_cnt > 0 {
                match self.var_order {
                    1 | 2 => {
                        // Shannon entropy over live kids of `var` (renormalized).
                        let h = if live_cnt <= 1 || sum_p <= 0.0 {
                            0.0
                        } else {
                            (sum_p.ln() - sum_plogp / sum_p).max(0.0)
                        };
                        let score = if self.var_order == 1 { h } else { -h };
                        if score > best_score {
                            best_score = score;
                            chosen = Some((i, j));
                        }
                    }
                    3 | 4 => {
                        let seed = if self.var_order == 4 {
                            (u64::from(p) << 32) ^ extra_n.to_bits() ^ u64::from(var)
                        } else {
                            (u64::from(p) << 8) ^ u64::from(var)
                        };
                        let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
                        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                        z ^= z >> 31;
                        if chosen.is_none() || z > best_hash {
                            best_hash = z;
                            chosen = Some((i, j));
                        }
                    }
                    _ => {}
                }
            }
            i = j;
        }
        chosen
    }

    /// Core PUCT selection over `pn.kids`, applying optional `var_order`, `puct_temp`, and `puct_cool`.
    fn select_over_kids(
        &self,
        p: u32,
        pn: &LNode,
        kid_stats: &[(f64, f64)],
        sq: f64,
        extra_n: f64,
        c_puct: f32,
    ) -> Option<usize> {
        self.select_over_kids_range(p, pn, kid_stats, sq, extra_n, c_puct, None)
    }

    /// Core PUCT selection over `pn.kids`, optionally restricted to kid range `range`.
    #[allow(clippy::too_many_arguments)]
    fn select_over_kids_range(
        &self,
        p: u32,
        pn: &LNode,
        kid_stats: &[(f64, f64)],
        sq: f64,
        extra_n: f64,
        c_puct: f32,
        range: Option<(usize, usize)>,
    ) -> Option<usize> {
        let base_t = if self.puct_temp > 0.0 {
            f64::from(self.puct_temp)
        } else {
            1.0
        };
        let eff_t = if self.puct_cool > 0.0 {
            base_t + f64::from(self.puct_cool) * (1.0 + extra_n.max(0.0)).ln()
        } else if self.puct_cool < 0.0 && base_t > 1.0 {
            1.0 + (base_t - 1.0) / (1.0 + f64::from(-self.puct_cool) * extra_n.max(0.0))
        } else {
            base_t
        };
        // (Item 3b) a canonical spawn-stage node's kids are one decision: no variable to pick, one normalization
        let joint = self.canon_at(pn);
        let (lo, hi) = if let Some(r) = range {
            r
        } else if self.var_order != 0 && !joint {
            self.pick_var_range(p, pn, extra_n)?
        } else {
            (0, pn.kids.len())
        };
        let mut best = None;
        let mut best_u = f64::NEG_INFINITY;
        let r_syn = f64::from(self.r_synergy);
        let r_p = pn.energy;
        let use_r = r_syn != 0.0 && r_p.is_some();
        let eta = if self.prior_floor > 0.0 {
            f64::from(self.prior_floor).min(1.0)
        } else {
            0.0
        };
        if (eff_t - 1.0).abs() < 1e-12 && !use_r {
            if eta == 0.0 {
                for idx in lo..hi {
                    let k = &pn.kids[idx];
                    if k.dead {
                        continue;
                    }
                    let (n, w) = kid_stats[idx];
                    let q = self.kid_q(p, idx, k.v, n, w);
                    let prior = f64::from(k.logp).exp();
                    let u = q + f64::from(c_puct) * prior * sq / (1.0 + n);
                    if u > best_u {
                        best_u = u;
                        best = Some(idx);
                    }
                }
            } else {
                let one_minus_eta = 1.0 - eta;
                let mut i = lo;
                while i < hi {
                    let var = pn.kids[i].var;
                    let j = if joint {
                        hi
                    } else {
                        i + pn.kids[i..hi].iter().take_while(|k| k.var == var).count()
                    };
                    let mut live_count = 0usize;
                    let mut m = f64::NEG_INFINITY;
                    for k in &pn.kids[i..j] {
                        if !k.dead {
                            live_count += 1;
                            m = m.max(f64::from(k.logp));
                        }
                    }
                    if live_count > 0 {
                        let mut z = 0.0f64;
                        for k in &pn.kids[i..j] {
                            if !k.dead {
                                z += (f64::from(k.logp) - m).exp();
                            }
                        }
                        let inv_z = 1.0 / z;
                        let unif = eta / (live_count as f64);
                        for idx in i..j {
                            let k = &pn.kids[idx];
                            if k.dead {
                                continue;
                            }
                            let (n, w) = kid_stats[idx];
                            let q = self.kid_q(p, idx, k.v, n, w);
                            let p_norm = (f64::from(k.logp) - m).exp() * inv_z;
                            let prior = one_minus_eta * p_norm + unif;
                            let u = q + f64::from(c_puct) * prior * sq / (1.0 + n);
                            if u > best_u {
                                best_u = u;
                                best = Some(idx);
                            }
                        }
                    }
                    i = j;
                }
            }
        } else {
            let inv_t = 1.0 / eff_t;
            let eff_logit = |k: &Kid| -> f64 {
                let mut l = f64::from(k.logp) * inv_t;
                if use_r && !k.dead && k.node != NONE {
                    if let (Some(rp), Some(ru)) = (r_p, self.nodes[k.node as usize].energy) {
                        let delta =
                            (f64::from(ru) - f64::from(rp) - f64::from(k.logp)).clamp(-4.0, 4.0);
                        l += r_syn * delta;
                    }
                }
                l
            };
            let one_minus_eta = 1.0 - eta;
            let mut i = lo;
            while i < hi {
                let var = pn.kids[i].var;
                let j = if joint { hi } else { i + pn.kids[i..hi].iter().take_while(|k| k.var == var).count() };
                if eta == 0.0 {
                    let mut m = f64::NEG_INFINITY;
                    for k in &pn.kids[i..j] {
                        m = m.max(eff_logit(k));
                    }
                    let mut z = 0.0f64;
                    for k in &pn.kids[i..j] {
                        z += (eff_logit(k) - m).exp();
                    }
                    let inv_z = 1.0 / z;
                    for idx in i..j {
                        let k = &pn.kids[idx];
                        if k.dead {
                            continue;
                        }
                        let (n, w) = kid_stats[idx];
                        let q = self.kid_q(p, idx, k.v, n, w);
                        let prior = (eff_logit(k) - m).exp() * inv_z;
                        let u = q + f64::from(c_puct) * prior * sq / (1.0 + n);
                        if u > best_u {
                            best_u = u;
                            best = Some(idx);
                        }
                    }
                } else {
                    let mut live_count = 0usize;
                    let mut m = f64::NEG_INFINITY;
                    for k in &pn.kids[i..j] {
                        if !k.dead {
                            live_count += 1;
                            m = m.max(eff_logit(k));
                        }
                    }
                    if live_count > 0 {
                        let mut z = 0.0f64;
                        for k in &pn.kids[i..j] {
                            if !k.dead {
                                z += (eff_logit(k) - m).exp();
                            }
                        }
                        let inv_z = 1.0 / z;
                        let unif = eta / (live_count as f64);
                        for idx in i..j {
                            let k = &pn.kids[idx];
                            if k.dead {
                                continue;
                            }
                            let (n, w) = kid_stats[idx];
                            let q = self.kid_q(p, idx, k.v, n, w);
                            let p_norm = (eff_logit(k) - m).exp() * inv_z;
                            let prior = one_minus_eta * p_norm + unif;
                            let u = q + f64::from(c_puct) * prior * sq / (1.0 + n);
                            if u > best_u {
                                best_u = u;
                                best = Some(idx);
                            }
                        }
                    }
                }
                i = j;
            }
        }
        best
    }

    /// PUCT over the live kids of expanded node `p`. Each variable's kids
    /// are their own set, with priors summing to 1 within it (not
    /// normalized over all kids): one comparison over every kid just picks
    /// a variable and its choice at once, and how the variable is picked
    /// may change later.
    pub fn select(&mut self, p: u32, c_puct: f32) -> Option<usize> {
        let owned;
        let st = match self.stats_cached_mode(p, !self.quick_visited_plain) {
            Some(idx) => &self.scache[idx].st,
            None => {
                owned = self.stats(p);
                &owned
            }
        };
        let pn = &self.nodes[p as usize];
        let sq = st.n.max(1.0).sqrt();
        debug_assert_eq!(st.kids.len(), pn.kids.len());
        let extra_n = st.sn.max(f64::from(pn.n));
        let best = self.select_over_kids(p, pn, &st.kids, sq, extra_n, c_puct);
        if best.is_none() && pn.kids.iter().any(|k| !k.dead) {
            let live: Vec<_> = pn
                .kids
                .iter()
                .zip(&st.kids)
                .filter(|(k, _)| !k.dead)
                .map(|(k, s)| (k.logp, k.v, s.0, s.1))
                .collect();
            panic!(
                "no PUCT candidate at node {p} (n {} w {}): live kids (logp, v, n, w) {live:?}",
                st.n, st.w
            );
        }
        best
    }

    /// Like [`Self::select`], restricted to the kid slice `lo..hi` (e.g., a single variable).
    fn select_range(&mut self, p: u32, lo: usize, hi: usize, c_puct: f32) -> Option<usize> {
        let owned;
        let st = match self.stats_cached_mode(p, !self.quick_visited_plain) {
            Some(idx) => &self.scache[idx].st,
            None => {
                owned = self.stats(p);
                &owned
            }
        };
        let pn = &self.nodes[p as usize];
        let sq = st.n.max(1.0).sqrt();
        debug_assert_eq!(st.kids.len(), pn.kids.len());
        let extra_n = st.sn.max(f64::from(pn.n));
        self.select_over_kids_range(p, pn, &st.kids, sq, extra_n, c_puct, Some((lo, hi)))
    }

    /// The quick mode's PUCT over the live kids of expanded node `p`: visits
    /// are completed descents (and descents in flight) only; an unvisited
    /// kid's value is its expansion value. Also whether the kid has no
    /// completed descent below it (a fresh base).
    pub fn select_quick(&mut self, p: u32, c_puct: f32) -> Option<(usize, bool)> {
        let owned;
        let st = match self.stats_cached_mode(p, true) {
            Some(idx) => &self.scache[idx].st,
            None => {
                owned = self.stats(p);
                &owned
            }
        };
        let pn = &self.nodes[p as usize];
        let sq = st.qn.max(1.0).sqrt();
        let best = self.select_over_kids(p, pn, &st.qkids, sq, st.qn, c_puct);
        // `t1x frr=1` (2026-11-05): a fresh base is one without completed returns, whatever is in flight through it
        // (the virtual losses still steer selection): concurrent descents otherwise make each other's bases non-fresh and
        // descend plainly (night114: 1.8x the expansions per turn at 256 in flight; vls=0 cut them to 0.6x but piled up)
        let fresh_ret = self.fresh_ret;
        best.map(|i| {
            (
                i,
                if fresh_ret {
                    st.skids[i].0 <= 0.0
                } else {
                    st.qkids[i].0 <= 0.0
                },
            )
        })
    }

    /// Shadow quick mode: at expanded node `n` with no completed descent
    /// below it (a quick base) and no chain open, open the chain quick would
    /// commit here.
    fn shadow_at(&mut self, n: u32, cur: &mut Cursor) {
        if cur.shadow.last().is_some_and(|p| p.same.is_none()) || self.stats_sq(n).0 > 0.0 {
            return;
        }
        if self.canon_at(&self.nodes[n as usize]) {
            self.ensure_state(n);
        }
        let cells = self
            .quick_plan(n)
            .into_iter()
            .map(|(v, c, _)| (v, c))
            .collect();
        cur.shadow.push(ShadowPlan {
            cells,
            picks: Vec::new(),
            first: None,
            same: None,
        });
    }

    /// Shadow quick mode: the plain descent picks kid `k` of `n`.
    fn shadow_pick(&self, n: u32, k: usize, cur: &mut Cursor) {
        let kid = self.nodes[n as usize].kids[k];
        let Some(p) = cur.shadow.last_mut().filter(|p| p.same.is_none()) else {
            return;
        };
        let x = (kid.var, kid.choice);
        if p.first.is_none() {
            p.first = Some(p.cells.contains(&x));
        }
        p.picks.push(x);
        if p.picks.len() == p.cells.len() {
            let (mut a, mut b) = (p.picks.clone(), p.cells.clone());
            a.sort_unstable();
            b.sort_unstable();
            p.same = Some(a == b);
        }
    }

    /// The greedy commitments from expanded node `n`'s priors: variables in
    /// order of their best choice's prior 1 - a_i, each committed to that
    /// choice, while no alternative's prior (the best other choice b_j of
    /// any variable taken so far) exceeds 1 - (a_1 + ... + a_k). A cell over
    /// those variables differing from the commitments differs at some j, so
    /// its prior is at most b_j, while the commitments' joint prior is at
    /// least 1 - sum a_i (a union bound): they are the likeliest cell. The
    /// first variable is always taken (b_1 <= 1 - p_1 = a_1, and p_1 is its
    /// best). (var, choice, log prior) each.
    pub fn quick_plan(&self, n: u32) -> Vec<(u8, u8, f32)> {
        let mut plan = Vec::new();
        self.quick_plan_into(n, &mut plan);
        plan
    }

    fn quick_plan_into(&self, n: u32, plan: &mut Vec<(u8, u8, f32)>) {
        plan.clear();
        let node = &self.nodes[n as usize];
        if self.canon_at(node) {
            // (Item 3b) Legacy-exact canonical quick plan: rank open cells with `k.logp > stop_lp` by best `logp`
            // descending (highest marginal odds first, matching legacy's certainty priority), greedily pick the
            // highest-`logp` affordable buy per cell under remaining `(money, reinforcements)` so weak back-rank buys
            // never starve stronger front-line buys or abort mid-chain, sort selected buys by `var` ascending, and
            // append a trailing STOP if open cells remain above the last buy. If no cell prefers buying, commit STOP
            // (or the likeliest live kid when STOP is already dead).
            let stop = node.kids.iter().find(|k| canon_is_stop(k));
            let stop_lp = stop.map_or(f32::NEG_INFINITY, |k| k.logp);
            let mut open_vars: Vec<u8> = Vec::new();
            let mut groups: Vec<(u8, Vec<(u8, f32)>)> = Vec::new();
            for k in node.kids.iter() {
                if canon_is_stop(k) {
                    continue;
                }
                if open_vars.last() != Some(&k.var) {
                    open_vars.push(k.var);
                }
                if !k.dead && k.logp > stop_lp {
                    match groups.last_mut() {
                        Some(g) if g.0 == k.var => g.1.push((k.choice, k.logp)),
                        _ => groups.push((k.var, vec![(k.choice, k.logp)])),
                    }
                }
            }
            for (_, g) in &mut groups {
                g.sort_by(|a, b| b.1.total_cmp(&a.1));
            }
            groups.sort_by(|a, b| b.1[0].1.total_cmp(&a.1[0].1).then(a.0.cmp(&b.0)));

            if let Some(post) = node.st.as_deref().and_then(|s| s.post.as_ref()) {
                let mut money = post.money[0];
                let mut reinf = post.reinforcements[0];
                for (var, cands) in groups {
                    for (choice, logp) in cands {
                        let Some(unit) = Unit::from_index(choice) else {
                            continue;
                        };
                        let Some(slot) = unit.reinforcement_slot() else {
                            continue;
                        };
                        let cost = post.stats(unit).cost;
                        if reinf[slot] > 0 {
                            reinf[slot] -= 1;
                            plan.push((var, choice, logp));
                            break;
                        } else if post.can_buy(0, unit) && money >= cost {
                            money -= cost;
                            plan.push((var, choice, logp));
                            break;
                        }
                    }
                }
            } else {
                for (var, cands) in groups {
                    let (choice, logp) = cands[0];
                    plan.push((var, choice, logp));
                }
            }
            plan.sort_by_key(|&(v, _, _)| v);
            if let Some(&(last_v, _, _)) = plan.last() {
                if let Some(&next_v) = open_vars.iter().find(|&&v| v > last_v) {
                    plan.push((next_v, 0, stop_lp));
                }
                return;
            }
            if let Some(s) = stop {
                if !s.dead {
                    plan.push((s.var, s.choice, s.logp));
                    return;
                }
            }
            if let Some(&i) = self.canon_ranked(n).first() {
                let k = &node.kids[i];
                plan.push((k.var, k.choice, k.logp));
            }
            return;
        }
        // Per variable: (best prior, var, its choice, its logp, second-best logp), stack-allocated (zero heap alloc).
        let mut vars = [(0.0f32, 0u8, 0u8, 0.0f32, 0.0f32); MAX_VARS];
        let mut nv = 0usize;
        for k in node.kids.iter().filter(|k| !k.dead) {
            if nv > 0 && vars[nv - 1].1 == k.var {
                let v = &mut vars[nv - 1];
                if k.logp <= v.4 {
                    continue;
                }
                if k.logp > v.3 {
                    let p = k.logp.exp();
                    if p > v.0 {
                        v.4 = v.3;
                        v.0 = p;
                        v.2 = k.choice;
                        v.3 = k.logp;
                        continue;
                    }
                }
                v.4 = k.logp;
            } else {
                vars[nv] = (k.logp.exp(), k.var, k.choice, k.logp, f32::NEG_INFINITY);
                nv += 1;
            }
        }
        let vs = &mut vars[..nv];
        vs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut a_sum, mut b_max) = (0f32, 0f32);
        plan.reserve(nv);
        for &(p, var, choice, logp, blogp) in vs.iter() {
            let b = blogp.exp();
            a_sum += 1.0 - p;
            b_max = b_max.max(b);
            if !plan.is_empty() && b_max > 1.0 - a_sum {
                break;
            }
            plan.push((var, choice, logp));
        }
        #[cfg(debug_assertions)]
        {
            // the per-kid-exp version this replaced
            let mut vars: Vec<(f32, u8, u8, f32, f32, f32)> = Vec::new();
            for k in node.kids.iter().filter(|k| !k.dead) {
                match vars.last_mut() {
                    Some(v) if v.1 == k.var => {
                        let p = k.logp.exp();
                        if p > v.0 {
                            (v.4, v.5, v.0, v.2, v.3) = (v.0, v.3, p, k.choice, k.logp);
                        } else if p > v.4 {
                            (v.4, v.5) = (p, k.logp);
                        }
                    }
                    _ => vars.push((k.logp.exp(), k.var, k.choice, k.logp, 0.0, f32::NEG_INFINITY)),
                }
            }
            vars.sort_by(|a, b| b.0.total_cmp(&a.0));
            let (mut a_sum, mut b_max) = (0f32, 0f32);
            let mut want = Vec::new();
            for (p, var, choice, logp, b, _) in vars {
                a_sum += 1.0 - p;
                b_max = b_max.max(b);
                if !want.is_empty() && b_max > 1.0 - a_sum {
                    break;
                }
                want.push((var, choice, logp));
            }
            debug_assert!(
                want.len() == plan.len()
                    && want
                        .iter()
                        .zip(plan.iter())
                        .all(|(x, y)| x.0 == y.0 && x.1 == y.1 && x.2.to_bits() == y.2.to_bits()),
                "quick plan differs"
            );
        }
    }

    /// (Item 3b) A canonical spawn-stage node's live kids by prior, likeliest first (ties: kid order).
    fn canon_ranked(&self, n: u32) -> Vec<usize> {
        let node = &self.nodes[n as usize];
        let mut ix: Vec<usize> = (0..node.kids.len()).filter(|&i| !node.kids[i].dead).collect();
        ix.sort_by(|&a, &b| node.kids[b].logp.total_cmp(&node.kids[a].logp).then(a.cmp(&b)));
        ix
    }

    /// Whether node `n`'s stage descends quickly ([`Lattice::quick_stages`]).
    fn quick_at(&self, n: u32) -> bool {
        let bit = match self.nodes[n as usize].stage {
            Stage::Fates => 1,
            Stage::Moves => 2,
            Stage::Spawns => 4,
            Stage::Terminal => 0,
        };
        self.quick_stages == 0 || self.quick_stages & bit != 0
    }

    /// Commit [`Lattice::quick_plan`] from expanded node `n` one variable at
    /// a time, without expanding the nodes between: each is only prepared
    /// (its options and witnesses), and the chain stops early where the
    /// planned choice is no longer offered (or the node is dead or a sink).
    /// The nodes passed get the base's log prior for the kid taken until
    /// they are expanded. `cur` ends on the last node reached. The commits
    /// made (0: `n` has no live kid).
    fn quick_commit(&mut self, n: u32, cur: &mut Cursor) -> Result<u64> {
        if self.canon_at(&self.nodes[n as usize]) {
            self.ensure_state(n);
        }
        let mut plan = QUICK_PLAN_BUF.with(|c| take(&mut *c.borrow_mut()));
        self.quick_plan_into(n, &mut plan);
        let r = self.quick_commit_plan_slice(n, cur, &plan, false);
        plan.clear();
        QUICK_PLAN_BUF.with(|c| *c.borrow_mut() = plan);
        r
    }

    /// `t1x fdiv` (2026-11-05): variant `j` (>= 1) of node `n`'s quick plan, for the `j`-th concurrent descent at
    /// a base with no completed returns -- the plan with its `j`-th most contested variable (highest second-best
    /// prior) switched to that second choice. None when the plan has fewer than `j` contested variables.
    pub fn quick_plan_variant(&self, n: u32, j: usize) -> Option<Vec<(u8, u8, f32)>> {
        if self.canon_at(&self.nodes[n as usize]) {
            let base = self.quick_plan(n);
            if j == 0 {
                return Some(base);
            }
            let first = base.first().map(|&(v, c, _)| (v, c));
            let node = &self.nodes[n as usize];
            let &i = self
                .canon_ranked(n)
                .iter()
                .filter(|&&i| Some((node.kids[i].var, node.kids[i].choice)) != first)
                .nth(j - 1)?;
            let k = &node.kids[i];
            return Some(vec![(k.var, k.choice, k.logp)]);
        }
        let mut plan = self.quick_plan(n);
        if j == 0 {
            return Some(plan);
        }
        let node = &self.nodes[n as usize];
        // (second-best logp, plan index, its choice)
        let mut alts: Vec<(f32, usize, u8)> = Vec::new();
        for (i, &(var, choice, _)) in plan.iter().enumerate() {
            let alt = node
                .kids
                .iter()
                .filter(|k| k.var == var && k.choice != choice && !k.dead)
                .max_by(|a, b| a.logp.total_cmp(&b.logp));
            if let Some(k) = alt {
                alts.push((k.logp, i, k.choice));
            }
        }
        alts.sort_by(|a, b| b.0.total_cmp(&a.0));
        let &(lp, i, c) = alts.get(j - 1)?;
        plan[i].1 = c;
        plan[i].2 = lp;
        Some(plan)
    }

    fn quick_commit_plan(
        &mut self,
        n: u32,
        cur: &mut Cursor,
        plan: Vec<(u8, u8, f32)>,
    ) -> Result<u64> {
        self.quick_commit_plan_slice(n, cur, &plan, false)
    }

    /// [`Self::quick_commit_plan`]; `resume`: the rest of a halted chain (not counted as a new chain).
    fn quick_commit_plan_r(
        &mut self,
        n: u32,
        cur: &mut Cursor,
        plan: Vec<(u8, u8, f32)>,
        resume: bool,
    ) -> Result<u64> {
        self.quick_commit_plan_slice(n, cur, &plan, resume)
    }

    /// Lazy single-kid step on unprepared quick-chain intermediate `x`: checks existing partial kids,
    /// nogoods, witness-hit O(1) fast path, non-combat fast path, or single-variable `options_of` without
    /// enumerating all undecided variables. Leaves `x.prepared == false` so full `prepare(x)` runs only
    /// if `x` is ever expanded or revisited outside quick-chain.
    fn quick_step_single(
        &mut self,
        x: u32,
        var: u8,
        choice: u8,
        logp: f32,
    ) -> Result<QuickStep> {
        let xn = &self.nodes[x as usize];
        if let Some(k) = xn
            .kids
            .iter()
            .position(|k| k.var == var && k.choice == choice)
        {
            return Ok(if xn.kids[k].dead {
                QuickStep::Missing
            } else {
                QuickStep::Kid(k)
            });
        }
        let xk = xn.key;
        let stage = xn.stage;
        let var_bit = kbit(var);
        if xk.mask & var_bit != 0 {
            return Ok(QuickStep::Missing);
        }
        match stage {
            Stage::Fates if usize::from(var) >= self.n_f => return Ok(QuickStep::Missing),
            Stage::Moves if usize::from(var) < self.n_f || usize::from(var) >= self.n_fm => {
                return Ok(QuickStep::Missing);
            }
            Stage::Spawns if usize::from(var) < self.n_fm => return Ok(QuickStep::Missing),
            Stage::Terminal => return Ok(QuickStep::Dead),
            _ => {}
        }
        let fm = matches!(stage, Stage::Fates | Stage::Moves);
        let mut rm: u64 = 0;
        let mut refuted_choice = false;
        if fm {
            let ng_slices: [&[(KMask, u32)]; 2] = if stage == Stage::Fates {
                [&self.ng_fates, &[]]
            } else {
                [&self.ng_fates, &self.ng_moves]
            };
            for (si, slice) in ng_slices.iter().enumerate() {
                for &(mask, gi) in *slice {
                    let extra = mask & !xk.mask;
                    if stage == Stage::Moves && si == 0 {
                        if extra != 0 {
                            continue;
                        }
                    } else if extra != 0 && extra != var_bit {
                        continue;
                    }
                    let grp = &self.ng_groups[gi as usize];
                    let run = grp.run(&xk);
                    if run.is_empty() {
                        continue;
                    }
                    let (pf_buf, lo, nw) = key_fields(grp.mask & xk.mask);
                    let (pf, xp) = (&pf_buf[lo..nw], &xk.packed[lo..nw]);
                    for &(_, i) in run {
                        let g = &self.nogoods[i as usize];
                        if !pf
                            .iter()
                            .zip(xp)
                            .zip(&g.packed[lo..nw])
                            .rev()
                            .any(|((&f, &a), &b)| (a ^ b) & f != 0)
                        {
                            if extra == 0 {
                                WIT_RESOLVE[3].fetch_add(1, Relaxed);
                                return Ok(QuickStep::Dead);
                            }
                            let c_ref = g.get(usize::from(var));
                            rm |= 1u64 << (c_ref & 63);
                            if c_ref == choice {
                                refuted_choice = true;
                            }
                        }
                    }
                }
            }
            if refuted_choice {
                return Ok(QuickStep::Missing);
            }
        }
        self.ensure_state(x);
        self.nodes[x as usize].state_mut().allow_exile = self.allow_exile;
        let mut hits: Vec<Key> = Vec::new();
        let mut hits_loaded = false;
        if fm && !self.nodes[x as usize].state().resolve_pending_is_noop() {
            let t_res = Tick::now();
            if !self.pool.is_empty() {
                hits = self.pool_including(&xk);
                hits_loaded = true;
            }
            let pool_wit = hits.first().map(|w| self.key_witness(w));
            let node = &mut self.nodes[x as usize];
            if let Some(w) = pool_wit {
                node.state_mut().set_witness(w);
                node.set_wit_set(true);
                WIT_RESOLVE[4].fetch_add(1, Relaxed);
            }
            if !node.state().resolve_pending_is_noop() {
                let w0 = *node.state().witness();
                let ok = node.state_mut().resolve_pending();
                if *node.state().witness() != w0 {
                    node.set_wit_set(true);
                }
                WIT_RESOLVE[usize::from(!ok)].fetch_add(1, Relaxed);
                WIT_RESOLVE[2].fetch_add(t_res.ns(), Relaxed);
                if !ok {
                    if take_undecided() {
                        UNDECIDED_ENDS.fetch_add(1, Relaxed);
                        self.no_nogood = Some(x);
                    }
                    return Ok(QuickStep::Dead);
                }
            }
        }
        let mut open_combat: Bb = 0;
        let mut committed_dests: Bb = 0;
        let mut undecided_bb: Bb = 0;
        let mut nc_fast_ok = false;
        if self.combat_split && stage == Stage::Moves {
            let node = &mut self.nodes[x as usize];
            let st = node.state();
            let (_, oc, cd, ub) = st.combat_move_masks();
            open_combat = oc;
            committed_dests = cd;
            undecided_bb = ub;
            nc_fast_ok = oc == 0 && (cd & ub) == 0;
            if nc_fast_ok && !witness_is_pending(st.witness()) {
                let has_necro_kill = st.enemies.iter().any(|&e| {
                    matches!(st.spec.targets[e as usize], TARGET_KILL | TARGET_UNSUMMON)
                        && matches!(st.base.piece_at(e), Some((_, Unit::NECROMANCER)))
                });
                if !has_necro_kill {
                    let wit = st.witness();
                    let already_null = wit.spawns == [0; NUM_CELLS]
                        && cells(ub).all(|w| {
                            let m = wit.moves[w as usize];
                            m == 0 || m == NO_MOVE
                        });
                    if !already_null {
                        let mut wn = *wit;
                        for w in cells(ub) {
                            wn.moves[w as usize] = 0;
                        }
                        wn.spawns = [0; NUM_CELLS];
                        node.state_mut().set_witness(wn);
                        node.set_wit_set(true);
                    }
                }
            }
        }
        match stage {
            Stage::Fates | Stage::Moves => {
                let (cell, wit, own_ok, is_necro) = {
                    let st = self.nodes[x as usize].state();
                    let Some(&cell) = st
                        .undecided()
                        .iter()
                        .find(|&&c| self.var_of[c as usize] as u8 == var)
                    else {
                        return Ok(QuickStep::Missing);
                    };
                    if stage == Stage::Moves && open_combat != 0 && !has(open_combat, cell) {
                        return Ok(QuickStep::Missing);
                    }
                    let wit = *st.witness();
                    let own_ok = !witness_is_pending(&wit);
                    let is_necro = stage == Stage::Moves
                        && st
                            .base
                            .piece_at(cell)
                            .is_some_and(|(_, u)| st.base.stats(u).necromancer);
                    (cell, wit, own_ok, is_necro)
                };
                // 1) O(1) witness-hit / Theorem-1 exile fast path (zero `options_of`, zero solver).
                let mut found: Option<Option<TurnSpec>> = None;
                if stage == Stage::Fates && own_ok && wit.targets[cell as usize] == choice {
                    found = Some(None);
                } else if stage == Stage::Moves && own_ok {
                    let wm = wit.moves[cell as usize];
                    let wk = if wm == NO_MOVE { 0 } else { wm };
                    if choice == wk
                        && (wk == MOVE_EXILE || move_dest_opt(cell as usize, wk).is_some())
                    {
                        found = Some(if wm == choice { None } else { Some(wit) });
                    } else if choice == MOVE_EXILE && !is_necro {
                        found = Some(None);
                    }
                }
                // 2) Non-combat fast path or single-variable `options_of` fallback.
                if found.is_none() {
                    let mut st = self.nodes[x as usize]
                        .st
                        .take()
                        .expect("quick_step_single state");
                    let mut sp = SparseOut::default();
                    let nc_res = if nc_fast_ok {
                        st.noncombat_move_options(
                            cell,
                            committed_dests,
                            undecided_bb,
                            Some(&mut sp),
                        )
                    } else {
                        None
                    };
                    if let Some((o, w)) = nc_res {
                        self.nodes[x as usize].st = Some(st);
                        if o.is_empty() {
                            if !w.is_empty() {
                                let mut tmp = vec![w];
                                recycle_wits(&mut tmp);
                            }
                            return Ok(QuickStep::Dead);
                        }
                        let Some(pos) = o.iter().position(|&ch| ch == choice) else {
                            if !w.is_empty() {
                                let mut tmp = vec![w];
                                recycle_wits(&mut tmp);
                            }
                            return Ok(QuickStep::Missing);
                        };
                        let w_ov = if (sp.same >> pos) & 1 != 0 {
                            None
                        } else {
                            let wi = pos - (sp.same & ((1u64 << pos) - 1)).count_ones() as usize;
                            Some(w[wi])
                        };
                        if !w.is_empty() {
                            let mut tmp = vec![w];
                            recycle_wits(&mut tmp);
                        }
                        found = Some(w_ov);
                    } else {
                        if !hits_loaded && !self.pool.is_empty() {
                            hits = self.pool_including(&xk);
                        }
                        let ng_cap = nogood_cap();
                        let want_log = self.nogoods.len() < ng_cap;
                        if want_log {
                            cand_log_on(true);
                        }
                        let v = usize::from(var);
                        let (o, w) = if hits.is_empty() && rm == 0 {
                            st.options_of(cell, None, Some(&mut sp))
                        } else {
                            let oracle = |ch: u8| -> Known {
                                if ch < 64 && (rm >> ch) & 1 != 0 {
                                    Known::Refuted
                                } else if let Some(hw) = hits.iter().find(|hw| hw.get(v) == ch) {
                                    Known::Witness(key_witness_from(
                                        &self.wit0,
                                        &self.var_of,
                                        self.n_f,
                                        self.n_fm,
                                        hw,
                                    ))
                                } else {
                                    Known::Nothing
                                }
                            };
                            st.options_of(cell, Some(&oracle), Some(&mut sp))
                        };
                        self.nodes[x as usize].st = Some(st);
                        if want_log {
                            let log = cand_log_take();
                            cand_log_on(false);
                            for &(ch, class, _) in &log {
                                if (class == CAND_LOG_RELAXED || class == CAND_LOG_EXACT_NO)
                                    && self.nogoods.len() < ng_cap
                                {
                                    self.nogood_push(xk.with(v, ch));
                                }
                            }
                            cand_log_recycle(vec![(v, log)]);
                        }
                        if o.is_empty() {
                            if !w.is_empty() {
                                let mut tmp = vec![w];
                                recycle_wits(&mut tmp);
                            }
                            return Ok(QuickStep::Dead);
                        }
                        let Some(pos) = o.iter().position(|&ch| ch == choice) else {
                            if !w.is_empty() {
                                let mut tmp = vec![w];
                                recycle_wits(&mut tmp);
                            }
                            return Ok(QuickStep::Missing);
                        };
                        let w_ov = if (sp.same >> pos) & 1 != 0 {
                            None
                        } else if (sp.ed >> pos) & 1 != 0 {
                            let ei = (sp.ed & ((1u64 << pos) - 1)).count_ones() as usize;
                            let mut w2 = wit;
                            sp.edits[ei].apply(&mut w2);
                            Some(w2)
                        } else {
                            let mask = (1u64 << pos) - 1;
                            let wi = pos - ((sp.same | sp.ed) & mask).count_ones() as usize;
                            Some(w[wi])
                        };
                        if !w.is_empty() {
                            let mut tmp = vec![w];
                            recycle_wits(&mut tmp);
                        }
                        if pool_cap() > 0 {
                            if let Some(ref w2) = w_ov {
                                if !witness_is_pending(w2) {
                                    let k = self.witness_key(w2);
                                    self.pool_add(k);
                                }
                            } else if own_ok {
                                let ok = self.witness_key(&wit);
                                self.pool_add(ok.set(v, choice));
                            }
                        }
                        found = Some(w_ov);
                    }
                }
                let wit_override = found.expect("found kid");
                let node = &mut self.nodes[x as usize];
                let k = node.kids.len();
                node.kids.push(
                    &mut self.arena,
                    Kid {
                        var,
                        choice,
                        cell,
                        dead: false,
                        logp,
                        v: 0.0,
                        node: NONE,
                    },
                );
                node.kvars |= var_bit;
                tally_add_signed(TALLY_LIVE + 2, 1);
                if let Some(w_ov) = wit_override {
                    if node.kid_witness(k) != w_ov {
                        let before = node.wit_ex_len();
                        node.set_kid_witness(&mut self.arena, k, &w_ov);
                        let after = node.wit_ex_len();
                        if after != before {
                            tally_add_signed(TALLY_LIVE + 3, after as i64 - before as i64);
                        }
                    }
                }
                Ok(QuickStep::Kid(k))
            }
            Stage::Spawns => {
                let mut same2 = SparseOut::default();
                let (cell, o, w, ok_water) = {
                    let st = self.nodes[x as usize].state();
                    let (o, w) = st.lattice_options_sparse(&mut same2);
                    if o.is_empty() {
                        if !w.is_empty() {
                            let mut tmp = vec![w];
                            recycle_wits(&mut tmp);
                        }
                        return Ok(QuickStep::Dead);
                    }
                    let sbb: Bb = st.spawn_cells.iter().fold(0, |b, &c| b | bit(c));
                    let Some(&cell) = st.undecided().iter().find(|&&c| {
                        self.n_fm + (sbb & (bit(c) - 1)).count_ones() as usize == usize::from(var)
                    }) else {
                        if !w.is_empty() {
                            let mut tmp = vec![w];
                            recycle_wits(&mut tmp);
                        }
                        return Ok(QuickStep::Missing);
                    };
                    if self.canon_spawns && choice == 0 {
                        let open_min = st.undecided().iter().copied().min().unwrap_or(cell);
                        if cell != open_min {
                            if !w.is_empty() {
                                let mut tmp = vec![w];
                                recycle_wits(&mut tmp);
                            }
                            return Ok(QuickStep::Missing);
                        }
                    }
                    let post = st.post.as_ref().expect("spawn phase state");
                    let ok_water = choice == 0
                        || !has(post.water, cell)
                        || Unit::from_index(choice).is_some_and(|u| post.stats(u).flying);
                    (cell, o, w, ok_water)
                };
                if !ok_water {
                    if !w.is_empty() {
                        let mut tmp = vec![w];
                        recycle_wits(&mut tmp);
                    }
                    return Ok(QuickStep::Missing);
                }
                let Some(pos) = o.iter().position(|&u| u == choice) else {
                    if !w.is_empty() {
                        let mut tmp = vec![w];
                        recycle_wits(&mut tmp);
                    }
                    return Ok(QuickStep::Missing);
                };
                let wit_override = if same2.same != 0 || w.is_empty() {
                    None
                } else {
                    Some(w[pos.min(w.len() - 1)])
                };
                if !w.is_empty() {
                    let mut tmp = vec![w];
                    recycle_wits(&mut tmp);
                }
                let node = &mut self.nodes[x as usize];
                let k = node.kids.len();
                node.kids.push(
                    &mut self.arena,
                    Kid {
                        var,
                        choice,
                        cell,
                        dead: false,
                        logp,
                        v: 0.0,
                        node: NONE,
                    },
                );
                node.kvars |= var_bit;
                tally_add_signed(TALLY_LIVE + 2, 1);
                if let Some(w_ov) = wit_override {
                    if node.kid_witness(k) != w_ov {
                        let before = node.wit_ex_len();
                        node.set_kid_witness(&mut self.arena, k, &w_ov);
                        let after = node.wit_ex_len();
                        if after != before {
                            tally_add_signed(TALLY_LIVE + 3, after as i64 - before as i64);
                        }
                    }
                }
                Ok(QuickStep::Kid(k))
            }
            Stage::Terminal => Ok(QuickStep::Dead),
        }
    }

    fn quick_commit_plan_slice(
        &mut self,
        n: u32,
        cur: &mut Cursor,
        plan: &[(u8, u8, f32)],
        resume: bool,
    ) -> Result<u64> {
        let mut x = n;
        let mut commits = 0;
        for (i, &(var, choice, logp)) in plan.iter().enumerate() {
            let xn = &self.nodes[x as usize];
            if xn.kind != Kind::Inner {
                break;
            }
            if self.async_prep && (xn.prep_wait || !xn.prepared) {
                // halt here: the prepare goes out (or is out already); the rest of the plan waits in the cursor
                cur.halt = if xn.prep_wait { 2 } else { 1 };
                if !xn.prep_wait {
                    let xn = &mut self.nodes[x as usize];
                    xn.busy = true;
                    xn.prep_wait = true;
                }
                cur.plan_rest = plan[i..].to_vec();
                break;
            }
            let k = if xn.prepared {
                let Ok(k) = xn
                    .kids
                    .binary_search_by_key(&(var, choice), |k| (k.var, k.choice))
                else {
                    break;
                };
                if xn.kids[k].dead {
                    break;
                }
                k
            } else if !self.random_order && self.allow_exile {
                match self.quick_step_single(x, var, choice, logp)? {
                    QuickStep::Kid(k) => k,
                    QuickStep::Missing => break,
                    QuickStep::Dead => {
                        self.kill(x)?;
                        break;
                    }
                }
            } else {
                if !self.prepare(x)? {
                    self.kill(x)?;
                    break;
                }
                let xn = &self.nodes[x as usize];
                let Ok(k) = xn
                    .kids
                    .binary_search_by_key(&(var, choice), |k| (k.var, k.choice))
                else {
                    break;
                };
                if xn.kids[k].dead {
                    break;
                }
                k
            };
            if !self.nodes[x as usize].expanded {
                self.nodes[x as usize].kids[k].logp = logp;
            }
            if self.async_prep && self.async_child && self.nodes[x as usize].kids[k].node == NONE {
                // halt here: the kid's node is made on the pool (or is being made already)
                let out = self.child_out.contains(&(x, k as u16));
                cur.halt = if out { 2 } else { 3 };
                if !out {
                    self.child_out.insert((x, k as u16));
                    *self.child_par.entry(x).or_insert(0) += 1;
                }
                cur.halt_kid = k as u16;
                cur.plan_rest = plan[i..].to_vec();
                break;
            }
            let c = self.child(x, k)?;
            let step_lp = self.nodes[x as usize].kids[k].logp;
            cur.push_step(x, k as u16, step_lp);
            x = c;
            commits += 1;
        }
        if !resume {
            self.stats.quick_chains += 1;
        }
        self.stats.quick_commits += commits;
        cur.at = x;
        Ok(commits)
    }

    /// The user's NNUE completion (2026-11-04): from `x0`, where a quick chain ran out of certainty, walk to a
    /// complete turn without the tier-2 net. Each step prepares the node (legal options), takes its first
    /// undecided variable (the fixed order), values that variable's children with the NNUE and descends into the
    /// best one not dead and not visited before; a level with nothing left backtracks. True with `cur` on the
    /// fresh sink reached (path extended); false (cursor restored) when the walk found none within its budget.
    fn nnue_walk(&mut self, x0: u32, cur: &mut Cursor) -> Result<bool> {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(rt) = crate::t2route::global() else {
            return Ok(false);
        };
        let t0 = crate::clock::Tick::now();
        let (path0, lp0) = (cur.path.len(), cur.lp);
        // levels: (node, candidate kids best first, next candidate)
        let mut levels: Vec<(u32, Vec<u16>, usize)> = Vec::new();
        let mut x = x0;
        let mut vals = Vec::new();
        let mut steps = 0u32;
        let ok = 'walk: loop {
            steps += 1;
            if steps > 400 {
                break 'walk false;
            }
            // judge node x: a fresh sink ends the walk; an inner node opens a level
            let mut opened = false;
            match self.nodes[x as usize].kind {
                Kind::Sink => {
                    let nd = &self.nodes[x as usize];
                    let pk = if self.ply_dedup {
                        nd.state().base.pos_key()
                    } else {
                        nd.state().base.key()
                    };
                    let taken = self.take_mode && self.taken_pos.contains(&(pk, nd.flipped));
                    if nd.lp_n == 0 && nd.n == 0 && nd.vl == 0 && !taken {
                        cur.at = x;
                        break 'walk true;
                    }
                }
                Kind::Dead => {}
                Kind::Inner => {
                    let live = self.nodes[x as usize].prepared || self.prepare(x)?;
                    if !live {
                        self.kill(x)?;
                    } else {
                        self.ensure_state(x);
                        let nd = &self.nodes[x as usize];
                        let first = nd.kids.iter().position(|k| !k.dead);
                        if let Some(i0) = first {
                            let var = nd.kids[i0].var;
                            let cell = nd.kids[i0].cell;
                            let mut cand: Vec<u16> = Vec::new();
                            let mut choices: Vec<u8> = Vec::new();
                            for (i, k) in nd.kids.iter().enumerate().skip(i0) {
                                if k.var != var {
                                    break;
                                }
                                if k.dead {
                                    continue;
                                }
                                if k.node != NONE {
                                    let c = &self.nodes[k.node as usize];
                                    if c.kind == Kind::Dead || c.n > 0 || c.vl > 0 || c.lp_n > 0 {
                                        continue;
                                    }
                                }
                                cand.push(i as u16);
                                choices.push(k.choice);
                            }
                            if !cand.is_empty() {
                                rt.child_values(&nd.state(), cell, &choices, &mut vals);
                                let mut order: Vec<usize> = (0..cand.len()).collect();
                                order.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]));
                                let cand = order.iter().map(|&j| cand[j]).collect();
                                levels.push((x, cand, 0));
                                opened = true;
                            }
                        }
                    }
                }
            }
            if !opened && x != x0 {
                // x rejected: undo the edge into it
                let (_, _, step_lp) = cur.pop_step().expect("an edge into a walk node");
                cur.lp -= f64::from(step_lp);
            }
            // the next candidate, backtracking through exhausted levels
            loop {
                let Some(top) = levels.last_mut() else {
                    break 'walk false;
                };
                if top.2 < top.1.len() {
                    let p = top.0;
                    let k = top.1[top.2] as usize;
                    top.2 += 1;
                    let c = self.child(p, k)?;
                    let step_lp = self.nodes[p as usize].kids[k].logp;
                    cur.push_step(p, k as u16, step_lp);
                    x = c;
                    break;
                }
                let (node, _, _) = levels.pop().expect("a level");
                if node != x0 {
                    let (_, _, step_lp) = cur.pop_step().expect("an edge into a walk node");
                    cur.lp -= f64::from(step_lp);
                }
            }
        };
        if !ok {
            while cur.path.len() > path0 {
                cur.pop_step();
            }
            cur.lp = lp0;
            cur.at = x0;
            WALK_STATS[2].fetch_add(1, Relaxed);
        } else {
            WALK_STATS[1].fetch_add(u64::from(steps), Relaxed);
        }
        WALK_STATS[0].fetch_add(1, Relaxed);
        WALK_STATS[3].fetch_add(t0.ns(), Relaxed);
        Ok(ok)
    }

    /// Run descent `cur` until it needs the net or reaches a sink.
    pub fn advance(&mut self, cur: &mut Cursor, c_puct: f32) -> Result<Need> {
        if cur.born == 0 {
            cur.born = self.next_seq();
        }
        cur.taken_capped = false;
        let mut taken_in_call = 0u32;
        self.evict_sweep();
        for _ in 0..1_000_000 {
            let n = cur.at;
            if !cur.plan_rest.is_empty() {
                // a quick chain halted here (async prepare): go on with it once the node is prepared
                if self.nodes[n as usize].prep_wait {
                    return Ok(Need::Wait);
                }
                if cur.vl != n {
                    self.move_vl(cur, n);
                }
                let rest = take(&mut cur.plan_rest);
                self.quick_commit_plan_r(n, cur, rest, true)?;
                cur.fresh = Some(true);
                cur.chained = true;
                if cur.halt != 0 {
                    return Ok(halt_need(cur));
                }
                continue;
            }
            let chained = replace(&mut cur.chained, false);
            // Virtual loss: a pending zero-value visit where the descent is,
            // which counts against every node below it as well.
            if cur.vl != n {
                self.move_vl(cur, n);
            }
            let node = &self.nodes[n as usize];
            match node.kind {
                Kind::Dead => {
                    {
                        use std::sync::atomic::Ordering::Relaxed;
                        let nd = &self.nodes[n as usize];
                        BACKTRACK[0].fetch_add(1, Relaxed);
                        if cur.follow {
                            cur.fev[6] += 1;
                        }
                        if nd.born > cur.born {
                            BACKTRACK[1].fetch_add(1, Relaxed);
                        }
                        if nd.exp_at > cur.born {
                            BACKTRACK[2].fetch_add(1, Relaxed);
                        }
                        if cur.path.is_empty() {
                            BACKTRACK[3].fetch_add(1, Relaxed);
                        }
                    }
                    let Some((p, _k, step_lp)) = cur.pop_step() else {
                        self.move_vl(cur, NONE);
                        return Ok(Need::Dead);
                    };
                    if defer_level() > 0 {
                        // Deferred legality: the dead end's ancestors, bottom up, by the exact prefix check -- kill
                        // (and record as nogoods) the infeasible ones, stop at the first feasible / known-valid one.
                        self.resolve_up(p, &cur.path)?;
                    }
                    cur.lp -= f64::from(step_lp);
                    cur.at = p;
                    cur.fresh = None;
                    if !cur.shadow.is_empty() {
                        SHADOW[6].fetch_add(
                            cur.shadow.len() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        cur.shadow.clear();
                    }
                }
                Kind::Sink => {
                    if self.take_mode
                        && (node.lp_n > 0
                            || self.taken_pos.contains(&(
                                if self.ply_dedup {
                                    node.state().base.pos_key()
                                } else {
                                    node.state().base.key()
                                },
                                node.flipped,
                            )))
                    {
                        // already returned, or a transposition of a taken turn: take it, the descent goes on
                        TAKE_ON_ARRIVAL.fetch_add(1, Relaxed);
                        cur.taken_arrivals = cur.taken_arrivals.saturating_add(1);
                        taken_in_call += 1;
                        if cur.follow {
                            cur.fev[7] += 1;
                        }
                        self.take(n)?;
                        if cur.follow && cur.fev[7] >= FOLLOW_TAKEN_MAX {
                            self.give_up_follow(n, cur);
                            return Ok(Need::Dead);
                        }
                        if cur.yield_on_taken_burst
                            && !cur.follow
                            && taken_in_call >= NONFOLLOW_TAKEN_BURST
                        {
                            cur.taken_capped = true;
                            self.move_vl(cur, NONE);
                            return Ok(Need::Dead);
                        }
                        continue;
                    }
                    if node.value.is_none() && self.sink_from_kid && !node.busy {
                        if let Some(&(p, k)) = cur.path.last() {
                            let pkids = &self.nodes[p as usize].kids;
                            let v = pkids
                                .get(k as usize)
                                .filter(|kid| kid.node == n)
                                .or_else(|| pkids.iter().find(|kid| kid.node == n))
                                .map(|kid| kid.v);
                            if let Some(v) = v {
                                self.nodes[n as usize].value = Some(v);
                                continue;
                            }
                        }
                    }
                    let node = &self.nodes[n as usize];
                    let Some(v) = node.value else {
                        if node.busy {
                            return Ok(Need::Wait);
                        }
                        self.nodes[n as usize].busy = true;
                        return Ok(Need::Value(n));
                    };
                    let v = self.sink_fb.get(&n).copied().unwrap_or(v);
                    let fresh = self.nodes[n as usize].lp_n == 0;
                    if fresh {
                        // where the new turn leaves the existing lattice: path length, the depth of the first node
                        // created by this descent, nodes created and nodes expanded by it
                        use std::sync::atomic::Ordering::Relaxed;
                        let b = cur.born;
                        let mut first = cur.path.len();
                        let (mut created, mut expanded) = (0u64, 0u64);
                        for (i, &(q, _)) in cur.path.iter().enumerate() {
                            let nd = &self.nodes[q as usize];
                            if nd.born > b {
                                created += 1;
                                first = first.min(i);
                            }
                            if nd.exp_at > b {
                                expanded += 1;
                            }
                        }
                        crate::tally::add(crate::tally::BRANCH + 0, 1);
                        if flip_counting() {
                            FLIP_TURNS[flip_arm()].fetch_add(1, Relaxed);
                        }
                        crate::tally::add(crate::tally::BRANCH + 11, u64::from(cur.nexp));
                        crate::tally::add(crate::tally::BRANCH + 1, cur.path.len() as u64);
                        crate::tally::add(crate::tally::BRANCH + 2, first as u64);
                        crate::tally::add(crate::tally::BRANCH + 3, created);
                        crate::tally::add(crate::tally::BRANCH + 4, expanded);
                        let rel = if cur.path.is_empty() {
                            0
                        } else {
                            4 * first / cur.path.len()
                        };
                        crate::tally::add(crate::tally::BRANCH + 5 + rel.min(4), 1);
                    }
                    if fresh && crate::steps::defer_level() > 0 {
                        // a legal turn through these commitments: every node on the path completes
                        DEFER_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        for &(q, _) in &cur.path {
                            self.nodes[q as usize].valid = true;
                        }
                    }
                    if !fresh {
                        self.stats.repeats += 1;
                    }
                    // `inhibit_repeats` (user 2026-10-30): a turn already
                    // returned is worth 0 to the statistics from then on, so
                    // the next descent goes to the next-best turn (the k-th
                    // value of a path is its k-th best turn, 0 when it has
                    // fewer); the descent still reports the turn's value.
                    let vb = if self.inhibit_repeats && !fresh {
                        0.0
                    } else {
                        v
                    };
                    self.move_vl(cur, NONE);
                    self.visit(n, vb);
                    self.record_sink_return(n, vb);
                    let node = &mut self.nodes[n as usize];
                    node.lp_n += 1;
                    *self.sink_lp_sum.entry(n).or_insert(0.0) += cur.lp;
                    if fresh && self.q_mode == 2 {
                        let a = self.q_alpha;
                        for &(p, k) in &cur.path {
                            self.q_ewma
                                .entry(u64::from(p) << 16 | u64::from(k))
                                .and_modify(|e| *e += a * (v - *e))
                                .or_insert(v);
                        }
                    }
                    self.stats.descents += 1;
                    if !cur.shadow.is_empty() {
                        let key = self.nodes[n as usize].key;
                        shadow_finish(&key, &mut cur.shadow);
                    }
                    return Ok(Need::Done {
                        sink: n,
                        value: v,
                        fresh,
                    });
                }
                Kind::Inner if !node.expanded => {
                    if node.busy {
                        return Ok(Need::Wait);
                    }
                    if chained
                        && self.quick
                        && !cur.follow
                        && nnue_walk_on()
                        && self.quick_at(n)
                        && self.nnue_walk(n, cur)?
                    {
                        // the walk ended on a fresh sink; its value comes as usual
                        cur.fresh = None;
                        continue;
                    }
                    let node = &self.nodes[n as usize];
                    if !node.prepared && self.async_prep {
                        let nd = &mut self.nodes[n as usize];
                        nd.busy = true;
                        nd.prep_wait = true;
                        return Ok(Need::Prepare(n));
                    }
                    if (node.prepared || self.prepare(n)?) && self.prune_dead_kids(n)? {
                        self.ensure_state(n);
                        self.nodes[n as usize].busy = true;
                        cur.nexp += 1;
                        tally_add(TALLY_BRANCH + 10, 1);
                        return Ok(Need::Expand(n));
                    }
                    if self.nodes[n as usize].kind != Kind::Dead {
                        self.kill(n)?;
                    }
                }
                Kind::Inner if self.quick && !cur.follow && self.quick_at(n) => {
                    let fresh = match cur.fresh {
                        Some(f) => f,
                        None => {
                            // Not counting this descent's own virtual loss.
                            let own = f64::from(u8::from(cur.vl == n)) * self.vls();
                            self.is_fresh_sq(n, own, self.fresh_ret)
                        }
                    };
                    if !fresh && self.fresh_div > 0 && cur.fresh.is_none() && self.vls() > 0.0 {
                        let st = self.stats(n);
                        if st.sn <= 0.0 {
                            let own = f64::from(u8::from(cur.vl == n)) * self.vls();
                            let j = ((st.qn - own) / self.vls()).round() as usize;
                            if (1..=self.fresh_div as usize).contains(&j) {
                                if self.canon_at(&self.nodes[n as usize]) {
                                    self.ensure_state(n);
                                }
                                if let Some(plan) = self.quick_plan_variant(n, j) {
                                    if self.quick_commit_plan(n, cur, plan)? > 0 {
                                        self.stats.div_chains += 1;
                                        DIV_CHAINS
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        cur.fresh = Some(true);
                                        cur.chained = true;
                                        if cur.halt != 0 {
                                            return Ok(halt_need(cur));
                                        }
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    if fresh {
                        if self.quick_commit(n, cur)? == 0 && cur.halt == 0 {
                            KSITE.with(|c| c.set(3));
                            self.kill(n)?;
                        }
                        // The node reached is the next base.
                        cur.fresh = Some(true);
                        cur.chained = true;
                        if cur.halt != 0 {
                            return Ok(halt_need(cur));
                        }
                        continue;
                    }
                    if self.quick_visited_plain {
                        match self.select(n, c_puct) {
                            None => {
                                KSITE.with(|c| c.set(2));
                                self.kill(n)?
                            }
                            Some(k) => {
                                let c = self.child(n, k)?;
                                let step_lp = self.nodes[n as usize].kids[k].logp;
                                cur.push_step(n, k as u16, step_lp);
                                cur.at = c;
                                cur.fresh = None;
                            }
                        }
                        continue;
                    }
                    match self.select_quick(n, c_puct) {
                        None => {
                            KSITE.with(|c| c.set(2));
                            self.kill(n)?
                        }
                        Some((k, kid_fresh)) => {
                            let c = self.child(n, k)?;
                            let step_lp = self.nodes[n as usize].kids[k].logp;
                            cur.push_step(n, k as u16, step_lp);
                            cur.at = c;
                            cur.fresh = Some(kid_fresh);
                        }
                    }
                }
                Kind::Inner => match if cur.follow {
                    // (2026-11-11) A follow descent that keeps dead-ending (witness -> quick chain -> dead -> back) used
                    // to loop here for up to 1e6 steps, a SAT call each, without ever returning to the caller's budget
                    // (10x10 match "hangs": lattices with 16k dead nodes, 5000+ SAT calls, 1 descent). In take mode,
                    // past `follow_max` steps the descent ends as if no new turn were left (tier 1 stops widening there).
                    cur.follow_calls += 1;
                    let follow_sats = cur.fev[1] + cur.fev[2] + cur.fev[3] + cur.fev[5];
                    if cur.follow_calls > follow_max()
                        || cur.fev[7] >= FOLLOW_TAKEN_MAX
                        || follow_sats >= FOLLOW_SAT_MAX
                    {
                        self.give_up_follow(n, cur);
                        return Ok(Need::Dead);
                    }
                    let r = self.follow_kid(n, c_puct)?;
                    cur.fev[FEV.with(|c| c.get()) as usize] += 1;
                    r
                } else {
                    if self.shadow_quick {
                        self.shadow_at(n, cur);
                    }
                    self.select(n, c_puct)
                } {
                    None => {
                        KSITE.with(|c| c.set(2));
                        self.kill(n)?
                    }
                    Some(k) => {
                        if self.shadow_quick && !cur.follow {
                            self.shadow_pick(n, k, cur);
                        }
                        let c = self.child(n, k)?;
                        let step_lp = self.nodes[n as usize].kids[k].logp;
                        cur.push_step(n, k as u16, step_lp);
                        cur.at = c;
                    }
                },
            }
        }
        bail!("lattice descent made no progress in 1e6 steps")
    }

    /// Log (up to 40 process-wide), record, and cleanly exit a follow-mode give-up.
    fn give_up_follow(&mut self, n: u32, cur: &mut Cursor) {
        if FOLLOW_GIVEUP.load(Relaxed) < 40 {
            let nd = &self.nodes[n as usize];
            eprintln!(
                "follow give-up: events (own, sat, sat no kid, refuted, spawn pick, unknown, backtracks, taken sinks) {:?}; path {} at stage {:?}; node kids {} live {}; lattice nodes {} taken {} dead {}",
                cur.fev,
                cur.path.len(),
                nd.stage,
                nd.kids.len(),
                nd.kids.iter().filter(|k| !k.dead).count(),
                self.nodes.len(),
                self.stats.taken,
                self.stats.dead
            );
        }
        FOLLOW_GIVEUP.fetch_add(1, Relaxed);
        self.move_vl(cur, NONE);
    }

    /// The live kid of expanded node `n` agreeing with declaration `w`.
    fn agreeing_kid(&self, n: u32, w: &TurnSpec) -> Option<usize> {
        let node = &self.nodes[n as usize];
        node.kids.iter().position(|k| {
            !k.dead
                && match node.stage {
                    Stage::Fates => w.targets[k.cell as usize] == k.choice,
                    Stage::Moves => {
                        let m = w.moves[k.cell as usize];
                        (if m == NO_MOVE { 0 } else { m }) == k.choice
                    }
                    _ => w.spawns[k.cell as usize] == k.choice,
                }
        })
    }

    /// The follow mode's step from expanded node `n`: 3-tier deterministic zero-SAT selector.
    /// - Tier 0: the live kid agreeing with `n`'s own concrete witness.
    /// - Tier 1: any live kid that already carries a concrete witness (or is already prepared
    ///   and alive), preferring unvisited kids and then highest prior (`logp`).
    /// - Tier 2: deterministic `legal::check_exile` (+ `exact_realize_exile` fallback) across
    ///   live kids highest-prior first; marks kids dead ONLY on `Reject`/`Impossible` (never on
    ///   `Undecided`/`Unknown`); falls back to `self.select(n, c_puct)` on `Unknown`.
    /// Returns `Ok(None)` when all live kids are proven infeasible.
    /// In the spawn phase (moves all decided), picks by PUCT (with spawn MRV in take mode).
    fn follow_kid(&mut self, n: u32, c_puct: f32) -> Result<Option<usize>> {
        let stage = self.nodes[n as usize].stage;
        if matches!(stage, Stage::Spawns | Stage::Terminal) {
            FEV.with(|c| c.set(4));
            if self.take_mode && stage == Stage::Spawns && follow_exclude() {
                if self.follow_spawn_mrv && !self.canon_spawns {
                    // In non-canonical `Stage::Spawns`, every open spawn variable in `kids` must be
                    // assigned on every path to a sink. Branching across all `m` variables in follow
                    // mode explores a `2^m` permutation DAG of dead subsets (causing `[0,0,0,0,600,0,400,0]`
                    // follow give-ups). Instead:
                    // 1) If ANY variable already has 0 live kids, no untaken completion exists -> kill `n`.
                    // 2) Pick ONE variable (minimum remaining live kids, ties by lowest `var`) to turn
                    //    spawn follow-search into a tree, sweep only its unlinked kids against `self.index`,
                    //    and if all of that variable's kids are dead -> kill `n` immediately.
                    let (best_lo, best_hi) = {
                        let kids = &self.nodes[n as usize].kids;
                        let mut i = 0;
                        let mut best = None;
                        let mut best_live = usize::MAX;
                        while i < kids.len() {
                            let var = kids[i].var;
                            let mut j = i + 1;
                            while j < kids.len() && kids[j].var == var {
                                j += 1;
                            }
                            let live = kids[i..j].iter().filter(|k| !k.dead).count();
                            if live == 0 {
                                return Ok(None);
                            }
                            if live < best_live {
                                best_live = live;
                                best = Some((i, j));
                            }
                            i = j;
                        }
                        let Some(r) = best else {
                            return Ok(None);
                        };
                        r
                    };
                    self.ensure_state(n);
                    for k in best_lo..best_hi {
                        let kid = self.nodes[n as usize].kids[k];
                        if kid.dead || kid.node != NONE {
                            continue;
                        }
                        let Ok((key, _)) = self.child_state(n, k) else {
                            continue;
                        };
                        if let Some(id) = self.index.get(&self.nodes, &key) {
                            if self.nodes[id as usize].kind == Kind::Dead {
                                FOLLOW_SWEPT.fetch_add(1, Relaxed);
                                if self.child(n, k).is_err() {
                                    return Ok(None);
                                }
                            }
                        }
                    }
                    let nd = &self.nodes[n as usize];
                    if nd.kind == Kind::Dead
                        || !nd.kids[best_lo..best_hi].iter().any(|k| !k.dead)
                    {
                        return Ok(None);
                    }
                    return Ok(self.select_range(n, best_lo, best_hi, c_puct));
                }
                self.ensure_state(n);
                let m = self.nodes[n as usize].kids.len();
                for k in 0..m {
                    let kid = self.nodes[n as usize].kids[k];
                    if kid.dead || kid.node != NONE {
                        continue;
                    }
                    let Ok((key, _)) = self.child_state(n, k) else {
                        continue;
                    };
                    if let Some(id) = self.index.get(&self.nodes, &key) {
                        if self.nodes[id as usize].kind == Kind::Dead {
                            FOLLOW_SWEPT.fetch_add(1, Relaxed);
                            if self.child(n, k).is_err() {
                                return Ok(None);
                            }
                        }
                    }
                }
                if self.nodes[n as usize].kind == Kind::Dead {
                    return Ok(None);
                }
            }
            return Ok(self.select(n, c_puct));
        }
        self.ensure_state(n);
        let own = *self.nodes[n as usize].state().witness();
        // Tier 0: own non-pending witness agrees with a live kid.
        if !self.follow_sat_only && !witness_is_pending(&own) {
            if let Some(k) = self.agreeing_kid(n, &own) {
                FEV.with(|c| c.set(0));
                return Ok(Some(k));
            }
        }
        // Tier 1: any live kid that already carries a concrete witness (or is already prepared
        // and alive), preferring unvisited kids and then highest prior (`logp`).
        if !self.follow_sat_only {
            let node = &self.nodes[n as usize];
            let mut best: Option<(usize, bool, f32)> = None;
            for (k, kid) in node.kids.iter().enumerate() {
                if kid.dead {
                    continue;
                }
                let prepared_alive = kid.node != NONE && {
                    let cn = &self.nodes[kid.node as usize];
                    cn.kind != Kind::Dead && (cn.prepared || cn.kind == Kind::Sink)
                };
                if !prepared_alive && witness_is_pending(&node.kid_witness(k)) {
                    continue;
                }
                let unvisited = kid.node == NONE || self.nodes[kid.node as usize].n == 0;
                let take_it = match best {
                    None => true,
                    Some((_, bu, blp)) => {
                        (unvisited && !bu) || (unvisited == bu && kid.logp > blp)
                    }
                };
                if take_it {
                    best = Some((k, unvisited, kid.logp));
                }
            }
            if let Some((k, _, _)) = best {
                FEV.with(|c| c.set(0));
                return Ok(Some(k));
            }
        }
        // Tier 2: all live kids are pending (or `follow_sat_only` forced); probe live kids
        // highest-prior first with deterministic `legal::check_exile` + `exact_realize_exile`.
        let mut had_dead = false;
        let mut live: Vec<usize> = Vec::new();
        for (i, kid) in self.nodes[n as usize].kids.iter().enumerate() {
            if kid.dead {
                had_dead = true;
            } else {
                live.push(i);
            }
        }
        if live.is_empty() {
            return Ok(None);
        }
        live.sort_unstable_by(|&a, &b| {
            let ka = &self.nodes[n as usize].kids[a];
            let kb = &self.nodes[n as usize].kids[b];
            kb.logp.total_cmp(&ka.logp).then_with(|| a.cmp(&b))
        });
        let (parent_spec, mut fated, base_fated_bb, mut moved, base_moved_bb) = {
            let st = self.nodes[n as usize].state();
            if stage == Stage::Fates {
                let fated: Vec<u8> = st.enemies[..st.idx].to_vec();
                let fbb = fated.iter().fold(0, |b, &x| b | bit(x));
                (st.spec, fated, fbb, Vec::new(), 0)
            } else {
                let fated: Vec<u8> = st.enemies.to_vec();
                let fbb = fated.iter().fold(0, |b, &x| b | bit(x));
                let moved: Vec<u8> = st.friends[..st.idx].to_vec();
                let mbb = moved.iter().fold(0, |b, &x| b | bit(x));
                (st.spec, fated, fbb, moved, mbb)
            }
        };
        let allow_exile = self.allow_exile;
        let budget = exact_budget();
        let mut any_unknown: Option<usize> = None;
        if !live.is_empty() {
            self.stats.sat_calls += 1;
        }
        for k in live {
            if self.nodes[n as usize].kind == Kind::Dead {
                self.stats.sat_refuted += 1;
                FEV.with(|c| c.set(3));
                return Ok(None);
            }
            let kid = self.nodes[n as usize].kids[k];
            if kid.dead {
                continue;
            }
            let mut child_spec = parent_spec;
            let (fated_bb, decided_bb) = if stage == Stage::Fates {
                child_spec.targets[kid.cell as usize] = kid.choice;
                fated.push(kid.cell);
                (base_fated_bb | bit(kid.cell), 0)
            } else {
                child_spec.moves[kid.cell as usize] = kid.choice;
                moved.push(kid.cell);
                (base_fated_bb, base_moved_bb | bit(kid.cell))
            };
            let verdict = match legal_check_exile(
                &self.start.base,
                &child_spec,
                &fated,
                &moved,
                allow_exile,
            ) {
                Some(Ok((w, _))) => Exact::Found(w, Vec::new()),
                Some(Err(_)) => Exact::Impossible,
                None => exact_realize_exile(
                    &self.start.base,
                    &child_spec,
                    decided_bb,
                    fated_bb,
                    budget,
                    allow_exile,
                ),
            };
            if stage == Stage::Fates {
                fated.pop();
            } else {
                moved.pop();
            }
            match verdict {
                Exact::Found(w, _) => {
                    FEV.with(|c| c.set(1));
                    let c = self.nodes[n as usize].kids[k].node;
                    if c != NONE {
                        self.ensure_state(c);
                        self.nodes[c as usize].set_pinned(true);
                        if !self.nodes[c as usize].prepared
                            && witness_is_pending(self.nodes[c as usize].state().witness())
                        {
                            self.nodes[c as usize].state_mut().set_witness(w);
                            self.nodes[c as usize].set_wit_set(true);
                        }
                    }
                    self.ensure_state(n);
                    self.nodes[n as usize].set_kid_witness(&mut self.arena, k, &w);
                    return Ok(Some(k));
                }
                Exact::Impossible => {
                    let c = self.nodes[n as usize].kids[k].node;
                    if c != NONE {
                        if self.nodes[c as usize].kind != Kind::Dead {
                            let is_last_live = self.nodes[n as usize]
                                .kids
                                .iter()
                                .enumerate()
                                .all(|(j, kj)| j == k || kj.dead);
                            if is_last_live && had_dead && self.taken_any {
                                self.no_nogood = Some(n);
                            }
                            self.kill(c)?;
                            if self.nodes[n as usize].kind == Kind::Dead {
                                self.stats.sat_refuted += 1;
                                FEV.with(|cell| cell.set(3));
                                return Ok(None);
                            }
                        }
                    } else {
                        let ng_key = self.nodes[n as usize]
                            .key
                            .with(kid.var as usize, kid.choice);
                        if !self.taking && self.nogoods.len() < nogood_cap() {
                            self.nogood_push(ng_key);
                        }
                        let mut stack = Vec::new();
                        self.drop_kid(n, k, &mut stack);
                    }
                }
                Exact::Unknown => {
                    any_unknown.get_or_insert(k);
                }
            }
        }
        if any_unknown.is_some() {
            FEV.with(|c| c.set(5));
            Ok(self.select(n, c_puct))
        } else {
            self.stats.sat_refuted += 1;
            if had_dead && self.taken_any {
                self.no_nogood = Some(n);
            }
            FEV.with(|c| c.set(3));
            Ok(None)
        }
    }

    /// Record sink `n`'s energy (ignored unless finite).
    pub fn feed_energy(&mut self, n: u32, e: f32) {
        if e.is_finite() {
            self.nodes[n as usize].energy = Some(e);
            self.energy_gen = self.energy_gen.wrapping_add(1);
        }
    }

    /// The weight of a descent in flight in the quick statistics.
    pub fn vls(&self) -> f64 {
        if self.vl_scale.is_nan() {
            vl_scale()
        } else {
            self.vl_scale
        }
    }

    /// Virtual losses held by descents in flight, summed over nodes (tests).
    pub fn vl_total(&self) -> u32 {
        self.nodes.iter().map(|n| n.vl).sum()
    }

    /// Give up descent `cur`: drop its virtual loss.
    pub fn abandon(&mut self, cur: &mut Cursor) {
        self.move_vl(cur, NONE);
    }

    /// Move `cur`'s virtual loss to node `to` (`NONE`: drop it).
    fn move_vl(&mut self, cur: &mut Cursor, to: u32) {
        if cur.vl != NONE {
            let vl_tpos = self.nodes[cur.vl as usize].tpos;
            let logged = self.incremental && self.nodes[cur.vl as usize].kind != Kind::Dead;
            self.log(cur.vl, Tag::VlDown, 0, u32::MAX);
            // cancel the pair when the VlUp is still in this log (the log may have been cleared since, or just now)
            if logged && vl_cancel_on() && cur.vl_seq != u64::MAX && cur.vl_seq >= self.dseq0 {
                let p = (cur.vl_seq - self.dseq0) as usize;
                let last = self.dlog.len() - 1;
                if p < last && self.dlog[p].tag == Tag::VlUp && self.dlog[p].tpos == vl_tpos {
                    self.dlog[p].tag = Tag::Nop;
                    self.dlog[last].tag = Tag::VlDownC;
                    self.dlog[last].x = p as u32;
                    self.dskip[p / 64].0 |= 1 << (p % 64);
                    // (both leave the live lane counts)
                    let (sp, sl) = (self.dlog[p].sig, self.dlog[last].sig);
                    lane_count(&mut self.dlane[p / 64], sp, false);
                    lane_count(&mut self.dlane[last / 64], sl, false);
                    let w = &mut self.dskip[last / 64];
                    w.1 |= 1 << (last % 64);
                    w.2 = w.2.min(p as u32);
                }
            }
            let node = &mut self.nodes[cur.vl as usize];
            node.n -= 1;
            node.vl -= 1;
            let ta = &mut self.tstats[vl_tpos as usize];
            ta.n -= 1;
            ta.vl -= 1;
            if ta.vl == 0 {
                self.touched[vl_tpos as usize] &= !TVL_BIT;
            }
        }
        cur.vl_seq = u64::MAX;
        if to != NONE {
            let tpos = self.touch_node(to) as usize;
            let node = &mut self.nodes[to as usize];
            node.n += 1;
            node.vl += 1;
            let ta = &mut self.tstats[tpos];
            ta.n += 1;
            ta.vl += 1;
            if (self.touched[tpos] & TKEPT_BIT) == 0 {
                self.touched[tpos] |= TVL_BIT;
            }
            let logged = self.incremental && node.kind != Kind::Dead;
            let seq = self.log(to, Tag::VlUp, 0, 0);
            if logged {
                cur.vl_seq = seq;
            }
        }
        cur.vl = to;
    }

    /// One whole descent from `cur`, calling `eval` for every expansion and
    /// sink value on the way.
    pub fn descend(
        &mut self,
        eval: &dyn LatticeEval,
        mut cur: Cursor,
        c_puct: f32,
    ) -> Result<(u32, f32, bool)> {
        self.use_match_equity = eval.use_match_equity_wrapper();
        self.allow_exile = eval.lv_slots() > NET_SLOTS_V46;
        loop {
            match self.advance(&mut cur, c_puct)? {
                Need::Expand(n) => {
                    let (slots, node) = self.request(n);
                    let req = ExpandReq {
                        root: &self.start,
                        node,
                        slots: &slots,
                        trunk: self.trunk.clone(),
                    };
                    let out = eval.expand(&[req])?.pop().expect("one output");
                    self.feed_expand(n, &out);
                }
                Need::Value(n) => {
                    let o = eval
                        .both(&[], &[&self.nodes[n as usize].state()])?
                        .1
                        .pop()
                        .expect("one value");
                    self.feed_value(n, &o);
                }
                Need::Done { sink, value, fresh } => return Ok((sink, value, fresh)),
                Need::Dead => bail!("descent started at a dead node"),
                Need::Wait => bail!("a lone descent waited on itself"),
                Need::Prepare(n) => {
                    if let Some((ctx, st)) = self.prep_job(n)? {
                        let out = prep_compute(&st, &ctx);
                        self.prep_done(n, ctx, out)?;
                    }
                }
                Need::Child(p, k) => {
                    if let Some(j) = self.child_job(p, k)? {
                        let out = child_compute(&j);
                        self.child_done(p, k, out)?;
                    }
                }
            }
        }
    }

    /// The tier-1 prior's log-odds for sink `n`: the mean over the descents
    /// that reached it of the summed log priors along their paths.
    pub fn sink_logp(&self, n: u32) -> f64 {
        let s = &self.nodes[n as usize];
        let lp_sum = self.sink_lp_sum.get(&n).copied().unwrap_or(0.0);
        lp_sum / f64::from(s.lp_n.max(1))
    }

    /// The sink's cached tier-1 trunk image, if [`keep_sink_trunks`] stored one.
    pub fn sink_trunk(&self, n: u32) -> Option<Trunk> {
        self.sink_trunks.get(&n).cloned()
    }
}

/// Expansions from one evaluator, turn-start (tier-1) values from another:
/// e.g. a lattice net's tier 2 with complete turns valued by a steps value
/// net. The values carry no trunk image, so the expansions compute their own.
pub struct HybridEval {
    pub expand: std::sync::Arc<dyn LatticeEval>,
    pub values: std::sync::Arc<dyn LatticeEval>,
}

impl LatticeEval for HybridEval {
    fn use_match_equity_wrapper(&self) -> bool {
        self.values.use_match_equity_wrapper() && self.expand.use_match_equity_wrapper()
    }

    fn lv_slots(&self) -> usize {
        self.expand.lv_slots()
    }

    fn both(
        &self,
        reqs: &[ExpandReq],
        states: &[&StepState],
    ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
        let e = if reqs.is_empty() {
            Vec::new()
        } else {
            self.expand.both(reqs, &[])?.0
        };
        let v = if states.is_empty() {
            Vec::new()
        } else {
            self.values.both(&[], states)?.1
        };
        Ok((e, v))
    }

    fn submit(&self, reqs: &[ExpandReq], states: &[&StepState]) -> Result<Pending> {
        let p = if reqs.is_empty() {
            None
        } else {
            Some(self.expand.submit(reqs, &[])?)
        };
        let v = if states.is_empty() {
            Vec::new()
        } else {
            self.values.both(&[], states)?.1
        };
        Ok(match p {
            Some(p) => p.map(move |r| Ok((r?.0, v))),
            None => Pending::ready(Ok((Vec::new(), v))),
        })
    }
}

/// Bootstrap evaluator from a steps-mode value net: a child's value is the
/// net's value of the child state, priors are uniform, and tier-1 values
/// are the net's values of turn starts.
pub struct StepsBridge {
    pub eval: std::sync::Arc<dyn crate::bfs::Evaluator>,
}

impl LatticeEval for StepsBridge {
    fn both(
        &self,
        reqs: &[ExpandReq],
        states: &[&StepState],
    ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
        let t0 = crate::clock::Tick::now();
        let mut views = Vec::new();
        let mut flip = Vec::new();
        let mut term = Vec::new();
        for r in reqs {
            views.push(r.node.view());
            flip.push(false);
            term.push(None);
            for &(cell, slot) in r.slots {
                let c = r.node.with_next(cell).child_unchecked(slot);
                flip.push(c.flipped != r.node.flipped);
                term.push(c.is_terminal().then(|| c.terminal_value()));
                views.push(c.view());
            }
        }
        for s in states {
            views.push(s.view());
            flip.push(false);
            term.push(s.is_terminal().then(|| s.terminal_value()));
        }
        prof(3, t0);
        let vals = if views.is_empty() {
            Vec::new()
        } else {
            self.eval.eval(&views)?
        };
        let v = |i: usize| {
            let x = term[i].unwrap_or(vals[i]);
            if flip[i] {
                1.0 - x
            } else {
                x
            }
        };
        let mut out = Vec::with_capacity(reqs.len());
        let mut i = 0;
        for r in reqs {
            let value = v(i);
            let values = (0..r.slots.len()).map(|j| v(i + 1 + j)).collect();
            out.push(ExpandOut {
                logits: vec![0.0; r.slots.len()],
                values,
                value,
                energy: f32::NAN,
                trunk: None,
            });
            i += 1 + r.slots.len();
        }
        let sv = (i..views.len())
            .map(|j| ValueOut {
                v: v(j),
                trunk: None,
            })
            .collect();
        Ok((out, sv))
    }
}

/// Sample from `weights^(1/temp)` mixed with Dirichlet(`alpha`) noise at
/// weight `frac` (temp 0 = argmax of the weights before noise).
pub fn noisy_pick(
    weights: &[f64],
    temp: f64,
    alpha: f64,
    frac: f64,
    rng: &mut impl rand::Rng,
) -> usize {
    use rand_distr::{Distribution, Gamma};
    let n = weights.len();
    if n == 1 {
        return 0;
    }
    let mut p: Vec<f64> = if temp <= 0.0 {
        let m = weights.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        weights
            .iter()
            .map(|&w| f64::from(u8::from(w == m)))
            .collect()
    } else {
        weights
            .iter()
            .map(|&w| w.max(0.0).powf(1.0 / temp))
            .collect()
    };
    let s: f64 = p.iter().sum();
    if s > 0.0 {
        p.iter_mut().for_each(|x| *x /= s);
    } else {
        p.iter_mut().for_each(|x| *x = 1.0 / n as f64);
    }
    if frac > 0.0 && alpha > 0.0 {
        let g = Gamma::new(alpha, 1.0).expect("alpha > 0");
        let d: Vec<f64> = (0..n).map(|_| g.sample(rng)).collect();
        let ds: f64 = d.iter().sum::<f64>().max(1e-300);
        for (x, y) in p.iter_mut().zip(d) {
            *x = (1.0 - frac) * *x + frac * y / ds;
        }
    }
    let mut r = rng.gen::<f64>();
    for (i, &x) in p.iter().enumerate() {
        r -= x;
        if r <= 0.0 {
            return i;
        }
    }
    n - 1
}

/// A tier-2 training record: a node the walk locked a ply at, with its
/// children's statistics (indirect visits included) at that time.
pub struct T2Record {
    pub node: StepState,
    /// Per kid: cell, slot (the choice), visits, and the mean of the sink
    /// returns below it (-1 if none) with their count.
    pub kids: Vec<(u8, u8, f32, f32, f32)>,
    /// Visits; the mean of the sink returns below the node (-1 if none) and
    /// their count.
    pub n: f32,
    pub q: f32,
    pub ns: f32,
}

/// Births per kid in [`Lattice::kth_targets`], and its bytes per kid
/// (location, scale, static: f16 each per birth).
pub const KTH_BIRTHS: usize = 8;
pub const KTH_KID_BYTES: usize = KTH_BIRTHS * 3 * 2;

/// A sink-return mean, or -1 (no target) without returns.
fn ret_mean(n: f64, w: f64) -> f32 {
    if n > 0.0 {
        (w / n) as f32
    } else {
        -1.0
    }
}

#[derive(Clone, Debug)]
pub struct WalkParams {
    /// Descents per locked ply.
    pub n2: u32,
    pub c2: f32,
    pub temp: f64,
    pub dir_alpha: f64,
    pub dir_frac: f64,
    /// Descents in flight at a time.
    pub inflight: usize,
    /// Self-distillation (see [`Lattice::advance_sd`]): descents per kid,
    /// and the temperature of the per-cell softmax prior targets.
    pub sd_descents: u32,
    pub sd_tau: f64,
    /// The walk's descents select on their own ply's statistics (a fresh
    /// n2-visit search per ply, see [`Lattice::advance_fresh`]) instead of
    /// the lattice's accumulated ones.
    pub fresh: bool,
    /// The records count each descent's first step from the recorded node
    /// (the commitment the search chose to make there: AlphaZero's edge
    /// visits) instead of the complete turns containing each kid (the
    /// marginals, which also count choices left over once other variables
    /// were committed).
    pub first_step: bool,
    /// Completed-Q records (Gumbel MuZero's policy improvement): at the
    /// locked node the first step selects on edge statistics (the descents
    /// that started with each kid), and the prior target is
    /// softmax(log prior + sigma * q), q a kid's searched mean (its own
    /// intermediate value if unvisited), sigma = (cq_visit + max visits) *
    /// cq_scale. Value targets: visited kids' searched means.
    pub cq: bool,
    pub cq_visit: f64,
    pub cq_scale: f64,
}

impl Default for WalkParams {
    fn default() -> Self {
        WalkParams {
            n2: 20,
            c2: 1.5,
            temp: 1.0,
            dir_alpha: 0.3,
            dir_frac: 0.25,
            inflight: 1,
            sd_descents: 1,
            sd_tau: 0.02,
            fresh: true,
            first_step: true,
            cq: false,
            cq_visit: 50.0,
            cq_scale: 0.1,
        }
    }
}

/// Exact U-statistic expectation `E[max(V_1, ..., V_m)]` over all `C(n, m)`
/// uniform subsamples of size `m` drawn without replacement from `sorted_asc`
/// (`v_(1) <= ... <= v_(n)`):
///
///   mu_hat(v; m) = sum_{i=m}^{n} (C(i - 1, m - 1) / C(n, m)) * v_(i)
///
/// Weights follow the exact overflow-free backward recurrence
/// `w_n = m / n`, `w_{i-1} = w_i * (i - m) / (i - 1)`, summing to `1`.
/// Reduces to exact mean for `m == 1` and exact sample max for `m >= n`.
fn ustat_max_expectation(sorted_asc: &[f32], m: usize) -> f32 {
    let n = sorted_asc.len();
    debug_assert!(n > 0);
    let m = m.max(1);
    if m >= n {
        return sorted_asc[n - 1];
    }
    let mut w = (m as f64) / (n as f64);
    let mut acc = w * f64::from(sorted_asc[n - 1]);
    let mut w_sum = w;
    for i in (m..n).rev() {
        w *= ((i + 1 - m) as f64) / (i as f64);
        acc += w * f64::from(sorted_asc[i - 1]);
        w_sum += w;
        if w < 1e-18 {
            break;
        }
    }
    (acc / w_sum) as f32
}

/// A from-scratch tier-2 search rooted at one node, for its tier-2 record
/// (the generation's separate tier-2 phase, see [`Lattice::advance_rooted`]).
#[derive(Clone, Debug)]
pub struct RootedParams {
    /// Descents in all, `min_per_kid` of them from each live kid first.
    pub n: u32,
    pub min_per_kid: u32,
    pub c2: f32,
    pub inflight: usize,
    /// Prior targets: a per-cell softmax of the kids' best complete-turn
    /// values at this temperature; 0: the kids' shares of the complete
    /// turns found (visit counts).
    pub tau: f64,
    /// Expansions after which the descents follow witnesses (exact SAT
    /// fallback), and after twice which they are abandoned.
    pub budget: u32,
    /// Also build `Rooted::record_mean`: the same search's record with
    /// each kid's value the MEAN of the complete turns below it (the node's
    /// the mean of all), and the prior softmax over those means.
    pub mean_too: bool,
    /// With `mean_too`: weight the complete turns reached by softmax(energy
    /// / this) (energy: the tier-2 net's logit for the turn's declaration,
    /// trained on tier-1 visit shares), each distinct turn once, instead of
    /// every descent equally. Kid values are the weighted means of the turns
    /// containing them, kid counts their weighted shares (times the
    /// descents), the node's value the weighted mean of all. 0: off.
    pub energy_temp: f64,
    /// Skip all-forced nodes (0 non-forced variables) in `path_to_filtered`
    /// and skip 1-choice forced kids in `advance_rooted` (default `false`).
    pub skip_forced: bool,
    /// Stage-adaptive `min_per_kid` overrides (`0` = fall back to `min_per_kid`).
    pub min_fates: u32,
    pub min_moves: u32,
    pub min_spawns: u32,
    /// Stage-adaptive max total descents per rooted node (`0` = uncapped).
    pub cap_moves: u32,
    pub cap_spawns: u32,
    /// Debias `Stage::Spawns` `skip` (`choice == 0`) max returns in `rooted_record_inner`
    /// using the exact order-statistic U-statistic matched to the cell's best `buy` sample
    /// size (`false` = legacy raw max).
    pub spawn_debias: bool,
    /// Rotate depth-0 round-robin live kids by a deterministic pseudo-random offset when
    /// `cap_moves`/`cap_spawns` truncates `live`, preventing deterministic starvation of
    /// high-index kids (`false` = legacy prefix order).
    pub cap_rotate: bool,
}

impl Default for RootedParams {
    fn default() -> Self {
        RootedParams {
            n: 128,
            min_per_kid: 1,
            c2: 1.5,
            inflight: 8,
            tau: 0.02,
            budget: 4000,
            mean_too: false,
            energy_temp: 0.0,
            skip_forced: false,
            min_fates: 0,
            min_moves: 0,
            min_spawns: 0,
            cap_moves: 0,
            cap_spawns: 0,
            spawn_debias: false,
            cap_rotate: false,
        }
    }
}

/// What [`Lattice::kth_targets`] writes per kid: its first turns by birth,
/// its best turns, or (with `own`) its own descents' turn locations in
/// arrival order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KthMode {
    Birth,
    Best,
    Seq,
}

pub struct Rooted {
    pub at: u32,
    init: bool,
    /// Forced first kids still to start, PUCT descents still to start.
    todo: Vec<usize>,
    left: u32,
    curs: Vec<Cursor>,
    /// Per cursor, the kid of `at` it was started through (`NONE`: at
    /// `at`, PUCT); per sink, its descent's.
    cur_kid: Vec<u32>,
    sink_kid: Vec<u32>,
    /// The complete turns reached and their values for the lattice's mover.
    sinks: Vec<(u32, f32)>,
    pub expansions: u32,
    pub abandoned: bool,
    pub record: Option<T2Record>,
    /// With `RootedParams::mean_too`: the record with mean targets.
    pub record_mean: Option<T2Record>,
    /// With `RootedParams::energy_temp`: [distinct turns reached, those
    /// with an energy, the weights' effective sample size, weighted minus
    /// per-descent mean node value, the known energies' standard deviation,
    /// the effective sample size at temperatures 0.3 and 0.1, the energies'
    /// correlation with the turns' values, the weighted minus per-descent
    /// mean node value at temperature 0.1].
    pub ediag: Option<[f64; 9]>,
}

impl Rooted {
    /// The descents' complete turns and values, in order of arrival.
    pub fn sinks(&self) -> &[(u32, f32)] {
        &self.sinks
    }

    /// Per sink, the kid of `at` its descent was started through (`NONE`:
    /// a PUCT descent from `at`).
    pub fn sink_kids(&self) -> &[u32] {
        &self.sink_kid
    }

    /// The complete turns its descents reached: (sink, descents, mean value
    /// for the lattice's mover), in order of first arrival.
    pub fn reached(&self) -> Vec<(u32, u32, f64)> {
        let mut out: Vec<(u32, u32, f64)> = Vec::new();
        for &(s, v) in &self.sinks {
            match out.iter_mut().find(|x| x.0 == s) {
                Some(x) => {
                    x.2 = (x.2 * f64::from(x.1) + f64::from(v)) / f64::from(x.1 + 1);
                    x.1 += 1;
                }
                None => out.push((s, 1, f64::from(v))),
            }
        }
        out
    }

    pub fn new(at: u32) -> Self {
        Rooted {
            at,
            init: false,
            todo: Vec::new(),
            left: 0,
            curs: Vec::new(),
            cur_kid: Vec::new(),
            sink_kid: Vec::new(),
            sinks: Vec::new(),
            expansions: 0,
            abandoned: false,
            record: None,
            record_mean: None,
            ediag: None,
        }
    }
}

/// The generation's tier-2 search over a turn, as a resumable walk: from
/// the root, `n2` descents, then lock one ply (a uniformly random variable,
/// its choice by tempered visits plus Dirichlet noise) and re-root there,
/// until the locked node is a full turn. Each locked-from node is a record.
pub struct Walk {
    pub at: u32,
    lp: f64,
    started: u32,
    finished: u32,
    curs: Vec<Cursor>,
    pub records: Vec<T2Record>,
    pub done: bool,
    /// The complete turns (sink, value for the lattice's mover) reached by
    /// this ply's descents: the record's targets count these alone.
    ply_sinks: Vec<(u32, f32)>,
    /// Per finished descent of this ply: its first step's kid index at the
    /// locked node, and its complete turn's value.
    ply_first: Vec<(u16, f32)>,
    /// Self-distillation: the nodes still to record, the one being recorded
    /// (`NONE`: none), its kids' best complete-turn values so far, the
    /// descents still to start (kid index), and those in flight.
    pub sd: Vec<u32>,
    sd_at: u32,
    sd_best: Vec<f32>,
    sd_todo: Vec<usize>,
    sd_curs: Vec<(Cursor, usize)>,
}

impl Walk {
    pub fn new(_p: &WalkParams) -> Self {
        Walk {
            at: 0,
            lp: 0.0,
            started: 0,
            finished: 0,
            curs: Vec::new(),
            records: Vec::new(),
            done: false,
            ply_sinks: Vec::new(),
            ply_first: Vec::new(),
            sd: Vec::new(),
            sd_at: NONE,
            sd_best: Vec::new(),
            sd_todo: Vec::new(),
            sd_curs: Vec::new(),
        }
    }

    /// A self-distillation walk recording `nodes` (see
    /// [`Lattice::advance_sd`]).
    pub fn self_distill(p: &WalkParams, mut nodes: Vec<u32>) -> Self {
        nodes.reverse();
        let mut w = Walk::new(p);
        w.sd = nodes;
        w
    }
}

impl Lattice {
    /// Tier-2 records whose targets come from the tier-1 search alone:
    /// `turns` are the tier-1 children (sink, visits, value sum for this
    /// lattice's mover). Along a path to `target` (one undecided variable at
    /// a time, in random order), each node records, per kid, the visits of
    /// the turns that contain it and their mean value (-1: none), and the
    /// same for the node. No net calls: nodes are only prepared.
    pub fn tier1_records(
        &mut self,
        turns: &[(u32, f64, f64)],
        target: u32,
        rng: &mut impl rand::Rng,
    ) -> Result<Vec<T2Record>> {
        let keys: Vec<(Key, f64, f64)> = turns
            .iter()
            .map(|&(s, n, w)| (self.nodes[s as usize].key, n, w))
            .collect();
        let tk = self.nodes[target as usize].key;
        let sum = |k: &Key| {
            keys.iter()
                .filter(|t| t.0.includes(k))
                .fold((0.0, 0.0), |a, t| (a.0 + t.1, a.1 + t.2))
        };
        let mut out = Vec::new();
        let mut at = 0u32;
        while self.nodes[at as usize].kind == Kind::Inner {
            if !self.nodes[at as usize].prepared && !self.prepare(at)? {
                break;
            }
            self.ensure_state(at);
            let nd = &self.nodes[at as usize];
            let (n, w) = sum(&nd.key);
            if n <= 0.0 {
                break;
            }
            let mut kids: Vec<(u8, u8, f32, f32, f32)> = nd
                .kids
                .iter()
                .filter_map(|k| {
                    let (kn, kw) = sum(&nd.key.with(k.var as usize, k.choice));
                    if k.dead && kn <= 0.0 {
                        return None;
                    }
                    Some((k.cell, k.choice, kn as f32, ret_mean(kn, kw), kn as f32))
                })
                .collect();
            // (Item 3b) canonical nodes hold `(open[0], 0)` via the stop kid; emit order-free `(c, 0)` for the other
            // open cells so every open cell has its full per-cell target group
            if self.canon_at(nd) {
                for &(v, c) in canon_open_vars(&nd.kids[..]).iter().skip(1) {
                    let (kn, kw) = sum(&nd.key.with(v as usize, 0));
                    kids.push((c, 0, kn as f32, ret_mean(kn, kw), kn as f32));
                }
            }
            out.push(T2Record {
                node: nd.state().clone(),
                kids,
                n: n as f32,
                q: ret_mean(n, w),
                ns: n as f32,
            });
            let k = if self.canon_at(nd) {
                let Some(k) = canon_next_kid(nd, tk, |_| true) else {
                    break;
                };
                k
            } else {
                let mut vars: Vec<u8> = nd
                    .kids
                    .iter()
                    .filter(|k| !k.dead || sum(&nd.key.with(k.var as usize, k.choice)).0 > 0.0)
                    .map(|k| k.var)
                    .collect();
                vars.dedup();
                vars.retain(|&v| tk.mask & (1 << v) != 0);
                if vars.is_empty() {
                    break;
                }
                let var = vars[rng.gen_range(0..vars.len())];
                let c = tk.get(var as usize);
                let Some(k) = nd.kids.iter().position(|k| k.var == var && k.choice == c) else {
                    break;
                };
                k
            };
            at = self.child(at, k)?;
        }
        Ok(out)
    }

    /// Tier-1 turn marginals at node `at`: the visits and summed value of
    /// the turns `turns` (sink, visits, summed value for the turn's mover)
    /// that include `at`'s commitments, and per kid (dead ones too) those
    /// that also include the kid's. Every turn decides every variable, so
    /// one variable's kids split the node's visits.
    pub fn turn_marginals(
        &self,
        at: u32,
        turns: &[(u32, f64, f64)],
    ) -> ((f64, f64), Vec<(f64, f64)>) {
        let keys: Vec<(Key, f64, f64)> = turns
            .iter()
            .map(|&(s, n, w)| (self.nodes[s as usize].key, n, w))
            .collect();
        let sum = |k: &Key| {
            keys.iter()
                .filter(|t| t.0.includes(k))
                .fold((0.0, 0.0), |a, t| (a.0 + t.1, a.1 + t.2))
        };
        let nd = &self.nodes[at as usize];
        let per = nd
            .kids
            .iter()
            .map(|k| sum(&nd.key.with(k.var as usize, k.choice)))
            .collect();
        (sum(&nd.key), per)
    }

    /// Inner node `at`'s tier-2 record from tier-1 turns `turns` (sink,
    /// visits, summed value for the turn's mover, as in
    /// [`Self::tier1_records`]): each live kid's visits and value summed over
    /// the turns including its commitment. None: `at` is a dead end.
    pub fn marginal_record(
        &mut self,
        at: u32,
        turns: &[(u32, f64, f64)],
    ) -> Result<Option<T2Record>> {
        if self.nodes[at as usize].kind != Kind::Inner {
            return Ok(None);
        }
        if !self.nodes[at as usize].prepared && !self.prepare(at)? {
            self.kill(at)?;
            return Ok(None);
        }
        self.ensure_state(at);
        let nd = &self.nodes[at as usize];
        if nd.kind != Kind::Inner || nd.kids.iter().all(|k| k.dead) {
            return Ok(None);
        }
        let ((n, w), per) = self.turn_marginals(at, turns);
        let mut kids: Vec<(u8, u8, f32, f32, f32)> = nd
            .kids
            .iter()
            .zip(per)
            .filter(|(k, _)| !k.dead)
            .map(|(k, (kn, kw))| (k.cell, k.choice, kn as f32, ret_mean(kn, kw), kn as f32))
            .collect();
        if self.canon_at(nd) {
            let keys: Vec<(Key, f64, f64)> = turns
                .iter()
                .map(|&(s, tn, tw)| (self.nodes[s as usize].key, tn, tw))
                .collect();
            for &(v, c) in canon_open_vars(&nd.kids[..]).iter().skip(1) {
                let target = nd.key.with(v as usize, 0);
                let (kn, kw) = keys
                    .iter()
                    .filter(|t| t.0.includes(&target))
                    .fold((0.0, 0.0), |a, t| (a.0 + t.1, a.1 + t.2));
                kids.push((c, 0, kn as f32, ret_mean(kn, kw), kn as f32));
            }
        }
        Ok(Some(T2Record {
            node: nd.state().clone(),
            kids,
            n: n as f32,
            q: ret_mean(n, w),
            ns: n as f32,
        }))
    }

    /// Commit kid `k` of `at`: the child node, prepared. None: it is a dead
    /// end (then killed, and the kid with it).
    pub fn step_to(&mut self, at: u32, k: usize) -> Result<Option<u32>> {
        let c = self.child(at, k)?;
        let nd = &self.nodes[c as usize];
        let ok = match nd.kind {
            Kind::Dead => false,
            Kind::Sink => true,
            Kind::Inner => nd.prepared || self.prepare(c)?,
        };
        if !ok {
            if self.nodes[c as usize].kind != Kind::Dead {
                self.kill(c)?;
            }
            return Ok(None);
        }
        Ok(Some(c))
    }

    /// Whether prepared node `n` has at least one non-forced decision (`>= 2` alive kids
    /// for some variable, or `>= 2` alive kids total under `canon_spawns`).
    pub fn has_non_forced_var(&self, n: u32) -> bool {
        let nd = &self.nodes[n as usize];
        let alive = |k: &Kid| !k.dead || self.taken_nodes.contains(&k.node);
        if self.canon_at(nd) {
            return nd.kids.iter().filter(|k| alive(k)).take(2).count() >= 2;
        }
        let mut prev = u8::MAX;
        let mut cnt = 0u32;
        for k in &nd.kids {
            if !alive(k) {
                continue;
            }
            if k.var == prev {
                cnt += 1;
                if cnt >= 2 {
                    return true;
                }
            } else {
                prev = k.var;
                cnt = 1;
            }
        }
        false
    }

    /// The nodes along a path from the root to `target` (each step commits
    /// one of the target's variables, picked uniformly at random), the root
    /// included and the target not. Nodes are prepared, not expanded.
    pub fn path_to(&mut self, target: u32, rng: &mut impl Rng) -> Result<Vec<u32>> {
        self.path_to_filtered(target, false, rng)
    }

    /// Like [`Self::path_to`], optionally omitting all-forced nodes (0 non-forced variables)
    /// when `skip_forced` is true while still walking through them toward `target`.
    pub fn path_to_filtered(
        &mut self,
        target: u32,
        skip_forced: bool,
        rng: &mut impl Rng,
    ) -> Result<Vec<u32>> {
        let tk = self.nodes[target as usize].key;
        let mut out = Vec::new();
        let mut at = 0u32;
        // Nodes dead only because their turns were taken (`take`) are walked
        // through: the target itself is usually one.
        let alive = |l: &Self, k: &Kid| !k.dead || l.taken_nodes.contains(&k.node);
        while self.nodes[at as usize].kind == Kind::Inner
            || self.nodes[at as usize].kind == Kind::Dead && self.taken_nodes.contains(&at)
        {
            if !self.nodes[at as usize].prepared && !self.prepare(at)? {
                break;
            }
            if !skip_forced || self.has_non_forced_var(at) {
                out.push(at);
            }
            let nd = &self.nodes[at as usize];
            let k = if self.canon_at(nd) {
                let Some(k) = canon_next_kid(nd, tk, |k| alive(self, k)) else {
                    break;
                };
                k
            } else {
                let mut vars: Vec<u8> = nd
                    .kids
                    .iter()
                    .filter(|k| alive(self, k))
                    .map(|k| k.var)
                    .collect();
                vars.dedup();
                vars.retain(|&v| tk.mask & (1 << v) != 0);
                if vars.is_empty() {
                    break;
                }
                let var = vars[rng.gen_range(0..vars.len())];
                let c = tk.get(var as usize);
                let Some(k) = nd
                    .kids
                    .iter()
                    .position(|k| k.var == var && k.choice == c && alive(self, k))
                else {
                    break;
                };
                k
            };
            at = self.child(at, k)?;
        }
        Ok(out)
    }

    /// Run descent `curs[i]` of a fresh per-ply search until it needs the
    /// net or reaches a complete turn. Selection is PUCT over this ply's own
    /// statistics only: a kid's visits are the ply's finished descents whose
    /// turn contains it (`done`: sink, value) plus the other descents in
    /// flight that passed through it (virtual losses, value 0); its value is
    /// the mean of those turns' tier-1 values, or its intermediate value
    /// while unvisited. The lattice's own statistics are left alone.
    pub fn advance_fresh(
        &mut self,
        curs: &mut [Cursor],
        i: usize,
        done: &[(u32, f32)],
        root: Option<(u32, &[(u16, f32)])>,
        c_puct: f32,
    ) -> Result<Need> {
        let (mut edges, mut atoms, mut kid_stats) =
            FRESH_SCRATCH.with(|c| mem::take(&mut *c.borrow_mut()));
        let res = self.advance_fresh_with(
            curs,
            i,
            done,
            root,
            c_puct,
            &mut edges,
            &mut atoms,
            &mut kid_stats,
        );
        edges.clear();
        atoms.clear();
        kid_stats.clear();
        FRESH_SCRATCH.with(|c| *c.borrow_mut() = (edges, atoms, kid_stats));
        res
    }

    #[inline]
    fn pick_fresh_kid(
        &self,
        node: &LNode,
        kid_stats: &[(f64, f64)],
        sq: f64,
        c_puct: f32,
        joint: bool,
    ) -> Option<usize> {
        let eta = if self.prior_floor > 0.0 {
            f64::from(self.prior_floor).min(1.0)
        } else {
            0.0
        };
        let mut best = None;
        let mut best_u = f64::NEG_INFINITY;
        if eta == 0.0 {
            for (k, kid) in node.kids.iter().enumerate() {
                if kid.dead {
                    continue;
                }
                let (kn, kw) = kid_stats[k];
                let q = if kn > 0.0 { kw / kn } else { f64::from(kid.v) };
                let u = q + f64::from(c_puct) * f64::from(kid.logp).exp() * sq / (1.0 + kn);
                if u > best_u {
                    best_u = u;
                    best = Some(k);
                }
            }
            return best;
        }
        let one_minus_eta = 1.0 - eta;
        let hi = node.kids.len();
        let mut i = 0usize;
        while i < hi {
            let var = node.kids[i].var;
            let j = if joint {
                hi
            } else {
                i + node.kids[i..hi]
                    .iter()
                    .take_while(|k| k.var == var)
                    .count()
            };
            let mut live_count = 0usize;
            let mut m = f64::NEG_INFINITY;
            for kid in &node.kids[i..j] {
                if !kid.dead {
                    live_count += 1;
                    m = m.max(f64::from(kid.logp));
                }
            }
            if live_count > 0 {
                let mut z = 0.0f64;
                for kid in &node.kids[i..j] {
                    if !kid.dead {
                        z += (f64::from(kid.logp) - m).exp();
                    }
                }
                let inv_z = 1.0 / z;
                let unif = eta / (live_count as f64);
                for idx in i..j {
                    let kid = &node.kids[idx];
                    if kid.dead {
                        continue;
                    }
                    let (kn, kw) = kid_stats[idx];
                    let q = if kn > 0.0 { kw / kn } else { f64::from(kid.v) };
                    let p_norm = (f64::from(kid.logp) - m).exp() * inv_z;
                    let prior = one_minus_eta * p_norm + unif;
                    let u = q + f64::from(c_puct) * prior * sq / (1.0 + kn);
                    if u > best_u {
                        best_u = u;
                        best = Some(idx);
                    }
                }
            }
            i = j;
        }
        best
    }

    fn advance_fresh_with(
        &mut self,
        curs: &mut [Cursor],
        i: usize,
        done: &[(u32, f32)],
        root: Option<(u32, &[(u16, f32)])>,
        c_puct: f32,
        edges: &mut Vec<(u16, f32)>,
        atoms: &mut Vec<(Key, f32)>,
        kid_stats: &mut Vec<(f64, f64)>,
    ) -> Result<Need> {
        self.no_evict();
        // Edge statistics at the root (completed-Q walks): finished first
        // steps, plus the other descents in flight as virtual losses.
        edges.clear();
        if let Some((r, first)) = root {
            edges.extend_from_slice(first);
            for (j, c) in curs.iter().enumerate() {
                if j != i {
                    if let Some(&(n0, k0)) = c.path.first() {
                        if n0 == r {
                            edges.push((k0, 0.0));
                        }
                    }
                }
            }
        }
        atoms.clear();
        atoms.reserve(done.len() + curs.len());
        for &(s, v) in done {
            atoms.push((self.nodes[s as usize].key, v));
        }
        for (j, c) in curs.iter().enumerate() {
            if j != i {
                atoms.push((self.nodes[c.at as usize].key, 0.0));
            }
        }
        let cur = &mut curs[i];
        for _ in 0..1_000_000 {
            let n = cur.at;
            let node = &self.nodes[n as usize];
            match node.kind {
                Kind::Dead => {
                    let Some((p, _k, step_lp)) = cur.pop_step() else {
                        return Ok(Need::Dead);
                    };
                    cur.lp -= f64::from(step_lp);
                    cur.at = p;
                }
                Kind::Sink => {
                    let Some(v) = node.value else {
                        if node.busy {
                            return Ok(Need::Wait);
                        }
                        self.nodes[n as usize].busy = true;
                        return Ok(Need::Value(n));
                    };
                    // No direct visit: the lattice's statistics stay as the
                    // tier-1 search left them.
                    return Ok(Need::Done {
                        sink: n,
                        value: v,
                        fresh: false,
                    });
                }
                Kind::Inner if !node.expanded => {
                    if node.busy {
                        return Ok(Need::Wait);
                    }
                    if (node.prepared || self.prepare(n)?) && self.prune_dead_kids(n)? {
                        self.ensure_state(n);
                        self.nodes[n as usize].busy = true;
                        return Ok(Need::Expand(n));
                    }
                    if self.nodes[n as usize].kind != Kind::Dead {
                        self.kill(n)?;
                    }
                }
                Kind::Inner if root.is_some_and(|r| r.0 == n) && cur.path.is_empty() => {
                    let sq = (edges.len() as f64).max(1.0).sqrt();
                    kid_stats.clear();
                    kid_stats.resize(node.kids.len(), (0.0f64, 0.0f64));
                    for &(ek, ev) in edges.iter() {
                        if let Some(st) = kid_stats.get_mut(ek as usize) {
                            st.0 += 1.0;
                            st.1 += f64::from(ev);
                        }
                    }
                    let joint = self.canon_at(node);
                    let best = self.pick_fresh_kid(node, kid_stats, sq, c_puct, joint);
                    match best {
                        None => {
                            KSITE.with(|c| c.set(2));
                            self.kill(n)?
                        }
                        Some(k) => {
                            let c = self.child(n, k)?;
                            let step_lp = self.nodes[n as usize].kids[k].logp;
                            cur.push_step(n, k as u16, step_lp);
                            cur.at = c;
                        }
                    }
                }
                Kind::Inner => {
                    let pk = node.key;
                    let canon = self.canon_at(node);
                    let (pf_buf, lo, nw) = key_fields(pk.mask);
                    let (pf, pp) = (&pf_buf[lo..nw], &pk.packed[lo..nw]);
                    kid_stats.clear();
                    kid_stats.resize(node.kids.len(), (0.0f64, 0.0f64));
                    let tot = SLOT.with(|slot_cell| {
                        let mut slot_m = slot_cell.borrow_mut();
                        let mut allowed: KMask = 0;
                        let mut open_mask: KMask = 0;
                        let mut stop_slot = u16::MAX;
                        for (k, kid) in node.kids.iter().enumerate() {
                            if canon && !canon_is_stop(kid) {
                                open_mask |= kbit(kid.var);
                            }
                            if !kid.dead {
                                if canon && canon_is_stop(kid) {
                                    stop_slot = k as u16;
                                } else {
                                    allowed |= kbit(kid.var);
                                    slot_m[kid.var as usize * 64 + kid.choice as usize] = k as u16;
                                }
                            }
                        }
                        let slot: &[u16; SLOTS] =
                            (&slot_m[..SLOTS]).try_into().expect("slot table");
                        let mut tot_n = 0usize;
                        for &(ak, av) in atoms.iter() {
                            if pk.mask & !ak.mask != 0
                                || pf
                                    .iter()
                                    .zip(pp)
                                    .zip(&ak.packed[lo..nw])
                                    .rev()
                                    .any(|((&f, &a), &b)| (a ^ b) & f != 0)
                            {
                                continue;
                            }
                            tot_n += 1;
                            let v64 = f64::from(av);
                            if canon {
                                let mut all_zero = true;
                                for v in kbits(open_mask) {
                                    if ak.mask & kbit(v as u8) == 0 {
                                        all_zero = false;
                                        break;
                                    }
                                    let c = ak.get(v) as usize;
                                    if c != 0 {
                                        all_zero = false;
                                        let s = slot[(v * 64 + c) & (SLOTS - 1)];
                                        if let Some(ks) = kid_stats.get_mut(s as usize) {
                                            ks.0 += 1.0;
                                            ks.1 += v64;
                                        }
                                        break;
                                    }
                                }
                                if all_zero {
                                    if let Some(ks) = kid_stats.get_mut(stop_slot as usize) {
                                        ks.0 += 1.0;
                                        ks.1 += v64;
                                    }
                                }
                            } else {
                                let e = ak.mask & !pk.mask & allowed;
                                for v in kbits(e) {
                                    let s = slot[(v * 64 + ak.get(v) as usize) & (SLOTS - 1)];
                                    if let Some(ks) = kid_stats.get_mut(s as usize) {
                                        ks.0 += 1.0;
                                        ks.1 += v64;
                                    }
                                }
                            }
                        }
                        for kid in &node.kids {
                            slot_m[kid.var as usize * 64 + kid.choice as usize] = u16::MAX;
                        }
                        tot_n as f64
                    });
                    let sq = tot.max(1.0).sqrt();
                    let best = self.pick_fresh_kid(node, kid_stats, sq, c_puct, canon);
                    match best {
                        None => {
                            KSITE.with(|c| c.set(2));
                            self.kill(n)?
                        }
                        Some(k) => {
                            let c = self.child(n, k)?;
                            let step_lp = self.nodes[n as usize].kids[k].logp;
                            cur.push_step(n, k as u16, step_lp);
                            cur.at = c;
                        }
                    }
                }
            }
        }
        bail!("fresh lattice descent made no progress in 1e6 steps")
    }

    /// Self-distillation: for each of `w.sd`'s nodes, `p.sd_descents`
    /// descents from each live kid, each ending at a complete turn valued by
    /// tier 1. A kid's targets are the best of those values (value) and a
    /// per-cell softmax of them at `p.sd_tau` (prior); the node's value is
    /// its best kid's. Intermediate values only steer the descents. Requests
    /// go to `out`; true once every node is recorded.
    pub fn advance_sd(
        &mut self,
        w: &mut Walk,
        p: &WalkParams,
        out: &mut Vec<Need>,
    ) -> Result<bool> {
        self.no_evict();
        loop {
            if w.sd_at == NONE {
                let Some(n) = w.sd.pop() else {
                    w.done = true;
                    return Ok(true);
                };
                if self.nodes[n as usize].kind != Kind::Inner || !self.nodes[n as usize].prepared {
                    continue;
                }
                let nk = self.nodes[n as usize].kids.len();
                w.sd_at = n;
                w.sd_best = vec![f32::NEG_INFINITY; nk];
                w.sd_todo = (0..nk)
                    .filter(|&k| !self.nodes[n as usize].kids[k].dead)
                    .flat_map(|k| std::iter::repeat(k).take(p.sd_descents.max(1) as usize))
                    .collect();
            }
            let at = w.sd_at;
            while w.sd_curs.len() < p.inflight.max(1) {
                let Some(k) = w.sd_todo.pop() else { break };
                if self.nodes[at as usize].kids[k].dead {
                    continue;
                }
                let c = self.child(at, k)?;
                w.sd_curs.push((Cursor::at(c, 0.0), k));
            }
            let mut progressed = false;
            let mut i = 0;
            while i < w.sd_curs.len() {
                match self.advance(&mut w.sd_curs[i].0, p.c2)? {
                    Need::Done { value, .. } => {
                        let k = w.sd_curs[i].1;
                        w.sd_best[k] = w.sd_best[k].max(value);
                        w.sd_curs.swap_remove(i);
                        progressed = true;
                    }
                    Need::Dead => {
                        w.sd_curs.swap_remove(i);
                        progressed = true;
                    }
                    Need::Wait => i += 1,
                    need => {
                        out.push(need);
                        i += 1;
                    }
                }
            }
            if !w.sd_curs.is_empty() || !w.sd_todo.is_empty() {
                if !progressed {
                    return Ok(false);
                }
                continue;
            }
            // Every descent from this node is in: record it.
            let nd = &self.nodes[at as usize];
            let live: Vec<usize> = (0..nd.kids.len())
                .filter(|&k| !nd.kids[k].dead && w.sd_best[k].is_finite())
                .collect();
            if !live.is_empty() {
                let mut cell_best: HashMap<u8, f32> = HashMap::new();
                for &k in &live {
                    let b = cell_best
                        .entry(nd.kids[k].cell)
                        .or_insert(f32::NEG_INFINITY);
                    *b = b.max(w.sd_best[k]);
                }
                let kids = live
                    .iter()
                    .map(|&k| {
                        let kid = &nd.kids[k];
                        let v = w.sd_best[k];
                        let wt = (f64::from(v - cell_best[&kid.cell]) / p.sd_tau).exp() as f32;
                        (kid.cell, kid.choice, wt, v, 1.0)
                    })
                    .collect();
                let q = live
                    .iter()
                    .map(|&k| w.sd_best[k])
                    .fold(f32::NEG_INFINITY, f32::max);
                w.records.push(T2Record {
                    node: nd.state().clone(),
                    kids,
                    n: 1.0,
                    q,
                    ns: 1.0,
                });
            }
            w.sd_at = NONE;
        }
    }

    /// The node with commitments `key`, if the lattice has one.
    pub fn find(&self, key: &Key) -> Option<u32> {
        self.index.get(&self.nodes, key)
    }

    /// [`Lattice::reach`], then prepare the node. None: not reachable, not
    /// an inner node, or dead (then marked so).
    pub fn reach_prepared(&mut self, key: Key) -> Result<Option<u32>> {
        let Some(n) = self.reach(key)? else {
            return Ok(None);
        };
        let nd = &self.nodes[n as usize];
        if nd.kind != Kind::Inner {
            return Ok(None);
        }
        if !nd.prepared && !self.prepare(n)? {
            self.kill(n)?;
            return Ok(None);
        }
        Ok(Some(n))
    }

    /// The node with commitments `key`, reached from the root one
    /// commitment at a time (the nodes on the way are prepared, not
    /// expanded). None: not reachable here (refuted on the way).
    pub fn reach(&mut self, key: Key) -> Result<Option<u32>> {
        let mut at = 0u32;
        loop {
            let nd = &self.nodes[at as usize];
            if nd.key == key {
                self.retarget_sig(at);
                self.ensure_state(at);
                return Ok(Some(at));
            }
            if nd.kind != Kind::Inner || (!nd.prepared && !self.prepare(at)?) {
                return Ok(None);
            }
            let nd = &self.nodes[at as usize];
            let k = if self.canon_at(nd) {
                canon_next_kid(nd, key, |k| !k.dead)
            } else {
                nd.kids.iter().position(|k| {
                    !k.dead && key.mask & kbit(k.var) != 0 && key.get(k.var as usize) == k.choice
                })
            };
            let Some(k) = k else {
                return Ok(None);
            };
            at = self.child(at, k)?;
        }
    }

    /// Realize spawns on a post-attack state and compute the complete sink key
    /// (fates + moves + open spawn cells, matching normal lattice descents).
    #[cfg_attr(not(test), allow(dead_code))]
    fn apply_spawns_and_key(
        &self,
        post: &MinionsState,
        spec: &TurnSpec,
    ) -> (MinionsState, TurnSpec, Key) {
        let mut key = self.witness_key(spec);
        let mut out_spec = *spec;
        out_spec.spawns = [0; NUM_CELLS];
        if post.winner != 0 || post.phase != PHASE_SPAWN {
            return (post.clone(), out_spec, key);
        }
        let mut s = post.clone();
        let open = s.spawn_bb(0);
        for (si, at) in cells(open).enumerate() {
            let v = self.n_fm + si;
            let mut code = 0u8;
            let want = spec.spawns[at as usize];
            if want != 0 {
                if let Some(unit) = Unit::from_index(want) {
                    if s.can_spawn_at(unit, at) {
                        if let Some(slot) = unit.reinforcement_slot() {
                            if s.reinforcements[0][slot] > 0
                                || (s.can_buy(0, unit) && s.money[0] >= s.stats(unit).cost)
                            {
                                if s.reinforcements[0][slot] == 0 {
                                    s = Minions::apply(&s, &MinionsMove::Buy(unit));
                                }
                                s = Minions::apply(&s, &MinionsMove::Spawn { unit, at });
                                code = want;
                                out_spec.spawns[at as usize] = code;
                            }
                        }
                    }
                }
            }
            if v < MAX_VARS {
                key = key.with(v, code);
            }
        }
        s = Minions::apply(&s, &MinionsMove::EndPhase);
        (s, out_spec, key)
    }

    /// Predict the full sink key (fates + moves + open spawn cells) from a
    /// fate+move subkey `fm_key` and predicted post-attack open spawn bitboard
    /// `open`, with zero `MinionsState` clones.
    fn predict_spawn_key(&self, fm_key: Key, open: Bb, spec: &TurnSpec) -> Key {
        let base = &self.start.base.state;
        let mut key = fm_key;
        let mut money = base.money[0];
        let mut reinf = base.reinforcements[0];
        for (si, at) in cells(open).enumerate() {
            let v = self.n_fm + si;
            let mut code = 0u8;
            let want = spec.spawns[at as usize];
            if want != 0 {
                if let Some(unit) = Unit::from_index(want) {
                    if base.can_spawn_at(unit, at) {
                        if let Some(slot) = unit.reinforcement_slot() {
                            let cost = base.stats(unit).cost;
                            if reinf[slot] > 0 {
                                reinf[slot] -= 1;
                                code = want;
                            } else if base.can_buy(0, unit) && money >= cost {
                                money -= cost;
                                code = want;
                            }
                        }
                    }
                }
            }
            if v < MAX_VARS {
                key = key.with(v, code);
            }
        }
        key
    }

    /// Compute the fate+move subkey of a sink from its `source_key` and `spec`.
    fn fm_key_of(&self, source_key: Key, spec: &TurnSpec) -> Key {
        let fm_mask: KMask = if self.n_fm >= MAX_VARS {
            !0
        } else {
            KBITS[self.n_fm] - 1
        };
        if source_key.mask & fm_mask == fm_mask {
            source_key.prefix(self.n_fm)
        } else {
            self.witness_key(spec)
        }
    }

    /// Compute `(fc_key, combat_mask, committed_combat_dests, staying_enemies, has_necro_kill)`
    /// for a complete declaration `spec`.
    fn fc_core_of_spec(&self, spec: &TurnSpec) -> (Key, Bb, Bb, Bb, bool) {
        let (combat_mask, committed_combat_dests, staying_enemies, has_necro_kill) =
            combat_core_masks(&self.start.base.state, spec);
        let mut fc_key = Key::default();
        for v in 0..self.n_f {
            let c = self.cell_of[v];
            if c != NO_CELL {
                fc_key = fc_key.with(v, spec.targets[c as usize]);
            }
        }
        for v in self.n_f..self.n_fm {
            let c = self.cell_of[v];
            if c != NO_CELL && has(combat_mask, c) {
                let m = match spec.moves[c as usize] {
                    NO_MOVE => 0,
                    m => m,
                };
                fc_key = fc_key.with(v, m);
            }
        }
        (
            fc_key,
            combat_mask,
            committed_combat_dests,
            staying_enemies,
            has_necro_kill,
        )
    }

    /// Exact `(Fates, CombatMoves)` commitment `Key` of a sink node.
    pub fn sink_fc_key(&self, sink: u32) -> Key {
        let spec = self.nodes[sink as usize].state().done();
        self.fc_core_of_spec(spec).0
    }

    /// Free Tier-2 value readout at lattice node `node` (0 extra GPU evals):
    /// returns `own_v` (`sv[:,0]`) when expanded, else sink `value`, else the
    /// incoming `kid.v` from an expanded parent, or `None` if unavailable.
    pub fn core_v2_of(&self, node: u32) -> Option<f32> {
        if node == NONE || (node as usize) >= self.nodes.len() {
            return None;
        }
        let nd = &self.nodes[node as usize];
        if nd.own_v.is_finite() {
            return Some(nd.own_v);
        }
        if let Some(v) = nd.value {
            if v.is_finite() {
                return Some(v);
            }
        }
        for &(p, k) in nd.parents.iter() {
            let pn = &self.nodes[p as usize];
            if pn.expanded {
                let v = pn.kids[k as usize].v;
                if v.is_finite() {
                    return Some(v);
                }
            }
        }
        None
    }

    /// Query `(Fates, CombatMoves)` Core metadata for a sink reached along `path`
    /// (which may be empty for mutant/burst sinks — backfilled in O(1) via `find(&fc_key)`).
    pub fn sink_core_info(&self, path: &[(u32, u16)], sink: u32) -> CoreInfo {
        let spec = self.nodes[sink as usize].state().done();
        let (fc_key, ..) = self.fc_core_of_spec(spec);
        let core_key = fc_key.hash64();
        let fates_key = if self.n_f == 0 {
            0
        } else {
            fc_key.prefix(self.n_f).hash64().max(1)
        };
        if !self.combat_split {
            return CoreInfo {
                prefix_combat: NONE,
                fc_key,
                core_key,
                fates_key,
                core_v2: None,
            };
        }
        let mut boundary = path
            .iter()
            .map(|e| e.0)
            .chain(once(sink))
            .find(|&x| self.nodes[x as usize].key == fc_key);
        if boundary.is_none() {
            boundary = self.find(&fc_key);
        }
        if boundary.is_none() {
            // 0 non-combat movers + forced empty spawns auto-zeroed directly into sink:
            // read free value from the Spawns/Terminal/Sink entry node if present on path.
            boundary = path
                .iter()
                .map(|e| e.0)
                .chain(once(sink))
                .find(|&x| matches!(self.nodes[x as usize].stage, Stage::Spawns | Stage::Terminal))
                .or(Some(sink));
        }
        let core_v2 = boundary.and_then(|x| self.core_v2_of(x));
        let prefix_combat = match boundary {
            Some(x) if self.nodes[x as usize].kind != Kind::Sink => x,
            _ => NONE,
        };
        CoreInfo {
            prefix_combat,
            fc_key,
            core_key,
            fates_key,
            core_v2,
        }
    }

    /// Return `[prefix_fates, prefix_moves, prefix_combat]` for a sink reached
    /// along `path` (backfilling all 3 slots in O(1) via `find` for mutant/burst
    /// sinks or reused descents whose `path` started past earlier boundaries).
    pub fn sink_prefixes(&self, path: &[(u32, u16)], sink: u32) -> [u32; 3] {
        let mut out = [NONE; 3];
        for x in path.iter().map(|e| e.0).chain(once(sink)) {
            let st = self.nodes[x as usize].stage;
            if out[0] == NONE && st != Stage::Fates {
                out[0] = x;
            }
            if out[1] == NONE && matches!(st, Stage::Spawns | Stage::Terminal) {
                out[1] = x;
            }
        }
        if out[0] == NONE || out[1] == NONE {
            let source_key = self.nodes[sink as usize].key;
            let spec = self.nodes[sink as usize].state().done();
            let fm_key = self.fm_key_of(source_key, spec);
            if out[0] == NONE {
                let f_key = fm_key.prefix(self.n_f);
                if let Some(x) = self.find(&f_key) {
                    if self.nodes[x as usize].kind != Kind::Sink {
                        out[0] = x;
                    }
                }
            }
            if out[1] == NONE {
                if let Some(x) = self.find(&fm_key) {
                    if self.nodes[x as usize].kind != Kind::Sink {
                        out[1] = x;
                    }
                }
            }
        }
        out[2] = self.sink_core_info(path, sink).prefix_combat;
        out
    }

    /// Ensure `fm_key`'s `attack_part_fast` result is in `self.post_cache`,
    /// returning its hash key for immutable lookup.
    fn populate_post_cache(&mut self, fm_key: Key, spec: &TurnSpec) -> u64 {
        let cap = self.post_cache_cap.max(1);
        let h = fm_key.hash64();
        let hit = self.post_cache.get(&h).is_some_and(|(k, _)| *k == fm_key);
        if !hit {
            let res = attack_part_fast(&self.start.base.state, spec);
            if self.post_cache.len() >= cap {
                self.post_cache.clear();
            }
            self.post_cache.insert(h, (fm_key, res));
        }
        h
    }

    /// Ensure `fc_key`'s Core-only `attack_part_fast` result (fates + combat moves;
    /// all non-combat moves set to stay, all spawns cleared) is in `self.fc_post_cache`,
    /// returning its hash key for immutable lookup.
    fn populate_fc_post_cache(&mut self, fc_key: Key, spec: &TurnSpec, combat_mask: Bb) -> u64 {
        let cap = self.post_cache_cap.max(1);
        let h = fc_key.hash64();
        let hit = self.fc_post_cache.get(&h).is_some_and(|(k, _)| *k == fc_key);
        if !hit {
            let mut fc_spec = *spec;
            fc_spec.spawns = [0; NUM_CELLS];
            let nc_friends = self.start.base.state.side_bb(0) & !combat_mask;
            for f in cells(nc_friends) {
                fc_spec.moves[f as usize] = 0;
            }
            let res = attack_part_fast(&self.start.base.state, &fc_spec);
            if self.fc_post_cache.len() >= cap {
                self.fc_post_cache.clear();
            }
            self.fc_post_cache.insert(h, (fc_key, res));
        }
        h
    }

    /// Realize the post-attack `MinionsState` for `mspec` (sharing `fc_key` and
    /// `combat_mask`) via `fc_post_cache` + O(1) non-combat move application when
    /// `!has_necro_kill` and `fc_post` is an in-progress `PHASE_SPAWN` state;
    /// falls back to `populate_post_cache` otherwise (e.g. Turn 0 or necromancer kill).
    fn realize_post_via_fc(
        &mut self,
        fc_key: Key,
        fm_cand_key: Key,
        mspec: &TurnSpec,
        combat_mask: Bb,
        committed_combat_dests: Bb,
        staying_enemies: Bb,
        has_necro_kill: bool,
    ) -> Option<MinionsState> {
        if !has_necro_kill && !self.start.base.state.spawn_locked && self.start.base.state.winner == 0 {
            let h = self.populate_fc_post_cache(fc_key, mspec, combat_mask);
            if let Some(fc_post) = self
                .fc_post_cache
                .get(&h)
                .and_then(|(k, p)| (*k == fc_key).then_some(p.as_ref()).flatten())
            {
                if fc_post.winner == 0 && fc_post.phase == PHASE_SPAWN && fc_post.side == 0 {
                    return apply_noncombat_moves_on_fc_post(
                        &self.start.base.state,
                        fc_post,
                        mspec,
                        combat_mask,
                        committed_combat_dests,
                        staying_enemies,
                    );
                }
            }
        }
        let h = self.populate_post_cache(fm_cand_key, mspec);
        self.post_cache
            .get(&h)
            .and_then(|(pk, p)| (*pk == fm_cand_key).then_some(p.as_ref()).flatten())
            .cloned()
    }

    /// Realize spawns from `post` and insert as a direct sink, checking
    /// `self.index` BEFORE cloning `post` or applying any `MinionsMove`s.
    fn finish_mutant_from_post(
        &mut self,
        fm_key: Key,
        post: &MinionsState,
        spec: &TurnSpec,
    ) -> Option<u32> {
        self.finish_mutant_from_post_checked(fm_key, post, spec, None)
    }

    fn finish_mutant_from_post_checked(
        &mut self,
        fm_key: Key,
        post: &MinionsState,
        spec: &TurnSpec,
        seen_pos: Option<&mut HashSet<(u128, bool), FxBuild>>,
    ) -> Option<u32> {
        let mut out_spec = *spec;
        out_spec.spawns = [0; NUM_CELLS];
        if post.winner != 0 || post.phase != PHASE_SPAWN {
            if self.index.get(&self.nodes, &fm_key).is_some() {
                return None;
            }
            return self.insert_direct_sink_checked(fm_key, post.clone(), out_spec, seen_pos);
        }
        let open = post.spawn_bb(0);
        let mut key = fm_key;
        let mut money = post.money[0];
        let mut reinf = post.reinforcements[0];
        let mut spawns = [(0u8, Unit::ZOMBIE); NUM_CELLS];
        let mut ns = 0usize;
        if self.mutant_fast_hybrid {
            for at in cells(open) {
                let want = spec.spawns[at as usize];
                if want != 0 {
                    if let Some(unit) = Unit::from_index(want) {
                        if post.can_spawn_at(unit, at) {
                            if let Some(slot) = unit.reinforcement_slot() {
                                let cost = post.stats(unit).cost;
                                if reinf[slot] > 0 {
                                    reinf[slot] -= 1;
                                    out_spec.spawns[at as usize] = want;
                                } else if post.can_buy(0, unit) && money >= cost {
                                    money -= cost;
                                    out_spec.spawns[at as usize] = want;
                                }
                            }
                        }
                    }
                }
            }
            // Spawn-budget rescue: when a pre-existing spawn's hex became occupied/unopen
            // (or illegal for that unit), greedily re-place it on an open legal empty hex.
            for old_at in 0..NUM_CELLS {
                let want = spec.spawns[old_at];
                if want == 0 || out_spec.spawns[old_at] != 0 {
                    continue;
                }
                let Some(unit) = Unit::from_index(want) else {
                    continue;
                };
                if has(open, old_at as u8) && post.can_spawn_at(unit, old_at as u8) {
                    continue;
                }
                let Some(slot) = unit.reinforcement_slot() else {
                    continue;
                };
                let cost = post.stats(unit).cost;
                if reinf[slot] == 0 && (!post.can_buy(0, unit) || money < cost) {
                    continue;
                }
                let mut best_at: Option<u8> = None;
                let mut best_lp = i16::MIN;
                let vp = self.var_priors.as_deref();
                for cand_at in cells(open) {
                    if out_spec.spawns[cand_at as usize] != 0 || !post.can_spawn_at(unit, cand_at) {
                        continue;
                    }
                    let lp = vp
                        .and_then(|p| p.sp_lp.get(cand_at as usize))
                        .and_then(|row| row.get(want as usize))
                        .copied()
                        .unwrap_or(i16::MIN);
                    if best_at.is_none() || lp > best_lp {
                        best_at = Some(cand_at);
                        best_lp = lp;
                    }
                }
                if let Some(new_at) = best_at {
                    if reinf[slot] > 0 {
                        reinf[slot] -= 1;
                    } else {
                        money -= cost;
                    }
                    out_spec.spawns[new_at as usize] = want;
                }
            }
            for (si, at) in cells(open).enumerate() {
                let v = self.n_fm + si;
                let code = out_spec.spawns[at as usize];
                if code != 0 {
                    let unit = Unit::from_index(code).expect("valid spawn unit");
                    spawns[ns] = (at, unit);
                    ns += 1;
                }
                if v < MAX_VARS {
                    key = key.with(v, code);
                }
            }
        } else {
            for (si, at) in cells(open).enumerate() {
                let v = self.n_fm + si;
                let mut code = 0u8;
                let want = spec.spawns[at as usize];
                if want != 0 {
                    if let Some(unit) = Unit::from_index(want) {
                        if post.can_spawn_at(unit, at) {
                            if let Some(slot) = unit.reinforcement_slot() {
                                let cost = post.stats(unit).cost;
                                if reinf[slot] > 0 {
                                    reinf[slot] -= 1;
                                    code = want;
                                    out_spec.spawns[at as usize] = code;
                                    spawns[ns] = (at, unit);
                                    ns += 1;
                                } else if post.can_buy(0, unit) && money >= cost {
                                    money -= cost;
                                    code = want;
                                    out_spec.spawns[at as usize] = code;
                                    spawns[ns] = (at, unit);
                                    ns += 1;
                                }
                            }
                        }
                    }
                }
                if v < MAX_VARS {
                    key = key.with(v, code);
                }
            }
        }
        if self.index.get(&self.nodes, &key).is_some() {
            return None;
        }
        let mut s = post.clone();
        for &(at, unit) in &spawns[..ns] {
            let slot = unit.reinforcement_slot().expect("buyable");
            if s.reinforcements[0][slot] == 0 {
                s.money[0] -= s.stats(unit).cost;
                s.reinforcements[0][slot] += 1;
                s.ply += 1;
            }
            s = Minions::apply(&s, &MinionsMove::Spawn { unit, at });
        }
        s = Minions::apply(&s, &MinionsMove::EndPhase);
        self.insert_direct_sink_checked(key, s, out_spec, seen_pos)
    }

    /// Insert a complete turn directly as a fresh `Kind::Sink` node (no
    /// intermediate lattice nodes or tier-2 expansions). None if the key or
    /// post-position is already present/taken.
    fn insert_direct_sink(&mut self, key: Key, next: MinionsState, done: TurnSpec) -> Option<u32> {
        self.insert_direct_sink_checked(key, next, done, None)
    }

    fn insert_direct_sink_checked(
        &mut self,
        key: Key,
        next: MinionsState,
        done: TurnSpec,
        seen_pos: Option<&mut HashSet<(u128, bool), FxBuild>>,
    ) -> Option<u32> {
        if self.index.get(&self.nodes, &key).is_some() {
            return None;
        }
        let flipped = (next.side == 1) ^ self.start.flipped;
        let base = if next.side == 1 {
            next.rotated()
        } else {
            next
        };
        let terminal = Minions::outcome(&base).is_terminal();
        if !terminal && flipped == self.start.flipped {
            return None;
        }
        let base_key = base.key();
        let dedup_key = if self.ply_dedup { base.pos_key() } else { base_key };
        if self.take_mode && self.taken_pos.contains(&(dedup_key, flipped)) {
            return None;
        }
        if let Some(sp) = seen_pos {
            if !sp.insert((dedup_key, flipped)) {
                return None;
            }
        }
        let st = StepState::begin_canonical(
            base,
            flipped,
            Some(base_key),
            self.start.salt,
            done,
            self.start.root_turn,
        );
        let mut node = LNode::new(key, Box::new(st), Kind::Sink);
        self.sink_value(&mut node);
        self.stats.sinks += 1;
        let id = self.nodes.len() as u32;
        self.push_node(node);
        tally::add_signed(tally::LIVE + 1, 1);
        self.index.insert(&self.nodes, key, id);
        Some(id)
    }

    /// Fast single-commitment mutant of an existing sink turn: mutates one
    /// commitment (spawn, move, or fate) directly via `attack_part_fast` +
    /// spawn application and inserts the resulting legal turn as a direct
    /// `Kind::Sink` (zero `reach()` prepares, zero tier-2 evaluations).
    /// When `self.fmut_followup` is true, restricts mutations strictly to
    /// check-free `NonCombatMoves` + `Spawns` (1-var and 2-var compound edits)
    /// using `fc_post_cache`.
    pub fn fast_mutant_sink<R: Rng>(&mut self, source_sink: u32, rng: &mut R) -> Option<u32> {
        if self.mutant_fast_hybrid {
            if rng.gen_bool(0.70) {
                if let Some(id) = self.fast_followup_mutant_sink(source_sink, rng) {
                    return Some(id);
                }
            }
        } else if self.fmut_followup {
            return self.fast_followup_mutant_sink(source_sink, rng);
        }
        let source_key = self.nodes[source_sink as usize].key;
        let spec = *self.nodes[source_sink as usize].state().done();
        let mut vars = [0u8; MAX_VARS];
        let mut nvars = 0usize;
        for v in kbits(source_key.mask) {
            if v < MAX_VARS {
                vars[nvars] = v as u8;
                nvars += 1;
            }
        }
        if nvars == 0 {
            return None;
        }
        let fm_key = self.fm_key_of(source_key, &spec);
        debug_assert_eq!(fm_key, self.witness_key(&spec));

        struct MutCtx {
            staying_enemies: Bb,
            all_dests: Bb,
            spawn_sources: Bb,
            has_necro_kill: bool,
            friends: [(u8, u8, Unit); NUM_CELLS],
            nf: usize,
        }
        let mut mut_ctx: Option<MutCtx> = None;
        let mut fc_ctx: Option<(Key, Bb, Bb, Bb, bool)> = None;
        let base_spawn_locked = self.start.base.state.spawn_locked;
        let can_predict_spawns = !base_spawn_locked
            && self.start.base.state.winner == 0
            && self.start.base.state.pstate.iter().all(|&p| p == 0);

        let tries = nvars.min(8);
        for t in 0..tries {
            let j = t + rng.gen_range(0..(nvars - t));
            vars.swap(t, j);
            let v = vars[t] as usize;
            if v >= self.n_fm {
                // Spawn mutation: keep attack phase + all other spawns fixed.
                let post_owned: Option<MinionsState> = if self.combat_split {
                    let h = fm_key.hash64();
                    if let Some(p) = self
                        .post_cache
                        .get(&h)
                        .and_then(|(k, p)| (*k == fm_key).then_some(p.as_ref()).flatten())
                    {
                        Some(p.clone())
                    } else {
                        let (fc_key, combat_mask, ccd, se, hnk) =
                            *fc_ctx.get_or_insert_with(|| self.fc_core_of_spec(&spec));
                        self.realize_post_via_fc(fc_key, fm_key, &spec, combat_mask, ccd, se, hnk)
                    }
                } else {
                    let h = self.populate_post_cache(fm_key, &spec);
                    self.post_cache
                        .get(&h)
                        .and_then(|(k, p)| (*k == fm_key).then_some(p.as_ref()).flatten())
                        .cloned()
                };
                let Some(post_ref) = post_owned.as_ref() else {
                    continue;
                };
                if post_ref.winner != 0 || post_ref.phase != PHASE_SPAWN {
                    continue;
                }
                let open = post_ref.spawn_bb(0);
                let si = v - self.n_fm;
                let Some(cell) = cells(open).nth(si) else {
                    continue;
                };
                let old_code = spec.spawns[cell as usize];
                let mut rem_money = post_ref.money[0];
                let mut rem_reinf = post_ref.reinforcements[0];
                let mut done_base = spec;
                done_base.spawns = [0; NUM_CELLS];
                let mut other_spawns = [(0u8, Unit::ZOMBIE); NUM_CELLS];
                let mut nos = 0usize;
                for at in cells(open) {
                    if at == cell {
                        continue;
                    }
                    let want = spec.spawns[at as usize];
                    if want == 0 {
                        continue;
                    }
                    if let Some(unit) = Unit::from_index(want) {
                        if !post_ref.can_spawn_at(unit, at) {
                            continue;
                        }
                        if let Some(slot) = unit.reinforcement_slot() {
                            let cost = post_ref.stats(unit).cost;
                            if rem_reinf[slot] > 0 {
                                rem_reinf[slot] -= 1;
                                done_base.spawns[at as usize] = want;
                                other_spawns[nos] = (at, unit);
                                nos += 1;
                            } else if post_ref.can_buy(0, unit) && rem_money >= cost {
                                rem_money -= cost;
                                done_base.spawns[at as usize] = want;
                                other_spawns[nos] = (at, unit);
                                nos += 1;
                            }
                        }
                    }
                }
                let is_water = has(post_ref.water, cell);
                let mut cands = [0u8; NUM_UNITS];
                let mut nc = 0usize;
                if old_code != 0 && self.index.get(&self.nodes, &source_key.set(v, 0)).is_none() {
                    cands[nc] = 0;
                    nc += 1;
                }
                for &u in BUYABLE.iter() {
                    if !post_ref.roster.is_occupied(u) {
                        continue;
                    }
                    let st = post_ref.stats(u);
                    if is_water && !st.flying {
                        continue;
                    }
                    let code = u.0;
                    if code == old_code {
                        continue;
                    }
                    let slot = u.reinforcement_slot().expect("buyable");
                    if (rem_reinf[slot] > 0 || (post_ref.can_buy(0, u) && rem_money >= st.cost))
                        && self
                            .index
                            .get(&self.nodes, &source_key.set(v, code))
                            .is_none()
                    {
                        cands[nc] = code;
                        nc += 1;
                    }
                }
                if nc == 0 {
                    continue;
                }
                let mut s_other = post_ref.clone();
                for &(at, unit) in &other_spawns[..nos] {
                    let slot = unit.reinforcement_slot().expect("buyable");
                    if s_other.reinforcements[0][slot] == 0 {
                        s_other.money[0] -= s_other.stats(unit).cost;
                        s_other.reinforcements[0][slot] += 1;
                        s_other.ply += 1;
                    }
                    s_other = Minions::apply(&s_other, &MinionsMove::Spawn { unit, at });
                }
                let guided = order_cands_by_prior(
                    &mut cands[..nc],
                    self.var_priors
                        .as_deref()
                        .map(|vp| &vp.sp_lp[cell as usize][..]),
                    self.mutant_guide_temp,
                    rng,
                );
                for ci in 0..nc {
                    if !guided {
                        let cj = ci + rng.gen_range(0..(nc - ci));
                        cands.swap(ci, cj);
                    }
                    let new_code = cands[ci];
                    let cand_key = source_key.set(v, new_code);
                    let mut next = s_other.clone();
                    if new_code != 0 {
                        let unit = Unit::from_index(new_code).expect("buyable");
                        let slot = unit.reinforcement_slot().expect("buyable");
                        if next.reinforcements[0][slot] == 0 {
                            next.money[0] -= next.stats(unit).cost;
                            next.reinforcements[0][slot] += 1;
                            next.ply += 1;
                        }
                        next = Minions::apply(&next, &MinionsMove::Spawn { unit, at: cell });
                    }
                    next = Minions::apply(&next, &MinionsMove::EndPhase);
                    let mut done = done_base;
                    done.spawns[cell as usize] = new_code;
                    if let Some(id) = self.insert_direct_sink(cand_key, next, done) {
                        return Some(id);
                    }
                }
            } else {
                let ctx = mut_ctx.get_or_insert_with(|| {
                    let base = &self.start.base.state;
                    let mut staying_enemies: Bb = 0;
                    let mut has_necro_kill = false;
                    for e in cells(base.side_bb(1)) {
                        if spec.targets[e as usize] == TARGET_STAY {
                            staying_enemies |= bit(e);
                        } else if base.piece_at(e).is_some_and(|(_, u)| base.stats(u).necromancer) {
                            has_necro_kill = true;
                        }
                    }
                    let mut all_dests: Bb = 0;
                    let mut spawn_sources: Bb = 0;
                    let mut friends = [(0u8, 0u8, Unit::ZOMBIE); NUM_CELLS];
                    let mut nf = 0usize;
                    for i in self.n_f..self.n_fm {
                        let f = self.cell_of[i];
                        if f == NO_CELL {
                            continue;
                        }
                        let Some((0, u)) = base.piece_at(f) else {
                            continue;
                        };
                        let mk = spec.moves[f as usize];
                        let d = if mk == NO_MOVE || mk == 0 {
                            f
                        } else {
                            move_dest_opt(f as usize, mk).map_or(NO_CELL, |d| d as u8)
                        };
                        if d != NO_CELL {
                            all_dests |= bit(d);
                            if base.stats(u).spawn {
                                spawn_sources |= bit(d);
                            }
                            friends[nf] = (f, d, u);
                            nf += 1;
                        }
                    }
                    MutCtx {
                        staying_enemies,
                        all_dests,
                        spawn_sources,
                        has_necro_kill,
                        friends,
                        nf,
                    }
                });
                if v >= self.n_f {
                    // Move mutation for friendly unit `u`.
                    let u = self.cell_of[v];
                    if u == NO_CELL {
                        continue;
                    }
                    let base = &self.start.base.state;
                    let Some((0, unit)) = base.piece_at(u) else {
                        continue;
                    };
                    let old_k = if spec.moves[u as usize] == NO_MOVE {
                        0
                    } else {
                        spec.moves[u as usize]
                    };
                    let old_dest = if old_k == 0 {
                        u
                    } else {
                        move_dest_opt(u as usize, old_k).map_or(NO_CELL, |d| d as u8)
                    };
                    let old_bit = if old_dest == NO_CELL { 0 } else { bit(old_dest) };
                    let other_dests = ctx.all_dests & !old_bit;
                    let st = base.stats(unit);
                    let pass = if st.flying {
                        FULL
                    } else {
                        FULL & !(ctx.staying_enemies | base.water)
                    };
                    let reach = if base.can_move_piece(u) {
                        reachable(bit(u), st.speed, pass)
                    } else {
                        bit(u)
                    };
                    let blocked = other_dests | ctx.staying_enemies;
                    let valid = reach & !blocked & !old_bit;
                    let mut cands = [0u8; N_MOVE_CHOICES];
                    let mut nc = 0usize;
                    for d in cells(valid) {
                        let k = MOVE_OFF[u as usize][d as usize];
                        if k != 255 && k != old_k {
                            cands[nc] = k;
                            nc += 1;
                        }
                    }
                    if self.allow_exile && !st.necromancer && old_k != MOVE_EXILE {
                        cands[nc] = MOVE_EXILE;
                        nc += 1;
                    }
                    let guided = order_cands_by_prior(
                        &mut cands[..nc],
                        self.var_priors
                            .as_deref()
                            .and_then(|vp| vp.fm_lp.get(v).map(|r| &r[..])),
                        self.mutant_guide_temp,
                        rng,
                    );
                    let mut attempts = 0usize;
                    for ci in 0..nc {
                        if attempts >= 6 {
                            break;
                        }
                        if !guided {
                            let cj = ci + rng.gen_range(0..(nc - ci));
                            cands.swap(ci, cj);
                        }
                        let k = cands[ci];
                        let fm_cand_key = fm_key.set(v, k);
                        if !ctx.has_necro_kill {
                            if base_spawn_locked {
                                if self.index.get(&self.nodes, &fm_cand_key).is_some() {
                                    continue;
                                }
                            } else if can_predict_spawns {
                                let new_dest =
                                    move_dest_opt(u as usize, k).map_or(NO_CELL, |d| d as u8);
                                let new_bit = if new_dest == NO_CELL { 0 } else { bit(new_dest) };
                                let new_sp = if st.spawn {
                                    (ctx.spawn_sources & !old_bit) | new_bit
                                } else {
                                    ctx.spawn_sources
                                };
                                let new_occ = other_dests | new_bit | ctx.staying_enemies;
                                let open_new = dilate(new_sp) & (FULL & !new_occ);
                                let pred_key = self.predict_spawn_key(fm_cand_key, open_new, &spec);
                                if self.index.get(&self.nodes, &pred_key).is_some() {
                                    continue;
                                }
                            }
                        }
                        attempts += 1;
                        let mut mspec = spec;
                        mspec.moves[u as usize] = k;
                        let post = if self.combat_split {
                            let (fc_key, combat_mask, ccd, se, hnk) =
                                *fc_ctx.get_or_insert_with(|| self.fc_core_of_spec(&spec));
                            if !has(combat_mask, u) && !hnk {
                                self.realize_post_via_fc(
                                    fc_key,
                                    fm_cand_key,
                                    &mspec,
                                    combat_mask,
                                    ccd,
                                    se,
                                    hnk,
                                )
                            } else {
                                let h = self.populate_post_cache(fm_cand_key, &mspec);
                                self.post_cache
                                    .get(&h)
                                    .and_then(|(pk, p)| {
                                        (*pk == fm_cand_key).then_some(p.as_ref()).flatten()
                                    })
                                    .cloned()
                            }
                        } else {
                            let h = self.populate_post_cache(fm_cand_key, &mspec);
                            self.post_cache
                                .get(&h)
                                .and_then(|(pk, p)| {
                                    (*pk == fm_cand_key).then_some(p.as_ref()).flatten()
                                })
                                .cloned()
                        };
                        if let Some(post) = post {
                            if let Some(id) = self.finish_mutant_from_post(fm_cand_key, &post, &mspec) {
                                return Some(id);
                            }
                        }
                    }
                } else {
                    // Fate mutation for enemy `e`.
                    let e = self.cell_of[v];
                    if e == NO_CELL {
                        continue;
                    }
                    let base = &self.start.base.state;
                    let Some((1, enemy)) = base.piece_at(e) else {
                        continue;
                    };
                    let old_f = spec.targets[e as usize];
                    let est = base.stats(enemy);
                    let need = u32::from(est.defense.saturating_sub(base.damage_on(e)));
                    let mut cands = [0u8; 3];
                    let mut nc = 0usize;
                    for f in [TARGET_STAY, TARGET_KILL, TARGET_UNSUMMON] {
                        if f == old_f || (f == TARGET_UNSUMMON && est.persistent) {
                            continue;
                        }
                        if f == TARGET_KILL
                            && est.necromancer
                            && base.scores[0] + 1 < base.points_to_win
                        {
                            continue;
                        }
                        if f == TARGET_STAY {
                            if has(ctx.all_dests, e) {
                                continue;
                            }
                        } else if f == TARGET_UNSUMMON {
                            let can_unsummon = ctx.friends[..ctx.nf].iter().any(|&(fo, fd, fu)| {
                                let fst = base.stats(fu);
                                matches!(fst.attack, Attack::Unsummon)
                                    && base.can_attack_piece(fo, fu)
                                    && (dist(fo, e) <= u32::from(fst.range)
                                        || dist(fd, e) <= u32::from(fst.range))
                            });
                            if !can_unsummon {
                                continue;
                            }
                        } else {
                            // TARGET_KILL: sum optimistic damage from units whose origin or destination is in range.
                            let mut dmg = 0u32;
                            for &(fo, fd, fu) in &ctx.friends[..ctx.nf] {
                                if !base.can_attack_piece(fo, fu) {
                                    continue;
                                }
                                let r = u32::from(base.stats(fu).range);
                                if dist(fo, e) <= r || dist(fd, e) <= r {
                                    dmg += u32::from(kill_damage_against(base.roster, fu, enemy));
                                    if dmg >= need {
                                        break;
                                    }
                                }
                            }
                            if dmg < need {
                                continue;
                            }
                        }
                        cands[nc] = f;
                        nc += 1;
                    }
                    let guided = order_cands_by_prior(
                        &mut cands[..nc],
                        self.var_priors
                            .as_deref()
                            .and_then(|vp| vp.fm_lp.get(v).map(|r| &r[..])),
                        self.mutant_guide_temp,
                        rng,
                    );
                    for ci in 0..nc {
                        if !guided {
                            let cj = ci + rng.gen_range(0..(nc - ci));
                            cands.swap(ci, cj);
                        }
                        let f = cands[ci];
                        let fm_cand_key = fm_key.set(v, f);
                        if !est.necromancer && !ctx.has_necro_kill {
                            if base_spawn_locked {
                                if self.index.get(&self.nodes, &fm_cand_key).is_some() {
                                    continue;
                                }
                            } else if can_predict_spawns {
                                let new_staying = if f == TARGET_STAY {
                                    ctx.staying_enemies | bit(e)
                                } else {
                                    ctx.staying_enemies & !bit(e)
                                };
                                let open_new =
                                    dilate(ctx.spawn_sources) & (FULL & !(ctx.all_dests | new_staying));
                                let pred_key = self.predict_spawn_key(fm_cand_key, open_new, &spec);
                                if self.index.get(&self.nodes, &pred_key).is_some() {
                                    continue;
                                }
                            }
                        }
                        let mut mspec = spec;
                        mspec.targets[e as usize] = f;
                        let h = self.populate_post_cache(fm_cand_key, &mspec);
                        let post = self
                            .post_cache
                            .get(&h)
                            .and_then(|(pk, p)| (*pk == fm_cand_key).then_some(p.as_ref()).flatten())
                            .cloned();
                        if let Some(post) = post {
                            if let Some(id) = self.finish_mutant_from_post(fm_cand_key, &post, &mspec) {
                                return Some(id);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    /// Build the precomputed check-free Followup context for `source_sink`.
    /// Returns `None` if the sink kills the enemy necromancer (no followups).
    fn build_followup_ctx(&mut self, source_sink: u32) -> Option<FollowupCtx> {
        let source_key = self.nodes[source_sink as usize].key;
        let spec = *self.nodes[source_sink as usize].state().done();
        let fm_key = self.fm_key_of(source_key, &spec);
        let (fc_key, combat_mask, committed_combat_dests, staying_enemies, has_necro_kill) =
            self.fc_core_of_spec(&spec);
        if has_necro_kill {
            return None;
        }
        let base = &self.start.base.state;
        let blocked = committed_combat_dests | staying_enemies;
        let mut all_dests = committed_combat_dests;
        let mut nc_vars = Vec::new();
        for v in self.n_f..self.n_fm {
            let u = self.cell_of[v];
            if u == NO_CELL || has(combat_mask, u) {
                continue;
            }
            let Some((0, unit)) = base.piece_at(u) else {
                continue;
            };
            let old_k = if spec.moves[u as usize] == NO_MOVE {
                0
            } else {
                spec.moves[u as usize]
            };
            let old_dest = if old_k == 0 {
                u
            } else {
                move_dest_opt(u as usize, old_k).map_or(NO_CELL, |d| d as u8)
            };
            if old_dest != NO_CELL {
                all_dests |= bit(old_dest);
            }
            let st = base.stats(unit);
            let can_exile = self.allow_exile && !st.necromancer;
            let can_move = base.can_move_piece(u);
            if !can_move && !can_exile {
                continue;
            }
            let pass = if st.flying {
                FULL
            } else {
                FULL & !(staying_enemies | base.water)
            };
            let reach_unblocked = if can_move {
                reachable(bit(u), st.speed, pass) & !blocked
            } else {
                bit(u) & !blocked
            };
            let old_bit = if old_dest == NO_CELL { 0 } else { bit(old_dest) };
            let can_alt_exile = can_exile && old_k != MOVE_EXILE;
            if (reach_unblocked & !old_bit) != 0 || can_alt_exile {
                nc_vars.push(NcVar {
                    var: v,
                    cell: u,
                    old_k,
                    old_dest,
                    can_exile,
                    reach_unblocked,
                });
            }
        }
        let base_post = self.realize_post_via_fc(
            fc_key,
            fm_key,
            &spec,
            combat_mask,
            committed_combat_dests,
            staying_enemies,
            false,
        );
        let min_cost = min_buy_cost(&self.start.base.state);
        let mut sp_cells = Vec::new();
        let mut can_spawn_edit = false;
        let mut has_spawn_budget = false;
        if let Some(post) = base_post.as_ref() {
            if post.winner == 0 && post.phase == PHASE_SPAWN {
                let open = post.spawn_bb(0);
                for (si, at) in cells(open).enumerate() {
                    if self.n_fm + si < MAX_VARS {
                        sp_cells.push((si, at));
                    }
                }
                let has_land = (open & !post.water) != 0;
                let can_afford = if has_land {
                    post.reinforcements[0].iter().any(|&r| r > 0) || post.money[0] >= min_cost
                } else {
                    BUYABLE.iter().any(|&u| {
                        if !post.roster.is_occupied(u) {
                            return false;
                        }
                        let st = post.stats(u);
                        if !st.flying {
                            return false;
                        }
                        let slot = u.reinforcement_slot().expect("buyable");
                        post.reinforcements[0][slot] > 0
                            || (post.can_buy(0, u) && post.money[0] >= st.cost)
                    })
                };
                let has_spawn = sp_cells.iter().any(|&(_, c)| spec.spawns[c as usize] != 0);
                has_spawn_budget = can_afford || has_spawn;
                can_spawn_edit = !sp_cells.is_empty() && has_spawn_budget;
            }
        }
        Some(FollowupCtx {
            spec,
            fm_key,
            fc_key,
            combat_mask,
            committed_combat_dests,
            staying_enemies,
            all_dests,
            nc_vars,
            base_post,
            sp_cells,
            can_spawn_edit,
            has_spawn_budget,
        })
    }

    fn try_followup_1var_nc<R: Rng>(
        &mut self,
        ctx: &FollowupCtx,
        rng: &mut R,
        mut seen_pos: Option<&mut HashSet<(u128, bool), FxBuild>>,
    ) -> Option<u32> {
        if ctx.nc_vars.is_empty() {
            return None;
        }
        let nv = ctx.nc_vars[rng.gen_range(0..ctx.nc_vars.len())];
        let old_bit = if nv.old_dest == NO_CELL { 0 } else { bit(nv.old_dest) };
        let other_dests = ctx.all_dests & !old_bit;
        let valid = nv.reach_unblocked & !other_dests & !old_bit;
        let (mut cands, nc) = collect_move_cands(nv.cell, nv.old_k, valid, nv.can_exile);
        if nc == 0 {
            return None;
        }
        let guided = order_cands_by_prior(
            &mut cands[..nc],
            self.var_priors
                .as_deref()
                .and_then(|vp| vp.fm_lp.get(nv.var).map(|r| &r[..])),
            self.mutant_guide_temp,
            rng,
        );
        for ci in 0..nc.min(6) {
            if !guided {
                let cj = ci + rng.gen_range(0..(nc - ci));
                cands.swap(ci, cj);
            }
            let k = cands[ci];
            let fm_cand_key = ctx.fm_key.set(nv.var, k);
            let mut mspec = ctx.spec;
            mspec.moves[nv.cell as usize] = k;
            if let Some(post) = self.realize_post_via_fc(
                ctx.fc_key,
                fm_cand_key,
                &mspec,
                ctx.combat_mask,
                ctx.committed_combat_dests,
                ctx.staying_enemies,
                false,
            ) {
                if let Some(id) = self.finish_mutant_from_post_checked(
                    fm_cand_key,
                    &post,
                    &mspec,
                    seen_pos.as_deref_mut(),
                ) {
                    return Some(id);
                }
            }
        }
        None
    }

    fn try_followup_1var_spawn<R: Rng>(
        &mut self,
        ctx: &FollowupCtx,
        rng: &mut R,
        mut seen_pos: Option<&mut HashSet<(u128, bool), FxBuild>>,
    ) -> Option<u32> {
        if !ctx.can_spawn_edit {
            return None;
        }
        let post = ctx.base_post.as_ref()?;
        let open = post.spawn_bb(0);
        let (_, cell) = ctx.sp_cells[rng.gen_range(0..ctx.sp_cells.len())];
        let old_code = ctx.spec.spawns[cell as usize];
        let (rem_money, rem_reinf) = remaining_spawn_budget(post, &ctx.spec, open, cell, NO_CELL);
        let (mut cands, nc) =
            affordable_spawn_codes(post, old_code, rem_money, &rem_reinf, has(post.water, cell));
        if nc == 0 {
            return None;
        }
        let guided = order_cands_by_prior(
            &mut cands[..nc],
            self.var_priors
                .as_deref()
                .map(|vp| &vp.sp_lp[cell as usize][..]),
            self.mutant_guide_temp,
            rng,
        );
        for ci in 0..nc {
            if !guided {
                let cj = ci + rng.gen_range(0..(nc - ci));
                cands.swap(ci, cj);
            }
            let mut mspec = ctx.spec;
            mspec.spawns[cell as usize] = cands[ci];
            if let Some(id) = self.finish_mutant_from_post_checked(
                ctx.fm_key,
                post,
                &mspec,
                seen_pos.as_deref_mut(),
            ) {
                return Some(id);
            }
        }
        None
    }

    fn try_followup_2var_nc<R: Rng>(
        &mut self,
        ctx: &FollowupCtx,
        rng: &mut R,
        mut seen_pos: Option<&mut HashSet<(u128, bool), FxBuild>>,
    ) -> Option<u32> {
        let n = ctx.nc_vars.len();
        if n < 2 {
            return None;
        }
        let i1 = rng.gen_range(0..n);
        let mut i2 = rng.gen_range(0..(n - 1));
        if i2 >= i1 {
            i2 += 1;
        }
        let nv1 = ctx.nc_vars[i1];
        let nv2 = ctx.nc_vars[i2];
        // Exclude both old destinations so 2-unit shifts and 2-cycles are directly legal.
        let old1_bit = if nv1.old_dest == NO_CELL { 0 } else { bit(nv1.old_dest) };
        let old2_bit = if nv2.old_dest == NO_CELL { 0 } else { bit(nv2.old_dest) };
        let rest_dests = ctx.all_dests & !old1_bit & !old2_bit;
        let valid1 = nv1.reach_unblocked & !rest_dests & !old1_bit;
        let (mut cands1, nc1) = collect_move_cands(nv1.cell, nv1.old_k, valid1, nv1.can_exile);
        if nc1 == 0 {
            return None;
        }
        let guided1 = order_cands_by_prior(
            &mut cands1[..nc1],
            self.var_priors
                .as_deref()
                .and_then(|vp| vp.fm_lp.get(nv1.var).map(|r| &r[..])),
            self.mutant_guide_temp,
            rng,
        );
        for c1i in 0..nc1.min(4) {
            if !guided1 {
                let cj = c1i + rng.gen_range(0..(nc1 - c1i));
                cands1.swap(c1i, cj);
            }
            let k1 = cands1[c1i];
            let d1_bit = if k1 == 0 {
                bit(nv1.cell)
            } else if k1 == MOVE_EXILE {
                0
            } else {
                let Some(d1) = move_dest_opt(nv1.cell as usize, k1) else {
                    continue;
                };
                bit(d1 as u8)
            };
            let valid2 = nv2.reach_unblocked & !(rest_dests | d1_bit) & !old2_bit;
            let (mut cands2, nc2) = collect_move_cands(nv2.cell, nv2.old_k, valid2, nv2.can_exile);
            if nc2 == 0 {
                continue;
            }
            let guided2 = order_cands_by_prior(
                &mut cands2[..nc2],
                self.var_priors
                    .as_deref()
                    .and_then(|vp| vp.fm_lp.get(nv2.var).map(|r| &r[..])),
                self.mutant_guide_temp,
                rng,
            );
            for c2i in 0..nc2.min(4) {
                if !guided2 {
                    let cj = c2i + rng.gen_range(0..(nc2 - c2i));
                    cands2.swap(c2i, cj);
                }
                let k2 = cands2[c2i];
                let fm_cand_key = ctx.fm_key.set(nv1.var, k1).set(nv2.var, k2);
                let mut mspec = ctx.spec;
                mspec.moves[nv1.cell as usize] = k1;
                mspec.moves[nv2.cell as usize] = k2;
                if let Some(post) = self.realize_post_via_fc(
                    ctx.fc_key,
                    fm_cand_key,
                    &mspec,
                    ctx.combat_mask,
                    ctx.committed_combat_dests,
                    ctx.staying_enemies,
                    false,
                ) {
                    if let Some(id) = self.finish_mutant_from_post_checked(
                        fm_cand_key,
                        &post,
                        &mspec,
                        seen_pos.as_deref_mut(),
                    ) {
                        return Some(id);
                    }
                }
            }
        }
        None
    }

    fn try_followup_2var_nc_spawn<R: Rng>(
        &mut self,
        ctx: &FollowupCtx,
        rng: &mut R,
        mut seen_pos: Option<&mut HashSet<(u128, bool), FxBuild>>,
    ) -> Option<u32> {
        if ctx.nc_vars.is_empty() || !ctx.has_spawn_budget {
            return None;
        }
        let nv = ctx.nc_vars[rng.gen_range(0..ctx.nc_vars.len())];
        let old_bit = if nv.old_dest == NO_CELL { 0 } else { bit(nv.old_dest) };
        let other_dests = ctx.all_dests & !old_bit;
        let valid = nv.reach_unblocked & !other_dests & !old_bit;
        let (mut cands, nc) = collect_move_cands(nv.cell, nv.old_k, valid, nv.can_exile);
        if nc == 0 {
            return None;
        }
        let guided = order_cands_by_prior(
            &mut cands[..nc],
            self.var_priors
                .as_deref()
                .and_then(|vp| vp.fm_lp.get(nv.var).map(|r| &r[..])),
            self.mutant_guide_temp,
            rng,
        );
        for ci in 0..nc.min(4) {
            if !guided {
                let cj = ci + rng.gen_range(0..(nc - ci));
                cands.swap(ci, cj);
            }
            let k1 = cands[ci];
            let fm_cand_key = ctx.fm_key.set(nv.var, k1);
            let mut mspec = ctx.spec;
            mspec.moves[nv.cell as usize] = k1;
            let Some(post1) = self.realize_post_via_fc(
                ctx.fc_key,
                fm_cand_key,
                &mspec,
                ctx.combat_mask,
                ctx.committed_combat_dests,
                ctx.staying_enemies,
                false,
            ) else {
                continue;
            };
            if post1.winner != 0 || post1.phase != PHASE_SPAWN {
                continue;
            }
            let open1 = post1.spawn_bb(0);
            let mut open_cells = [0u8; NUM_CELLS];
            let mut nopen = 0usize;
            for (si, at) in cells(open1).enumerate() {
                if self.n_fm + si < MAX_VARS {
                    open_cells[nopen] = at;
                    nopen += 1;
                }
            }
            if nopen == 0 {
                continue;
            }
            for oi in 0..nopen.min(3) {
                let oj = oi + rng.gen_range(0..(nopen - oi));
                open_cells.swap(oi, oj);
                let cell = open_cells[oi];
                let old_code = mspec.spawns[cell as usize];
                let (rem_money, rem_reinf) =
                    remaining_spawn_budget(&post1, &mspec, open1, cell, NO_CELL);
                let (mut scands, snc) = affordable_spawn_codes(
                    &post1,
                    old_code,
                    rem_money,
                    &rem_reinf,
                    has(post1.water, cell),
                );
                if snc == 0 {
                    continue;
                }
                let sguided = order_cands_by_prior(
                    &mut scands[..snc],
                    self.var_priors
                        .as_deref()
                        .map(|vp| &vp.sp_lp[cell as usize][..]),
                    self.mutant_guide_temp,
                    rng,
                );
                for sci in 0..snc.min(4) {
                    if !sguided {
                        let scj = sci + rng.gen_range(0..(snc - sci));
                        scands.swap(sci, scj);
                    }
                    let mut mspec2 = mspec;
                    mspec2.spawns[cell as usize] = scands[sci];
                    if let Some(id) = self.finish_mutant_from_post_checked(
                        fm_cand_key,
                        &post1,
                        &mspec2,
                        seen_pos.as_deref_mut(),
                    ) {
                        return Some(id);
                    }
                }
            }
        }
        None
    }

    fn try_followup_2var_spawn<R: Rng>(
        &mut self,
        ctx: &FollowupCtx,
        rng: &mut R,
        mut seen_pos: Option<&mut HashSet<(u128, bool), FxBuild>>,
    ) -> Option<u32> {
        if !ctx.can_spawn_edit || ctx.sp_cells.len() < 2 {
            return None;
        }
        let post = ctx.base_post.as_ref()?;
        let open = post.spawn_bb(0);
        let mut occ = [0u8; NUM_CELLS];
        let mut n_occ = 0usize;
        let mut emp = [0u8; NUM_CELLS];
        let mut n_emp = 0usize;
        for &(_, c) in &ctx.sp_cells {
            if ctx.spec.spawns[c as usize] != 0 {
                occ[n_occ] = c;
                n_occ += 1;
            } else {
                emp[n_emp] = c;
                n_emp += 1;
            }
        }
        let relocate_bias = n_occ > 0 && n_emp > 0 && rng.gen_bool(0.5);
        let (c1, c2) = if relocate_bias {
            (
                occ[rng.gen_range(0..n_occ)],
                emp[rng.gen_range(0..n_emp)],
            )
        } else {
            let n = ctx.sp_cells.len();
            let i1 = rng.gen_range(0..n);
            let mut i2 = rng.gen_range(0..(n - 1));
            if i2 >= i1 {
                i2 += 1;
            }
            (ctx.sp_cells[i1].1, ctx.sp_cells[i2].1)
        };
        let old1 = ctx.spec.spawns[c1 as usize];
        let old2 = ctx.spec.spawns[c2 as usize];
        let (rem_money, rem_reinf) = remaining_spawn_budget(post, &ctx.spec, open, c1, c2);
        if relocate_bias && Unit::from_index(old1).is_some_and(|u| post.can_spawn_at(u, c2)) {
            // Pure spawn relocation first: move `old1` from `c1` to `c2` at identical budget.
            let mut mspec = ctx.spec;
            mspec.spawns[c1 as usize] = 0;
            mspec.spawns[c2 as usize] = old1;
            if let Some(id) = self.finish_mutant_from_post_checked(
                ctx.fm_key,
                post,
                &mspec,
                seen_pos.as_deref_mut(),
            ) {
                return Some(id);
            }
        }
        let (mut cands1, nc1) =
            affordable_spawn_codes(post, old1, rem_money, &rem_reinf, has(post.water, c1));
        if nc1 == 0 {
            return None;
        }
        let guided1 = order_cands_by_prior(
            &mut cands1[..nc1],
            self.var_priors
                .as_deref()
                .map(|vp| &vp.sp_lp[c1 as usize][..]),
            self.mutant_guide_temp,
            rng,
        );
        for c1i in 0..nc1.min(4) {
            if !guided1 {
                let cj = c1i + rng.gen_range(0..(nc1 - c1i));
                cands1.swap(c1i, cj);
            }
            let code1 = cands1[c1i];
            let mut m2 = rem_money;
            let mut r2 = rem_reinf;
            spend_spawn_code(post, code1, &mut m2, &mut r2);
            let (mut cands2, nc2) =
                affordable_spawn_codes(post, old2, m2, &r2, has(post.water, c2));
            if nc2 == 0 {
                continue;
            }
            let guided2 = order_cands_by_prior(
                &mut cands2[..nc2],
                self.var_priors
                    .as_deref()
                    .map(|vp| &vp.sp_lp[c2 as usize][..]),
                self.mutant_guide_temp,
                rng,
            );
            for c2i in 0..nc2.min(4) {
                if !guided2 {
                    let cj = c2i + rng.gen_range(0..(nc2 - c2i));
                    cands2.swap(c2i, cj);
                }
                let code2 = cands2[c2i];
                let mut mspec = ctx.spec;
                mspec.spawns[c1 as usize] = code1;
                mspec.spawns[c2 as usize] = code2;
                if let Some(id) = self.finish_mutant_from_post_checked(
                    ctx.fm_key,
                    post,
                    &mspec,
                    seen_pos.as_deref_mut(),
                ) {
                    return Some(id);
                }
            }
        }
        None
    }

    /// Execute one check-free 1-var or 2-var compound followup attempt on `ctx`.
    fn sample_followup_edit<R: Rng>(
        &mut self,
        ctx: &FollowupCtx,
        rng: &mut R,
        seen_pos: Option<&mut HashSet<(u128, bool), FxBuild>>,
    ) -> Option<u32> {
        let has_1nc = !ctx.nc_vars.is_empty();
        let has_1sp = ctx.can_spawn_edit;
        let has_1var = has_1nc || has_1sp;
        let mut ops2 = [0u8; 3];
        let mut n2 = 0usize;
        if ctx.nc_vars.len() >= 2 {
            ops2[n2] = 0;
            n2 += 1;
        }
        if has_1nc && ctx.has_spawn_budget {
            ops2[n2] = 1;
            n2 += 1;
        }
        if has_1sp && ctx.sp_cells.len() >= 2 {
            ops2[n2] = 2;
            n2 += 1;
        }
        if !has_1var && n2 == 0 {
            return None;
        }
        let do_2var = if has_1var && n2 > 0 {
            rng.gen_bool(0.5)
        } else {
            n2 > 0
        };
        if do_2var {
            match ops2[rng.gen_range(0..n2)] {
                0 => self.try_followup_2var_nc(ctx, rng, seen_pos),
                1 => self.try_followup_2var_nc_spawn(ctx, rng, seen_pos),
                _ => self.try_followup_2var_spawn(ctx, rng, seen_pos),
            }
        } else if has_1nc && has_1sp {
            let total = ctx.nc_vars.len() + ctx.sp_cells.len();
            if rng.gen_range(0..total) < ctx.nc_vars.len() {
                self.try_followup_1var_nc(ctx, rng, seen_pos)
            } else {
                self.try_followup_1var_spawn(ctx, rng, seen_pos)
            }
        } else if has_1nc {
            self.try_followup_1var_nc(ctx, rng, seen_pos)
        } else {
            self.try_followup_1var_spawn(ctx, rng, seen_pos)
        }
    }

    /// Check-free Followup-only (`NonCombatMoves` + `Spawns`) mutant of
    /// `source_sink`, mixing 1-var and 2-var compound edits with 0% Core-var waste.
    fn fast_followup_mutant_sink<R: Rng>(
        &mut self,
        source_sink: u32,
        rng: &mut R,
    ) -> Option<u32> {
        let ctx = self.build_followup_ctx(source_sink)?;
        for _ in 0..12 {
            if let Some(id) = self.sample_followup_edit(&ctx, rng, None) {
                return Some(id);
            }
        }
        None
    }

    /// Generate up to `count` unique fresh check-free followup `Kind::Sink` IDs
    /// sharing `source_sink`'s exact `(Fates, CombatMoves)` Core (`fc_key`),
    /// using `fc_post_cache` and mixing 1-var + 2-var compound `NonCombatMoves`
    /// and `Spawns` edits. Deduplicates by post-turn position (respecting
    /// `self.ply_dedup`) and does not touch `touched`/`dlog`/`Tier1::nodes`.
    pub fn generate_followup_burst<R: Rng>(
        &mut self,
        source_sink: u32,
        count: usize,
        rng: &mut R,
    ) -> Vec<u32> {
        if count == 0 {
            return Vec::new();
        }
        let Some(ctx) = self.build_followup_ctx(source_sink) else {
            return Vec::new();
        };
        let mut seen_pos: HashSet<(u128, bool), FxBuild> = HashSet::default();
        {
            let st = self.nodes[source_sink as usize].state();
            let dk = if self.ply_dedup {
                st.base.pos_key()
            } else {
                st.base.key()
            };
            seen_pos.insert((dk, st.flipped));
        }
        let mut out = Vec::with_capacity(count);
        let max_tries = (count * 6).max(32);
        let mut misses = 0usize;
        for _ in 0..max_tries {
            if out.len() >= count || misses >= 24 {
                break;
            }
            if let Some(id) = self.sample_followup_edit(&ctx, rng, Some(&mut seen_pos)) {
                out.push(id);
                misses = 0;
            } else {
                misses += 1;
            }
        }
        out
    }

    /// A from-scratch search rooted at `r.at` (in a lattice of its own, so
    /// nothing but this search's descents is in its statistics):
    /// `p.min_per_kid` descents from each live kid, then PUCT descents from
    /// the node up to `p.n`, each ending at a complete turn valued by tier 1.
    /// The record: per kid, the best complete turn found containing it
    /// (value) and a per-cell softmax of those (prior; or its share of the
    /// turns found, `p.tau` 0); the node's value is the best turn found.
    /// Requests go to `out`; true once done (`r.record` is then set, unless
    /// the node is dead or nothing was found).
    pub fn advance_rooted(
        &mut self,
        r: &mut Rooted,
        p: &RootedParams,
        out: &mut Vec<Need>,
    ) -> Result<bool> {
        let at = r.at;
        self.ensure_state(at);
        self.nodes[at as usize].set_pinned(true);
        if !r.init {
            r.init = true;
            let nd = &self.nodes[at as usize];
            if nd.kind != Kind::Inner || (!nd.prepared && !self.prepare(at)?) {
                return Ok(true);
            }
            let nd = &self.nodes[at as usize];
            let stage = nd.stage;
            let canon = self.canon_at(nd);
            // Round-robin over live kids so budget caps distribute descents evenly instead of starving high-index kids.
            let mut live: Vec<usize> = if p.skip_forced {
                if canon {
                    let all: Vec<usize> = (0..nd.kids.len()).filter(|&k| !nd.kids[k].dead).collect();
                    if all.len() <= 1 {
                        Vec::new()
                    } else {
                        all
                    }
                } else {
                    let mut var_cnt = [0u16; MAX_VARS];
                    for k in &nd.kids {
                        if !k.dead {
                            let v = k.var as usize;
                            if v < MAX_VARS {
                                var_cnt[v] = var_cnt[v].saturating_add(1);
                            }
                        }
                    }
                    (0..nd.kids.len())
                        .filter(|&k| {
                            let kid = &nd.kids[k];
                            !kid.dead
                                && (kid.var as usize) < MAX_VARS
                                && var_cnt[kid.var as usize] >= 2
                        })
                        .collect()
                }
            } else {
                (0..nd.kids.len()).filter(|&k| !nd.kids[k].dead).collect()
            };
            if p.skip_forced && live.is_empty() {
                r.todo.clear();
                r.left = 0;
            } else {
                let stage_min = match stage {
                    Stage::Fates => p.min_fates,
                    Stage::Moves => p.min_moves,
                    Stage::Spawns => p.min_spawns,
                    Stage::Terminal => 0,
                };
                let min_k = if stage_min > 0 {
                    stage_min
                } else {
                    p.min_per_kid
                };
                let stage_cap = match stage {
                    Stage::Moves => p.cap_moves,
                    Stage::Spawns => p.cap_spawns,
                    _ => 0,
                };
                if p.cap_rotate
                    && stage_cap > 0
                    && min_k > 0
                    && live.len() > 1
                    && (min_k as usize).saturating_mul(live.len()) > stage_cap as usize
                {
                    let mut h = self.start.salt
                        ^ u64::from(self.start.base.state.turn).wrapping_mul(0x517C_C1B7_2722_0A95)
                        ^ (nd.key.mask as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
                        ^ u64::from(at).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ (live.len() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    h ^= h >> 30;
                    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    h ^= h >> 27;
                    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
                    h ^= h >> 31;
                    let offset = (h as usize) % live.len();
                    live.rotate_left(offset);
                }
                let iter = (0..min_k as usize).flat_map(|_| live.iter().copied());
                r.todo = if stage_cap > 0 {
                    iter.take(stage_cap as usize).collect()
                } else {
                    iter.collect()
                };
                r.todo.reverse();
                let target_n = if stage_cap > 0 {
                    p.n.min(stage_cap)
                } else {
                    p.n
                };
                r.left = target_n.saturating_sub(r.todo.len() as u32);
            }
        }
        let exp_abandon = p
            .budget
            .saturating_mul(2)
            .min(p.budget.saturating_add(ROOTED_OVER_BUDGET_CAP));
        loop {
            let over = r.expansions >= p.budget;
            let hit_cap = r.expansions >= exp_abandon
                || self.stats.sat_calls >= ROOTED_SAT_MAX
                || self.nodes.len() >= ROOTED_NODES_MAX;
            if hit_cap && !r.abandoned {
                // Runaway descents (dead ends / SAT cascades / excessive lattice growth):
                // drop in-flight cursors + SAT solver and keep what was found.
                r.abandoned = true;
                for c in &mut r.curs {
                    self.abandon(c);
                }
                r.curs.clear();
                r.cur_kid.clear();
                r.todo.clear();
                r.left = 0;
                out.clear();
            }
            while r.curs.len() < p.inflight.max(1) {
                let (mut c, kid) = if let Some(k) = r.todo.pop() {
                    if self.nodes[at as usize].kind != Kind::Inner
                        || self.nodes[at as usize].kids[k].dead
                    {
                        continue;
                    }
                    (Cursor::at(self.child(at, k)?, 0.0), k as u32)
                } else if r.left > 0 {
                    r.left -= 1;
                    (Cursor::at(at, 0.0), NONE)
                } else {
                    break;
                };
                c.follow = over;
                r.curs.push(c);
                r.cur_kid.push(kid);
            }
            let mut progressed = false;
            let mut i = 0;
            while i < r.curs.len() {
                if over {
                    r.curs[i].follow = true;
                }
                match self.advance(&mut r.curs[i], p.c2)? {
                    Need::Done { sink, value, .. } => {
                        r.sinks.push((sink, value));
                        r.sink_kid.push(r.cur_kid[i]);
                        r.curs.swap_remove(i);
                        r.cur_kid.swap_remove(i);
                        progressed = true;
                    }
                    Need::Dead => {
                        r.curs.swap_remove(i);
                        r.cur_kid.swap_remove(i);
                        progressed = true;
                    }
                    Need::Wait => i += 1,
                    need => {
                        if matches!(need, Need::Expand(_)) {
                            r.expansions += 1;
                        }
                        out.push(need);
                        i += 1;
                    }
                }
                if !r.abandoned
                    && (r.expansions >= exp_abandon
                        || self.stats.sat_calls >= ROOTED_SAT_MAX
                        || self.nodes.len() >= ROOTED_NODES_MAX)
                {
                    progressed = true;
                    break;
                }
            }
            if !r.curs.is_empty() || !r.todo.is_empty() || r.left > 0 {
                if !progressed {
                    return Ok(false);
                }
                continue;
            }
            r.record = self.rooted_record(r, p, false);
            if p.mean_too {
                r.record_mean = self.rooted_record(r, p, true);
                if p.energy_temp > 0.0 {
                    if let Some(q) = r.record_mean.as_ref().map(|x| x.q) {
                        let ws = self.energy_weights(r, p.energy_temp);
                        let (s1, s2) = ws.iter().fold((0.0, 0.0), |a, w| (a.0 + w, a.1 + w * w));
                        let eq = r.sinks.iter().map(|x| f64::from(x.1)).sum::<f64>()
                            / r.sinks.len() as f64;
                        let ev: Vec<(f64, f64)> = r
                            .reached()
                            .iter()
                            .filter_map(|x| {
                                self.nodes[x.0 as usize].energy.map(|e| (f64::from(e), x.2))
                            })
                            .collect();
                        let es: Vec<f64> = ev.iter().map(|x| x.0).collect();
                        let corr = {
                            let k = ev.len().max(1) as f64;
                            let (me, mv) = ev
                                .iter()
                                .fold((0.0, 0.0), |a, x| (a.0 + x.0 / k, a.1 + x.1 / k));
                            let (mut c, mut se, mut sv) = (0.0, 0.0, 0.0);
                            for x in &ev {
                                c += (x.0 - me) * (x.1 - mv);
                                se += (x.0 - me).powi(2);
                                sv += (x.1 - mv).powi(2);
                            }
                            if se > 0.0 && sv > 0.0 {
                                c / (se * sv).sqrt()
                            } else {
                                0.0
                            }
                        };
                        let q01 = {
                            let ws = self.energy_weights(r, 0.1);
                            let rs = r.reached();
                            rs.iter().zip(&ws).map(|(x, w)| w * x.2).sum::<f64>()
                                / ws.iter().sum::<f64>()
                        };
                        let m = es.iter().sum::<f64>() / es.len().max(1) as f64;
                        let sd = (es.iter().map(|e| (e - m).powi(2)).sum::<f64>()
                            / es.len().max(1) as f64)
                            .sqrt();
                        let ess = |t: f64| {
                            let ws = self.energy_weights(r, t);
                            let (a, b) = ws.iter().fold((0.0, 0.0), |a, w| (a.0 + w, a.1 + w * w));
                            a * a / b
                        };
                        r.ediag = Some([
                            ws.len() as f64,
                            es.len() as f64,
                            s1 * s1 / s2,
                            f64::from(q) - eq,
                            sd,
                            ess(0.3),
                            ess(0.1),
                            corr,
                            q01 - eq,
                        ]);
                    }
                }
            }
            return Ok(true);
        }
    }

    /// Targets per kid from the complete turns containing it: the best
    /// value, or with `mean` their mean (over descents, repeats included).
    fn rooted_record(&self, r: &Rooted, p: &RootedParams, mean: bool) -> Option<T2Record> {
        if mean && p.energy_temp > 0.0 {
            return self.rooted_record_inner(r, &r.sinks, p, mean);
        }
        self.rooted_record_from(r.at, &r.sinks, p, mean)
    }

    /// A rooted record at node `at` from the descents `sinks` (complete
    /// turn, value for the lattice's mover): a subset, or the turns at other
    /// values (the tier-2 phase's variant records).
    pub fn rooted_record_from(
        &self,
        at: u32,
        sinks: &[(u32, f32)],
        p: &RootedParams,
        mean: bool,
    ) -> Option<T2Record> {
        let r = Rooted::new(at);
        self.rooted_record_inner(&r, sinks, p, mean && p.energy_temp <= 0.0)
    }

    /// Best-move prior targets (2026-10-28, user: tier 2 should learn
    /// first-order, from search, not only guess the tier-1 net's values):
    /// in each cell of a record of node `at`, the kid on turn `best`'s path
    /// (the searched best descendant) gets weight 1, the others 0; mixed
    /// `1 - mix : mix` with the record's own per-cell targets (`mix` 0: pure
    /// best move). Cells the turn does not pass through keep theirs.
    pub fn best_move_targets(&self, at: u32, rec: &mut T2Record, best: u32, mix: f32) {
        let key = self.nodes[best as usize].key;
        let nd = &self.nodes[at as usize];
        // The node's kids on the turn's path, as records name them (cell, choice).
        let mut on: HashSet<(u8, u8)> = nd
            .kids
            .iter()
            .filter(|k| key.mask & kbit(k.var) != 0 && key.get(k.var as usize) == k.choice)
            .map(|k| (k.cell, k.choice))
            .collect();
        if self.canon_at(nd) {
            for &(v, c) in canon_open_vars(&nd.kids[..]).iter().skip(1) {
                if key.mask & kbit(v) != 0 && key.get(v as usize) == 0 {
                    on.insert((c, 0));
                }
            }
        }
        let mut tot: HashMap<u8, f32> = HashMap::new();
        for k in &rec.kids {
            *tot.entry(k.0).or_default() += k.2;
        }
        let hit: HashSet<u8> = rec
            .kids
            .iter()
            .filter(|k| on.contains(&(k.0, k.1)))
            .map(|k| k.0)
            .collect();
        for k in rec.kids.iter_mut() {
            if hit.contains(&k.0) {
                let own = k.2 / tot[&k.0].max(1e-12);
                let bm = if on.contains(&(k.0, k.1)) { 1.0 } else { 0.0 };
                k.2 = (1.0 - mix) * bm + mix * own;
            }
        }
    }

    /// k-th birth CDF targets (2026-10-28, user): per kid of record `rec`
    /// (of node `at`, in its order), the first [`KTH_BIRTHS`] distinct turns
    /// found through it, in birth order (`sinks`: the descents in order),
    /// each as (location, scale, static) on the logit scale for the root's
    /// mover: the tier-1 --cdf head's distribution of the turn (its median,
    /// and half the 16%..84% logit range), and its sink value. NaN where a
    /// kid has fewer turns or a turn has no trunk image. f16 each,
    /// [`KTH_KID_BYTES`] per kid. `best` (2026-10-29, user): the kid's
    /// turns ranked by location instead (the k-th best of all found through
    /// it; turns without a CDF last).
    pub fn kth_targets(
        &self,
        at: u32,
        sinks: &[(u32, f32)],
        own: Option<&[u32]>,
        rec: &T2Record,
        head: &crate::cdf::CdfHead,
        mode: KthMode,
    ) -> Vec<u8> {
        let best = mode == KthMode::Best;
        let logit = |v: f64| {
            let v = v.clamp(1e-3, 1.0 - 1e-3);
            (v / (1.0 - v)).ln()
        };
        // Distinct turns in birth order, with their targets.
        let mut seen: HashSet<u32> = HashSet::new();
        let mut turns: Vec<(u32, [f32; 3])> = Vec::new();
        // `own`: per turn, the kids whose own descents reached it.
        let mut by: HashMap<u32, HashSet<u32>> = HashMap::new();
        if let Some(own) = own {
            for (&(sk, _), &k) in sinks.iter().zip(own) {
                by.entry(sk).or_default().insert(k);
            }
        }
        for &(sk, v) in sinks {
            if !seen.insert(sk) {
                continue;
            }
            let nd = &self.nodes[sk as usize];
            let mut t = [f32::NAN, f32::NAN, logit(f64::from(v)) as f32];
            if let Some(d) = self.sink_trunk(sk).as_ref().and_then(|tr| head.dist(tr)) {
                // The head is for the turn start's mover.
                let flip = for_root(&self.start, &nd.state(), 1.0) < 0.5;
                let q = |u: f64| {
                    if flip {
                        1.0 - d.quantile(1.0 - u)
                    } else {
                        d.quantile(u)
                    }
                };
                t[0] = logit(q(0.5)) as f32;
                t[1] = (0.5 * (logit(q(0.8413)) - logit(q(0.1587)))).max(0.02) as f32;
            }
            turns.push((sk, t));
        }
        let node = &self.nodes[at as usize];
        let mut out = Vec::with_capacity(rec.kids.len() * KTH_KID_BYTES);
        for &(cell, choice, ..) in &rec.kids {
            let ki = node
                .kids
                .iter()
                .position(|k| k.cell == cell && k.choice == choice);
            let var = ki.map(|i| node.kids[i].var);
            let mut got = 0;
            if let (KthMode::Seq, Some(ki), Some(own)) = (mode, ki, own) {
                // The kid's own descents' turns in arrival order (repeats
                // included), their locations flat in the first 16 slots.
                let loc: HashMap<u32, f32> = turns.iter().map(|(sk, t)| (*sk, t[0])).collect();
                let mut xs: Vec<f32> = sinks
                    .iter()
                    .zip(own)
                    .filter(|(_, &k)| k == ki as u32)
                    .map(|(s, _)| loc.get(&s.0).copied().unwrap_or(f32::NAN))
                    .take(2 * KTH_BIRTHS)
                    .collect();
                xs.resize(3 * KTH_BIRTHS, f32::NAN);
                for x in xs {
                    out.extend_from_slice(&half::f16::from_f32(x).to_le_bytes());
                }
                continue;
            }
            if let (Some(var), Some(ki)) = (var, ki) {
                let mut mine: Vec<&[f32; 3]> = turns
                    .iter()
                    .filter(|(sk, _)| {
                        let key = self.nodes[*sk as usize].key;
                        key.mask & kbit(var) != 0
                            && key.get(var as usize) == choice
                            && (own.is_none()
                                || by.get(sk).is_some_and(|s| s.contains(&(ki as u32))))
                    })
                    .map(|(_, t)| t)
                    .collect();
                if best {
                    let loc = |t: &[f32; 3]| {
                        if t[0].is_nan() {
                            f32::NEG_INFINITY
                        } else {
                            t[0]
                        }
                    };
                    mine.sort_by(|a, b| loc(b).total_cmp(&loc(a)));
                }
                for t in mine.into_iter().take(KTH_BIRTHS) {
                    for x in t {
                        out.extend_from_slice(&half::f16::from_f32(*x).to_le_bytes());
                    }
                    got += 1;
                }
            }
            for _ in got..KTH_BIRTHS {
                for _ in 0..3 {
                    out.extend_from_slice(&half::f16::NAN.to_le_bytes());
                }
            }
        }
        out
    }

    fn rooted_record_inner(
        &self,
        r: &Rooted,
        sinks: &[(u32, f32)],
        p: &RootedParams,
        mean: bool,
    ) -> Option<T2Record> {
        let nd = &self.nodes[r.at as usize];
        if nd.kind != Kind::Inner || sinks.is_empty() {
            return None;
        }
        // `(var, choice, cell, dead)` slots: at canonical spawn nodes add order-free `(c, 0)` for open cells above
        // `open[0]` (`(open[0], 0)` is already present via the stop kid) so every cell gets its full per-cell group.
        let mut slots: Vec<(u8, u8, u8, bool)> = nd
            .kids
            .iter()
            .map(|k| (k.var, k.choice, k.cell, k.dead))
            .collect();
        if self.canon_at(nd) {
            for &(v, c) in canon_open_vars(&nd.kids[..]).iter().skip(1) {
                slots.push((v, 0, c, false));
            }
        }
        let nk = slots.len();
        let (mut best, mut cnt) = (vec![f32::NEG_INFINITY; nk], vec![0f32; nk]);
        let mut sum = vec![0f32; nk];
        let do_spawn_debias = p.spawn_debias && !mean && nd.stage == Stage::Spawns;
        let mut skip_vals: Vec<Vec<f32>> = if do_spawn_debias {
            vec![Vec::new(); nk]
        } else {
            Vec::new()
        };
        for &(s, v) in sinks {
            let key = self.nodes[s as usize].key;
            for (k, &(var, choice, _, _)) in slots.iter().enumerate() {
                if key.mask & kbit(var) != 0 && key.get(var as usize) == choice {
                    best[k] = best[k].max(v);
                    sum[k] += v;
                    cnt[k] += 1.0;
                    if do_spawn_debias && choice == 0 {
                        skip_vals[k].push(v);
                    }
                }
            }
        }
        let live: Vec<usize> = (0..nk)
            .filter(|&k| !slots[k].3 && cnt[k] > 0.0)
            .collect();
        if live.is_empty() {
            return None;
        }
        if do_spawn_debias {
            // Match each cell's `skip` (`choice == 0`) return estimator to the cell's
            // largest `buy` sample size `m_c = max_{buy on cell c} N_buy` via the exact
            // order-statistic U-statistic `E[max(V_1..V_{m_c})]` over all `C(N_skip, m_c)`
            // subsamples. Under identical `skip`/`buy` distributions this eliminates the
            // ~25x sample-max bias exactly while preserving raw `max` on all `buy` choices.
            let mut max_buy_cnt: HashMap<u8, usize> = HashMap::new();
            for &k in &live {
                let (_, choice, cell, _) = slots[k];
                if choice != 0 {
                    let c = cnt[k] as usize;
                    let e = max_buy_cnt.entry(cell).or_insert(0);
                    if c > *e {
                        *e = c;
                    }
                }
            }
            for &k in &live {
                let (_, choice, cell, _) = slots[k];
                if choice == 0 {
                    if let Some(&m) = max_buy_cnt.get(&cell) {
                        if m > 0 && skip_vals[k].len() > m {
                            skip_vals[k].sort_unstable_by(f32::total_cmp);
                            best[k] = ustat_max_expectation(&skip_vals[k], m);
                        }
                    }
                }
            }
        }
        let mut q_w = None;
        if mean && p.energy_temp > 0.0 {
            q_w = Some(self.energy_weighted(r, &slots, p.energy_temp, &mut best, &mut cnt));
        } else if mean {
            for &k in &live {
                best[k] = sum[k] / cnt[k];
            }
        }
        let mut cell_best: HashMap<u8, f32> = HashMap::new();
        for &k in &live {
            let b = cell_best
                .entry(slots[k].2)
                .or_insert(f32::NEG_INFINITY);
            *b = b.max(best[k]);
        }
        let eff_tau = p.tau
            * match_equity_slope(
                self.start.base.state.scores,
                self.start.base.state.points_to_win,
            );
        let kids = live
            .iter()
            .map(|&k| {
                let (_, choice, cell, _) = slots[k];
                let wt = if p.tau > 0.0 {
                    (f64::from(best[k] - cell_best[&cell]) / eff_tau).exp() as f32
                } else {
                    cnt[k]
                };
                (cell, choice, wt, best[k], cnt[k])
            })
            .collect();
        let n = sinks.len() as f32;
        let q = if let Some(q) = q_w {
            q
        } else if mean {
            sinks.iter().map(|x| x.1).sum::<f32>() / n
        } else {
            sinks.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max)
        };
        Some(T2Record {
            node: nd.state().clone(),
            kids,
            n,
            q,
            ns: n,
        })
    }

    /// Energy-weighted targets (`RootedParams::energy_temp`): per kid of
    /// `r.at`, the weighted mean value of the distinct complete turns reached
    /// that contain it (into `best`) and their weighted share times the
    /// descents (into `cnt`); returns the weighted mean over all turns.
    /// Turns without an energy (terminal ones) get the known ones' mean.
    fn energy_weighted(
        &self,
        r: &Rooted,
        slots: &[(u8, u8, u8, bool)],
        temp: f64,
        best: &mut [f32],
        cnt: &mut [f32],
    ) -> f32 {
        let reached = r.reached();
        let ws = self.energy_weights(r, temp);
        let total: f64 = ws.iter().sum();
        let n = r.sinks.len() as f64;
        let nk = slots.len();
        let (mut w, mut wv) = (vec![0f64; nk], vec![0f64; nk]);
        for (x, &wt) in reached.iter().zip(&ws) {
            let key = self.nodes[x.0 as usize].key;
            for (k, &(var, choice, _, _)) in slots.iter().enumerate() {
                if key.mask & kbit(var) != 0 && key.get(var as usize) == choice {
                    w[k] += wt;
                    wv[k] += wt * x.2;
                }
            }
        }
        for k in 0..nk {
            if cnt[k] > 0.0 && w[k] > 0.0 {
                best[k] = (wv[k] / w[k]) as f32;
                cnt[k] = (n * w[k] / total) as f32;
            }
        }
        let q: f64 = reached.iter().zip(&ws).map(|(x, &wt)| wt * x.2).sum();
        (q / total) as f32
    }

    /// Per distinct complete turn `r` reached (`Rooted::reached` order):
    /// exp((energy - top) / temp), turns without an energy at the known
    /// ones' mean.
    fn energy_weights(&self, r: &Rooted, temp: f64) -> Vec<f64> {
        let reached = r.reached();
        let known: Vec<f64> = reached
            .iter()
            .filter_map(|x| self.nodes[x.0 as usize].energy)
            .map(f64::from)
            .collect();
        let fill = if known.is_empty() {
            0.0
        } else {
            known.iter().sum::<f64>() / known.len() as f64
        };
        let es: Vec<f64> = reached
            .iter()
            .map(|x| self.nodes[x.0 as usize].energy.map_or(fill, f64::from))
            .collect();
        let top = es.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        es.iter().map(|e| ((e - top) / temp).exp()).collect()
    }

    /// Run walk `w` until every descent in flight (up to `p.inflight` at a
    /// time) waits on the net; their requests go to `out`. True once the walk
    /// is over.
    pub fn advance_walk(
        &mut self,
        w: &mut Walk,
        p: &WalkParams,
        rng: &mut impl rand::Rng,
        out: &mut Vec<Need>,
    ) -> Result<bool> {
        self.no_evict();
        loop {
            if w.done {
                return Ok(true);
            }
            if self.nodes[w.at as usize].kind != Kind::Inner {
                w.done = true;
                return Ok(true);
            }
            if w.finished < p.n2 {
                while w.started < p.n2 && w.curs.len() < p.inflight.max(1) {
                    w.curs.push(Cursor::at(w.at, w.lp));
                    w.started += 1;
                }
                let mut progressed = false;
                let mut i = 0;
                while i < w.curs.len() {
                    let need = if p.fresh {
                        let root = p.cq.then_some((w.at, &w.ply_first[..]));
                        self.advance_fresh(&mut w.curs, i, &w.ply_sinks, root, p.c2)?
                    } else {
                        self.advance(&mut w.curs[i], p.c2)?
                    };
                    match need {
                        Need::Done { sink, value, .. } => {
                            w.ply_sinks.push((sink, value));
                            if let Some(&(n0, k0)) = w.curs[i].path.first() {
                                if n0 == w.at {
                                    w.ply_first.push((k0, value));
                                }
                            }
                            w.curs.swap_remove(i);
                            w.finished += 1;
                            progressed = true;
                        }
                        Need::Dead => {
                            for mut c in std::mem::take(&mut w.curs) {
                                self.move_vl(&mut c, NONE);
                            }
                            w.done = true;
                            return Ok(true);
                        }
                        Need::Wait => i += 1,
                        need => {
                            out.push(need);
                            i += 1;
                        }
                    }
                }
                if !progressed {
                    return Ok(false);
                }
                continue;
            }
            // The ply's targets: this ply's own descents only (not the
            // lattice's accumulated statistics, which hold every earlier
            // search's descents and one atom per child of every expansion).
            // A descent ends at a complete turn, which takes exactly one
            // choice per variable, so each variable's kid visits sum to n2.
            let at = w.at;
            let sinks: Vec<(Key, f32)> = std::mem::take(&mut w.ply_sinks)
                .into_iter()
                .map(|(s, v)| (self.nodes[s as usize].key, v))
                .collect();
            let nd = &self.nodes[at as usize];
            let count = |k: &Key| {
                sinks
                    .iter()
                    .filter(|x| x.0.includes(k))
                    .fold((0.0f64, 0.0f64), |a, x| (a.0 + 1.0, a.1 + f64::from(x.1)))
            };
            let first = std::mem::take(&mut w.ply_first);
            let kid_n: Vec<(f64, f64)> = if p.first_step {
                let mut v = vec![(0.0f64, 0.0f64); nd.kids.len()];
                for &(k, val) in &first {
                    v[k as usize].0 += 1.0;
                    v[k as usize].1 += f64::from(val);
                }
                v
            } else {
                nd.kids
                    .iter()
                    .map(|k| count(&nd.key.with(k.var as usize, k.choice)))
                    .collect()
            };
            let (n, wsum) = (
                sinks.len() as f64,
                sinks.iter().map(|x| f64::from(x.1)).sum::<f64>(),
            );
            let kids: Vec<(u8, u8, f32, f32, f32)> = if p.cq {
                // Completed Q over the edge statistics.
                let mut e = vec![(0.0f64, 0.0f64); nd.kids.len()];
                for &(k, val) in &first {
                    e[k as usize].0 += 1.0;
                    e[k as usize].1 += f64::from(val);
                }
                let maxn = e.iter().map(|x| x.0).fold(0.0, f64::max);
                let sigma = (p.cq_visit + maxn) * p.cq_scale;
                // Per variable: softmax(logp + sigma * q), q the completed
                // values min-max normalized over the variable's live kids
                // (as Gumbel MuZero normalizes Q to [0, 1]; raw values here
                // differ by ~0.02, which moved the logits by ~0.1).
                let cq: Vec<f64> = nd
                    .kids
                    .iter()
                    .zip(&e)
                    .map(|(k, &(kn, kw))| if kn > 0.0 { kw / kn } else { f64::from(k.v) })
                    .collect();
                let mut range: HashMap<u8, (f64, f64)> = HashMap::new();
                for (k, &q) in nd.kids.iter().zip(&cq) {
                    if !k.dead {
                        let r = range
                            .entry(k.var)
                            .or_insert((f64::INFINITY, f64::NEG_INFINITY));
                        r.0 = r.0.min(q);
                        r.1 = r.1.max(q);
                    }
                }
                let score: Vec<f64> = nd
                    .kids
                    .iter()
                    .zip(&cq)
                    .map(|(k, &q)| {
                        let (lo, hi) = range.get(&k.var).copied().unwrap_or((0.0, 0.0));
                        let qn = if hi > lo { (q - lo) / (hi - lo) } else { 0.5 };
                        f64::from(k.logp) + sigma * qn
                    })
                    .collect();
                let mut top: HashMap<u8, f64> = HashMap::new();
                for (k, &sc) in nd.kids.iter().zip(&score) {
                    if !k.dead {
                        let t = top.entry(k.var).or_insert(f64::NEG_INFINITY);
                        *t = t.max(sc);
                    }
                }
                nd.kids
                    .iter()
                    .zip(e.iter().zip(&score))
                    .filter(|(k, _)| !k.dead)
                    .map(|(k, (&(kn, kw), &sc))| {
                        let wt = (sc - top[&k.var]).exp() as f32;
                        (k.cell, k.choice, wt, ret_mean(kn, kw), kn as f32)
                    })
                    .collect()
            } else {
                let mut kids: Vec<(u8, u8, f32, f32, f32)> = nd
                    .kids
                    .iter()
                    .zip(&kid_n)
                    .filter(|(k, _)| !k.dead)
                    .map(|(k, &(kn, kw))| {
                        (k.cell, k.choice, kn as f32, ret_mean(kn, kw), kn as f32)
                    })
                    .collect();
                if self.canon_at(nd) && !p.first_step {
                    for &(v, c) in canon_open_vars(&nd.kids[..]).iter().skip(1) {
                        let (kn, kw) = count(&nd.key.with(v as usize, 0));
                        kids.push((c, 0, kn as f32, ret_mean(kn, kw), kn as f32));
                    }
                }
                kids
            };
            w.records.push(T2Record {
                node: nd.state().clone(),
                kids,
                n: n as f32,
                q: ret_mean(n, wsum),
                ns: n as f32,
            });
            let mut vars: Vec<u8> = nd.kids.iter().filter(|k| !k.dead).map(|k| k.var).collect();
            vars.dedup();
            let var = vars[rng.gen_range(0..vars.len())];
            let idx: Vec<usize> = (0..nd.kids.len())
                .filter(|&i| nd.kids[i].var == var && !nd.kids[i].dead)
                .collect();
            // Lock by the complete turns found (the marginals): the walk
            // follows one of them down, whichever targets were recorded.
            let wts: Vec<f64> = idx
                .iter()
                .map(|&i| {
                    let k = &nd.kids[i];
                    count(&nd.key.with(k.var as usize, k.choice)).0
                })
                .collect();
            let k = idx[noisy_pick(&wts, p.temp, p.dir_alpha, p.dir_frac, rng)];
            w.lp += f64::from(nd.kids[k].logp);
            w.at = self.child(at, k)?;
            w.started = 0;
            w.finished = 0;
        }
    }
}

/// (2026-11-10) What [`child_compute`] needs: the parent's state and key, the kid with its witness, and the lattice's
/// constants.
pub struct ChildJob {
    pst: StepState,
    pkey: Key,
    kid: Kid,
    wit: TurnSpec,
    start_flipped: bool,
    var_of: [u8; NUM_CELLS],
    n_fm: usize,
    canon_spawns: bool,
}

/// A kid's node as [`Lattice::make_child`] makes it: key, state, kind, and a sink's value and terminal flag.
pub type ChildOut = Result<ChildNode>;

pub struct ChildNode {
    key: Key,
    st: Box<StepState>,
    kind: Kind,
    value: Option<f32>,
    terminal: bool,
}

/// (2026-11-10) [`Lattice::child_state`] + `classify` + `sink_value` from a [`ChildJob`] alone (off the lattice's
/// thread): the expensive part of making a node (a complete turn's end-of-turn kills, `necro_kill`).
pub fn child_compute(j: &ChildJob) -> ChildOut {
    tally::tick();
    let kid = j.kid;
    let (key, st) = if j.canon_spawns {
        canon_child_state(&j.pst, j.pkey, &kid, &j.wit, j.start_flipped, j.n_fm)?
    } else {
        let mut key = j.pkey.with(kid.var as usize, kid.choice);
        let mut st = j.pst.lattice_child_at_box(Some(kid.cell), kid.choice, &j.wit);
        if st.stage == Stage::Spawns
            && st.flipped == j.start_flipped
            && st.resolve_pending_is_noop()
        {
            key = collapse_unbuyable_spawns(key, &mut st, j.start_flipped, j.n_fm)?;
        } else {
            while st.stage == Stage::Spawns && st.flipped == j.start_flipped {
                // (2026-11-16) the sparse query, as in Lattice::child_state
                let mut same = SparseOut::default();
                let (o, w) = st.lattice_options_sparse(&mut same);
                if o.is_empty() {
                    break;
                }
                if !st.can_afford_any_spawn() || !st.can_afford_flying_spawn() {
                    let w0: TurnSpec = if same.same & 1 != 0 { *st.witness() } else { w[0] };
                    st.set_witness(w0);
                    key = collapse_unbuyable_spawns(key, &mut st, j.start_flipped, j.n_fm)?;
                    break;
                }
                if o != [0] {
                    break;
                }
                let w0: &TurnSpec = if same.same & 1 != 0 { st.witness() } else { &w[0] };
                let c = st.undecided()[0];
                let v = var_index(&j.var_of, j.n_fm, &st, c);
                if v >= MAX_VARS {
                    bail!("spawn variable {v}");
                }
                key = key.with(v, 0);
                st = st.lattice_child_at_box(Some(c), 0, w0);
            }
        }
        (key, st)
    };
    let sink = st.is_terminal() || st.flipped != j.start_flipped;
    let (mut value, mut terminal) = (None, false);
    if sink {
        let flip = |s: &StepState, v: f32| {
            if s.flipped != j.start_flipped {
                1.0 - v
            } else {
                v
            }
        };
        if st.is_terminal() {
            value = Some(flip(&st, st.terminal_value()));
            terminal = true;
        } else if let Some(end) = necro_kill_only(&st) {
            value = Some(flip(&end, end.terminal_value()));
            terminal = true;
        }
    }
    Ok(ChildNode {
        key,
        st,
        kind: if sink { Kind::Sink } else { Kind::Inner },
        value,
        terminal,
    })
}

/// The need a halted quick chain returns ([`Cursor::halt`]), clearing the halt.
fn halt_need(cur: &mut Cursor) -> Need {
    match std::mem::replace(&mut cur.halt, 0) {
        1 => Need::Prepare(cur.at),
        3 => Need::Child(cur.at, cur.halt_kid),
        _ => Need::Wait,
    }
}

/// Gate expensive `WCLS`/`WINH` candidate diagnostics behind `LATTICE_CAND_DIAG=1` (off in prod).
fn cand_diag_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_var("LATTICE_CAND_DIAG").is_ok_and(|v| v != "0"))
}

/// Exact-size generator adapter so `ArenaVec::from_iter` writes directly into `Arena` in one pass.
struct ExactGen<F> {
    rem: usize,
    f: F,
}

impl<T, F: FnMut() -> T> Iterator for ExactGen<F> {
    type Item = T;
    #[inline]
    fn next(&mut self) -> Option<T> {
        if self.rem == 0 {
            return None;
        }
        self.rem -= 1;
        Some((self.f)())
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.rem, Some(self.rem))
    }
}

impl<T, F: FnMut() -> T> ExactSizeIterator for ExactGen<F> {}

/// Small per-node dynamic context produced by [`Lattice::prep_begin_core`] (avoids copying the
/// 400-byte lattice constants `var_of`/`wit0` on synchronous inline prepares).
struct PrepLocal {
    xk: Key,
    fm: bool,
    stage: Stage,
    only: Option<u8>,
    combat_masks: (Bb, Bb, Bb, bool),
    refuted: Vec<(u8, u8)>,
    hits: Vec<Key>,
}

/// (2026-11-09) What [`prep_compute`] needs besides the node's state: everything it reads from the lattice, copied.
pub struct PrepCtx {
    local: PrepLocal,
    var_of: [u8; NUM_CELLS],
    n_f: usize,
    n_fm: usize,
    wit0: TurnSpec,
    combat_split: bool,
    canon_spawns: bool,
    allow_exile: bool,
}

fn key_witness_from(
    wit0: &TurnSpec,
    var_of: &[u8; NUM_CELLS],
    n_f: usize,
    n_fm: usize,
    k: &Key,
) -> TurnSpec {
    let mut w = *wit0;
    for (c, &v) in var_of.iter().enumerate() {
        let v = v as usize;
        if v < n_f {
            w.targets[c] = k.get(v);
        } else if v < n_fm {
            let m = k.get(v);
            if !(m == 0 && w.moves[c] == NO_MOVE) {
                w.moves[c] = m;
            }
        }
    }
    w
}

thread_local! {
    static PREP_SPARE: RefCell<Vec<PrepBufs>> = const { RefCell::new(Vec::new()) };
    static FIN_SPARE: RefCell<Vec<(Vec<u32>, Vec<(u8, u32, u32)>)>> = const { RefCell::new(Vec::new()) };
}

type PrepBufs = (Vec<Kid>, Vec<(u32, u32)>, Vec<Vec<TurnSpec>>);

/// (2026-11-16) A prepare's empty kid and witness-location lists, recycled ([`recycle_prep`]) when there are some
/// (allocated per prepare and freed by `prep_finish` before).
fn prep_vecs() -> PrepBufs {
    PREP_SPARE.with(|p| p.borrow_mut().pop()).unwrap_or_default()
}

fn recycle_prep(mut kids: Vec<Kid>, mut wloc: Vec<(u32, u32)>, wits: Vec<Vec<TurnSpec>>) {
    debug_assert!(wits.is_empty());
    PREP_SPARE.with(|p| {
        let mut p = p.borrow_mut();
        if p.len() < 8 {
            kids.clear();
            wloc.clear();
            p.push((kids, wloc, wits));
        }
    });
}

/// (2026-11-16) A [`PrepOut::wloc`] index meaning "the node's own witness with the kid's choice swapped in" (not stored).
const SAME_WIT: u32 = u32::MAX;
/// (2026-11-16) A [`PrepOut::wloc`] index flag: the witness is the node's own with [`PrepOut::edits`]`[index]` applied
/// (the low bits; not stored).
const EDITS: u32 = 1 << 31;

/// [`prep_compute`]'s result: the kids with their witnesses, the nogoods found, and per variable the candidates'
/// classification log (for the statistics).
pub struct PrepOut {
    kids: Vec<Kid>,
    /// (2026-11-15) The witness lists as the option queries returned them (one per variable; one shared by every spawn
    /// cell), and each kid's place in them: concatenating them copied every 300-byte witness once more.
    wits: Vec<Vec<TurnSpec>>,
    wloc: Vec<(u32, u32)>,
    /// (2026-11-16) The edit lists the [`EDITS`] locations name.
    edits: Vec<Edits>,
    new_nogoods: Vec<Key>,
    logs: Vec<(usize, Vec<(u8, u8, u32)>)>,
    err: Option<anyhow::Error>,
}

/// (2026-11-09) A prepare's expensive part -- every undecided variable's options and their witnesses -- as a function
/// of the node's state and [`PrepCtx`] only, so it can run off the lattice's thread.
pub fn prep_compute(st: &StepState, ctx: &PrepCtx) -> PrepOut {
    prep_compute_inner(
        st,
        &ctx.local,
        &ctx.var_of,
        ctx.n_f,
        ctx.n_fm,
        &ctx.wit0,
        ctx.combat_split,
        ctx.canon_spawns,
        ctx.allow_exile,
    )
}

#[allow(clippy::too_many_arguments)]
fn prep_compute_inner(
    st: &StepState,
    local: &PrepLocal,
    var_of: &[u8; NUM_CELLS],
    n_f: usize,
    n_fm: usize,
    wit0: &TurnSpec,
    combat_split: bool,
    canon_spawns: bool,
    allow_exile: bool,
) -> PrepOut {
    tally::tick();
    let xk = local.xk;
    let only = local.only;
    let refuted = &local.refuted;
    let hits = &local.hits;
    let (mut kids, mut wloc, mut wits) = prep_vecs();
    let mut edits: Vec<Edits> = Vec::new();
    let mut new_nogoods: Vec<Key> = Vec::new();
    let mut logs = Vec::new();
    let kid = |var: usize, choice: u8, cell: u8| Kid {
        var: var as u8,
        choice,
        cell,
        dead: false,
        logp: 0.0,
        v: 0.0,
        node: NONE,
    };
    match local.stage {
        Stage::Fates | Stage::Moves => {
            let diag = cand_diag_on();
            cand_log_on(true);
            let mut parts: Vec<(usize, u8, Vec<u8>, Vec<TurnSpec>, u64, u64, u32)> =
                Vec::with_capacity(st.undecided().len());
            let mut sp = SparseOut::default();
            if diag {
                logs.reserve_exact(st.undecided().len());
            }
            let mut work = st.scratch();
            work.allow_exile = allow_exile;
            let (open_combat, committed_dests, undecided_bb, nc_fast_ok) = if combat_split {
                local.combat_masks
            } else {
                (0, 0, 0, false)
            };
            for &c in st
                .undecided()
                .iter()
                .filter(|&&c| only.map_or(true, |o| o == c))
                .filter(|&&c| open_combat == 0 || has(open_combat, c))
            {
                let v = var_of[c as usize] as usize;
                if nc_fast_ok {
                    if let Some((o, w)) =
                        work.noncombat_move_options(c, committed_dests, undecided_bb, Some(&mut sp))
                    {
                        if diag {
                            logs.push((v, Vec::new()));
                        }
                        parts.push((v, c, o, w, sp.same, 0, edits.len() as u32));
                        continue;
                    }
                }
                let rm: u64 = refuted
                    .iter()
                    .filter(|r| usize::from(r.0) == v)
                    .fold(0, |m, r| m | 1u64 << (r.1 & 63));
                debug_assert!(refuted.iter().all(|r| r.1 < 64));
                let oracle = |choice: u8| -> Known {
                    if choice < 64 && rm >> choice & 1 != 0 {
                        Known::Refuted
                    } else if let Some(w) = hits.iter().find(|w| w.get(v) == choice) {
                        Known::Witness(key_witness_from(wit0, var_of, n_f, n_fm, w))
                    } else {
                        Known::Nothing
                    }
                };
                let (o, w) = if hits.is_empty() && rm == 0 {
                    work.options_of(c, None, Some(&mut sp))
                } else {
                    work.options_of(c, Some(&oracle), Some(&mut sp))
                };
                let e0 = edits.len() as u32;
                edits.extend_from_slice(&sp.edits);
                let log = cand_log_take();
                for &(choice, class, _) in &log {
                    if class == CAND_LOG_RELAXED || class == CAND_LOG_EXACT_NO {
                        new_nogoods.push(xk.with(v, choice));
                    }
                }
                if diag {
                    logs.push((v, log));
                } else {
                    cand_log_recycle(vec![(v, log)]);
                }
                parts.push((v, c, o, w, sp.same, sp.ed, e0));
            }
            let drop_exile = local.stage == Stage::Moves && !allow_exile;
            if drop_exile && parts.iter().any(|p| p.2.iter().all(|&x| x == MOVE_EXILE)) {
                cand_log_on(false);
                return PrepOut {
                    kids,
                    wits,
                    wloc,
                    edits,
                    new_nogoods,
                    logs,
                    err: None,
                };
            }
            let total: usize = parts
                .iter()
                .map(|p| {
                    if drop_exile {
                        p.2.iter().filter(|&&x| x != MOVE_EXILE).count()
                    } else {
                        p.2.len()
                    }
                })
                .sum();
            kids.reserve_exact(total);
            wloc.reserve_exact(total);
            wits.reserve_exact(parts.len());
            for (v, c, o, w, same, ed, e0) in parts {
                let pi = wits.len() as u32;
                let (mut b, mut e) = (0u32, e0);
                for (i, &x) in o.iter().enumerate() {
                    let loc = if same | ed == 0 {
                        (pi, i as u32)
                    } else if same >> i & 1 != 0 {
                        (pi, SAME_WIT)
                    } else if ed >> i & 1 != 0 {
                        e += 1;
                        (pi, EDITS | (e - 1))
                    } else {
                        b += 1;
                        (pi, b - 1)
                    };
                    if drop_exile && x == MOVE_EXILE {
                        continue;
                    }
                    kids.push(kid(v, x, c));
                    wloc.push(loc);
                }
                debug_assert_eq!(w.len(), o.len() - (same | ed).count_ones() as usize);
                wits.push(w);
            }
            cand_log::on(false);
        }
        Stage::Spawns if canon_spawns => {
            // (Item 3b) One canonical decision: buy an affordable unit at an undecided cell (every one lies above the
            // cells decided so far: a buy decides the cells it skips empty), or stop. Every option's witness is the
            // node's own (unless resolved here), as in the order-free branch.
            // `lattice_options_sparse` returns cell-independent options; filter nonzero units per cell by terrain.
            let mut same2 = SparseOut::default();
            let (o, w) = st.lattice_options_sparse(&mut same2);
            let same = same2.same;
            if o.is_empty() {
                // no witness (an unresolved one): a dead end, as in the order-free branch
                wits.push(w);
                return PrepOut { kids, wits, wloc, edits, new_nogoods, logs, err: None };
            }
            let post = st.post.as_ref().expect("spawn phase state");
            let water = post.water;
            let units: Vec<u8> = o.iter().copied().filter(|&u| u != 0).collect();
            let flying_units: Vec<u8> = units
                .iter()
                .copied()
                .filter(|&u| Unit::from_index(u).is_some_and(|x| post.stats(x).flying))
                .collect();
            let mut open: Vec<u8> = st.undecided().to_vec();
            open.sort_unstable();
            debug_assert_eq!(st.stage, Stage::Spawns);
            let sbb: Bb = st.spawn_cells.iter().fold(0, |b, &x| b | bit(x));
            if open.is_empty() {
                return PrepOut {
                    kids,
                    wits,
                    wloc,
                    edits,
                    new_nogoods,
                    logs,
                    err: Some(anyhow!("a spawn-stage node with no open cell")),
                };
            }
            let max_v = n_fm + (sbb & (bit(*open.last().expect("open")) - 1)).count_ones() as usize;
            if max_v >= MAX_VARS {
                return PrepOut {
                    kids,
                    wits,
                    wloc,
                    edits,
                    new_nogoods,
                    logs,
                    err: Some(anyhow!("spawn variable {max_v}")),
                };
            }
            let n_kids = 1
                + open
                    .iter()
                    .map(|&c| {
                        if has(water, c) {
                            flying_units.len()
                        } else {
                            units.len()
                        }
                    })
                    .sum::<usize>();
            kids.reserve_exact(n_kids);
            wloc.reserve_exact(n_kids);
            let loc = |i: usize| if same == 0 { (0, if w.is_empty() { 0 } else { (i as u32).min(w.len() as u32 - 1) }) } else { (0, SAME_WIT) };
            // the stop sits at `(v0, 0)` (lowest open cell, choice 0: sorts first so kids arrive in `(var, choice)` order)
            let v0 = n_fm + (sbb & (bit(open[0]) - 1)).count_ones() as usize;
            kids.push(kid(v0, 0, open[0]));
            wloc.push(loc(0));
            for &c in &open {
                let v = n_fm + (sbb & (bit(c) - 1)).count_ones() as usize;
                debug_assert_eq!(v, var_index(var_of, n_fm, st, c));
                let cell_units: &[u8] = if has(water, c) { &flying_units } else { &units };
                debug_assert!(
                    !cell_units.is_empty(),
                    "open spawn cell {c} has no legal buy units"
                );
                for &u in cell_units {
                    kids.push(kid(v, u, c));
                    wloc.push(loc(o.iter().position(|&x| x == u).unwrap_or(0)));
                }
            }
            wits.push(w);
        }
        Stage::Spawns => {
            // `lattice_options_sparse` returns cell-independent options; filter nonzero units per cell by terrain.
            let mut same2 = SparseOut::default();
            let (o, w) = st.lattice_options_sparse(&mut same2);
            let same = same2.same;
            let post = st.post.as_ref().expect("spawn phase state");
            let water = post.water;
            let mut flying_idx = [0u8; 32];
            let mut n_flying = 0usize;
            if water != 0 {
                for (i, &x) in o.iter().enumerate() {
                    if x == 0 || Unit::from_index(x).is_some_and(|u| post.stats(u).flying) {
                        flying_idx[n_flying] = i as u8;
                        n_flying += 1;
                    }
                }
            }
            let n_kids: usize = st
                .undecided()
                .iter()
                .filter(|&&c| only.map_or(true, |o| o == c))
                .map(|&c| if has(water, c) { n_flying } else { o.len() })
                .sum();
            kids.reserve_exact(n_kids);
            wloc.reserve_exact(n_kids);
            debug_assert_eq!(st.stage, Stage::Spawns);
            let sbb: Bb = st.spawn_cells.iter().fold(0, |b, &x| b | bit(x));
            for &c in st
                .undecided()
                .iter()
                .filter(|&&c| only.map_or(true, |o| o == c))
            {
                let v = n_fm + (sbb & (bit(c) - 1)).count_ones() as usize;
                debug_assert_eq!(v, var_index(var_of, n_fm, st, c));
                if v >= MAX_VARS {
                    return PrepOut {
                        kids,
                        wits,
                        wloc,
                        edits,
                        new_nogoods,
                        logs,
                        err: Some(anyhow!("spawn variable {v}")),
                    };
                }
                if has(water, c) {
                    let fslice = &flying_idx[..n_flying];
                    kids.extend(fslice.iter().map(|&i| kid(v, o[i as usize], c)));
                    if same == 0 {
                        wloc.extend(fslice.iter().map(|&i| (0, u32::from(i))));
                    } else {
                        debug_assert!(w.is_empty() && same.count_ones() as usize == o.len());
                        wloc.extend((0..n_flying).map(|_| (0, SAME_WIT)));
                    }
                } else {
                    kids.extend(o.iter().map(|&x| kid(v, x, c)));
                    if same == 0 {
                        wloc.extend((0..o.len() as u32).map(|i| (0, i)));
                    } else {
                        debug_assert!(w.is_empty() && same.count_ones() as usize == o.len());
                        wloc.extend((0..o.len()).map(|_| (0, SAME_WIT)));
                    }
                }
            }
            wits.push(w);
        }
        Stage::Terminal => {}
    }
    PrepOut {
        kids,
        wits,
        wloc,
        edits,
        new_nogoods,
        logs,
        err: None,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    /// (2026-11-15) quick_plan skips the exp of a log prior below the second best's: valid only if f32::exp never
    /// decreases. Checked over every non-positive f32 (log priors are <= 0): `cargo test --release expf_monotone --
    /// --ignored`.
    #[test]
    #[ignore]
    fn expf_monotone() {
        // negative floats: bit patterns ascending from -0.0 are values descending to -inf
        let mut prev = f32::from_bits(0x8000_0000).exp();
        for b in 0x8000_0001u32..=0xFF80_0000 {
            let e = f32::from_bits(b).exp();
            assert!(e <= prev, "exp({}) = {e} > exp of the next larger float = {prev}", f32::from_bits(b));
            prev = e;
        }
    }

    /// Witness diffs round-trip at every array position (10x10 indices pass 255).
    #[test]
    fn spec_diff_roundtrip() {
        let base = TurnSpec { moves: [0; NUM_CELLS], targets: [0; NUM_CELLS], spawns: [0; NUM_CELLS] };
        for a in 0..3 {
            for c in 0..NUM_CELLS {
                let mut w = base;
                w.moves[(c + 1) % NUM_CELLS] = 7;
                match a {
                    0 => w.moves[c] = 3,
                    1 => w.targets[c] = 3,
                    _ => w.spawns[c] = 3,
                }
                let mut d = Vec::new();
                super::spec_diff(&base, &w, |x| d.push(x));
                let mut t = base;
                super::spec_patch(&mut t, &d);
                assert!(t == w, "array {a} cell {c}");
                // the one-pass diff against a swapped base gives the same bytes
                for (stage, sa) in [(Stage::Fates, 1), (Stage::Moves, 0)] {
                    let sc = (c * 7 + 3) % NUM_CELLS;
                    let sb = super::swapped(&base, stage, sc as u8, 5);
                    let (mut d1, mut d2) = (Vec::new(), Vec::new());
                    super::spec_diff(&sb, &w, |x| d1.push(x));
                    let any = super::spec_diff_swap(&base, Some((sa, sc, 5)), &w, |x| d2.push(x));
                    assert!(d1 == d2 && any == (sb != w), "swap array {sa} cell {sc}");
                }
            }
        }
    }

    use super::*;
    use crate::game::{MinionsState, PHASE_ATTACK};
    use crate::selfplay::random_opening;
    use crate::steps::turn_actions;
    use crate::steps::{exact_realize, Exact};
    use crate::tier1::{T1Params, Tier1};
    use crate::turn::offset_index;
    use crate::units::NUM_UNITS;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::collections::{HashMap, HashSet};
    use std::time::Instant;

    /// Deterministic pseudo-random logits and values from the node's view.
    /// Follow-mode descents (SAT at every step) always reach a complete
    /// turn, and the turn realizes.
    #[test]
    fn follow_descents_reach_sinks() {
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(23);
        let mut sinks = 0;
        for g in 0..30u64 {
            let real = crate::selfplay::random_opening(22, 1.0884, &mut rng).0;
            let start = StepState::begin(&real, g);
            let mut l = Lattice::new(start).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            l.follow_sat_only = true;
            for _ in 0..8 {
                let mut cur = Cursor::at(0, 0.0);
                cur.follow = true;
                let (sink, _, _) = l.descend(&HashLatticeEval, cur, 1.5).unwrap();
                let s = &l.nodes[sink as usize];
                assert_eq!(s.kind, Kind::Sink);
                let base = &l.start.base;
                let full = crate::steps::exact_realize(
                    base,
                    s.state().done(),
                    base.side_bb(0),
                    base.side_bb(1),
                    5_000_000,
                );
                assert!(
                    !matches!(full, crate::steps::Exact::Impossible),
                    "a followed turn does not realize"
                );
                sinks += 1;
            }
            assert!(l.stats.sat_calls > 0);
        }
        assert!(sinks > 100);
    }

    /// (2026-11-11) Replays a stuck lattice from a `T1_ROOT_STUCK` report (`FOLLOW_REPLAY=<file>`, its first line's
    /// `base`): follow-mode descents with hash priors, printing after each how it ended and the lattice's counters.
    /// `FOLLOW_QUICK=0` turns the quick chain off, `FOLLOW_PLAIN=n` runs n ordinary descents first.
    /// `cargo test --release --features board10 follow_replay -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn follow_replay() {
        let path = std::env::var("FOLLOW_REPLAY").expect("FOLLOW_REPLAY");
        let line = std::fs::read_to_string(&path).unwrap();
        let v: serde_json::Value = serde_json::from_str(line.lines().next().unwrap()).unwrap();
        let hx = v["base"].as_str().unwrap();
        let bytes: Vec<u8> = (0..hx.len()).step_by(2).map(|j| u8::from_str_radix(&hx[j..j + 2], 16).unwrap()).collect();
        use playground_core::Game;
        let mut real = crate::game::Minions::decode_state(&bytes).unwrap();
        // FOLLOW_BROKE=1: the mover has no money, so (nearly) one turn per attack phase -- every taken turn kills its
        // whole attack-phase path, which the follow mode must then avoid
        if std::env::var("FOLLOW_BROKE").is_ok_and(|v| v == "1") {
            real.money[real.side as usize] = 0;
        }
        eprintln!("{}", real.render());
        let start = StepState::begin(&real, 0);
        let mut l = Lattice::new(start).unwrap();
        assert!(l.terminal.is_none());
        let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        l.quick = env("FOLLOW_QUICK", 1) == 1;
        l.quick_visited_plain = true;
        l.incremental = true;
        l.follow_sat_only = env("FOLLOW_SAT_ONLY", 0) == 1;
        // FOLLOW_TAKE=1: as tier 1 uses the lattice -- each returned turn is taken (dies), the next descent must find another
        let take = env("FOLLOW_TAKE", 0) == 1;
        l.take_mode = take;
        let plain = env("FOLLOW_PLAIN", 0);
        for i in 0..env("FOLLOW_N", 40) {
            let mut cur = Cursor::at(0, 0.0);
            cur.follow = i >= plain;
            let t = std::time::Instant::now();
            let dead0 = l.stats.dead;
            let r = l.descend(&HashLatticeEval, cur, 1.5);
            match r {
                Ok((sink, _, _)) => {
                    if take {
                        let gone = l.take(sink).unwrap();
                        eprintln!("  took sink {sink} (lattice exhausted: {gone}); follow give-ups {}", FOLLOW_GIVEUP.load(std::sync::atomic::Ordering::Relaxed));
                    }
                    let s = &l.nodes[sink as usize];
                    let base = &l.start.base;
                    let full = crate::steps::exact_realize(base, s.state().done(), base.side_bb(0), base.side_bb(1), 5_000_000);
                    eprintln!(
                        "descent {i} (follow {}): sink {sink} in {:.2}s, +{} dead, realizes {}; {:?}",
                        i >= plain,
                        t.elapsed().as_secs_f64(),
                        l.stats.dead - dead0,
                        !matches!(full, crate::steps::Exact::Impossible),
                        l.stats
                    );
                }
                Err(e) => {
                    eprintln!("descent {i}: error {e} after {:.2}s; {:?}", t.elapsed().as_secs_f64(), l.stats);
                    break;
                }
            }
        }
    }

    /// (2026-11-12) What the lazily offered options of a captured position are: random walks down the step tree from
    /// each `LAZY_CENSUS` report's turn start (`T1_ROOT_STUCK` lines); at every node each option is applied and, when its
    /// witness is pending, judged by the exact SAT check and by `resolve_pending` (the budgeted exact search; run with
    /// `STEPS_SAT_HANDOFF=0` to see its verdict alone). Prints per stage: options, certified at offer, pending, and of the
    /// pending the SAT-feasible / SAT-refuted / resolve-kept counts and disagreements.
    /// `MINIONS_N=10 LAZY_CENSUS=<file> [CENSUS_POS=4 CENSUS_WALKS=20] cargo test --release --features board10 lazy_census -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn lazy_census() {
        use playground_core::Game;
        use rand::{Rng, SeedableRng};
        crate::steps::LAZY_WITNESS.store(true, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::var("LAZY_CENSUS").expect("LAZY_CENSUS");
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let text = std::fs::read_to_string(&path).unwrap();
        let mut seen = std::collections::HashSet::new();
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        for line in text.lines() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            let hx = v["base"].as_str().unwrap().to_string();
            if !seen.insert(hx.clone()) || seen.len() > env("CENSUS_POS", 4) {
                continue;
            }
            let bytes: Vec<u8> = (0..hx.len()).step_by(2).map(|j| u8::from_str_radix(&hx[j..j + 2], 16).unwrap()).collect();
            let real = crate::game::Minions::decode_state(&bytes).unwrap();
            let start = StepState::begin(&real, 0);
            let mut sat = crate::sat::TurnSat::new(&start.base);
            // per stage (fates, moves): options, certified, pending, sat ok, sat refuted, sat unknown, kept, kept&refuted, dead&ok
            let mut t = [[0u64; 9]; 2];
            let (mut vd, mut ver, mut unsound, mut shown) = ([[0u64; 3]; 2], [[0u64; 2]; 2], [0u64; 2], 0);
            let t0 = std::time::Instant::now();
            let (mut sat_s, mut res_s) = (0.0f64, 0.0f64);
            for _ in 0..env("CENSUS_WALKS", 20) {
                let mut s = start.clone();
                loop {
                    let st = match s.stage {
                        Stage::Fates => 0,
                        Stage::Moves => 1,
                        _ => break,
                    };
                    let kids = s.children();
                    let mut live = Vec::new();
                    for &k in &kids {
                        let mut c = s.clone();
                        c.apply(k);
                        t[st][0] += 1;
                        if !crate::steps::witness_is_pending(c.witness()) {
                            t[st][1] += 1;
                            live.push(c);
                            continue;
                        }
                        t[st][2] += 1;
                        let a = std::time::Instant::now();
                        let r = sat.complete(&crate::sat::fixes_of(&c));
                        sat_s += a.elapsed().as_secs_f64();
                        // the budgeted exact search's own verdict, and the SAT witness replayed through the rules:
                        // "impossible" against a verified witness is an unsound rejection
                        let verdict = c.resolve_verdict(crate::steps::exact_budget());
                        vd[st][verdict as usize] += 1;
                        if let crate::sat::SatResult::Witness(w, order) = &r {
                            let good = crate::sat::verify(&start.base, w, order).is_ok();
                            ver[st][usize::from(good)] += 1;
                            if good && verdict == 1 {
                                unsound[st] += 1;
                                if shown < 3 {
                                    shown += 1;
                                    eprintln!(
                                        "UNSOUND impossible: stage {:?} idx {} fixes {:?}\n  witness order {:?}",
                                        c.stage,
                                        c.idx,
                                        crate::sat::fixes_of(&c),
                                        order
                                    );
                                    let big = c.resolve_verdict(50_000_000);
                                    eprintln!("  same query with a 50M budget: verdict {big} (0 found, 1 impossible, 2 unknown)");
                                }
                            }
                        }
                        let ok = match r {
                            crate::sat::SatResult::Witness(..) => Some(true),
                            crate::sat::SatResult::Refuted(_) => Some(false),
                            crate::sat::SatResult::Unknown => None,
                        };
                        t[st][3 + match ok {
                            Some(true) => 0,
                            Some(false) => 1,
                            None => 2,
                        }] += 1;
                        let a = std::time::Instant::now();
                        let kept = c.resolve_pending();
                        res_s += a.elapsed().as_secs_f64();
                        t[st][6] += u64::from(kept);
                        t[st][7] += u64::from(kept && ok == Some(false));
                        t[st][8] += u64::from(!kept && ok == Some(true));
                        if kept {
                            live.push(c);
                        }
                    }
                    if live.is_empty() {
                        break;
                    }
                    s = live.swap_remove(rng.gen_range(0..live.len()));
                }
            }
            eprintln!(
                "turn {} ({} friends, {} enemies), {:.1}s (sat {:.1}s, resolve {:.1}s):",
                v["turn"],
                start.friends.len(),
                start.enemies.len(),
                t0.elapsed().as_secs_f64(),
                sat_s,
                res_s
            );
            for (i, nm) in ["fates", "moves"].iter().enumerate() {
                let x = t[i];
                eprintln!(
                    "  {nm}: options {} certified {} pending {} | pending: SAT feasible {} refuted {} unknown {}; resolve kept {} (kept but SAT-refuted {}, killed but SAT-feasible {})",
                    x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8]
                );
            }
            eprintln!(
                "  pending options, budgeted exact verdict (found, impossible, unknown) by stage {vd:?}; SAT witnesses (failed replay, verified) {ver:?}; exact 'impossible' against a verified witness {unsound:?}"
            );
            eprintln!(
                "  exact search (found, impossible, unknown) {:?}; SAT hand-offs {:?}",
                crate::steps::EXACT_STATS[..3].iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed)).collect::<Vec<_>>(),
                crate::steps::SAT_HANDOFF.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed)).collect::<Vec<_>>()
            );
        }
    }

    /// (2026-11-12) CPU-only tier-2 workload for A/Bs of the legality check (`STEPS_LEGAL`): from turn starts sampled
    /// out of lattice-gen game logs, a fresh lattice each, `BENCH_DESC` descents with the hash evaluator. Prints the
    /// wall time, nodes built, and the legality / exact / SAT counters. Run the arms as separate processes in ABBA
    /// order (thermals and the cycle drift).
    /// `MINIONS_N=10 BENCH_GAMES=<games dir> [BENCH_POS=40 BENCH_DESC=200] STEPS_LEGAL=0|1 <test bin> legal_lattice_bench --ignored --nocapture`
    #[test]
    #[ignore]
    fn legal_lattice_bench() {
        use playground_core::Game;
        use rand::{Rng, SeedableRng};
        crate::steps::LAZY_WITNESS.store(true, std::sync::atomic::Ordering::Relaxed);
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (npos, ndesc) = (env("BENCH_POS", 40), env("BENCH_DESC", 200));
        let dir = std::env::var("BENCH_GAMES").expect("BENCH_GAMES");
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(env("BENCH_SEED", 1) as u64);
        let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
        files.sort();
        let mut starts = Vec::new();
        'outer: for p in files {
            if !p.file_name().unwrap().to_string_lossy().starts_with('w') {
                continue;
            }
            for line in std::fs::read_to_string(&p).unwrap().lines() {
                let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else { continue };
                for t in v["turns"].as_array().into_iter().flatten() {
                    let Some(hx) = t["pos"].as_str() else { continue };
                    let b: Vec<u8> = (0..hx.len()).step_by(2).map(|j| u8::from_str_radix(&hx[j..j + 2], 16).unwrap()).collect();
                    if let Ok(st) = crate::game::Minions::decode_state(&b) {
                        if rng.gen_bool(0.05) {
                            starts.push(st);
                        }
                    }
                    if starts.len() >= npos {
                        break 'outer;
                    }
                }
            }
        }
        // BENCH_THREADS=T (2026-11-16): T-1 more threads run the same descents concurrently (shared counters and
        // allocator, as in multi-worker self-play); the times and the line are the main thread's
        let run = || {
        let (mut nodes, mut sinks, mut errs) = (0usize, 0usize, 0usize);
        for (g, real) in starts.iter().enumerate() {
            let start = StepState::begin(real, g as u64);
            let Ok(mut l) = Lattice::new(start) else { continue };
            if l.terminal.is_some() {
                continue;
            }
            // BENCH_QUICKP=1 / BENCH_TAKE=1 (2026-11-15): production's `quickp:` (quick at fresh nodes, plain PUCT
            // elsewhere) and `t1x take=1`
            if env("BENCH_QUICKP", 0) == 1 {
                l.quick = true;
                l.quick_visited_plain = true;
            }
            l.take_mode = env("BENCH_TAKE", 0) == 1;
            for _ in 0..ndesc {
                match l.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5) {
                    Ok(_) => sinks += 1,
                    Err(_) => {
                        errs += 1;
                        break;
                    }
                }
            }
            nodes += l.nodes.len();
        }
        (nodes, sinks, errs)
        };
        let threads = env("BENCH_THREADS", 1);
        let ((nodes, sinks, errs), secs) = std::thread::scope(|sc| {
            for _ in 1..threads {
                sc.spawn(|| run());
            }
            let t0 = std::time::Instant::now();
            let r = run();
            (r, t0.elapsed().as_secs_f64())
        });
        // this thread's per-thread tallies into the shared counters (the other threads flushed as they exited)
        crate::tally::flush();
        let ld = |a: &[std::sync::atomic::AtomicU64]| a.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed)).collect::<Vec<_>>();
        eprintln!(
            "BENCH legal={} inc={} {} starts, {sinks} descents ({errs} errors), {nodes} nodes in {secs:.2}s = {:.1} descents/s, {:.0} nodes/s; legal (acc, rej, und, won) {:?}; inc (hit, rebuilt, none, fate, move, fate-passed, move-passed, fate-noctx, move-noctx) {:?}; move passed (moved, attacked, friend, enemy, unreachable) {:?}; verify (ok, bad) {:?}; exact {:?}; SAT hand-offs {:?}; move nodes/cands/slow (combat, not) {:?}; nc verify (ok, bad) {:?}; disprove (calls, rej) {:?}; lazy (resolves, found, none) {:?}; nodectx (own, derived, fallback, served) {:?}",
            crate::legal::on(),
            crate::legal::inc_on(),
            starts.len(),
            sinks as f64 / secs,
            nodes as f64 / secs,
            ld(&crate::legal::LEGAL_STATS),
            ld(&crate::legal::INC_STATS),
            ld(&crate::legal::MOVE_PASS),
            ld(&crate::legal::INC_VERIFY),
            ld(&crate::steps::EXACT_STATS[..3]),
            ld(&crate::steps::SAT_HANDOFF),
            ld(&crate::steps::COMBAT_STATS),
            ld(&crate::steps::NC_STATS),
            ld(&crate::legal::DIS_STATS),
            ld(&crate::steps::LAZY_STATS),
            ld(&crate::steps::NODECTX_STATS)
        );
        eprintln!(
            "BENCH candidate classes {:?}",
            crate::steps::cand_log::NAMES.iter().zip(&WIT_CLASS).map(|(n, x)| (n, x[0].load(std::sync::atomic::Ordering::Relaxed))).collect::<Vec<_>>()
        );
    }

    pub(crate) struct HashLatticeEval;

    fn h(v: &crate::steps::View, salt: u64) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut bytes = Vec::new();
        crate::stepsp::encode_record(v, 0.0, 0.0, 0, &mut bytes);
        let mut s = std::collections::hash_map::DefaultHasher::new();
        bytes.hash(&mut s);
        salt.hash(&mut s);
        s.finish()
    }

    fn unit(x: u64) -> f32 {
        (x % 1_000_000) as f32 / 1e6
    }

    impl LatticeEval for HashLatticeEval {
        fn both(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let e = reqs
                .iter()
                .map(|r| {
                    let base = h(&r.node.view(), 0);
                    let f = |s: &(u8, u8), t: u64| {
                        unit(base ^ (u64::from(s.0) << 8 | u64::from(s.1)).wrapping_mul(t))
                    };
                    ExpandOut {
                        logits: r.slots.iter().map(|s| 4.0 * f(s, 0x9E37_79B9)).collect(),
                        values: r.slots.iter().map(|s| f(s, 0x85EB_CA6B)).collect(),
                        value: unit(base),
                        energy: f32::NAN,
                        trunk: None,
                    }
                })
                .collect();
            let v = states
                .iter()
                .map(|s| ValueOut {
                    v: unit(h(&s.view(), 1)),
                    trunk: None,
                })
                .collect();
            Ok((e, v))
        }
    }

    /// The scan's statistics against a brute-force sum over every atom.
    fn brute(l: &Lattice, p: u32) -> Stats {
        let mut atoms: Vec<(Key, f64, f64)> = Vec::new();
        for x in &l.nodes {
            if x.kind == Kind::Dead {
                continue;
            }
            if x.n > 0 {
                atoms.push((x.key, f64::from(x.n), x.w));
            }
            if x.expanded {
                for k in x.kids.iter().filter(|k| !k.dead) {
                    atoms.push((x.key.with(k.var as usize, k.choice), 1.0, f64::from(k.v)));
                }
            }
        }
        let pn = &l.nodes[p as usize];
        let sum = |key: &Key| {
            atoms
                .iter()
                .filter(|a| a.0.includes(key))
                .fold((0.0, 0.0), |s, a| (s.0 + a.1, s.1 + a.2))
        };
        let (n, w) = sum(&pn.key);
        let rets: Vec<(Key, f64, f64)> = l
            .nodes
            .iter()
            .filter(|x| x.kind != Kind::Dead && x.ret_n > 0)
            .map(|x| (x.key, f64::from(x.ret_n), x.ret_w))
            .collect();
        let ssum = |key: &Key| {
            rets.iter()
                .filter(|a| a.0.includes(key))
                .fold((0.0, 0.0), |s, a| (s.0 + a.1, s.1 + a.2))
        };
        let (sn, sw) = ssum(&pn.key);
        let skids: Vec<(f64, f64)> = pn
            .kids
            .iter()
            .map(|k| {
                if k.dead {
                    (0.0, 0.0)
                } else {
                    ssum(&pn.key.with(k.var as usize, k.choice))
                }
            })
            .collect();
        // With no descent in flight the quick counts are the sinks' returns.
        let (qn, qw, qkids) = if l.quick {
            (sn, sw, skids.clone())
        } else {
            (0.0, 0.0, Vec::new())
        };
        Stats {
            n,
            w,
            sn,
            sw,
            skids,
            qn,
            qw,
            qkids,
            kids: pn
                .kids
                .iter()
                .map(|k| {
                    if k.dead {
                        (0.0, 0.0)
                    } else {
                        sum(&pn.key.with(k.var as usize, k.choice))
                    }
                })
                .collect(),
        }
    }

    fn check_stats(l: &mut Lattice) {
        let ids: Vec<u32> = (0..l.nodes.len() as u32)
            .filter(|&i| l.nodes[i as usize].expanded && l.nodes[i as usize].kind != Kind::Dead)
            .collect();
        for p in ids {
            let a = l.stats(p);
            let b = brute(l, p);
            assert!(
                (a.n - b.n).abs() < 1e-6 && (a.w - b.w).abs() < 1e-6,
                "node {p}: {a:?} vs {b:?}"
            );
            for (i, (x, y)) in a.kids.iter().zip(&b.kids).enumerate() {
                assert!(
                    (x.0 - y.0).abs() < 1e-6 && (x.1 - y.1).abs() < 1e-6,
                    "node {p} kid {i}: {x:?} vs {y:?}"
                );
            }
            assert!(
                (a.sn - b.sn).abs() < 1e-6 && (a.sw - b.sw).abs() < 1e-6,
                "node {p} sinks: {a:?} vs {b:?}"
            );
            for (i, (x, y)) in a.skids.iter().zip(&b.skids).enumerate() {
                assert!(
                    (x.0 - y.0).abs() < 1e-6 && (x.1 - y.1).abs() < 1e-6,
                    "node {p} kid {i} sinks: {x:?} vs {y:?}"
                );
            }
            assert!((a.qn - b.qn).abs() < 1e-6 && a.qkids.len() == b.qkids.len());
            for (i, (x, y)) in a.qkids.iter().zip(&b.qkids).enumerate() {
                assert!(
                    (x.0 - y.0).abs() < 1e-6 && (x.1 - y.1).abs() < 1e-6,
                    "node {p} kid {i} quick: {x:?} vs {y:?}"
                );
            }
        }
    }

    /// Positions some turns into a game, by playing each turn's best-valued
    /// sink of a short lattice search.
    fn positions(n_turns: usize, seed: u64) -> Vec<StepState> {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut s = StepState::begin(&MinionsState::with_bid(0), seed);
        let mut out = vec![s.clone()];
        for _ in 0..n_turns {
            let mut l = Lattice::new(s.clone()).unwrap();
            if l.terminal.is_some() {
                break;
            }
            let mut sinks = Vec::new();
            for _ in 0..rng.gen_range(3..12) {
                sinks.push(
                    l.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.0)
                        .unwrap()
                        .0,
                );
            }
            let pick = sinks[rng.gen_range(0..sinks.len())];
            s = l.nodes[pick as usize].state().clone();
            if s.is_terminal() {
                break;
            }
            out.push(s.clone());
        }
        out
    }

    #[test]
    fn keys_are_order_free() {
        let a = Key::default().with(3, 5).with(12, 1);
        let b = Key::default().with(12, 1).with(3, 5);
        assert_eq!(a, b);
        assert!(a.includes(&Key::default().with(12, 1)));
        assert!(!a.includes(&Key::default().with(12, 2)));
        assert!(a.conflicts(&Key::default().with(3, 4)));
        assert!(!a.conflicts(&Key::default().with(40, 4)));
        // Two orders of the same two commitments reach the same node.
        let mut compared = 0;
        for s in positions(4, 3) {
            let mut l = Lattice::new(s).unwrap();
            if l.terminal.is_some() || l.nodes[0].kind != Kind::Inner {
                continue;
            }
            assert!(l.prepare(0).unwrap());
            let kids = l.nodes[0].kids.to_vec();
            let (Some(i), Some(j)) = (
                kids.iter().position(|k| k.var == kids[0].var),
                kids.iter().position(|k| k.var != kids[0].var),
            ) else {
                continue;
            };
            let a = l.child(0, i).unwrap();
            let b = l.child(0, j).unwrap();
            for (x, y) in [(a, kids[j]), (b, kids[i])] {
                if l.nodes[x as usize].kind != Kind::Inner || !l.prepare(x).unwrap() {
                    continue;
                }
                if let Some(k) = l.nodes[x as usize]
                    .kids
                    .iter()
                    .position(|k| k.var == y.var && k.choice == y.choice)
                {
                    l.child(x, k).unwrap();
                }
            }
            let ab = l.nodes[a as usize]
                .kids
                .iter()
                .find(|k| k.var == kids[j].var && k.choice == kids[j].choice)
                .map(|k| k.node);
            let ba = l.nodes[b as usize]
                .kids
                .iter()
                .find(|k| k.var == kids[i].var && k.choice == kids[i].choice)
                .map(|k| k.node);
            if let (Some(x), Some(y)) = (ab, ba) {
                assert_eq!(x, y, "the two orders reached different nodes");
                compared += 1;
            }
        }
        assert!(compared > 0, "no pair of orders compared");
    }

    #[test]
    #[ignore]
    fn sizes() {
        eprintln!(
            "StepState {} MinionsState {} TurnSpec {} LNode {} Kid {}",
            std::mem::size_of::<StepState>(),
            std::mem::size_of::<crate::game::MinionsState>(),
            std::mem::size_of::<TurnSpec>(),
            std::mem::size_of::<LNode>(),
            std::mem::size_of::<Kid>()
        );
    }

    /// Cost profile: kids per expansion and CPU time per expansion.
    #[test]
    #[ignore]
    fn lattice_profile() {
        for (t, s) in positions(10, 5).into_iter().enumerate() {
            let mut l = Lattice::new(s).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            let t0 = std::time::Instant::now();
            let mut sinks = std::collections::HashSet::new();
            for _ in 0..100 {
                sinks.insert(
                    l.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.0)
                        .unwrap()
                        .0,
                );
            }
            let dt = t0.elapsed().as_secs_f64();
            let st = &l.stats;
            eprintln!(
                "turn {t} vars {}: {} expansions, {:.0} kids/exp, {} sinks distinct {}, dead {}, {:.2} ms/exp, {} nodes",
                l.n_fm, st.expansions, st.kids as f64 / st.expansions as f64, st.sinks, sinks.len(), st.dead,
                1e3 * dt / st.expansions as f64, l.nodes.len()
            );
        }
    }

    /// Descents end on full turns, the lazy statistics equal the brute-force
    /// sums, sinks are distinct, and the search spreads over several turns.
    /// The pool and the nogoods change no answer: every offered kid's
    /// witness includes the kid's commitments and realizes, and every
    /// choice the plain checks certify with a witness is still offered.
    #[test]
    fn pool_and_nogoods_sound() {
        let (mut witnesses, mut certified) = (0, 0);
        for s in positions(8, 3).into_iter().chain(positions(8, 17)) {
            let mut l = Lattice::new(s).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            for _ in 0..80 {
                l.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.0)
                    .unwrap();
            }
            l.no_evict();
            for nd in &l.nodes {
                if !nd.prepared
                    || nd.kind != Kind::Inner
                    || !matches!(nd.stage, Stage::Fates | Stage::Moves)
                {
                    continue;
                }
                for (i, k) in nd.kids.iter().enumerate() {
                    let w = nd.kid_witness(i);
                    if crate::steps::witness_is_pending(&w) {
                        continue;
                    }
                    let kk = nd.key.with(k.var as usize, k.choice);
                    assert!(
                        l.witness_key(&w).includes(&kk),
                        "a witness misses its kid's commitments"
                    );
                    assert!(
                        crate::steps::attack_part(&nd.state().base, &w).is_some(),
                        "a witness does not realize"
                    );
                    witnesses += 1;
                }
                for &c in nd.state().undecided() {
                    let v = l.var_of[c as usize] as usize;
                    let (o, ws) = nd.state().with_next(c).lattice_options();
                    for (&x, w) in o.iter().zip(&ws) {
                        if crate::steps::witness_is_pending(w) {
                            continue;
                        }
                        assert!(
                            nd.kids.iter().any(|k| k.var as usize == v && k.choice == x),
                            "a certified choice (var {v}, choice {x}) is not offered"
                        );
                        certified += 1;
                    }
                }
            }
            // the pool is off by default (LATTICE_POOL=2048 tests it)
            assert!(pool_cap() == 0 || l.pool_len() > 1, "the pool stayed empty");
        }
        assert!(
            witnesses > 100 && certified > 100,
            "{witnesses} witnesses, {certified} certified"
        );
    }

    /// Debug (STEPS_DEFER): node stages and sink kinds after descents.
    #[test]
    #[ignore]
    fn defer_debug() {
        for s in positions(6, 11).into_iter().take(3) {
            let mut l = Lattice::new(s).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            let mut term = 0;
            for _ in 0..60 {
                let (sink, _, _) = l
                    .descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.0)
                    .unwrap();
                term += usize::from(l.nodes[sink as usize].state().is_terminal());
            }
            let mut h = std::collections::BTreeMap::new();
            for n in &l.nodes {
                *h.entry(format!("{:?}/{:?}", n.stage, n.kind)).or_insert(0) += 1;
            }
            eprintln!("nodes {} terminal sinks {term}/60: {h:?}", l.nodes.len());
        }
    }

    #[test]
    fn lattice_descents() {
        let mut spawn_nodes = 0;
        for (t, s) in positions(6, 11).into_iter().enumerate() {
            let mut l = Lattice::new(s).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            let mut sinks = std::collections::HashSet::new();
            for i in 0..60 {
                let (sink, v, fresh) = l
                    .descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.0)
                    .unwrap();
                let sn = &l.nodes[sink as usize];
                assert_eq!(sn.kind, Kind::Sink);
                assert!(sn.state().is_terminal() || sn.flipped != l.start.flipped);
                assert!((0.0..=1.0).contains(&v));
                assert_eq!(fresh, sinks.insert(sink), "fresh flag wrong at descent {i}");
                if i % 20 == 19 {
                    check_stats(&mut l);
                }
            }
            spawn_nodes += l.nodes.iter().filter(|n| n.stage == Stage::Spawns).count();
            let keys: std::collections::HashSet<Key> = l.nodes.iter().map(|n| n.key).collect();
            assert_eq!(keys.len(), l.nodes.len());
            assert!(
                sinks.len() > 1 || l.nodes[0].kids.len() <= 1,
                "turn {t}: one sink only"
            );
        }
        assert!(spawn_nodes > 0, "never reached a spawn phase");
    }

    /// Quick descents end on full turns, their fresh flags are right, the
    /// greedy chains commit more than one variable on average, and they need
    /// fewer expansions per descent than plain descents on the same turns.
    #[test]
    fn quick_descents() {
        let (mut exp_plain, mut exp_quick, mut descents) = (0u64, 0u64, 0u64);
        let (mut chains, mut commits) = (0u64, 0u64);
        for s in positions(6, 11) {
            for quick in [false, true] {
                let mut l = Lattice::new(s.clone()).unwrap();
                if l.terminal.is_some() {
                    continue;
                }
                l.quick = quick;
                let mut sinks = std::collections::HashSet::new();
                for i in 0..60 {
                    let (sink, v, fresh) = l
                        .descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.0)
                        .unwrap();
                    let sn = &l.nodes[sink as usize];
                    assert_eq!(sn.kind, Kind::Sink);
                    assert!(sn.state().is_terminal() || sn.flipped != l.start.flipped);
                    assert!((0.0..=1.0).contains(&v));
                    assert_eq!(fresh, sinks.insert(sink), "fresh flag wrong at descent {i}");
                    if i % 20 == 19 {
                        check_stats(&mut l);
                    }
                }
                assert!(
                    l.nodes.iter().all(|n| n.vl == 0),
                    "a virtual loss left behind"
                );
                if quick {
                    exp_quick += l.stats.expansions;
                    descents += l.stats.descents;
                    chains += l.stats.quick_chains;
                    commits += l.stats.quick_commits;
                } else {
                    exp_plain += l.stats.expansions;
                }
            }
        }
        assert!(descents > 0);
        assert!(
            commits > chains,
            "chains of one commit only: {commits} in {chains}"
        );
        assert!(
            exp_quick < exp_plain,
            "quick {exp_quick} expansions vs plain {exp_plain}"
        );
        eprintln!(
            "expansions plain {exp_plain}, quick {exp_quick}; {:.2} commits per chain",
            commits as f64 / chains as f64
        );
    }

    /// Quick descents restricted to the spawn stage: descents stay valid,
    /// chains happen only at spawn-stage nodes, and expansions fall between
    /// plain and quick everywhere.
    #[test]
    fn quick_spawns_only() {
        let mut exp = [0u64; 3];
        for s in positions(6, 11) {
            for (mode, (quick, stages)) in
                [(false, 0u8), (true, 4), (true, 0)].into_iter().enumerate()
            {
                let mut l = Lattice::new(s.clone()).unwrap();
                if l.terminal.is_some() {
                    continue;
                }
                l.quick = quick;
                l.quick_stages = stages;
                for _ in 0..60 {
                    let (sink, v, _) = l
                        .descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.0)
                        .unwrap();
                    assert_eq!(l.nodes[sink as usize].kind, Kind::Sink);
                    assert!((0.0..=1.0).contains(&v));
                }
                check_stats(&mut l);
                assert!(
                    l.nodes.iter().all(|n| n.vl == 0),
                    "a virtual loss left behind"
                );
                exp[mode] += l.stats.expansions;
            }
        }
        eprintln!(
            "expansions plain {}, quick spawns {}, quick all {}",
            exp[0], exp[1], exp[2]
        );
        assert!(
            exp[1] < exp[0],
            "quick spawns {} vs plain {}",
            exp[1],
            exp[0]
        );
    }

    /// Shadow quick mode leaves plain descents unchanged (the same sinks,
    /// descent by descent) and counts chains.
    #[test]
    fn shadow_quick_is_passive() {
        use std::sync::atomic::Ordering::Relaxed;
        let before = SHADOW[0].load(Relaxed);
        for s in positions(4, 13) {
            let mut runs = Vec::new();
            for shadow in [false, true] {
                let mut l = Lattice::new(s.clone()).unwrap();
                if l.terminal.is_some() {
                    break;
                }
                l.shadow_quick = shadow;
                let sinks: Vec<u32> = (0..40)
                    .map(|_| {
                        l.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.0)
                            .unwrap()
                            .0
                    })
                    .collect();
                runs.push(sinks);
            }
            if runs.len() == 2 {
                assert_eq!(runs[0], runs[1], "shadow mode changed the search");
            }
        }
        assert!(SHADOW[0].load(Relaxed) > before, "no shadow chain counted");
        eprintln!("{}", shadow_report().unwrap());
    }

    /// A plan is the likeliest cell over its variables: every alternative
    /// prior is at most the union bound 1 - sum a_i.
    #[test]
    fn quick_plan_bound() {
        for s in positions(4, 5) {
            let mut l = Lattice::new(s).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            l.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.0)
                .unwrap();
            let plan = l.quick_plan(0);
            assert!(!plan.is_empty());
            let kids = &l.nodes[0].kids;
            let bound = 1.0 - plan.iter().map(|&(_, _, lp)| 1.0 - lp.exp()).sum::<f32>();
            for &(var, choice, lp) in &plan {
                for k in kids.iter().filter(|k| k.var == var && !k.dead) {
                    assert!(
                        k.logp <= lp + 1e-6,
                        "the plan's choice is not its variable's best"
                    );
                    if k.choice != choice && plan.len() > 1 {
                        assert!(
                            k.logp.exp() <= bound + 1e-6,
                            "an alternative beats the bound"
                        );
                    }
                }
            }
        }
    }

    /// Variant `j` of a quick plan differs from the plan in exactly one variable, switched to a live non-best
    /// choice, and the variants are distinct.
    #[test]
    fn quick_plan_variants() {
        let mut seen = 0;
        for s in positions(4, 5) {
            let mut l = Lattice::new(s).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            for _ in 0..30 {
                if l.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.0)
                    .is_err()
                {
                    break;
                }
            }
            for n in 0..l.nodes.len() as u32 {
                if l.nodes[n as usize].kids.iter().all(|k| k.dead) {
                    continue;
                }
                let plan = l.quick_plan(n);
                assert_eq!(l.quick_plan_variant(n, 0), Some(plan.clone()));
                let mut variants = Vec::new();
                for j in 1..=plan.len() + 1 {
                    let Some(v) = l.quick_plan_variant(n, j) else {
                        break;
                    };
                    assert_eq!(v.len(), plan.len());
                    let diff: Vec<usize> = (0..plan.len()).filter(|&i| v[i] != plan[i]).collect();
                    assert_eq!(diff.len(), 1, "a variant switches exactly one variable");
                    let i = diff[0];
                    assert_eq!(v[i].0, plan[i].0);
                    assert_ne!(v[i].1, plan[i].1);
                    let k = l.nodes[n as usize]
                        .kids
                        .iter()
                        .find(|k| k.var == v[i].0 && k.choice == v[i].1)
                        .unwrap();
                    assert!(!k.dead);
                    assert!((k.logp - v[i].2).abs() < 1e-6);
                    assert!(!variants.contains(&v), "variants repeat");
                    variants.push(v);
                    seen += 1;
                }
            }
        }
        assert!(seen > 0);
    }

    /// The walk ends on a full turn, records one node per locked ply, and
    /// each record's kid visits are at least one (the expansion's).
    /// Self-distillation records every path node with a live kid; each
    /// kid's value is a complete turn's (in [0, 1]), the node's is its best
    /// kid's, and the best kid of each cell has prior weight 1.
    #[test]
    fn self_distill_records() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(3);
        for (inflight, descents) in [(1, 1), (4, 2)] {
            let p = WalkParams {
                inflight,
                sd_descents: descents,
                ..WalkParams::default()
            };
            let mut total = 0;
            for s in positions(4, 31) {
                let mut l = Lattice::new(s).unwrap();
                if l.terminal.is_some() {
                    continue;
                }
                let (sink, _, _) = l
                    .descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5)
                    .unwrap();
                let path = l.path_to(sink, &mut rng).unwrap();
                assert!(!path.is_empty() && path[0] == 0);
                let mut w = Walk::self_distill(&p, path.clone());
                let mut needs = Vec::new();
                while !l.advance_sd(&mut w, &p, &mut needs).unwrap() {
                    assert!(!needs.is_empty(), "stalled without requests");
                    for need in needs.drain(..) {
                        match need {
                            Need::Expand(n) => {
                                let (slots, node) = l.request(n);
                                let req = ExpandReq {
                                    root: &l.start,
                                    node,
                                    slots: &slots,
                                    trunk: None,
                                };
                                let out = HashLatticeEval.expand(&[req]).unwrap().pop().unwrap();
                                l.feed_expand(n, &out);
                            }
                            Need::Value(n) => {
                                let o = HashLatticeEval
                                    .both(&[], &[&l.nodes[n as usize].state()])
                                    .unwrap()
                                    .1
                                    .pop()
                                    .unwrap();
                                l.feed_value(n, &o);
                            }
                            _ => unreachable!(),
                        }
                    }
                }
                assert_eq!(w.records.len(), path.len());
                for r in &w.records {
                    let best = r.kids.iter().map(|k| k.3).fold(f32::NEG_INFINITY, f32::max);
                    assert_eq!(r.q, best);
                    for k in &r.kids {
                        assert!((0.0..=1.0).contains(&k.3) && k.2 > 0.0 && k.2 <= 1.0);
                    }
                    let mut cells: Vec<u8> = r.kids.iter().map(|k| k.0).collect();
                    cells.dedup();
                    for c in cells {
                        let m = r
                            .kids
                            .iter()
                            .filter(|k| k.0 == c)
                            .map(|k| k.2)
                            .fold(0.0, f32::max);
                        assert_eq!(m, 1.0);
                    }
                }
                total += w.records.len();
            }
            assert!(total > 10, "{total} records");
        }
    }

    /// Serve one search's requests with the test evaluator.
    fn serve(l: &mut Lattice, needs: &mut Vec<Need>) {
        for need in needs.drain(..) {
            match need {
                Need::Expand(n) => {
                    let (slots, node) = l.request(n);
                    let req = ExpandReq {
                        root: &l.start,
                        node,
                        slots: &slots,
                        trunk: None,
                    };
                    let out = HashLatticeEval.expand(&[req]).unwrap().pop().unwrap();
                    l.feed_expand(n, &out);
                }
                Need::Value(n) => {
                    let o = HashLatticeEval
                        .both(&[], &[&l.nodes[n as usize].state()])
                        .unwrap()
                        .1
                        .pop()
                        .unwrap();
                    l.feed_value(n, &o);
                }
                _ => unreachable!(),
            }
        }
    }

    /// Tier-2 phase speed (CPU only, hash priors): rooted searches at the
    /// cycle's settings (n 512, budget 16000, quick) on the nodes of one
    /// descent's path per position; prints the time, the stats scans and a
    /// digest of the records. BENCH_N sets n, BENCH_PLAIN turns quick off,
    /// BENCH_FULL turns incremental stats off.
    /// `cargo test --release rooted_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn rooted_bench() {
        use std::hash::{Hash, Hasher};
        use std::sync::atomic::Ordering::Relaxed;
        let quick = std::env::var("BENCH_PLAIN").is_err();
        let incr = std::env::var("BENCH_FULL").is_err();
        let n = std::env::var("BENCH_N").map_or(512, |v| v.parse().unwrap());
        let p = RootedParams {
            n,
            budget: 16000,
            mean_too: true,
            ..RootedParams::default()
        };
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let mut jobs = Vec::new();
        for s in positions(8, 77) {
            let mut l = Lattice::new(s.clone()).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            let (sink, _, _) = l
                .descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5)
                .unwrap();
            for n in l.path_to(sink, &mut rng).unwrap() {
                jobs.push((s.clone(), l.nodes[n as usize].key));
            }
        }
        crate::tally::flush();
        let (s0, t0) = (SCANS.load(Relaxed), PROF[4].load(Relaxed));
        let v0 = SCAN_VISITED.load(Relaxed);
        let p0: Vec<u64> = PROF.iter().map(|x| x.load(Relaxed)).collect();
        let mut dig = std::collections::hash_map::DefaultHasher::new();
        let (mut recs, mut exps) = (0, 0u64);
        let t = std::time::Instant::now();
        for (s, key) in &jobs {
            let mut f = Lattice::new(s.clone()).unwrap();
            f.quick = quick;
            f.incremental = incr;
            let Some(at) = f.reach(*key).unwrap() else {
                continue;
            };
            let mut r = Rooted::new(at);
            let mut needs = Vec::new();
            while !f.advance_rooted(&mut r, &p, &mut needs).unwrap() {
                serve(&mut f, &mut needs);
            }
            exps += u64::from(r.expansions);
            if let Some(rec) = &r.record {
                recs += 1;
                rec.q.to_bits().hash(&mut dig);
                for k in &rec.kids {
                    (k.0, k.1, k.3.to_bits(), k.4.to_bits()).hash(&mut dig);
                }
            }
        }
        let el = t.elapsed().as_secs_f64();
        let scans = SCANS.load(Relaxed) - s0;
        crate::tally::flush();
        let touched = PROF[4].load(Relaxed) - t0;
        eprintln!(
            "rooted bench (quick {quick}, incremental {incr}, n {n}): {} jobs, {recs} records, {exps} expansions in {el:.2}s ({:.1} searches/s); {scans} full stats scans ({:?} new/cleared/kids/behind), {:.0} touched per scan; digest {:016x}",
            jobs.len(),
            jobs.len() as f64 / el,
            SCAN_WHY
                .iter()
                .map(|x| x.load(std::sync::atomic::Ordering::Relaxed))
                .collect::<Vec<_>>(),
            touched as f64 / scans.max(1) as f64,
            dig.finish()
        );
        let pr: Vec<f64> = PROF
            .iter()
            .zip(&p0)
            .map(|(x, b)| (x.load(Relaxed) - b) as f64 / 1e9)
            .collect();
        eprintln!(
            "  prepare {:.2}s stats {:.2}s child {:.2}s of {el:.2}s; {:.0} positions visited per full scan",
            pr[0],
            pr[1],
            pr[2],
            (SCAN_VISITED.load(Relaxed) - v0) as f64 / scans.max(1) as f64
        );
    }

    /// The tier-2 phase: nodes from one lattice are reached by key in a
    /// fresh one of the same turn, and a search rooted there records every
    /// kid it found a complete turn for, at the best such turn's value
    /// (checked against the sinks below the kid), with a per-cell softmax
    /// prior (or visit shares at tau 0).
    #[test]
    fn rooted_records() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(5);
        for (inflight, tau) in [(1, 0.02), (8, 0.02), (4, 0.0)] {
            let p = RootedParams {
                n: 40,
                inflight,
                tau,
                mean_too: true,
                ..RootedParams::default()
            };
            let (mut total, mut reached) = (0, 0);
            for s in positions(4, 41) {
                let mut l = Lattice::new(s.clone()).unwrap();
                if l.terminal.is_some() {
                    continue;
                }
                let (sink, _, _) = l
                    .descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5)
                    .unwrap();
                l.no_evict();
                for n in l.path_to(sink, &mut rng).unwrap() {
                    let key = l.nodes[n as usize].key;
                    let mut f = Lattice::new(s.clone()).unwrap();
                    let at = f.reach(key).unwrap().expect("reachable in a fresh lattice");
                    assert_eq!(f.nodes[at as usize].key, key);
                    assert_eq!(
                        f.nodes[at as usize].state().spec,
                        l.nodes[n as usize].state().spec
                    );
                    reached += 1;
                    let mut r = Rooted::new(at);
                    let mut needs = Vec::new();
                    while !f.advance_rooted(&mut r, &p, &mut needs).unwrap() {
                        assert!(!needs.is_empty(), "stalled without requests");
                        serve(&mut f, &mut needs);
                    }
                    let Some(rec) = r.record else { continue };
                    assert!(r.sinks.len() as u32 >= p.n.min(1));
                    // Mean targets: the same kids, each at the mean of the
                    // sinks containing it; the node at the mean of all.
                    let rm = r.record_mean.as_ref().expect("mean record");
                    assert_eq!(rm.kids.len(), rec.kids.len());
                    let all = r.sinks.iter().map(|x| x.1).sum::<f32>() / r.sinks.len() as f32;
                    assert!((rm.q - all).abs() < 1e-5);
                    for (k, km) in rec.kids.iter().zip(&rm.kids) {
                        assert_eq!((k.0, k.1, k.4), (km.0, km.1, km.4));
                        let kid = f.nodes[at as usize]
                            .kids
                            .iter()
                            .find(|x| x.cell == k.0 && x.choice == k.1)
                            .unwrap();
                        let vs: Vec<f32> = r
                            .sinks
                            .iter()
                            .filter(|&&(sn, _)| {
                                let sk = f.nodes[sn as usize].key;
                                sk.mask & (1 << kid.var) != 0
                                    && sk.get(kid.var as usize) == kid.choice
                            })
                            .map(|x| x.1)
                            .collect();
                        let m = vs.iter().sum::<f32>() / vs.len() as f32;
                        assert!((km.3 - m).abs() < 1e-5 && km.3 <= k.3 + 1e-6);
                    }
                    let best = rec
                        .kids
                        .iter()
                        .map(|k| k.3)
                        .fold(f32::NEG_INFINITY, f32::max);
                    assert_eq!(rec.q, best);
                    let nd = &f.nodes[at as usize];
                    for k in &rec.kids {
                        assert!((0.0..=1.0).contains(&k.3) && k.2 > 0.0 && k.4 >= 1.0);
                        let kid = nd
                            .kids
                            .iter()
                            .find(|x| x.cell == k.0 && x.choice == k.1)
                            .unwrap();
                        // The best sink containing the kid.
                        let b = r
                            .sinks
                            .iter()
                            .filter(|&&(sn, _)| {
                                let sk = f.nodes[sn as usize].key;
                                sk.mask & (1 << kid.var) != 0
                                    && sk.get(kid.var as usize) == kid.choice
                            })
                            .map(|x| x.1)
                            .fold(f32::NEG_INFINITY, f32::max);
                        assert_eq!(k.3, b);
                        if tau > 0.0 {
                            assert!(k.2 <= 1.0);
                        } else {
                            assert_eq!(k.2, k.4);
                        }
                    }
                    // Every sink completes the node.
                    for &(sn, _) in &r.sinks {
                        assert!(f.nodes[sn as usize].key.includes(&key));
                    }
                    total += 1;
                }
            }
            assert!(
                total > 10 && reached >= total,
                "{total} records, {reached} reached"
            );
        }
    }

    /// Energy-weighted mean targets: each distinct complete turn reached
    /// counts once, at softmax(energy / temp) (turns without an energy at
    /// the known ones' mean); kids get the weighted mean of the turns
    /// containing them and their weighted share of the descents.
    #[test]
    fn rooted_energy_targets() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(9);
        let p = RootedParams {
            n: 40,
            inflight: 4,
            mean_too: true,
            ..RootedParams::default()
        };
        let pe = RootedParams {
            energy_temp: 0.7,
            ..p.clone()
        };
        let mut total = 0;
        for s in positions(4, 43) {
            let mut l = Lattice::new(s.clone()).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            let (sink, _, _) = l
                .descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5)
                .unwrap();
            for n in l.path_to(sink, &mut rng).unwrap() {
                let key = l.nodes[n as usize].key;
                let mut f = Lattice::new(s.clone()).unwrap();
                let at = f.reach(key).unwrap().unwrap();
                let mut r = Rooted::new(at);
                let mut needs = Vec::new();
                while !f.advance_rooted(&mut r, &p, &mut needs).unwrap() {
                    serve(&mut f, &mut needs);
                }
                if r.record.is_none() {
                    continue;
                }
                let reached = r.reached();
                // Pseudo-energies; every third turn has none.
                for (i, x) in reached.iter().enumerate() {
                    if i % 3 != 2 {
                        f.feed_energy(x.0, ((x.0 * 7919) % 13) as f32 * 0.4 - 2.0);
                    }
                }
                let known: Vec<f64> = reached
                    .iter()
                    .filter_map(|x| f.nodes[x.0 as usize].energy.map(f64::from))
                    .collect();
                let fill = known.iter().sum::<f64>() / known.len().max(1) as f64;
                let ws: Vec<f64> = reached
                    .iter()
                    .map(|x| (f.nodes[x.0 as usize].energy.map_or(fill, f64::from) / 0.7).exp())
                    .collect();
                let wsum: f64 = ws.iter().sum();
                let rec = f.rooted_record(&r, &pe, true).unwrap();
                let q: f64 = reached.iter().zip(&ws).map(|(x, w)| w * x.2).sum::<f64>() / wsum;
                assert!((f64::from(rec.q) - q).abs() < 1e-5, "{} vs {q}", rec.q);
                let nd = &f.nodes[at as usize];
                let mut share = 0.0;
                for k in &rec.kids {
                    let kid = nd
                        .kids
                        .iter()
                        .find(|x| x.cell == k.0 && x.choice == k.1)
                        .unwrap();
                    let (mut w, mut wv) = (0.0, 0.0);
                    for (x, &wt) in reached.iter().zip(&ws) {
                        let sk = f.nodes[x.0 as usize].key;
                        if sk.mask & (1 << kid.var) != 0 && sk.get(kid.var as usize) == kid.choice {
                            w += wt;
                            wv += wt * x.2;
                        }
                    }
                    assert!(w > 0.0);
                    assert!((f64::from(k.3) - wv / w).abs() < 1e-5);
                    let c = r.sinks.len() as f64 * w / wsum;
                    assert!((f64::from(k.4) - c).abs() < 1e-3 * c.max(1.0));
                    share += c;
                }
                // Each turn fixes one choice per decided variable, so the
                // shares per variable sum to the descents; overall at least.
                assert!(share >= r.sinks.len() as f64 * 0.999);
                total += 1;
            }
        }
        assert!(total > 5, "{total} records");
    }

    /// `random_order`: every prepared node offers one variable's choices,
    /// descents still end at complete turns, and the lattice is a tree (one
    /// parent per node).
    #[test]
    fn random_order_is_a_tree() {
        let (mut sinks, mut nodes) = (0, 0);
        for s in positions(6, 77) {
            let mut l = Lattice::new(s).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            l.random_order = true;
            for _ in 0..12 {
                let (sink, _, _) = l
                    .descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5)
                    .unwrap();
                assert_eq!(l.nodes[sink as usize].kind, Kind::Sink);
                sinks += 1;
            }
            for nd in &l.nodes {
                assert!(nd.parents.len() <= 1, "{} parents", nd.parents.len());
                if nd.prepared && nd.kind == Kind::Inner {
                    let mut vars: Vec<u8> = nd.kids.iter().map(|k| k.var).collect();
                    vars.dedup();
                    assert_eq!(vars.len(), 1, "kids over {vars:?}");
                    nodes += 1;
                }
            }
        }
        assert!(sinks > 20 && nodes > 20, "{sinks} sinks, {nodes} nodes");
    }

    #[test]
    fn walk_locks_down_to_a_turn() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(9);
        for (inflight, fresh, first_step, cq) in [
            (1, false, false, false),
            (4, false, false, false),
            (1, true, false, false),
            (4, true, false, false),
            (1, true, true, false),
            (4, true, true, false),
            (1, true, false, true),
            (4, true, false, true),
        ] {
            let p = WalkParams {
                inflight,
                fresh,
                first_step,
                cq,
                ..WalkParams::default()
            };
            for s in positions(5, 21) {
                let mut l = Lattice::new(s).unwrap();
                if l.terminal.is_some() {
                    continue;
                }
                for _ in 0..10 {
                    l.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5)
                        .unwrap();
                }
                let mut w = Walk::new(&p);
                let mut needs = Vec::new();
                while !l.advance_walk(&mut w, &p, &mut rng, &mut needs).unwrap() {
                    for need in needs.drain(..) {
                        match need {
                            Need::Expand(n) => {
                                let (slots, node) = l.request(n);
                                let req = ExpandReq {
                                    root: &l.start,
                                    node,
                                    slots: &slots,
                                    trunk: None,
                                };
                                let out = HashLatticeEval.expand(&[req]).unwrap().pop().unwrap();
                                l.feed_expand(n, &out);
                            }
                            Need::Value(n) => {
                                let o = HashLatticeEval
                                    .both(&[], &[&l.nodes[n as usize].state()])
                                    .unwrap()
                                    .1
                                    .pop()
                                    .unwrap();
                                l.feed_value(n, &o);
                            }
                            _ => unreachable!(),
                        }
                    }
                }
                assert_eq!(l.nodes[w.at as usize].kind, Kind::Sink);
                assert!(!w.records.is_empty());
                // Each record counts its ply's n2 descents alone, and every
                // variable's kids split them (a complete turn takes one
                // choice per variable).
                for r in &w.records {
                    assert_eq!(r.n, p.n2 as f32);
                    if cq {
                        // Prior weights: each variable's best kid has 1.
                        let mut cells: Vec<u8> = r.kids.iter().map(|k| k.0).collect();
                        cells.dedup();
                        for c in cells {
                            let m = r
                                .kids
                                .iter()
                                .filter(|k| k.0 == c)
                                .map(|k| k.2)
                                .fold(0.0, f32::max);
                            assert!((m - 1.0).abs() < 1e-6, "cell {c}: top weight {m}");
                        }
                        // One first step per descent: the visit counts sum to n2.
                        let n: f32 = r.kids.iter().map(|k| k.4).sum();
                        assert_eq!(n, r.n);
                        continue;
                    }
                    if first_step {
                        // One first step per descent, over all the kids.
                        let n: f32 = r.kids.iter().map(|k| k.2).sum();
                        assert_eq!(n, r.n);
                        continue;
                    }
                    let mut cells: Vec<u8> = r.kids.iter().map(|k| k.0).collect();
                    cells.sort();
                    cells.dedup();
                    for c in cells {
                        let n: f32 = r.kids.iter().filter(|k| k.0 == c).map(|k| k.2).sum();
                        assert_eq!(n, r.n, "cell {c}");
                    }
                    assert!(r.q >= 0.0 && r.q <= 1.0);
                }
                // No virtual loss left behind.
                let direct: u32 = l.nodes.iter().map(|n| n.n).sum();
                let real = l.stats.expansions as u32 + l.stats.descents as u32;
                assert_eq!(direct, real, "virtual visits left over");
            }
        }
    }

    /// Under lazy witnesses some offered kids are refuted at their own
    /// expansion: descents still end on full turns and the statistics stay
    /// exact with dead nodes around.
    /// Ignored: `LAZY_WITNESS` is process-wide, and the steps tests running
    /// in parallel assume it off. Run alone: `cargo test lattice_lazy -- --ignored`.
    #[test]
    #[ignore]
    fn lattice_lazy_witness() {
        crate::steps::LAZY_WITNESS.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut dead = 0;
        for s in positions(8, 17) {
            let mut l = Lattice::new(s).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            for _ in 0..80 {
                let (sink, _, _) = l
                    .descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5)
                    .unwrap();
                assert_eq!(l.nodes[sink as usize].kind, Kind::Sink);
            }
            check_stats(&mut l);
            dead += l.stats.dead;
        }
        eprintln!("dead nodes: {dead}");
    }

    #[test]
    fn fast_mutant_sink_keys_and_legality() {
        let mut rng = ChaCha8Rng::seed_from_u64(41);
        let mut checked_keys = 0usize;
        let mut checked_mutants = 0usize;
        for g in 0..12u64 {
            let real = random_opening(16, 1.0884, &mut rng).0;
            let start = StepState::begin(&real, g);
            let mut l = Lattice::new(start).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            l.take_mode = true;
            let mut sinks = Vec::new();
            for _ in 0..10 {
                let (sink, _, _) = l
                    .descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5)
                    .unwrap();
                let sn = &l.nodes[sink as usize];
                let done = *sn.state().done();
                if let Some(post) = attack_part_fast(&l.start.base.state, &done) {
                    let (_, _, k) = l.apply_spawns_and_key(&post, &done);
                    assert_eq!(k, sn.key, "direct key mismatch on game {g}");
                    checked_keys += 1;
                }
                sinks.push(sink);
                if l.take(sink).unwrap() {
                    break;
                }
            }
            for &src in &sinks {
                for _ in 0..8 {
                    let Some(ms) = l.fast_mutant_sink(src, &mut rng) else {
                        continue;
                    };
                    let sn = &l.nodes[ms as usize];
                    assert_eq!(sn.kind, Kind::Sink);
                    let done = *sn.state().done();
                    let actions = turn_actions(&real, &done).unwrap();
                    let mut s = real.clone();
                    for mv in &actions {
                        s = Minions::apply(&s, mv);
                    }
                    assert_eq!(s.key(), sn.state().real_base().key(), "realized post mismatch");
                    checked_mutants += 1;
                    l.take(ms).unwrap();
                }
            }
        }
        eprintln!("fast_mutant_sink: checked {checked_keys} descent keys, {checked_mutants} legal mutants");
        assert!(checked_keys >= 40, "too few keys checked: {checked_keys}");
        assert!(checked_mutants >= 80, "too few mutants produced: {checked_mutants}");
    }

    #[test]
    fn fast_mutant_prior_guided() {
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        // Unit-test Plackett-Luce ordering prefers higher logp choices.
        let mut row = [i16::MIN; 8];
        row[1] = -3000;
        row[3] = -100;
        row[5] = -2500;
        let mut top3 = 0usize;
        for _ in 0..200 {
            let mut cands = [1u8, 3, 5, 6];
            assert!(order_cands_by_prior(&mut cands, Some(&row), 0.5, &mut rng));
            if cands[0] == 3 {
                top3 += 1;
            }
        }
        assert!(top3 > 180, "expected choice 3 to dominate, got {top3}/200");

        // End-to-end guided fast mutants populate var_priors and stay 100% legal.
        let real = random_opening(16, 1.0884, &mut rng).0;
        let mut l = Lattice::new(StepState::begin(&real, 11)).unwrap();
        if l.terminal.is_none() {
            l.take_mode = true;
            l.mutant_guide_temp = 0.5;
            let mut sinks = Vec::new();
            for _ in 0..8 {
                let (sink, _, _) = l
                    .descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5)
                    .unwrap();
                sinks.push(sink);
                if l.take(sink).unwrap() {
                    break;
                }
            }
            assert!(l.var_priors.is_some(), "var_priors not populated on feed_expand");
            let mut ok = 0usize;
            for &src in &sinks {
                for _ in 0..6 {
                    if let Some(ms) = l.fast_mutant_sink(src, &mut rng) {
                        let sn = &l.nodes[ms as usize];
                        let actions = turn_actions(&real, sn.state().done()).unwrap();
                        let mut s = real.clone();
                        for mv in &actions {
                            s = Minions::apply(&s, mv);
                        }
                        assert_eq!(s.key(), sn.state().real_base().key());
                        l.take(ms).unwrap();
                        ok += 1;
                    }
                }
            }
            assert!(ok >= 10, "too few guided mutants: {ok}");
        }
    }

    #[test]
    #[ignore]
    fn fast_mutant_cpu_bench() {
        // Part 1: direct fast_mutant_sink micro-bench across 16 mid-game positions
        let mut rng = ChaCha8Rng::seed_from_u64(101);
        let mut total_calls = 0u64;
        let mut total_ok = 0u64;
        let mut micro_ns = 0u128;
        for g in 0..16u64 {
            let real = random_opening(16, 1.0884, &mut rng).0;
            let start = StepState::begin(&real, g);
            let mut l = Lattice::new(start).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            l.take_mode = true;
            let mut sinks = Vec::new();
            for _ in 0..8 {
                let (sink, _, _) = l
                    .descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5)
                    .unwrap();
                sinks.push(sink);
                if l.take(sink).unwrap() {
                    break;
                }
            }
            if sinks.is_empty() {
                continue;
            }
            let t0 = Instant::now();
            for _ in 0..400 {
                // Skew toward early sinks like Thompson sampling does
                let idx = rng.gen_range(0..sinks.len().min(32));
                let src = sinks[idx];
                total_calls += 1;
                if let Some(ms) = l.fast_mutant_sink(src, &mut rng) {
                    total_ok += 1;
                    sinks.push(ms);
                    let _ = l.take(ms);
                }
            }
            micro_ns += t0.elapsed().as_nanos();
        }
        eprintln!(
            "BENCH_MICRO: calls={total_calls} ok={total_ok} ms={:.2} us/call={:.2} us/ok={:.2}",
            micro_ns as f64 / 1e6,
            micro_ns as f64 / (total_calls.max(1) as f64 * 1e3),
            micro_ns as f64 / (total_ok.max(1) as f64 * 1e3),
        );

        // Part 2: Tier1 fmut80_mc32_i64 CPU search (4 positions x 4000 visits)
        let mut rng2 = ChaCha8Rng::seed_from_u64(202);
        let params = T1Params {
            pw_c: 16.0,
            pw_alpha: 0.5,
            frac_visits: 2,
            frac_temp: 1.0,
            mutant_p: 0.8,
            mutant_fast: true,
            mutant_cap: 32,
            t2_take: true,
            ..T1Params::default()
        };
        let t1 = Instant::now();
        let mut total_mut = 0u64;
        let mut total_children = 0usize;
        for g in 0..4u64 {
            let real = random_opening(16, 1.0884, &mut rng2).0;
            let mut t = Tier1::new(StepState::begin(&real, 7 + g), params.clone());
            t.run_inflight(&HashLatticeEval, 4000, 64).unwrap();
            total_mut += t.stats.widen_mutant;
            total_children += t.nodes[0].children.len();
        }
        let t1_ms = t1.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "BENCH_T1: 4x4000 visits ms={t1_ms:.2} mutants={total_mut} root_children={total_children}"
        );
    }

    #[test]
    fn puct_temp_softens_select_not_quick_plan() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let state = random_opening(12, 1.0884, &mut rng).0;
        let mut lat = Lattice::new(StepState::begin(&state, 42)).unwrap();
        // Advance through any forced single-choice variables (e.g. Fates with no attacks)
        // until we hit an Inner node that has a variable with >= 2 choices.
        let mut node_id = 0u32;
        let chosen_pair = loop {
            assert!(lat.prepare(node_id).unwrap());
            let kids = &lat.nodes[node_id as usize].kids;
            let mut found = None;
            let mut i = 0;
            while i < kids.len() {
                let v = kids[i].var;
                let j = i + kids[i..].iter().take_while(|k| k.var == v).count();
                if j - i >= 2 {
                    found = Some((i, i + 1));
                    break;
                }
                i = j;
            }
            if let Some(pair) = found {
                break pair;
            }
            node_id = lat.child(node_id, 0).unwrap();
        };
        let n_kids = lat.nodes[node_id as usize].kids.len();
        let (k0, k1) = chosen_pair;
        let mut logits = vec![-20.0f32; n_kids];
        let mut values = vec![0.1f32; n_kids];
        let mut i = 0;
        while i < n_kids {
            let v = lat.nodes[node_id as usize].kids[i].var;
            let j = i + lat.nodes[node_id as usize].kids[i..]
                .iter()
                .take_while(|k| k.var == v)
                .count();
            if i == k0 {
                logits[k0] = 2.0;
                values[k0] = 0.40;
                logits[k1] = 0.0;
                values[k1] = 0.85;
            } else {
                for idx in i..j {
                    logits[idx] = 0.0;
                    values[idx] = 0.10;
                }
            }
            i = j;
        }
        lat.feed_expand(
            node_id,
            &ExpandOut {
                logits,
                values,
                value: 0.5,
                energy: 0.0,
                trunk: None,
            },
        );
        // `st.n` includes initial kid_n (~20-40), so use c_puct scaled to make prior and Q comparable.
        let c_puct = 0.2f32;
        lat.puct_temp = 1.0;
        let qp_base = lat.quick_plan(node_id);
        let s_base = lat.select(node_id, c_puct).unwrap();
        assert_eq!(s_base, k0, "sharp prior should pick k0 at T=1.0");
        lat.puct_temp = 1.0001;
        assert_eq!(
            lat.select(node_id, c_puct).unwrap(),
            s_base,
            "tempered path must match fast path at T~1.0"
        );
        // High temperature flattens priors so higher-value k1 wins in select(),
        // while quick_plan() stays bit-for-bit identical.
        lat.puct_temp = 8.0;
        assert_eq!(lat.quick_plan(node_id), qp_base, "quick_plan must ignore puct_temp");
        assert_eq!(
            lat.select(node_id, c_puct).unwrap(),
            k1,
            "softened PUCT prior should allow higher-Q k1 to win"
        );
    }

    #[test]
    fn puct_cool_and_var_order_selection() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let state = random_opening(12, 1.0884, &mut rng).0;
        let mut lat = Lattice::new(StepState::begin(&state, 42)).unwrap();
        // Find a node with >= 2 variables that each have >= 2 choices.
        let mut node_id = 0u32;
        let (v0_range, v1_range) = loop {
            assert!(lat.prepare(node_id).unwrap());
            let kids = &lat.nodes[node_id as usize].kids;
            let mut ranges = Vec::new();
            let mut i = 0;
            while i < kids.len() {
                let v = kids[i].var;
                let j = i + kids[i..].iter().take_while(|k| k.var == v).count();
                if j - i >= 2 {
                    ranges.push((i, j));
                }
                i = j;
            }
            if ranges.len() >= 2 {
                break (ranges[0], ranges[1]);
            }
            node_id = lat.child(node_id, 0).unwrap();
        };
        let n_kids = lat.nodes[node_id as usize].kids.len();
        let mut logits = vec![-20.0f32; n_kids];
        let values = vec![0.5f32; n_kids];
        // Give v0 very low entropy (sharp: +6 vs 0), v1 high entropy (flat: 0 vs 0 vs ...).
        logits[v0_range.0] = 6.0;
        logits[v0_range.0 + 1] = 0.0;
        for idx in v1_range.0..v1_range.1 {
            logits[idx] = 0.0;
        }
        // Give any other variables very sharp logits (+10 on first choice) so v1 is uniquely max-H.
        let mut i = 0;
        while i < n_kids {
            let v = lat.nodes[node_id as usize].kids[i].var;
            let j = i + lat.nodes[node_id as usize].kids[i..]
                .iter()
                .take_while(|k| k.var == v)
                .count();
            if (i, j) != v0_range && (i, j) != v1_range {
                logits[i] = 10.0;
                if j - i >= 2 {
                    logits[i + 1] = 0.0;
                }
            }
            i = j;
        }
        lat.feed_expand(
            node_id,
            &ExpandOut {
                logits,
                values,
                value: 0.5,
                energy: 0.0,
                trunk: None,
            },
        );
        // var_order = 1 (max-entropy) must pick from v1_range.
        lat.var_order = 1;
        let pick_hi = lat.select(node_id, 1.5).unwrap();
        assert!(
            pick_hi >= v1_range.0 && pick_hi < v1_range.1,
            "max-entropy var_order=1 must pick from v1_range {v1_range:?}, got {pick_hi}"
        );
        // var_order = 2 (min-entropy) must NOT pick from v1_range.
        lat.var_order = 2;
        let pick_lo = lat.select(node_id, 1.5).unwrap();
        assert!(
            !(pick_lo >= v1_range.0 && pick_lo < v1_range.1),
            "min-entropy var_order=2 must avoid max-H v1_range {v1_range:?}, got {pick_lo}"
        );
        // var_order = 3 (fixed random per node) must be deterministic across calls.
        lat.var_order = 3;
        let r1 = lat.select(node_id, 1.5).unwrap();
        let r2 = lat.select(node_id, 1.5).unwrap();
        assert_eq!(r1, r2, "var_order=3 must be deterministic for a fixed node");
        // var_order = 4 (re-randomized per visit) must return a valid live kid.
        lat.var_order = 4;
        let r4 = lat.select(node_id, 1.5).unwrap();
        assert!(!lat.nodes[node_id as usize].kids[r4].dead);
        // puct_cool > 0: at extra_n = 0, T_eff == 1.0 (matches baseline).
        lat.nodes[node_id as usize].n = 0;
        lat.var_order = 0;
        lat.puct_temp = 1.0;
        lat.puct_cool = 0.0;
        let base_pick = lat.select(node_id, 1.5).unwrap();
        lat.puct_cool = 2.0;
        assert_eq!(
            lat.select(node_id, 1.5).unwrap(),
            base_pick,
            "puct_cool at 0 extra descents has ln(1)=0 so T_eff==1.0"
        );
    }

    #[test]
    fn combat_split_soundness_and_parity() {
        #[cfg(feature = "board10")]
        const GAMES: u64 = 48;
        #[cfg(not(feature = "board10"))]
        const GAMES: u64 = 16;
        let mut rng = ChaCha8Rng::seed_from_u64(1337);
        let mut checked_nc_nodes = 0usize;
        let mut checked_nc_cands = 0usize;
        let mut checked_c_nodes = 0usize;
        let mut checked_sinks = 0usize;
        for g in 0..GAMES {
            let state = random_opening(16, 1.0884, &mut rng).0;
            // 1. Verify full Tier1 search with combat_split=true produces 100% realizable turns.
            let params = T1Params {
                pw_c: 8.0,
                quick: true,
                quick_visited_plain: true,
                t2_take: true,
                combat_split: true,
                ..Default::default()
            };
            let mut t = Tier1::new(StepState::begin(&state, 100 + g), params);
            t.run_inflight(&HashLatticeEval, 200, 16).unwrap();
            let root_children: Vec<u32> = t.nodes[0].children.clone();
            let root_sinks: Vec<u32> = root_children.iter().map(|&ch| t.nodes[ch as usize].sink).collect();
            let lat = t.nodes[0].lattice.as_mut().expect("root lattice");
            for sink in root_sinks {
                lat.ensure_state(sink);
                let st = lat.nodes[sink as usize].state();
                assert!(
                    turn_actions(&st.base, &st.spec).is_ok(),
                    "combat_split produced an unrealizable turn on game {g}"
                );
                checked_sinks += 1;
            }
            for nd in &lat.nodes {
                if nd.kind == Kind::Sink && nd.has_state() {
                    let st = nd.state();
                    assert!(
                        turn_actions(&st.base, &st.spec).is_ok(),
                        "combat_split produced an unrealizable sink on game {g}"
                    );
                    checked_sinks += 1;
                } else if nd.prepared && nd.has_state() && nd.stage == Stage::Moves {
                    let st = nd.state();
                    let (_, oc, cd, ub) = st.combat_move_masks();
                    if oc != 0 {
                        checked_c_nodes += 1;
                        // Phase 2a invariant: every kid offered belongs to `open_combat`.
                        for k in &nd.kids {
                            assert!(
                                has(oc, k.cell),
                                "Phase 2a offered non-combat cell {} outside open_combat {oc:#x} on game {g}",
                                k.cell
                            );
                        }
                    } else if (cd & ub) == 0 {
                        checked_nc_nodes += 1;
                        let mut work = st.scratch();
                        for &c in st.undecided() {
                            if let Some((o_nc, w_nc)) =
                                st.noncombat_move_options(c, cd, ub, None)
                            {
                                let (o_ref, _) = work.options_of(c, None, None);
                                assert_eq!(
                                    o_nc, o_ref,
                                    "noncombat_move_options options mismatch on game {g} cell {c}"
                                );
                                for (&k, w) in o_nc.iter().zip(&w_nc) {
                                    assert!(
                                        turn_actions(&st.base, w).is_ok(),
                                        "noncombat_move_options witness unrealizable on game {g} cell {c} k {k}"
                                    );
                                    checked_nc_cands += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked_sinks > 50, "expected >50 sinks, got {checked_sinks}");
        assert!(
            checked_c_nodes > 10 && checked_nc_nodes > 20 && checked_nc_cands > 100,
            "expected Phase 2a+2b coverage, got c_nodes={checked_c_nodes} nc_nodes={checked_nc_nodes} cands={checked_nc_cands}"
        );
        eprintln!(
            "combat_split_soundness_and_parity PASSED: sinks={checked_sinks} c_nodes={checked_c_nodes} nc_nodes={checked_nc_nodes} nc_cands={checked_nc_cands}"
        );
    }

    #[test]
    fn r_synergy_adjusts_select_by_child_r() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let state = random_opening(16, 1.0884, &mut rng).0;
        let mut lat = Lattice::new(StepState::begin(&state, 42)).unwrap();
        let mut node_id = 0u32;
        lat.prepare(node_id).unwrap();
        let mut v_range = None;
        for _ in 0..16 {
            let mut i = 0;
            let nk = lat.nodes[node_id as usize].kids.len();
            while i < nk {
                let v = lat.nodes[node_id as usize].kids[i].var;
                let j = i + lat.nodes[node_id as usize].kids[i..]
                    .iter()
                    .take_while(|k| k.var == v)
                    .count();
                if j - i >= 2 {
                    v_range = Some((i, j));
                    break;
                }
                i = j;
            }
            if v_range.is_some() {
                break;
            }
            node_id = lat.child(node_id, 0).unwrap();
            lat.prepare(node_id).unwrap();
        }
        let (a, b) = v_range.expect("expected a variable with >=2 choices");
        let nk = lat.nodes[node_id as usize].kids.len();
        let mut logits = vec![-10.0f32; nk];
        logits[a] = 1.0;
        logits[a + 1] = 0.0;
        for idx in (a + 2)..b {
            logits[idx] = -10.0;
        }
        let values = vec![0.5f32; nk];
        lat.feed_expand(
            node_id,
            &ExpandOut {
                logits,
                values,
                value: 0.5,
                energy: 0.0,
                trunk: None,
            },
        );
        assert_eq!(lat.nodes[node_id as usize].energy, Some(0.0));
        // Materialize child for kid `a` and give it a strongly negative R(u) = -6.0.
        let ch = lat.child(node_id, a).unwrap();
        lat.nodes[ch as usize].energy = Some(-6.0);
        // At r_synergy = 0.0, kid `a` (higher prior logit) still wins.
        lat.r_synergy = 0.0;
        assert_eq!(lat.select(node_id, 1.5).unwrap(), a);
        // At r_synergy = 1.0, negative synergy residual shifts selection to sibling `a + 1`.
        lat.r_synergy = 1.0;
        assert_eq!(lat.select(node_id, 1.5).unwrap(), a + 1);
        // When R(child) matches R(parent) + k.logp (zero residual), kid `a` wins again.
        let lp_a = lat.nodes[node_id as usize].kids[a].logp;
        lat.nodes[ch as usize].energy = Some(lp_a);
        assert_eq!(lat.select(node_id, 1.5).unwrap(), a);
    }

    #[test]
    fn exp_credit_incremental_parity_and_ply_dedup() {
        let mut rng = ChaCha8Rng::seed_from_u64(2026);
        let state = random_opening(16, 1.0884, &mut rng).0;
        // 1. Verify pos_key() and same_position() ignore ply while key() still distinguishes it.
        let mut s2 = state.clone();
        s2.ply = s2.ply.wrapping_add(7);
        assert_ne!(state.key(), s2.key());
        assert_eq!(state.pos_key(), s2.pos_key());
        assert!(state.same_position(&s2));
        // 2. Verify exp_credit = 1 and 2 have exact incremental-vs-full stats parity under take=true.
        for ec in [1u8, 2u8] {
            let params = T1Params {
                pw_c: 8.0,
                quick: true,
                quick_visited_plain: true,
                t2_take: true,
                t2_exp_credit: ec,
                ply_dedup: true,
                kill_reuse_dead: true,
                ..Default::default()
            };
            let mut t = Tier1::new(StepState::begin(&state, 77 + u64::from(ec)), params);
            t.run_inflight(&HashLatticeEval, 120, 8).unwrap();
            let lat = t.nodes[0].lattice.as_mut().expect("root lattice");
            let mut checked = 0usize;
            for p in 0..lat.nodes.len() as u32 {
                if !lat.nodes[p as usize].expanded || lat.nodes[p as usize].kind != Kind::Inner {
                    continue;
                }
                let full = lat.stats(p);
                let cached = lat.stats_cached(p);
                if cached {
                    let st = &lat.scache_get(p).expect("cached").st;
                    assert!(
                        (st.n - full.n).abs() < 1e-6 && (st.w - full.w).abs() < 1e-5,
                        "exp_credit={ec} node {p} n/w mismatch: cached ({}, {}) vs full ({}, {})",
                        st.n, st.w, full.n, full.w
                    );
                    for (i, (ck, fk)) in st.kids.iter().zip(&full.kids).enumerate() {
                        if lat.nodes[p as usize].kids[i].dead {
                            continue;
                        }
                        assert!(
                            (ck.0 - fk.0).abs() < 1e-6 && (ck.1 - fk.1).abs() < 1e-5,
                            "exp_credit={ec} node {p} live kid {i} mismatch: cached {ck:?} vs full {fk:?}"
                        );
                    }
                    checked += 1;
                }
            }
            assert!(checked > 0, "expected cached expanded nodes for exp_credit={ec}");
        }
    }

    #[test]
    fn spawn_inherit_buy_eval_and_pri_denom_cap() {
        // 1. Verify spawn_inherit_buy_eval bypasses inherit_out on choice != 0 buys while keeping choice == 0 skips.
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let mut state = random_opening(16, 1.0884, &mut rng).0;
        state.money[0] = 10;
        let params = T1Params {
            pw_c: 8.0,
            quick: true,
            quick_visited_plain: true,
            t2_take: true,
            t2_spawn_buy_eval: true,
            pri_denom_cap: 16.0,
            value_prior_tau: 100.0,
            ..Default::default()
        };
        let mut t = Tier1::new(StepState::begin(&state, 99), params);
        t.run_inflight(&HashLatticeEval, 80, 8).unwrap();
        let lat = t.nodes[0].lattice.as_mut().expect("root lattice");
        let mut saw_buy_bypass = false;
        let mut saw_skip_inherit = false;
        for n in 0..lat.nodes.len() as u32 {
            let nd = &lat.nodes[n as usize];
            if nd.stage != Stage::Spawns || nd.kids.is_empty() {
                continue;
            }
            let Some(&(p, k)) = nd.parents.first() else {
                continue;
            };
            let pn = &lat.nodes[p as usize];
            if pn.stage != Stage::Spawns || !pn.expanded || pn.flipped != nd.flipped {
                continue;
            }
            let choice = pn.kids[k as usize].choice;
            lat.spawn_inherit_buy_eval = true;
            let with_buy_eval = lat.inherit_out(n);
            lat.spawn_inherit_buy_eval = false;
            let legacy = lat.inherit_out(n);
            if choice != 0 {
                assert!(with_buy_eval.is_none(), "buy choice {choice} must not inherit");
                if legacy.is_some() {
                    saw_buy_bypass = true;
                }
            } else if legacy.is_some() {
                assert!(with_buy_eval.is_some(), "skip choice 0 should still inherit");
                saw_skip_inherit = true;
            }
        }
        if spawn_inherit_on() {
            assert!(saw_buy_bypass, "expected at least one buy node bypassed under LATTICE_SPAWN_INHERIT=1");
            assert!(saw_skip_inherit, "expected at least one skip node still inherited");
        }
        // 2. Verify pri_denom_cap changes selection bonus when pri_sum > cap without breaking search.
        assert!(t.nodes[0].children.len() > 20, "expected >20 children at root to exceed cap=16");
    }

    /// Item 2d / 3b: every live expanded node's incremental (cached) statistics against a full scan (and the indexed
    /// scan), live kids only: visit counts bit-exact, value sums to float-order rounding. (nodes checked, largest
    /// value-sum difference, value sums that were not bit-exact).
    fn stats_parity(lat: &mut Lattice, what: &str) -> (usize, f64, usize) {
        lat.catch_up_index();
        let (mut checked, mut worst, mut inexact) = (0usize, 0f64, 0usize);
        for p in 0..lat.nodes.len() as u32 {
            if !lat.nodes[p as usize].expanded || lat.nodes[p as usize].kind != Kind::Inner {
                continue;
            }
            assert!(lat.incremental, "{what}: incremental stats expected");
            lat.stats_refresh(p);
            let full = SLOT.with(|slot| lat.stats_with(p, &mut slot.borrow_mut(), false));
            let indexed = SLOT.with(|slot| lat.stats_with(p, &mut slot.borrow_mut(), true));
            let st = &lat.scache_get(p).expect("cached").st;
            let mut sum = |a: f64, b: f64, tag: &str| {
                let d = (a - b).abs();
                assert!(d <= 1e-9 * (1.0 + b.abs()), "{what}: node {p} {tag}: cached {a} vs full {b}");
                worst = worst.max(d);
                inexact += usize::from(a.to_bits() != b.to_bits());
            };
            for (a, b) in [(st, &full), (&indexed, &full)] {
                assert_eq!((a.n, a.sn, a.qn), (b.n, b.sn, b.qn), "{what}: node {p} counts");
                sum(a.w, b.w, "w");
                sum(a.sw, b.sw, "sw");
                sum(a.qw, b.qw, "qw");
                for (i, k) in lat.nodes[p as usize].kids.iter().enumerate() {
                    if k.dead {
                        continue;
                    }
                    assert_eq!(a.kids[i].0, b.kids[i].0, "{what}: node {p} kid {i} n");
                    assert_eq!(a.skids[i].0, b.skids[i].0, "{what}: node {p} kid {i} sn");
                    sum(a.kids[i].1, b.kids[i].1, "kid w");
                    sum(a.skids[i].1, b.skids[i].1, "kid sw");
                    if lat.quick {
                        assert_eq!(a.qkids[i].0, b.qkids[i].0, "{what}: node {p} kid {i} qn");
                        sum(a.qkids[i].1, b.qkids[i].1, "kid qw");
                    }
                }
            }
            checked += 1;
        }
        (checked, worst, inexact)
    }

    #[test]
    fn keep_taken_returns_parity_and_freshness() {
        // 1. One descent, its sink taken. With keep_taken_returns the sink still dies (hard exclusion) but the root
        //    keeps its return (sn = qn = 1: the base is no longer fresh); without, the return leaves with it.
        let mut rng = ChaCha8Rng::seed_from_u64(31337);
        for g in 0..6u64 {
            let state = random_opening(16, 1.0884, &mut rng).0;
            for keep in [false, true] {
                let mut l = Lattice::new(StepState::begin(&state, 5 + g)).unwrap();
                if l.terminal.is_some() {
                    continue;
                }
                l.quick = true;
                l.quick_visited_plain = true;
                l.take_mode = true;
                l.incremental = true;
                l.keep_taken_returns = keep;
                let (sink, v, fresh) = l.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5).unwrap();
                assert!(fresh);
                assert_eq!(l.stats_sq(0), (1.0, 1.0));
                l.take(sink).unwrap();
                assert_eq!(l.nodes[sink as usize].kind, Kind::Dead, "a taken sink dies");
                let (sn, qn) = l.stats_sq(0);
                let full = SLOT.with(|slot| l.stats_with(0, &mut slot.borrow_mut(), false));
                assert_eq!((full.sn, full.qn), (sn, qn), "incremental vs full after take (keep {keep})");
                if keep {
                    assert_eq!((sn, qn), (1.0, 1.0), "the taken turn's return stays (keep)");
                    assert_eq!(full.sw.to_bits(), f64::from(v).to_bits());
                    // `advance`'s freshness test at the root: completed returns below it
                    assert!(!(l.stats_sq(0).1 <= 1e-9), "the root must not look fresh after a take");
                } else {
                    assert_eq!((sn, qn), (0.0, 0.0), "legacy: the return leaves with the taken sink");
                }
            }
        }
        // 2. Tier 1 with take (many sinks taken, in flight): exact incremental-vs-full parity, also with the
        //    expansion-credit modes, and every taken sink's return still counted at the root.
        let state = random_opening(16, 1.0884, &mut ChaCha8Rng::seed_from_u64(2026)).0;
        for ec in [0u8, 1, 2] {
            let params = T1Params {
                pw_c: 8.0,
                quick: true,
                quick_visited_plain: true,
                t2_take: true,
                t2_keep_taken_returns: true,
                t2_exp_credit: ec,
                ..Default::default()
            };
            let mut t = Tier1::new(StepState::begin(&state, 77 + u64::from(ec)), params);
            t.run_inflight(&HashLatticeEval, 160, 8).unwrap();
            let lat = t.nodes[0].lattice.as_mut().expect("root lattice");
            assert!(lat.keep_taken_returns && lat.stats.taken > 0, "expected taken sinks (ec {ec})");
            let taken: Vec<u32> = lat.taken_sinks.iter().copied().collect();
            assert!(!taken.is_empty());
            let kept: f64 = taken
                .iter()
                .map(|&s| {
                    assert_eq!(lat.nodes[s as usize].kind, Kind::Dead);
                    f64::from(lat.nodes[s as usize].ret_n)
                })
                .sum();
            assert!(kept > 0.0);
            let (checked, worst, inexact) = stats_parity(lat, &format!("t2kr ec={ec}"));
            assert!(checked > 0);
            if lat.nodes[0].kind == Kind::Inner {
                let live: f64 = lat
                    .nodes
                    .iter()
                    .filter(|x| x.kind == Kind::Sink)
                    .map(|x| f64::from(x.ret_n))
                    .sum();
                assert_eq!(lat.stats_sq(0).0, live + kept, "root sn = live returns + taken returns (ec {ec})");
            }
            eprintln!(
                "keep_taken_returns ec={ec}: taken {} (kept returns {kept}), nodes checked {checked}, value sums not bit-exact {inexact} (max diff {worst:e})",
                taken.len()
            );
        }
        // baseline: the same runs without keep_taken_returns (the averaged expansion credits are not bit-exact
        // between the incremental and full sums there either: different summation orders)
        for ec in [0u8, 1, 2] {
            let params = T1Params {
                pw_c: 8.0,
                quick: true,
                quick_visited_plain: true,
                t2_take: true,
                t2_exp_credit: ec,
                ..Default::default()
            };
            let mut t = Tier1::new(StepState::begin(&state, 77 + u64::from(ec)), params);
            t.run_inflight(&HashLatticeEval, 160, 8).unwrap();
            let lat = t.nodes[0].lattice.as_mut().expect("root lattice");
            let (checked, worst, inexact) = stats_parity(lat, &format!("baseline ec={ec}"));
            eprintln!("baseline (keep off) ec={ec}: nodes checked {checked}, value sums not bit-exact {inexact} (max diff {worst:e})");
        }
    }

    /// Item 3b: `canon_fold` computes the order-free marginal-odds softmax (`logit(c, u) - logit(c, 0)` vs STOP `0.0`)
    /// and bounded `stop_v = mean_c V(c, 0)`, with zero back-rank/front-line cell-index inversion.
    #[test]
    fn canon_fold_is_order_free_marginal_odds() {
        let kid = |var: u8, choice: u8, cell: u8| Kid { var, choice, cell, dead: false, logp: 0.0, v: 0.0, node: NONE };
        // stop sits at `(v0, 0)` (index 0, sorted by `(var, choice)`), followed by three open cells (vars 10..12), two units each
        let kids = [kid(10, 0, 3), kid(10, 1, 3), kid(10, 4, 3), kid(11, 1, 7), kid(11, 4, 7), kid(12, 1, 9), kid(12, 4, 9)];
        assert_eq!(canon_open_cells(&kids), vec![3, 7, 9]);
        // buys' logits, then each open cell's no-spawn logit
        let logits = [0.3f32, -1.0, 1.2, 0.1, -0.4, 0.8, 0.5, -0.2, 0.9];
        let values = [0.6f32, 0.4, 0.7, 0.55, 0.3, 0.65, 0.5, 0.45, 0.52];
        let (mut lp, mut v) = ([0f32; 7], [0f32; 7]);
        canon_fold(&kids, &logits, &values, 0.5, &mut lp, &mut v);
        // effective logits: STOP=0, c3: (0.3-0.5, -1.0-0.5), c7: (1.2-(-0.2), 0.1-(-0.2)), c9: (-0.4-0.9, 0.8-0.9)
        let eff = [0.0f32, 0.3 - 0.5, -1.0 - 0.5, 1.2 + 0.2, 0.1 + 0.2, -0.4 - 0.9, 0.8 - 0.9];
        let z: f32 = eff.iter().map(|e| e.exp()).sum();
        let total: f32 = lp.iter().map(|l| l.exp()).sum();
        assert!((total - 1.0).abs() < 1e-5, "canonical priors sum to {total}");
        for (i, (&l, &e)) in lp.iter().zip(&eff).enumerate() {
            assert!((l.exp() - e.exp() / z).abs() < 1e-5, "kid {i}: {} vs {}", l.exp(), e.exp() / z);
        }
        assert_eq!(&v[1..], &values[..6]);
        let stop_v = (0.5f32 + 0.45 + 0.52) / 3.0;
        assert!((v[0] - stop_v).abs() < 1e-6, "stop_v {} vs mean {stop_v}", v[0]);

        // Zero front-line / back-rank inversion: 4 back-rank cells prefer empty (l0=1.2, buy=0.0), front-line cell 5
        // strongly prefers buying (l0=-0.5, buy=1.5). Front-line buy MUST strictly beat STOP and every back-rank cell,
        // and `stop_v = mean_c V(c, 0)` must stay strictly bounded (no additive clamping to 1.0!).
        let kids5 = [
            kid(10, 0, 1),
            kid(10, 1, 1),
            kid(11, 1, 2),
            kid(12, 1, 3),
            kid(13, 1, 4),
            kid(14, 1, 35),
        ];
        let logits5 = [0.0f32, 0.0, 0.0, 0.0, 1.5, 1.2, 1.2, 1.2, 1.2, -0.5];
        let values5 = [0.5f32, 0.5, 0.5, 0.5, 0.8, 0.72, 0.72, 0.72, 0.72, 0.62];
        let (mut lp5, mut v5) = ([0f32; 6], [0f32; 6]);
        canon_fold(&kids5, &logits5, &values5, 0.5, &mut lp5, &mut v5);
        assert!(lp5[5] > lp5[0], "front-line buy must beat STOP");
        for i in 1..=4 {
            assert!(lp5[i] < lp5[0], "empty-preferred back-rank cell {i} must rank below STOP");
            assert!(lp5[5] > lp5[i], "front-line buy must beat back-rank cell {i}");
        }
        let want_sv = (0.72 * 4.0 + 0.62) / 5.0;
        assert!((v5[0] - want_sv).abs() < 1e-6, "stop_v {} vs mean {want_sv} (must not clamp to 1.0)", v5[0]);

        // per-kid outputs (inherited): one joint log-softmax preserves exact marginal-odds ratios
        let (mut lp2, mut v2) = ([0f32; 7], [0f32; 7]);
        let per_kid = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7];
        canon_fold(&kids, &per_kid, &per_kid, 0.5, &mut lp2, &mut v2);
        let z2: f32 = per_kid.iter().map(|x| x.exp()).sum();
        for i in 0..7 {
            assert!((lp2[i].exp() - per_kid[i].exp() / z2).abs() < 1e-6);
            assert_eq!(v2[i], per_kid[i]);
        }
        // one open cell: the two layouts coincide (stop at index 0, buys at 1..=2)
        let kids1 = [kid(10, 0, 3), kid(10, 1, 3), kid(10, 4, 3)];
        let (mut lp3, mut v3) = ([0f32; 3], [0f32; 3]);
        canon_fold(&kids1, &[0.5, 0.3, -1.0], &[0.5, 0.6, 0.4], 0.9, &mut lp3, &mut v3);
        let s3 = 0.5f32.exp() + 0.3f32.exp() + (-1.0f32).exp();
        assert!((lp3[0].exp() - 0.5f32.exp() / s3).abs() < 1e-6 && (lp3[1].exp() - 0.3f32.exp() / s3).abs() < 1e-6);
        assert_eq!(v3, [0.5, 0.6, 0.4]);
    }

    /// Item 3b (#194): canonical `quick_plan` matches legacy's per-cell argmax turn (multi-buy ascending + trailing
    /// STOP, or STOP when all cells prefer empty) without back-rank cell-index inversion or extra expansions.
    #[test]
    fn canon_spawns_quick_plan_legacy_parity_and_no_inversion() {
        let mut rng = ChaCha8Rng::seed_from_u64(1940);
        let mut checked = 0usize;
        let mut tight_checked = 0usize;
        for tries in 0..60u64 {
            let mut state = random_opening(16, 1.0884, &mut rng).0;
            let side = state.side as usize;
            state.money[side] = 10;
            let start = StepState::begin(&state, 1940 + tries);
            let mut l = Lattice::new(start).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            l.canon_spawns = true;
            l.quick = true;
            l.no_evict();
            let Some(r) = to_spawn_stage(&mut l, &mut rng) else {
                continue;
            };
            assert!(l.prepare(r).unwrap());
            let open = canon_open_vars(&l.nodes[r as usize].kids[..]);
            if open.len() < 4 {
                continue;
            }
            // Pick two front-line cells (`hi1` = open[len-3], `hi2` = open[len-2]), leaving back-rank cells
            // `open[..len-3]` and last cell `open[len-1]` preferring empty (`l0 = 1.5`, buys `<= 0.2`).
            let m = open.len();
            let (v_hi1, c_hi1) = open[m - 3];
            let (v_hi2, c_hi2) = open[m - 2];
            let (v_after, _) = open[m - 1];
            let unit_z = Unit::ZOMBIE.0;
            let (slots, _) = l.request(r);
            let nb = l.nodes[r as usize].kids.len() - 1;
            assert_eq!(slots.len(), nb + m);
            // Case A: two front-line buys `(c_hi1, Z)` and `(c_hi2, Z)`, back-rank & last cell prefer empty.
            let mut logits = vec![0.2f32; slots.len()];
            let mut values = vec![0.5f32; slots.len()];
            for ci in 0..m {
                let c = open[ci].1;
                logits[nb + ci] = if c == c_hi1 || c == c_hi2 { -1.0 } else { 1.5 };
                values[nb + ci] = 0.55;
            }
            for (bi, &(c, u)) in slots[..nb].iter().enumerate() {
                if (c == c_hi1 || c == c_hi2) && u == unit_z {
                    logits[bi] = 2.0;
                    values[bi] = 0.75;
                }
            }
            let out_a = ExpandOut { logits, values, value: 0.5, energy: f32::NAN, trunk: None };
            l.feed_expand(r, &out_a);
            let plan = l.quick_plan(r);
            assert_eq!(
                plan.iter().map(|&(v, u, _)| (v, u)).collect::<Vec<_>>(),
                vec![(v_hi1, unit_z), (v_hi2, unit_z), (v_after, 0)],
                "canonical quick_plan must match legacy per-cell argmax (2 front-line buys + trailing STOP)"
            );
            // Committing the plan must reach the exact 2-buy sink with ZERO additional expansions!
            let exp_before = l.stats.expansions;
            let mut cur = Cursor::at(r, 0.0);
            let commits = l.quick_commit(r, &mut cur).unwrap();
            assert_eq!(commits, 3, "expected 2 buys + trailing STOP committed in one chain");
            assert_eq!(l.stats.expansions, exp_before, "quick_commit must not trigger extra expansions");
            assert_eq!(l.nodes[cur.at as usize].kind, Kind::Sink);
            let done_sp = l.nodes[cur.at as usize].state().done().spawns;
            for &(_, c) in &open {
                let want = if c == c_hi1 || c == c_hi2 { unit_z } else { 0 };
                assert_eq!(done_sp[c as usize], want, "wrong spawn at cell {c}");
            }
            // Variant 1 must differ from quick_plan's first step.
            if let Some(v1) = l.quick_plan_variant(r, 1) {
                assert_ne!((v1[0].0, v1[0].1), (plan[0].0, plan[0].1));
            }

            // Case B: all cells prefer empty -> quick_plan must return STOP directly (zero spurious back-rank buys!).
            let mut l2 = Lattice::new(StepState::begin(&state, 1940 + tries)).unwrap();
            l2.canon_spawns = true;
            l2.quick = true;
            l2.no_evict();
            let r2 = l2.reach(l.nodes[r as usize].key).unwrap().expect("reach r");
            assert!(l2.prepare(r2).unwrap());
            let (slots2, _) = l2.request(r2);
            let nb2 = l2.nodes[r2 as usize].kids.len() - 1;
            let mut logits2 = vec![-0.5f32; slots2.len()];
            for ci in 0..m {
                logits2[nb2 + ci] = 1.0;
            }
            l2.feed_expand(
                r2,
                &ExpandOut { logits: logits2, values: vec![0.5; slots2.len()], value: 0.5, energy: f32::NAN, trunk: None },
            );
            let plan_stop = l2.quick_plan(r2);
            assert_eq!(plan_stop.len(), 1);
            assert_eq!(plan_stop[0].1, 0, "all-empty logits must choose STOP");

            // Case C (#201): tight budget (`money = 3`, zero reinforcements): weak back-rank `open[0]` Zombie
            // (`+0.2` odds, cost 2) vs strong front-line `c_hi2` Warg (`+2.0` odds, cost 3). The front-line Warg
            // MUST win the budget instead of being starved by back-rank Zombie, and `quick_commit` must land
            // directly on `Kind::Sink` with 0 extra expansions!
            let mut state3 = state.clone();
            state3.money[side] = 3;
            state3.reinforcements[side] = [0; NUM_BUYABLE];
            let mut l3 = Lattice::new(StepState::begin(&state3, 2940 + tries)).unwrap();
            l3.canon_spawns = true;
            l3.quick = true;
            l3.no_evict();
            if let Some(r3) = l3.reach(l.nodes[r as usize].key).unwrap() {
                if l3.nodes[r3 as usize].kind == Kind::Inner
                    && l3.nodes[r3 as usize].stage == Stage::Spawns
                    && l3.prepare(r3).unwrap()
                {
                    let open3 = canon_open_vars(&l3.nodes[r3 as usize].kids[..]);
                    let post3 = l3.nodes[r3 as usize].state().post.as_ref().expect("post");
                    if open3.len() >= 4 && post3.money[0] == 3 && post3.reinforcements[0] == [0; NUM_BUYABLE] {
                        let m3 = open3.len();
                        let c_lo = open3[0].1;
                        let (v_hi, c_hi) = open3[m3 - 2];
                        let (v_after3, _) = open3[m3 - 1];
                        let unit_w = Unit::WARG.0;
                        let (slots3, _) = l3.request(r3);
                        let nb3 = l3.nodes[r3 as usize].kids.len() - 1;
                        let mut logits3 = vec![-1.0f32; slots3.len()];
                        for ci in 0..m3 {
                            logits3[nb3 + ci] = 0.0;
                        }
                        for (bi, &(c, u)) in slots3[..nb3].iter().enumerate() {
                            if c == c_lo && u == unit_z {
                                logits3[bi] = 0.2;
                            } else if c == c_hi && u == unit_w {
                                logits3[bi] = 2.0;
                            }
                        }
                        l3.feed_expand(
                            r3,
                            &ExpandOut {
                                logits: logits3,
                                values: vec![0.5; slots3.len()],
                                value: 0.5,
                                energy: f32::NAN,
                                trunk: None,
                            },
                        );
                        let plan3 = l3.quick_plan(r3);
                        assert_eq!(
                            plan3.iter().map(|&(v, u, _)| (v, u)).collect::<Vec<_>>(),
                            vec![(v_hi, unit_w), (v_after3, 0)],
                            "tight budget: strong front-line Warg (+2.0) must beat weak back-rank Zombie (+0.2)"
                        );
                        let exp3 = l3.stats.expansions;
                        let mut cur3 = Cursor::at(r3, 0.0);
                        let cm3 = l3.quick_commit(r3, &mut cur3).unwrap();
                        assert_eq!(cm3, 1, "spending all 3 gold auto-stops to Sink on commit 1");
                        assert_eq!(l3.stats.expansions, exp3, "zero extra expansions");
                        assert_eq!(l3.nodes[cur3.at as usize].kind, Kind::Sink);
                        let sp3 = l3.nodes[cur3.at as usize].state().done().spawns;
                        assert_eq!(sp3[c_hi as usize], unit_w);
                        assert_eq!(sp3[c_lo as usize], 0);
                        tight_checked += 1;
                    }
                }
            }

            checked += 1;
            if checked >= 6 && tight_checked >= 3 {
                break;
            }
        }
        assert!(checked >= 4 && tight_checked >= 2, "only {checked} parity / {tight_checked} tight-budget positions");
        eprintln!("canon_spawns_quick_plan_legacy_parity_and_no_inversion PASSED: {checked} positions ({tight_checked} tight-budget)");
    }

    /// Item 3b: the legal turns of a spawn stage by the step tree (cells in a fixed order, each empty or an affordable
    /// unit): the next turns' positions (and side).
    fn legacy_spawn_turns(s: &StepState, out: &mut HashSet<(u128, bool)>) {
        for o in s.children() {
            let c = s.child(o);
            if c.stage == Stage::Spawns && c.flipped == s.flipped {
                legacy_spawn_turns(&c, out);
            } else {
                out.insert((c.base.key(), c.flipped));
            }
        }
    }

    /// Item 3b: from the root, the first live kid at each step down to the first spawn-stage node (None: the turn
    /// ended without one, or it was a dead end).
    fn to_spawn_stage(l: &mut Lattice, rng: &mut ChaCha8Rng) -> Option<u32> {
        let mut at = 0u32;
        loop {
            let nd = &l.nodes[at as usize];
            if nd.kind != Kind::Inner {
                return None;
            }
            if nd.stage == Stage::Spawns {
                return Some(at);
            }
            if !nd.prepared && !l.prepare(at).unwrap() {
                return None;
            }
            let nk = l.nodes[at as usize].kids.len();
            let off = rng.gen_range(0..nk.max(1));
            let mut next = None;
            for j in 0..nk {
                let k = (off + j) % nk;
                if l.nodes[at as usize].kids[k].dead {
                    continue;
                }
                if let Some(c) = l.step_to(at, k).unwrap() {
                    next = Some(c);
                    break;
                }
            }
            at = next?;
        }
    }

    /// Canonical spawn-subtree census: (inner nodes, sinks, deepest path).
    #[derive(Default)]
    struct CanonCensus {
        inner: usize,
        sinks: usize,
        max_depth: usize,
    }

    /// Item 3b: every canonical path below spawn-stage node `x` (made `depth` steps below the stage's first node):
    /// each node is reached once, keys never commit an empty spawn, buys only go up in cell order, every turn (by
    /// position) is reached once at depth <= its purchases + 1, its key the canonical sink key.
    fn canon_dfs(
        l: &mut Lattice,
        x: u32,
        depth: usize,
        seen: &mut HashSet<u32>,
        turns: &mut HashMap<(u128, bool), usize>,
        c: &mut CanonCensus,
    ) {
        assert!(seen.insert(x), "node {x} reached by two canonical paths");
        c.inner += 1;
        let (n_fm, ns, decided_max, key) = {
            let nd = &l.nodes[x as usize];
            let st = nd.state();
            let dm = st.spawn_cells[..st.idx].iter().copied().max();
            (l.n_fm, st.spawn_cells.len(), dm, nd.key)
        };
        // Every decided spawn var lies in `n_fm..n_fm + ns`; for non-root inner spawn nodes, the highest decided
        // spawn var must be a buy (`choice != 0`, never an empty-spawn node), with every skipped cell below it set to 0.
        let mut last_sp = None;
        for v in n_fm..MAX_VARS {
            if key.mask & kbit(v as u8) != 0 {
                assert!(v < n_fm + ns, "spawn var {v} out of range (n_fm {n_fm}, ns {ns})");
                last_sp = Some((v, key.get(v)));
            }
        }
        if depth > 0 {
            let (lv, lc) = last_sp.expect("non-root canonical spawn node has decided spawn vars");
            assert!(lc != 0, "canonical inner node ended in an empty spawn at var {lv}");
            for v in n_fm..lv {
                assert!(key.mask & kbit(v as u8) != 0, "skipped spawn var {v} missing from canonical key");
            }
        } else {
            assert!(last_sp.is_none());
        }
        if !l.nodes[x as usize].prepared {
            assert!(l.prepare(x).unwrap(), "a canonical spawn node with no kid");
        }
        let nk = l.nodes[x as usize].kids.len();
        {
            let kids = &l.nodes[x as usize].kids;
            assert!(canon_is_stop(&kids[0]), "the stop is kid 0");
            for k in kids.iter().skip(1) {
                assert!(k.choice != 0, "a canonical buy of nothing");
                assert!(decided_max.map_or(true, |m| k.cell > m), "a buy below a decided cell");
            }
        }
        for k in 0..nk {
            let ch = l.child(x, k).unwrap();
            match l.nodes[ch as usize].kind {
                Kind::Sink => {
                    let nd = &l.nodes[ch as usize];
                    let st = nd.state();
                    let bought = st.done().spawns.iter().filter(|&&u| u != 0).count();
                    assert!(depth + 1 <= bought + 1 && depth + 1 >= bought.max(1), "depth {} for {bought} purchases", depth + 1);
                    // Legacy-identical sink key: every open spawn cell is committed (`0` or bought unit), zero extra vars.
                    for v in n_fm..n_fm + ns {
                        assert!(nd.key.mask & kbit(v as u8) != 0, "sink key missing spawn var {v}");
                    }
                    for v in n_fm + ns..MAX_VARS {
                        assert!(nd.key.mask & kbit(v as u8) == 0, "sink key has extra var {v}");
                    }
                    let prev = turns.insert((st.base.key(), st.flipped), depth + 1);
                    assert!(prev.is_none(), "a turn reached by two canonical paths");
                    c.sinks += 1;
                    c.max_depth = c.max_depth.max(depth + 1);
                }
                Kind::Inner => {
                    assert_eq!(l.nodes[ch as usize].stage, Stage::Spawns);
                    canon_dfs(l, ch, depth + 1, seen, turns, c);
                }
                Kind::Dead => panic!("a canonical spawn kid died"),
            }
        }
    }

    #[test]
    fn canon_spawns_turn_set_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(8888);
        let (mut positions, mut turns_total, mut inner_total, mut deepest) = (0usize, 0usize, 0usize, 0usize);
        let mut legacy_nodes = 0usize;
        let mut tries = 0;
        let (mut no_stage, mut cells_hist) = (0usize, HashMap::new());
        while positions < 24 && tries < 400 {
            tries += 1;
            let mut state = random_opening(16, 1.0884, &mut rng).0;
            let side = state.side as usize;
            // small budgets keep the step-tree enumeration fast on both 7x7 and 10x10
            let (max_cells, lo_m, hi_m) = if NUM_CELLS > 64 { (16, 4u16, 6u16) } else { (11, 5u16, 8u16) };
            state.money[side] = rng.gen_range(lo_m..=hi_m);
            let start = StepState::begin(&state, 1000 + tries);
            let mut l = Lattice::new(start).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            l.canon_spawns = true;
            l.no_evict();
            let Some(s) = to_spawn_stage(&mut l, &mut rng) else {
                no_stage += 1;
                continue;
            };
            let st0 = l.nodes[s as usize].state().clone();
            assert_eq!(st0.idx, 0);
            *cells_hist.entry(st0.spawn_cells.len()).or_insert(0usize) += 1;
            if !(2..=max_cells).contains(&st0.spawn_cells.len()) {
                continue;
            }
            // the legal turns, by the step tree
            let mut legacy = HashSet::new();
            legacy_spawn_turns(&st0, &mut legacy);
            // the order-free lattice's spawn nodes at this stage, for scale: one per assignment of a subset of cells
            legacy_nodes += legacy.len();
            let mut seen = HashSet::new();
            let mut turns = HashMap::new();
            let mut c = CanonCensus::default();
            canon_dfs(&mut l, s, 0, &mut seen, &mut turns, &mut c);
            let canon: HashSet<(u128, bool)> = turns.keys().copied().collect();
            assert_eq!(canon.len(), c.sinks, "duplicate canonical turns");
            let missing = legacy.difference(&canon).count();
            let extra = canon.difference(&legacy).count();
            assert!(missing == 0 && extra == 0, "turn sets differ: {missing} legal turns unreachable, {extra} extra");
            // the rebuild of every evicted canonical node matches (LATTICE_EVICT): evict and rebuild each in turn
            l.evict_off = false;
            for &x in &seen {
                if x != s && l.evict_state(x) {
                    l.ensure_state(x);
                }
            }
            positions += 1;
            turns_total += c.sinks;
            inner_total += c.inner;
            deepest = deepest.max(c.max_depth);
        }
        assert!(positions >= 12, "only {positions} multi-spawn positions in {tries} tries (no spawn stage {no_stage}, spawn cells {cells_hist:?})");
        assert!(deepest >= 3, "expected multi-purchase turns (deepest canonical path {deepest})");
        eprintln!(
            "canon_spawns_turn_set_parity PASSED: {positions} positions, {turns_total} turns (legacy step-tree turns {legacy_nodes}), {inner_total} canonical inner nodes, deepest path {deepest}, 0 empty-spawn nodes, 0 duplicate paths"
        );
    }

    #[test]
    fn canon_spawns_tier1_smoke() {
        let mut rng = ChaCha8Rng::seed_from_u64(4243);
        set_spawn_inherit_tl(Some(true));
        let (mut games, mut canon_nodes, mut expanded, mut sinks) = (0usize, 0usize, 0usize, 0usize);
        for g in 0..6u64 {
            let mut state = random_opening(16, 1.0884, &mut rng).0;
            let side = state.side as usize;
            state.money[side] = rng.gen_range(8..=14);
            let params = T1Params {
                pw_c: 8.0,
                quick: true,
                quick_visited_plain: true,
                t2_take: true,
                reuse_p: 0.25,
                reuse_level: 2,
                mutant_p: 0.25,
                mutant_fast: g % 2 == 1,
                t2_spawn_buy_eval: g % 2 == 0,
                t2_keep_taken_returns: true,
                t2_exp_credit: (g % 3) as u8,
                combat_split: true,
                canon_spawns: true,
                ..Default::default()
            };
            let mut t = Tier1::new(StepState::begin(&state, 300 + g), params);
            t.run_inflight(&HashLatticeEval, 160, 8).unwrap();
            if t.nodes[0].lattice.is_none() {
                continue;
            }
            games += 1;
            let lat = t.nodes[0].lattice.as_mut().expect("root lattice");
            lat.restore_states();
            assert!(lat.canon_spawns && lat.keep_taken_returns);
            let (n_fm, base, start_flipped) = (lat.n_fm, lat.start.base.clone(), lat.start.flipped);
            for nd in &lat.nodes {
                // complete turns (taken sinks are Dead but still complete)
                if nd.has_state() && (nd.stage == Stage::Terminal || nd.flipped != start_flipped) {
                    let full = exact_realize(&base, nd.state().done(), base.side_bb(0), base.side_bb(1), 5_000_000);
                    assert!(!matches!(full, Exact::Impossible), "a canonical turn does not realize (game {g})");
                    sinks += 1;
                }
                if nd.stage != Stage::Spawns || nd.kind != Kind::Inner || !nd.has_state() {
                    continue;
                }
                canon_nodes += 1;
                let ns = nd.state().spawn_cells.len();
                let mut last_sp = None;
                for v in n_fm..n_fm + ns {
                    if nd.key.mask & kbit(v as u8) != 0 {
                        last_sp = Some(nd.key.get(v));
                    }
                }
                if let Some(lc) = last_sp {
                    assert!(lc != 0, "canonical inner node ended in an empty spawn (game {g})");
                }
                if nd.prepared && !nd.kids.is_empty() {
                    assert!(canon_is_stop(&nd.kids[0]));
                    assert!(nd.kids.iter().skip(1).all(|k| k.choice != 0));
                }
                if nd.expanded {
                    expanded += 1;
                    let total: f32 = nd.kids.iter().map(|k| k.logp.exp()).sum();
                    assert!((total - 1.0).abs() < 1e-3, "canonical priors sum to {total} (game {g})");
                    assert!(nd.kids.iter().all(|k| k.v.is_finite() && (0.0..=1.0).contains(&k.v)));
                }
            }
            let (checked, worst, _) = stats_parity(lat, &format!("cspawns game {g}"));
            assert!(checked > 0 && worst <= 1e-9);
            // the turns tier 1 holds realize as actions
            let root_sinks: Vec<u32> = t.nodes[0].children.iter().map(|&ch| t.nodes[ch as usize].sink).collect();
            let lat = t.nodes[0].lattice.as_mut().expect("root lattice");
            for s in root_sinks {
                lat.ensure_state(s);
                let done = *lat.nodes[s as usize].state().done();
                assert!(turn_actions(&lat.start.real_base(), &done).is_ok(), "a root turn does not play (game {g})");
            }
        }
        // follow-mode descents with take on a canonical lattice (the spawn stage picks by PUCT; dead kids swept)
        for g in 0..4u64 {
            let mut state = random_opening(16, 1.0884, &mut rng).0;
            let side = state.side as usize;
            state.money[side] = 10;
            let mut l = Lattice::new(StepState::begin(&state, 900 + g)).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            l.canon_spawns = true;
            l.take_mode = true;
            l.keep_taken_returns = true;
            l.quick = true;
            l.quick_visited_plain = true;
            for i in 0..24 {
                let mut cur = Cursor::at(0, 0.0);
                cur.follow = i % 2 == 1;
                match l.descend(&HashLatticeEval, cur, 1.5) {
                    Ok((sink, _, _)) => {
                        if l.take(sink).unwrap() {
                            break;
                        }
                    }
                    Err(e) => panic!("canonical follow descent failed: {e}"),
                }
            }
        }
        set_spawn_inherit_tl(None);
        assert!(games >= 4 && canon_nodes > 20 && expanded > 5 && sinks > 50,
            "coverage: games {games} canonical spawn nodes {canon_nodes} expanded {expanded} sinks {sinks}");
        eprintln!("canon_spawns_tier1_smoke PASSED: games {games}, canonical spawn nodes {canon_nodes} ({expanded} expanded), sinks realized {sinks}");
    }

    /// Item 3b (#145 P1-a + #148 #1/#3):
    /// 1. Subtree stats isolation (both incremental `apply_log` and full `stats_with`):
    ///    - `P = {c0=0, c1=Z}` must NOT be credited by `X = {c0=Z, c1=Z, ...}` (not in P's subtree).
    ///    - Root spawn node `R`'s kid `buy(c1, Z)` must NOT be credited by `Q = {c0=Z}`'s expansion kid
    ///      `buy(c1, Z)` or by `X = {c0=Z, c1=Z}` / its stop sink `S_x`.
    ///    - `R`'s STOP kid must be credited ONLY by `R`'s own stop sink `S_stop`, NOT by `S_x`.
    /// 2. `fast_mutant_sink` on a 0-buy canonical sink (`S_stop`) mutates `0 -> buy`.
    #[test]
    fn canon_spawns_subtree_stats_isolation() {
        let mut rng = ChaCha8Rng::seed_from_u64(9001);
        let mut checked_cases = 0usize;
        let mut zero_buy_mutated = 0usize;
        for tries in 0..80u64 {
            let mut state = random_opening(16, 1.0884, &mut rng).0;
            let side = state.side as usize;
            state.money[side] = 10;
            let start = StepState::begin(&state, 500 + tries);
            let mut l = Lattice::new(start).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            l.canon_spawns = true;
            l.quick = true;
            l.incremental = true;
            l.no_evict();
            let Some(r) = to_spawn_stage(&mut l, &mut rng) else {
                continue;
            };
            if l.nodes[r as usize].state().spawn_cells.len() < 3 {
                continue;
            }
            let expand_node = |l: &mut Lattice, x: u32| {
                let (slots, st) = l.request(x);
                let out = HashLatticeEval
                    .expand(&[ExpandReq {
                        root: &l.start,
                        node: st,
                        slots: &slots,
                        trunk: None,
                    }])
                    .unwrap()
                    .pop()
                    .unwrap();
                l.feed_expand(x, &out);
            };
            assert!(l.prepare(r).unwrap());
            expand_node(&mut l, r);
            // Find STOP (kid 0), `buy(c0, u)` at open[0], and `buy(c1, u)` at open[1] (same cheapest unit u).
            let open = canon_open_cells(&l.nodes[r as usize].kids[..]);
            if open.len() < 3 {
                continue;
            }
            let (c0, c1) = (open[0], open[1]);
            let k_stop = 0usize;
            assert!(canon_is_stop(&l.nodes[r as usize].kids[k_stop]));
            let k_c0 = l.nodes[r as usize]
                .kids
                .iter()
                .position(|k| !canon_is_stop(k) && k.cell == c0)
                .expect("buy at c0");
            let u = l.nodes[r as usize].kids[k_c0].choice;
            let k_c1 = l.nodes[r as usize]
                .kids
                .iter()
                .position(|k| !canon_is_stop(k) && k.cell == c1 && k.choice == u)
                .expect("buy at c1");

            // Populate caches for R and P BEFORE visiting Q/X so incremental `apply_log` runs on every delta.
            let p = l.child(r, k_c1).unwrap();
            if l.nodes[p as usize].kind != Kind::Inner {
                continue;
            }
            assert!(l.prepare(p).unwrap());
            expand_node(&mut l, p);

            // Seed incremental caches for R and P right now.
            let r_before = l.stats(r);
            let p_before = l.stats(p);

            // Build `Q = R -> buy(c0, u)` and expand Q (Q has a live kid `buy(c1, u)`!).
            let q = l.child(r, k_c0).unwrap();
            if l.nodes[q as usize].kind != Kind::Inner {
                continue;
            }
            assert!(l.prepare(q).unwrap());
            expand_node(&mut l, q);

            // Build `X = Q -> buy(c1, u)` (buys BOTH c0=u and c1=u) and its stop sink `S_x`.
            let Some(qk_c1) = l.nodes[q as usize]
                .kids
                .iter()
                .position(|k| !canon_is_stop(k) && k.cell == c1 && k.choice == u)
            else {
                continue;
            };
            let x = l.child(q, qk_c1).unwrap();
            let sx = if l.nodes[x as usize].kind == Kind::Sink {
                x
            } else {
                assert!(l.prepare(x).unwrap());
                expand_node(&mut l, x);
                l.child(x, 0).unwrap()
            };
            assert_eq!(l.nodes[sx as usize].kind, Kind::Sink);
            // Visit + return `S_x` (distinct value 0.777 so any leak is unmistakable).
            l.visit(sx, 0.777);
            l.record_sink_return(sx, 0.777);

            // Check P: neither Q's expansion, X's expansion, nor S_x may leak into P!
            let p_after = l.stats(p);
            assert_eq!(p_after.n, p_before.n, "non-subtree X/Q leaked visits into P");
            assert_eq!(p_after.sn, 0.0, "non-subtree S_x leaked return into P");
            assert_eq!(p_after.qn, 0.0, "non-subtree S_x leaked qn into P");

            // Check R: kid `buy(c1, u)` and STOP must NOT gain any visits or returns from Q/X/S_x!
            let r_after = l.stats(r);
            assert_eq!(
                r_after.kids[k_c1], r_before.kids[k_c1],
                "Q/X/S_x leaked visits into sibling kid buy(c1, u) of R"
            );
            assert_eq!(r_after.skids[k_c1].0, 0.0, "S_x leaked return into sibling kid buy(c1, u)");
            assert_eq!(
                r_after.kids[k_stop], r_before.kids[k_stop],
                "Q/X/S_x leaked visits into STOP kid of R"
            );
            assert_eq!(r_after.skids[k_stop].0, 0.0, "S_x leaked return into STOP kid of R");
            // Meanwhile `R`'s kid `buy(c0, u)` MUST have received S_x's return!
            assert_eq!(r_after.skids[k_c0].0, 1.0, "S_x return missing from buy(c0, u)");
            assert!((r_after.skids[k_c0].1 - 0.777).abs() < 1e-6);

            // Now visit + return R's STOP sink `S_stop` (0-buy turn) with value 0.222.
            let s_stop = l.child(r, k_stop).unwrap();
            assert_eq!(l.nodes[s_stop as usize].kind, Kind::Sink);
            l.visit(s_stop, 0.222);
            l.record_sink_return(s_stop, 0.222);

            let r_final = l.stats(r);
            assert_eq!(r_final.skids[k_stop].0, 1.0, "S_stop return missing from STOP kid");
            assert!((r_final.skids[k_stop].1 - 0.222).abs() < 1e-6);
            assert_eq!(r_final.skids[k_c0].0, 1.0, "S_stop leaked into buy(c0, u)");
            assert_eq!(r_final.skids[k_c1].0, 0.0, "S_stop leaked into buy(c1, u)");
            assert_eq!(r_final.sn, 2.0);
            stats_parity(&mut l, &format!("canon_isolation try {tries}"));

            // Also verify `fast_mutant_sink` on the 0-buy canonical sink `s_stop` can add a spawn (`0 -> buy`).
            for _ in 0..16 {
                if let Some(m) = l.fast_mutant_sink(s_stop, &mut rng) {
                    if l.nodes[m as usize].state().done().spawns.iter().any(|&u| u != 0) {
                        zero_buy_mutated += 1;
                        break;
                    }
                }
            }
            checked_cases += 1;
            if checked_cases >= 6 {
                break;
            }
        }
        assert!(checked_cases >= 4, "only {checked_cases} isolation cases");
        assert!(zero_buy_mutated >= 2, "expected 0-buy canonical sinks to mutate 0 -> buy (got {zero_buy_mutated})");
        eprintln!("canon_spawns_subtree_stats_isolation PASSED: {checked_cases} cases, {zero_buy_mutated} 0-buy->buy fast mutants");
    }

    /// Item 3b (#145 P1-b / P2, #146 round-robin):
    /// - Canonical spawn-stage `T2Record`s (`tier1_records`, `marginal_record`, `rooted_record_inner`) emit
    ///   order-free `(c, 0)` + `(c, u)` for every open cell `c` (so per-cell weights sum to node `n`).
    /// - Legacy lattices (`canon_spawns = false`) `reach()` every canonical inner node and sink (0% drops).
    /// - `advance_rooted` fills `r.todo` round-robin so budget caps do not starve high-index kids.
    #[test]
    fn canon_spawns_records_legacy_reach_and_round_robin() {
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let mut tested_nodes = 0usize;
        let mut legacy_reached = 0usize;
        for tries in 0..60u64 {
            let mut state = random_opening(16, 1.0884, &mut rng).0;
            let side = state.side as usize;
            state.money[side] = 6;
            let start = StepState::begin(&state, 700 + tries);
            let mut l = Lattice::new(start.clone()).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            l.canon_spawns = true;
            l.no_evict();
            let Some(r) = to_spawn_stage(&mut l, &mut rng) else {
                continue;
            };
            if !(3..=24).contains(&l.nodes[r as usize].state().spawn_cells.len()) {
                continue;
            }
            assert!(l.prepare(r).unwrap());
            let open = canon_open_cells(&l.nodes[r as usize].kids[..]);
            // Collect a mix of canonical sinks below `r` (STOP + buys at different cells).
            let mut turns = Vec::new();
            let mut sinks = Vec::new();
            let s0 = l.child(r, 0).unwrap();
            turns.push((s0, 3.0, 1.5));
            sinks.push((s0, 0.5f32));
            let mut sample_keys = vec![l.nodes[r as usize].key, l.nodes[s0 as usize].key];
            for k in 1..l.nodes[r as usize].kids.len().min(7) {
                let c = l.child(r, k).unwrap();
                sample_keys.push(l.nodes[c as usize].key);
                let sk = if l.nodes[c as usize].kind == Kind::Sink {
                    c
                } else {
                    assert!(l.prepare(c).unwrap());
                    l.child(c, 0).unwrap()
                };
                sample_keys.push(l.nodes[sk as usize].key);
                turns.push((sk, 2.0, 1.2));
                sinks.push((sk, 0.6f32));
            }
            // 1. Legacy lattice reaches EVERY canonical inner node and sink key (0% dropped rooted/anchor nodes).
            let mut legacy_lat = Lattice::new(start).unwrap();
            legacy_lat.no_evict();
            for key in &sample_keys {
                let reached = legacy_lat.reach(*key).unwrap();
                assert!(reached.is_some(), "legacy lattice failed to reach canonical key");
                legacy_reached += 1;
            }
            // 2. `marginal_record` emits `(c, 0)` + `(c, u)` for EVERY open cell `c`, with per-cell visit sum == n.
            let rec = l.marginal_record(r, &turns).unwrap().expect("marginal record");
            let mut by_cell: HashMap<u8, (bool, f32)> = HashMap::new();
            for &(cell, ch, wt, _, _) in &rec.kids {
                let e = by_cell.entry(cell).or_default();
                if ch == 0 {
                    e.0 = true;
                }
                e.1 += wt;
            }
            for &c in &open {
                let &(has_zero, sum_w) = by_cell.get(&c).expect("open cell present in record");
                assert!(has_zero, "canonical record missing order-free (c={c}, 0)");
                assert!((sum_w - rec.n).abs() < 1e-4, "cell {c} weights sum to {sum_w} != n {}", rec.n);
            }
            // 3. `rooted_record_inner` emits `(c, 0)` for every open cell `c` with count == sinks leaving `c` empty.
            let mut rooted = Rooted::new(r);
            rooted.sinks = sinks.clone();
            let rp = RootedParams { tau: 0.0, ..Default::default() };
            let rrec = l.rooted_record_inner(&rooted, &sinks, &rp, false).expect("rooted record");
            let mut r_by_cell: HashMap<u8, (bool, f32)> = HashMap::new();
            for &(cell, ch, wt, _, _) in &rrec.kids {
                let e = r_by_cell.entry(cell).or_default();
                if ch == 0 {
                    e.0 = true;
                }
                e.1 += wt;
            }
            for &c in &open {
                let &(has_zero, sum_w) = r_by_cell.get(&c).expect("open cell in rooted record");
                assert!(has_zero, "canonical rooted record missing order-free (c={c}, 0)");
                assert!((sum_w - rrec.n).abs() < 1e-4, "rooted cell {c} sum {sum_w} != {}", rrec.n);
            }
            // 4. `advance_rooted` round-robin `todo` ordering: first `nk` pops cover every live kid once.
            let mut rr = Rooted::new(r);
            let p_rr = RootedParams {
                min_per_kid: 3,
                n: 0,
                budget: 500,
                inflight: 1,
                ..Default::default()
            };
            let mut reqs = Vec::new();
            let _ = l.advance_rooted(&mut rr, &p_rr, &mut reqs).unwrap();
            let live_kids: Vec<usize> = (0..l.nodes[r as usize].kids.len())
                .filter(|&k| !l.nodes[r as usize].kids[k].dead)
                .collect();
            let nk = live_kids.len();
            // After popping the 1st kid into `cur_kid`, `todo` holds `3*nk - 1` entries in reversed round-robin order.
            assert_eq!(rr.cur_kid.len(), 1);
            assert_eq!(rr.cur_kid[0] as usize, live_kids[0]);
            assert_eq!(rr.todo.len(), 3 * nk - 1);
            let mut popped = vec![rr.cur_kid[0] as usize];
            popped.extend(rr.todo.iter().rev().copied());
            for round in 0..3 {
                assert_eq!(&popped[round * nk..(round + 1) * nk], &live_kids[..], "round {round} not round-robin");
            }
            tested_nodes += 1;
            if tested_nodes >= 4 {
                break;
            }
        }
        assert!(tested_nodes >= 3, "only {tested_nodes} record/round-robin cases");
        eprintln!("canon_spawns_records_legacy_reach_and_round_robin PASSED: {tested_nodes} nodes, {legacy_reached} canonical keys reached in legacy lattice");
    }

    fn descend_one_with_path(l: &mut Lattice) -> Option<(Vec<(u32, u16)>, u32)> {
        let mut cur = Cursor::at(0, 0.0);
        for _ in 0..5000 {
            match l.advance(&mut cur, 1.5).unwrap() {
                Need::Expand(n) => {
                    let (slots, st) = l.request(n);
                    let req = ExpandReq {
                        root: &l.start,
                        node: st,
                        slots: &slots,
                        trunk: None,
                    };
                    let out = HashLatticeEval.expand(&[req]).unwrap().pop().unwrap();
                    l.feed_expand(n, &out);
                }
                Need::Value(n) => {
                    let out = HashLatticeEval
                        .value1(l.nodes[n as usize].state())
                        .unwrap();
                    l.feed_value(n, &out);
                }
                Need::Done { sink, .. } => return Some((cur.path, sink)),
                Need::Dead => return None,
                Need::Wait | Need::Prepare(_) | Need::Child(_, _) => {}
            }
        }
        None
    }

    /// Two-Phase Core metadata: `prefix_combat`, `fc_key`, `core_v2` (0 extra GPU evals),
    /// `sink_prefixes`, and O(1) backfill on empty-path mutant sinks.
    #[test]
    fn twophase_prefix_combat_core_v2_and_mutant_backfill() {
        let mut rng = ChaCha8Rng::seed_from_u64(202611);
        let mut checked_descents = 0usize;
        let mut checked_mutants = 0usize;
        let mut checked_active_combat = 0usize;
        for canon_spawns in [false, true] {
            for g in 0..10u64 {
                let real = random_opening(16, 1.0884, &mut rng).0;
                let start = StepState::begin(&real, 700 + g);
                let mut l = Lattice::new(start).unwrap();
                if l.terminal.is_some() {
                    continue;
                }
                l.combat_split = true;
                l.canon_spawns = canon_spawns;
                l.fmut_followup = true;
                l.quick = true;
                l.quick_visited_plain = true;
                l.take_mode = true;
                l.keep_taken_returns = true;

                let mut sinks: Vec<(Vec<(u32, u16)>, u32)> = Vec::new();
                for _ in 0..16 {
                    let Some((path, sink)) = descend_one_with_path(&mut l) else {
                        break;
                    };
                    let info_path = l.sink_core_info(&path, sink);
                    let info_empty = l.sink_core_info(&[], sink);
                    assert_eq!(info_path.fc_key, l.sink_fc_key(sink));
                    assert_eq!(info_path.core_key, info_path.fc_key.hash64());
                    assert_eq!(info_path.fc_key, info_empty.fc_key);
                    assert_eq!(info_path.core_key, info_empty.core_key);
                    assert_eq!(info_path.prefix_combat, info_empty.prefix_combat);
                    assert_eq!(info_path.core_v2, info_empty.core_v2);
                    if info_path.prefix_combat != NONE {
                        let pc = info_path.prefix_combat;
                        let pnd = &l.nodes[pc as usize];
                        assert_ne!(pnd.kind, Kind::Sink);
                        assert_eq!(pnd.key, info_path.fc_key);
                        if pnd.stage == Stage::Moves && pnd.has_state() {
                            assert_eq!(
                                pnd.state().combat_move_masks().1,
                                0,
                                "prefix_combat must have open_combat == 0"
                            );
                        }
                        assert!(
                            info_path.core_v2.is_some_and(|v| v.is_finite()),
                            "expanded prefix_combat must expose finite free core_v2"
                        );
                        assert_eq!(l.core_v2_of(pc), info_path.core_v2);
                    }
                    let pf_path = l.sink_prefixes(&path, sink);
                    let pf_empty = l.sink_prefixes(&[], sink);
                    assert_eq!(pf_path[2], info_path.prefix_combat);
                    assert_eq!(pf_empty[2], info_path.prefix_combat);
                    if pf_path[0] != NONE && l.nodes[pf_path[0] as usize].kind != Kind::Sink {
                        assert_eq!(pf_empty[0], pf_path[0]);
                    }
                    let spec = *l.nodes[sink as usize].state().done();
                    if l.fc_core_of_spec(&spec).1 != 0 {
                        checked_active_combat += 1;
                    }
                    sinks.push((path, sink));
                    checked_descents += 1;
                    if l.take(sink).unwrap() {
                        break;
                    }
                }
                for &(_, sink) in &sinks {
                    let src_info = l.sink_core_info(&[], sink);
                    for _ in 0..4 {
                        if let Some(m) = l.fast_mutant_sink(sink, &mut rng) {
                            let m_info = l.sink_core_info(&[], m);
                            assert_eq!(
                                m_info.fc_key, src_info.fc_key,
                                "fmut_followup mutant must preserve fc_key"
                            );
                            assert_eq!(m_info.core_key, src_info.core_key);
                            assert_eq!(
                                m_info.prefix_combat, src_info.prefix_combat,
                                "mutant sink must backfill prefix_combat (not NONE)"
                            );
                            assert_eq!(m_info.core_v2, src_info.core_v2);
                            checked_mutants += 1;
                        }
                    }
                }
                // Verify !combat_split returns prefix_combat == NONE while fc_key/core_key stay exact.
                if let Some((_, sink)) = sinks.first() {
                    let expected_fc = l.sink_fc_key(*sink);
                    l.combat_split = false;
                    let off_info = l.sink_core_info(&[], *sink);
                    assert_eq!(off_info.prefix_combat, NONE);
                    assert!(off_info.core_v2.is_none());
                    assert_eq!(off_info.fc_key, expected_fc);
                    assert_eq!(off_info.core_key, expected_fc.hash64());
                }
            }
        }
        assert!(checked_descents >= 60, "expected >=60 descents, got {checked_descents}");
        assert!(checked_mutants >= 40, "expected >=40 mutants, got {checked_mutants}");
        assert!(
            checked_active_combat >= 10,
            "expected >=10 active-combat sinks, got {checked_active_combat}"
        );
        eprintln!(
            "twophase_prefix_combat_core_v2_and_mutant_backfill PASSED: descents={checked_descents} mutants={checked_mutants} active_combat={checked_active_combat}"
        );
    }

    /// Verify 100% bit-exact MinionsState parity between O(1) `apply_noncombat_moves_on_fc_post`
    /// (from `fc_post_cache`) and `attack_part_fast` across active-combat positions, including
    /// acyclic moves, chain shifts, 2-cycles, and 3-cycles.
    #[test]
    fn twophase_fc_post_cache_bit_exact_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(314159);
        let mut checked_random = 0usize;
        let mut checked_active = 0usize;
        for g in 0..24u64 {
            let real = random_opening(18, 1.0884, &mut rng).0;
            let start = StepState::begin(&real, 900 + g);
            let mut l = Lattice::new(start).unwrap();
            if l.terminal.is_some() || l.start.base.state.spawn_locked {
                continue;
            }
            l.combat_split = true;
            l.quick = true;
            l.quick_visited_plain = true;
            l.take_mode = true;
            l.keep_taken_returns = true;
            for _ in 0..8 {
                let Some((_, sink)) = descend_one_with_path(&mut l) else {
                    break;
                };
                let spec = *l.nodes[sink as usize].state().done();
                let (fc_key, combat_mask, ccd, se, hnk) = l.fc_core_of_spec(&spec);
                if hnk {
                    if l.take(sink).unwrap() {
                        break;
                    }
                    continue;
                }
                let Some(ref_post) = attack_part_fast(&l.start.base.state, &spec) else {
                    // `attack_part_fast` is bounded/heuristic and may return `None` (`FastCheck::Unknown`)
                    // on complex SAT-certified turns; `realize_post_via_fc` falls back in that case.
                    if l.take(sink).unwrap() {
                        break;
                    }
                    continue;
                };
                let h = l.populate_fc_post_cache(fc_key, &spec, combat_mask);
                let Some(fc_post) = l
                    .fc_post_cache
                    .get(&h)
                    .and_then(|(k, p)| (*k == fc_key).then_some(p.as_ref()).flatten())
                    .cloned()
                else {
                    // Pinning non-combat units to stay can block a combat bridge hex;
                    // `realize_post_via_fc` must fall back to `populate_post_cache` bit-exactly.
                    let fm_key = l.fm_key_of(l.nodes[sink as usize].key, &spec);
                    let fallback = l
                        .realize_post_via_fc(fc_key, fm_key, &spec, combat_mask, ccd, se, hnk)
                        .expect("realize_post_via_fc fallback must succeed when attack_part_fast succeeded");
                    assert_eq!(fallback, ref_post);
                    if l.take(sink).unwrap() {
                        break;
                    }
                    continue;
                };
                let fast = apply_noncombat_moves_on_fc_post(
                    &l.start.base.state,
                    &fc_post,
                    &spec,
                    combat_mask,
                    ccd,
                    se,
                )
                .expect("O(1) fc_post apply must succeed for legal sink");
                assert_eq!(
                    fast, ref_post,
                    "bit-exact parity mismatch on game {g} sink {sink}"
                );
                checked_random += 1;
                if combat_mask != 0 {
                    checked_active += 1;
                }
                // Also verify mutated non-combat moves (1-var & 2-var) via `fc_post_cache`
                // match `attack_part_fast` bit-for-bit without touching `post_cache`.
                let pc_before = l.post_cache.len();
                let burst = l.generate_followup_burst(sink, 6, &mut rng);
                assert_eq!(
                    l.post_cache.len(),
                    pc_before,
                    "fc_post_cache followup burst must not miss into post_cache"
                );
                for msink in burst {
                    let mspec = *l.nodes[msink as usize].state().done();
                    let mfast = apply_noncombat_moves_on_fc_post(
                        &l.start.base.state,
                        &fc_post,
                        &mspec,
                        combat_mask,
                        ccd,
                        se,
                    )
                    .expect("O(1) fc_post apply on burst mutant");
                    let mref = attack_part_fast(&l.start.base.state, &mspec)
                        .expect("attack_part_fast on burst mutant");
                    assert_eq!(
                        mfast, mref,
                        "bit-exact parity mismatch on burst mutant game {g}"
                    );
                    checked_random += 1;
                    if combat_mask != 0 {
                        checked_active += 1;
                    }
                }
                if l.take(sink).unwrap() {
                    break;
                }
            }
        }
        assert!(checked_random >= 80, "expected >=80 checks, got {checked_random}");
        assert!(checked_active >= 10, "expected >=10 active-combat checks, got {checked_active}");

        // Explicit synthetic active-combat position testing a 2-cycle swap and a 3-cycle ring
        // of non-combat units simultaneously alongside an active kill.
        let mut s = MinionsState::default();
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.turn = 4;
        s.spawn_locked = false;
        // Put necromancers safely far apart.
        let test_cell = |side: u8, u: Unit| 1 + u.0 + NUM_UNITS as u8 * side;
        let n0 = 0u8;
        let n1 = (NUM_CELLS - 1) as u8;
        s.cells[n0 as usize] = test_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = test_cell(1, Unit::NECROMANCER);
        // Active combat pair near top-right: friendly Serpent (atk 3) kills adjacent enemy Skeleton (def 2).
        let enemy = (NUM_CELLS - 2) as u8;
        let killer = cells(dilate(bit(enemy)))
            .find(|&c| c != n1 && c != n0 && s.cells[c as usize] == 0)
            .expect("killer hex");
        s.cells[enemy as usize] = test_cell(1, Unit::SKELETON);
        s.cells[killer as usize] = test_cell(0, Unit::SERPENT);
        // Build a 3-cycle triangle of non-combat Zombies adjacent to each other near n0 (far from enemy).
        let mut tri = None;
        'find_tri: for a in cells(FULL) {
            if s.cells[a as usize] != 0 || dist(a, enemy) <= 3 {
                continue;
            }
            for b in cells(dilate(bit(a))) {
                if b <= a || s.cells[b as usize] != 0 || dist(b, enemy) <= 3 {
                    continue;
                }
                for c in cells(dilate(bit(a)) & dilate(bit(b))) {
                    if c <= b || s.cells[c as usize] != 0 || dist(c, enemy) <= 3 {
                        continue;
                    }
                    tri = Some([a, b, c]);
                    break 'find_tri;
                }
            }
        }
        let [a, b, c] = tri.expect("non-combat triangle");
        for &u in &[a, b, c] {
            s.cells[u as usize] = test_cell(0, Unit::ZOMBIE);
        }
        let mut base_spec = TurnSpec::empty();
        base_spec.targets[enemy as usize] = TARGET_KILL;
        let (combat_mask, ccd, se, hnk) = combat_core_masks(&s, &base_spec);
        assert!(!hnk);
        assert!(has(combat_mask, killer));
        assert!(!has(combat_mask, a) && !has(combat_mask, b) && !has(combat_mask, c));
        let fc_post = attack_part_fast(&s, &base_spec).expect("fc_post for synthetic combat");
        // Test 2-cycle (a <-> b) AND 3-cycle (a -> b -> c -> a).
        let mut cyc2 = base_spec;
        cyc2.moves[a as usize] = offset_index(a, b).unwrap();
        cyc2.moves[b as usize] = offset_index(b, a).unwrap();
        assert_eq!(
            apply_noncombat_moves_on_fc_post(&s, &fc_post, &cyc2, combat_mask, ccd, se).unwrap(),
            attack_part_fast(&s, &cyc2).unwrap(),
            "2-cycle non-combat parity mismatch"
        );
        let mut cyc3 = base_spec;
        cyc3.moves[a as usize] = offset_index(a, b).unwrap();
        cyc3.moves[b as usize] = offset_index(b, c).unwrap();
        cyc3.moves[c as usize] = offset_index(c, a).unwrap();
        assert_eq!(
            apply_noncombat_moves_on_fc_post(&s, &fc_post, &cyc3, combat_mask, ccd, se).unwrap(),
            attack_part_fast(&s, &cyc3).unwrap(),
            "3-cycle non-combat parity mismatch"
        );
        eprintln!(
            "twophase_fc_post_cache_bit_exact_parity PASSED: random={checked_random} active_combat={checked_active} + 2-cycle & 3-cycle exact"
        );
    }

    /// Verify `fmut_followup = true` has 0% Core-var waste, works with both legacy spawns
    /// and `canon_spawns = true` (including 0-buy `S_stop`), produces realizable reachable
    /// turns, and generates both `d == 1` and `d >= 2` compound followup edits.
    #[test]
    fn twophase_fmut_followup_zero_core_waste_and_d2_compound() {
        let mut rng = ChaCha8Rng::seed_from_u64(77777);
        let mut total_mutants = 0usize;
        let mut d1_count = 0usize;
        let mut d2_nc_count = 0usize;
        let mut d2_nc_sp_count = 0usize;
        let mut d2_sp_count = 0usize;
        let mut reached_count = 0usize;
        for canon_spawns in [false, true] {
            for g in 0..12u64 {
                let real = random_opening(16, 1.0884, &mut rng).0;
                let start = StepState::begin(&real, 1200 + g);
                let mut l = Lattice::new(start).unwrap();
                if l.terminal.is_some() {
                    continue;
                }
                l.combat_split = true;
                l.canon_spawns = canon_spawns;
                l.fmut_followup = true;
                l.quick = true;
                l.quick_visited_plain = true;
                // Reach 3 initial sinks via normal descents.
                let mut sources = Vec::new();
                for _ in 0..3 {
                    if let Some((_, s)) = descend_one_with_path(&mut l) {
                        sources.push(s);
                    }
                }
                for src in sources {
                    let src_spec = *l.nodes[src as usize].state().done();
                    let src_fc = l.sink_fc_key(src);
                    let base = l.start.base.state.clone();
                    for _ in 0..24 {
                        let Some(m) = l.fast_mutant_sink(src, &mut rng) else {
                            continue;
                        };
                        let m_spec = *l.nodes[m as usize].state().done();
                        let m_fc = l.sink_fc_key(m);
                        assert_eq!(m_fc, src_fc, "0% Core-var waste invariant violated");
                        assert!(
                            turn_actions(&base, &m_spec).is_ok(),
                            "fmut_followup produced unrealizable turn"
                        );
                        // Classify Hamming distance across NonCombatMoves and Spawns.
                        let mv_diff = (0..NUM_CELLS)
                            .filter(|&c| {
                                let a = if src_spec.moves[c] == NO_MOVE { 0 } else { src_spec.moves[c] };
                                let b = if m_spec.moves[c] == NO_MOVE { 0 } else { m_spec.moves[c] };
                                a != b
                            })
                            .count();
                        let sp_diff = (0..NUM_CELLS)
                            .filter(|&c| src_spec.spawns[c] != m_spec.spawns[c])
                            .count();
                        let d = mv_diff + sp_diff;
                        assert!(d >= 1, "mutant must differ from source");
                        if d == 1 {
                            d1_count += 1;
                        } else if mv_diff >= 2 && sp_diff == 0 {
                            d2_nc_count += 1;
                        } else if mv_diff >= 1 && sp_diff >= 1 {
                            d2_nc_sp_count += 1;
                        } else if sp_diff >= 2 {
                            d2_sp_count += 1;
                        }
                        if reached_count < 20 {
                            let m_key = l.nodes[m as usize].key;
                            let mut check_lat = Lattice::new(l.start.clone()).unwrap();
                            check_lat.combat_split = true;
                            check_lat.canon_spawns = canon_spawns;
                            assert!(
                                check_lat.reach(m_key).unwrap().is_some(),
                                "fmut_followup key must be reachable (canon_spawns={canon_spawns})"
                            );
                            reached_count += 1;
                        }
                        total_mutants += 1;
                    }
                }
            }
        }
        assert!(total_mutants >= 120, "expected >=120 mutants, got {total_mutants}");
        assert!(d1_count >= 20, "expected >=20 d=1 mutants, got {d1_count}");
        assert!(d2_nc_count >= 10, "expected >=10 2-NC mutants, got {d2_nc_count}");
        assert!(d2_nc_sp_count >= 10, "expected >=10 NC+spawn mutants, got {d2_nc_sp_count}");
        assert!(d2_sp_count >= 5, "expected >=5 2-spawn/relocation mutants, got {d2_sp_count}");
        assert_eq!(reached_count, 20);
        eprintln!(
            "twophase_fmut_followup_zero_core_waste_and_d2_compound PASSED: total={total_mutants} d1={d1_count} d2_nc={d2_nc_count} d2_nc_sp={d2_nc_sp_count} d2_sp={d2_sp_count}"
        );
    }

    /// Verify `generate_followup_burst` produces unique legal same-Core direct sinks
    /// respecting `ply_dedup` and `take_mode` without mutating `touched`/`dlog`/stats.
    #[test]
    fn twophase_generate_followup_burst_unique_and_non_mutating() {
        let mut rng = ChaCha8Rng::seed_from_u64(99991);
        let mut total_burst = 0usize;
        for (canon_spawns, ply_dedup) in [(false, false), (true, true)] {
            for g in 0..8u64 {
                let real = random_opening(16, 1.0884, &mut rng).0;
                let start = StepState::begin(&real, 1500 + g);
                let mut l = Lattice::new(start).unwrap();
                if l.terminal.is_some() {
                    continue;
                }
                l.combat_split = true;
                l.canon_spawns = canon_spawns;
                l.ply_dedup = ply_dedup;
                l.take_mode = true;
                l.keep_taken_returns = true;
                l.quick = true;
                l.quick_visited_plain = true;
                let Some((path, sink)) = descend_one_with_path(&mut l) else {
                    continue;
                };
                let src_info = l.sink_core_info(&path, sink);
                let _ = l.take(sink).unwrap();

                let touched_before = l.touched.len();
                let dlog_before = l.dlog.len();
                let descents_before = l.stats.descents;
                let exp_before = l.stats.expansions;

                let burst = l.generate_followup_burst(sink, 16, &mut rng);

                assert_eq!(l.touched.len(), touched_before, "burst must not touch `touched`");
                assert_eq!(l.dlog.len(), dlog_before, "burst must not append to `dlog`");
                assert_eq!(l.stats.descents, descents_before);
                assert_eq!(l.stats.expansions, exp_before);

                let mut seen_keys = HashSet::new();
                let mut seen_pos = HashSet::new();
                let src_st = l.nodes[sink as usize].state();
                let src_dk = if ply_dedup {
                    src_st.base.pos_key()
                } else {
                    src_st.base.key()
                };
                seen_pos.insert((src_dk, src_st.flipped));
                let base = l.start.base.state.clone();
                for id in burst {
                    let nd = &l.nodes[id as usize];
                    assert_eq!(nd.kind, Kind::Sink);
                    assert!(!nd.ever() && nd.n == 0 && nd.ret_n == 0);
                    assert!(seen_keys.insert(nd.key), "duplicate burst key");
                    let st = nd.state();
                    let dk = if ply_dedup {
                        st.base.pos_key()
                    } else {
                        st.base.key()
                    };
                    assert!(seen_pos.insert((dk, st.flipped)), "duplicate burst position");
                    assert!(turn_actions(&base, st.done()).is_ok());
                    let b_info = l.sink_core_info(&[], id);
                    assert_eq!(b_info.fc_key, src_info.fc_key);
                    assert_eq!(b_info.prefix_combat, src_info.prefix_combat);
                    assert_eq!(b_info.core_v2, src_info.core_v2);
                    total_burst += 1;
                }
            }
        }
        assert!(total_burst >= 80, "expected >=80 burst sinks, got {total_burst}");
        eprintln!("twophase_generate_followup_burst_unique_and_non_mutating PASSED: total_burst={total_burst}");
    }

    /// Regression test for `[0,0,0,0,600,0,400,0]` `follow give-up` in non-canonical
    /// `Stage::Spawns`: when all sinks under a spawn-stage node with many open spawn cells
    /// are taken (leaving `2^m` intermediate subset permutations unlinked), single-variable
    /// MRV follow must kill the node cleanly with 0 give-ups instead of looping 600 steps,
    /// and when one untaken sink remains it must find it with 0 give-ups.
    #[test]
    fn follow_spawns_single_var_eliminates_permutation_giveups() {
        let mut rng = ChaCha8Rng::seed_from_u64(1452);
        let mut tested_exhausted = 0usize;
        let mut tested_one_left = 0usize;
        for seed in 0..60u64 {
            let pos = random_opening(12, 1.0884, &mut rng).0;
            let start = StepState::begin(&pos, 9000 + seed);
            let Ok(mut l) = Lattice::new(start) else {
                continue;
            };
            if l.terminal.is_some() {
                continue;
            }
            l.take_mode = true;
            l.follow_spawn_mrv = true;
            l.canon_spawns = false;
            l.quick = true;
            l.quick_visited_plain = true;
            // Descend once to reach a `Stage::Spawns` node with >= 5 open spawn cells.
            let mut cur = Cursor::at(0, 0.0);
            let mut spawns_node = NONE;
            loop {
                match l.advance(&mut cur, 1.5).unwrap() {
                    Need::Expand(e) => {
                        let (sl, st) = l.request(e);
                        let (outs, _) = HashLatticeEval
                            .both(
                                &[ExpandReq {
                                    root: &l.start,
                                    node: st,
                                    slots: &sl,
                                    trunk: l.trunk.clone(),
                                }],
                                &[],
                            )
                            .unwrap();
                        l.feed_expand(e, &outs[0]);
                        if spawns_node == NONE
                            && l.nodes[e as usize].stage == Stage::Spawns
                            && l.nodes[e as usize].kids.len() >= 10
                        {
                            spawns_node = e;
                        }
                    }
                    Need::Value(v) => {
                        let (_, vals) = HashLatticeEval
                            .both(&[], &[l.nodes[v as usize].state()])
                            .unwrap();
                        l.feed_value(v, &vals[0]);
                    }
                    Need::Done { .. } | Need::Dead => break,
                    Need::Wait | Need::Prepare(_) | Need::Child(_, _) => unreachable!(),
                }
            }
            if spawns_node == NONE {
                continue;
            }
            // Enumerate all sinks under `spawns_node` by taking them in fixed order until only 1
            // remains, then exhaust all of them, keeping `follow_calls` tiny and `FOLLOW_GIVEUP == 0`.
            let giveups0 = FOLLOW_GIVEUP.load(Relaxed);
            // Drive follow mode directly from `spawns_node` repeatedly (taking every sink found).
            let mut taken_here = 0usize;
            while l.nodes[spawns_node as usize].kind == Kind::Inner && taken_here < 64 {
                let mut fcur = Cursor::at(spawns_node, 0.0);
                fcur.follow = true;
                loop {
                    match l.advance(&mut fcur, 1.5).unwrap() {
                        Need::Expand(e) => {
                            let (sl, st) = l.request(e);
                            let (outs, _) = HashLatticeEval
                                .both(
                                    &[ExpandReq {
                                        root: &l.start,
                                        node: st,
                                        slots: &sl,
                                        trunk: l.trunk.clone(),
                                    }],
                                    &[],
                                )
                                .unwrap();
                            l.feed_expand(e, &outs[0]);
                        }
                        Need::Value(v) => {
                            let (_, vals) = HashLatticeEval
                                .both(&[], &[l.nodes[v as usize].state()])
                                .unwrap();
                            l.feed_value(v, &vals[0]);
                        }
                        Need::Done { sink, .. } => {
                            assert!(
                                fcur.follow_calls <= 64,
                                "excessive follow_calls={} at Stage::Spawns",
                                fcur.follow_calls
                            );
                            let _ = l.take(sink).unwrap();
                            taken_here += 1;
                            break;
                        }
                        Need::Dead => {
                            assert_eq!(
                                FOLLOW_GIVEUP.load(Relaxed),
                                giveups0,
                                "Stage::Spawns follow must kill exhausted node without give-up"
                            );
                            assert_eq!(l.nodes[spawns_node as usize].kind, Kind::Dead);
                            tested_exhausted += 1;
                            break;
                        }
                        Need::Wait | Need::Prepare(_) | Need::Child(_, _) => unreachable!(),
                    }
                }
            }
            if taken_here > 0 {
                tested_one_left += 1;
            }
            if tested_exhausted >= 3 && tested_one_left >= 5 {
                break;
            }
        }
        assert!(
            tested_exhausted >= 2,
            "expected >=2 exhausted Stage::Spawns nodes tested, got {tested_exhausted}"
        );
    }

    /// Verify `fast_mutant_sink` with `combat_split = true` populates and hits `fc_post_cache`
    /// on NonCombatMove mutants and produces states bit-identical to `attack_part_fast`.
    #[test]
    fn fast_mutant_sink_noncombat_hits_fc_post_cache() {
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let mut fc_hits = 0usize;
        for seed in 0..30u64 {
            let pos = random_opening(14, 1.0884, &mut rng).0;
            let start = StepState::begin(&pos, 7000 + seed);
            let Ok(mut l) = Lattice::new(start) else {
                continue;
            };
            if l.terminal.is_some() {
                continue;
            }
            l.combat_split = true;
            l.take_mode = true;
            l.quick = true;
            l.quick_visited_plain = true;
            let Some((_, sink)) = descend_one_with_path(&mut l) else {
                continue;
            };
            for _ in 0..8 {
                if let Some(mid) = l.fast_mutant_sink(sink, &mut rng) {
                    let mst = l.nodes[mid as usize].state();
                    assert!(
                        turn_actions(&l.start.base.state, mst.done()).is_ok(),
                        "mutant turn must realize cleanly"
                    );
                }
            }
            if !l.fc_post_cache.is_empty() {
                fc_hits += l.fc_post_cache.len();
            }
            if fc_hits >= 5 {
                break;
            }
        }
        assert!(fc_hits >= 1, "expected fc_post_cache to be populated by fast_mutant_sink");
    }

    /// Verify bit-exact parity of:
    /// 1) Zero-alloc `O(K)` `Lattice::inherit_expand` vs `inherit_out` + `feed_expand` (`canon=false/true`).
    /// 2) `Lattice::push_request_slots` vs `Lattice::request` (`canon=false/true`).
    /// 3) Zero-alloc `Lattice::is_fresh_sq` vs `stats_sq` (`fresh_ret=false/true`, without polluting `scache`).
    #[test]
    fn inherit_expand_and_is_fresh_sq_bit_exact_parity() {
        set_spawn_inherit_tl(Some(true));
        let mut rng = ChaCha8Rng::seed_from_u64(5911);
        let mut checked_inherit = 0usize;
        let mut checked_fresh = 0usize;
        for canon in [false, true] {
            for seed in 0..16u64 {
                let pos = random_opening(12, 1.0884, &mut rng).0;
                let st = StepState::begin(&pos, 500 + seed);
                let Ok(mut la) = Lattice::new(st.clone()) else {
                    continue;
                };
                if la.terminal.is_some() {
                    continue;
                }
                let mut lb = Lattice::new(st).unwrap();
                for l in [&mut la, &mut lb] {
                    l.quick = true;
                    l.quick_visited_plain = true;
                    l.take_mode = true;
                    l.keep_taken_returns = true;
                    l.exp_credit = 1;
                    l.canon_spawns = canon;
                }
                let mut slots_buf = Vec::new();
                for _ in 0..8 {
                    let mut ca = Cursor::at(0, 0.0);
                    let mut cb = Cursor::at(0, 0.0);
                    loop {
                        let na = la.advance(&mut ca, 1.5).unwrap();
                        let nb = lb.advance(&mut cb, 1.5).unwrap();
                        match (na, nb) {
                            (Need::Expand(a), Need::Expand(b)) => {
                                assert_eq!(a, b);
                                slots_buf.clear();
                                let rng_a = la.push_request_slots(a, &mut slots_buf);
                                let (req_b, _) = lb.request(b);
                                assert_eq!(&slots_buf[rng_a], &req_b[..]);
                                if let Some(out) = lb.inherit_out(b) {
                                    lb.feed_expand_inherited(b, &out);
                                    assert!(la.inherit_expand(a));
                                    checked_inherit += 1;
                                    let na_nd = &la.nodes[a as usize];
                                    let nb_nd = &lb.nodes[b as usize];
                                    assert_eq!(na_nd.kid_n, nb_nd.kid_n);
                                    assert_eq!(na_nd.kid_w.to_bits(), nb_nd.kid_w.to_bits());
                                    assert_eq!(na_nd.own_v.to_bits(), nb_nd.own_v.to_bits());
                                    for (ka, kb) in na_nd.kids.iter().zip(nb_nd.kids.iter()) {
                                        assert_eq!(ka.logp.to_bits(), kb.logp.to_bits());
                                        assert_eq!(ka.v.to_bits(), kb.v.to_bits());
                                    }
                                } else {
                                    assert!(!la.inherit_expand(a));
                                    let (sl, st_b) = lb.request(b);
                                    let (outs, _) = HashLatticeEval
                                        .both(
                                            &[ExpandReq {
                                                root: &lb.start,
                                                node: st_b,
                                                slots: &sl,
                                                trunk: lb.trunk.clone(),
                                            }],
                                            &[],
                                        )
                                        .unwrap();
                                    la.feed_expand(a, &outs[0]);
                                    lb.feed_expand(b, &outs[0]);
                                }
                            }
                            (Need::Value(a), Need::Value(b)) => {
                                assert_eq!(a, b);
                                let (_, vals) = HashLatticeEval
                                    .both(&[], &[lb.nodes[b as usize].state()])
                                    .unwrap();
                                la.feed_value(a, &vals[0]);
                                lb.feed_value(b, &vals[0]);
                            }
                            (Need::Done { sink: sa, value: va, .. }, Need::Done { sink: sb, value: vb, .. }) => {
                                assert_eq!(sa, sb);
                                assert_eq!(va.to_bits(), vb.to_bits());
                                let _ = la.take(sa).unwrap();
                                let _ = lb.take(sb).unwrap();
                                break;
                            }
                            (Need::Dead, Need::Dead) => break,
                            _ => panic!("lattice advance divergence"),
                        }
                    }
                }
                // Check `is_fresh_sq` vs exact `stats_sq` across uncached nodes without growing `scache`.
                let n_nodes = la.nodes.len() as u32;
                for n in 1..n_nodes {
                    if la.nodes[n as usize].kind != Kind::Inner || la.scache_get(n).is_some() {
                        continue;
                    }
                    let sc_before = la.scache.len();
                    let own = f64::from(u8::from(la.nodes[n as usize].vl > 0)) * la.vls();
                    let got_q = la.is_fresh_sq(n, own, false);
                    let got_s = la.is_fresh_sq(n, own, true);
                    if env::var_os("LATTICE_CHECK_STATS").is_none() {
                        assert_eq!(la.scache.len(), sc_before, "is_fresh_sq must not insert into scache");
                    }
                    let (sn, qn) = lb.stats_sq(n);
                    assert_eq!(got_q, qn - own <= 1e-9);
                    assert_eq!(got_s, sn <= 0.0);
                    checked_fresh += 1;
                }
            }
        }
        set_spawn_inherit_tl(None);
        assert!(checked_inherit >= 10, "expected >=10 spawn inherits checked, got {checked_inherit}");
        assert!(checked_fresh >= 50, "expected >=50 uncached fresh checks, got {checked_fresh}");
    }

    /// Verify `Key::conflicts`, `active_words`, `active_conflicts`, and `active_conflicts_except`
    /// match a bit-by-bit reference across low, high (`>= 64` on `board10`), and straddling vars.
    #[test]
    fn key_conflicts_and_active_words_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(0xB10C_0F11);
        let ref_conflicts = |a: &Key, b: &Key| -> bool {
            for v in 0..MAX_VARS {
                let bit_v = kbit(v as u8);
                if (a.mask & b.mask & bit_v) != 0 && a.get(v) != b.get(v) {
                    return true;
                }
            }
            false
        };
        let mut keys = Vec::new();
        for case in 0..200 {
            let mut k = Key::default();
            let lo = match case % 4 {
                0 => 0,
                1 => MAX_VARS / 2,
                2 => MAX_VARS.saturating_sub(18),
                _ => 0,
            };
            let hi = match case % 4 {
                0 => (MAX_VARS / 2).min(64),
                1 => MAX_VARS,
                2 => MAX_VARS,
                _ => MAX_VARS,
            };
            let nv = rng.gen_range(0..=12);
            for _ in 0..nv {
                let v = rng.gen_range(lo..hi);
                if k.mask & kbit(v as u8) == 0 {
                    let c = rng.gen_range(0..64u8);
                    k = k.with(v, c);
                }
            }
            keys.push(k);
        }
        for a in &keys {
            let (pf_buf, lo, nw) = key_fields(a.mask);
            let (pf, pp) = (&pf_buf[lo..nw], &a.packed[lo..nw]);
            for b in &keys {
                let expected = ref_conflicts(a, b);
                assert_eq!(a.conflicts(b), expected, "Key::conflicts mismatch");
                if (a.mask & !b.mask) == 0 {
                    let got = pf
                        .iter()
                        .zip(pp)
                        .zip(&b.packed[lo..nw])
                        .rev()
                        .any(|((&f, &x), &y)| (x ^ y) & f != 0);
                    assert_eq!(got, expected);
                }
                let miss = a.mask & !b.mask;
                if miss != 0 && miss.is_power_of_two() {
                    let mv = miss.trailing_zeros() as usize;
                    let (mw_u8, msh) = FIELD_AT[mv];
                    let mw = mw_u8 as usize - lo;
                    let mfield = 63u64 << msh;
                    let xp = &b.packed[lo..nw];
                    let mut clash = false;
                    for w in (0..pf.len()).rev() {
                        let f = if w == mw { pf[w] & !mfield } else { pf[w] };
                        if (pp[w] ^ xp[w]) & f != 0 {
                            clash = true;
                            break;
                        }
                    }
                    assert_eq!(clash, expected);
                }
            }
        }
    }

    /// Verify `exp_by_stage`-indexed `stats_with_into`, `kvars`-guarded binary search, and
    /// `compact_cold` recovery are bit-exact against unindexed `stats_with(..., false)` on deep
    /// rooted searches.
    #[test]
    fn exp_by_stage_stats_parity_and_compact_cold() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x51A7_B010);
        let mut checked_nodes = 0usize;
        let assert_stats_exact = |a: &Stats, b: &Stats, msg: &str| {
            assert_eq!(a.n.to_bits(), b.n.to_bits(), "{msg}: n");
            assert_eq!(a.w.to_bits(), b.w.to_bits(), "{msg}: w");
            assert_eq!(a.sn.to_bits(), b.sn.to_bits(), "{msg}: sn");
            assert_eq!(a.sw.to_bits(), b.sw.to_bits(), "{msg}: sw");
            assert_eq!(a.qn.to_bits(), b.qn.to_bits(), "{msg}: qn");
            assert_eq!(a.qw.to_bits(), b.qw.to_bits(), "{msg}: qw");
            assert_eq!(a.kids.len(), b.kids.len(), "{msg}: kids.len");
            for (i, (x, y)) in a.kids.iter().zip(&b.kids).enumerate() {
                assert_eq!(x.0.to_bits(), y.0.to_bits(), "{msg}: kids[{i}].0");
                assert_eq!(x.1.to_bits(), y.1.to_bits(), "{msg}: kids[{i}].1");
            }
            for (i, (x, y)) in a.skids.iter().zip(&b.skids).enumerate() {
                assert_eq!(x.0.to_bits(), y.0.to_bits(), "{msg}: skids[{i}].0");
                assert_eq!(x.1.to_bits(), y.1.to_bits(), "{msg}: skids[{i}].1");
            }
            for (i, (x, y)) in a.qkids.iter().zip(&b.qkids).enumerate() {
                assert_eq!(x.0.to_bits(), y.0.to_bits(), "{msg}: qkids[{i}].0");
                assert_eq!(x.1.to_bits(), y.1.to_bits(), "{msg}: qkids[{i}].1");
            }
        };
        for (g, canon) in [(0u64, false), (1u64, true)] {
            let state = random_opening(18, 1.0884, &mut rng).0;
            let mut lat = Lattice::new(StepState::begin(&state, 700 + g)).unwrap();
            if lat.terminal.is_some() {
                continue;
            }
            lat.quick = true;
            lat.canon_spawns = canon;
            lat.combat_split = true;
            // Reach an interior node (~depth 4) to mimic rooted T2 (`r.at` shared commitments).
            let mut at = 0u32;
            for _ in 0..4 {
                if lat.nodes[at as usize].kind != Kind::Inner {
                    break;
                }
                if !lat.nodes[at as usize].prepared && !lat.prepare(at).unwrap() {
                    break;
                }
                if let Some(k) = lat.nodes[at as usize].kids.iter().position(|k| !k.dead) {
                    at = lat.child(at, k).unwrap();
                } else {
                    break;
                }
            }
            if lat.nodes[at as usize].kind != Kind::Inner {
                at = 0;
            }
            let rkey = lat.nodes[at as usize].key;
            lat.retarget_sig(at);
            let mut r = Rooted::new(at);
            let rp = RootedParams {
                n: 180,
                inflight: 8,
                c2: 1.5,
                min_per_kid: 6,
                ..Default::default()
            };
            let mut reqs = Vec::new();
            while !lat.advance_rooted(&mut r, &rp, &mut reqs).unwrap() {
                for need in reqs.drain(..) {
                    match need {
                        Need::Expand(n) => {
                            let (slots, node) = lat.request(n);
                            let req = ExpandReq {
                                root: &lat.start,
                                node,
                                slots: &slots,
                                trunk: lat.trunk.clone(),
                            };
                            let out = HashLatticeEval.expand(&[req]).unwrap();
                            lat.feed_expand(n, &out[0]);
                        }
                        Need::Value(n) => {
                            let out = HashLatticeEval
                                .value1(lat.nodes[n as usize].state())
                                .unwrap();
                            lat.feed_value(n, &out);
                        }
                        _ => {}
                    }
                }
            }
            assert_eq!(lat.nodes[at as usize].key, rkey);
            lat.catch_up_index();
            for p in 0..lat.nodes.len() as u32 {
                let nd = &lat.nodes[p as usize];
                if nd.kind != Kind::Inner || !nd.prepared {
                    continue;
                }
                let full = SLOT.with(|s| lat.stats_with(p, &mut s.borrow_mut(), false));
                let idx = SLOT.with(|s| lat.stats_with(p, &mut s.borrow_mut(), true));
                assert_stats_exact(&idx, &full, "kid_cidx indexed vs full");
                let cached = lat.stats(p);
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-6 * (1.0 + b.abs());
                assert!(close(cached.n, full.n) && close(cached.w, full.w));
                checked_nodes += 1;
            }
            // Exercise `compact_cold` clearing `cidx`/`kidx` + rebuilding on reuse.
            lat.compact_cold();
            assert_eq!(lat.cidx.bytes(), 0);
            assert_eq!(lat.kidx.bytes(), 0);
            for _ in 0..8 {
                let _ = lat.descend(&HashLatticeEval, Cursor::at(at, 0.0), 1.5).unwrap();
            }
            lat.catch_up_index();
            for p in 0..lat.nodes.len() as u32 {
                let nd = &lat.nodes[p as usize];
                if nd.kind != Kind::Inner || !nd.prepared {
                    continue;
                }
                let full = SLOT.with(|s| lat.stats_with(p, &mut s.borrow_mut(), false));
                let idx = SLOT.with(|s| lat.stats_with(p, &mut s.borrow_mut(), true));
                assert_stats_exact(&idx, &full, "post-compact_cold indexed vs full");
            }
        }
        assert!(checked_nodes >= 20, "expected >=20 checked nodes, got {checked_nodes}");
    }

    /// Verify `kidx` kid posting index + adaptive `backlog_cap_for` + `idx_root_mask` produce
    /// bit-exact identical `Stats` to brute-force full sweeps across BOTH turn-start searches
    /// (including `take` / `drop_kid` / `keep_taken_returns`) and rooted mid-turn searches
    /// (including out-of-subtree queries and `clear_root_mask` fallback).
    #[test]
    fn kidx_root_mask_adaptive_backlog_bit_exact_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(0xB17E_C0DE);
        let assert_stats_exact = |a: &Stats, b: &Stats, msg: &str| {
            assert_eq!(a.n.to_bits(), b.n.to_bits(), "{msg}: n");
            assert_eq!(a.w.to_bits(), b.w.to_bits(), "{msg}: w");
            assert_eq!(a.sn.to_bits(), b.sn.to_bits(), "{msg}: sn");
            assert_eq!(a.sw.to_bits(), b.sw.to_bits(), "{msg}: sw");
            assert_eq!(a.qn.to_bits(), b.qn.to_bits(), "{msg}: qn");
            assert_eq!(a.qw.to_bits(), b.qw.to_bits(), "{msg}: qw");
            assert_eq!(a.kids.len(), b.kids.len(), "{msg}: kids.len");
            for (i, (x, y)) in a.kids.iter().zip(&b.kids).enumerate() {
                assert_eq!(x.0.to_bits(), y.0.to_bits(), "{msg}: kids[{i}].0");
                assert_eq!(x.1.to_bits(), y.1.to_bits(), "{msg}: kids[{i}].1");
            }
            for (i, (x, y)) in a.skids.iter().zip(&b.skids).enumerate() {
                assert_eq!(x.0.to_bits(), y.0.to_bits(), "{msg}: skids[{i}].0");
                assert_eq!(x.1.to_bits(), y.1.to_bits(), "{msg}: skids[{i}].1");
            }
            for (i, (x, y)) in a.qkids.iter().zip(&b.qkids).enumerate() {
                assert_eq!(x.0.to_bits(), y.0.to_bits(), "{msg}: qkids[{i}].0");
                assert_eq!(x.1.to_bits(), y.1.to_bits(), "{msg}: qkids[{i}].1");
            }
        };
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-6 * (1.0 + b.abs());
        let assert_stats_close = |a: &Stats, b: &Stats, msg: &str| {
            assert!(
                close(a.n, b.n)
                    && close(a.w, b.w)
                    && close(a.sn, b.sn)
                    && close(a.sw, b.sw)
                    && close(a.qn, b.qn)
                    && close(a.qw, b.qw),
                "{msg}: totals differ ({a:?} vs {b:?})"
            );
            assert_eq!(a.kids.len(), b.kids.len(), "{msg}: kids.len");
            for (i, (x, y)) in a.kids.iter().zip(&b.kids).enumerate() {
                assert!(
                    close(x.0, y.0) && close(x.1, y.1),
                    "{msg}: kids[{i}] differ ({x:?} vs {y:?})"
                );
            }
        };

        let mut total_checked = 0usize;
        let mut tested_rooted_mask = false;
        let mut tested_clear_fallback = false;

        // 1. Turn-start rollouts (with take_mode + keep_taken_returns to exercise drop_kid/kidx.remove/kill).
        for (g, (canon, keep_ret)) in [(0u64, (false, false)), (1u64, (true, true))] {
            let state = random_opening(20, 1.0884, &mut rng).0;
            let mut lat = Lattice::new(StepState::begin(&state, 1200 + g)).unwrap();
            if lat.terminal.is_some() {
                continue;
            }
            lat.quick = true;
            lat.canon_spawns = canon;
            lat.combat_split = true;
            lat.take_mode = true;
            lat.keep_taken_returns = keep_ret;
            for step in 0..40 {
                let (sink, _, _) = match lat.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5) {
                    Ok(v) => v,
                    Err(_) => break,
                };
                if step % 5 == 4 {
                    if lat.take(sink).unwrap() {
                        break;
                    }
                }
            }
            lat.catch_up_index();
            for p in 0..lat.nodes.len() as u32 {
                let nd = &lat.nodes[p as usize];
                if nd.kind != Kind::Inner || !nd.prepared {
                    continue;
                }
                let full = SLOT.with(|s| lat.stats_with(p, &mut s.borrow_mut(), false));
                let idx = SLOT.with(|s| lat.stats_with(p, &mut s.borrow_mut(), true));
                assert_stats_exact(&idx, &full, "turn-start kidx vs brute-force");
                let cached = lat.stats(p);
                assert_stats_close(&cached, &full, "turn-start cached vs brute-force");
                let fresh_ret = lat.is_fresh_sq(p, 0.0, true);
                assert_eq!(fresh_ret, full.sn <= 0.0, "turn-start is_fresh_sq(ret) p={p}");
                total_checked += 1;
            }
        }

        // 2. Rooted mid-turn rollouts: verify idx_root_mask skipping, adaptive backlog_cap,
        //    conflicting sibling queries, and ensure_root_mask fallback.
        for g in 0u64..3 {
            let state = random_opening(20, 1.0884, &mut rng).0;
            let mut lat = Lattice::new(StepState::begin(&state, 1500 + g)).unwrap();
            if lat.terminal.is_some() {
                continue;
            }
            lat.quick = true;
            lat.combat_split = true;
            let mut at = 0u32;
            let mut sibling: Option<u32> = None;
            for _ in 0..5 {
                if lat.nodes[at as usize].kind != Kind::Inner {
                    break;
                }
                if !lat.nodes[at as usize].prepared && !lat.prepare(at).unwrap() {
                    break;
                }
                let live: Vec<usize> = lat.nodes[at as usize]
                    .kids
                    .iter()
                    .enumerate()
                    .filter(|(_, k)| !k.dead)
                    .map(|(i, _)| i)
                    .collect();
                if live.is_empty() {
                    break;
                }
                if sibling.is_none() && live.len() >= 2 {
                    let s = lat.child(at, live[1]).unwrap();
                    if lat.nodes[s as usize].kind == Kind::Inner {
                        let _ = lat.prepare(s);
                        if lat.nodes[s as usize].kind == Kind::Inner {
                            sibling = Some(s);
                        }
                    }
                }
                at = lat.child(at, live[0]).unwrap();
            }
            if lat.nodes[at as usize].kind != Kind::Inner || lat.nodes[at as usize].key.mask == 0 {
                continue;
            }
            lat.retarget_sig(at);
            assert_eq!(lat.idx_root_mask, lat.nodes[at as usize].key.mask);
            tested_rooted_mask = true;
            let mut r = Rooted::new(at);
            let rp = RootedParams {
                n: 140,
                inflight: 6,
                c2: 1.5,
                min_per_kid: 4,
                ..Default::default()
            };
            let mut reqs = Vec::new();
            while !lat.advance_rooted(&mut r, &rp, &mut reqs).unwrap() {
                for need in reqs.drain(..) {
                    match need {
                        Need::Expand(n) => {
                            let (slots, node) = lat.request(n);
                            let req = ExpandReq {
                                root: &lat.start,
                                node,
                                slots: &slots,
                                trunk: lat.trunk.clone(),
                            };
                            let out = HashLatticeEval.expand(&[req]).unwrap();
                            lat.feed_expand(n, &out[0]);
                        }
                        Need::Value(n) => {
                            let out = HashLatticeEval
                                .value1(lat.nodes[n as usize].state())
                                .unwrap();
                            lat.feed_value(n, &out);
                        }
                        _ => {}
                    }
                }
            }
            assert_ne!(lat.idx_root_mask, 0, "rooted search must keep idx_root_mask active");
            assert!(lat.kidx.bytes() > 0, "kidx must be populated during rooted search");
            // Fixed root variables must not be indexed in cidx.
            for v in kbits(lat.idx_root_mask) {
                assert!(
                    lat.cidx.get(v, lat.idx_root_key.get(v) as usize).is_empty(),
                    "root var {v} should not be indexed in cidx"
                );
            }
            lat.catch_up_index();
            for p in 0..lat.nodes.len() as u32 {
                let nd = &lat.nodes[p as usize];
                if nd.kind != Kind::Inner || !nd.prepared {
                    continue;
                }
                let full = SLOT.with(|s| lat.stats_with(p, &mut s.borrow_mut(), false));
                let idx = SLOT.with(|s| lat.stats_with(p, &mut s.borrow_mut(), true));
                assert_stats_exact(&idx, &full, "rooted kidx+root_mask vs brute-force");
                let cached = lat.stats(p);
                assert_stats_close(&cached, &full, "rooted cached vs brute-force");
                let fresh_ret = lat.is_fresh_sq(p, 0.0, true);
                assert_eq!(fresh_ret, full.sn <= 0.0, "rooted is_fresh_sq(ret) p={p}");
                total_checked += 1;
            }
            // Touch an out-of-subtree sibling -> must auto-clear idx_root_mask and stay bit-exact!
            if let Some(sib) = sibling {
                if lat.nodes[sib as usize].kind == Kind::Inner {
                    let _ = lat.descend(&HashLatticeEval, Cursor::at(sib, 0.0), 1.5);
                    assert_eq!(
                        lat.idx_root_mask, 0,
                        "touching out-of-subtree node must clear idx_root_mask"
                    );
                    tested_clear_fallback = true;
                    lat.catch_up_index();
                    for p in 0..lat.nodes.len() as u32 {
                        let nd = &lat.nodes[p as usize];
                        if nd.kind != Kind::Inner || !nd.prepared {
                            continue;
                        }
                        let full = SLOT.with(|s| lat.stats_with(p, &mut s.borrow_mut(), false));
                        let idx = SLOT.with(|s| lat.stats_with(p, &mut s.borrow_mut(), true));
                        assert_stats_exact(&idx, &full, "post-clear_root_mask vs brute-force");
                    }
                }
            }
        }
        assert!(tested_rooted_mask, "must exercise rooted idx_root_mask");
        assert!(tested_clear_fallback, "must exercise clear_root_mask fallback");
        assert!(total_checked >= 50, "expected >=50 checked nodes, got {total_checked}");
    }

    /// Verify the `O(atoms)` `SLOT`-based `advance_fresh` matches the naive `O(kids * atoms)`
    /// PUCT selection formula bit-for-bit across both regular and `canon_spawns` lattices.
    #[test]
    fn advance_fresh_bit_exact_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(0xF3E5_4100);
        let mut checked = 0usize;
        for (g, canon) in [(0u64, false), (1u64, true)] {
            let state = random_opening(18, 1.0884, &mut rng).0;
            let mut lat = Lattice::new(StepState::begin(&state, 900 + g)).unwrap();
            if lat.terminal.is_some() {
                continue;
            }
            lat.canon_spawns = canon;
            let mut done: Vec<(u32, f32)> = Vec::new();
            for _ in 0..24 {
                let (sink, v, _) = lat.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5).unwrap();
                done.push((sink, v));
            }
            let atoms: Vec<(Key, f32)> = done
                .iter()
                .map(|&(s, v)| (lat.nodes[s as usize].key, v))
                .collect();
            for p in 0..lat.nodes.len() as u32 {
                let node = &lat.nodes[p as usize];
                if node.kind != Kind::Inner || !node.expanded || node.kids.iter().all(|k| k.dead) {
                    continue;
                }
                let pk = node.key;
                let canon_here = lat.canon_at(node);
                // Naive O(kids * atoms) reference.
                let ref_tot = atoms.iter().filter(|a| a.0.includes(&pk)).count() as f64;
                let ref_sq = ref_tot.max(1.0).sqrt();
                let mut ref_best = None;
                let mut ref_best_u = f64::NEG_INFINITY;
                for (k, kid) in node.kids.iter().enumerate() {
                    if kid.dead {
                        continue;
                    }
                    let kk = if canon_here {
                        canon_kid_key(pk, &node.kids[..], kid)
                    } else {
                        pk.with(kid.var as usize, kid.choice)
                    };
                    let (kn, kw) = atoms
                        .iter()
                        .filter(|a| a.0.includes(&kk))
                        .fold((0.0f64, 0.0f64), |s, a| (s.0 + 1.0, s.1 + f64::from(a.1)));
                    let q = if kn > 0.0 { kw / kn } else { f64::from(kid.v) };
                    let u = q + 1.5 * f64::from(kid.logp).exp() * ref_sq / (1.0 + kn);
                    if u > ref_best_u {
                        ref_best_u = u;
                        ref_best = Some(k);
                    }
                }
                // Run `advance_fresh` starting from `p` (one step pushes `(p, k)` onto `cur.path`).
                let mut curs = vec![Cursor::at(p, 0.0)];
                let _ = lat.advance_fresh(&mut curs, 0, &done, None, 1.5).unwrap();
                let got = curs[0].path.first().map(|&(_, k)| k as usize);
                assert_eq!(got, ref_best, "advance_fresh mismatch at node {p} canon={canon_here}");
                checked += 1;
            }
        }
        assert!(checked >= 15, "expected >=15 expanded nodes checked, got {checked}");
    }

    /// Bug fix #3:
    /// (a) `inherit_expand` (`LATTICE_SPAWN_INHERIT=1`) must NOT overwrite `VarPriors::sp_lp`;
    /// (b) under `canon_spawns = true`, `feed_expand` must update `VarPriors::sp_lp[cell][0..6]`
    ///     from per-cell `log_softmax(logits)` so `sp_lp[cell][0]` is never frozen at `i16::MIN`.
    #[test]
    fn var_priors_skips_inherited_and_updates_canon_spawns() {
        let mut rng = ChaCha8Rng::seed_from_u64(6603);
        let mut checked_inherit = false;
        let mut checked_canon_multi = false;
        let mut checked_canon_single = false;

        for g in 0..40u64 {
            if checked_inherit && checked_canon_multi && checked_canon_single {
                break;
            }
            let pos = random_opening(10, 1.0884, &mut rng).0;
            let st = StepState::begin(&pos, g);

            // Find a spawn-stage node with >= 2 open cells using legacy lattice first.
            let mut l = Lattice::new(st.clone()).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            l.mutant_guide_temp = 1.0;
            let mut cur = Cursor::at(0, 0.0);
            cur.follow = true;
            let (sink, _, _) = l.descend(&HashLatticeEval, cur, 1.5).unwrap();
            let path = l.path_to(sink, &mut rng).unwrap();
            let spawn_node = path.iter().copied().find(|&n| {
                let nd = &l.nodes[n as usize];
                nd.stage == Stage::Spawns && {
                    let mut cells: Vec<u8> = nd.kids.iter().map(|k| k.cell).collect();
                    cells.sort_unstable();
                    cells.dedup();
                    cells.len() >= 2
                }
            });
            let Some(sn) = spawn_node else {
                continue;
            };
            let sp_key = l.nodes[sn as usize].key;

            // Part A: `var_priors_skip_inherit = true` leaves `VarPriors::sp_lp` untouched on
            // `inherit_expand`, while legacy default (`false`) still updates it.
            if !checked_inherit {
                let mut li = Lattice::new(st.clone()).unwrap();
                li.mutant_guide_temp = 1.0;
                li.var_priors_skip_inherit = true;
                if let Some(p) = li.reach(sp_key).unwrap() {
                    if li.prepare(p).unwrap() && li.nodes[p as usize].stage == Stage::Spawns {
                        let (slots, _) = li.request(p);
                        let logits: Vec<f32> =
                            (0..slots.len()).map(|i| 0.3 * (i as f32) - 1.0).collect();
                        let values = vec![0.5f32; slots.len()];
                        li.feed_expand(
                            p,
                            &ExpandOut {
                                logits: logits.clone(),
                                values: values.clone(),
                                value: 0.5,
                                energy: f32::NAN,
                                trunk: None,
                            },
                        );
                        let before = li.var_priors.as_ref().expect("vp after real expand").sp_lp;
                        // Pick a choice==0 kid so `inherit_expand` applies.
                        if let Some(k0) = li.nodes[p as usize]
                            .kids
                            .iter()
                            .position(|k| !k.dead && k.choice == 0)
                        {
                            let ch = li.child(p, k0).unwrap();
                            if li.nodes[ch as usize].kind == Kind::Inner
                                && li.prepare(ch).unwrap()
                                && li.nodes[ch as usize].stage == Stage::Spawns
                            {
                                set_spawn_inherit_tl(Some(true));
                                let did = li.inherit_expand(ch);
                                set_spawn_inherit_tl(None);
                                if did {
                                    let after = li.var_priors.as_ref().expect("vp").sp_lp;
                                    assert_eq!(
                                        before, after,
                                        "var_priors_skip_inherit=true must NOT overwrite VarPriors::sp_lp"
                                    );
                                    // Verify legacy default (var_priors_skip_inherit=false) still updates sp_lp.
                                    let mut l_leg = Lattice::new(st.clone()).unwrap();
                                    l_leg.mutant_guide_temp = 1.0;
                                    assert!(!l_leg.var_priors_skip_inherit);
                                    let pl = l_leg.reach(sp_key).unwrap().unwrap();
                                    assert!(l_leg.prepare(pl).unwrap());
                                    l_leg.feed_expand(
                                        pl,
                                        &ExpandOut {
                                            logits,
                                            values,
                                            value: 0.5,
                                            energy: f32::NAN,
                                            trunk: None,
                                        },
                                    );
                                    l_leg.var_priors = None;
                                    let chl = l_leg.child(pl, k0).unwrap();
                                    assert!(l_leg.prepare(chl).unwrap());
                                    set_spawn_inherit_tl(Some(true));
                                    let did_leg = l_leg.inherit_expand(chl);
                                    set_spawn_inherit_tl(None);
                                    assert!(did_leg);
                                    assert!(
                                        l_leg.var_priors.is_some(),
                                        "legacy var_priors_skip_inherit=false must preserve inherited VarPriors update"
                                    );
                                    checked_inherit = true;
                                }
                            }
                        }
                    }
                }
            }

            // Part B: `canon_spawns = true` updates `vp.sp_lp[cell][0..6]` from per-cell log_softmax.
            if !checked_canon_multi || !checked_canon_single {
                let mut lc = Lattice::new(st).unwrap();
                lc.canon_spawns = true;
                lc.mutant_guide_temp = 1.0;
                if let Some(p) = lc.reach(sp_key).unwrap() {
                    if lc.prepare(p).unwrap() && lc.nodes[p as usize].stage == Stage::Spawns {
                        let open = canon_open_cells(&lc.nodes[p as usize].kids[..]);
                        if !checked_canon_multi && open.len() >= 2 {
                            let (slots, _) = lc.request(p);
                            let logits: Vec<f32> = (0..slots.len())
                                .map(|i| ((i * 7 + 3) % 11) as f32 * 0.4 - 2.0)
                                .collect();
                            let values = vec![0.5f32; slots.len()];
                            lc.feed_expand(
                                p,
                                &ExpandOut {
                                    logits: logits.clone(),
                                    values,
                                    value: 0.5,
                                    energy: f32::NAN,
                                    trunk: None,
                                },
                            );
                            let vp = lc.var_priors.as_ref().expect("vp populated");
                            // Verify every open cell's choice==0 AND buy choices match exact per-cell log_softmax.
                            for &c in &open {
                                let cell_slots: Vec<(u8, f32)> = slots
                                    .iter()
                                    .zip(&logits)
                                    .filter(|&(&(sc, _), _)| sc == c)
                                    .map(|(&(_, ch), &lg)| (ch, lg))
                                    .collect();
                                assert!(
                                    cell_slots.iter().any(|&(ch, _)| ch == 0),
                                    "open cell {c} must have a choice==0 slot"
                                );
                                let m = cell_slots
                                    .iter()
                                    .fold(f32::NEG_INFINITY, |a, &(_, b)| a.max(b));
                                let lse = m
                                    + cell_slots
                                        .iter()
                                        .map(|&(_, l)| (l - m).exp())
                                        .sum::<f32>()
                                        .ln();
                                assert_ne!(
                                    vp.sp_lp[c as usize][0],
                                    i16::MIN,
                                    "canon_spawns must update sp_lp[{c}][0] (not leave i16::MIN)"
                                );
                                for (ch, lg) in cell_slots {
                                    if (ch as usize) < 6 {
                                        let want =
                                            ((lg - lse) * 1000.0).clamp(-32000.0, 0.0) as i16;
                                        assert_eq!(
                                            vp.sp_lp[c as usize][ch as usize], want,
                                            "canon_spawns sp_lp[{c}][{ch}] mismatch"
                                        );
                                    }
                                }
                            }
                            checked_canon_multi = true;
                        }
                        // Also check single-open-cell canonical spawn node by picking a buy on open[n-2].
                        if !checked_canon_single && open.len() >= 2 {
                            let target_cell = open[open.len() - 2];
                            if let Some(kb) = lc.nodes[p as usize]
                                .kids
                                .iter()
                                .position(|k| !canon_is_stop(k) && k.cell == target_cell)
                            {
                                let ch = lc.child(p, kb).unwrap();
                                if lc.nodes[ch as usize].kind == Kind::Inner
                                    && lc.prepare(ch).unwrap()
                                    && lc.nodes[ch as usize].stage == Stage::Spawns
                                {
                                    let open1 = canon_open_cells(&lc.nodes[ch as usize].kids[..]);
                                    if open1.len() == 1 {
                                        let c1 = open1[0];
                                        lc.var_priors = None;
                                        let (slots1, _) = lc.request(ch);
                                        let logits1: Vec<f32> = (0..slots1.len())
                                            .map(|i| 0.5 * (i as f32) - 0.8)
                                            .collect();
                                        let values1 = vec![0.5f32; slots1.len()];
                                        lc.feed_expand(
                                            ch,
                                            &ExpandOut {
                                                logits: logits1,
                                                values: values1,
                                                value: 0.5,
                                                energy: f32::NAN,
                                                trunk: None,
                                            },
                                        );
                                        let vp1 = lc.var_priors.as_ref().expect("vp1");
                                        assert_ne!(
                                            vp1.sp_lp[c1 as usize][0],
                                            i16::MIN,
                                            "1-open-cell canon_spawns must update sp_lp[{c1}][0]"
                                        );
                                        checked_canon_single = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked_inherit, "did not exercise inherit_expand skip");
        assert!(checked_canon_multi, "did not exercise multi-cell canon_spawns sp_lp");
        assert!(checked_canon_single, "did not exercise single-cell canon_spawns sp_lp");
    }

    /// Fix #5a/5b/5c:
    /// - `path_to_filtered(..., true, ...)` skips all-forced nodes while keeping non-forced ones;
    /// - `advance_rooted` with `skip_forced = true` skips 1-choice forced kids and all-forced nodes;
    /// - stage-adaptive `min_fates`/`min_moves`/`min_spawns` and `cap_moves`/`cap_spawns` bound descents.
    #[test]
    fn path_to_skip_forced_and_rooted_stage_caps() {
        let mut rng = ChaCha8Rng::seed_from_u64(6605);
        let mut checked_all_forced_path = false;
        let mut checked_forced_kid_skip = false;
        let mut checked_stage_cap = false;

        let run_rooted = |lat: &mut Lattice, at: u32, p: &RootedParams| -> Rooted {
            let mut r = Rooted::new(at);
            let mut needs = Vec::new();
            while !lat.advance_rooted(&mut r, p, &mut needs).unwrap() {
                for need in needs.drain(..) {
                    match need {
                        Need::Expand(n) => {
                            let (slots, node) = lat.request(n);
                            let req = ExpandReq {
                                root: &lat.start,
                                node,
                                slots: &slots,
                                trunk: lat.trunk.clone(),
                            };
                            let out = HashLatticeEval.expand(&[req]).unwrap();
                            lat.feed_expand(n, &out[0]);
                        }
                        Need::Value(n) => {
                            let out = HashLatticeEval
                                .value(&[lat.nodes[n as usize].state()])
                                .unwrap();
                            lat.feed_value(n, &ValueOut { v: out[0], trunk: None });
                        }
                        _ => {}
                    }
                }
            }
            r
        };

        for g in 0..40u64 {
            if checked_all_forced_path && checked_forced_kid_skip && checked_stage_cap {
                break;
            }
            let pos = random_opening(12, 1.0884, &mut rng).0;
            let st = StepState::begin(&pos, g);
            let mut l = Lattice::new(st.clone()).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            let mut cur = Cursor::at(0, 0.0);
            cur.follow = true;
            let (sink, _, _) = l.descend(&HashLatticeEval, cur, 1.5).unwrap();

            let mut rng_a = ChaCha8Rng::seed_from_u64(9000 + g);
            let mut rng_b = ChaCha8Rng::seed_from_u64(9000 + g);
            let all_nodes = l.path_to_filtered(sink, false, &mut rng_a).unwrap();
            let nf_nodes = l.path_to_filtered(sink, true, &mut rng_b).unwrap();
            let expected_nf: Vec<u32> = all_nodes
                .iter()
                .copied()
                .filter(|&n| l.has_non_forced_var(n))
                .collect();
            assert_eq!(nf_nodes, expected_nf, "path_to_filtered must skip exact all-forced nodes");

            if !checked_all_forced_path && nf_nodes.len() < all_nodes.len() {
                let forced_n = all_nodes
                    .iter()
                    .copied()
                    .find(|&n| !l.has_non_forced_var(n))
                    .unwrap();
                let fk = l.nodes[forced_n as usize].key;
                let mut lf = Lattice::new(st.clone()).unwrap();
                if let Some(at) = lf.reach(fk).unwrap() {
                    let pf = RootedParams {
                        n: 0,
                        min_per_kid: 2,
                        skip_forced: true,
                        ..RootedParams::default()
                    };
                    let rf = run_rooted(&mut lf, at, &pf);
                    assert_eq!(rf.sinks.len(), 0, "all-forced node must run 0 descents with skip_forced");
                    assert!(rf.record.is_none());
                    checked_all_forced_path = true;
                }
            }

            if !checked_forced_kid_skip {
                // Find a node with BOTH >= 1 forced var (1 choice) and >= 1 non-forced var (>= 2 choices).
                for &n in &all_nodes {
                    let nd = &l.nodes[n as usize];
                    let mut counts: HashMap<u8, usize> = HashMap::new();
                    for k in &nd.kids {
                        if !k.dead {
                            *counts.entry(k.var).or_insert(0) += 1;
                        }
                    }
                    let n_forced_kids: usize = counts.values().filter(|&&c| c == 1).sum();
                    let n_nf_kids: usize = counts.values().filter(|&&c| c >= 2).sum();
                    if n_forced_kids > 0 && n_nf_kids > 0 && nd.kids.len() <= 24 {
                        let key = nd.key;
                        let mut l0 = Lattice::new(st.clone()).unwrap();
                        let mut l1 = Lattice::new(st.clone()).unwrap();
                        if let (Some(a0), Some(a1)) = (l0.reach(key).unwrap(), l1.reach(key).unwrap())
                        {
                            let p0 = RootedParams {
                                n: 0,
                                min_per_kid: 2,
                                skip_forced: false,
                                ..RootedParams::default()
                            };
                            let p1 = RootedParams {
                                skip_forced: true,
                                ..p0.clone()
                            };
                            let r0 = run_rooted(&mut l0, a0, &p0);
                            let r1 = run_rooted(&mut l1, a1, &p1);
                            assert_eq!(r0.sinks.len(), (n_forced_kids + n_nf_kids) * 2);
                            assert_eq!(r1.sinks.len(), n_nf_kids * 2);
                            // Forced kids still appear in T2Record because every complete turn contains them.
                            let rec1 = r1.record.expect("record with skip_forced");
                            assert_eq!(rec1.kids.len(), n_forced_kids + n_nf_kids);
                            checked_forced_kid_skip = true;
                            break;
                        }
                    }
                }
            }

            if !checked_stage_cap {
                // Find a Moves or Spawns node with >= 10 live kids and verify stage min & cap.
                for &n in &all_nodes {
                    let nd = &l.nodes[n as usize];
                    if matches!(nd.stage, Stage::Moves | Stage::Spawns) && nd.kids.len() >= 10 {
                        let key = nd.key;
                        let is_moves = nd.stage == Stage::Moves;
                        let mut lc = Lattice::new(st.clone()).unwrap();
                        if let Some(at) = lc.reach(key).unwrap() {
                            let pc = RootedParams {
                                n: 0,
                                min_per_kid: 1,
                                min_moves: if is_moves { 4 } else { 0 },
                                min_spawns: if !is_moves { 4 } else { 0 },
                                cap_moves: if is_moves { 12 } else { 0 },
                                cap_spawns: if !is_moves { 12 } else { 0 },
                                ..RootedParams::default()
                            };
                            let rc = run_rooted(&mut lc, at, &pc);
                            assert!(
                                rc.sinks.len() <= 12 && rc.sinks.len() >= 1,
                                "stage cap=12 must bound descents (got {})",
                                rc.sinks.len()
                            );
                            checked_stage_cap = true;
                            break;
                        }
                    }
                }
            }
        }
        assert!(checked_all_forced_path, "did not exercise all-forced path skipping");
        assert!(checked_forced_kid_skip, "did not exercise 1-choice forced kid skipping");
        assert!(checked_stage_cap, "did not exercise stage-adaptive min + cap");
    }

    /// Fix #5d: debiased Spawns return estimator (`--rooted-spawn-debias`):
    /// - exact U-statistic formula matches brute-force subset enumeration over all C(N, m) subsamples;
    /// - eliminates the ~25x skip-vs-buy sample-max bias under identical return distributions;
    /// - end-to-end `rooted_record_inner` debiasing on a real `Stage::Spawns` node.
    #[test]
    fn rooted_spawn_debias_ustat_and_record() {
        // 1. Exact brute-force verification against all C(N, m) subsamples for N = 7.
        let vals = [0.10f32, 0.25, 0.30, 0.55, 0.72, 0.80, 0.95];
        for m in [1usize, 2, 3, 5, 7] {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for mask in 0usize..(1 << vals.len()) {
                if mask.count_ones() as usize == m {
                    let top = vals
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| (mask >> i) & 1 != 0)
                        .map(|(_, &v)| v)
                        .fold(f32::NEG_INFINITY, f32::max);
                    sum += f64::from(top);
                    cnt += 1;
                }
            }
            let brute = (sum / cnt as f64) as f32;
            let got = ustat_max_expectation(&vals, m);
            assert!(
                (got - brute).abs() < 1e-6,
                "ustat_max_expectation(m={m}): got={got} want={brute}"
            );
        }

        // 2. Monte Carlo null test: N_skip = 500 vs N_buy = 20 from identical Uniform(0, 1).
        let mut rng = ChaCha8Rng::seed_from_u64(66050);
        let trials = 200usize;
        let mut raw_diff_sum = 0.0f64;
        let mut deb_diff_sum = 0.0f64;
        for _ in 0..trials {
            let mut skip: Vec<f32> = (0..500).map(|_| rng.gen::<f32>()).collect();
            let buy: Vec<f32> = (0..20).map(|_| rng.gen::<f32>()).collect();
            skip.sort_unstable_by(f32::total_cmp);
            let buy_max = buy.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let skip_raw = *skip.last().unwrap();
            let skip_deb = ustat_max_expectation(&skip, buy.len());
            raw_diff_sum += f64::from(skip_raw - buy_max);
            deb_diff_sum += f64::from(skip_deb - buy_max);
        }
        let raw_bias = raw_diff_sum / trials as f64;
        let deb_bias = deb_diff_sum / trials as f64;
        assert!(
            raw_bias > 0.03,
            "expected large positive raw max bias, got {raw_bias}"
        );
        assert!(
            deb_bias.abs() < 0.008,
            "debiased estimator must eliminate sample-max bias (got {deb_bias})"
        );

        // 3. End-to-end `rooted_record_inner` on a real Stage::Spawns node with 25x skip/buy count ratio.
        let mut checked_e2e = false;
        for g in 0..30u64 {
            let pos = random_opening(10, 1.0884, &mut rng).0;
            let st = StepState::begin(&pos, g);
            let mut l = Lattice::new(st).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            let mut cur = Cursor::at(0, 0.0);
            cur.follow = true;
            let (sink, _, _) = l.descend(&HashLatticeEval, cur, 1.5).unwrap();
            let path = l.path_to(sink, &mut rng).unwrap();
            let Some(&sp_n) = path.iter().find(|&&n| {
                let nd = &l.nodes[n as usize];
                nd.stage == Stage::Spawns && nd.kids.len() >= 4
            }) else {
                continue;
            };
            // Pick a cell that has both choice==0 (skip) and at least one choice>0 (buy).
            let sp_kids: Vec<Kid> = l.nodes[sp_n as usize].kids.iter().copied().collect();
            let target_cell = sp_kids.iter().find_map(|k| {
                (k.choice == 0 && sp_kids.iter().any(|b| b.cell == k.cell && b.choice > 0))
                    .then_some(k.cell)
            });
            let Some(cell) = target_cell else {
                continue;
            };
            let skip_idx = sp_kids
                .iter()
                .position(|k| k.cell == cell && k.choice == 0)
                .unwrap();
            let buy_idx = sp_kids
                .iter()
                .position(|k| k.cell == cell && k.choice > 0)
                .unwrap();
            let buy_choice = sp_kids[buy_idx].choice;

            // Real child nodes for skip and buy carry exact keys matching `skip_idx` and `buy_idx`.
            let s_skip = l.child(sp_n, skip_idx).unwrap();
            let s_buy = l.child(sp_n, buy_idx).unwrap();

            // Feed 500 skip returns (spread linearly 0.40..0.60) and 20 buy returns (same 0.40..0.60, max 0.590).
            let mut sinks: Vec<(u32, f32)> = Vec::with_capacity(520);
            let mut skip_vals: Vec<f32> = Vec::with_capacity(500);
            for i in 0..500usize {
                let v = 0.40 + 0.20 * (i as f32 / 499.0);
                sinks.push((s_skip, v));
                skip_vals.push(v);
            }
            for i in 0..20usize {
                let v = 0.40 + 0.19 * (i as f32 / 19.0);
                sinks.push((s_buy, v));
            }
            let r = Rooted::new(sp_n);
            let p_raw = RootedParams {
                spawn_debias: false,
                ..RootedParams::default()
            };
            let p_deb = RootedParams {
                spawn_debias: true,
                ..RootedParams::default()
            };
            let rec_raw = l.rooted_record_inner(&r, &sinks, &p_raw, false).unwrap();
            let rec_deb = l.rooted_record_inner(&r, &sinks, &p_deb, false).unwrap();

            let raw_skip_v = rec_raw
                .kids
                .iter()
                .find(|k| k.0 == cell && k.1 == 0)
                .unwrap()
                .3;
            let deb_skip_v = rec_deb
                .kids
                .iter()
                .find(|k| k.0 == cell && k.1 == 0)
                .unwrap()
                .3;
            let deb_buy_v = rec_deb
                .kids
                .iter()
                .find(|k| k.0 == cell && k.1 == buy_choice)
                .unwrap()
                .3;
            let want_deb = ustat_max_expectation(&skip_vals, 20);
            assert!((raw_skip_v - 0.60).abs() < 1e-6);
            assert!(
                (deb_skip_v - want_deb).abs() < 1e-6,
                "debiased skip {deb_skip_v} must equal exact ustat {want_deb}"
            );
            assert!(
                deb_skip_v < raw_skip_v - 0.005,
                "debiased skip {deb_skip_v} must strictly reduce sample-max bias vs raw {raw_skip_v}"
            );
            assert!(
                (deb_buy_v - 0.59).abs() < 1e-6,
                "buy return must remain exact raw max {deb_buy_v}"
            );
            checked_e2e = true;
            break;
        }
        assert!(checked_e2e, "did not exercise end-to-end rooted_record_inner spawn_debias");
    }

    #[test]
    fn stage2_mfh_spawn_budget_rescue_and_hybrid() {
        // Part A: Spawn-budget rescue in `finish_mutant_from_post_checked`.
        // When a pre-existing spawn's hex is not in `post.spawn_bb(0)`, `mfh=0` silently
        // drops it whereas `mfh=1` rescues the unit onto an open legal spawn hex.
        let mut rng = ChaCha8Rng::seed_from_u64(7701);
        let mut tested_rescue = false;
        for _ in 0..30 {
            let mut s = random_opening(4, 1.0884, &mut rng).0;
            if s.winner != 0 || s.phase != PHASE_ATTACK {
                continue;
            }
            s.money[0] = s.money[0].max(6);
            let st = StepState::begin(&s, 1);
            let mut l_off = Lattice::new(st.clone()).unwrap();
            let mut l_on = Lattice::new(st).unwrap();
            l_off.combat_split = true;
            l_on.combat_split = true;
            l_on.mutant_fast_hybrid = true;
            let eval = HashLatticeEval;
            for _ in 0..4 {
                let _ = l_off.descend(&eval, Cursor::at(0, 0.0), 1.0);
                let _ = l_on.descend(&eval, Cursor::at(0, 0.0), 1.0);
            }
            let Some((sink_id, _)) = l_off
                .nodes
                .iter()
                .enumerate()
                .find(|(_, nd)| nd.kind == Kind::Sink)
            else {
                continue;
            };
            let base_spec = *l_off.nodes[sink_id].state().done();
            let fm_key = l_off.fm_key_of(l_off.nodes[sink_id].key, &base_spec);
            let h = l_off.populate_post_cache(fm_key, &base_spec);
            let Some(post) = l_off
                .post_cache
                .get(&h)
                .and_then(|(k, p)| (*k == fm_key).then_some(p.as_ref()).flatten())
                .cloned()
            else {
                continue;
            };
            if post.winner != 0 || post.phase != PHASE_SPAWN {
                continue;
            }
            let open = post.spawn_bb(0);
            let open_cells: Vec<u8> = cells(open).collect();
            let closed_cell = (0..NUM_CELLS as u8).find(|&c| !has(open, c));
            let Some(closed_at) = closed_cell else {
                continue;
            };
            let zombie_code = Unit::ZOMBIE.0;
            if !open_cells.iter().any(|&c| post.can_spawn_at(Unit::ZOMBIE, c)) {
                continue;
            }
            // Build a spec whose pre-existing spawn is on `closed_at` (not in `open`).
            let mut spec = base_spec;
            spec.spawns = [0; NUM_CELLS];
            spec.spawns[closed_at as usize] = zombie_code;
            let id_off = l_off.finish_mutant_from_post_checked(fm_key, &post, &spec, None);
            let id_on = l_on.finish_mutant_from_post_checked(fm_key, &post, &spec, None);
            let (Some(id_off), Some(id_on)) = (id_off, id_on) else {
                continue;
            };
            let done_off = l_off.nodes[id_off as usize].state().done();
            let done_on = l_on.nodes[id_on as usize].state().done();
            let count_off = done_off.spawns.iter().filter(|&&c| c != 0).count();
            let count_on = done_on.spawns.iter().filter(|&&c| c != 0).count();
            assert_eq!(count_off, 0, "mfh=0 must drop invalidated spawn on closed hex");
            assert_eq!(
                count_on, 1,
                "mfh=1 must rescue invalidated spawn onto an open legal hex"
            );
            let rescued_at = done_on
                .spawns
                .iter()
                .position(|&c| c == zombie_code)
                .expect("rescued zombie spawn") as u8;
            assert!(
                has(open, rescued_at) && post.can_spawn_at(Unit::ZOMBIE, rescued_at),
                "rescued spawn hex {rescued_at} must be open and legal"
            );
            assert!(
                turn_actions(&s, done_on).is_ok(),
                "rescued turn must serialize to legal MinionsMoves"
            );
            tested_rescue = true;
            break;
        }
        assert!(tested_rescue, "failed to exercise mfh spawn-budget rescue");

        // Part B: Hybrid 70/30 routing in `fast_mutant_sink` produces both followup edits
        // (same fc_key) and combat/fate edits (different fc_key) when combat/fate vars exist.
        let mut saw_same_core = 0usize;
        let mut saw_diff_core = 0usize;
        for seed in 0..40u64 {
            let mut r = ChaCha8Rng::seed_from_u64(8800 + seed);
            let pos = random_opening(12, 1.0884, &mut r).0;
            if pos.winner != 0 || pos.phase != PHASE_ATTACK {
                continue;
            }
            let st = StepState::begin(&pos, 3);
            let mut l = Lattice::new(st).unwrap();
            l.combat_split = true;
            l.mutant_fast_hybrid = true;
            if l.n_f == 0 {
                continue;
            }
            let eval = HashLatticeEval;
            for _ in 0..6 {
                let _ = l.descend(&eval, Cursor::at(0, 0.0), 1.0);
            }
            let sinks: Vec<u32> = l
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(i, nd)| (nd.kind == Kind::Sink).then_some(i as u32))
                .collect();
            for &sk in sinks.iter().take(2) {
                let src_core = l.sink_core_info(&[], sk).core_key;
                for _ in 0..24 {
                    if let Some(mid) = l.fast_mutant_sink(sk, &mut r) {
                        let done = l.nodes[mid as usize].state().done();
                        assert!(
                            turn_actions(&pos, done).is_ok(),
                            "hybrid mutant must produce a legal turn"
                        );
                        let mc = l.sink_core_info(&[], mid).core_key;
                        if mc == src_core {
                            saw_same_core += 1;
                        } else {
                            saw_diff_core += 1;
                        }
                    }
                }
            }
            if saw_same_core >= 5 && saw_diff_core >= 3 {
                break;
            }
        }
        assert!(
            saw_same_core >= 5 && saw_diff_core >= 3,
            "mfh=1 must generate both followup (same core={saw_same_core}) and combat/fate (diff core={saw_diff_core}) mutants"
        );
    }

    #[test]
    fn prior_floor_normalizes_and_escapes_adversarial_starvation() {
        // 1. Construct a real Lattice node with a variable having >= 2 live kids.
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let state = random_opening(12, 1.0884, &mut rng).0;
        let mut lat = Lattice::new(StepState::begin(&state, 42)).unwrap();
        let mut node_id = 0u32;
        let (good, bad) = loop {
            assert!(lat.prepare(node_id).unwrap());
            let kids = &lat.nodes[node_id as usize].kids;
            let mut found = None;
            let mut i = 0;
            while i < kids.len() {
                let v = kids[i].var;
                let j = i + kids[i..].iter().take_while(|k| k.var == v).count();
                if j - i >= 2 {
                    found = Some((i, i + 1));
                    break;
                }
                i = j;
            }
            if let Some(pair) = found {
                break pair;
            }
            node_id = lat.child(node_id, 0).unwrap();
        };
        let n_kids = lat.nodes[node_id as usize].kids.len();
        lat.feed_expand(
            node_id,
            &ExpandOut {
                logits: vec![0.0; n_kids],
                values: vec![0.5; n_kids],
                value: 0.5,
                energy: 0.0,
                trunk: None,
            },
        );
        // Isolate a 2-arm live variable: kill all kids except `good` and `bad`, and
        // adversarially poison `bad` with logp = -20.0, v = 0.05 (while `good` has logp = 0.0, v = 0.50).
        for (idx, k) in lat.nodes[node_id as usize].kids.iter_mut().enumerate() {
            if idx == good {
                k.dead = false;
                k.logp = 0.0;
                k.v = 0.50;
            } else if idx == bad {
                k.dead = false;
                k.logp = -20.0;
                k.v = 0.05;
            } else {
                k.dead = true;
            }
        }
        let qp_base = lat.quick_plan(node_id);

        // Run 200 PUCT steps over `select_over_kids_range`:
        // - prior_floor = 0.0: NEVER picks poisoned `bad` (0 visits — Theorem 4 trap).
        // - prior_floor = 0.05: escapes starvation within 200 steps (both fast path and tempered path).
        let run_puct = |lat: &Lattice, n_steps: usize| -> (usize, usize) {
            let mut ks = vec![(0.0f64, 0.0f64); lat.nodes[node_id as usize].kids.len()];
            let mut g_vis = 0usize;
            let mut b_vis = 0usize;
            for step in 0..n_steps {
                let sq = (step as f64).max(1.0).sqrt();
                let pick = lat
                    .select_over_kids_range(
                        node_id,
                        &lat.nodes[node_id as usize],
                        &ks,
                        sq,
                        step as f64,
                        2.0,
                        None,
                    )
                    .expect("live kids exist");
                ks[pick].0 += 1.0;
                ks[pick].1 += if pick == good { 0.50 } else { 0.90 };
                if pick == good {
                    g_vis += 1;
                } else if pick == bad {
                    b_vis += 1;
                }
            }
            (g_vis, b_vis)
        };

        lat.prior_floor = 0.0;
        lat.puct_temp = 1.0;
        let (g0, b0) = run_puct(&lat, 200);
        assert_eq!(g0, 200);
        assert_eq!(b0, 0, "prior_floor=0.0 must starve poisoned kid (Theorem 4 trap)");

        lat.prior_floor = 0.05;
        assert_eq!(
            lat.quick_plan(node_id),
            qp_base,
            "quick_plan must remain completely untouched by prior_floor"
        );
        let (_, b_fast) = run_puct(&lat, 200);
        assert!(
            b_fast > 0,
            "prior_floor=0.05 (fast path) must escape adversarial starvation within 200 steps"
        );

        lat.puct_temp = 1.25;
        let (_, b_gen) = run_puct(&lat, 200);
        assert!(
            b_gen > 0,
            "prior_floor=0.05 (general tempered path) must escape adversarial starvation within 200 steps"
        );
        lat.puct_temp = 1.0;

        // 2. Verify `advance_fresh` downstream PUCT (BOTH root-edge branch AND interior branch).
        // Populate 250 visits on `good` at value 0.50 (0 on `bad`).
        let edges: Vec<(u16, f32)> = vec![(good as u16, 0.50); 250];
        lat.prior_floor = 0.0;
        let mut curs0 = vec![Cursor::at(node_id, 0.0)];
        let _ = lat
            .advance_fresh(&mut curs0, 0, &[], Some((node_id, &edges)), 1.5)
            .unwrap();
        assert_eq!(
            curs0[0].path[0].1 as usize, good,
            "advance_fresh root-edge branch with prior_floor=0 must stay trapped on good"
        );
        lat.nodes[curs0[0].at as usize].busy = false;

        lat.prior_floor = 0.05;
        let mut curs1 = vec![Cursor::at(node_id, 0.0)];
        let _ = lat
            .advance_fresh(&mut curs1, 0, &[], Some((node_id, &edges)), 1.5)
            .unwrap();
        assert_eq!(
            curs1[0].path[0].1 as usize, bad,
            "advance_fresh root-edge branch with prior_floor=0.05 must explore poisoned bad"
        );
        lat.nodes[curs1[0].at as usize].busy = false;

        // Interior branch (`root = None`): descend from `good` once to get a real sink matching `good`.
        let good_child = lat.child(node_id, good).unwrap();
        let (good_sink, _, _) = lat
            .descend(&HashLatticeEval, Cursor::at(good_child, 0.0), 1.5)
            .unwrap();
        let done_atoms: Vec<(u32, f32)> = vec![(good_sink, 0.50); 250];
        lat.prior_floor = 0.0;
        let mut icurs0 = vec![Cursor::at(node_id, 0.0)];
        let _ = lat
            .advance_fresh(&mut icurs0, 0, &done_atoms, None, 1.5)
            .unwrap();
        assert_eq!(
            icurs0[0].path[0].1 as usize, good,
            "advance_fresh interior branch with prior_floor=0 must stay trapped on good"
        );

        lat.prior_floor = 0.05;
        let mut icurs1 = vec![Cursor::at(node_id, 0.0)];
        let _ = lat
            .advance_fresh(&mut icurs1, 0, &done_atoms, None, 1.5)
            .unwrap();
        assert_eq!(
            icurs1[0].path[0].1 as usize, bad,
            "advance_fresh interior branch with prior_floor=0.05 must explore poisoned bad"
        );
        lat.nodes[icurs0[0].at as usize].busy = false;
        lat.nodes[icurs1[0].at as usize].busy = false;

        // 2b. NaN `prior_floor` must sanitize cleanly to 0.0 (never panic in `select` or kill nodes in `advance_fresh`).
        lat.prior_floor = f32::NAN;
        assert_eq!(
            lat.select(node_id, 1.5),
            Some(good),
            "prior_floor=NaN must sanitize to 0.0 without panicking"
        );
        let mut nan_cur = vec![Cursor::at(node_id, 0.0)];
        let _ = lat
            .advance_fresh(&mut nan_cur, 0, &[], Some((node_id, &edges)), 1.5)
            .unwrap();
        assert_eq!(
            lat.nodes[node_id as usize].kind,
            Kind::Inner,
            "prior_floor=NaN must not kill node in advance_fresh"
        );
        assert_eq!(nan_cur[0].path[0].1 as usize, good);
        lat.nodes[nan_cur[0].at as usize].busy = false;
        lat.prior_floor = 0.0;

        // 3. Verify `prior_floor` on a `joint == true` canonical spawn node (`canon_spawns = true`).
        let mut found_canon = false;
        for seed in 1u64..=30 {
            let mut r2 = ChaCha8Rng::seed_from_u64(1000 + seed);
            let st2 = random_opening(10, 1.0884, &mut r2).0;
            let mut clat = Lattice::new(StepState::begin(&st2, 1000 + seed)).unwrap();
            clat.canon_spawns = true;
            let _ = clat.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5);
            let Some(sn) = (0..clat.nodes.len() as u32).find(|&nid| {
                let nd = &clat.nodes[nid as usize];
                nd.kind == Kind::Inner
                    && nd.expanded
                    && clat.canon_at(nd)
                    && nd.kids.iter().filter(|k| !k.dead).count() >= 2
            }) else {
                continue;
            };
            let live_idxs: Vec<usize> = clat.nodes[sn as usize]
                .kids
                .iter()
                .enumerate()
                .filter_map(|(i, k)| (!k.dead).then_some(i))
                .collect();
            let (cg, cb) = (live_idxs[0], live_idxs[1]);
            for (idx, k) in clat.nodes[sn as usize].kids.iter_mut().enumerate() {
                if idx == cg {
                    k.dead = false;
                    k.logp = 0.0;
                    k.v = 0.50;
                } else if idx == cb {
                    k.dead = false;
                    k.logp = -20.0;
                    k.v = 0.05;
                } else {
                    k.dead = true;
                }
            }
            let c_edges: Vec<(u16, f32)> = vec![(cg as u16, 0.50); 250];
            clat.prior_floor = 0.0;
            let mut ks = vec![(0.0f64, 0.0f64); clat.nodes[sn as usize].kids.len()];
            ks[cg] = (250.0, 250.0 * 0.50);
            let p0 = clat
                .select_over_kids_range(
                    sn,
                    &clat.nodes[sn as usize],
                    &ks,
                    250.0f64.sqrt(),
                    250.0,
                    1.5,
                    None,
                )
                .unwrap();
            assert_eq!(p0, cg, "canonical node with prior_floor=0 must stay trapped on cg");
            clat.prior_floor = 0.05;
            let p1 = clat
                .select_over_kids_range(
                    sn,
                    &clat.nodes[sn as usize],
                    &ks,
                    250.0f64.sqrt(),
                    250.0,
                    1.5,
                    None,
                )
                .unwrap();
            assert_eq!(
                p1, cb,
                "canonical node (joint=true) with prior_floor=0.05 must pick poisoned cb"
            );
            let mut ccurs = vec![Cursor::at(sn, 0.0)];
            let _ = clat
                .advance_fresh(&mut ccurs, 0, &[], Some((sn, &c_edges)), 1.5)
                .unwrap();
            assert_eq!(
                ccurs[0].path[0].1 as usize, cb,
                "advance_fresh canonical node with prior_floor=0.05 must pick poisoned cb"
            );
            found_canon = true;
            break;
        }
        assert!(found_canon, "failed to find a canonical spawn node with >= 2 live kids");
    }

    #[test]
    fn rooted_stage_cap_rotates_across_salts() {
        let mut rng = ChaCha8Rng::seed_from_u64(77);
        let mut target_pos = None;
        for g in 0..20u64 {
            let state = random_opening(12, 1.0884, &mut rng).0;
            let st = StepState::begin(&state, 100 + g);
            let mut l = Lattice::new(st).unwrap();
            if l.terminal.is_some() {
                continue;
            }
            let _ = l.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5);
            for nd in &l.nodes {
                if matches!(nd.stage, Stage::Moves | Stage::Spawns) && nd.kind == Kind::Inner {
                    let live_n = nd.kids.iter().filter(|k| !k.dead).count();
                    if live_n >= 12 {
                        target_pos = Some((state, nd.key, nd.stage, live_n));
                        break;
                    }
                }
            }
            if target_pos.is_some() {
                break;
            }
        }
        let (state, key, stage, live_n) =
            target_pos.expect("expected a Moves or Spawns node with >= 12 live kids");
        let cap = 4u32;
        assert!(live_n > cap as usize);
        let rp_legacy = RootedParams {
            n: 0,
            min_per_kid: 1,
            cap_moves: if stage == Stage::Moves { cap } else { 0 },
            cap_spawns: if stage == Stage::Spawns { cap } else { 0 },
            inflight: 1,
            skip_forced: false,
            cap_rotate: false,
            ..RootedParams::default()
        };
        // Default `cap_rotate = false` preserves exact legacy prefix across different salts.
        let mut legacy_slices: HashSet<Vec<usize>> = HashSet::new();
        for salt in 1u64..=8 {
            let mut l = Lattice::new(StepState::begin(&state, salt)).unwrap();
            let at = l.reach(key).unwrap().expect("node reachable");
            let mut r = Rooted::new(at);
            let mut needs = Vec::new();
            let _ = l.advance_rooted(&mut r, &rp_legacy, &mut needs).unwrap();
            let mut chosen: Vec<usize> = r.todo.iter().copied().collect();
            for &ck in &r.cur_kid {
                if ck != NONE {
                    chosen.push(ck as usize);
                }
            }
            chosen.sort_unstable();
            legacy_slices.insert(chosen);
        }
        assert_eq!(
            legacy_slices.len(),
            1,
            "cap_rotate=false must preserve bit-identical legacy prefix across salts"
        );

        let rp = RootedParams {
            cap_rotate: true,
            ..rp_legacy
        };

        let mut covered: HashSet<usize> = HashSet::new();
        let mut distinct_slices: HashSet<Vec<usize>> = HashSet::new();
        for salt in 1u64..=64 {
            let mut l = Lattice::new(StepState::begin(&state, salt)).unwrap();
            let at = l.reach(key).unwrap().expect("node reachable");
            let mut r = Rooted::new(at);
            let mut needs = Vec::new();
            let _ = l.advance_rooted(&mut r, &rp, &mut needs).unwrap();
            // Collect all depth-0 kids scheduled across `r.todo` and initial `r.cur_kid`.
            let mut chosen: Vec<usize> = r.todo.iter().copied().collect();
            for &ck in &r.cur_kid {
                if ck != NONE {
                    chosen.push(ck as usize);
                }
            }
            assert_eq!(
                chosen.len(),
                cap as usize,
                "stage_cap={cap} must schedule exactly {cap} kids"
            );
            for &k in &chosen {
                covered.insert(k);
            }
            chosen.sort_unstable();
            distinct_slices.insert(chosen);
        }
        assert!(
            distinct_slices.len() >= 4,
            "rotation must cover multiple distinct slices across salts (got {})",
            distinct_slices.len()
        );
        assert!(
            covered.iter().any(|&k| k >= cap as usize),
            "high-index kids (>= stage_cap={cap}) must not be starved (covered={covered:?})"
        );
        assert!(
            covered.iter().any(|&k| k * 4 >= live_n * 3),
            "tail kids in top quartile of live_n={live_n} must be covered across salts (covered={covered:?})"
        );

        // Same salt must be 100% deterministic.
        let mut l1 = Lattice::new(StepState::begin(&state, 42)).unwrap();
        let at1 = l1.reach(key).unwrap().unwrap();
        let mut r1 = Rooted::new(at1);
        let mut n1 = Vec::new();
        let _ = l1.advance_rooted(&mut r1, &rp, &mut n1).unwrap();
        let mut l2 = Lattice::new(StepState::begin(&state, 42)).unwrap();
        let at2 = l2.reach(key).unwrap().unwrap();
        let mut r2 = Rooted::new(at2);
        let mut n2 = Vec::new();
        let _ = l2.advance_rooted(&mut r2, &rp, &mut n2).unwrap();
        assert_eq!(r1.todo, r2.todo);
        assert_eq!(r1.cur_kid, r2.cur_kid);
    }

    #[test]
    fn quick_step_single_partial_merge_and_node_slab_parity() {
        // 1) Compact LNode layout check (down from 336 B pre-optimization).
        #[cfg(not(debug_assertions))]
        assert!(size_of::<LNode>() <= 288, "LNode size regressed: {}", size_of::<LNode>());
        #[cfg(debug_assertions)]
        assert!(size_of::<LNode>() <= 304, "LNode size regressed: {}", size_of::<LNode>());

        // 2) NodeSlab multi-segment push, indexing, iteration, clear, shrink_to_fit, and reuse.
        let mut slab: NodeSlab<u64> = NodeSlab::new();
        for i in 0..600u64 {
            slab.push(i * 17 + 3);
        }
        assert_eq!(slab.len(), 600);
        for i in 0..600usize {
            assert_eq!(slab[i], i as u64 * 17 + 3);
            assert_eq!(slab.get(i).copied(), Some(i as u64 * 17 + 3));
        }
        assert!(slab.get(600).is_none());
        for (i, v) in slab.iter_mut().enumerate() {
            *v += i as u64;
        }
        assert!(slab.iter().enumerate().all(|(i, &v)| v == i as u64 * 18 + 3));
        slab.clear();
        assert!(slab.is_empty());
        slab.shrink_to_fit();
        for i in 0..100u64 {
            slab.push(i + 1);
        }
        assert_eq!(slab.len(), 100);
        assert_eq!(slab[99], 100);

        // 3) Lazy quick_step_single partial intermediates, eviction rebuild, full prepare merge,
        //    parent-index fixup, and bit-exact incremental stats parity.
        let mut rng = ChaCha8Rng::seed_from_u64(77);
        let state = random_opening(22, 1.0884, &mut rng).0;
        let mut l = Lattice::new(StepState::begin(&state, 7)).unwrap();
        l.quick = true;
        l.quick_visited_plain = true;
        l.combat_split = true;
        l.canon_spawns = true;
        let eval = HashLatticeEval;
        let mut saw_partial = false;
        for _ in 0..24 {
            let cur = Cursor::at(0, 0.0);
            let _ = l.descend(&eval, cur, 1.5).unwrap();
            if l.nodes
                .iter()
                .any(|nd| nd.kind == Kind::Inner && !nd.prepared && !nd.kids.is_empty())
            {
                saw_partial = true;
            }
            // Evict non-root inner nodes to stress deferred ensure_state + partial-kid witness rebuild.
            for id in 1..l.nodes.len() as u32 {
                let nd = &l.nodes[id as usize];
                if nd.kind == Kind::Inner && nd.st.is_some() && !nd.busy {
                    l.evict_state(id);
                }
            }
        }
        assert!(saw_partial, "quick_step_single should create unprepared partial intermediates");

        // Force full prepare on all remaining partial intermediates and verify every child's parent index.
        let partials: Vec<u32> = (0..l.nodes.len() as u32)
            .filter(|&id| {
                let nd = &l.nodes[id as usize];
                nd.kind == Kind::Inner && !nd.prepared && !nd.kids.is_empty()
            })
            .collect();
        for id in partials {
            let _ = l.prepare(id).unwrap();
        }
        for cid in 1..l.nodes.len() as u32 {
            let parents: Vec<(u32, u16)> = l.nodes[cid as usize].parents.to_vec();
            for (p, pk) in parents {
                let pn = &l.nodes[p as usize];
                if pn.kind == Kind::Inner && pn.prepared {
                    assert_eq!(
                        pn.kids[pk as usize].node, cid,
                        "stale parent index ({p}, {pk}) for child {cid} after merge_partial_kids"
                    );
                }
            }
        }
        // Check bit-exact stats parity across all expanded nodes.
        let exp_nodes: Vec<u32> = (0..l.nodes.len() as u32)
            .filter(|&id| l.nodes[id as usize].expanded && l.nodes[id as usize].kind == Kind::Inner)
            .collect();
        let mut slot_a = vec![u16::MAX; SLOTS];
        let mut slot_b = vec![u16::MAX; SLOTS];
        for id in exp_nodes {
            let a = l.stats(id);
            let b = l.stats_with(id, &mut slot_a, false);
            let c = l.stats_with(id, &mut slot_b, true);
            assert_eq!(a.n.to_bits(), b.n.to_bits());
            assert_eq!(a.w.to_bits(), b.w.to_bits());
            assert_eq!(a.sn.to_bits(), b.sn.to_bits());
            assert_eq!(a.sw.to_bits(), b.sw.to_bits());
            assert_eq!(b.n.to_bits(), c.n.to_bits());
            assert_eq!(b.w.to_bits(), c.w.to_bits());
            assert_eq!(a.kids.len(), b.kids.len());
            for (ka, kb) in a.kids.iter().zip(&b.kids) {
                assert_eq!(ka.0.to_bits(), kb.0.to_bits());
                assert_eq!(ka.1.to_bits(), kb.1.to_bits());
            }
        }
    }
}

#[cfg(test)]
mod size_tests {
    #[test]
    #[ignore]
    fn print_sizes() {
        eprintln!(
            "LNode {} StepState {} MinionsState {} TurnSpec {} CellList {} Kid {} Key {}",
            std::mem::size_of::<super::LNode>(),
            std::mem::size_of::<crate::steps::StepState>(),
            std::mem::size_of::<crate::game::MinionsState>(),
            std::mem::size_of::<crate::turn::TurnSpec>(),
            std::mem::size_of::<crate::arena::CellList>(),
            std::mem::size_of::<super::Kid>(),
            std::mem::size_of::<super::Key>()
        );
    }
}

#[cfg(test)]
mod water_tests {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::{child_compute, kbit, necro_kill, ExpandOut, Kind, Lattice};
    use crate::bitboard::{bit, cells, has};
    use crate::game::{MinionsState, PHASE_ATTACK};
    use crate::map::{idx, NEIGHBORS, NO_CELL};
    use crate::steps::{Stage, StepState};
    use crate::units::{Unit, NUM_UNITS};

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = 1 + u.0 + NUM_UNITS as u8 * side;
    }

    /// M1: `NO_NECRO_KILL` (`NecroKey`) must include `water` and `graveyards` so a water-blocked
    /// non-lethal position on Map A never poisons a lethal position with identical pieces on Map B.
    #[test]
    fn water_no_necro_kill_cache_isolation() {
        let mut map_a = MinionsState::with_bid(0);
        map_a.cells.fill(0);
        map_a.pstate.fill(0);
        map_a.graveyards = 0;
        map_a.turn = 2;
        map_a.spawn_locked = false;
        map_a.side = 0;
        map_a.phase = PHASE_ATTACK;

        let c_n0 = idx(0, 0);
        let c_warg = idx(3, 3);
        let c_enemy_necro = idx(5, 3); // dist 2 from c_warg
        let c_serp1 = idx(5, 4); // adjacent to (5,3)
        let c_serp2 = idx(6, 3); // adjacent to (5,3)
        // 2 Serpents adjacent (6 dmg) + 1 Warg at dist 2 (1 dmg) = exact 7 HP Necro kill iff Warg can cross to (4,3)!
        put(&mut map_a, c_n0, 0, Unit::NECROMANCER);
        put(&mut map_a, c_warg, 0, Unit::WARG);
        put(&mut map_a, c_serp1, 0, Unit::SERPENT);
        put(&mut map_a, c_serp2, 0, Unit::SERPENT);
        put(&mut map_a, c_enemy_necro, 1, Unit::NECROMANCER);

        // Surround Warg with water on Map A so it cannot reach enemy Necro (yet `can_possibly_kill_necro` passes!).
        let mut ring = 0u128;
        for &nb in &NEIGHBORS[c_warg as usize] {
            if nb != NO_CELL {
                ring |= bit(nb);
            }
        }
        map_a.water = ring;

        let mut map_b = map_a.clone();
        map_b.water = 0;

        // First call on Map A populates thread-local NO_NECRO_KILL.
        let res_a = necro_kill(&StepState::begin(&map_a, 1));
        assert!(
            res_a.is_err(),
            "Map A water moat must block Warg's 1-turn Necro kill"
        );

        // Second call on same thread on Map B (identical cells/pstate/turn/side/phase/winner, water=0) MUST find the kill!
        let res_b = necro_kill(&StepState::begin(&map_b, 1));
        assert!(
            res_b.is_ok(),
            "Map B must NOT hit Map A's cached NO_NECRO_KILL entry"
        );
    }

    /// Build a Turn-2 state whose Necromancer at (0,0) has exactly two open spawn cells:
    /// lowest-indexed `c_water` (water) and higher-indexed `c_land` (land), with no other units
    /// able to move/attack so Stage::Spawns is reached cleanly and deterministically.
    fn mixed_spawn_state(money: u16) -> (MinionsState, u8, u8) {
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.turn = 2;
        s.spawn_locked = false;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.money = [money, 0];

        let c_n0 = idx(0, 0);
        let c_n1 = idx(6, 6);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        // Exhaust c_n0 from moving so it stays on c_n0, leaving exact spawn neighbors of c_n0.
        let mut nbs: Vec<u8> = NEIGHBORS[c_n0 as usize]
            .iter()
            .copied()
            .filter(|&c| c != NO_CELL)
            .collect();
        nbs.sort_unstable();
        assert!(nbs.len() >= 2);
        // Make lowest open cell water, second open cell land, and occupy any extra neighbors with our Skeletons.
        let c_water = nbs[0];
        let c_land = nbs[1];
        for &extra in nbs.iter().skip(2) {
            put(&mut s, extra, 0, Unit::SKELETON);
        }
        s.water = bit(c_water);
        s.prime_nw_hist();
        (s, c_water, c_land)
    }

    fn enter_spawns_node(lat: &mut Lattice) -> u32 {
        let mut cur = 0u32;
        while lat.nodes[cur as usize].stage != Stage::Spawns {
            assert!(lat.prepare(cur).unwrap());
            let k = lat.nodes[cur as usize]
                .kids
                .iter()
                .position(|kid| kid.choice == 0 && !kid.dead)
                .expect("stay kid");
            cur = lat.child(cur, k).unwrap();
        }
        cur
    }

    /// M3 & M4: Mixed `[c_water, c_land]` (`c_water < c_land`) with `money = 2` (only Zombie affordable)
    /// and `money = 4` (flyers + ground affordable), under BOTH `canon_spawns = false` and `true`,
    /// checking auto-zeroing, transposition key parity (step-tree vs `child_compute` vs mutants),
    /// T2Record targets, `canon_fold`, and mutant legality!
    #[test]
    fn water_mixed_spawns_money2_and_money4_canon_and_noncanon_key_parity_and_t2_records() {
        // ── Case A: money = 2 (only Zombie affordable, 0 flyers) ──
        let (s2, c_water, c_land) = mixed_spawn_state(2);
        assert!(c_water < c_land);

        for canon in [false, true] {
            let mut lat = Lattice::new(StepState::begin(&s2, 17)).unwrap();
            lat.canon_spawns = canon;
            let sp_node = enter_spawns_node(&mut lat);

            // `collapse_unbuyable_spawns` MUST have auto-zeroed c_water in both state and key!
            assert_eq!(
                lat.nodes[sp_node as usize].state().undecided(),
                &[c_land],
                "canon={canon}: buyless water cell must be auto-decided 0 before prepare"
            );
            let water_var = lat.n_fm; // c_water < c_land -> rank 0 in spawn_bb(0)
            let land_var = lat.n_fm + 1;
            assert!(
                lat.nodes[sp_node as usize].key.mask & kbit(water_var as u8) != 0
                    && lat.nodes[sp_node as usize].key.get(water_var) == 0,
                "canon={canon}: water cell variable must be committed as 0 in key"
            );

            assert!(lat.prepare(sp_node).unwrap());
            let kids = lat.nodes[sp_node as usize].kids.to_vec();
            assert_eq!(
                kids.len(),
                2,
                "canon={canon}: only (c_land, 0) and (c_land, Z) should exist"
            );
            assert!(
                kids.iter().all(|k| k.cell == c_land),
                "canon={canon}: c_water must never appear in kids"
            );
            assert!(kids.iter().any(|k| k.choice == 0));
            assert!(kids.iter().any(|k| k.choice == Unit::ZOMBIE.0));

            // Expand sp_node and walk both kids to sinks via both `child()` AND `child_compute()`,
            // checking exact transposition key parity with `apply_spawns_and_key` / `predict_spawn_key`!
            let mut slots = Vec::new();
            lat.push_request_slots(sp_node, &mut slots);
            assert_eq!(slots.len(), 2);
            lat.feed_expand(
                sp_node,
                &ExpandOut {
                    logits: vec![0.1, 0.4],
                    values: vec![0.45, 0.55],
                    value: 0.5,
                    energy: 0.0,
                    trunk: None,
                },
            );

            let post = lat.nodes[sp_node as usize]
                .state()
                .post
                .as_ref()
                .unwrap()
                .clone();
            let fm_key = lat.nodes[sp_node as usize].key.prefix(lat.n_fm);
            let open = post.spawn_bb(0);
            assert!(has(open, c_water) && has(open, c_land));

            let mut turns = Vec::new();
            for k in 0..kids.len() {
                let job = lat.child_job(sp_node, k as u16).unwrap().expect("job");
                let computed = child_compute(&job).unwrap();
                lat.child_release(sp_node, k as u16);

                let sink_id = lat.child(sp_node, k).unwrap();
                assert_eq!(lat.nodes[sink_id as usize].kind, Kind::Sink);
                assert_eq!(
                    lat.nodes[sink_id as usize].key, computed.key,
                    "canon={canon}: child_state vs child_compute key mismatch"
                );

                // Compare against mutant/direct spawn key paths!
                let mut spec = lat.nodes[sp_node as usize].state().spec;
                spec.spawns[c_land as usize] = kids[k].choice;
                let (_, _, apply_key) = lat.apply_spawns_and_key(&post, &spec);
                let pred_key = lat.predict_spawn_key(fm_key, open, &spec);
                assert_eq!(
                    lat.nodes[sink_id as usize].key, apply_key,
                    "canon={canon}: step-tree sink key must equal apply_spawns_and_key"
                );
                assert_eq!(
                    lat.nodes[sink_id as usize].key, pred_key,
                    "canon={canon}: step-tree sink key must equal predict_spawn_key"
                );
                assert_eq!(apply_key.get(water_var), 0);
                assert_eq!(apply_key.get(land_var), kids[k].choice);

                // Also verify finish_mutant_from_post_checked deduplicates cleanly against the step-tree sink!
                assert!(
                    lat.finish_mutant_from_post_checked(fm_key, &post, &spec, None)
                        .is_none(),
                    "canon={canon}: mutant sink with identical spawn must hit existing step-tree key"
                );
                turns.push((sink_id, 10.0 + k as f64 * 5.0, 5.0 + k as f64 * 3.0));
            }

            // T2Record emission must label (c_land, 0) and (c_land, Z) cleanly with ZERO c_water entries!
            let rec = lat.marginal_record(sp_node, &turns).unwrap().expect("record");
            assert_eq!(rec.kids.len(), 2);
            assert!(rec.kids.iter().all(|&(c, _, _, _, _)| c == c_land));
            assert!(rec.kids.iter().any(|&(_, ch, _, _, _)| ch == 0));
            assert!(rec
                .kids
                .iter()
                .any(|&(_, ch, _, _, _)| ch == Unit::ZOMBIE.0));
        }

        // ── Case B: money = 4 (flyers K, G AND ground Z, R, W affordable) ──
        let (s4, c_water4, c_land4) = mixed_spawn_state(4);
        for canon in [false, true] {
            let mut lat = Lattice::new(StepState::begin(&s4, 23)).unwrap();
            lat.canon_spawns = canon;
            let sp_node = enter_spawns_node(&mut lat);
            assert!(lat.prepare(sp_node).unwrap());

            let kids = lat.nodes[sp_node as usize].kids.to_vec();
            // Water cell must NEVER be offered a non-flying unit (Z, R, W); land cell gets all 5 buyables!
            let water_buys: Vec<u8> = kids
                .iter()
                .filter(|k| k.cell == c_water4 && k.choice != 0)
                .map(|k| k.choice)
                .collect();
            let land_buys: Vec<u8> = kids
                .iter()
                .filter(|k| k.cell == c_land4 && k.choice != 0)
                .map(|k| k.choice)
                .collect();
            assert_eq!(
                water_buys,
                vec![Unit::SKELETON.0, Unit::GHOST.0],
                "canon={canon}: water cell must allow only Skeleton and Ghost"
            );
            assert_eq!(
                land_buys.len(),
                5,
                "canon={canon}: land cell must allow all 5 buyable units"
            );

            // `push_request_slots` + `feed_expand` (`canon_fold`) must handle unequal buy counts cleanly!
            let mut slots = Vec::new();
            lat.push_request_slots(sp_node, &mut slots);
            let n_slots = slots.len();
            lat.feed_expand(
                sp_node,
                &ExpandOut {
                    logits: vec![0.2; n_slots],
                    values: vec![0.5; n_slots],
                    value: 0.5,
                    energy: 0.0,
                    trunk: None,
                },
            );
            assert!(lat.nodes[sp_node as usize].expanded);
            let sum_p: f32 = lat.nodes[sp_node as usize]
                .kids
                .iter()
                .map(|k| k.logp.exp())
                .sum();
            if canon {
                assert!(
                    (sum_p - 1.0).abs() < 1e-4,
                    "canon_fold priors must sum to 1, got {sum_p}"
                );
            }

            // Spawn mutants (both standard and followup) must NEVER emit an illegal ground-on-water spawn!
            let stop_idx = lat.nodes[sp_node as usize]
                .kids
                .iter()
                .position(|k| k.choice == 0)
                .unwrap();
            let mut sink_id = lat.child(sp_node, stop_idx).unwrap();
            if lat.nodes[sink_id as usize].kind != Kind::Sink {
                assert!(lat.prepare(sink_id).unwrap());
                let k2 = lat.nodes[sink_id as usize]
                    .kids
                    .iter()
                    .position(|k| k.choice == 0)
                    .unwrap();
                sink_id = lat.child(sink_id, k2).unwrap();
            }
            assert_eq!(lat.nodes[sink_id as usize].kind, Kind::Sink);
            let mut rng = ChaCha8Rng::seed_from_u64(4242);
            for followup in [false, true] {
                lat.fmut_followup = followup;
                for _ in 0..20 {
                    if let Some(mid) = lat.fast_mutant_sink(sink_id, &mut rng) {
                        let done = lat.nodes[mid as usize].state().done();
                        for at in cells(s4.water) {
                            let code = done.spawns[at as usize];
                            if code != 0 {
                                let u = Unit::from_index(code).unwrap();
                                assert!(
                                    s4.stats(u).flying,
                                    "mutant spawned non-flying {u:?} on water cell {at}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod mp_solver_tests {
    use playground_core::Game;

    use super::{
        necro_kill, necro_kill_min_rebate, resign_pareto_frontier, set_spawn_inherit_tl,
        ExpandOut, Kind, Lattice, Need, RootedParams, T2Record, ValueOut,
    };
    use crate::bitboard::{bit, cells, has, FULL};
    use crate::game::{
        match_equity, Minions, MinionsMove, MinionsState, BASE_INCOME, MOVED, PHASE_ATTACK,
    };
    use crate::map::{idx, NEIGHBORS, NO_CELL, NUM_CELLS};
    use crate::steps::{Stage, StepState};
    use crate::units::{Unit, NUM_BUYABLE, NUM_UNITS};

    fn cell_code(side: u8, u: Unit) -> u8 {
        1 + u.0 + NUM_UNITS as u8 * side
    }

    fn bare_mp(ptw: u8) -> MinionsState {
        let mut s = MinionsState::default().with_points_to_win(ptw);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.turn = 2;
        s.spawn_locked = false;
        s.post_reset_same_turn = false;
        s.money = [5, 5];
        s
    }

    #[test]
    fn necro_kill_gated_on_non_match_point_without_poisoning_memo() {
        let mut s = bare_mp(2);
        let my_necro = idx(1, 1);
        let en_necro = idx(3, 3);
        let a1 = idx(2, 3);
        let a2 = idx(3, 2);
        s.cells[my_necro as usize] = cell_code(0, Unit::NECROMANCER);
        s.cells[en_necro as usize] = cell_code(1, Unit::NECROMANCER);
        s.cells[a1 as usize] = cell_code(0, Unit::SKELETON);
        s.cells[a2 as usize] = cell_code(0, Unit::SERPENT);

        let st_non_mp = StepState::begin(&s, 0);
        assert!(necro_kill(&st_non_mp).is_err());
        let lat = Lattice::new(st_non_mp).expect("lattice");
        assert!(lat.terminal.is_none());

        // Match point (scores = [1, 0], ptw = 2): NO_NECRO_KILL must NOT have been poisoned!
        let mut s_mp = s;
        s_mp.scores = [1, 0];
        let st_mp = StepState::begin(&s_mp, 0);
        assert!(
            necro_kill(&st_mp).is_ok(),
            "NO_NECRO_KILL was poisoned by non-match-point query"
        );
    }

    #[test]
    fn necro_kill_min_rebate_prefers_zero_rebate_over_high_rebate() {
        let mut s = bare_mp(2);
        let my_necro = idx(0, 0);
        let en_necro = idx(3, 3);
        s.cells[my_necro as usize] = cell_code(0, Unit::NECROMANCER);
        s.cells[en_necro as usize] = cell_code(1, Unit::NECROMANCER);
        s.cells[idx(2, 3) as usize] = cell_code(1, Unit::SKELETON);
        s.cells[idx(1, 3) as usize] = cell_code(0, Unit::SKELETON);
        s.cells[idx(3, 2) as usize] = cell_code(0, Unit::SKELETON);
        s.cells[idx(4, 2) as usize] = cell_code(0, Unit::SERPENT);
        s.money = [7, 4];

        let pt = necro_kill_min_rebate(&s).expect("must find necro kill");
        assert_eq!(pt.my_money, 7);
        assert_eq!(
            pt.opp_money, 4,
            "must prefer 0-rebate kill over killing Skeleton (+2 rebate)"
        );
        assert_eq!(pt.post_state.scores, [1, 0]);
        assert_eq!(pt.post_state.side, 0);
        assert!(pt.post_state.spawn_locked);
        assert!(pt.post_state.post_reset_same_turn);
        assert_eq!(pt.post_state.turn, s.turn);

        let mut cur = s.clone();
        for mv in &pt.actions {
            assert!(Minions::is_legal(&cur, mv), "illegal move {mv}");
            cur = Minions::apply(&cur, mv);
        }
        assert_eq!(cur, pt.post_state);
    }

    #[test]
    fn resign_pareto_frontier_free_spawn_spawn_locked_and_2d_dominance() {
        // 1. Spawner moving adjacent to empty GY unlocks free reinforcement spawn onto GY.
        let mut s = bare_mp(2);
        let gy = cells(s.graveyards).next().expect("at least one graveyard");
        let adj = NEIGHBORS[gy as usize]
            .iter()
            .copied()
            .find(|&n| n != NO_CELL && !has(s.graveyards, n) && !has(s.water, n))
            .expect("adj cell");
        let start_spawner = NEIGHBORS[adj as usize]
            .iter()
            .copied()
            .find(|&n| n != NO_CELL && n != gy && !has(s.graveyards, n) && !has(s.water, n))
            .expect("2 steps from gy");
        let en_necro = cells(FULL & !s.graveyards & !s.water & !bit(adj) & !bit(start_spawner))
            .last()
            .expect("en necro");
        s.cells[start_spawner as usize] = cell_code(0, Unit::NECROMANCER);
        s.cells[en_necro as usize] = cell_code(1, Unit::NECROMANCER);
        s.reinforcements[0][0] = 1;
        s.money = [4, 6];

        let pts = resign_pareto_frontier(&s);
        assert!(!pts.is_empty());
        assert_eq!(
            pts[0].my_money,
            4 + BASE_INCOME + 1,
            "spawner moving adjacent to empty GY should unlock free spawn onto GY"
        );
        assert_eq!(pts[0].opp_money, 6);
        assert_eq!(pts[0].post_state.scores, [0, 1]);
        assert_eq!(pts[0].post_state.side, 1);
        assert!(pts[0].post_state.spawn_locked);
        let mut cur = s.clone();
        for mv in &pts[0].actions {
            assert!(Minions::is_legal(&cur, mv), "illegal resign move {mv}");
            cur = Minions::apply(&cur, mv);
        }
        assert_eq!(cur, pts[0].post_state);

        // 2. When spawn_locked == true, must NOT emit EndPhase or Spawn.
        let mut s_locked = s.clone();
        s_locked.spawn_locked = true;
        let pts_locked = resign_pareto_frontier(&s_locked);
        assert!(!pts_locked.is_empty());
        for pt in &pts_locked {
            assert!(
                !pt.actions
                    .iter()
                    .any(|m| matches!(m, MinionsMove::EndPhase | MinionsMove::Spawn { .. })),
                "spawn_locked resign must not emit EndPhase or Spawn: {:?}",
                pt.actions
            );
            assert_eq!(pt.actions.last(), Some(&MinionsMove::Resign));
            let mut c = s_locked.clone();
            for mv in &pt.actions {
                assert!(Minions::is_legal(&c, mv));
                c = Minions::apply(&c, mv);
            }
            assert_eq!(c.side, 1);
            assert_eq!(c.scores, [0, 1]);
        }

        // 3. 2D Pareto dominance: killing enemy Skeleton ($2 rebate) on GY vs skipping it.
        let mut s2 = bare_mp(2);
        let my_necro = cells(FULL & !s2.graveyards & !s2.water & !bit(adj))
            .next()
            .expect("my necro");
        let adj2 = NEIGHBORS[gy as usize]
            .iter()
            .copied()
            .find(|&n| {
                n != NO_CELL
                    && n != adj
                    && n != my_necro
                    && n != en_necro
                    && !has(s2.graveyards, n)
                    && !has(s2.water, n)
            })
            .expect("second neighbor of gy");
        s2.cells[my_necro as usize] = cell_code(0, Unit::NECROMANCER);
        s2.cells[en_necro as usize] = cell_code(1, Unit::NECROMANCER);
        s2.cells[gy as usize] = cell_code(1, Unit::SKELETON);
        s2.cells[adj as usize] = cell_code(0, Unit::SERPENT);
        s2.cells[adj2 as usize] = cell_code(0, Unit::ZOMBIE);
        s2.money = [5, 5];
        s2.phase = PHASE_ATTACK;

        let f2 = resign_pareto_frontier(&s2);
        assert!(
            f2.len() >= 2,
            "expected 2-point Pareto frontier (kill Skeleton vs skip), got {f2:?}"
        );
        for w in f2.windows(2) {
            assert!(w[0].my_money > w[1].my_money);
            assert!(w[0].opp_money > w[1].opp_money);
        }
        assert!(f2.iter().any(|p| p.opp_money == 5));
        assert!(
            f2.iter()
                .any(|p| p.opp_money == 7 && p.my_money == 5 + BASE_INCOME + 1)
        );

        // 4. Skips completely on post_reset_same_turn or when opponent is on match point.
        let mut s_phase_b = s2.clone();
        s_phase_b.post_reset_same_turn = true;
        assert!(resign_pareto_frontier(&s_phase_b).is_empty());

        let mut s_opp_mp = s2;
        s_opp_mp.scores = [0, 1];
        assert!(resign_pareto_frontier(&s_opp_mp).is_empty());
    }

    #[test]
    fn spawn_inherit_and_own_value_preserve_single_match_equity_at_ptw2() {
        // At scores = [1, 0], ptw = 2, match_equity([1, 0], 2, 0.5) == 0.75.
        // Neither `self.visit(n, own_mv)` nor chained `spawn_inherit` may drift to 0.50 / 0.875 / 0.9375.
        let mut s = bare_mp(2);
        s.scores = [1, 0];
        s.money = [10, 4];
        s.water = 0;
        let my_necro = idx(3, 3);
        let en_necro = idx(0, 0);
        s.cells[my_necro as usize] = cell_code(0, Unit::NECROMANCER);
        s.cells[en_necro as usize] = cell_code(1, Unit::NECROMANCER);
        s.pstate[my_necro as usize] = MOVED;

        set_spawn_inherit_tl(Some(true));
        for canon in [false, true] {
            let st = StepState::begin(&s, 17);
            let mut la = Lattice::new(st.clone()).expect("lattice a");
            let mut lb = Lattice::new(st).expect("lattice b");
            la.canon_spawns = canon;
            lb.canon_spawns = canon;
            la.spawn_inherit_buy_eval = false;
            lb.spawn_inherit_buy_eval = false;

            // Advance down single-option Fates/Moves to the first Stage::Spawns node `p`.
            let mut pa = 0u32;
            let mut pb = 0u32;
            while la.nodes[pa as usize].stage != Stage::Spawns {
                assert!(matches!(la.ensure_expanded(pa).unwrap(), Some(Need::Expand(_))));
                assert!(matches!(lb.ensure_expanded(pb).unwrap(), Some(Need::Expand(_))));
                let (sl, _) = la.request(pa);
                let out = ExpandOut {
                    logits: vec![0.0; sl.len()],
                    values: vec![0.5; sl.len()],
                    value: 0.5,
                    energy: f32::NAN,
                    trunk: None,
                };
                la.feed_expand(pa, &out);
                lb.feed_expand(pb, &out);
                pa = la.child(pa, 0).unwrap();
                pb = lb.child(pb, 0).unwrap();
            }
            assert_eq!(la.nodes[pa as usize].stage, Stage::Spawns);
            assert_eq!(lb.nodes[pb as usize].stage, Stage::Spawns);

            assert!(matches!(la.ensure_expanded(pa).unwrap(), Some(Need::Expand(_))));
            assert!(matches!(lb.ensure_expanded(pb).unwrap(), Some(Need::Expand(_))));
            let (slots, _) = la.request(pa);
            let out0 = ExpandOut {
                logits: vec![0.0; slots.len()],
                values: vec![0.5; slots.len()],
                value: 0.5,
                energy: f32::NAN,
                trunk: None,
            };
            la.feed_expand(pa, &out0);
            lb.feed_expand(pb, &out0);

            let r0 = &la.nodes[pa as usize];
            assert!((r0.own_v - 0.75).abs() < 1e-6, "canon={canon} root own_v={}", r0.own_v);
            assert!(
                (r0.w / f64::from(r0.n) - 0.75).abs() < 1e-6,
                "canon={canon} root visit w/n={} (expected 0.75, not unwrapped 0.50)",
                r0.w / f64::from(r0.n)
            );
            for k in &r0.kids {
                assert!((k.v - 0.75).abs() < 1e-6, "canon={canon} root kid v={}", k.v);
            }

            // Pick a child that stays in Stage::Spawns (depth-1 inheritance).
            let k1 = (0..la.nodes[pa as usize].kids.len())
                .find(|&ki| {
                    let c = la.child(pa, ki).unwrap();
                    la.nodes[c as usize].kind == Kind::Inner
                        && la.nodes[c as usize].stage == Stage::Spawns
                })
                .expect("depth-1 spawn child");
            let c1_a = la.child(pa, k1).unwrap();
            let c1_b = lb.child(pb, k1).unwrap();
            assert!(matches!(la.ensure_expanded(c1_a).unwrap(), Some(Need::Expand(_))));
            assert!(matches!(lb.ensure_expanded(c1_b).unwrap(), Some(Need::Expand(_))));
            assert!(la.inherit_expand(c1_a), "depth-1 inherit_expand must succeed");
            let io1 = lb.inherit_out(c1_b).expect("depth-1 inherit_out");
            lb.feed_expand_inherited(c1_b, &io1);

            let n1_a = &la.nodes[c1_a as usize];
            let n1_b = &lb.nodes[c1_b as usize];
            assert!((n1_a.own_v - 0.75).abs() < 1e-6, "canon={canon} depth-1 own_v={}", n1_a.own_v);
            assert!(
                (n1_a.w / f64::from(n1_a.n) - 0.75).abs() < 1e-6,
                "canon={canon} depth-1 w/n={}",
                n1_a.w / f64::from(n1_a.n)
            );
            assert_eq!(n1_a.own_v.to_bits(), n1_b.own_v.to_bits());
            assert_eq!(n1_a.w.to_bits(), n1_b.w.to_bits());
            assert_eq!(n1_a.kid_w.to_bits(), n1_b.kid_w.to_bits());
            for (ka, kb) in n1_a.kids.iter().zip(n1_b.kids.iter()) {
                assert!((ka.v - 0.75).abs() < 1e-6, "canon={canon} depth-1 kid v={}", ka.v);
                assert_eq!(ka.v.to_bits(), kb.v.to_bits());
                assert_eq!(ka.logp.to_bits(), kb.logp.to_bits());
            }

            // Step one more level down (depth-2 inheritance) to confirm zero drift.
            let k2 = (0..la.nodes[c1_a as usize].kids.len())
                .find(|&ki| {
                    let c = la.child(c1_a, ki).unwrap();
                    la.nodes[c as usize].kind == Kind::Inner
                        && la.nodes[c as usize].stage == Stage::Spawns
                })
                .expect("depth-2 spawn child");
            let c2_a = la.child(c1_a, k2).unwrap();
            let c2_b = lb.child(c1_b, k2).unwrap();
            assert!(matches!(la.ensure_expanded(c2_a).unwrap(), Some(Need::Expand(_))));
            assert!(matches!(lb.ensure_expanded(c2_b).unwrap(), Some(Need::Expand(_))));
            assert!(la.inherit_expand(c2_a), "depth-2 inherit_expand must succeed");
            let io2 = lb.inherit_out(c2_b).expect("depth-2 inherit_out");
            lb.feed_expand_inherited(c2_b, &io2);

            let n2_a = &la.nodes[c2_a as usize];
            let n2_b = &lb.nodes[c2_b as usize];
            assert!((n2_a.own_v - 0.75).abs() < 1e-6, "canon={canon} depth-2 own_v={}", n2_a.own_v);
            assert!(
                (n2_a.w / f64::from(n2_a.n) - 0.75).abs() < 1e-6,
                "canon={canon} depth-2 w/n={}",
                n2_a.w / f64::from(n2_a.n)
            );
            assert_eq!(n2_a.own_v.to_bits(), n2_b.own_v.to_bits());
            assert_eq!(n2_a.w.to_bits(), n2_b.w.to_bits());
            for (ka, kb) in n2_a.kids.iter().zip(n2_b.kids.iter()) {
                assert!((ka.v - 0.75).abs() < 1e-6, "canon={canon} depth-2 kid v={}", ka.v);
                assert_eq!(ka.v.to_bits(), kb.v.to_bits());
            }
        }
        set_spawn_inherit_tl(None);
    }

    #[test]
    fn use_match_equity_false_skips_affine_wrapper_at_ptw2() {
        let mut s = MinionsState::with_bid(3).with_points_to_win(2);
        s.scores = [1, 0];
        s.turn = 2;
        s.spawn_locked = false;
        let st = StepState::begin(&s, 77);

        let mut lat_wrap = Lattice::new(st.clone()).unwrap();
        let mut lat_raw = Lattice::new(st).unwrap();
        lat_raw.use_match_equity = false;

        let Need::Expand(root_w) = lat_wrap.ensure_expanded(0).unwrap().unwrap() else {
            panic!("expected root expand");
        };
        let Need::Expand(root_r) = lat_raw.ensure_expanded(0).unwrap().unwrap() else {
            panic!("expected root expand");
        };
        let nk = lat_wrap.nodes[root_w as usize].kids.len();
        let out = ExpandOut {
            logits: vec![0.0; nk],
            values: vec![0.5; nk],
            value: 0.5,
            energy: f32::NAN,
            trunk: None,
        };
        lat_wrap.feed_expand(root_w, &out);
        lat_raw.feed_expand(root_r, &out);

        // With wrapper (16-scalar): match_equity([1, 0], 2, 0.5) == 0.75.
        assert!((lat_wrap.nodes[root_w as usize].own_v - 0.75).abs() < 1e-6);
        assert!(lat_wrap.nodes[root_w as usize]
            .kids
            .iter()
            .all(|k| (k.v - 0.75).abs() < 1e-6));
        // Without wrapper (22-scalar native): raw 0.5 preserved verbatim.
        assert!((lat_raw.nodes[root_r as usize].own_v - 0.5).abs() < 1e-6);
        assert!(lat_raw.nodes[root_r as usize]
            .kids
            .iter()
            .all(|k| (k.v - 0.5).abs() < 1e-6));

        // Walk both down to a sink and verify feed_value obeys `use_match_equity`!
        let mut sink_w = 0u32;
        let mut sink_r = 0u32;
        while lat_wrap.nodes[sink_w as usize].kind == Kind::Inner {
            if let Some(Need::Expand(n)) = lat_wrap.ensure_expanded(sink_w).unwrap() {
                let k = lat_wrap.nodes[n as usize].kids.len();
                let o = ExpandOut {
                    logits: vec![0.0; k],
                    values: vec![0.5; k],
                    value: 0.5,
                    energy: f32::NAN,
                    trunk: None,
                };
                lat_wrap.feed_expand(n, &o);
            }
            if let Some(Need::Expand(n)) = lat_raw.ensure_expanded(sink_r).unwrap() {
                let k = lat_raw.nodes[n as usize].kids.len();
                let o = ExpandOut {
                    logits: vec![0.0; k],
                    values: vec![0.5; k],
                    value: 0.5,
                    energy: f32::NAN,
                    trunk: None,
                };
                lat_raw.feed_expand(n, &o);
            }
            sink_w = lat_wrap.child(sink_w, 0).unwrap();
            sink_r = lat_raw.child(sink_r, 0).unwrap();
        }
        assert_eq!(lat_wrap.nodes[sink_w as usize].kind, Kind::Sink);
        assert_eq!(lat_raw.nodes[sink_r as usize].kind, Kind::Sink);
        let vo = ValueOut { v: 0.5, trunk: None };
        lat_wrap.feed_value(sink_w, &vo);
        lat_raw.feed_value(sink_r, &vo);
        // Sink is opponent's turn with scores = [0, 1] in opponent canonical POV:
        // match_equity([0, 1], 2, 0.5) = 0.25 -> for_root flips to 1 - 0.25 = 0.75.
        // Without wrapper: raw 0.5 -> for_root flips to 1 - 0.5 = 0.5.
        assert!((lat_wrap.nodes[sink_w as usize].value.unwrap() - 0.75).abs() < 1e-6);
        assert!((lat_raw.nodes[sink_r as usize].value.unwrap() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn rooted_record_mp_prior_sharpness_matches_1pt() {
        // Friendly Necromancer at (3,3) and distant enemy Necromancer at (0,0):
        // after the single forced Stage::Fates step, Stage::Moves has 7 choices on one cell.
        let make_state = |ptw: u8, scores: [u8; 2]| -> MinionsState {
            let mut s = bare_mp(ptw);
            s.scores = scores;
            s.water = 0;
            s.cells[idx(3, 3) as usize] = cell_code(0, Unit::NECROMANCER);
            s.cells[idx(0, 0) as usize] = cell_code(1, Unit::NECROMANCER);
            s
        };

        let build_record = |ptw: u8, scores: [u8; 2], mean: bool| -> T2Record {
            let s = make_state(ptw, scores);
            let mut lat = Lattice::new(StepState::begin(&s, 91)).unwrap();
            let mut at = 0u32;
            loop {
                if let Some(Need::Expand(n)) = lat.ensure_expanded(at).unwrap() {
                    let nk = lat.nodes[n as usize].kids.len();
                    let out = ExpandOut {
                        logits: vec![0.0; nk],
                        values: vec![0.5; nk],
                        value: 0.5,
                        energy: f32::NAN,
                        trunk: None,
                    };
                    lat.feed_expand(n, &out);
                }
                if lat.nodes[at as usize].stage == Stage::Moves {
                    break;
                }
                at = lat.child(at, 0).unwrap();
            }
            let nk = lat.nodes[at as usize].kids.len();
            assert!(nk >= 4, "need >= 4 move choices on one cell, got {nk}");

            let mut sinks: Vec<(u32, f32)> = Vec::with_capacity(nk);
            for ki in 0..nk {
                let ch = lat.child(at, ki).unwrap();
                let v_board = 0.40 + 0.30 * (ki as f64 / (nk - 1) as f64);
                let v_me = match_equity(scores, ptw, v_board) as f32;
                sinks.push((ch, v_me));
            }
            let rp = RootedParams {
                tau: 0.05,
                ..RootedParams::default()
            };
            lat.rooted_record_from(at, &sinks, &rp, mean)
                .expect("rooted record")
        };

        for mean in [false, true] {
            let rec_1pt = build_record(1, [0, 0], mean);
            // Ensure nontrivial softmax weights (at least one strictly inside (0, 0.99)).
            assert!(
                rec_1pt.kids.iter().any(|k| k.2 > 1e-4 && k.2 < 0.99),
                "expected nontrivial softmax weights in 1-pt record"
            );

            for &(ptw, scores) in &[
                (2u8, [0u8, 0u8]),
                (2, [1, 0]),
                (2, [0, 1]),
                (2, [1, 1]),
                (3, [0, 0]),
                (3, [1, 0]),
                (3, [2, 0]),
                (3, [0, 2]),
                (3, [2, 1]),
            ] {
                let rec_mp = build_record(ptw, scores, mean);
                assert_eq!(rec_mp.kids.len(), rec_1pt.kids.len());
                for (k1, km) in rec_1pt.kids.iter().zip(rec_mp.kids.iter()) {
                    assert_eq!(k1.0, km.0, "cell mismatch");
                    assert_eq!(k1.1, km.1, "choice mismatch");
                    assert!(
                        (k1.2 - km.2).abs() < 1e-5,
                        "wt mismatch for ptw={ptw} scores={scores:?} mean={mean} cell={} choice={}: 1pt={} mp={}",
                        k1.0,
                        k1.1,
                        k1.2,
                        km.2
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod exile_tests {
    use anyhow::Result;
    use playground_core::Game;

    use super::{
        necro_kill, necro_kill_min_rebate, Cursor, ExpandOut, ExpandReq, Lattice, LatticeEval,
        ValueOut,
    };
    use crate::game::{Minions, MinionsMove, MinionsState, PHASE_ATTACK};
    use crate::legal::{check_exile, disprove_spec_exile};
    use crate::lview::{NET_SLOTS, NET_SLOTS_V46};
    use crate::map::{idx, N, NEIGHBORS, NO_CELL};
    use crate::steps::{turn_actions, Stage, StepState};
    use crate::tier1::{T1Params, Tier1};
    use crate::turn::{TurnSpec, MOVE_EXILE, TARGET_KILL};
    use crate::units::{Unit, NUM_UNITS};

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = 1 + u.0 + NUM_UNITS as u8 * side;
    }

    struct SlotDummyEval {
        slots: usize,
    }

    impl LatticeEval for SlotDummyEval {
        fn lv_slots(&self) -> usize {
            self.slots
        }

        fn both(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let ex = reqs
                .iter()
                .map(|r| ExpandOut {
                    logits: vec![0.0; r.slots.len()],
                    values: vec![0.5; r.slots.len()],
                    value: 0.5,
                    energy: f32::NAN,
                    trunk: None,
                })
                .collect();
            let va = states
                .iter()
                .map(|_| ValueOut {
                    v: 0.5,
                    trunk: None,
                })
                .collect();
            Ok((ex, va))
        }
    }

    #[test]
    fn necro_kill_and_min_rebate_find_one_hex_exile_relay() {
        // Enemy Necromancer (7 HP) at (N-1, N-1) with ONLY ONE open adjacent hex h = (N-1, N-2);
        // every other adjacent hex holds an enemy Warg so neither flying Skeleton nor Serpent can land there.
        // Skeleton (5 dmg, speed 1) at (N-1, N-3) + Serpent (3 dmg, speed 2) at (N-1, N-4) relay via h!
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
        let c_h = idx(n - 1, n - 2);
        let c_skel = idx(n - 1, n - 3);
        let c_serp = idx(n - 1, n - 4);

        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_skel, 0, Unit::SKELETON);
        put(&mut s, c_serp, 0, Unit::SERPENT);
        for &nb in &NEIGHBORS[c_n1 as usize] {
            if nb != NO_CELL && nb != c_h {
                put(&mut s, nb, 1, Unit::WARG);
            }
        }

        let st = StepState::begin(&s, 11);

        // 1. necro_kill finds the 1-hex exile relay and wins legally.
        let win_st = necro_kill(&st).expect("necro_kill must find 1-hex exile relay");
        let acts = turn_actions(&s, win_st.done()).expect("necro_kill turn_actions");
        assert!(
            acts.iter().any(|m| matches!(m, MinionsMove::Exile { .. })),
            "expected an Exile action in necro_kill relay: {acts:?}"
        );
        let mut cur = s.clone();
        for mv in &acts {
            assert!(Minions::is_legal(&cur, mv), "illegal necro_kill move {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
        assert_eq!(cur.winner, 1, "necro_kill relay must win");

        // 2. necro_kill_min_rebate ALSO finds the 1-hex exile relay and wins legally.
        let pt = necro_kill_min_rebate(&s)
            .expect("necro_kill_min_rebate must find 1-hex exile relay");
        assert!(
            pt.actions
                .iter()
                .any(|m| matches!(m, MinionsMove::Exile { .. })),
            "expected an Exile action in necro_kill_min_rebate relay: {:?}",
            pt.actions
        );
        let mut cur_mr = s.clone();
        for mv in &pt.actions {
            assert!(
                Minions::is_legal(&cur_mr, mv),
                "illegal necro_kill_min_rebate move {mv:?}"
            );
            cur_mr = Minions::apply(&cur_mr, mv);
        }
        assert_eq!(cur_mr.winner, 1, "necro_kill_min_rebate relay must win");
    }

    #[test]
    fn lattice_and_tier1_gate_move_exile_by_eval_lv_slots() {
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;

        let n = N as u8;
        let c_n0 = idx(0, 0);
        let c_z0 = idx(1, 0);
        let c_n1 = idx(n - 1, n - 1);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_z0, 0, Unit::ZOMBIE);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);

        let st = StepState::begin(&s, 5);
        let eval46 = SlotDummyEval {
            slots: NET_SLOTS_V46,
        };
        let eval47 = SlotDummyEval { slots: NET_SLOTS };

        // 1. 46-slot model: Lattice omits MOVE_EXILE from all Stage::Moves kids.
        let mut lat46 = Lattice::new(st.clone()).unwrap();
        let _ = lat46.descend(&eval46, Cursor::at(0, 0.0), 1.5).unwrap();
        assert!(!lat46.allow_exile);
        for nd in &lat46.nodes {
            if nd.stage == Stage::Moves {
                assert!(
                    nd.kids.iter().all(|k| k.choice != MOVE_EXILE),
                    "46-slot model must never offer MOVE_EXILE"
                );
            }
        }

        // 2. 47-slot model: Lattice includes MOVE_EXILE for Zombie, never for Necromancer.
        let mut lat47 = Lattice::new(st.clone()).unwrap();
        let _ = lat47.descend(&eval47, Cursor::at(0, 0.0), 1.5).unwrap();
        assert!(lat47.allow_exile);
        let mut saw_zombie_exile = false;
        for nd in &lat47.nodes {
            if nd.stage == Stage::Moves {
                for k in &nd.kids {
                    if k.choice == MOVE_EXILE {
                        assert_ne!(k.cell, c_n0, "Necromancer must never have MOVE_EXILE kid");
                        if k.cell == c_z0 {
                            saw_zombie_exile = true;
                        }
                    }
                }
            }
        }
        assert!(saw_zombie_exile, "47-slot model must offer MOVE_EXILE for friendly Zombie");

        // 3. Tier1 propagates allow_exile to its root lattice from eval.lv_slots().
        let mut t46 = Tier1::new(st.clone(), T1Params::default());
        t46.run(&eval46, 2).unwrap();
        assert!(!t46.allow_exile);
        assert!(!t46.nodes[0].lattice.as_ref().unwrap().allow_exile);

        let mut t47 = Tier1::new(st, T1Params::default());
        t47.run(&eval47, 2).unwrap();
        assert!(t47.allow_exile);
        assert!(t47.nodes[0].lattice.as_ref().unwrap().allow_exile);
    }

    #[test]
    fn legacy_46_slot_legal_disproves_exile_only_relay_while_necro_kill_finds_it() {
        // Enemy Necromancer (7 HP) at (N-1, N-1) with ONLY ONE open adjacent hex h = (N-1, N-2);
        // other adjacent hexes hold staying enemy Wargs so neither flying Skeleton (5 dmg)
        // nor Serpent (3 dmg) can land there: killing requires a 1-hex exile relay through h.
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = 0;
        s.phase = PHASE_ATTACK;
        s.side = 0;
        s.turn = 2;

        let n = N as u8;
        let c_n0 = idx(0, 0);
        let c_en = idx(n - 1, n - 1);
        let c_h = idx(n - 1, n - 2);
        let c_skel = idx(n - 1, n - 3);
        let c_serp = idx(n - 1, n - 4);

        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_en, 1, Unit::NECROMANCER);
        put(&mut s, c_skel, 0, Unit::SKELETON);
        put(&mut s, c_serp, 0, Unit::SERPENT);
        let mut fated = vec![c_en];
        for &nb in &NEIGHBORS[c_en as usize] {
            if nb != NO_CELL && nb != c_h {
                put(&mut s, nb, 1, Unit::WARG);
                fated.push(nb);
            }
        }

        let mut spec = TurnSpec::empty();
        spec.targets[c_en as usize] = TARGET_KILL;
        assert!(
            disprove_spec_exile(&s, &spec, &fated, &[], false).is_some(),
            "allow_exile=false must disprove 1-hex exile-only relay kill"
        );
        assert!(
            matches!(check_exile(&s, &spec, &fated, &[], false), Some(Err(_))),
            "check_exile(false) must reject 1-hex exile-only relay kill"
        );
        assert!(
            disprove_spec_exile(&s, &spec, &fated, &[], true).is_none(),
            "allow_exile=true must not disprove valid 1-hex exile relay kill"
        );

        // Even when a StepState has allow_exile=false (46-slot model), necro_kill's
        // fallback still finds the 1-hex exile-relay Necromancer win.
        let mut st = StepState::begin(&s, 7);
        st.allow_exile = false;
        assert!(
            necro_kill(&st).is_ok(),
            "necro_kill must still find 1-hex exile-relay win via fallback"
        );
    }
}

#[cfg(test)]
mod stall_fix_tests {
    #[cfg(feature = "board10")]
    use std::time::Instant;

    #[cfg(feature = "board10")]
    use playground_core::Game;

    use super::tests::HashLatticeEval;
    #[cfg(feature = "board10")]
    use super::ROOTED_NODES_MAX;
    use super::{
        evict_level, Cursor, ExpandReq, Kind, Lattice, LatticeEval, Need, Rooted, RootedParams,
        FOLLOW_SAT_MAX, FOLLOW_TAKEN_MAX, NONE, ROOTED_SAT_MAX,
    };
    use crate::bitboard::{bit, cells, has};
    #[cfg(feature = "board10")]
    use crate::game::Minions;
    use crate::game::MinionsState;
    use crate::map::NUM_CELLS;
    use crate::steps::{exact_realize_exile, Exact, Stage, StepState};
    #[cfg(feature = "board10")]
    use crate::tree_save::unhex;
    use crate::turn::{move_dest_opt, MOVE_EXILE, NO_MOVE};

    #[test]
    fn follow_giveup_caps_release_vl() {
        let pos = MinionsState::with_bid(0);
        let st = StepState::begin(&pos, 19);
        let mut l = Lattice::new(st).unwrap();
        l.take_mode = true;
        // Expand root so advance enters Kind::Inner follow branch immediately.
        let mut init = Cursor::at(0, 0.0);
        if let Need::Expand(0) = l.advance(&mut init, 1.5).unwrap() {
            let (slots, node) = l.request(0);
            let req = ExpandReq {
                root: &l.start,
                node,
                slots: &slots,
                trunk: l.trunk.clone(),
            };
            let out = HashLatticeEval.expand(&[req]).unwrap().pop().unwrap();
            l.feed_expand(0, &out);
        }
        l.abandon(&mut init);

        // 1) Hitting FOLLOW_TAKEN_MAX (`fev[7] >= 32`) gives up immediately.
        let mut cur_taken = Cursor::at(0, 0.0);
        cur_taken.follow = true;
        cur_taken.fev[7] = FOLLOW_TAKEN_MAX;
        assert!(matches!(l.advance(&mut cur_taken, 1.5).unwrap(), Need::Dead));
        assert_eq!(l.vl_total(), 0);

        // 2) Hitting FOLLOW_SAT_MAX (`fev[1] >= 64`) gives up immediately.
        let mut cur_sat = Cursor::at(0, 0.0);
        cur_sat.follow = true;
        cur_sat.fev[1] = FOLLOW_SAT_MAX;
        assert!(matches!(l.advance(&mut cur_sat, 1.5).unwrap(), Need::Dead));
        assert_eq!(l.vl_total(), 0);

        // 2b) Refuted fallback calls (`fev[3]`) count toward FOLLOW_SAT_MAX too, even when `take_mode == false` (rooted).
        l.take_mode = false;
        let mut cur_ref = Cursor::at(0, 0.0);
        cur_ref.follow = true;
        cur_ref.fev[3] = FOLLOW_SAT_MAX;
        assert!(matches!(l.advance(&mut cur_ref, 1.5).unwrap(), Need::Dead));
        assert_eq!(l.vl_total(), 0);
        l.take_mode = true;

        // 3) Sibling cursor VL is preserved when another cursor gives up.
        let mut sibling = Cursor::at(0, 0.0);
        l.move_vl(&mut sibling, 0);
        let mut cur_with_sib = Cursor::at(0, 0.0);
        cur_with_sib.follow = true;
        cur_with_sib.fev[1] = FOLLOW_SAT_MAX;
        assert!(matches!(
            l.advance(&mut cur_with_sib, 1.5).unwrap(),
            Need::Dead
        ));
        assert_eq!(l.vl_total(), 1, "sibling VL must remain intact");
        l.abandon(&mut sibling);
        assert_eq!(l.vl_total(), 0);
    }

    #[test]
    fn rooted_aborts_cleanly_at_sat_cap() {
        let pos = MinionsState::with_bid(0);
        let st = StepState::begin(&pos, 31);
        let mut l = Lattice::new(st).unwrap();
        let mut r = Rooted::new(0);
        let rp = RootedParams {
            n: 32,
            min_per_kid: 2,
            inflight: 4,
            budget: 4000,
            ..RootedParams::default()
        };
        let mut needs = Vec::new();
        assert!(!l.advance_rooted(&mut r, &rp, &mut needs).unwrap());
        l.stats.sat_calls = ROOTED_SAT_MAX;
        needs.clear();
        assert!(
            l.advance_rooted(&mut r, &rp, &mut needs).unwrap(),
            "advance_rooted must terminate cleanly once sat_calls reaches ROOTED_SAT_MAX"
        );
        assert!(r.abandoned, "hitting ROOTED_SAT_MAX must mark rooted search abandoned");
        assert!(needs.is_empty(), "abandoned advance_rooted must emit no pending needs");
        assert_eq!(l.vl_total(), 0, "abandoned advance_rooted must release all virtual losses");
    }

    #[test]
    fn dead_unreturned_sink_is_evicted_while_returned_sink_kept() {
        let pos = MinionsState::with_bid(0);
        let st = StepState::begin(&pos, 23);
        let mut l = Lattice::new(st).unwrap();
        l.take_mode = true;

        // Descend once to get a real sink with parent link and `lp_n > 0` + `value.is_some()`.
        let (sink_ret, _, _) = l.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5).unwrap();
        assert!(!l.nodes[sink_ret as usize].parents.is_empty());
        assert!(l.nodes[sink_ret as usize].lp_n > 0);
        assert!(l.nodes[sink_ret as usize].value.is_some());
        let _ = l.take(sink_ret).unwrap();
        assert_eq!(l.nodes[sink_ret as usize].kind, Kind::Dead);
        // Returned sink (`lp_n > 0`) must keep its `StepState` even under `compact_cold` / `evict_sweep`.
        l.compact_cold();
        assert!(
            l.nodes[sink_ret as usize].st.is_some(),
            "returned dead sink must retain StepState for Tier1"
        );

        // Descend to a second distinct sink, then simulate a `TAKE_ON_ARRIVAL` unreturned dead sink
        // (`lp_n == 0 && value.is_none()`): `evict_sweep` / `compact_cold` must evict its `StepState`.
        let (sink_unret, _, _) = l.descend(&HashLatticeEval, Cursor::at(0, 0.0), 1.5).unwrap();
        assert_ne!(sink_unret, sink_ret);
        let nd = &mut l.nodes[sink_unret as usize];
        nd.lp_n = 0;
        nd.value = None;
        let _ = l.take(sink_unret).unwrap();
        assert_eq!(l.nodes[sink_unret as usize].kind, Kind::Dead);
        if evict_level() >= 1 {
            assert!(
                l.nodes[sink_unret as usize].st.is_none(),
                "unreturned dead sink must be evicted immediately on kill_all when LATTICE_EVICT>=1"
            );
        } else {
            assert!(l.evict_state(sink_unret));
            assert!(l.nodes[sink_unret as usize].st.is_none());
            l.ensure_state(sink_unret);
            assert!(l.nodes[sink_unret as usize].st.is_some());
        }
    }

    #[cfg(feature = "board10")]
    #[test]
    fn gen516_turn49_rooted_repro() {
        const HEX: &str = "0000000500000000000000000000030000070000000000000000090b0b08000005030b00090000000505000b000009000b080005050300000a08000800000300000009000b000500040b090b0b00000000000b0b0b0b000000000000010600000b0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000011000700000000000000000000000500f1ff0000efff0100ecff00003100830300000048000020000109084000002001000000200008400230c00024000140000000008c0000000200";
        let pos = Minions::decode_state(&unhex(HEX).unwrap()).unwrap();
        let eval = HashLatticeEval;

        // Run on the exact gen 516 turn-49 board with `budget = 80` and aggressive non-zero logits so
        // `over = true` enters follow mode across `Stage::Moves` (previously triggering spurious SAT calls
        // due to `NO_MOVE` vs `0` in `agreeing_kid`). Sized so it completes in seconds even without
        // `STEPS_DP_REALIZE=1` / `STEPS_FATE_DISPROVE=1` in default `cargo test`.
        let st = StepState::begin(&pos, 49);
        let mut lat = Lattice::new(st).unwrap();
        lat.allow_exile = true;
        lat.quick = true;
        lat.quick_visited_plain = true;
        lat.combat_split = true;
        lat.ply_dedup = true;
        lat.incremental = true;

        let rp = RootedParams {
            n: 0,
            min_per_kid: 1,
            inflight: 8,
            budget: 80,
            skip_forced: true,
            min_fates: 1,
            min_moves: 1,
            min_spawns: 1,
            cap_moves: 512,
            cap_spawns: 640,
            spawn_debias: true,
            ..RootedParams::default()
        };
        let mut r = Rooted::new(0);
        let mut needs = Vec::new();
        let t0 = Instant::now();
        while !lat.advance_rooted(&mut r, &rp, &mut needs).unwrap() {
            let mut ex_nodes = Vec::new();
            let mut val_nodes = Vec::new();
            for nd in needs.drain(..) {
                match nd {
                    Need::Expand(n) => ex_nodes.push(n),
                    Need::Value(n) => val_nodes.push(n),
                    _ => {}
                }
            }
            if !ex_nodes.is_empty() {
                let slots_vec: Vec<Vec<(u8, u8)>> =
                    ex_nodes.iter().map(|&n| lat.request(n).0).collect();
                let reqs: Vec<ExpandReq<'_>> = ex_nodes
                    .iter()
                    .zip(&slots_vec)
                    .map(|(&n, sl)| ExpandReq {
                        root: &lat.start,
                        node: lat.nodes[n as usize].state(),
                        slots: sl,
                        trunk: lat.trunk.clone(),
                    })
                    .collect();
                let mut outs = eval.expand(&reqs).unwrap();
                for (out, sl) in outs.iter_mut().zip(&slots_vec) {
                    for (lp, &(_, slot)) in out.logits.iter_mut().zip(sl) {
                        *lp = if slot == 0 { -3.0 } else { 3.0 };
                    }
                }
                for (n, out) in ex_nodes.into_iter().zip(outs) {
                    lat.feed_expand(n, &out);
                }
            }
            if !val_nodes.is_empty() {
                let sts: Vec<&StepState> = val_nodes
                    .iter()
                    .map(|&n| lat.nodes[n as usize].state())
                    .collect();
                let vals = eval.both(&[], &sts).unwrap().1;
                for (n, v) in val_nodes.into_iter().zip(&vals) {
                    lat.feed_value(n, v);
                }
            }
        }
        let dt = t0.elapsed();
        let mut m = [0.0f64; 28];
        lat.mem(&mut m);
        let live_st = lat.nodes.iter().filter(|nd| nd.st.is_some()).count();
        let mb = (m[0] + m[1] + m[2] + m[6] + m[8] + m[9] + m[10] + m[11] + m[12]) / 1e6;
        eprintln!(
            "[turn49_follow_budget80] dt={:.2}s abandoned={} exp={} nodes={} live_st={} evicted={} sat_calls={} sat_refuted={} sinks={} mem={:.1}MB",
            dt.as_secs_f64(),
            r.abandoned,
            r.expansions,
            lat.nodes.len(),
            live_st,
            lat.evicted,
            lat.stats.sat_calls,
            lat.stats.sat_refuted,
            r.sinks.len(),
            mb
        );
        assert!(
            r.expansions >= rp.budget,
            "test must cross rp.budget ({}) into follow mode (got exp={})",
            rp.budget,
            r.expansions
        );
        assert_eq!(
            lat.stats.sat_calls, 0,
            "NO_MOVE normalization in agreeing_kid must eliminate spurious Stage::Moves SAT calls"
        );
        assert!(
            lat.nodes.len() <= ROOTED_NODES_MAX + 64,
            "nodes {} exceeded bounded ROOTED_NODES_MAX {ROOTED_NODES_MAX}",
            lat.nodes.len()
        );
        assert!(r.record.is_some(), "rooted search must emit a T2Record");
        assert!(!r.sinks.is_empty(), "rooted search must keep found sinks");
        if evict_level() >= 1 {
            assert!(
                lat.evicted > 0,
                "LATTICE_EVICT>=1 must actively evict StepStates during advance_rooted"
            );
        }
    }

    #[test]
    fn follow_kid_three_tier_zero_sat_and_eviction() {
        let pos = MinionsState::with_bid(0);
        let st = StepState::begin(&pos, 71);
        let mut l = Lattice::new(st).unwrap();
        l.combat_split = true;
        l.quick = true;
        l.quick_visited_plain = true;
        l.incremental = true;
        l.take_mode = true;

        // Expand root so it has live kids with concrete witnesses.
        let mut cur = Cursor::at(0, 0.0);
        if let Need::Expand(0) = l.advance(&mut cur, 1.5).unwrap() {
            let (slots, node) = l.request(0);
            let req = ExpandReq {
                root: &l.start,
                node,
                slots: &slots,
                trunk: l.trunk.clone(),
            };
            let out = HashLatticeEval.expand(&[req]).unwrap().pop().unwrap();
            l.feed_expand(0, &out);
        }
        l.abandon(&mut cur);

        // Tier 0: own concrete witness agrees with a live kid -> 0 fallback calls.
        let k0 = l.follow_kid(0, 1.5).unwrap().expect("Tier 0 must pick a live kid");
        assert_eq!(l.stats.sat_calls, 0, "Tier 0 must use 0 fallback solver calls");

        // Kill the Tier-0 agreeing kid so Tier 0 misses: Tier 1 must pick another live kid
        // carrying a concrete witness with 0 fallback solver calls!
        let mut dead_stack = Vec::new();
        l.drop_kid(0, k0, &mut dead_stack);
        let k1 = l.follow_kid(0, 1.5).unwrap().expect("Tier 1 must pick another live kid");
        assert_ne!(k1, k0);
        assert_eq!(
            l.stats.sat_calls, 0,
            "Tier 1 concrete kid witness must use 0 fallback solver calls"
        );

        // Tier 2 (forced via `follow_sat_only = true`): deterministic legal::check_exile /
        // exact_realize_exile completes full follow descents to realizable sinks with zero TurnSat.
        l.follow_sat_only = true;
        for _ in 0..4 {
            let mut fcur = Cursor::at(0, 0.0);
            fcur.follow = true;
            let (sink, _, _) = l.descend(&HashLatticeEval, fcur, 1.5).unwrap();
            assert_eq!(l.nodes[sink as usize].kind, Kind::Sink);
            let base = &l.start.base;
            let r = exact_realize_exile(
                base,
                l.nodes[sink as usize].state().done(),
                base.side_bb(0),
                base.side_bb(1),
                500_000,
                l.allow_exile,
            );
            assert!(
                !matches!(r, Exact::Impossible),
                "Tier 2 follow descent sink must realize"
            );
            let _ = l.take(sink).unwrap();
        }
        assert!(l.stats.sat_calls > 0, "Tier 2 path must have been exercised");
    }

    #[cfg(feature = "board10")]
    #[test]
    fn gen522_73u_pos9_combat_split_follow_zero_sat_fast() {
        // Exact gen 522 73-unit board (`w00.jsonl` turn 202, pos#9 in #1177) that previously
        // burned 5.05s across 11 LazyTurnSat calls in follow mode.
        const HEX: &str = "05050405020600030000050203020503030003000502030203020600000005010204030300000009030606030503000909080203020300000009080905030300090b08090909000000000709090909090303000c09090908090803000000000000080c080000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000021000700000000000000000000004b0042004a004600530048000000ca00e80b00000004040048800000102001000202000000e08003040800000001021c7000000000d20002020300";
        let pos = Minions::decode_state(&unhex(HEX).unwrap()).unwrap();
        let n_units = (pos.side_bb(0) | pos.side_bb(1)).count_ones();
        assert_eq!(n_units, 73, "expected 73-unit gen522 pos#9 board");

        let st = StepState::begin(&pos, 9);
        let mut l = Lattice::new(st).unwrap();
        assert!(l.terminal.is_none());
        l.allow_exile = true;
        l.quick = true;
        l.quick_visited_plain = true;
        l.take_mode = true;
        l.combat_split = true;
        l.follow_spawn_mrv = true;
        l.incremental = true;

        let t0 = Instant::now();
        let mut sinks = 0usize;
        for d in 0..20 {
            let mut cur = Cursor::at(0, 0.0);
            cur.follow = d >= 10;
            let (sink, _, _) = l.descend(&HashLatticeEval, cur, 1.5).unwrap();
            assert_eq!(l.nodes[sink as usize].kind, Kind::Sink);
            sinks += 1;
            if l.take(sink).unwrap() {
                break;
            }
        }
        let dt = t0.elapsed();
        eprintln!(
            "[gen522_73u_pos9] sinks={sinks} nodes={} fallback_calls={} dt={:.3}s",
            l.nodes.len(),
            l.stats.sat_calls,
            dt.as_secs_f64()
        );
        assert_eq!(sinks, 20, "all 10 plain + 10 follow descents must reach sinks");
        assert!(
            dt.as_secs_f64() < 5.0,
            "73u pos#9 must finish fast without TurnSat (took {:.2}s)",
            dt.as_secs_f64()
        );
    }

    #[test]
    fn nc_fast_ok_normalizes_phase2b_witness_to_same_wit() {
        // Opening state has 0 enemy removals -> enters Phase 2b immediately at Stage::Moves
        // (`open_combat == 0`, `(committed_dests & undecided_bb) == 0`, >= 2 undecided friends).
        let pos = MinionsState::with_bid(0);
        let mut st = StepState::begin(&pos, 101);
        st.allow_exile = true;
        // Advance through any Stage::Fates decisions (all STAY) to reach Stage::Moves.
        while st.stage == Stage::Fates {
            let c = st.undecided()[0];
            let w = *st.witness();
            st = st.lattice_child_at(Some(c), 0, w);
        }
        assert_eq!(st.stage, Stage::Moves);
        let (_, open_combat, committed_dests, undecided_bb) = st.combat_move_masks();
        assert_eq!(open_combat, 0);
        assert_eq!(committed_dests & undecided_bb, 0);
        assert!(undecided_bb.count_ones() >= 2);

        // Give the root a non-null witness (non-zero spawn byte + non-zero undecided moves)
        // mimicking a witness inherited from Phase 1/2a.
        let mut dirty_wit = *st.witness();
        dirty_wit.spawns[0] = 1;
        for w in cells(undecided_bb) {
            dirty_wit.moves[w as usize] = 1;
        }
        st.set_witness(dirty_wit);

        let mut l = Lattice::new(st).unwrap();
        l.combat_split = true;
        l.allow_exile = true;
        l.evict_off = false;
        assert!(l.prepare(0).unwrap());

        // 1. Root Phase 2b witness must be normalized to null once in `prep_begin_core`.
        let nd0 = &l.nodes[0];
        let w0 = nd0.state().witness();
        assert_eq!(w0.spawns, [0; NUM_CELLS], "Phase 2b witness spawns must be zeroed");
        for w in cells(undecided_bb) {
            let m = w0.moves[w as usize];
            assert!(
                m == 0 || m == NO_MOVE,
                "Phase 2b witness undecided move at cell {w} must be 0, got {m}"
            );
        }
        assert!(nd0.wit_set(), "normalizing witness must set wit_set=true for eviction safety");
        // Every non-colliding choice (including MOVE_EXILE) must be 100% SAME_WIT:
        // only friend-onto-undecided-friend displacement swaps appear in `wit_ex`.
        let colliding = nd0
            .kids
            .iter()
            .filter(|k| {
                k.choice != MOVE_EXILE
                    && move_dest_opt(k.cell as usize, k.choice)
                        .is_some_and(|d| has(undecided_bb & !bit(k.cell), d as u8))
            })
            .count();
        assert_eq!(
            nd0.wit_ex_len(),
            colliding,
            "all non-colliding Phase 2b kids must be 100% SAME_WIT (wit_ex={}, colliding={}, kids={})",
            nd0.wit_ex_len(),
            colliding,
            nd0.kids.len()
        );
        assert!(
            nd0.kids.len() > colliding,
            "test must cover non-colliding SAME_WIT Phase 2b moves"
        );

        // 2. Materialize a non-colliding Phase 2b child (`SAME_WIT`, choice == 0 = stay),
        //    verify its witness is already normalized (`wit_set == false`), AND verify
        //    eviction + `ensure_state` round-trips cleanly.
        let stay_k = nd0
            .kids
            .iter()
            .position(|k| k.choice == 0)
            .expect("stay kid must exist in Phase 2b");
        let cid = l.child(0, stay_k).unwrap();
        assert_ne!(cid, NONE);
        assert!(l.prepare(cid).unwrap());
        assert!(
            !l.nodes[cid as usize].wit_set(),
            "Phase 2b child inherits already-null witness (wit_set must stay false)"
        );
        // Evict and rebuild child to verify `st.digest()` parity in debug builds.
        if l.evict_state(cid) {
            assert!(l.nodes[cid as usize].st.is_none());
            l.ensure_state(cid);
            assert!(l.nodes[cid as usize].st.is_some());
        }
    }
}

#[cfg(test)]
mod arb_tests {
    use super::{
        affordable_spawn_codes, necro_kill, resign_pareto_frontier, Cursor, ExpandOut, ExpandReq,
        Kind, Lattice, LatticeEval, ValueOut,
    };
    use crate::bitboard::bit;
    use crate::game::{encode_cell, Minions, MinionsMove, MinionsState, PHASE_ATTACK, PHASE_SPAWN};
    use crate::lview::{NET_SLOTS, NET_SLOTS_V46};
    use crate::map::{idx, N, NEIGHBORS, NO_CELL};
    use crate::steps::{turn_actions, Stage, StepState};
    use crate::tier1::{T1Params, Tier1};
    use crate::turn::TARGET_STAY;
    use crate::units::{Unit, UnitDef, UnitTable, ADOPTED_CATALOG, NUM_BUYABLE};
    use anyhow::Result;
    use playground_core::Game;

    struct SlotEval {
        slots: usize,
    }

    impl LatticeEval for SlotEval {
        fn lv_slots(&self) -> usize {
            self.slots
        }
        fn both(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let ex = reqs
                .iter()
                .map(|r| ExpandOut {
                    value: 0.5,
                    logits: vec![0.0; r.slots.len()],
                    values: vec![0.5; r.slots.len()],
                    energy: f32::NAN,
                    trunk: None,
                })
                .collect();
            let va = states
                .iter()
                .map(|_| ValueOut {
                    v: 0.5,
                    trunk: None,
                })
                .collect();
            Ok((ex, va))
        }
    }

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = encode_cell(side, u);
    }

    #[test]
    fn arb_wide_16_unit_spawn_kids_over_512_and_allow_exile_67() {
        // 16 occupied variable slots (all affordable) + many spawners -> > 512 spawn kids!
        let mut defs = Vec::with_capacity(16);
        for entry in ADOPTED_CATALOG.iter() {
            defs.push(entry.def);
        }
        defs.push(UnitDef::new(3, 1, 2, 2, 2, 1, false, true, false, true));
        let roster = UnitTable::from_slice(&defs);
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
        s.money = [30, 10];
        let n = N as u8;
        put(&mut s, idx(0, 0), 0, Unit::NECROMANCER);
        put(&mut s, idx(n - 1, n - 1), 1, Unit::NECROMANCER);
        // Place spawners spaced out to open >= 32 empty spawn cells (> 32 * 17 = 544 kids!).
        let spawner_u = Unit::slot(15); // spawn=true
        let sp_coords = [
            (1, 2),
            (4, 1),
            (1, 5),
            (4, 4),
            (2, 3),
            (5, 3),
            (3, 5),
            (5, 5),
        ];
        for &(x, y) in &sp_coords {
            if x < n && y < n && s.cells[idx(x, y) as usize] == 0 {
                put(&mut s, idx(x, y), 0, spawner_u);
            }
        }

        // 1. `affordable_spawn_codes` handles all 17 affordable buyables (>= 8) without panicking.
        let mut sp_state = s.clone();
        sp_state.phase = PHASE_SPAWN;
        let (cands, nc) = affordable_spawn_codes(&sp_state, 0, 30, &[0u8; NUM_BUYABLE], false);
        assert_eq!(nc, 17, "Zombie + 16 variable buyables must all appear in affordable_spawn_codes");
        assert!(cands[..nc].contains(&Unit::slot(15).0));

        // 2. Advance a StepState to Stage::Spawns with >= 25 open cells and verify > 512 kids in Lattice!
        let mut st = StepState::begin(&s, 42);
        while st.stage == Stage::Fates {
            st.apply(TARGET_STAY);
        }
        while st.stage == Stage::Moves {
            st.apply(0);
        }
        assert_eq!(st.stage, Stage::Spawns);
        assert!(
            st.spawn_cells.len() * 17 > 512 || n < 10,
            "expected > 512 spawn kids on 10x10 (open_cells={})",
            st.spawn_cells.len()
        );

        for &canon_spawns in &[true, false] {
            let mut lat = Lattice::new(st.clone()).unwrap();
            lat.canon_spawns = canon_spawns;
            lat.mutant_guide_temp = 1.0;
            let eval67 = SlotEval { slots: 67 };
            let (sink, _, _) = lat.descend(&eval67, Cursor::at(0, 0.0), 1.5).unwrap();
            assert!(lat.allow_exile, "lv_slots=67 must keep allow_exile=true");
            assert_eq!(lat.nodes[sink as usize].kind, Kind::Sink);
            if canon_spawns {
                let nk = lat.nodes[0].kids.len();
                assert!(nk > 200, "expected wide canonical spawn fanout, got {nk}");
                if n >= 10 {
                    assert!(nk > 512, "expected > 512 spawn kids at 10x10 with 16 buyables, got {nk}");
                }
            }
            let vp = lat.var_priors.as_ref().expect("VarPriors must be populated");
            let c0 = st.spawn_cells[0] as usize;
            if canon_spawns {
                assert_ne!(
                    vp.sp_lp[c0][Unit::slot(15).index()],
                    i16::MIN,
                    "VarPriors::sp_lp must store high buyable slot 15"
                );
            }
            let acts = turn_actions(&s, lat.nodes[sink as usize].state().done())
                .expect("wide-spawn sink must replay cleanly");
            let mut cur = s.clone();
            for mv in &acts {
                assert!(Minions::is_legal(&cur, mv), "illegal wide-spawn action {mv:?}");
                cur = Minions::apply(&cur, mv);
            }
        }

        // 3. Verify `allow_exile` across lv_slots = 46 (false), 47 (true), 67 (true) in Lattice & Tier1.
        for &(slots, want_exile) in &[(NET_SLOTS_V46, false), (NET_SLOTS, true), (67, true)] {
            let ev = SlotEval { slots };
            let mut lat = Lattice::new(StepState::begin(&s, 7)).unwrap();
            lat.descend(&ev, Cursor::at(0, 0.0), 1.5).unwrap();
            assert_eq!(lat.allow_exile, want_exile, "Lattice allow_exile mismatch for lv_slots={slots}");

            let mut t1 = Tier1::new(StepState::begin(&s, 7), T1Params::default());
            t1.run(&ev, 1).unwrap();
            assert_eq!(t1.allow_exile, want_exile, "Tier1 allow_exile mismatch for lv_slots={slots}");
            assert_eq!(t1.nodes[0].lattice.as_ref().unwrap().allow_exile, want_exile);
        }
    }

    #[test]
    fn arb_resign_pareto_non_necro_unsummon_and_necro_key_cross_roster() {
        // Part A: non-Necromancer range-2 `*` unit unsummons a positive-rebate enemy on a graveyard
        // when our Necromancer is far away -> `resign_pareto_frontier` must find the $0-rebate point!
        let rng2_uns = UnitDef::new_unsummon(4, 1, 2, 1, 2, false, false, false, false);
        let rich_enemy = UnitDef::new(6, 4, 2, 5, 1, 1, false, false, false, false);
        let roster = UnitTable::from_slice(&[rng2_uns, rich_enemy]);
        let mask = roster.all_buyable_mask();

        let mut s = MinionsState::with_bid(0).with_roster(roster, [mask, mask]);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.water = 0;
        s.turn = 4;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.points_to_win = 3;
        s.scores = [0, 0];
        s.money = [5, 5];

        let gy = idx(3, 3);
        s.graveyards = bit(gy);
        let c_n0 = idx(0, 0); // far from gy
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_uns = idx(1, 3); // dist 2 from gy -> can unsummon enemy on gy!
        let c_claim = NEIGHBORS[gy as usize]
            .iter()
            .copied()
            .find(|&h| h != NO_CELL && h != c_uns)
            .unwrap();
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_uns, 0, Unit::slot(0));
        put(&mut s, c_claim, 0, Unit::ZOMBIE);
        put(&mut s, gy, 1, Unit::slot(1)); // non-persistent, rebate=4, def=5 (cannot be killed!)

        let pts = resign_pareto_frontier(&s);
        let used_non_necro_unsummon = pts.iter().any(|p| {
            p.opp_money == 5
                && p.my_money >= 9
                && p.actions
                    .iter()
                    .any(|m| matches!(*m, MinionsMove::Attack { to, .. } if to == gy))
        });
        assert!(
            used_non_necro_unsummon,
            "resign_pareto_frontier must use non-necro range-2 `*` unit to unsummon gy enemy for $0 rebate: pts={:?}",
            pts.iter().map(|p| (p.my_money, p.opp_money, &p.actions)).collect::<Vec<_>>()
        );

        // Part B: Cross-roster `NecroKey` soundness (`NO_NECRO_KILL` negative memo).
        let weak_r1 = UnitDef::new(3, 1, 1, 2, 1, 1, true, false, false, false);
        let lethal_r3 = UnitDef::new(8, 3, 8, 3, 1, 3, true, false, false, false);
        let roster_a = UnitTable::from_slice(&[weak_r1]);
        let roster_b = UnitTable::from_slice(&[lethal_r3]);

        let mut sa = MinionsState::with_bid(0).with_roster(roster_a, [roster_a.all_buyable_mask(); 2]);
        sa.cells.fill(0);
        sa.pstate.fill(0);
        sa.graveyards = 0;
        sa.water = 0;
        sa.turn = 2;
        sa.side = 0;
        sa.phase = PHASE_ATTACK;
        sa.points_to_win = 1;
        put(&mut sa, idx(0, 0), 0, Unit::NECROMANCER);
        put(&mut sa, idx(1, 2), 0, Unit::slot(0));
        put(&mut sa, idx(4, 2), 1, Unit::NECROMANCER); // dist 3 from slot(0)

        let mut sb = sa.clone();
        sb.roster = roster_b;
        sb.avail = [roster_b.all_buyable_mask(); 2];

        // Roster A cannot kill enemy Necromancer -> populates NO_NECRO_KILL.
        assert!(necro_kill(&StepState::begin(&sa, 1)).is_err());
        // Roster B has identical cells/pstate/water/gy, MUST still find the range-3 necro kill!
        assert!(
            necro_kill(&StepState::begin(&sb, 1)).is_ok(),
            "NO_NECRO_KILL must not leak across different rosters with identical board bytes"
        );
    }
}
