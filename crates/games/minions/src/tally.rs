//! (2026-11-16) Per-thread tallies for the legality and option-check counters
//! ([`crate::legal::LEGAL_STATS`], `DIS_STATS`, `INC_STATS`, `MOVE_PASS`,
//! [`crate::steps::NC_STATS`], `COMBAT_STATS`).
//!
//! They were bumped with an atomic add per candidate: with several self-play
//! workers every add contends for the same cache lines (8-thread bench: those
//! adds alone cost ~9% of wall time). [`add`] touches only this thread's
//! slots; [`flush`] (and thread exit) moves them into the shared statics, so
//! the totals are the same once every thread has flushed.
//!
//! (2026-11-16) Also the lattice's per-node diagnostic counters ([`crate::lattice::PROF`], `WIT_CLASS`,
//! `WIT_INHERIT`, `PREP_BY`, `PREP_HIST`, `PREP_CELLS`, `EXP_CENSUS`, `EXP_BY_AGE`, `BRANCH_STATS`,
//! [`crate::steps::NODECTX_STATS`], `LAZY_STATS`, and the [`crate::lattice::LIVE`] gauges, signed: [`add_signed`]):
//! their atomic adds cost ~6% of 8-thread wall time. A thread
//! also flushes every [`FLUSH_EVERY`] [`tick`]s (one per lattice node prepared or made), so readers of a running
//! search see totals at most that far behind.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub const LEGAL_N: usize = 4;
pub const DIS_N: usize = 2;
pub const INC_N: usize = 9;
pub const MOVE_PASS_N: usize = 5;
pub const NC_N: usize = 2;
pub const COMBAT_N: usize = 6;

pub const LEGAL: usize = 0;
pub const DIS: usize = LEGAL + LEGAL_N;
pub const INC: usize = DIS + DIS_N;
pub const MOVE_PASS: usize = INC + INC_N;
pub const NC: usize = MOVE_PASS + MOVE_PASS_N;
pub const COMBAT: usize = NC + NC_N;
pub const PROF: usize = COMBAT + COMBAT_N;
/// `WIT_CLASS[c][j]` is `WCLS + 2 * c + j`; likewise `PHIST`, `PCELLS` (2 per row) and `ECENS` (3 per row).
pub const WCLS: usize = PROF + 5;
pub const WINH: usize = WCLS + 2 * crate::steps::cand_log::N;
pub const PBY: usize = WINH + 3;
pub const PHIST: usize = PBY + 8;
pub const PCELLS: usize = PHIST + 32;
pub const ECENS: usize = PCELLS + 32;
pub const EAGE: usize = ECENS + 12;
pub const BRANCH: usize = EAGE + 5;
pub const NODECTX: usize = BRANCH + 14;
pub const LAZY: usize = NODECTX + 4;
pub const LIVE: usize = LAZY + 3;
const N: usize = LIVE + 4;

/// [`tick`]s per thread between automatic flushes.
pub const FLUSH_EVERY: u32 = 1 << 12;

struct Acc([Cell<u64>; N], Cell<u32>);

impl Acc {
    fn flush(&self) {
        for (i, c) in self.0.iter().enumerate() {
            put(i, c.replace(0));
        }
        self.1.set(0);
    }
}

impl Drop for Acc {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    static ACC: Acc = const { Acc([const { Cell::new(0) }; N], Cell::new(0)) };
}

/// Add `v` to counter `i` (one of the bases above plus the index) on this thread.
#[inline]
pub fn add(i: usize, v: u64) {
    let _ = ACC.try_with(|a| {
        if let Some(c) = a.0.get(i) {
            c.set(c.get().wrapping_add(v));
        }
    });
}

/// [`add`] for a signed counter (the [`LIVE`] gauges): two's-complement sums, moved as `i64`.
#[inline]
pub fn add_signed(i: usize, v: i64) {
    add(i, v as u64);
}

/// One unit of work done on this thread (a lattice node prepared or made): flushes every [`FLUSH_EVERY`].
#[inline]
pub fn tick() {
    let _ = ACC.try_with(|a| {
        let n = a.1.get() + 1;
        if n >= FLUSH_EVERY {
            a.flush();
        } else {
            a.1.set(n);
        }
    });
}

/// Move this thread's tallies into the shared counters.
pub fn flush() {
    let _ = ACC.try_with(|a| a.flush());
}

fn put(i: usize, v: u64) {
    if v == 0 {
        return;
    }
    use crate::lattice as l;
    let t: &AtomicU64 = match i {
        _ if i < DIS => &crate::legal::LEGAL_STATS[i - LEGAL],
        _ if i < INC => &crate::legal::DIS_STATS[i - DIS],
        _ if i < MOVE_PASS => &crate::legal::INC_STATS[i - INC],
        _ if i < NC => &crate::legal::MOVE_PASS[i - MOVE_PASS],
        _ if i < COMBAT => &crate::steps::NC_STATS[i - NC],
        _ if i < PROF => &crate::steps::COMBAT_STATS[i - COMBAT],
        _ if i < WCLS => &l::PROF[i - PROF],
        _ if i < WINH => &l::WIT_CLASS[(i - WCLS) / 2][(i - WCLS) % 2],
        _ if i < PBY => &l::WIT_INHERIT[i - WINH],
        _ if i < PHIST => &l::PREP_BY[i - PBY],
        _ if i < PCELLS => &l::PREP_HIST[(i - PHIST) / 2][(i - PHIST) % 2],
        _ if i < ECENS => &l::PREP_CELLS[(i - PCELLS) / 2][(i - PCELLS) % 2],
        _ if i < EAGE => &l::EXP_CENSUS[(i - ECENS) / 3][(i - ECENS) % 3],
        _ if i < BRANCH => &l::EXP_BY_AGE[i - EAGE],
        _ if i < NODECTX => &l::BRANCH_STATS[i - BRANCH],
        _ if i < LAZY => &crate::steps::NODECTX_STATS[i - NODECTX],
        _ if i < LIVE => &crate::steps::LAZY_STATS[i - LAZY],
        _ => {
            l::LIVE[i - LIVE].fetch_add(v as i64, Relaxed);
            return;
        }
    };
    t.fetch_add(v, Relaxed);
}
