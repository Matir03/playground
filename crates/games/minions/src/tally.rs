//! (2026-11-16) Per-thread tallies for the legality and option-check counters
//! ([`crate::legal::LEGAL_STATS`], `DIS_STATS`, `INC_STATS`, `MOVE_PASS`,
//! [`crate::steps::NC_STATS`], `COMBAT_STATS`).
//!
//! They were bumped with an atomic add per candidate: with several self-play
//! workers every add contends for the same cache lines (8-thread bench: those
//! adds alone cost ~9% of wall time). [`add`] touches only this thread's
//! slots; [`flush`] (and thread exit) moves them into the shared statics, so
//! the totals are the same once every thread has flushed.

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
const N: usize = COMBAT + COMBAT_N;

struct Acc([Cell<u64>; N]);

impl Drop for Acc {
    fn drop(&mut self) {
        for (i, c) in self.0.iter().enumerate() {
            put(i, c.replace(0));
        }
    }
}

thread_local! {
    static ACC: Acc = const { Acc([const { Cell::new(0) }; N]) };
}

/// Add `v` to counter `i` (one of the bases above plus the index) on this thread.
#[inline]
pub fn add(i: usize, v: u64) {
    let _ = ACC.try_with(|a| {
        let c = &a.0[i];
        c.set(c.get() + v);
    });
}

/// Move this thread's tallies into the shared counters.
pub fn flush() {
    let _ = ACC.try_with(|a| {
        for (i, c) in a.0.iter().enumerate() {
            put(i, c.replace(0));
        }
    });
}

fn put(i: usize, v: u64) {
    if v == 0 {
        return;
    }
    let t: &AtomicU64 = match i {
        _ if i < DIS => &crate::legal::LEGAL_STATS[i - LEGAL],
        _ if i < INC => &crate::legal::DIS_STATS[i - DIS],
        _ if i < MOVE_PASS => &crate::legal::INC_STATS[i - INC],
        _ if i < NC => &crate::legal::MOVE_PASS[i - MOVE_PASS],
        _ if i < COMBAT => &crate::steps::NC_STATS[i - NC],
        _ => &crate::steps::COMBAT_STATS[i - COMBAT],
    };
    t.fetch_add(v, Relaxed);
}
