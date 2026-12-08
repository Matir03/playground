//! Allocation-free storage for the search's hot structures (2026-11-04: the allocator was 18% of self-play CPU).
//!
//! * [`CellList`]: a short list of cells held inline (no heap), for the per-state unit lists that every
//!   [`crate::steps::StepState`] clone used to copy into fresh `Vec`s.
//! * [`Arena`] + [`ArenaVec`]: a bump arena owned by one tier-2 lattice, holding every node's growable lists;
//!   nothing in it is freed until the lattice is dropped (lattice nodes are never removed), and growing a list
//!   abandons its old space (at most doubling the bytes used).
//! * [`with_scratch`]: a per-thread bump arena for the temporaries of one legality search, reset when the
//!   outermost search returns.

use crate::map::NUM_CELLS;
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::hash::{Hash, Hasher};
use std::mem::{align_of, size_of, MaybeUninit};
use std::ops::{Deref, DerefMut};
use std::ptr::{addr_of_mut, copy, copy_nonoverlapping, NonNull};
use std::slice::{from_raw_parts, from_raw_parts_mut, Iter as SliceIter};

/// A list of at most [`NUM_CELLS`] cells, inline. Only the live prefix `0..len`
/// is initialized, copied, compared, and hashed.
pub struct CellList {
    len: u8,
    c: [MaybeUninit<u8>; NUM_CELLS],
}

impl CellList {
    pub const fn new() -> Self {
        CellList {
            len: 0,
            c: [MaybeUninit::uninit(); NUM_CELLS],
        }
    }
    #[inline]
    pub fn push(&mut self, x: u8) {
        self.c[self.len as usize].write(x);
        self.len += 1;
    }
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }
    #[inline]
    pub fn truncate(&mut self, n: usize) {
        self.len = n.min(self.len as usize) as u8;
    }
    pub fn remove(&mut self, i: usize) -> u8 {
        let n = self.len as usize;
        assert!(i < n);
        // SAFETY: `0..n` are initialized.
        let x = unsafe { self.c[i].assume_init() };
        self.c.copy_within(i + 1..n, i);
        self.len -= 1;
        x
    }
    pub fn insert(&mut self, i: usize, x: u8) {
        let n = self.len as usize;
        assert!(i <= n);
        self.c.copy_within(i..n, i + 1);
        self.c[i].write(x);
        self.len += 1;
    }
    pub fn from_slice(s: &[u8]) -> Self {
        assert!(s.len() <= NUM_CELLS);
        let mut l = CellList::new();
        if !s.is_empty() {
            // SAFETY: `s` has `s.len()` initialized bytes and does not overlap `l.c`.
            unsafe {
                copy_nonoverlapping(s.as_ptr(), l.c.as_mut_ptr().cast::<u8>(), s.len());
            }
        }
        l.len = s.len() as u8;
        l
    }

    /// Copy only the live prefix `0..len` into an uninitialized `CellList`.
    ///
    /// # Safety
    /// `dst` must be valid for writes and must not overlap `self`.
    #[inline]
    pub unsafe fn copy_to_uninit(&self, dst: *mut CellList) {
        let n = self.len as usize;
        // SAFETY: caller guarantees `dst` is valid for writes and non-overlapping;
        // `self.c[..n]` are initialized.
        unsafe {
            addr_of_mut!((*dst).len).write(self.len);
            if n > 0 {
                copy_nonoverlapping(
                    self.c.as_ptr().cast::<u8>(),
                    addr_of_mut!((*dst).c).cast::<u8>(),
                    n,
                );
            }
        }
    }
}

impl Clone for CellList {
    #[inline]
    fn clone(&self) -> Self {
        let mut out = CellList::new();
        let n = self.len as usize;
        out.len = self.len;
        if n > 0 {
            // SAFETY: `self.c[..n]` are initialized and disjoint from `out.c`.
            unsafe {
                copy_nonoverlapping(
                    self.c.as_ptr().cast::<u8>(),
                    out.c.as_mut_ptr().cast::<u8>(),
                    n,
                );
            }
        }
        out
    }

    #[inline]
    fn clone_from(&mut self, source: &Self) {
        let n = source.len as usize;
        self.len = source.len;
        if n > 0 {
            // SAFETY: `source.c[..n]` are initialized and disjoint from `self.c`.
            unsafe {
                copy_nonoverlapping(
                    source.c.as_ptr().cast::<u8>(),
                    self.c.as_mut_ptr().cast::<u8>(),
                    n,
                );
            }
        }
    }
}

impl PartialEq for CellList {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self[..] == other[..]
    }
}

impl Eq for CellList {}

impl Hash for CellList {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self[..].hash(state);
    }
}

impl Default for CellList {
    fn default() -> Self {
        CellList::new()
    }
}

impl Deref for CellList {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        // SAFETY: `0..self.len` are initialized.
        unsafe { from_raw_parts(self.c.as_ptr().cast::<u8>(), self.len as usize) }
    }
}

impl DerefMut for CellList {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: `0..self.len` are initialized.
        unsafe { from_raw_parts_mut(self.c.as_mut_ptr().cast::<u8>(), self.len as usize) }
    }
}

impl Debug for CellList {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl FromIterator<u8> for CellList {
    fn from_iter<I: IntoIterator<Item = u8>>(it: I) -> Self {
        let mut l = CellList::new();
        for x in it {
            l.push(x);
        }
        l
    }
}

impl From<Vec<u8>> for CellList {
    fn from(v: Vec<u8>) -> Self {
        CellList::from_slice(&v)
    }
}

impl<'a> IntoIterator for &'a CellList {
    type Item = &'a u8;
    type IntoIter = SliceIter<'a, u8>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// A bump arena: chunks that grow by 1.5x from 512 bytes to 256 KiB (with 1-slot spare tail reuse),
/// freed all at once on drop. Allocation needs `&mut self`, so a lattice passes its arena beside
/// the node it changes (disjoint fields).
pub struct Arena {
    chunks: Vec<Box<[MaybeUninit<u64>]>>,
    chunk_idx: usize,
    ptr: usize,
    end: usize,
    spare_ptr: usize,
    spare_end: usize,
    used: usize,
}

const FIRST_CHUNK: usize = 512;
const MAX_CHUNK: usize = 256 << 10;

impl Arena {
    pub const fn new() -> Self {
        Arena {
            chunks: Vec::new(),
            chunk_idx: 0,
            ptr: 0,
            end: 0,
            spare_ptr: 0,
            spare_end: 0,
            used: 0,
        }
    }

    /// Bytes reserved in chunks.
    pub fn reserved(&self) -> usize {
        self.chunks.iter().map(|c| c.len() * 8).sum()
    }

    /// Bytes handed out (including space abandoned by growth).
    pub fn used(&self) -> usize {
        self.used
    }

    #[cold]
    fn alloc_slow(&mut self, bytes: usize, align: usize) -> *mut u8 {
        if self.spare_ptr != 0 {
            let sat = (self.spare_ptr + align - 1) & !(align - 1);
            if sat + bytes <= self.spare_end {
                self.spare_ptr = sat + bytes;
                self.used += bytes;
                return sat as *mut u8;
            }
        }
        let cur_rem = self.end.saturating_sub(self.ptr);
        let spare_rem = self.spare_end.saturating_sub(self.spare_ptr);
        if cur_rem > spare_rem {
            self.spare_ptr = self.ptr;
            self.spare_end = self.end;
        }
        if !self.chunks.is_empty() {
            let start = self.chunk_idx + 1;
            if let Some(rel) = self.chunks[start..]
                .iter()
                .position(|c| c.len() * 8 >= bytes)
            {
                let i = start + rel;
                if i != start {
                    self.chunks.swap(start, i);
                }
                self.chunk_idx = start;
                let c = &mut self.chunks[start];
                let base = c.as_mut_ptr() as usize;
                self.ptr = base + bytes;
                self.end = base + c.len() * 8;
                self.used += bytes;
                return base as *mut u8;
            }
        }
        let target = self
            .chunks
            .get(self.chunk_idx)
            .or_else(|| self.chunks.last())
            .map_or(FIRST_CHUNK, |c| {
                let last = c.len() * 8;
                last.saturating_add(last >> 1)
            });
        let chunk_bytes = target.min(MAX_CHUNK).max(bytes + 8);
        let words = chunk_bytes.div_ceil(8);
        let mut c: Box<[MaybeUninit<u64>]> = Box::new_uninit_slice(words);
        let base = c.as_mut_ptr() as usize;
        self.ptr = base + bytes;
        self.end = base + words * 8;
        self.used += bytes;
        let next = if self.chunks.is_empty() {
            0
        } else {
            self.chunk_idx + 1
        };
        self.chunks.push(c);
        let last = self.chunks.len() - 1;
        if next < last {
            self.chunks.swap(next, last);
        }
        self.chunk_idx = next;
        base as *mut u8
    }

    /// Room for `n` values of `T` (uninitialized; the caller writes before reading).
    #[inline]
    pub fn alloc<T: Copy>(&mut self, n: usize) -> *mut T {
        let align = align_of::<T>();
        assert!(align <= 8);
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

impl Default for Arena {
    fn default() -> Self {
        Arena::new()
    }
}

/// A growable list of `Copy` values living in an [`Arena`]. It must not outlive its arena, and every call that
/// may grow it must be given that same arena: a lattice keeps both, with the arena declared after the nodes.
pub struct ArenaVec<T: Copy> {
    ptr: *mut T,
    len: u32,
    cap: u32,
}

// The lists move with their lattice between threads; the arena they point into moves with it.
unsafe impl<T: Copy + Send> Send for ArenaVec<T> {}
unsafe impl<T: Copy + Sync> Sync for ArenaVec<T> {}

impl<T: Copy> ArenaVec<T> {
    pub const fn new() -> Self {
        ArenaVec {
            ptr: NonNull::dangling().as_ptr(),
            len: 0,
            cap: 0,
        }
    }

    pub fn with_capacity(a: &mut Arena, cap: usize) -> Self {
        if cap == 0 {
            return ArenaVec::new();
        }
        let p = a.alloc::<T>(cap);
        ArenaVec {
            ptr: p,
            len: 0,
            cap: cap as u32,
        }
    }

    pub fn from_slice(a: &mut Arena, s: &[T]) -> Self {
        if s.is_empty() {
            return ArenaVec::new();
        }
        let p = a.alloc::<T>(s.len());
        // SAFETY: fresh room for s.len() values, not overlapping s.
        unsafe { copy_nonoverlapping(s.as_ptr(), p, s.len()) };
        ArenaVec {
            ptr: p,
            len: s.len() as u32,
            cap: s.len() as u32,
        }
    }

    /// (2026-11-15) The concatenation of `parts` (`n` values in all), copied slice by slice.
    pub fn from_slices<'s>(a: &mut Arena, parts: impl Iterator<Item = &'s [T]>, n: usize) -> Self
    where
        T: 's,
    {
        if n == 0 {
            return ArenaVec::new();
        }
        let p = a.alloc::<T>(n);
        let mut k = 0;
        for s in parts {
            assert!(k + s.len() <= n, "from_slices: more than n values");
            // SAFETY: k + s.len() <= n, inside the fresh room, not overlapping s.
            unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), p.add(k), s.len()) };
            k += s.len();
        }
        assert_eq!(k, n, "from_slices: fewer than n values");
        ArenaVec {
            ptr: p,
            len: n as u32,
            cap: n as u32,
        }
    }

    pub fn from_iter<I: IntoIterator<Item = T>>(a: &mut Arena, it: I) -> Self
    where
        I::IntoIter: ExactSizeIterator,
    {
        let it = it.into_iter();
        let n = it.len();
        if n == 0 {
            return ArenaVec::new();
        }
        let p = a.alloc::<T>(n);
        let mut k = 0;
        for x in it.take(n) {
            // SAFETY: k < n, inside the fresh room.
            unsafe { p.add(k).write(x) };
            k += 1;
        }
        ArenaVec {
            ptr: p,
            len: k as u32,
            cap: n as u32,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap as usize
    }

    #[cold]
    fn reserve_one(&mut self, a: &mut Arena) {
        let cap = (self.cap * 2).max(2);
        let p = a.alloc::<T>(cap as usize);
        // SAFETY: the old elements are initialized; the new room is fresh.
        unsafe { std::ptr::copy_nonoverlapping(self.ptr, p, self.len as usize) };
        self.ptr = p;
        self.cap = cap;
    }

    #[inline]
    pub fn push(&mut self, a: &mut Arena, x: T) {
        if self.len == self.cap {
            self.reserve_one(a);
        }
        // SAFETY: len < cap after the reserve.
        unsafe { self.ptr.add(self.len as usize).write(x) };
        self.len += 1;
    }

    pub fn insert(&mut self, a: &mut Arena, i: usize, x: T) {
        assert!(i <= self.len as usize);
        if self.len == self.cap {
            self.reserve_one(a);
        }
        // SAFETY: shifting [i, len) up by one stays within cap.
        unsafe {
            let p = self.ptr.add(i);
            copy(p, p.add(1), self.len as usize - i);
            p.write(x);
        }
        self.len += 1;
    }

    #[inline]
    pub fn remove(&mut self, idx: usize) -> T {
        let n = self.len as usize;
        assert!(idx < n);
        // SAFETY: `idx < len`, so `ptr.add(idx)` is initialized and `[idx + 1, len)` is valid.
        unsafe {
            let p = self.ptr.add(idx);
            let x = p.read();
            let tail = n - idx - 1;
            if tail > 0 {
                copy(p.add(1), p, tail);
            }
            self.len -= 1;
            x
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn extend_from_slice(&mut self, a: &mut Arena, s: &[T]) {
        for &x in s {
            self.push(a, x);
        }
    }
}

impl<T: Copy> Default for ArenaVec<T> {
    fn default() -> Self {
        ArenaVec::new()
    }
}

impl<T: Copy> std::ops::Deref for ArenaVec<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        // SAFETY: ptr holds len initialized values (or is dangling with len 0).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len as usize) }
    }
}

impl<T: Copy> std::ops::DerefMut for ArenaVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as for deref; this list is the only owner of its room.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len as usize) }
    }
}

impl<'a, T: Copy> IntoIterator for &'a ArenaVec<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T: Copy + std::fmt::Debug> std::fmt::Debug for ArenaVec<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

thread_local! {
    static SCRATCH: RefCell<bumpless::Scratch> = RefCell::new(bumpless::Scratch::new());
    static SCRATCH_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// The per-thread scratch arena (see [`with_scratch`]).
pub mod bumpless {
    use super::Arena;

    pub struct Scratch {
        pub arena: Arena,
    }

    impl Scratch {
        pub const fn new() -> Self {
            Scratch {
                arena: Arena::new(),
            }
        }
    }
}

/// Runs `f` with this thread's scratch arena. Lists made in it must not escape `f` (the arena is reused once
/// the outermost call returns). Nested calls are not supported: an inner call gets `None` and must allocate
/// normally.
pub fn with_scratch<R>(f: impl FnOnce(Option<&mut Arena>) -> R) -> R {
    let depth = SCRATCH_DEPTH.with(|d| {
        let v = d.get();
        d.set(v + 1);
        v
    });
    let r = if depth == 0 {
        SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            let r = f(Some(&mut s.arena));
            // keep the largest chunk, drop the rest: the next search starts in warm memory
            s.arena.reset();
            r
        })
    } else {
        f(None)
    };
    SCRATCH_DEPTH.with(|d| d.set(depth));
    r
}

impl Arena {
    /// Forget every allocation, keeping only the largest chunk for reuse.
    pub fn reset(&mut self) {
        if self.chunks.len() > 1 {
            let best = self
                .chunks
                .iter()
                .enumerate()
                .max_by_key(|(_, c)| c.len())
                .map_or(0, |(i, _)| i);
            let big = self.chunks.swap_remove(best);
            self.chunks.clear();
            self.chunks.push(big);
        }
        self.chunk_idx = 0;
        if let Some(c) = self.chunks.first_mut() {
            self.ptr = c.as_mut_ptr() as usize;
            self.end = self.ptr + c.len() * 8;
        } else {
            self.ptr = 0;
            self.end = 0;
        }
        self.spare_ptr = 0;
        self.spare_end = 0;
        self.used = 0;
    }

    /// Forget every allocation, retaining warm chunks totaling at most `max_bytes` for reuse.
    pub fn keep(&mut self, max_bytes: usize) {
        if max_bytes == 0 {
            self.chunks.clear();
        } else if self.reserved() > max_bytes {
            self.chunks.sort_unstable_by(|a, b| b.len().cmp(&a.len()));
            let mut total = 0usize;
            self.chunks.retain(|c| {
                let b = c.len() * 8;
                if total + b <= max_bytes {
                    total += b;
                    true
                } else {
                    false
                }
            });
        }
        self.chunk_idx = 0;
        if let Some(c) = self.chunks.first_mut() {
            self.ptr = c.as_mut_ptr() as usize;
            self.end = self.ptr + c.len() * 8;
        } else {
            self.ptr = 0;
            self.end = 0;
        }
        self.spare_ptr = 0;
        self.spare_end = 0;
        self.used = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_vec_basics() {
        let mut a = Arena::new();
        let mut v: ArenaVec<(u32, u16)> = ArenaVec::new();
        for i in 0..1000u32 {
            v.push(&mut a, (i, i as u16));
        }
        v.insert(&mut a, 0, (7, 7));
        assert_eq!(v.len(), 1001);
        assert_eq!(v[0], (7, 7));
        assert_eq!(v[1000], (999, 999));
        let w: ArenaVec<u8> = ArenaVec::from_slice(&mut a, &[1, 2, 3]);
        assert_eq!(&w[..], &[1, 2, 3]);
        let mut l: CellList = [3u8, 4, 5].into_iter().collect();
        l.push(9);
        assert_eq!(&l[..], &[3, 4, 5, 9]);
        a.reset();
        let z: ArenaVec<u64> = ArenaVec::from_slice(&mut a, &[5; 100]);
        assert_eq!(z.iter().sum::<u64>(), 500);
    }

    #[test]
    fn arena_spare_tail_reuse_and_bounded_slack() {
        let mut a = Arena::new();
        // Fill ~350 bytes of the initial 512 B chunk, then request 300 bytes (overflows chunk 0,
        // leaving ~162 B in `spare`). Subsequent small allocations must fit inside `spare`
        // without growing a 3rd chunk, and preserve exact contents across all slices.
        let s0 = ArenaVec::from_slice(&mut a, &[11u8; 350]);
        let s1 = ArenaVec::from_slice(&mut a, &[22u64; 38]); // 304 B -> allocates chunk 1 (768 B)
        let reserved_after_s1 = a.reserved();
        let s2 = ArenaVec::from_slice(&mut a, &[33u16; 40]); // 80 B -> fits in spare tail or chunk 1
        let s3 = ArenaVec::from_slice(&mut a, &[44u8; 64]);
        assert_eq!(a.reserved(), reserved_after_s1);
        assert!(s0.iter().all(|&x| x == 11));
        assert!(s1.iter().all(|&x| x == 22));
        assert!(s2.iter().all(|&x| x == 33));
        assert!(s3.iter().all(|&x| x == 44));

        // Grow to ~32 KiB (typical interior lattice) and verify 1.5x growth keeps slack tight.
        let mut keep = Vec::new();
        for i in 0..200u32 {
            keep.push(ArenaVec::from_slice(&mut a, &[i; 40]));
        }
        assert!(a.used() >= 32_000);
        let slack = a.reserved() - a.used();
        assert!(
            slack * 3 < a.reserved(),
            "expected <33% slack with 1.5x growth (used={}, reserved={}, slack={})",
            a.used(),
            a.reserved(),
            slack
        );
        for (i, v) in keep.iter().enumerate() {
            assert_eq!(v.len(), 40);
            assert_eq!(v[0], i as u32);
            assert_eq!(v[39], i as u32);
        }
    }

    #[test]
    fn arena_reset_clears_spare_tail() {
        let mut a = Arena::new();
        // Grow from chunk 0 (512 B) to chunk 1 (768 B), populating `spare` with ~162 B of chunk 0.
        let _s0 = ArenaVec::from_slice(&mut a, &[11u8; 350]);
        let _s1 = ArenaVec::from_slice(&mut a, &[22u64; 38]);
        assert!(a.spare_end.saturating_sub(a.spare_ptr) >= 128);

        // `reset()` frees chunk 0 and keeps only chunk 1 (768 B); `spare` must be cleared.
        a.reset();
        assert_eq!(a.spare_ptr, 0);
        assert_eq!(a.spare_end, 0);
        let reserved_after_reset = a.reserved();
        assert_eq!(reserved_after_reset, 768);

        // Fill chunk 1 to leave < 128 B, then request 128 B (which would have fit in old `spare`
        // from freed chunk 0 if `reset()` had not cleared it). Must allocate a new chunk cleanly.
        let fill = ArenaVec::from_slice(&mut a, &[0x5Au8; 700]);
        let after = ArenaVec::from_slice(&mut a, &[0xA5u8; 128]);
        assert!(
            a.reserved() > reserved_after_reset,
            "overflow after reset must allocate a new chunk, not reuse cleared spare"
        );
        assert!(fill.iter().all(|&b| b == 0x5A));
        assert!(after.iter().all(|&b| b == 0xA5));
    }

    #[test]
    fn arena_keep_reuses_warm_chunks_and_caps_bytes() {
        let mut a = Arena::new();
        let mut slices = Vec::new();
        for i in 0..80u32 {
            slices.push(ArenaVec::from_slice(&mut a, &[i; 64]));
        }
        let before = a.reserved();
        assert!(before > 16_000);
        // Keep up to 8 KiB of warm chunks.
        a.keep(8192);
        let kept = a.reserved();
        assert!(kept <= 8192);
        assert!(kept > 0);
        assert_eq!(a.used(), 0);
        assert_eq!(a.spare_ptr, 0);
        assert_eq!(a.spare_end, 0);

        // Allocate across multiple kept warm chunks without growing `reserved()`.
        let mut s_new = Vec::new();
        let mut allocated = 0usize;
        while allocated + 256 <= kept / 2 {
            s_new.push(ArenaVec::from_slice(&mut a, &[allocated as u8; 256]));
            allocated += 256;
        }
        assert_eq!(a.reserved(), kept);
        for (idx, v) in s_new.iter().enumerate() {
            let want = (idx * 256) as u8;
            assert!(v.iter().all(|&x| x == want));
        }

        // `keep(0)` drops all chunks cleanly.
        a.keep(0);
        assert_eq!(a.reserved(), 0);
        let fresh = ArenaVec::from_slice(&mut a, &[7u32, 8, 9]);
        assert_eq!(&fresh[..], &[7, 8, 9]);
    }

    #[test]
    fn arena_vec_remove_and_cell_list_live_prefix() {
        let mut a = Arena::new();
        let mut v = ArenaVec::with_capacity(&mut a, 4);
        for x in [10u32, 20, 30, 40] {
            v.push(&mut a, x);
        }
        assert_eq!(v.remove(1), 20);
        assert_eq!(&v[..], &[10, 30, 40]);
        assert_eq!(v.remove(2), 40);
        assert_eq!(&v[..], &[10, 30]);
        assert_eq!(v.remove(0), 10);
        assert_eq!(&v[..], &[30]);
        assert_eq!(v.remove(0), 30);
        assert!(v.is_empty());

        let mut c1 = CellList::from_slice(&[1, 2, 3, 4, 5]);
        c1.truncate(2);
        let c2 = CellList::from_slice(&[1, 2]);
        assert_eq!(c1, c2);
        let mut uninit = MaybeUninit::<CellList>::uninit();
        // SAFETY: `uninit` is valid for writes and disjoint from `c1`.
        unsafe { c1.copy_to_uninit(uninit.as_mut_ptr()) };
        // SAFETY: `copy_to_uninit` initialized `len` and `c[..len]`.
        let c3 = unsafe { uninit.assume_init() };
        assert_eq!(c3, c2);
        assert_eq!(c1.clone(), c2);
    }
}

/// A fixed-capacity stack held inline (for small explicit DFS stacks that would otherwise allocate per call).
pub struct InlineStack<T: Copy + Default, const N: usize> {
    n: usize,
    v: [T; N],
}

impl<T: Copy + Default, const N: usize> InlineStack<T, N> {
    #[inline]
    pub fn new() -> Self {
        InlineStack {
            n: 0,
            v: [T::default(); N],
        }
    }
    #[inline]
    pub fn push(&mut self, x: T) {
        self.v[self.n] = x;
        self.n += 1;
    }
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.n == 0 {
            None
        } else {
            self.n -= 1;
            Some(self.v[self.n])
        }
    }
}

impl<T: Copy + Default, const N: usize> Default for InlineStack<T, N> {
    fn default() -> Self {
        InlineStack::new()
    }
}

/// Takes a reusable hash set from `cell` (empty), for a search that gives it back with [`give_back`].
pub fn take_set<K, S: Default>(cell: &Cell<HashSet<K, S>>) -> HashSet<K, S> {
    cell.take()
}

/// Returns a set to its thread-local slot, emptied; a set that grew past `max_cap` is dropped instead (clearing
/// costs its capacity on every later use).
pub fn give_back<K, S: Default>(
    cell: &Cell<HashSet<K, S>>,
    mut set: HashSet<K, S>,
    max_cap: usize,
) {
    if set.capacity() <= max_cap {
        set.clear();
        cell.set(set);
    }
}
