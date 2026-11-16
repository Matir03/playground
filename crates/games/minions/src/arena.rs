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
use std::mem::MaybeUninit;

/// A list of at most [`NUM_CELLS`] cells, inline.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct CellList {
    len: u8,
    c: [u8; NUM_CELLS],
}

impl CellList {
    pub const fn new() -> Self {
        CellList {
            len: 0,
            c: [0; NUM_CELLS],
        }
    }
    #[inline]
    pub fn push(&mut self, x: u8) {
        self.c[self.len as usize] = x;
        self.len += 1;
    }
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }
    #[inline]
    pub fn truncate(&mut self, n: usize) {
        self.len = self.len.min(n as u8);
    }
    pub fn remove(&mut self, i: usize) -> u8 {
        let n = self.len as usize;
        assert!(i < n);
        let x = self.c[i];
        self.c.copy_within(i + 1..n, i);
        self.len -= 1;
        x
    }
    pub fn insert(&mut self, i: usize, x: u8) {
        let n = self.len as usize;
        assert!(i <= n);
        self.c.copy_within(i..n, i + 1);
        self.c[i] = x;
        self.len += 1;
    }
    pub fn from_slice(s: &[u8]) -> Self {
        let mut l = CellList::new();
        l.c[..s.len()].copy_from_slice(s);
        l.len = s.len() as u8;
        l
    }
}

impl Default for CellList {
    fn default() -> Self {
        CellList::new()
    }
}

impl std::ops::Deref for CellList {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        &self.c[..self.len as usize]
    }
}

impl std::ops::DerefMut for CellList {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.c[..self.len as usize]
    }
}

impl std::fmt::Debug for CellList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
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
    type IntoIter = std::slice::Iter<'a, u8>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// A bump arena: chunks that double from 512 bytes to 1 MiB, freed all at once on drop. Allocation needs
/// `&mut self`, so a lattice passes its arena beside the node it changes (disjoint fields).
pub struct Arena {
    chunks: Vec<Box<[MaybeUninit<u64>]>>,
    ptr: usize,
    end: usize,
    used: usize,
}

const FIRST_CHUNK: usize = 512;
const MAX_CHUNK: usize = 1 << 20;

impl Arena {
    pub const fn new() -> Self {
        Arena {
            chunks: Vec::new(),
            ptr: 0,
            end: 0,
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
    fn grow(&mut self, need: usize) {
        let last = self.chunks.last().map_or(FIRST_CHUNK / 2, |c| c.len() * 8);
        let bytes = (last * 2).min(MAX_CHUNK).max(need + 8);
        let words = bytes.div_ceil(8);
        let mut c: Box<[MaybeUninit<u64>]> = Box::new_uninit_slice(words);
        self.ptr = c.as_mut_ptr() as usize;
        self.end = self.ptr + words * 8;
        self.chunks.push(c);
    }

    /// Room for `n` values of `T` (uninitialized; the caller writes before reading).
    #[inline]
    pub fn alloc<T: Copy>(&mut self, n: usize) -> *mut T {
        let align = std::mem::align_of::<T>();
        debug_assert!(align <= 8);
        let bytes = n * std::mem::size_of::<T>();
        let mut at = (self.ptr + align - 1) & !(align - 1);
        if at + bytes > self.end || self.ptr == 0 {
            self.grow(bytes);
            at = self.ptr;
        }
        self.ptr = at + bytes;
        self.used += bytes;
        at as *mut T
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
            ptr: std::ptr::NonNull::dangling().as_ptr(),
            len: 0,
            cap: 0,
        }
    }

    pub fn from_slice(a: &mut Arena, s: &[T]) -> Self {
        if s.is_empty() {
            return ArenaVec::new();
        }
        let p = a.alloc::<T>(s.len());
        // SAFETY: fresh room for s.len() values, not overlapping s.
        unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), p, s.len()) };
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
            std::ptr::copy(p, p.add(1), self.len as usize - i);
            p.write(x);
        }
        self.len += 1;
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
            let big = self.chunks.pop().unwrap();
            self.chunks.clear();
            self.chunks.push(big);
        }
        if let Some(c) = self.chunks.last_mut() {
            self.ptr = c.as_mut_ptr() as usize;
            self.end = self.ptr + c.len() * 8;
        }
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
pub fn take_set<K, S: Default>(
    cell: &Cell<std::collections::HashSet<K, S>>,
) -> std::collections::HashSet<K, S> {
    cell.take()
}

/// Returns a set to its thread-local slot, emptied; a set that grew past `max_cap` is dropped instead (clearing
/// costs its capacity on every later use).
pub fn give_back<K, S: Default>(
    cell: &Cell<std::collections::HashSet<K, S>>,
    mut set: std::collections::HashSet<K, S>,
    max_cap: usize,
) {
    if set.capacity() <= max_cap {
        set.clear();
        cell.set(set);
    }
}
