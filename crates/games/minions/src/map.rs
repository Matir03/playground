//! The single 7×7 hex board.
//!
//! Geometry is the reference implementation's, scaled down: a rhombus of hexes
//! addressed by `(x, y)` with `x` running `a`..`g` and `y` running `0`..`6`,
//! cell index `i = y*7 + x`, and the six neighbour offsets
//! `W(-1,0) NW(-1,+1) NE(0,+1) E(+1,0) SE(+1,-1) SW(0,-1)`. Hex distance is
//! `max(|dx|, |dy|, |dx+dy|)`.
//!
//! **Simplification: the map is all land.** The full game's water tiles and
//! native terrain (flood / earthquake / whirlwind / firestorm) are gone, so
//! `flying` only ever means "moves through enemy units". What is kept is the
//! graveyards, because they drive both income and the second way to win.
//!
//! The layout is symmetric under the 180° rotation `(x,y) → (6-x, 6-y)`, which
//! maps each side's setup onto the other's, and no two graveyards are adjacent
//! — both invariants the full game requires of its maps. A 7×7 board keeps the
//! whole action space intact (max speed is 3 and 37 hexes lie within distance 3
//! of a cell, so the per-cell move head is unchanged) while cutting the cells
//! from 100 to 49.

//! **`board10` feature (2026-11-10):** the full game's 10×10 board instead --
//! the crate's original layout (commit 780623c): ten graveyards, eight to win,
//! necromancers on `c2` / `h7`; everything else (units, rules, turn cap) is
//! unchanged. It is a separate build (its own target dir and nets).

use std::array;

use rand::seq::SliceRandom;
use rand::Rng;

use crate::bitboard::{bit, cells, dilate, has, Bb, FULL};

#[cfg(not(feature = "board10"))]
pub const N: usize = 7;
#[cfg(feature = "board10")]
pub const N: usize = 10;
pub const NUM_CELLS: usize = N * N;

/// Graveyards a side must occupy at the end of its opponent's turn to take the
/// board that way. Four of six, keeping the full game's "clear majority, not
/// all" shape.
#[cfg(not(feature = "board10"))]
pub const GRAVEYARDS_TO_WIN: u32 = 4;
/// 10×10: eight of ten, the full game's threshold.
#[cfg(feature = "board10")]
pub const GRAVEYARDS_TO_WIN: u32 = 8;

/// The six graveyards, as `(x, y)`: three rotation-symmetric pairs, none
/// adjacent to another (minimum pairwise hex distance 2) and none on a starting
/// cell. Two flank the centre diagonal, two sit on the short flanks, and one
/// pair holds the board's opposite edges.
#[cfg(not(feature = "board10"))]
pub const GRAVEYARD_XY: [(u8, u8); 6] = [(1, 4), (5, 2), (4, 1), (2, 5), (0, 3), (6, 3)];
/// 10×10: five rotation-symmetric pairs -- two near each side's home, one pair
/// either side of the centre, and two contested pairs on the long diagonal's
/// flanks.
#[cfg(feature = "board10")]
pub const GRAVEYARD_XY: [(u8, u8); 10] = [
    (4, 4),
    (5, 5),
    (2, 6),
    (7, 3),
    (6, 2),
    (3, 7),
    (0, 4),
    (9, 5),
    (4, 0),
    (5, 9),
];

/// Total graveyards on every standard or generated map (6 on 7×7, 10 on 10×10).
pub const NUM_GRAVEYARDS: usize = GRAVEYARD_XY.len();

/// Near-spawn graveyard seeding cap (2 = 1 symmetric pair on 7×7; 4 = 2 pairs on 10×10).
#[cfg(not(feature = "board10"))]
const NEAR_SPAWN_SEED_TARGET: usize = 2;
#[cfg(feature = "board10")]
const NEAR_SPAWN_SEED_TARGET: usize = 4;

/// Necromancer start cells: `b1` for the first player, `f5` for the second —
/// each a full hex in from its corner, so all six neighbours exist for the
/// opening zombies.
#[cfg(not(feature = "board10"))]
pub const NECRO_START: [u8; 2] = [idx(1, 1), idx(5, 5)];
/// 10×10: `c2` / `h7`.
#[cfg(feature = "board10")]
pub const NECRO_START: [u8; 2] = [idx(2, 2), idx(7, 7)];

#[inline]
pub const fn idx(x: u8, y: u8) -> u8 {
    y * N as u8 + x
}

#[inline]
pub const fn cell_x(i: u8) -> i32 {
    (i % N as u8) as i32
}

#[inline]
pub const fn cell_y(i: u8) -> i32 {
    (i / N as u8) as i32
}

/// Hex distance between two cells.
#[inline]
pub fn dist(a: u8, b: u8) -> u32 {
    let dx = cell_x(a) - cell_x(b);
    let dy = cell_y(a) - cell_y(b);
    let s = dx + dy;
    (dx.abs().max(dy.abs()).max(s.abs())) as u32
}

const DIRS: [(i32, i32); 6] = [(-1, 0), (-1, 1), (0, 1), (1, 0), (1, -1), (0, -1)];

/// `NO_CELL` pads the neighbour table for cells on the rim.
pub const NO_CELL: u8 = u8::MAX;

/// Six neighbours per cell, `NO_CELL`-padded. Built at compile time so move
/// generation never recomputes hex arithmetic.
pub const NEIGHBORS: [[u8; 6]; NUM_CELLS] = build_neighbors();

const fn build_neighbors() -> [[u8; 6]; NUM_CELLS] {
    let mut table = [[NO_CELL; 6]; NUM_CELLS];
    let mut i = 0;
    while i < NUM_CELLS {
        let x = (i % N) as i32;
        let y = (i / N) as i32;
        let mut d = 0;
        while d < 6 {
            let nx = x + DIRS[d].0;
            let ny = y + DIRS[d].1;
            if nx >= 0 && nx < N as i32 && ny >= 0 && ny < N as i32 {
                table[i][d] = (ny * N as i32 + nx) as u8;
            }
            d += 1;
        }
        i += 1;
    }
    table
}

/// `true` at cells listed in [`GRAVEYARD_XY`] (the default static map).
pub const DEFAULT_IS_GRAVEYARD: [bool; NUM_CELLS] = build_graveyards();

/// Bitboard of [`GRAVEYARD_XY`] (the default static map).
pub const DEFAULT_GRAVEYARD_BB: Bb = build_graveyard_bb();

const fn build_graveyards() -> [bool; NUM_CELLS] {
    let mut mask = [false; NUM_CELLS];
    let mut k = 0;
    while k < GRAVEYARD_XY.len() {
        let (x, y) = GRAVEYARD_XY[k];
        mask[idx(x, y) as usize] = true;
        k += 1;
    }
    mask
}

const fn build_graveyard_bb() -> Bb {
    let mut mask: Bb = 0;
    let mut k = 0;
    while k < GRAVEYARD_XY.len() {
        let (x, y) = GRAVEYARD_XY[k];
        mask |= 1u128 << idx(x, y);
        k += 1;
    }
    mask
}

/// The six cells each side's opening zombies occupy: the neighbours of that
/// side's necromancer, exactly as in the full game's starting position.
pub fn start_zombies(side: usize) -> [u8; 6] {
    NEIGHBORS[NECRO_START[side] as usize]
}

/// `a0`-style name for a cell, matching the reference implementation's
/// notation (column letter `a`..`g`, then row digit `0`..`6`).
pub fn cell_name(i: u8) -> String {
    format!("{}{}", (b'a' + (i % N as u8)) as char, i / N as u8)
}

/// Parse an `a0`-style cell name.
pub fn parse_cell(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() != 2 {
        return None;
    }
    let x = b[0].checked_sub(b'a')?;
    let y = b[1].checked_sub(b'0')?;
    if x < N as u8 && y < N as u8 {
        Some(idx(x, y))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbours_are_symmetric_and_unit_distance() {
        for i in 0..NUM_CELLS as u8 {
            for &n in &NEIGHBORS[i as usize] {
                if n == NO_CELL {
                    continue;
                }
                assert_eq!(dist(i, n), 1, "{} -> {}", cell_name(i), cell_name(n));
                assert!(NEIGHBORS[n as usize].contains(&i), "asymmetric edge");
            }
        }
    }

    #[test]
    fn interior_cells_have_six_neighbours() {
        let interior = idx(3, 3);
        assert_eq!(
            NEIGHBORS[interior as usize]
                .iter()
                .filter(|&&n| n != NO_CELL)
                .count(),
            6
        );
    }

    #[test]
    fn graveyards_are_symmetric_and_non_adjacent() {
        let gys: Vec<u8> = GRAVEYARD_XY.iter().map(|&(x, y)| idx(x, y)).collect();
        assert_eq!(gys.len(), GRAVEYARD_XY.len());
        assert!(
            GRAVEYARDS_TO_WIN as usize * 2 > GRAVEYARD_XY.len(),
            "the win threshold must be a strict majority of the graveyards"
        );
        let last = N as u8 - 1;
        for &(x, y) in &GRAVEYARD_XY {
            assert!(
                GRAVEYARD_XY.contains(&(last - x, last - y)),
                "{x},{y} has no rotation partner"
            );
        }
        for (i, &a) in gys.iter().enumerate() {
            for &b in &gys[i + 1..] {
                assert!(
                    dist(a, b) >= 2,
                    "{} and {} are adjacent",
                    cell_name(a),
                    cell_name(b)
                );
            }
        }
    }

    #[test]
    fn setup_cells_are_clear_of_graveyards() {
        for side in 0..2 {
            assert!(!DEFAULT_IS_GRAVEYARD[NECRO_START[side] as usize]);
            for z in start_zombies(side) {
                assert_ne!(z, NO_CELL);
                assert!(!DEFAULT_IS_GRAVEYARD[z as usize]);
            }
        }
    }

    #[test]
    #[cfg_attr(feature = "board10", ignore = "7x7 positions or fixtures")]
    fn cell_names_round_trip() {
        assert_eq!(cell_name(NECRO_START[0]), "b1");
        assert_eq!(cell_name(NECRO_START[1]), "f5");
        for i in 0..NUM_CELLS as u8 {
            assert_eq!(parse_cell(&cell_name(i)), Some(i));
        }
    }
}

/// 180° rotation about the board centre, which on this rhombus is exactly index
/// reversal: `(x, y) -> (N-1-x, N-1-y)` and `y*N+x -> NUM_CELLS-1-(y*N+x)`.
///
/// This is a genuine automorphism of the position, not an approximation, and it
/// is what lets the net see one point of view instead of two:
///   - the six hex directions are closed under negation, so adjacency survives;
///   - the graveyards map onto each other — (1,4)<->(5,2), (4,1)<->(2,5),
///     (0,3)<->(6,3);
///   - the necromancer starts swap — (1,1)<->(5,5).
/// Each of those is asserted in `rotation_is_an_automorphism` below.
#[inline]
pub const fn rot(i: usize) -> usize {
    NUM_CELLS - 1 - i
}

/// 180° rotation of a bitboard: bit `i` moves to bit `rot(i)`, clearing bits `>= NUM_CELLS`.
#[inline]
pub const fn rot_bb(bb: Bb) -> Bb {
    bb.reverse_bits() >> (128 - NUM_CELLS)
}

/// Reflection across the anti-diagonal perpendicular to the necromancer axis:
/// `(x, y) -> (N - 1 - y, N - 1 - x)`. Involution that preserves hex distance
/// and swaps `NECRO_START[0]` ↔ `NECRO_START[1]` (fixed points on `x + y == N - 1`).
#[inline]
pub const fn reflect_necro(i: usize) -> usize {
    let x = i % N;
    let y = i / N;
    (N - 1 - x) * N + (N - 1 - y)
}

/// Bitboard of all 14 starting spawn hexes (both necromancers and their 6 opening zombies).
pub const fn spawn_hexes_bb() -> Bb {
    let mut b: Bb = 0;
    let mut side = 0;
    while side < 2 {
        let necro = NECRO_START[side] as usize;
        b |= 1u128 << necro;
        let mut d = 0;
        while d < 6 {
            let nb = NEIGHBORS[necro][d];
            if nb != NO_CELL {
                b |= 1u128 << nb;
            }
            d += 1;
        }
        side += 1;
    }
    b
}

/// Yellow's near-spawn candidate list, mirroring upstream `maps.py`:
/// `[h for s in yellow_spawns for h in neighbors(s) if h not in spawn_hexes]`
/// preserving multiplicities (on 10×10: 18 entries, 6 shared neighbors with multiplicity 2
/// and 6 corner neighbors with multiplicity 1).
pub fn yellow_near_spawn_list() -> Vec<u8> {
    let spawn_hexes = spawn_hexes_bb();
    let necro = NECRO_START[0];
    let mut yellow_spawns = [0u8; 7];
    yellow_spawns[0] = necro;
    yellow_spawns[1..7].copy_from_slice(&start_zombies(0));
    let mut out = Vec::with_capacity(18);
    for s in yellow_spawns {
        for &nb in &NEIGHBORS[s as usize] {
            if nb != NO_CELL && !has(spawn_hexes, nb) {
                out.push(nb);
            }
        }
    }
    out
}

fn pair_allowed(h: u8, partner: u8, target: Bb, forbidden: Bb, separated: bool) -> bool {
    let pair = bit(h) | bit(partner);
    if pair & (forbidden | target) != 0 {
        return false;
    }
    if !separated {
        return true;
    }
    if h != partner && has(dilate(bit(h)), partner) {
        return false;
    }
    if dilate(pair) & target != 0 {
        return false;
    }
    true
}

fn symmetric_add(
    target: &mut Bb,
    h: u8,
    sym: impl Fn(u8) -> u8,
    forbidden: Bb,
    separated: bool,
) -> bool {
    let partner = sym(h);
    if !pair_allowed(h, partner, *target, forbidden, separated) {
        return false;
    }
    *target |= bit(h) | bit(partner);
    true
}

fn fill_symmetric(
    target: &mut Bb,
    count: usize,
    sym: impl Fn(u8) -> u8,
    forbidden: Bb,
    rng: &mut impl Rng,
    separated: bool,
) {
    let mut candidates: [u8; NUM_CELLS] = array::from_fn(|i| i as u8);
    candidates.shuffle(rng);
    for h in candidates {
        if target.count_ones() as usize >= count {
            break;
        }
        let partner = sym(h);
        let pair = bit(h) | bit(partner);
        if (*target | pair).count_ones() as usize > count {
            continue;
        }
        if !pair_allowed(h, partner, *target, forbidden, separated) {
            continue;
        }
        *target |= pair;
    }
}

fn trim_to_count(target: &mut Bb, count: usize, sym: impl Fn(u8) -> u8, rng: &mut impl Rng) {
    while target.count_ones() as usize > count {
        let items: Vec<u8> = cells(*target).collect();
        let h = items[rng.gen_range(0..items.len())];
        *target &= !(bit(h) | bit(sym(h)));
    }
}

fn is_symmetric_bb(bb: Bb, sym: impl Fn(u8) -> u8) -> bool {
    let mut mapped: Bb = 0;
    for c in cells(bb) {
        mapped |= bit(sym(c));
    }
    mapped == bb
}

fn reachable_without_water(start: u8, water: Bb) -> Bb {
    let pass = FULL & !water;
    let mut seen = bit(start) & pass;
    loop {
        let next = seen | (dilate(seen) & pass);
        if next == seen {
            return seen;
        }
        seen = next;
    }
}

fn map_is_valid(
    graveyards: Bb,
    water: Bb,
    spawn_hexes: Bb,
    sym: impl Fn(u8) -> u8,
) -> bool {
    if graveyards.count_ones() as usize != NUM_GRAVEYARDS {
        return false;
    }
    if graveyards & spawn_hexes != 0 || water & spawn_hexes != 0 || water & graveyards != 0 {
        return false;
    }
    if !is_symmetric_bb(graveyards, &sym) || !is_symmetric_bb(water, &sym) {
        return false;
    }
    if dilate(graveyards) & graveyards != 0 {
        return false;
    }
    if (graveyards & dilate(spawn_hexes)).count_ones() < 2 {
        return false;
    }
    if water != 0 {
        for &center in &NECRO_START {
            let reach = reachable_without_water(center, water);
            if graveyards & !reach != 0 {
                return false;
            }
        }
    }
    true
}

/// Generate a random symmetric map `(graveyards, water)` matching upstream
/// `minions-python/minions/rules/maps.py`.
///
/// When `with_water == false` (Step 1), returns `(graveyards, 0)`.
/// When `with_water == true` (Step 2 hook), also samples even water count via
/// upstream `randrange(5, 11)` + odd `±1` clamp yielding `{4: 1/12, 6: 1/3, 8: 1/3, 10: 1/4}`
/// and checks land connectivity from both necromancers to all graveyards.
pub fn generate_random_map(rng: &mut impl Rng, with_water: bool) -> (Bb, Bb) {
    let spawn_hexes = spawn_hexes_bb();
    let yellow_near_spawn = yellow_near_spawn_list();
    for _attempt in 0..=100 {
        let use_rot = rng.gen::<bool>();
        let sym = |c: u8| -> u8 {
            if use_rot {
                rot(c as usize) as u8
            } else {
                reflect_necro(c as usize) as u8
            }
        };

        let mut graveyards: Bb = 0;
        let mut near = yellow_near_spawn.clone();
        near.shuffle(rng);
        for h in near {
            if graveyards.count_ones() as usize >= NEAR_SPAWN_SEED_TARGET {
                break;
            }
            symmetric_add(&mut graveyards, h, sym, spawn_hexes, true);
        }
        fill_symmetric(&mut graveyards, NUM_GRAVEYARDS, sym, spawn_hexes, rng, true);

        let mut water: Bb = 0;
        if with_water {
            let mut water_count = rng.gen_range(5..11usize);
            if water_count % 2 == 1 {
                water_count = if rng.gen::<bool>() {
                    water_count + 1
                } else {
                    water_count - 1
                };
            }
            water_count = water_count.clamp(4, 10);
            let forbidden_water = spawn_hexes | graveyards;
            fill_symmetric(&mut water, water_count, sym, forbidden_water, rng, false);
            trim_to_count(&mut water, water_count, sym, rng);
        }

        if map_is_valid(graveyards, water, spawn_hexes, sym) {
            return (graveyards, water);
        }
    }
    panic!("could not generate a valid random map after 100 retries");
}

/// Generate a random symmetric graveyard bitboard with no water (Step 1 convenience helper).
pub fn generate_random_graveyards(rng: &mut impl Rng) -> Bb {
    generate_random_map(rng, false).0
}

#[cfg(test)]
mod rotation_tests {
    use std::collections::{HashMap, HashSet};

    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::*;

    #[test]
    fn rotation_is_an_automorphism() {
        // Self-inverse.
        for i in 0..NUM_CELLS {
            assert_eq!(rot(rot(i)), i);
        }
        // Adjacency is preserved: the rotated neighbours of a cell are exactly
        // the neighbours of the rotated cell.
        for i in 0..NUM_CELLS {
            let mut a: Vec<u8> = NEIGHBORS[i]
                .iter()
                .filter(|&&n| n != NO_CELL)
                .map(|&n| rot(n as usize) as u8)
                .collect();
            let mut b: Vec<u8> = NEIGHBORS[rot(i)]
                .iter()
                .filter(|&&n| n != NO_CELL)
                .copied()
                .collect();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "adjacency broken at cell {i}");
        }
        // The graveyards are setwise invariant.
        for i in 0..NUM_CELLS {
            assert_eq!(
                DEFAULT_IS_GRAVEYARD[i],
                DEFAULT_IS_GRAVEYARD[rot(i)],
                "graveyards asymmetric at {i}"
            );
        }
        // The two necromancers start on rotated squares.
        assert_eq!(rot(NECRO_START[0] as usize), NECRO_START[1] as usize);
    }

    #[test]
    fn rot_bb_matches_cell_rot_exact() {
        for i in 0..NUM_CELLS {
            assert_eq!(rot_bb(1u128 << i), 1u128 << rot(i), "cell {i}");
        }
        // High bits above NUM_CELLS must be cleared.
        assert_eq!(rot_bb(!FULL), 0);
        let mut rng = ChaCha8Rng::seed_from_u64(0x5eed_1234);
        for _ in 0..200 {
            let raw: u128 = rng.gen();
            let bb = raw & FULL;
            let mut want: Bb = 0;
            for i in 0..NUM_CELLS {
                if (bb & (1u128 << i)) != 0 {
                    want |= 1u128 << rot(i);
                }
            }
            assert_eq!(rot_bb(bb), want);
            assert_eq!(rot_bb(raw), want);
            assert_eq!(rot_bb(rot_bb(bb)), bb);
        }
        assert_eq!(rot_bb(DEFAULT_GRAVEYARD_BB), DEFAULT_GRAVEYARD_BB);
    }

    #[test]
    fn reflect_necro_involution_distance_and_necro_swap() {
        for i in 0..NUM_CELLS {
            assert_eq!(reflect_necro(reflect_necro(i)), i, "not involution at {i}");
            let x = i % N;
            let y = i / N;
            if x + y == N - 1 {
                assert_eq!(reflect_necro(i), i, "anti-diagonal must be fixed at ({x},{y})");
            }
        }
        for a in 0..NUM_CELLS as u8 {
            let ra = reflect_necro(a as usize) as u8;
            for b in 0..NUM_CELLS as u8 {
                let rb = reflect_necro(b as usize) as u8;
                assert_eq!(dist(a, b), dist(ra, rb), "distance broken for {a},{b}");
            }
        }
        assert_eq!(
            reflect_necro(NECRO_START[0] as usize),
            NECRO_START[1] as usize
        );
        assert_eq!(
            reflect_necro(NECRO_START[1] as usize),
            NECRO_START[0] as usize
        );
    }

    #[test]
    fn yellow_near_spawn_preserves_multiplicity() {
        let list = yellow_near_spawn_list();
        let spawn = spawn_hexes_bb();
        for &h in &list {
            assert!(!has(spawn, h));
            assert!(has(dilate(spawn), h));
        }
        let mut counts: HashMap<u8, usize> = HashMap::new();
        for &h in &list {
            *counts.entry(h).or_default() += 1;
        }
        #[cfg(feature = "board10")]
        {
            assert_eq!(list.len(), 18);
            assert_eq!(counts.len(), 12);
            let mult2 = counts.values().filter(|&&c| c == 2).count();
            let mult1 = counts.values().filter(|&&c| c == 1).count();
            assert_eq!(mult2, 6);
            assert_eq!(mult1, 6);
        }
        #[cfg(not(feature = "board10"))]
        {
            assert!(list.len() > counts.len(), "7x7 near-spawn list must keep shared-neighbor duplicates");
            assert!(counts.values().any(|&c| c == 2));
        }
    }

    #[test]
    fn generate_random_map_invariants_across_1000_seeds() {
        let spawn = spawn_hexes_bb();
        let mut rot_only = 0usize;
        let mut refl_only = 0usize;
        let mut both = 0usize;
        let mut distinct = HashSet::new();

        for seed in 0..1000u64 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let (gy, water) = generate_random_map(&mut rng, false);
            assert_eq!(water, 0);
            assert_eq!(gy & !FULL, 0);
            assert_eq!(gy.count_ones() as usize, NUM_GRAVEYARDS);
            assert_eq!(gy & spawn, 0, "seed {seed}: graveyard on spawn hex");
            assert_eq!(dilate(gy) & gy, 0, "seed {seed}: adjacent graveyards");
            assert!(
                (gy & dilate(spawn)).count_ones() >= 2,
                "seed {seed}: fewer than 2 near-spawn graveyards"
            );
            let is_rot = is_symmetric_bb(gy, |c| rot(c as usize) as u8);
            let is_refl = is_symmetric_bb(gy, |c| reflect_necro(c as usize) as u8);
            assert!(is_rot || is_refl, "seed {seed}: map is neither rot nor refl symmetric");
            match (is_rot, is_refl) {
                (true, true) => both += 1,
                (true, false) => rot_only += 1,
                (false, true) => refl_only += 1,
                (false, false) => unreachable!(),
            }
            distinct.insert(gy);
        }
        assert!(rot_only > 250, "expected ~50/50 split, rot_only={rot_only}");
        assert!(refl_only > 250, "expected ~50/50 split, refl_only={refl_only}");
        assert!(rot_only + refl_only + both == 1000);
        assert!(distinct.len() > 200, "expected diverse maps, got {}", distinct.len());
    }

    #[test]
    fn generate_random_map_with_water_hook_valid() {
        let spawn = spawn_hexes_bb();
        for seed in 0..200u64 {
            let mut rng = ChaCha8Rng::seed_from_u64(0x1000 + seed);
            let (gy, water) = generate_random_map(&mut rng, true);
            assert_eq!(gy.count_ones() as usize, NUM_GRAVEYARDS);
            let wc = water.count_ones();
            assert!(
                (2..=10).contains(&wc),
                "seed {seed}: unexpected water count {wc}"
            );
            assert_eq!(water & spawn, 0);
            assert_eq!(water & gy, 0);
            assert_eq!(gy & !reachable_without_water(NECRO_START[0], water), 0);
            assert_eq!(gy & !reachable_without_water(NECRO_START[1], water), 0);
        }
    }
}
