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

/// Target water tile range for `generate_random_map(..., true)`.
#[cfg(not(feature = "board10"))]
const WATER_COUNT_MIN: usize = 4;
#[cfg(not(feature = "board10"))]
const WATER_COUNT_MAX: usize = 10;
#[cfg(feature = "board10")]
const WATER_COUNT_MIN: usize = 10;
#[cfg(feature = "board10")]
const WATER_COUNT_MAX: usize = 22;

/// Probability of using clustered symmetric blob growth (vs scattered symmetric fill) for water.
const WATER_CLUSTERED_PROB: f64 = 0.85;

/// A named standard Minions board map (`graveyards` and `water` bitboards).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandardMap {
    pub id: &'static str,
    pub name: &'static str,
    pub graveyards: Bb,
    pub water: Bb,
}

#[cfg(feature = "board10")]
const fn parse_standard_map(id: &'static str, name: &'static str, ascii: &str) -> StandardMap {
    let bytes = ascii.as_bytes();
    let mut graveyards: Bb = 0;
    let mut water: Bb = 0;
    let mut cell = 0usize;
    let mut p = 0usize;
    while p < bytes.len() {
        match bytes[p] {
            b' ' | b'\n' | b'\r' | b'\t' => {}
            b'g' => {
                assert!(cell < NUM_CELLS, "standard map has more than NUM_CELLS tiles");
                graveyards |= 1u128 << cell;
                cell += 1;
            }
            b'w' | b'W' => {
                assert!(cell < NUM_CELLS, "standard map has more than NUM_CELLS tiles");
                water |= 1u128 << cell;
                cell += 1;
            }
            b'.' | b's' | b't' | b'z' | b'm' | b'a' | b'A' | b'e' | b'E' | b'f' | b'F' => {
                assert!(cell < NUM_CELLS, "standard map has more than NUM_CELLS tiles");
                cell += 1;
            }
            _ => panic!("unexpected tile character in standard map ASCII"),
        }
        p += 1;
    }
    assert!(cell == NUM_CELLS, "standard map must contain exactly NUM_CELLS tiles");
    StandardMap {
        id,
        name,
        graveyards,
        water,
    }
}

/// The 10 official 10×10 Minions maps (6 basic + 4 advanced), parsed verbatim at compile time
/// from upstream `BoardMaps.scala` (`s`/`t`/`z`/`a`/`A`/`e`/`E`/`f`/`F` stripped to Ground;
/// `g` -> graveyard; `w`/`W` -> water).
#[cfg(feature = "board10")]
pub const STANDARD_MAPS: [StandardMap; 10] = [
    parse_standard_map(
        "midnight_lake",
        "Midnight Lake",
        "
 . g . w w . . . g .
  . . . . . . . . . g
   . . . . . . . . . .
    g . . g . w w . . .
     w . . . w w w . . .
      . . . . w w . . . w
       . g . . . . g . . w
        . . . . . . . . . .
         . . . g . . . . . g
          . . . . . w g . . .
",
    ),
    parse_standard_map(
        "eternal_battlefield",
        "Eternal Battlefield",
        "
 w w . g . . . . . g
  w . . . . . g . . .
   . . . . . . . . . .
    . . . . . . . . g .
     . g w . . . . . . .
      w w g . . . . . . .
       w . . . . . . . . g
        . . . . g w . . . .
         . g . . w g . . . w
          . . . w w . . . w w
",
    ),
    parse_standard_map(
        "forbidden_isle",
        "Forbidden Isle",
        "
 w w w w w w w w w w
  w w . . g . w g . w
   w g . . . . . . . w
    w . . . . . . . . w
     w . . g w . . . g w
      w g . . . w g . . w
       w . . . . . . . . w
        w . . . . . . . g w
         w . g w . g . . w w
          w w w w w w w w w w
",
    ),
    parse_standard_map(
        "mega_puddles",
        "MegaPuddles",
        "
 w . . w . . w . . w
  . g . . w . . g . .
   . . . . . w . . w .
    w . . g . . w . . g
     . w . . g . . w . .
      . . w . . g . . w .
       g . . w . . g . . w
        . w . . w . . . . .
         . . g . . w . . g .
          w . . w . . w . . w
",
    ),
    parse_standard_map(
        "blackened_shores",
        "Blackened Shores",
        "
 . . g . . . g . . .
  w . . . . . . . . .
   w . . . . . . . . .
    w . . . . g . . . g
     g w . . . . g . . .
      w . . w w . . . . .
       w g . . w . . . . .
        w . w . . . . . . g
         . . . g . w . . . .
          . . w w w g w w w .
",
    ),
    parse_standard_map(
        "river_styx",
        "River Styx",
        "
 . . . . w w . . g .
  . g . . w . . . . .
   . . . g . . . . . .
    . . . . . . . w . .
     . . w w . . g w g .
      . g w g . . w w . .
       . . w . . . . . . .
        . . . . . . g . . .
         . . . . . w . . g .
          . g . . w w . . . .
",
    ),
    parse_standard_map(
        "sorcerers_lair",
        "Sorcerer's Lair",
        "
 s w . . . g . . w w
  w . . . . w . g . w
   g . . . w . . . g .
    . . . . . . . . . .
     w . g . s . . . w g
      . . w . . s . w . .
       . . . . . . . . . .
        g . . . w g . . . .
         . w . . . . . . . w
          w . g . . w . g w s
",
    ),
    parse_standard_map(
        "chaos_diamond",
        "Chaos Diamond",
        "
 . . . w . . . . g .
  . g . . g . . t . w
   w . . . . . . . w w
    w . . w . . . w . .
     . . . . g . . . g .
      . g . . . g . . . .
       . . w . . . w . . w
        w w . . . . . . . w
         w . t . . g . . g .
          . g . . . . w . . .
",
    ),
    parse_standard_map(
        "apocalypse",
        "Apocalypse",
        "
 . . g . . . . . g z
  w . . . . . . . . .
   w . . . g . . . . .
    w . . . . . . . . .
     . . w w . . g w . g
      g . w g . . w w . .
       . . . . . . . . . w
        . . . . . g . . . w
         . . . . . . . . . w
          z g . . . . . g . .
",
    ),
    parse_standard_map(
        "treacherous_pathways",
        "Treacherous Pathways",
        "
 . g . . . . . g . .
  . . . . . . . a . .
   . . f . g . . W a g
    . . . . . . . . . .
     g . . . . . . . . .
      w e w w F . . g . .
       . . . . w . . . . .
        . . . . w . . f . .
         g A . . e . . . . g
          E g . . w g . . . .
",
    ),
];

/// Empty standard map list on 7×7 builds (`STANDARD_MAPS` is 10×10 `board10` only).
#[cfg(not(feature = "board10"))]
pub const STANDARD_MAPS: [StandardMap; 0] = [];

/// Look up a standard map by its stable snake_case `id`.
pub fn standard_map_by_id(id: &str) -> Option<&'static StandardMap> {
    STANDARD_MAPS.iter().find(|m| m.id == id)
}

/// Sample a standard map uniformly at random (10×10 `board10` only).
#[cfg(feature = "board10")]
pub fn pick_standard_map(rng: &mut impl Rng) -> &'static StandardMap {
    &STANDARD_MAPS[rng.gen_range(0..STANDARD_MAPS.len())]
}

/// Stub for 7×7 builds where [`STANDARD_MAPS`] is empty.
#[cfg(not(feature = "board10"))]
pub fn pick_standard_map(_rng: &mut impl Rng) -> &'static StandardMap {
    panic!("pick_standard_map is only available with the `board10` feature")
}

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

fn fill_water_clustered(
    water: &mut Bb,
    target_count: usize,
    sym: impl Fn(u8) -> u8,
    forbidden: Bb,
    rng: &mut impl Rng,
) {
    let mut all_cells: [u8; NUM_CELLS] = array::from_fn(|i| i as u8);
    let mut max_blobs = 16usize;
    while (water.count_ones() as usize) < target_count && max_blobs > 0 {
        max_blobs -= 1;
        all_cells.shuffle(rng);
        let mut seed_pair: Bb = 0;
        let mut blob: Bb = 0;
        for &h in &all_cells {
            let partner = sym(h);
            let pair = bit(h) | bit(partner);
            if pair & (forbidden | *water) != 0 {
                continue;
            }
            if (*water | pair).count_ones() as usize > target_count {
                continue;
            }
            seed_pair = pair;
            blob = bit(h);
            break;
        }
        if seed_pair == 0 {
            break;
        }
        *water |= seed_pair;

        let steps = rng.gen_range(2..=4usize);
        for _ in 0..steps {
            if (water.count_ones() as usize) >= target_count {
                break;
            }
            let frontier = dilate(blob) & !(forbidden | *water);
            if frontier == 0 {
                break;
            }
            let mut cands: Vec<u8> = cells(frontier)
                .filter(|&h| {
                    let partner = sym(h);
                    let pair = bit(h) | bit(partner);
                    pair & (forbidden | *water) == 0
                        && (*water | pair).count_ones() as usize <= target_count
                })
                .collect();
            if cands.is_empty() {
                break;
            }
            let h = cands.swap_remove(rng.gen_range(0..cands.len()));
            let partner = sym(h);
            *water |= bit(h) | bit(partner);
            blob |= bit(h);
        }
    }
    if (water.count_ones() as usize) < target_count {
        fill_symmetric(water, target_count, sym, forbidden, rng, false);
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

fn land_bfs_dist(start: u8, goal: u8, water: Bb) -> Option<u32> {
    let pass = FULL & !water;
    if !has(pass, start) || !has(pass, goal) {
        return None;
    }
    let mut seen = bit(start);
    let mut steps = 0u32;
    while !has(seen, goal) {
        let next = seen | (dilate(seen) & pass);
        if next == seen {
            return None;
        }
        seen = next;
        steps += 1;
    }
    Some(steps)
}

/// Returns `true` if removing any single land hex splits the connected land graph into
/// two or more components of size `>= 2` (a non-trivial 1-hex land bottleneck).
fn has_nontrivial_land_bottleneck(water: Bb) -> bool {
    let land = FULL & !water;
    for v in cells(land) {
        let nbs = dilate(bit(v)) & land;
        if nbs.count_ones() <= 1 {
            continue;
        }
        // Sound fast-path: if v's land neighbors are mutually connected among themselves,
        // removing v cannot disconnect any path through v.
        let mut nb_reach = bit(nbs.trailing_zeros() as u8);
        loop {
            let next = nb_reach | (dilate(nb_reach) & nbs);
            if next == nb_reach {
                break;
            }
            nb_reach = next;
        }
        if nb_reach == nbs {
            continue;
        }
        let rem = land & !bit(v);
        let blocked = water | bit(v);
        let mut unvisited = rem;
        let mut big_comps = 0u32;
        while unvisited != 0 {
            let s = unvisited.trailing_zeros() as u8;
            let comp = reachable_without_water(s, blocked);
            unvisited &= !comp;
            if comp.count_ones() >= 2 {
                big_comps += 1;
                if big_comps >= 2 {
                    return true;
                }
            }
        }
    }
    false
}

fn map_is_valid(
    graveyards: Bb,
    water: Bb,
    spawn_hexes: Bb,
    near_spawn_bb: Bb,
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
    if (graveyards & near_spawn_bb).count_ones() as usize != NEAR_SPAWN_SEED_TARGET {
        return false;
    }
    if water != 0 {
        let land = FULL & !water;
        if reachable_without_water(NECRO_START[0], water) != land {
            return false;
        }
        let Some(d_land) = land_bfs_dist(NECRO_START[0], NECRO_START[1], water) else {
            return false;
        };
        if d_land > dist(NECRO_START[0], NECRO_START[1]) + 2 {
            return false;
        }
        if has_nontrivial_land_bottleneck(water) {
            return false;
        }
    }
    true
}

fn generate_random_map_with_attempts(rng: &mut impl Rng, with_water: bool) -> (Bb, Bb, usize) {
    let spawn_hexes = spawn_hexes_bb();
    let near_spawn_bb = dilate(spawn_hexes) & !spawn_hexes;
    let midfield_forbidden = spawn_hexes | near_spawn_bb;
    let yellow_near_spawn = yellow_near_spawn_list();
    for attempt in 1..=200usize {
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
        if (graveyards & near_spawn_bb).count_ones() as usize != NEAR_SPAWN_SEED_TARGET {
            continue;
        }
        fill_symmetric(
            &mut graveyards,
            NUM_GRAVEYARDS,
            sym,
            midfield_forbidden,
            rng,
            true,
        );
        if graveyards.count_ones() as usize != NUM_GRAVEYARDS {
            continue;
        }

        let mut water: Bb = 0;
        if with_water {
            let mut water_count = rng.gen_range(WATER_COUNT_MIN..=WATER_COUNT_MAX);
            if use_rot && water_count % 2 == 1 {
                water_count = if rng.gen::<bool>() {
                    (water_count + 1).min(WATER_COUNT_MAX)
                } else {
                    (water_count - 1).max(WATER_COUNT_MIN)
                };
            }
            let forbidden_water = spawn_hexes | graveyards;
            if rng.gen::<f64>() < WATER_CLUSTERED_PROB {
                fill_water_clustered(&mut water, water_count, sym, forbidden_water, rng);
            } else {
                fill_symmetric(&mut water, water_count, sym, forbidden_water, rng, false);
            }
            trim_to_count(&mut water, water_count, sym, rng);
            let wc = water.count_ones() as usize;
            if !(WATER_COUNT_MIN..=WATER_COUNT_MAX).contains(&wc) {
                continue;
            }
        }

        if map_is_valid(graveyards, water, spawn_hexes, near_spawn_bb, sym) {
            return (graveyards, water, attempt);
        }
    }
    panic!("could not generate a valid random map after 200 retries");
}

/// Generate a non-pathological random symmetric map `(graveyards, water)`:
/// - Exact `NEAR_SPAWN_SEED_TARGET` home graveyards (`4` on 10×10, `2` on 7×7) + remaining midfield graveyards.
/// - When `with_water == true`, samples `W ∈ 10..=22` on 10×10 (`4..=10` on 7×7) with 85% clustered
///   symmetric blob growth + 15% scattered symmetric fill, enforcing single connected land component,
///   bounded Necromancer land detour (`<= dist + 2`), and zero non-trivial 1-hex land bottlenecks.
pub fn generate_random_map(rng: &mut impl Rng, with_water: bool) -> (Bb, Bb) {
    let (gy, water, _) = generate_random_map_with_attempts(rng, with_water);
    (gy, water)
}

/// Generate a random symmetric graveyard bitboard with no water (Step 1 convenience helper).
pub fn generate_random_graveyards(rng: &mut impl Rng) -> Bb {
    generate_random_map(rng, false).0
}

#[cfg(test)]
mod rotation_tests {
    use std::collections::{HashMap, HashSet};

    #[cfg(feature = "board10")]
    use playground_core::Game;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[cfg(feature = "board10")]
    use crate::game::{Minions, MinionsState};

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
            assert_eq!(
                (gy & dilate(spawn)).count_ones() as usize,
                NEAR_SPAWN_SEED_TARGET,
                "seed {seed}: expected exact {NEAR_SPAWN_SEED_TARGET} near-spawn graveyards"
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
    fn generate_random_map_with_water_500_seeds_non_pathological() {
        let spawn = spawn_hexes_bb();
        let near_spawn = dilate(spawn) & !spawn;
        let base_necro_dist = dist(NECRO_START[0], NECRO_START[1]);
        let mut total_attempts = 0usize;
        let mut total_water_tiles = 0usize;
        let mut total_water_deg = 0usize;
        let n_seeds = 500u64;

        for seed in 0..n_seeds {
            let mut rng = ChaCha8Rng::seed_from_u64(0x1000 + seed);
            let (gy, water, attempts) = generate_random_map_with_attempts(&mut rng, true);
            total_attempts += attempts;

            assert_eq!(gy & !FULL, 0);
            assert_eq!(water & !FULL, 0);
            assert_eq!(gy.count_ones() as usize, NUM_GRAVEYARDS);
            assert_eq!(gy & spawn, 0, "seed {seed}: graveyard on spawn hex");
            assert_eq!(dilate(gy) & gy, 0, "seed {seed}: adjacent graveyards");
            let home_gy = (gy & near_spawn).count_ones() as usize;
            let midfield_gy = (gy & !near_spawn).count_ones() as usize;
            assert_eq!(
                home_gy, NEAR_SPAWN_SEED_TARGET,
                "seed {seed}: expected exact {NEAR_SPAWN_SEED_TARGET} home graveyards, got {home_gy}"
            );
            assert_eq!(
                midfield_gy,
                NUM_GRAVEYARDS - NEAR_SPAWN_SEED_TARGET,
                "seed {seed}: unexpected midfield graveyard count {midfield_gy}"
            );

            let wc = water.count_ones() as usize;
            assert!(
                (WATER_COUNT_MIN..=WATER_COUNT_MAX).contains(&wc),
                "seed {seed}: unexpected water count {wc} outside {WATER_COUNT_MIN}..={WATER_COUNT_MAX}"
            );
            assert_eq!(water & spawn, 0, "seed {seed}: water on spawn");
            assert_eq!(water & gy, 0, "seed {seed}: water on graveyard");

            let is_rot = is_symmetric_bb(gy, |c| rot(c as usize) as u8)
                && is_symmetric_bb(water, |c| rot(c as usize) as u8);
            let is_refl = is_symmetric_bb(gy, |c| reflect_necro(c as usize) as u8)
                && is_symmetric_bb(water, |c| reflect_necro(c as usize) as u8);
            assert!(is_rot || is_refl, "seed {seed}: map not symmetric");

            // (a) Single connected land component (0 cut-off land hexes).
            let land = FULL & !water;
            assert_eq!(
                reachable_without_water(NECRO_START[0], water),
                land,
                "seed {seed}: disconnected land hexes"
            );
            assert_eq!(gy & !reachable_without_water(NECRO_START[1], water), 0);

            // (b) Bounded Necromancer land detour.
            let d_land = land_bfs_dist(NECRO_START[0], NECRO_START[1], water)
                .expect("necros must be connected by land");
            assert!(
                d_land <= base_necro_dist + 2,
                "seed {seed}: land detour {d_land} > {}",
                base_necro_dist + 2
            );

            // (c) Zero non-trivial 1-hex bottlenecks.
            assert!(
                !has_nontrivial_land_bottleneck(water),
                "seed {seed}: map has a non-trivial 1-hex land bottleneck"
            );

            total_water_tiles += wc;
            for c in cells(water) {
                total_water_deg += (dilate(bit(c)) & water).count_ones() as usize;
            }
        }

        let mean_attempts = total_attempts as f64 / n_seeds as f64;
        assert!(
            mean_attempts < 5.0,
            "expected fast retry count (< 5.0 mean), got {mean_attempts:.2}"
        );
        let mean_water_deg = total_water_deg as f64 / total_water_tiles as f64;
        #[cfg(feature = "board10")]
        assert!(
            mean_water_deg > 0.9,
            "expected clustered water on 10x10 (mean degree > 0.9), got {mean_water_deg:.3}"
        );
        #[cfg(not(feature = "board10"))]
        assert!(
            mean_water_deg > 0.5,
            "expected clustered water on 7x7 (mean degree > 0.5), got {mean_water_deg:.3}"
        );
    }

    #[test]
    fn bottleneck_detector_distinguishes_bridge_from_leaf() {
        // Empty water has no bottlenecks.
        assert!(!has_nontrivial_land_bottleneck(0));
        // Wall off corner a0 = (0,0) with its neighbors (1,0) and (0,1) -> leaf at (0,0) is
        // cut off if both are water; instead leave only (1,0) open so (0,0) is a 1-hex leaf
        // attached via (1,0): removing (1,0) only splits off {a0} (size 1) -> NOT a bottleneck.
        let leaf_water = bit(idx(0, 1));
        assert!(!has_nontrivial_land_bottleneck(leaf_water));
        // Now wall off a 2-hex pocket {(0,0), (1,0)} attached only via (2,0):
        // block (0,1), (1,1), (2,1) and (0,2)? Wait: (0,0) nbs: (1,0), (0,1).
        // (1,0) nbs: (0,0), (2,0), (0,1), (1,1).
        // Blocking (0,1) and (1,1) leaves {(0,0), (1,0)} connected to the rest ONLY through (2,0)!
        let bridge_water = bit(idx(0, 1)) | bit(idx(1, 1));
        assert!(has_nontrivial_land_bottleneck(bridge_water));
    }

    #[cfg(feature = "board10")]
    #[test]
    fn standard_maps_exact_masks_and_invariants() {
        let expected: [(&str, &str, u128, u128, bool, u32); 10] = [
            (
                "midnight_lake",
                "Midnight Lake",
                0x1020800042000000240080102,
                0x08000002008c0711800000018,
                false,
                0,
            ),
            (
                "eternal_battlefield",
                "Eternal Battlefield",
                0x0002204200010024000010208,
                0xc62100800100c040000000403,
                false,
                0,
            ),
            (
                "forbidden_isle",
                "Forbidden Isle",
                0x0002440000109080000224000,
                0xfff0980601886118060190fff,
                true,
                2,
            ),
            (
                "mega_puddles",
                "MegaPuddles",
                0x0010400041080108200020800,
                0x9242004a08410821052004249,
                true,
                0,
            ),
            (
                "blackened_shores",
                "Blackened Shores",
                0x0800880002000418800000044,
                0x7702001411064020040100400,
                false,
                0,
            ),
            (
                "river_styx",
                "River Styx",
                0x0090010000029400000800900,
                0x0c020000043108c2000004030,
                true,
                2,
            ),
            (
                "sorcerers_lair",
                "Sorcerer's Lair",
                0x2100008400002040010120020,
                0x4860204000211010001088702,
                false,
                0,
            ),
            (
                "chaos_diamond",
                "Chaos Diamond",
                0x0092000000089100000004900,
                0x1000180e44000002270180008,
                true,
                0,
            ),
            (
                "apocalypse",
                "Apocalypse",
                0x2080008000026400001000104,
                0x00200802003108c0040100400,
                true,
                0,
            ),
            (
                "treacherous_pathways",
                "Treacherous Pathways",
                0x08a0100000200010021000082,
                0x0400004010034000008000000,
                false,
                0,
            ),
        ];

        assert_eq!(STANDARD_MAPS.len(), expected.len());
        let spawn = spawn_hexes_bb();
        let near_spawn = dilate(spawn) & !spawn;

        for (i, (m, &(id, name, exp_gy, exp_w, expect_rot, exp_on_spawn))) in
            STANDARD_MAPS.iter().zip(expected.iter()).enumerate()
        {
            assert_eq!(m.id, id, "map {i} id mismatch");
            assert_eq!(m.name, name, "map {i} name mismatch");
            assert_eq!(m.graveyards, exp_gy, "map {id}: graveyard mask mismatch");
            assert_eq!(m.water, exp_w, "map {id}: water mask mismatch");
            assert_eq!(m.graveyards & !FULL, 0, "map {id}: graveyard out of bounds");
            assert_eq!(m.water & !FULL, 0, "map {id}: water out of bounds");
            assert_eq!(m.graveyards.count_ones(), 10, "map {id}: gy count != 10");
            assert_eq!(m.graveyards & m.water, 0, "map {id}: gy overlaps water");
            assert_eq!(m.water & spawn, 0, "map {id}: water overlaps spawn");
            assert_eq!(
                dilate(m.graveyards) & m.graveyards,
                0,
                "map {id}: adjacent graveyards"
            );

            let is_rot = rot_bb(m.graveyards) == m.graveyards && rot_bb(m.water) == m.water;
            let is_refl = is_symmetric_bb(m.graveyards, |c| reflect_necro(c as usize) as u8)
                && is_symmetric_bb(m.water, |c| reflect_necro(c as usize) as u8);
            if expect_rot {
                assert!(is_rot, "map {id}: expected rot_bb symmetry");
            } else {
                assert!(is_refl, "map {id}: expected reflect_necro symmetry");
            }

            for &necro in &NECRO_START {
                let reach = reachable_without_water(necro, m.water);
                assert_eq!(
                    m.graveyards & !reach,
                    0,
                    "map {id}: unreachable graveyard from necro {necro}"
                );
            }

            let gy_on_spawn = (m.graveyards & spawn).count_ones();
            let gy_near = (m.graveyards & near_spawn).count_ones();
            assert_eq!(gy_on_spawn, exp_on_spawn, "map {id}: gy_on_spawn mismatch");
            assert_eq!(
                gy_near + gy_on_spawn,
                4,
                "map {id}: expected gy_near + gy_on_spawn == 4"
            );

            assert_eq!(standard_map_by_id(id), Some(m));

            let st = MinionsState::with_map(m.graveyards, m.water);
            let encoded = Minions::encode_state(&st);
            let decoded = Minions::decode_state(&encoded)
                .unwrap_or_else(|e| panic!("map {id}: decode_state failed: {e:#}"));
            assert_eq!(decoded, st, "map {id}: encode/decode round-trip mismatch");
        }

        assert_eq!(standard_map_by_id("nonexistent_map"), None);

        let mut rng = ChaCha8Rng::seed_from_u64(0x57d_a001);
        let mut seen = HashSet::new();
        for _ in 0..200 {
            seen.insert(pick_standard_map(&mut rng).id);
        }
        assert_eq!(seen.len(), 10, "pick_standard_map must cover all 10 maps");
    }

    #[cfg(not(feature = "board10"))]
    #[test]
    fn standard_maps_empty_on_board7() {
        assert!(STANDARD_MAPS.is_empty());
        assert_eq!(standard_map_by_id("midnight_lake"), None);
    }
}
