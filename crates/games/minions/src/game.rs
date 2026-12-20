//! Rules for the simplified Minions variant.
//!
//! ## What this is
//!
//! Minions (Matir03/minions) is a two-team game played across several 10×10 hex
//! boards: a *General* spends money on spells to walk a shared techline and
//! unlock units, while *Captains* fight for each board, and the first team to
//! `n - floor(n/4)` board points wins. This crate keeps the board fight and
//! throws away everything above it:
//!
//! - **One board.** No blotto across boards, no board resets, no reinforcement
//!   zones carried between boards.
//! - **One board point.** Winning the board wins the game, so board points need
//!   no representation at all.
//! - **No generaling.** No techline, no spells, no `$8n` spell purchases. The
//!   five buyable units ([`crate::units::BUYABLE`]) are unlocked from move one.
//! - **Five units + necromancer.** `zombie` (the always-acquired basic) plus the
//!   first four techline cards `skeleton`, `serpent`, `warg`, `ghost`. Only the
//!   basic necromancer exists, so the "choose an advanced necromancer" setup
//!   phase is gone with the resets.
//! - **All land** — see [`crate::map`].
//!
//! Also dropped, because they only make the action space bigger without
//! changing what the game is about: blink, spell casting, and resignation.
//!
//! ## What is kept, faithfully
//!
//! Unit stats and keywords (except two prices: the warg costs 3 and rebates 1,
//! where the full game has 4 and 2, and the ghost rebates nothing, where the
//! full game rebates 1); cyclic moves (a set of friendly units that each step
//! into the next one's cell at once, [`MinionsMove::Cycle`]); the attack/spawn
//! phase split; damage that
//! accumulates within a turn and clears at end of turn; `lumbering` barring
//! move-then-attack; `flying` moving through enemies; `persistent` converting
//! `Unsummon` into 1 damage; unsummoned units bouncing to reinforcements;
//! rebates paid to the *owner* of a dying unit; income of
//! `graveyards + 2 + 1 soul`; the first player's opening turn having no spawn
//! phase; and the two ways to take a board — kill the enemy necromancer, or
//! hold [`GRAVEYARDS_TO_WIN`] graveyards at the end of the opponent's turn.
//!
//! ## Turn shape
//!
//! A turn is a *sequence* of [`MinionsMove`]s, the way an Arimaa turn is a
//! sequence of steps, ending with the [`MinionsMove::EndPhase`] that closes the
//! spawn phase. Attack phase → spawn phase → end of turn; each `EndPhase`
//! advances one step. Every position therefore has at least one legal move.
//!
//! Games that reach [`MAX_TURNS`] are decided by [`adjudicate`] rather than
//! played out — the full game has no draws, but two passive players can shuffle
//! forever, and self-play needs a bound.
//!
//! ## Board-reset advanced Necromancer selection (`adv_necro_sel`, S9)
//!
//! When [`MinionsState::adv_necro_sel`] is enabled on a multi-point match, each
//! board reset sets `necro_pick_pending = [true, true]` and resets both sides to
//! the neutral [`crate::units::NECRO_BASIC`] placeholder until each player picks
//! an unused advanced Necromancer ([`MinionsMove::PickNecro`]) at the start of
//! their first turn on the new board. Intentional divergences from upstream
//! `minions-python`:
//! - Uses the 6 spell/terrain-less advanced Necromancers (`0x3F -> 0x00`
//!   wrap-around) rather than `minions-python`'s 8 types (including `terrain`
//!   and `mana`).
//! - Enforces pick-first at turn start with a neutral `NECRO_BASIC` placeholder,
//!   fixing `minions-python`'s provisional-`available[0]` double-zombie quirk.
//! - Leaves an unpicked side's `necros_used` bitmask unchanged if a board ends
//!   before their first turn.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_min_epu8, _mm_movemask_epi8, _mm_or_si128,
    _mm_set1_epi8, _mm_sub_epi8,
};
use std::cmp::Ordering;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::mem::MaybeUninit;
use std::ptr::{
    addr_of, addr_of_mut, copy_nonoverlapping, eq as ptr_eq, read as ptr_read, write as ptr_write,
};
use std::sync::{Arc, OnceLock};

use anyhow::{anyhow, bail, Result};
use playground_core::{Game, Outcome, Player, SearchOutcome, Solver, SolverBudget};

use crate::bitboard::{bit, cells, dilate, has, reachable, Bb, FULL};
use crate::map::{
    cell_name, dist, rot, rot_bb, start_zombies, DEFAULT_GRAVEYARD_BB, N as MAP_N, NECRO_START,
    NEIGHBORS, NO_CELL, NUM_CELLS,
};
#[cfg(test)]
use crate::map::GRAVEYARD_XY;
use crate::net_seat::choose as net_seat_choose;
use crate::solver::greedy_move;
use crate::spells::{
    determinize_for_mover, sample_spell_worlds_for_mover, spell_mask_for_wave, DeckMode,
    ObservableSpellView, OfferPool, PerTeamSide1Deck, SpawnGrant, SpellColdState, SpellId,
    SpellState, UnitDur, CAT2B_SPELL_MASK, DUR_ATK_MOD, DUR_FROZEN_SYM, DUR_LUMBERING,
    DUR_PERSISTENT, DUR_SHACKLE, DUR_WING_CLIP, FULL_46_SPELL_MASK, MAX_OFFER, MAX_SPAWN_GRANTS,
    NUM_SPELLS, WAVE1_SPELL_MASK, WAVE2_SPELL_MASK, WAVE3_SPELL_MASK, WAVE4_SPELL_MASK,
    WAVE5_SPELL_MASK, WAVE6_SPELL_MASK, WILD_CARD_MODE_DAMAGE, WILD_CARD_MODE_UNSUMMON,
};
use crate::units::{
    Attack, NecroSpec, RosterRef, TerrainKind, Unit, UnitDef, UnitStats, UnitTable,
    ADV_NECROS_FULL, ADV_NECRO_FULL_NAMES, ALL_ADV_NECROS_MASK, ALL_ADV_NECROS_WAVE1_MASK,
    ALL_ADV_NECROS_WAVE3_MASK, BUYABLE, CLASSIC_AVAIL, CLASSIC_UNIT_TABLE, LEGACY_NUM_BUYABLE,
    LEGACY_NUM_UNITS, MAX_ROSTER_SLOTS, NECRO_BASIC, NECRO_TERRAIN, NUM_BUYABLE, NUM_TERRAINS,
    NUM_UNITS, N_ADV_NECROS, N_ADV_NECROS_FULL,
};

pub use crate::map::GRAVEYARDS_TO_WIN;

/// Precomputed ball of cells within `r` hex steps of `from` (`r ∈ 0..=6`, including `from`).
pub(crate) static REACH_BALL: [[Bb; 7]; NUM_CELLS] = {
    let mut t = [[0 as Bb; 7]; NUM_CELLS];
    let mut i = 0;
    while i < NUM_CELLS {
        let mut b: Bb = 1u128 << i;
        t[i][0] = b;
        let mut r = 1;
        while r < 7 {
            b |= dilate(b);
            t[i][r] = b;
            r += 1;
        }
        i += 1;
    }
    t
};

/// Precomputed bitboard of direct hex neighbors of `i` (excluding `i` itself).
pub(crate) static ADJ_BB: [Bb; NUM_CELLS] = {
    let mut t = [0 as Bb; NUM_CELLS];
    let mut i = 0;
    while i < NUM_CELLS {
        t[i] = dilate(1u128 << i) & !(1u128 << i);
        i += 1;
    }
    t
};

/// Six neighbors per cell with missing rim slots padded with `i` itself (guaranteed `< NUM_CELLS`).
/// Safe for enemy-occupancy checks whenever `i` holds a friendly piece or is empty.
static NEIGHBORS_SELF_PADDED: [[u8; 6]; NUM_CELLS] = {
    let mut t = [[0u8; 6]; NUM_CELLS];
    let mut i = 0;
    while i < NUM_CELLS {
        let mut d = 0;
        while d < 6 {
            let n = NEIGHBORS[i][d];
            t[i][d] = if n == NO_CELL { i as u8 } else { n };
            d += 1;
        }
        i += 1;
    }
    t
};

const _: () = {
    let mut i = 0;
    while i < NUM_CELLS {
        let mut d = 0;
        while d < 6 {
            assert!((NEIGHBORS_SELF_PADDED[i][d] as usize) < NUM_CELLS);
            d += 1;
        }
        i += 1;
    }
};

/// Cells within `r` hex steps of `from`, excluding `from` itself (`O(1)` table lookup for `r <= 6`).
#[inline]
pub(crate) fn attack_ring(from: u8, r: u8) -> Bb {
    let idx = r as usize;
    if idx == 1 {
        ADJ_BB[from as usize]
    } else if idx < 7 {
        REACH_BALL[from as usize][idx] & !bit(from)
    } else {
        reachable(bit(from), r, FULL) & !bit(from)
    }
}

/// Reachable ball for a flying unit at `from` with movement `speed` (`O(1)` table lookup for `speed <= 6`).
#[inline]
pub(crate) fn flying_reach_ball(from: u8, speed: u8) -> Bb {
    let idx = speed as usize;
    if idx < 7 {
        REACH_BALL[from as usize][idx]
    } else {
        reachable(bit(from), speed, FULL)
    }
}

/// Money the second player starts with, compensating for moving second.
///
/// The full game's `START_MONEY_PER_BOARD` is 6, which this matched until
/// 2026-09-02; it is now 3. This is the *base* compensation only — self-play and
/// eval price the handicap themselves, self-play by drawing from
/// `BID_MIN..=BID_MAX` and eval by bidding, so this constant sets the opening
/// balance for a plain [`MinionsState::default`]: the interactive seat the UI
/// serves, and the fallback when neither side can bid.
pub const START_MONEY_SECOND: u16 = 3;

/// Reinforcements each side starts with (`+1 Zombie`, matching upstream `reset_board`).
///
/// Indexed by [`BUYABLE`] slot (`0 = Zombie`). Both sides receive the same
/// starting reinforcement, so initial net-worth balance is unchanged.
pub const START_REINFORCEMENTS: [u8; NUM_BUYABLE] = {
    let mut r = [0u8; NUM_BUYABLE];
    r[0] = 1;
    r
};

/// Range of starting-money handicaps drawn during self-play, as *blue's*
/// (second player's) advantage in gold. Negative gives the money to yellow.
///
/// A fixed handicap makes the seat, not the play, decide a game at the turn cap:
/// with `START_MONEY_SECOND` alone the second player finished ahead by +6..+12
/// net worth in every measured game, so a match that alternates seats scores
/// exactly 0.5 whatever the players' strengths and nothing is ever promoted.
///
/// Randomising it does two jobs. It breaks that determinism in the training
/// distribution, and it forces the value head to *price* the handicap — which is
/// what the bidding phase then binary-searches over to find the compensation
/// that makes a game even.
pub const BID_MIN: i16 = -5;
pub const BID_MAX: i16 = 10;
/// Flat part of end-of-turn income: `+2` per board, `+1` soul for the basic
/// necromancer.
pub const BASE_INCOME: u16 = 3;
/// Turns (counting each side's separately, so this is 20 apiece) after which the
/// game is decided by [`adjudicate`] instead of being played out.
/// 20 side-turns — ten apiece — on the 7x7 board.
pub const MAX_TURNS: u16 = 30;

/// Net-worth balances kept in the state (`nw_hist`, newest last).
///
/// Adjudication averaged them until 2026-10-11; it now reads only the newest,
/// the balance at the end of the final turn (the user's rule). The window stays
/// in the state so its byte layout (records, pools, the UI) is unchanged.
pub const ADJ_WINDOW: usize = 6;

/// Feature planes produced by [`Game::to_features`].
pub const PLANES: usize = 26;

/// A side's **net worth**: gold, plus the cost of every unit it owns, whether on
/// the board or waiting in reinforcements.
///
/// Units are valued at [`UnitStats::cost`], not `rebate`, and that choice is the
/// whole point: paying `cost` gold for a unit worth `cost` leaves net worth
/// exactly unchanged, so buying and spawning is a **no-op** under this measure.
/// Valuing at `rebate` (which is strictly lower — a skeleton costs 4 and rebates
/// 2) would still tax every purchase and leave a weaker version of the same
/// hoarding incentive.
///
/// Reinforcements count at full value because an unsummoned unit is not lost:
/// it returns to its owner's pool and can be respawned for free. Unsummoning
/// therefore costs its victim tempo but not material, while a **kill** removes
/// the unit outright. That asymmetry is real and this scoring preserves it.
pub fn net_worth(state: &MinionsState, side: u8) -> u32 {
    let mut total = u32::from(state.money[side as usize]);
    let stats = &state.roster.stats;
    let necro_cost = u32::from(state.necros[side as usize].def.cost);
    let mut bb = state.side_bb(side);
    while bb != 0 {
        let i = bb.trailing_zeros() as usize;
        bb &= bb - 1;
        let u = cell_unit(state.cells[i]).0 as usize;
        total += if u == 0 {
            necro_cost
        } else {
            u32::from(stats[u].cost)
        };
    }
    let reinf = &state.reinforcements[side as usize];
    for slot in 0..NUM_BUYABLE {
        let n = reinf[slot];
        if n != 0 {
            total += u32::from(n) * u32::from(stats[slot + 1].cost);
        }
    }
    total
}

/// Who wins a game that hits [`MAX_TURNS`]: **higher net worth wins**, exact ties
/// draw.
///
/// Deliberately the single place this rule lives, because it is load-bearing.
/// Most games hit the cap (the greedy heuristic finishes around turn 33), so this
/// is the de-facto objective rather than a tiebreak.
///
/// It scored **raw gold** until 2026-08-26, and self-play found the hole exactly
/// as predicted: gold is *spent* on units, so hoarding beat developing. Three
/// generations of the watchdog, monotonic throughout — mean gold 7.7 -> 18.5 ->
/// 25.1, units on board 16.9 -> 14.1 -> 12.4, and corr(gold, units) +0.47 ->
/// -0.11 -> -0.23. The degenerate line is concrete: with both sides passing,
/// income is [`BASE_INCOME`] a turn each, so after 20 turns apiece the first
/// player holds 60 and the second 63 from [`START_MONEY_SECOND`], and "pass
/// forever" simply wins for the second player.
///
/// Scoring [`net_worth`] removes the incentive at its root rather than penalising
/// the symptom: converting gold into units is value-neutral, so the only way to
/// gain is to take material the opponent does not take back.
/// Terminal "how well was this won" score, from `side`'s seat.
///
/// Two terms, both in the same units so they add without a weight:
///
/// * **Speed.** `10 * (MAX_TURNS - final_turn)`, signed by who won: 0 for a game
///   that goes the distance, 200 for a win on turn 10, 290 for a win on turn 1.
///   Games cannot exceed [`MAX_TURNS`], so this never needs clamping.
///
///   Anchored to the cap rather than a fixed number, so it keeps meaning
///   "points per turn saved against the worst case" if the horizon moves
///   again. It did: the cap was 20 through generation 279, and scores recorded
///   before that are on the old scale and not comparable.
/// * **Material.** The net-worth differential, the same quantity the eval
///   harness already reports as `A_margin`.
///
/// Signed and antisymmetric: `score(s, a) == -score(s, 1 - a)`. A draw scores 0
/// on both terms, since the cap only draws on an exact net-worth tie.
///
/// Note the two terms can disagree, deliberately. A necromancer kill on turn 12
/// while behind on material still scores well, because finishing early is what
/// the speed term is there to reward.
pub fn game_score(state: &MinionsState, side: u8) -> f32 {
    // `winner` is 1/2 for a decided game (side 0 / side 1), 3 a draw, 0 still
    // running. An unfinished position scores its material only, which is what
    // the aux head sees for every non-terminal example.
    let sign = match state.winner {
        1 | 2 => {
            if state.winner - 1 == side {
                1.0f32
            } else {
                -1.0f32
            }
        }
        _ => 0.0f32,
    };
    let speed = 10.0 * f32::from(state.turns_left());
    let material = net_worth(state, side) as f32 - net_worth(state, 1 - side) as f32;
    sign * speed + material
}

pub fn adjudicate(state: &MinionsState) -> u8 {
    match state.scores[0].cmp(&state.scores[1]) {
        Ordering::Greater => return 1,
        Ordering::Less => return 2,
        Ordering::Equal => {}
    }
    // The balance at the end of the final turn (the newest history entry),
    // since 2026-10-11 (user): the 6-turn mean it replaced depended on a
    // history the nets never see in their input.
    let total = i32::from(state.nw_hist[ADJ_WINDOW - 1]);
    match total.cmp(&0) {
        Ordering::Greater => 1, // first wins
        Ordering::Less => 2,    // second wins
        Ordering::Equal => 3,   // draw
    }
}

/// Opener's fresh-board win probability used by the affine [`match_equity`] wrapper.
const MATCH_EQUITY_OPENER_F: f64 = 0.5;
const MATCH_EQUITY_MAX_PTW: usize = 16;

fn fresh_match_table() -> &'static [[f64; MATCH_EQUITY_MAX_PTW + 1]; MATCH_EQUITY_MAX_PTW + 1] {
    static TABLE: OnceLock<[[f64; MATCH_EQUITY_MAX_PTW + 1]; MATCH_EQUITY_MAX_PTW + 1]> =
        OnceLock::new();
    TABLE.get_or_init(|| {
        let f = MATCH_EQUITY_OPENER_F;
        let mut t = [[0.0f64; MATCH_EQUITY_MAX_PTW + 1]; MATCH_EQUITY_MAX_PTW + 1];
        for y in 1..=MATCH_EQUITY_MAX_PTW {
            t[0][y] = 1.0;
        }
        for sum in 2..=(2 * MATCH_EQUITY_MAX_PTW) {
            let x_lo = sum.saturating_sub(MATCH_EQUITY_MAX_PTW).max(1);
            let x_hi = (sum - 1).min(MATCH_EQUITY_MAX_PTW);
            for x in x_lo..=x_hi {
                let y = sum - x;
                let a = t[x - 1][y];
                let b = 1.0 - t[y - 1][x];
                t[x][y] = f * a + (1.0 - f) * b;
            }
        }
        t
    })
}

/// Endpoints `(a, b)` of the affine [`match_equity`] map so that
/// `match_equity(scores, points_to_win, board_p) = b + (a - b) * board_p`.
#[inline]
fn match_equity_ab(scores: [u8; 2], points_to_win: u8) -> (f64, f64) {
    if points_to_win <= 1 {
        return (1.0, 0.0);
    }
    let x = points_to_win.saturating_sub(scores[0]);
    let y = points_to_win.saturating_sub(scores[1]);
    if x == 0 {
        return (1.0, 1.0);
    }
    if y == 0 {
        return (0.0, 0.0);
    }
    let tbl = fresh_match_table();
    let xc = usize::from(x).min(MATCH_EQUITY_MAX_PTW);
    let yc = usize::from(y).min(MATCH_EQUITY_MAX_PTW);
    let a = if xc == 1 { 1.0 } else { tbl[xc - 1][yc] };
    let b = if yc == 1 { 0.0 } else { 1.0 - tbl[yc - 1][xc] };
    (a, b)
}

/// Map a single-board win probability `board_p` (in the mover's POV) to match-win equity
/// for `scores = [mover_score, opp_score]` and `points_to_win`.
///
/// Exact bit-for-bit identity (`board_p`) when `points_to_win <= 1`.
#[inline]
pub fn match_equity(scores: [u8; 2], points_to_win: u8, board_p: f64) -> f64 {
    if points_to_win <= 1 {
        return board_p;
    }
    let (a, b) = match_equity_ab(scores, points_to_win);
    if a == b {
        return a;
    }
    b + (a - b) * board_p
}

/// Local derivative `d(match_equity) / d(board_p) = a - b` (clamped below at `0.1`
/// for terminal/extreme safety). Exact `1.0` when `points_to_win <= 1`.
#[inline]
pub fn match_equity_slope(scores: [u8; 2], points_to_win: u8) -> f64 {
    let (a, b) = match_equity_ab(scores, points_to_win);
    (a - b).max(0.1)
}

/// Match equity of an even (`board_p = 0.5`) single board at `scores = [mover_score, opp_score]`.
/// Exact `0.5` when `points_to_win <= 1`.
#[inline]
pub fn match_equity_even(scores: [u8; 2], points_to_win: u8) -> f64 {
    match_equity(scores, points_to_win, 0.5)
}

/// Convenience wrapper for [`match_equity`] taking a [`MinionsState`] (canonical or real)
/// and a mover-POV single-board probability `board_p`.
#[inline]
pub fn match_equity_state(state: &MinionsState, board_p: f32) -> f32 {
    if state.points_to_win <= 1 {
        return board_p;
    }
    let scores = if state.side == 0 {
        state.scores
    } else {
        [state.scores[1], state.scores[0]]
    };
    match_equity(scores, state.points_to_win, f64::from(board_p)) as f32
}

// ── Phases ────────────────────────────────────────────────────────────────────

pub const PHASE_ATTACK: u8 = 0;
pub const PHASE_SPAWN: u8 = 1;

// ── Cell / piece-state packing ────────────────────────────────────────────────
//
// cells[i]: 0 = empty, 1..=26 = side 0 (1 + unit), 27..=52 = side 1 (27 + unit).
// pstate[i]: bit0 moved, bit1 attacked, bit2 exhausted,
//            bits3..7 = damage taken (0..=31) on enemy cells (`side != state.side`),
//                     = attack_spent (0..=31) on active-side multi-attackers (`side == state.side`).

pub const MOVED: u8 = 1 << 0;
pub const ATTACKED: u8 = 1 << 1;
pub const EXHAUSTED: u8 = 1 << 2;
const DAMAGE_SHIFT: u8 = 3;
const DAMAGE_MASK: u8 = 0b1_1111 << DAMAGE_SHIFT;

#[inline]
pub fn encode_cell(side: u8, unit: Unit) -> u8 {
    1 + unit.0 + NUM_UNITS as u8 * side
}

#[inline]
pub fn cell_side(c: u8) -> u8 {
    u8::from(c > NUM_UNITS as u8)
}

#[inline]
pub fn cell_unit(c: u8) -> Unit {
    debug_assert!(c > 0 && (c as usize) <= 2 * NUM_UNITS);
    Unit(if c > NUM_UNITS as u8 {
        c - (NUM_UNITS as u8 + 1)
    } else {
        c - 1
    })
}

/// Bit `i` set where `lo <= cells[i] <= hi`. Three SSE2 compares on x86_64
/// (the exact search's move generation calls this per node), a scalar loop
/// elsewhere.
#[inline]
pub(crate) fn byte_mask(cells: &[u8; NUM_CELLS], lo: u8, hi: u8) -> u128 {
    // u128 since 2026-11-10 (board10: 100 cells)
    const _: () = assert!(NUM_CELLS <= 128);
    let mut m = 0u128;
    #[cfg(target_arch = "x86_64")]
    let full = {
        let full = NUM_CELLS / 16 * 16;
        // SAFETY: SSE2 is part of the x86_64 baseline, and every load reads
        // 16 bytes inside `cells` (`k + 16 <= full <= NUM_CELLS`).
        unsafe {
            let (vlo, span) = (_mm_set1_epi8(lo as i8), _mm_set1_epi8((hi - lo) as i8));
            let mut k = 0;
            while k < full {
                let v = _mm_sub_epi8(
                    _mm_loadu_si128(cells.as_ptr().add(k) as *const __m128i),
                    vlo,
                );
                // Unsigned v <= span: min(v, span) == v.
                let inside = _mm_cmpeq_epi8(_mm_min_epu8(v, span), v);
                m |= u128::from(_mm_movemask_epi8(inside) as u16) << k;
                k += 16;
            }
            // (2026-11-15) the tail by one overlapping load ending at the last cell (its bits below `full` are the
            // same cells again); the scalar loop below then has nothing left
            if full < NUM_CELLS && NUM_CELLS >= 16 {
                let v = _mm_sub_epi8(_mm_loadu_si128(cells.as_ptr().add(NUM_CELLS - 16) as *const __m128i), vlo);
                let inside = _mm_cmpeq_epi8(_mm_min_epu8(v, span), v);
                m |= u128::from(_mm_movemask_epi8(inside) as u16) << (NUM_CELLS - 16);
            }
        }
        if NUM_CELLS >= 16 {
            NUM_CELLS
        } else {
            full
        }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let full = 0;
    for (i, &c) in cells.iter().enumerate().skip(full) {
        m |= u128::from(c.wrapping_sub(lo) <= hi - lo) << i;
    }
    m
}

#[inline]
fn damage_of(p: u8) -> u8 {
    (p & DAMAGE_MASK) >> DAMAGE_SHIFT
}

#[inline]
fn with_damage(p: u8, d: u8) -> u8 {
    (p & !DAMAGE_MASK) | ((d & 0b1_1111) << DAMAGE_SHIFT)
}

// ── State ─────────────────────────────────────────────────────────────────────

#[derive(Debug, PartialEq, Eq)]
pub struct MinionsState {
    /// Occupancy, one byte per cell. See the packing note above.
    pub cells: [u8; NUM_CELLS],
    /// Per-piece turn state, parallel to `cells` (0 where empty).
    pub pstate: [u8; NUM_CELLS],
    /// Money per side, indexed by side (0 = first).
    pub money: [u16; 2],
    /// Reinforcements per side, indexed by [`Unit::reinforcement_slot`].
    pub reinforcements: [[u8; NUM_BUYABLE]; 2],
    /// 0 = first player to move, 1 = second.
    pub side: u8,
    /// [`PHASE_ATTACK`] or [`PHASE_SPAWN`].
    pub phase: u8,
    /// Turns completed. Turn 0 is the first player's opening turn, which has no
    /// spawn phase.
    pub turn: u16,
    /// Net-worth difference (first minus second) at the end of each of the last
    /// [`ADJ_WINDOW`] turns, oldest first. Kept in the state because
    /// [`adjudicate`] needs history and `Game::outcome` is stateless.
    pub nw_hist: [i16; ADJ_WINDOW],
    /// Monotonic count of *actions*, not turns — this is `Game::ply`.
    pub ply: u32,
    /// 0 = in progress, 1 = first wins, 2 = second wins, 3 = draw.
    pub winner: u8,
    /// Graveyard hex bitboard (bit `i` set iff cell `i` is a graveyard).
    pub graveyards: Bb,
    /// Water hex bitboard (bit `i` set iff cell `i` is water; always 0 in Step 1).
    pub water: Bb,
    /// Adjudication turn cap (`0` = no turn cap / unlimited; `> 0` = adjudicate when
    /// `winner == 0 && turn >= turn_cap`; default [`MAX_TURNS`]).
    pub turn_cap: u16,
    /// Board points scored so far by each side (`[0, 0]` initially).
    pub scores: [u8; 2],
    /// Board points required to win the match (`>= 1`, default `1`).
    pub points_to_win: u8,
    /// True when the active side is the opener of a fresh board and cannot spawn this turn.
    pub spawn_locked: bool,
    /// True during Phase B of a mid-turn Necromancer-kill board reset (blocks `Resign` until `end_turn`).
    pub post_reset_same_turn: bool,
    /// Per-side buy availability bitmask (`bit u` set iff `side` may buy `Unit(u)`).
    /// Bit `0` (Necromancer) is always `0`; bit `1` (Zombie) is `1` in all standard rosters.
    pub avail: [u32; 2],
    /// Interned 26-unit roster table (`Copy`, 8 bytes, zero atomic refcount overhead).
    pub roster: RosterRef,
    /// Per-side Necromancer specs (`[side 0, side 1]`; defaults to `[NECRO_BASIC; 2]`).
    pub necros: [NecroSpec; 2],
    /// Opt-in flag enabling board-reset advanced Necromancer selection (`false` by default).
    pub adv_necro_sel: bool,
    /// Per-side 6-bit mask of advanced Necromancers already used in the current cycle (`0..6`).
    pub necros_used: [u8; 2],
    /// Per-side flag indicating that side must execute [`MinionsMove::PickNecro`] at the start of
    /// its first turn on a freshly reset board.
    pub necro_pick_pending: [bool; 2],
    /// Opt-in flag enabling Spell Era rules (`false` by default — zero overhead when off).
    pub spells_enabled: bool,
    /// Boxed hot/cold spell state (`None` when `!spells_enabled`).
    pub spells: Option<Box<SpellState>>,
}

const fn assert_field_copy<T: Copy>(_: &T) {}

// Compile-time exhaustive proof that every field of `SpellState` except `cold` is `Copy`,
// and every field of `MinionsState` except `spells` is `Copy` (guards the `copy_nonoverlapping`
// + `ptr_write` fast paths below against future struct edits).
const fn _assert_bitwise_clone_layout(s: &MinionsState, sp: &SpellState) {
    let MinionsState {
        cells,
        pstate,
        money,
        reinforcements,
        side,
        phase,
        turn,
        nw_hist,
        ply,
        winner,
        graveyards,
        water,
        turn_cap,
        scores,
        points_to_win,
        spawn_locked,
        post_reset_same_turn,
        avail,
        roster,
        necros,
        adv_necro_sel,
        necros_used,
        necro_pick_pending,
        spells_enabled,
        spells: _,
    } = s;
    assert_field_copy(cells);
    assert_field_copy(pstate);
    assert_field_copy(money);
    assert_field_copy(reinforcements);
    assert_field_copy(side);
    assert_field_copy(phase);
    assert_field_copy(turn);
    assert_field_copy(nw_hist);
    assert_field_copy(ply);
    assert_field_copy(winner);
    assert_field_copy(graveyards);
    assert_field_copy(water);
    assert_field_copy(turn_cap);
    assert_field_copy(scores);
    assert_field_copy(points_to_win);
    assert_field_copy(spawn_locked);
    assert_field_copy(post_reset_same_turn);
    assert_field_copy(avail);
    assert_field_copy(roster);
    assert_field_copy(necros);
    assert_field_copy(adv_necro_sel);
    assert_field_copy(necros_used);
    assert_field_copy(necro_pick_pending);
    assert_field_copy(spells_enabled);

    let SpellState {
        unit_durs,
        dmg_hi,
        mana,
        inf_mana,
        mana_drains,
        has_any_dur,
        turn_spawn_grant,
        spawn_grants,
        n_spawn_grants,
        next_grant_order,
        terrains,
        blockades,
        terrain_necro_just_picked,
        repeat_spell,
        crit_stacks,
        last_attack_target,
        force_backed,
        cold: _,
    } = sp;
    assert_field_copy(unit_durs);
    assert_field_copy(dmg_hi);
    assert_field_copy(mana);
    assert_field_copy(inf_mana);
    assert_field_copy(mana_drains);
    assert_field_copy(has_any_dur);
    assert_field_copy(turn_spawn_grant);
    assert_field_copy(spawn_grants);
    assert_field_copy(n_spawn_grants);
    assert_field_copy(next_grant_order);
    assert_field_copy(terrains);
    assert_field_copy(blockades);
    assert_field_copy(terrain_necro_just_picked);
    assert_field_copy(repeat_spell);
    assert_field_copy(crit_stacks);
    assert_field_copy(last_attack_target);
    assert_field_copy(force_backed);
}

#[inline]
fn copy_spell_state_in_place(dst: &mut SpellState, src: &SpellState) {
    let _ = _assert_bitwise_clone_layout;
    let new_cold = if Arc::ptr_eq(&dst.cold, &src.cold) {
        // SAFETY: `dst.cold` is immediately written back via `ptr_write` after the bitwise copy.
        unsafe { ptr_read(addr_of!(dst.cold)) }
    } else if let Some(dst_cold) = Arc::get_mut(&mut dst.cold) {
        *dst_cold = (*src.cold).clone();
        // SAFETY: `dst.cold` is immediately written back via `ptr_write` after the bitwise copy.
        unsafe { ptr_read(addr_of!(dst.cold)) }
    } else {
        let cloned = Arc::clone(&src.cold);
        // SAFETY: Read out old `Arc` to drop after overwriting `dst.cold` with `cloned`.
        let old = unsafe { ptr_read(addr_of!(dst.cold)) };
        unsafe {
            copy_nonoverlapping(src as *const SpellState, dst as *mut SpellState, 1);
            ptr_write(addr_of_mut!(dst.cold), cloned);
        }
        drop(old);
        return;
    };
    // SAFETY: `dst` and `src` are disjoint valid references (`&mut` vs `&`). Every field of
    // `SpellState` except `cold` is `Copy`, and `dst.cold` is immediately restored via `ptr_write`.
    unsafe {
        copy_nonoverlapping(src as *const SpellState, dst as *mut SpellState, 1);
        ptr_write(addr_of_mut!(dst.cold), new_cold);
    }
}

impl Clone for MinionsState {
    #[inline]
    fn clone(&self) -> Self {
        let cloned_spells = self.spells.as_deref().map(SpellState::clone_boxed);
        let mut out = MaybeUninit::<Self>::uninit();
        let dst = out.as_mut_ptr();
        // SAFETY: `self` and `dst` are valid, aligned, and non-overlapping. Every field of
        // `MinionsState` except `spells` is `Copy`; we copy all bytes once and overwrite `spells`
        // via `ptr_write` (without dropping raw copied bytes).
        unsafe {
            copy_nonoverlapping(self as *const Self, dst, 1);
            ptr_write(addr_of_mut!((*dst).spells), cloned_spells);
            out.assume_init()
        }
    }

    #[inline]
    fn clone_from(&mut self, source: &Self) {
        let new_spells = match (self.spells.take(), source.spells.as_deref()) {
            (Some(mut dst_box), Some(src)) => {
                copy_spell_state_in_place(&mut dst_box, src);
                Some(dst_box)
            }
            (None, Some(src)) => Some(src.clone_boxed()),
            (old_opt, None) => {
                drop(old_opt);
                None
            }
        };
        // SAFETY: `self` and `source` are disjoint valid references; `self.spells` is `None`
        // (all remaining fields are `Copy`), and `self.spells` is immediately overwritten via `ptr_write`.
        unsafe {
            copy_nonoverlapping(source as *const Self, self as *mut Self, 1);
            ptr_write(addr_of_mut!(self.spells), new_spells);
        }
    }
}

impl MinionsState {
    #[cold]
    #[inline(never)]
    fn apply_cycle_in_place(&mut self, mv: &MinionsMove) {
        let cyc = mv.cycle_cells();
        let n = cyc.len();
        debug_assert!(n <= MAX_CYCLE);
        let mut units = [(0u8, 0u8); MAX_CYCLE];
        for i in 0..n {
            let c = cyc[i] as usize;
            units[i] = (self.cells[c], self.pstate[c]);
        }
        let mut spell_snap = [(UnitDur::EMPTY, 0u16, 0u8, 0u8); MAX_CYCLE];
        if let Some(sp) = self.spells.as_deref() {
            for i in 0..n {
                let ci = cyc[i] as usize;
                spell_snap[i] = (
                    sp.unit_durs[ci],
                    sp.dmg_hi[ci],
                    sp.crit_stacks[ci],
                    sp.last_attack_target[ci],
                );
            }
        }
        for i in 0..n {
            let to = cyc[(i + 1) % n] as usize;
            self.cells[to] = units[i].0;
            self.pstate[to] = units[i].1 | MOVED;
        }
        if let Some(sp) = self.spells.as_deref_mut() {
            let old_tsg = sp.turn_spawn_grant;
            for i in 0..n {
                let from_c = cyc[i];
                let to_c = cyc[(i + 1) % n];
                let to = to_c as usize;
                sp.unit_durs[to] = spell_snap[i].0;
                sp.dmg_hi[to] = spell_snap[i].1;
                sp.crit_stacks[to] = spell_snap[i].2;
                sp.last_attack_target[to] = spell_snap[i].3;
                if (old_tsg & bit(from_c)) != 0 {
                    sp.turn_spawn_grant |= bit(to_c);
                } else {
                    sp.turn_spawn_grant &= !bit(to_c);
                }
            }
            let ng = (sp.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
            for g in &mut sp.spawn_grants[..ng] {
                for i in 0..n {
                    if g.cell == cyc[i] {
                        g.cell = cyc[(i + 1) % n];
                        break;
                    }
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn consume_spawn_grant_if_needed(&mut self, side_u8: u8, at: u8) {
        let adj = ADJ_BB[at as usize] & self.side_bb(side_u8);
        let covered_by_spawner = cells(adj).any(|u| {
            (self.pstate[u as usize] & EXHAUSTED == 0)
                && self.has_spawn_at(u, side_u8, cell_unit(self.cells[u as usize]))
        });
        if covered_by_spawner {
            return;
        }
        let best_idx = self.spells.as_deref().and_then(|sp| {
            let mut best: Option<(usize, u8)> = None;
            for (idx, g) in sp.spawn_grants_slice().iter().enumerate() {
                let gc = g.cell as usize;
                if gc < NUM_CELLS
                    && self.cells[gc] != 0
                    && cell_side(self.cells[gc]) == side_u8
                    && (self.pstate[gc] & EXHAUSTED == 0)
                {
                    let d = dist(g.cell, at);
                    if d >= 1
                        && d <= u32::from(g.reach)
                        && best.is_none_or(|(_, bo)| g.order > bo)
                    {
                        best = Some((idx, g.order));
                    }
                }
            }
            best.map(|(idx, _)| idx)
        });
        if let Some(idx) = best_idx {
            if let Some(sp) = self.spells.as_deref_mut() {
                sp.remove_spawn_grant_at(idx);
            }
        }
    }

    /// Apply `mv` directly to `self` in place without cloning `MinionsState` or `Box<SpellState>`.
    /// Bit-exact with [`Minions::apply`] by construction (`Minions::apply` delegates here).
    pub fn apply_in_place(&mut self, mv: &MinionsMove) {
        match *mv {
            MinionsMove::Move { from, to } => {
                self.move_cell_in_place(from, to);
            }
            MinionsMove::Attack { from, to } => Minions::resolve_attack(self, from, to, None),
            MinionsMove::AttackSplit { from, to, dmg } => {
                Minions::resolve_attack(self, from, to, Some(dmg));
            }
            MinionsMove::Buy(unit) => {
                let side = self.side as usize;
                self.money[side] -= u16::from(self.roster.non_necro_def(unit).cost);
                self.reinforcements[side][unit.reinforcement_slot().unwrap()] += 1;
            }
            MinionsMove::Spawn { unit, at } => {
                let side_u8 = self.side;
                let side = side_u8 as usize;
                // Consume newest (`max order`) single-use spawn grant iff any grant exists and no
                // ready adjacent friendly unit has native or `SpellId::Spawn`-granted `spawn`.
                if self.spells_enabled
                    && self.spells.as_deref().is_some_and(|sp| sp.n_spawn_grants != 0)
                {
                    self.consume_spawn_grant_if_needed(side_u8, at);
                }
                self.reinforcements[side][unit.reinforcement_slot().unwrap()] -= 1;
                self.cells[at as usize] = encode_cell(side_u8, unit);
                // Spawned units are exhausted for the rest of the turn.
                self.pstate[at as usize] = EXHAUSTED;
                self.clear_cell_spell_state(at);
            }
            MinionsMove::EndPhase => {
                // Spawn-locked opening turns have no spawn phase.
                if self.phase == PHASE_ATTACK && !self.spawn_locked {
                    self.phase = PHASE_SPAWN;
                } else {
                    Minions::end_turn(self);
                }
            }
            MinionsMove::Cycle { .. } => {
                self.apply_cycle_in_place(mv);
            }
            MinionsMove::Resign => Minions::resign_board(self),
            MinionsMove::Exile { at } => {
                self.exile_cell_in_place(at);
            }
            MinionsMove::PickNecro(slot) => {
                let s = self.side as usize;
                let mask = self.adv_necro_mask();
                debug_assert!(self.necro_pick_pending[s]);
                debug_assert!((slot as usize) < self.adv_necro_count());
                self.necros_used[s] &= mask;
                if self.necros_used[s] == mask {
                    self.necros_used[s] = 0;
                }
                debug_assert!((self.necros_used[s] & (1u8 << slot)) == 0);
                let spec = ADV_NECROS_FULL[slot as usize];
                self.necros[s] = spec;
                self.necros_used[s] |= 1u8 << slot;
                self.necro_pick_pending[s] = false;
                if spec.extra_zombies > 0 {
                    self.reinforcements[s][0] =
                        self.reinforcements[s][0].saturating_add(spec.extra_zombies);
                }
                if spec == NECRO_TERRAIN {
                    if let Some(sp) = self.spells.as_deref_mut() {
                        sp.terrain_necro_just_picked[s] = true;
                    }
                }
            }
            MinionsMove::CastSpell { spell, target } => {
                Minions::apply_cast_spell(self, spell, target);
            }
            MinionsMove::CastSpell2 {
                spell,
                target,
                target2,
            } => {
                Minions::apply_cast_spell2(self, spell, target, target2);
            }
            MinionsMove::SpawnTerrain {
                unit: _,
                terrain,
                dst,
            } => {
                let kind = TerrainKind::from_u8(terrain).expect("valid TerrainKind");
                if let Some(sp) = self.spells.as_deref_mut() {
                    sp.terrains[kind.index()] = dst;
                }
            }
            MinionsMove::CastSpell3 {
                spell,
                target,
                target2,
                arg,
            } => {
                Minions::apply_cast_spell3(self, spell, target, target2, arg);
            }
            MinionsMove::DiscardSpell { spell } => {
                Minions::apply_discard_spell(self, spell);
            }
            MinionsMove::PickSpell { idx } => {
                Minions::apply_pick_spell(self, idx);
            }
        }
        self.ply += 1;
    }
}

#[inline(always)]
fn mix_hash_lane(a: &mut u64, b: &mut u64, w: u64) {
    *a = (*a ^ w).wrapping_mul(0x87c37b91114253d5).rotate_left(31);
    *b = (*b ^ w.rotate_left(29))
        .wrapping_mul(0x4cf5ad432745937f)
        .rotate_left(27);
}

#[inline(always)]
fn fmix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51afd7ed558ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ceb9fe1a85ec53);
    k ^ (k >> 33)
}

#[inline]
fn mix_spell_counts_46(a: &mut u64, b: &mut u64, arr: &[u8; NUM_SPELLS]) {
    const _: () = assert!(NUM_SPELLS == 46);
    mix_hash_lane(
        a,
        b,
        u64::from_le_bytes([arr[0], arr[1], arr[2], arr[3], arr[4], arr[5], arr[6], arr[7]]),
    );
    mix_hash_lane(
        a,
        b,
        u64::from_le_bytes([arr[8], arr[9], arr[10], arr[11], arr[12], arr[13], arr[14], arr[15]]),
    );
    mix_hash_lane(
        a,
        b,
        u64::from_le_bytes([
            arr[16], arr[17], arr[18], arr[19], arr[20], arr[21], arr[22], arr[23],
        ]),
    );
    mix_hash_lane(
        a,
        b,
        u64::from_le_bytes([
            arr[24], arr[25], arr[26], arr[27], arr[28], arr[29], arr[30], arr[31],
        ]),
    );
    mix_hash_lane(
        a,
        b,
        u64::from_le_bytes([
            arr[32], arr[33], arr[34], arr[35], arr[36], arr[37], arr[38], arr[39],
        ]),
    );
    mix_hash_lane(
        a,
        b,
        u64::from_le_bytes([arr[40], arr[41], arr[42], arr[43], arr[44], arr[45], 0, 0]),
    );
}

#[inline]
fn unit_dur_raw_u64(d: &UnitDur) -> u64 {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `UnitDur` is `#[repr(C)]`, 8 bytes, no padding; unaligned little-endian read
        // produces the exact same `u64` as `u64::from_le_bytes(d.to_bytes())`.
        unsafe { (d as *const UnitDur as *const u64).read_unaligned() }
    }
    #[cfg(not(target_endian = "little"))]
    {
        u64::from_le_bytes(d.to_bytes())
    }
}

#[inline]
fn mix_unit_durs(a: &mut u64, b: &mut u64, unit_durs: &[UnitDur; NUM_CELLS]) {
    let mut i = 0usize;
    while i + 4 <= NUM_CELLS {
        let w0 = unit_dur_raw_u64(&unit_durs[i]);
        let w1 = unit_dur_raw_u64(&unit_durs[i + 1]);
        let w2 = unit_dur_raw_u64(&unit_durs[i + 2]);
        let w3 = unit_dur_raw_u64(&unit_durs[i + 3]);
        if (w0 | w1 | w2 | w3) != 0 {
            if w0 != 0 {
                mix_hash_lane(a, b, w0 ^ ((i as u64).wrapping_mul(0x9e3779b9)));
            }
            if w1 != 0 {
                mix_hash_lane(a, b, w1 ^ (((i + 1) as u64).wrapping_mul(0x9e3779b9)));
            }
            if w2 != 0 {
                mix_hash_lane(a, b, w2 ^ (((i + 2) as u64).wrapping_mul(0x9e3779b9)));
            }
            if w3 != 0 {
                mix_hash_lane(a, b, w3 ^ (((i + 3) as u64).wrapping_mul(0x9e3779b9)));
            }
        }
        i += 4;
    }
    while i < NUM_CELLS {
        let w = unit_dur_raw_u64(&unit_durs[i]);
        if w != 0 {
            mix_hash_lane(a, b, w ^ ((i as u64).wrapping_mul(0x9e3779b9)));
        }
        i += 1;
    }
}

#[inline]
fn mix_crit_stacks(a: &mut u64, b: &mut u64, crit_stacks: &[u8; NUM_CELLS]) {
    let mut i = 0usize;
    while i + 8 <= NUM_CELLS {
        let chunk = u64::from_le_bytes([
            crit_stacks[i],
            crit_stacks[i + 1],
            crit_stacks[i + 2],
            crit_stacks[i + 3],
            crit_stacks[i + 4],
            crit_stacks[i + 5],
            crit_stacks[i + 6],
            crit_stacks[i + 7],
        ]);
        if chunk != 0 {
            for k in 0..8usize {
                let cs = crit_stacks[i + k];
                if cs != 0 {
                    mix_hash_lane(
                        a,
                        b,
                        u64::from(cs) | (((i + k) as u64) << 8) | (0x4352_4954_u64 << 32),
                    );
                }
            }
        }
        i += 8;
    }
    while i < NUM_CELLS {
        let cs = crit_stacks[i];
        if cs != 0 {
            mix_hash_lane(
                a,
                b,
                u64::from(cs) | ((i as u64) << 8) | (0x4352_4954_u64 << 32),
            );
        }
        i += 1;
    }
}

#[inline]
fn mix_last_attack_target(a: &mut u64, b: &mut u64, last_attack_target: &[u8; NUM_CELLS]) {
    let mut i = 0usize;
    while i + 8 <= NUM_CELLS {
        let chunk = u64::from_le_bytes([
            last_attack_target[i],
            last_attack_target[i + 1],
            last_attack_target[i + 2],
            last_attack_target[i + 3],
            last_attack_target[i + 4],
            last_attack_target[i + 5],
            last_attack_target[i + 6],
            last_attack_target[i + 7],
        ]);
        if chunk != u64::MAX {
            for k in 0..8usize {
                let lat = last_attack_target[i + k];
                if lat != NO_CELL {
                    mix_hash_lane(
                        a,
                        b,
                        u64::from(lat) | (((i + k) as u64) << 8) | (0x4C41_5447_u64 << 32),
                    );
                }
            }
        }
        i += 8;
    }
    while i < NUM_CELLS {
        let lat = last_attack_target[i];
        if lat != NO_CELL {
            mix_hash_lane(
                a,
                b,
                u64::from(lat) | ((i as u64) << 8) | (0x4C41_5447_u64 << 32),
            );
        }
        i += 1;
    }
}

#[inline]
fn mix_dmg_hi(a: &mut u64, b: &mut u64, dmg_hi: &[u16; NUM_CELLS]) {
    let mut i = 0usize;
    while i + 4 <= NUM_CELLS {
        // SAFETY: `i + 4 <= NUM_CELLS` so 4 `u16`s = 8 bytes lie inside `dmg_hi`.
        let word = unsafe { (dmg_hi.as_ptr().add(i) as *const u64).read_unaligned() };
        if word != 0 {
            let d0 = dmg_hi[i];
            let d1 = dmg_hi[i + 1];
            let d2 = dmg_hi[i + 2];
            let d3 = dmg_hi[i + 3];
            if d0 != 0 {
                mix_hash_lane(a, b, (u64::from(d0) << 16) | (i as u64) | (1u64 << 48));
            }
            if d1 != 0 {
                mix_hash_lane(a, b, (u64::from(d1) << 16) | ((i + 1) as u64) | (1u64 << 48));
            }
            if d2 != 0 {
                mix_hash_lane(a, b, (u64::from(d2) << 16) | ((i + 2) as u64) | (1u64 << 48));
            }
            if d3 != 0 {
                mix_hash_lane(a, b, (u64::from(d3) << 16) | ((i + 3) as u64) | (1u64 << 48));
            }
        }
        i += 4;
    }
    while i < NUM_CELLS {
        let d = dmg_hi[i];
        if d != 0 {
            mix_hash_lane(a, b, (u64::from(d) << 16) | (i as u64) | (1u64 << 48));
        }
        i += 1;
    }
}

#[inline]
fn sweep_last_attack_target(arr: &mut [u8; NUM_CELLS], cell: u8) {
    #[cfg(target_arch = "x86_64")]
    {
        let full = NUM_CELLS / 16 * 16;
        // SAFETY: SSE2 is baseline on x86_64; every load reads 16 bytes inside `arr`.
        unsafe {
            let vcell = _mm_set1_epi8(cell as i8);
            let mut any = _mm_set1_epi8(0);
            let mut k = 0;
            while k < full {
                let v = _mm_loadu_si128(arr.as_ptr().add(k) as *const __m128i);
                any = _mm_or_si128(any, _mm_cmpeq_epi8(v, vcell));
                k += 16;
            }
            if full < NUM_CELLS && NUM_CELLS >= 16 {
                let v = _mm_loadu_si128(arr.as_ptr().add(NUM_CELLS - 16) as *const __m128i);
                any = _mm_or_si128(any, _mm_cmpeq_epi8(v, vcell));
            }
            if _mm_movemask_epi8(any) == 0 {
                return;
            }
        }
    }
    for x in arr.iter_mut() {
        if *x == cell {
            *x = NO_CELL;
        }
    }
}

#[inline(never)]
fn necro_stats_lookup(necro: &NecroSpec) -> UnitStats {
    necro.to_unit_stats()
}

#[inline(never)]
#[cold]
fn empty_cell_panic_cold(caller: &str) -> ! {
    panic!("{caller} called on empty cell")
}

#[inline(never)]
#[cold]
fn apply_unit_dur_cold(dur: UnitDur, st: UnitStats) -> UnitStats {
    dur.apply_to(st)
}

#[inline(never)]
#[cold]
fn check_enemy_neighbors_sticky_cold(sp: &SpellState, nbs: [u8; 6], mut mask: u8) -> bool {
    while mask != 0 {
        let k = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let c = nbs[k] as usize;
        if sp.unit_durs[c].has_sticky() {
            return true;
        }
    }
    false
}

#[inline(never)]
#[cold]
fn has_staying_sticky_cold(sp: &SpellState, mut adj: Bb) -> bool {
    while adj != 0 {
        let c = adj.trailing_zeros() as usize;
        adj &= adj - 1;
        let dur = sp.unit_durs[c];
        if dur.has_sticky() && !dur.has_undying() {
            return true;
        }
    }
    false
}

#[inline(never)]
#[cold]
fn remaining_attack_capacity_with_dur_cold(
    dur: UnitDur,
    p: u8,
    mut lumbering: bool,
    flurry: bool,
    mut attack: Attack,
) -> u8 {
    if (dur.flags & DUR_LUMBERING) != 0 {
        lumbering = true;
    }
    if lumbering && (p & MOVED) != 0 {
        return 0;
    }
    attack = match attack {
        Attack::Damage(_) if (dur.flags & DUR_ATK_MOD) != 0 => {
            Attack::Damage(dur.atk_val.clamp(0, i16::from(u8::MAX)) as u8)
        }
        Attack::Unsummon(_) if (dur.flags & DUR_FROZEN_SYM) != 0 => Attack::Damage(0),
        other => other,
    };
    match attack {
        Attack::Damage(0) => 0,
        Attack::Damage(d) if flurry => d.saturating_sub(damage_of(p)),
        Attack::Damage(_) => u8::from(p & ATTACKED == 0),
        Attack::Unsummon(k) if k > 1 => k.saturating_sub(damage_of(p)),
        Attack::Unsummon(_) => u8::from(p & ATTACKED == 0),
    }
}

impl MinionsState {
    /// Look up full [`UnitStats`] for `u` belonging to `side` (`0` or `1`).
    #[inline]
    pub fn stats_for(&self, side: u8, u: Unit) -> UnitStats {
        if u == Unit::NECROMANCER {
            necro_stats_lookup(&self.necros[side as usize])
        } else {
            self.roster.non_necro_stats(u)
        }
    }

    /// Fast `(speed, flying)` lookup for movement checks when no terrains are active
    /// (bit-exact with `effective_stats_at(cell)`, avoiding 40B `UnitStats` construction).
    #[inline]
    fn effective_speed_flying_at(&self, cell: u8, side: u8, unit: Unit) -> (u8, bool) {
        let def = self.unit_def_for(side, unit);
        let mut speed = def.speed;
        let mut flying = def.is_flying();
        if self.spells_enabled {
            if let Some(sp) = self.spells.as_deref() {
                if sp.has_any_dur {
                    let flags = sp.unit_durs[cell as usize].flags;
                    if (flags & DUR_SHACKLE) != 0 {
                        speed = speed.min(1);
                    }
                    if (flags & DUR_WING_CLIP) != 0 {
                        flying = false;
                    }
                    if !def.is_necro()
                        && speed != 0
                        && self.has_adjacent_enemy_sticky_for_occupant(sp, cell, side)
                    {
                        speed = 0;
                    }
                }
            }
        }
        (speed, flying)
    }

    /// Fast effective `spawn` lookup (no 40B `UnitStats` construction and no sticky-aura scan).
    #[inline]
    fn has_spawn_at(&self, cell: u8, side: u8, unit: Unit) -> bool {
        if self.unit_def_for(side, unit).is_spawn() {
            return true;
        }
        self.spells_enabled
            && self
                .spells
                .as_deref()
                .is_some_and(|sp| has(sp.turn_spawn_grant, cell))
    }

    /// Look up compact 8-byte [`UnitDef`] for `u` belonging to `side` (`0` or `1`).
    #[inline]
    pub fn unit_def_for(&self, side: u8, u: Unit) -> UnitDef {
        if u == Unit::NECROMANCER {
            self.necros[side as usize].def
        } else {
            self.roster.non_necro_def(u)
        }
    }

    /// Look up `(side, unit, stats)` for the piece occupying `at`, if any.
    #[inline]
    pub fn piece_stats(&self, at: u8) -> Option<(u8, Unit, UnitStats)> {
        let (side, unit) = self.piece_at(at)?;
        Some((side, unit, self.stats_for(side, unit)))
    }

    /// Read the active [`UnitDur`] at `cell` (returns `UnitDur::EMPTY` when spells are disabled
    /// or `cell` is out of bounds).
    #[inline]
    pub fn unit_dur_at(&self, cell: u8) -> UnitDur {
        if !self.spells_enabled || (cell as usize) >= NUM_CELLS {
            return UnitDur::EMPTY;
        }
        self.spells
            .as_deref()
            .map_or(UnitDur::EMPTY, |sp| sp.unit_durs[cell as usize])
    }

    /// Fast branchless-neighbor enemy sticky check when `cell` is known to hold a `side` unit
    /// or be empty, so rim padding with `cell` itself can never match an enemy (`1 - side`).
    #[inline]
    fn has_adjacent_enemy_sticky_for_occupant(&self, sp: &SpellState, cell: u8, side: u8) -> bool {
        let nbs = NEIGHBORS_SELF_PADDED[cell as usize];
        let lo = if side == 0 {
            NUM_UNITS as u8 + 1
        } else {
            1
        };
        let cells = &self.cells;
        // SAFETY: `NEIGHBORS_SELF_PADDED` entries are compile-time asserted `< NUM_CELLS`.
        let m = unsafe {
            u8::from(cells.get_unchecked(nbs[0] as usize).wrapping_sub(lo) < NUM_UNITS as u8)
                | (u8::from(cells.get_unchecked(nbs[1] as usize).wrapping_sub(lo) < NUM_UNITS as u8)
                    << 1)
                | (u8::from(cells.get_unchecked(nbs[2] as usize).wrapping_sub(lo) < NUM_UNITS as u8)
                    << 2)
                | (u8::from(cells.get_unchecked(nbs[3] as usize).wrapping_sub(lo) < NUM_UNITS as u8)
                    << 3)
                | (u8::from(cells.get_unchecked(nbs[4] as usize).wrapping_sub(lo) < NUM_UNITS as u8)
                    << 4)
                | (u8::from(cells.get_unchecked(nbs[5] as usize).wrapping_sub(lo) < NUM_UNITS as u8)
                    << 5)
        };
        if m == 0 {
            return false;
        }
        check_enemy_neighbors_sticky_cold(sp, nbs, m)
    }

    #[inline]
    fn has_adjacent_enemy_sticky_with(&self, sp: &SpellState, cell: u8, side: u8) -> bool {
        let lo = if side == 0 {
            NUM_UNITS as u8 + 1
        } else {
            1
        };
        if self.cells[cell as usize].wrapping_sub(lo) >= NUM_UNITS as u8 {
            return self.has_adjacent_enemy_sticky_for_occupant(sp, cell, side);
        }
        for &c in &NEIGHBORS[cell as usize] {
            if c != NO_CELL {
                let raw = self.cells[c as usize];
                if raw.wrapping_sub(lo) < NUM_UNITS as u8
                    && sp.unit_durs[c as usize].has_sticky()
                {
                    return true;
                }
            }
        }
        false
    }

    /// True if any enemy (`1 - side`) unit adjacent to `cell` carries an active `Sticky` banner
    /// (`game.py:814-820`). O(1) zero-branch fast path when `!has_any_dur`.
    #[inline]
    pub fn has_adjacent_enemy_sticky(&self, cell: u8, side: u8) -> bool {
        if !self.spells_enabled || (cell as usize) >= NUM_CELLS {
            return false;
        }
        let Some(sp) = self.spells.as_deref() else {
            return false;
        };
        if !sp.has_any_dur {
            return false;
        }
        self.has_adjacent_enemy_sticky_with(sp, cell, side)
    }

    /// True if an attacker at `from` is permitted by `Taunt` (`game.py:8651-8661`) to attack `to`:
    /// Necromancers are exempt; for attacking minions, if any adjacent enemy has `Taunt`,
    /// `to` must be one of those adjacent taunters. O(1) fast path when `!has_any_dur`.
    #[inline]
    pub fn taunt_allows(&self, from: u8, to: u8) -> bool {
        if !self.spells_enabled || (from as usize) >= NUM_CELLS || (to as usize) >= NUM_CELLS {
            return true;
        }
        let Some(sp) = self.spells.as_deref() else {
            return true;
        };
        if !sp.has_any_dur {
            return true;
        }
        let Some((att_side, att_unit)) = self.piece_at(from) else {
            return true;
        };
        if self.unit_def_for(att_side, att_unit).is_necro() {
            return true;
        }
        let lo = if att_side == 0 {
            NUM_UNITS as u8 + 1
        } else {
            1
        };
        let mut taunters: Bb = 0;
        for &c in &NEIGHBORS[from as usize] {
            if c != NO_CELL {
                let raw = self.cells[c as usize];
                if raw.wrapping_sub(lo) < NUM_UNITS as u8
                    && sp.unit_durs[c as usize].has_taunt()
                {
                    taunters |= bit(c);
                }
            }
        }
        taunters == 0 || has(taunters, to)
    }

    /// True if enemy cell `cell` is currently protected from attacks (normal `Attack`,
    /// `AttackSplit`, and Cat 1c additional attacks) by `ForceBack` until EOT (`game.py:7715, 8713`).
    #[inline]
    pub fn is_force_backed(&self, cell: u8) -> bool {
        self.spells_enabled
            && (cell as usize) < NUM_CELLS
            && self
                .spells
                .as_deref()
                .is_some_and(|sp| has(sp.force_backed, cell))
    }

    /// True if any opponent (`1 - self.side`) piece on the board carries any active Wave-5
    /// defender trigger/aura banner (`Taunt`, `Sticky`, `Absorb`, `Undying`, `SoulCatcher`).
    #[inline]
    pub fn has_any_enemy_w5_trigger(&self) -> bool {
        if !self.spells_enabled {
            return false;
        }
        let Some(sp) = self.spells.as_deref() else {
            return false;
        };
        if !sp.has_any_dur {
            return false;
        }
        for c in cells(self.side_bb(1 - self.side)) {
            if sp.unit_durs[c as usize].has_friendly_w5_banners() {
                return true;
            }
        }
        false
    }

    /// Exact Wave-5 predicate (`#1620 M3.1`) for whether enemy cell `cell` can legally be
    /// assigned `TARGET_UNSUMMON` (including `Persistent + SoulCatcher` via lethal damage, and
    /// `Undying + Persistent-dur` on a non-base-persistent minion via Life-1 kill + Life-2 `*`).
    #[inline]
    pub fn can_enemy_have_unsummon_fate(&self, cell: u8) -> bool {
        let Some((sd, u)) = self.piece_at(cell) else {
            return false;
        };
        let base_st = self.stats_for(sd, u);
        if base_st.necromancer {
            return false;
        }
        if !self.effective_persistent_at(cell) {
            return true;
        }
        let dur = self.unit_dur_at(cell);
        dur.soul_catcher_count() > 0 || (dur.has_undying() && !base_st.persistent)
    }

    /// Effective on-board [`UnitStats`] for the piece occupying `cell`, applying active EOT
    /// durations and turn-local `Spawn` grants WITHOUT enemy `Sticky` aura (used by combat
    /// solvers to know a sticky-pinned unit's reach once the adjacent sticky enemy is removed).
    #[inline]
    pub fn unsticky_stats_at(&self, cell: u8) -> UnitStats {
        let raw = self.cells[cell as usize];
        if raw == 0 {
            empty_cell_panic_cold("unsticky_stats_at");
        }
        let side = cell_side(raw);
        let unit = cell_unit(raw);
        let mut st = self.stats_for(side, unit);
        if self.spells_enabled {
            if let Some(sp) = self.spells.as_deref() {
                if sp.has_any_dur {
                    let dur = sp.unit_durs[cell as usize];
                    if !dur.is_empty() {
                        st = apply_unit_dur_cold(dur, st);
                    }
                }
                if sp.turn_spawn_grant != 0 && has(sp.turn_spawn_grant, cell) {
                    st.spawn = true;
                }
            }
        }
        st
    }

    /// Post-`Stage::Fates` movement stats for active-side piece `cell` given the bitboard of
    /// `staying_enemies` (`#1620 M3.3`): un-stickies `cell` unless an adjacent staying enemy
    /// has `Sticky` without strippable `Undying`.
    #[inline]
    pub fn post_fates_move_stats_at(&self, cell: u8, staying_enemies: Bb) -> UnitStats {
        let raw = self.cells[cell as usize];
        if raw == 0 {
            empty_cell_panic_cold("post_fates_move_stats_at");
        }
        let side = cell_side(raw);
        let unit = cell_unit(raw);
        let mut st = self.stats_for(side, unit);
        if self.spells_enabled {
            if let Some(sp) = self.spells.as_deref() {
                if sp.has_any_dur {
                    let dur = sp.unit_durs[cell as usize];
                    if !dur.is_empty() {
                        st = apply_unit_dur_cold(dur, st);
                    }
                    if !st.necromancer && st.speed != 0 {
                        let adj = ADJ_BB[cell as usize] & staying_enemies;
                        if adj != 0 && has_staying_sticky_cold(sp, adj) {
                            st.speed = 0;
                        }
                    }
                }
                if sp.turn_spawn_grant != 0 && has(sp.turn_spawn_grant, cell) {
                    st.spawn = true;
                }
            }
        }
        st
    }

    /// Look up effective on-board [`UnitStats`] for the piece occupying `cell`,
    /// applying active EOT durations, turn-local `Spawn` grants, and live enemy `Sticky` aura
    /// (`game.py:814-820`) when `spells_enabled == true` (zero-overhead fast-path when disabled).
    #[inline]
    pub fn effective_stats_at(&self, cell: u8) -> UnitStats {
        let raw = self.cells[cell as usize];
        if raw == 0 {
            empty_cell_panic_cold("effective_stats_at");
        }
        let side = cell_side(raw);
        let unit = cell_unit(raw);
        let mut st = self.stats_for(side, unit);
        if self.spells_enabled {
            if let Some(sp) = self.spells.as_deref() {
                if sp.has_any_dur {
                    let dur = sp.unit_durs[cell as usize];
                    if !dur.is_empty() {
                        st = apply_unit_dur_cold(dur, st);
                    }
                    if !st.necromancer
                        && st.speed != 0
                        && self.has_adjacent_enemy_sticky_for_occupant(sp, cell, side)
                    {
                        st.speed = 0;
                    }
                }
                if sp.turn_spawn_grant != 0 && has(sp.turn_spawn_grant, cell) {
                    st.spawn = true;
                }
            }
        }
        st
    }

    /// Fast effective `ward` lookup for the piece occupying `cell` (bit-exact with
    /// `self.effective_stats_at(cell).ward`, avoiding 40-byte `UnitStats` construction and
    /// adjacent-sticky scanning).
    #[inline]
    pub fn effective_ward_at(&self, cell: u8) -> u8 {
        let (side, unit) = self
            .piece_at(cell)
            .expect("effective_ward_at called on empty cell");
        let mut w = self.unit_def_for(side, unit).ward();
        if self.spells_enabled {
            if let Some(sp) = self.spells.as_deref() {
                if sp.has_any_dur {
                    w = w.saturating_add(sp.unit_durs[cell as usize].ward_bonus);
                }
            }
        }
        w
    }

    /// Fast effective `defense` lookup for the piece occupying `cell` (bit-exact with
    /// `self.effective_stats_at(cell).defense`).
    #[inline]
    pub fn effective_defense_at(&self, cell: u8) -> u16 {
        let (side, unit) = self
            .piece_at(cell)
            .expect("effective_defense_at called on empty cell");
        let base_def = u16::from(self.unit_def_for(side, unit).defense);
        if !self.spells_enabled {
            return base_def;
        }
        if let Some(sp) = self.spells.as_deref() {
            if sp.has_any_dur {
                let dur = sp.unit_durs[cell as usize];
                if !dur.is_empty() {
                    let shifted = u32::from(base_def)
                        .checked_shl(u32::from(dur.def_shift_val()))
                        .unwrap_or(u32::MAX);
                    return shifted
                        .saturating_add(u32::from(dur.def_add))
                        .clamp(1, u32::from(u16::MAX)) as u16;
                }
            }
        }
        base_def
    }

    /// Fast effective `persistent` lookup for the piece occupying `cell` (bit-exact with
    /// `self.effective_stats_at(cell).persistent`).
    #[inline]
    pub fn effective_persistent_at(&self, cell: u8) -> bool {
        let (side, unit) = self
            .piece_at(cell)
            .expect("effective_persistent_at called on empty cell");
        if self.unit_def_for(side, unit).is_persistent() {
            return true;
        }
        if self.spells_enabled {
            if let Some(sp) = self.spells.as_deref() {
                if sp.has_any_dur {
                    return (sp.unit_durs[cell as usize].flags & DUR_PERSISTENT) != 0;
                }
            }
        }
        false
    }

    /// Number of spell banners currently attached to the unit at `cell` (max 3 per `game.py:7876`).
    #[inline]
    pub fn banner_count_at(&self, cell: usize) -> u8 {
        if !self.spells_enabled || cell >= NUM_CELLS {
            return 0;
        }
        let Some(sp) = self.spells.as_deref() else {
            return 0;
        };
        let mut cnt = sp.unit_durs[cell].banner_count();
        for g in sp.spawn_grants_slice() {
            if g.cell as usize == cell {
                cnt = cnt.saturating_add(1);
            }
        }
        cnt
    }

    /// Look up `(side, unit, effective_stats)` for the piece occupying `cell`, if any.
    #[inline]
    pub fn effective_piece_stats(&self, cell: u8) -> Option<(u8, Unit, UnitStats)> {
        let (side, unit) = self.piece_at(cell)?;
        Some((side, unit, self.effective_stats_at(cell)))
    }

    /// True if `side` currently has infinite mana (from `NECRO_MANA` or active `mana_well`).
    #[inline]
    pub fn side_has_inf_mana(&self, side: u8) -> bool {
        let necro_inf = self.necros[side as usize].def.is_inf_mana();
        if side == self.side {
            necro_inf || self.spells.as_deref().is_some_and(|sp| sp.inf_mana)
        } else {
            necro_inf
        }
    }

    /// Return a copy of `self` with Spell Era enabled and initialized with Turn-0 start tempo.
    pub fn with_spells(mut self, active_mask: u64, offer_mode: bool, seed: u64) -> Self {
        self.spells_enabled = true;
        self.spells = Some(Box::new(SpellState::new(active_mask, offer_mode, seed)));
        let used = self.necros_used;
        self.with_necros_used(used)
    }

    /// Return a copy of `self` with Spell Era enabled and empty starting hands (for deterministic
    /// tests and `spell-diff` replay injection).
    pub fn with_spells_empty_hands(
        mut self,
        active_mask: u64,
        offer_mode: bool,
        seed: u64,
    ) -> Self {
        self.spells_enabled = true;
        self.spells = Some(Box::new(SpellState::empty_hands(
            active_mask,
            offer_mode,
            seed,
        )));
        let used = self.necros_used;
        self.with_necros_used(used)
    }

    /// Convenience builder enabling Wave 1 (`WAVE1_SPELL_MASK`, 1-of-2 offer mode).
    pub fn with_spells_wave1(self, seed: u64) -> Self {
        self.with_spells(WAVE1_SPELL_MASK, true, seed)
    }

    /// Convenience builder enabling Wave 2 (`WAVE2_SPELL_MASK`, 1-of-2 offer mode).
    pub fn with_spells_wave2(self, seed: u64) -> Self {
        self.with_spells(WAVE2_SPELL_MASK, true, seed)
    }

    /// Convenience builder enabling Wave 3 (`WAVE3_SPELL_MASK`, 26 spells / 68 cards, 1-of-2 offer mode).
    pub fn with_spells_wave3(self, seed: u64) -> Self {
        self.with_spells(WAVE3_SPELL_MASK, true, seed)
    }

    /// Convenience builder enabling Wave 4 (`WAVE4_SPELL_MASK`, 35 spells / 102 cards, 1-of-2 offer mode).
    pub fn with_spells_wave4(self, seed: u64) -> Self {
        self.with_spells(WAVE4_SPELL_MASK, true, seed)
    }

    /// Convenience builder enabling Wave 5 (`WAVE5_SPELL_MASK`, 41 spells / 114 cards, 1-of-2 offer mode).
    pub fn with_spells_wave5(self, seed: u64) -> Self {
        self.with_spells(WAVE5_SPELL_MASK, true, seed)
    }

    /// Convenience builder enabling Wave 6 (`WAVE6_SPELL_MASK == FULL_46_SPELL_MASK`, 46 spells / 132 cards, 1-of-2 offer mode).
    pub fn with_spells_wave6(self, seed: u64) -> Self {
        self.with_spells(WAVE6_SPELL_MASK, true, seed)
    }

    /// Convenience builder enabling all 46 taxonomy spells (`FULL_46_SPELL_MASK`, 46 spells / 132 cards, 1-of-2 offer mode).
    pub fn with_spells_full(self, seed: u64) -> Self {
        self.with_spells(FULL_46_SPELL_MASK, true, seed)
    }

    /// Convenience builder enabling Spell Era for `wave` (`0` = no-op, `1..=6` = `WAVE1..=WAVE6`,
    /// 1-of-2 offer mode).
    ///
    /// # Panics
    /// Panics if `wave > MAX_SPELLS_WAVE` (`6`).
    pub fn with_spells_wave(self, wave: u8, seed: u64) -> Self {
        let mask = spell_mask_for_wave(wave);
        if mask == 0 {
            self
        } else {
            self.with_spells(mask, true, seed)
        }
    }

    /// Locate `side`'s living Necromancer cell on the board, if present.
    #[inline]
    pub fn necro_cell(&self, side: u8) -> Option<u8> {
        let target = encode_cell(side, Unit::NECROMANCER);
        self.cells
            .iter()
            .position(|&c| c == target)
            .map(|i| i as u8)
    }

    /// True if Wave-3 Cat-2b terrains (`NECRO_TERRAIN`, 8 adv necros) are active on this state.
    #[inline]
    pub fn has_wave3_terrains(&self) -> bool {
        self.spells_enabled
            && self
                .spells
                .as_deref()
                .is_some_and(|sp| (sp.cold.active_mask & CAT2B_SPELL_MASK) != 0)
    }

    /// Active singleton terrain cells (`[NO_CELL; 4]` when `!spells_enabled`).
    #[inline]
    pub fn terrains(&self) -> [u8; NUM_TERRAINS] {
        if !self.spells_enabled {
            return [NO_CELL; NUM_TERRAINS];
        }
        self.spells
            .as_deref()
            .map_or([NO_CELL; NUM_TERRAINS], |sp| sp.terrains)
    }

    /// Singleton [`TerrainKind`] occupying `cell`, if any.
    #[inline]
    pub fn terrain_at(&self, cell: u8) -> Option<TerrainKind> {
        if !self.spells_enabled {
            return None;
        }
        self.spells.as_deref().and_then(|sp| sp.terrain_at(cell))
    }

    /// Bitboard of all currently placed singleton terrain hexes (`0` when `!spells_enabled`).
    #[inline]
    pub fn terrains_bb(&self) -> Bb {
        if !self.spells_enabled {
            return 0;
        }
        self.spells.as_deref().map_or(0, SpellState::terrains_bb)
    }

    /// Per-side active `Blockade` bitboards (`[0, 0]` when `!spells_enabled`).
    #[inline]
    pub fn blockades(&self) -> [Bb; 2] {
        if !self.spells_enabled {
            return [0; 2];
        }
        self.spells.as_deref().map_or([0; 2], |sp| sp.blockades)
    }

    /// Union of both sides' active `Blockade` bitboards (`0` when `!spells_enabled`).
    #[inline]
    pub fn all_blockades(&self) -> Bb {
        if !self.spells_enabled {
            return 0;
        }
        self.spells.as_deref().map_or(0, SpellState::all_blockades)
    }

    /// O(1) fast-path guard: `true` iff any persistent terrain or blockade is active on the board.
    #[inline]
    pub fn has_any_terrain_or_blockade(&self) -> bool {
        self.spells_enabled
            && self
                .spells
                .as_deref()
                .is_some_and(SpellState::has_any_terrain_or_blockade)
    }

    /// Exact `minions-python` `is_empty` (`game.py:6610-6617`): empty non-water, non-graveyard,
    /// non-terrain hex. Intentionally ignores `blockades` (E1: terrain may be placed onto a
    /// blockaded empty plain hex; `Blockade` additionally checks `!has(all_blockades(), cell)`).
    #[inline]
    pub fn is_empty_plain(&self, cell: u8) -> bool {
        let idx = cell as usize;
        idx < NUM_CELLS
            && self.cells[idx] == 0
            && !has(self.water | self.graveyards | self.terrains_bb(), cell)
    }

    /// Canonical bitboard of hexes a unit with stats `st` cannot enter (neither pass through
    /// nor land on): `all_blockades() | (!st.flying -> water) | impassable_terrains(st)`.
    /// O(1) zero-branch fast path when no terrain or blockade is active.
    #[inline]
    pub fn blocked_enter_bb_for_stats(&self, st: &UnitStats) -> Bb {
        let mut blocked = if st.flying { 0 } else { self.water };
        if !self.spells_enabled {
            return blocked;
        }
        let Some(sp) = self.spells.as_deref() else {
            return blocked;
        };
        blocked |= sp.all_blockades();
        if u32::from_ne_bytes(sp.terrains) != u32::MAX {
            for (i, &cell) in sp.terrains.iter().enumerate() {
                if (cell as usize) < NUM_CELLS && !TerrainKind::ALL[i].allows(st) {
                    blocked |= bit(cell);
                }
            }
        }
        blocked
    }

    /// Canonical passable-step bitboard for a unit with stats `st` given `enemies` bitboard:
    /// flying units pass through enemies, while BOTH flying and ground units are blocked by
    /// `all_blockades()` and terrains failing `allows(st)`.
    #[inline]
    pub fn passable_bb_for_stats(&self, st: &UnitStats, enemies: Bb) -> Bb {
        let blocked = self.blocked_enter_bb_for_stats(st);
        if st.flying {
            FULL & !blocked
        } else {
            FULL & !(enemies | blocked)
        }
    }

    /// Mover-observable-ONLY spell view (`None` when `!spells_enabled`).
    /// Structurally excludes `hands[opp]`, `passed[opp]`, `deck_counts`, and `deck_seed`.
    #[inline]
    pub fn observable_spell_view(&self) -> Option<ObservableSpellView> {
        if !self.spells_enabled {
            return None;
        }
        self.spells
            .as_deref()
            .map(|sp| ObservableSpellView::from_spell_state(sp, self.side))
    }

    /// Return a determinized clone for `self.side` using PIMC uniform-from-unseen sampling (`W4`).
    /// When `!spells_enabled`, returns `self.clone()`.
    pub fn determinize_for_mover(&self, seed: u64) -> Self {
        let mut out = self.clone();
        if out.spells_enabled {
            if let Some(sp) = out.spells.as_deref() {
                out.spells = Some(Box::new(determinize_for_mover(sp, out.side, seed)));
            }
        }
        out
    }

    /// Sample `k` independent paired-CRN PIMC worlds `w_0..w_{k-1} ~ μ(· | o)` in `self.side`'s
    /// frame (reading strictly from mover-observable state). Empty when `!spells_enabled || k <= 1`.
    pub fn sample_spell_worlds(&self, k: usize, seed: u64) -> Vec<Arc<SpellColdState>> {
        if !self.spells_enabled || k <= 1 {
            return Vec::new();
        }
        self.spells
            .as_deref()
            .map(|sp| sample_spell_worlds_for_mover(sp, self.side, k, seed))
            .unwrap_or_default()
    }

    /// Return a clone of `self` with its cold spell state replaced by `cold` (O(1) `Arc` clone).
    pub fn with_spell_cold(&self, cold: &Arc<SpellColdState>) -> Self {
        let mut out = self.clone();
        if let Some(sp) = out.spells.as_deref_mut() {
            sp.cold = Arc::clone(cold);
        }
        out
    }

    /// Look up [`UnitStats`] for a buyable (non-necromancer) unit.
    #[inline]
    pub fn buyable_stats(&self, u: Unit) -> UnitStats {
        self.roster.non_necro_stats(u)
    }

    /// Base per-turn gold income for `side` (`3` for Basic/Arcane, `2` for specialists).
    #[inline]
    pub fn base_income(&self, side: u8) -> u16 {
        u16::from(self.necros[side as usize].base_income)
    }

    /// Extra Zombies added to `side`'s reinforcements at each turn start (`0` normal, `1` for Zombie Necro).
    #[inline]
    pub fn extra_zombies(&self, side: u8) -> u8 {
        self.necros[side as usize].extra_zombies
    }

    /// Maximum attack range across the roster and both sides' Necromancers.
    #[inline]
    pub fn max_range(&self) -> u8 {
        self.roster
            .max_range
            .max(self.necros[0].def.range)
            .max(self.necros[1].def.range)
    }

    /// True if both sides use the canonical Basic Necromancer.
    #[inline]
    pub fn has_basic_necros(&self) -> bool {
        self.necros == [NECRO_BASIC; 2]
    }

    /// Selectable advanced Necromancer bitmask (`0x3F` spell-less, `0x7F` Wave 1/2, `0xFF` Wave 3+).
    #[inline]
    pub fn adv_necro_mask(&self) -> u8 {
        if self.has_wave3_terrains() {
            ALL_ADV_NECROS_WAVE3_MASK
        } else if self.spells_enabled {
            ALL_ADV_NECROS_WAVE1_MASK
        } else {
            ALL_ADV_NECROS_MASK
        }
    }

    /// Number of selectable advanced Necromancers (`6` spell-less, `7` Wave 1/2, `8` Wave 3+).
    #[inline]
    pub fn adv_necro_count(&self) -> usize {
        if self.has_wave3_terrains() {
            N_ADV_NECROS_FULL
        } else if self.spells_enabled {
            7
        } else {
            N_ADV_NECROS
        }
    }

    #[inline]
    fn necro_adv_slot(&self, spec: NecroSpec) -> Option<u8> {
        if self.spells_enabled {
            match spec.adv_slot_full() {
                Some(k) if (self.adv_necro_mask() & (1u8 << k)) != 0 => Some(k),
                _ => None,
            }
        } else {
            spec.adv_slot()
        }
    }

    /// Per-side bitmask of the currently active advanced Necromancer (`0` for `NECRO_BASIC`/custom).
    #[inline]
    pub fn active_necro_bits(&self) -> [u8; 2] {
        [
            self.necro_adv_slot(self.necros[0]).map_or(0, |k| 1u8 << k),
            self.necro_adv_slot(self.necros[1]).map_or(0, |k| 1u8 << k),
        ]
    }

    /// True if board-reset advanced Necromancer selection is disabled and no used/pending state is set.
    #[inline]
    pub fn has_default_necro_sel(&self) -> bool {
        !self.adv_necro_sel
            && self.necros_used == [0, 0]
            && self.necro_pick_pending == [false, false]
    }

    /// True if this state carries non-default `adv_necro_sel` / `necro_pick_pending` / `necros_used`
    /// state that cannot be losslessly represented in v4..v6 wire encoding.
    #[inline]
    pub fn needs_v7_encoding(&self) -> bool {
        self.adv_necro_sel
            || self.necro_pick_pending != [false, false]
            || self.necros_used != self.active_necro_bits()
    }

    /// Mask of advanced Necromancer slots selectable by `side` (auto-wraps full mask).
    #[inline]
    pub fn avail_adv_necros_mask(&self, side: u8) -> u8 {
        let mask = self.adv_necro_mask();
        let used = self.necros_used[side as usize] & mask;
        if used == mask {
            mask
        } else {
            (!used) & mask
        }
    }

    /// Lowest-index selectable advanced Necromancer slot for `side`.
    #[inline]
    pub fn first_avail_adv_necro(&self, side: u8) -> u8 {
        self.avail_adv_necros_mask(side).trailing_zeros() as u8
    }

    /// Whether `side` is allowed to buy `u` into reinforcements under `self.avail`.
    #[inline]
    pub fn can_buy(&self, side: u8, u: Unit) -> bool {
        u.0 > 0 && (u.0 as usize) < NUM_UNITS && (self.avail[side as usize] & (1u32 << u.0)) != 0
    }

    /// O(1) check whether this state uses the canonical classic-4 table, symmetric classic availability,
    /// canonical Basic Necromancers on both sides, default necro-selection state, and spells disabled.
    #[inline]
    pub fn is_canonical_classic(&self) -> bool {
        !self.spells_enabled
            && self.spells.is_none()
            && ptr_eq(self.roster, &CLASSIC_UNIT_TABLE)
            && self.avail == [CLASSIC_AVAIL, CLASSIC_AVAIL]
            && self.has_basic_necros()
            && self.has_default_necro_sel()
    }

    /// Whether this state can be losslessly represented in the legacy 273B v4 wire format.
    #[inline]
    fn can_encode_v4(&self) -> bool {
        if !self.is_canonical_classic() {
            return false;
        }
        if self.reinforcements[0][LEGACY_NUM_BUYABLE..]
            .iter()
            .any(|&n| n != 0)
            || self.reinforcements[1][LEGACY_NUM_BUYABLE..]
                .iter()
                .any(|&n| n != 0)
        {
            return false;
        }
        self.cells
            .iter()
            .all(|&c| c == 0 || (cell_unit(c).0 as usize) < LEGACY_NUM_UNITS)
    }

    /// Return a copy of `self` using an explicit `(roster, avail)` pair.
    #[inline]
    pub fn with_roster(mut self, roster: RosterRef, avail: [u32; 2]) -> Self {
        self.roster = roster;
        self.avail = avail;
        self
    }

    /// Return a copy of `self` using explicit per-side `[side 0, side 1]` Necromancer specs.
    ///
    /// Auto-marks any active advanced Necromancer in `necros_used` (preserving Invariant 2).
    /// On a fresh Turn-0 opening (`turn == 0 && ply == 0 && spawn_locked`), idempotently
    /// sets the opener's starting Zombie reinforcement count to `1 + extra_zombies(side)`
    /// and re-primes `nw_hist`.
    pub fn with_necros(mut self, necros: [NecroSpec; 2]) -> Self {
        self.necros = necros;
        for side in 0..2usize {
            if !self.necro_pick_pending[side] {
                if let Some(k) = self.necro_adv_slot(necros[side]) {
                    self.necros_used[side] |= 1u8 << k;
                }
            }
        }
        if self.turn == 0 && self.ply == 0 && self.spawn_locked {
            let side = self.side as usize;
            self.reinforcements[side][0] =
                START_REINFORCEMENTS[0].saturating_add(necros[side].extra_zombies);
            self.prime_nw_hist();
        }
        self
    }

    /// Return a copy of `self` with board-reset advanced Necromancer selection enabled/disabled.
    #[inline]
    pub fn with_adv_necro_sel(mut self, on: bool) -> Self {
        self.adv_necro_sel = on;
        self
    }

    /// Return a copy of `self` with explicit per-side `necros_used` masks, enforcing
    /// canonical wrap-around when pending and Invariant 2 (active advanced necro marked).
    pub fn with_necros_used(mut self, mut used: [u8; 2]) -> Self {
        let mask = self.adv_necro_mask();
        for side in 0..2usize {
            used[side] &= mask;
            if self.necro_pick_pending[side] {
                if used[side] == mask {
                    used[side] = 0;
                }
            } else if let Some(k) = self.necro_adv_slot(self.necros[side]) {
                used[side] |= 1u8 << k;
            }
        }
        self.necros_used = used;
        self
    }

    /// Return a copy of `self` with explicit `necro_pick_pending` flags, enforcing Invariant 3
    /// (`NECRO_BASIC` placeholder and canonical wrap-around while pending).
    pub fn with_necro_pick_pending(mut self, pending: [bool; 2]) -> Self {
        let mask = self.adv_necro_mask();
        self.necro_pick_pending = pending;
        for side in 0..2usize {
            self.necros_used[side] &= mask;
            if pending[side] {
                self.necros[side] = NECRO_BASIC;
                if self.necros_used[side] == mask {
                    self.necros_used[side] = 0;
                }
            } else if let Some(k) = self.necro_adv_slot(self.necros[side]) {
                self.necros_used[side] |= 1u8 << k;
            }
        }
        self
    }
    /// Remaining half-turns before adjudication (`MAX_TURNS` when `turn_cap == 0`).
    #[inline]
    pub fn turns_left(&self) -> u16 {
        if self.turn_cap == 0 {
            MAX_TURNS
        } else {
            self.turn_cap.saturating_sub(self.turn)
        }
    }

    /// Whether this state has reached its adjudication turn cap (`false` when `turn_cap == 0`).
    #[inline]
    pub fn at_turn_cap(&self) -> bool {
        self.turn_cap > 0 && self.turn >= self.turn_cap
    }

    /// Return a copy of `self` with an explicit `turn_cap` (`0` = no turn cap).
    #[inline]
    pub fn with_turn_cap(mut self, turn_cap: u16) -> Self {
        self.turn_cap = turn_cap;
        self
    }

    /// Return a copy of `self` with an explicit `points_to_win` (clamped to `>= 1`).
    #[inline]
    pub fn with_points_to_win(mut self, points_to_win: u8) -> Self {
        self.points_to_win = points_to_win.max(1);
        self
    }

    /// Reset the board to the fresh opening piece layout and starting reinforcements,
    /// preserving money, terrain, turn cap, scores, `points_to_win`, `roster`, `avail`, and `necros`.
    ///
    /// When `same_turn == true` (mid-turn Necromancer-kill reset into Phase B), `opener`'s
    /// new-board opening turn starts immediately, so `opener` receives `+extra_zombies(opener)`.
    /// When `same_turn == false` (GY-win or `Resign` reset inside `end_turn`/`resign_board`),
    /// the caller's turn-transition step grants `+extra_zombies(opener)` after `nw_hist` / `turn_cap`.
    pub fn reset_board(&mut self, opener: u8, same_turn: bool) {
        self.cells = [0; NUM_CELLS];
        for side in 0..2usize {
            self.cells[NECRO_START[side] as usize] = encode_cell(side as u8, Unit::NECROMANCER);
            for z in start_zombies(side) {
                self.cells[z as usize] = encode_cell(side as u8, Unit::ZOMBIE);
            }
        }
        self.pstate = [0; NUM_CELLS];
        if let Some(sp) = self.spells.as_deref_mut() {
            // Clear on-board durations, damage, turn-local grants, terrains, blockades, and
            // per-cell combat state (`crit_stacks`/`last_attack_target`); preserve hands, deck,
            // spent, passed, drains, and (when `same_turn == true`) active-turn
            // `mana`/`inf_mana`/`repeat_spell`/`offered` (`game.py:3161-3265` parity).
            sp.unit_durs = [UnitDur::EMPTY; NUM_CELLS];
            sp.dmg_hi = [0; NUM_CELLS];
            sp.has_any_dur = false;
            sp.clear_turn_local_grants();
            sp.clear_board_terrains_and_blockades();
            sp.clear_turn_local_combat(!same_turn);
        }
        self.reinforcements = [START_REINFORCEMENTS; 2];
        if self.adv_necro_sel {
            let mask = self.adv_necro_mask();
            for side in 0..2usize {
                if !self.necro_pick_pending[side] {
                    if let Some(k) = self.necro_adv_slot(self.necros[side]) {
                        self.necros_used[side] |= 1u8 << k;
                    }
                }
                self.necros_used[side] &= mask;
                if self.necros_used[side] == mask {
                    self.necros_used[side] = 0;
                }
                self.necros[side] = NECRO_BASIC;
                self.necro_pick_pending[side] = true;
            }
        }
        if same_turn && !self.necro_pick_pending[opener as usize] {
            let ez = self.extra_zombies(opener);
            if ez > 0 {
                self.reinforcements[opener as usize][0] =
                    self.reinforcements[opener as usize][0].saturating_add(ez);
            }
        }
        self.side = opener;
        self.phase = PHASE_ATTACK;
        self.spawn_locked = true;
        self.post_reset_same_turn = same_turn;
    }

    /// Virtual 30-scale turn counter (`0..=MAX_TURNS`) derived from `turns_left()`.
    /// Bit-exact with `self.turn` when `self.turn_cap == MAX_TURNS`.
    #[inline]
    pub fn virtual_turn(&self) -> u16 {
        MAX_TURNS.saturating_sub(self.turns_left().min(MAX_TURNS))
    }
    /// The position seen from the mover's side: rotated 180° and colour-swapped,
    /// so the side to move is always side 0 starting from the bottom-left.
    ///
    /// The two seats play the *same game* under this involution (see
    /// [`crate::map::rot`]), but with absolute cell indices the net had to learn
    /// both orientations separately — halving the value of every example and
    /// handing the value head a seat signal to shortcut on. Canonicalising here
    /// means one point of view for both seats.
    ///
    /// Cheap: the rotation is index reversal, so this is a reverse plus a colour
    /// flip. Self-inverse, which `canonical_round_trips` checks.
    /// [`Game::encode_state`]'s bytes, into a buffer padded to whole words
    /// (the padding stays zero).
    fn encode_legacy_into(&self, out: &mut [u8; LEGACY_STATE_WORDS * 8]) {
        let mut at = 0;
        let mut put = |b: &[u8]| {
            out[at..at + b.len()].copy_from_slice(b);
            at += b.len();
        };
        let mut legacy_cells = [0u8; NUM_CELLS];
        for (dst, &c) in legacy_cells.iter_mut().zip(self.cells.iter()) {
            *dst = if c == 0 {
                0
            } else {
                let sd = cell_side(c);
                let u = cell_unit(c).0;
                1 + u + LEGACY_NUM_UNITS as u8 * sd
            };
        }
        put(&legacy_cells);
        put(&self.pstate);
        for m in self.money {
            put(&m.to_le_bytes());
        }
        for side in &self.reinforcements {
            put(&side[..LEGACY_NUM_BUYABLE]);
        }
        // Adjudication history travels with the state: priming it from the
        // position instead would fabricate a past the game did not have, and a
        // state near the cap would decode to the wrong result.
        for v in self.nw_hist {
            put(&v.to_le_bytes());
        }
        put(&[self.side, self.phase]);
        put(&self.turn.to_le_bytes());
        put(&self.ply.to_le_bytes());
        put(&[self.winner]);
        debug_assert_eq!(at, LEGACY_STATE_BYTES);
    }

    /// Legacy v4 encoding (273B on board10 / 171B on 7x7) into a word-padded buffer.
    pub fn encode_into(&self, out: &mut [u8; STATE_WORDS * 8]) {
        let mut legacy = [0u8; LEGACY_STATE_WORDS * 8];
        self.encode_legacy_into(&mut legacy);
        out[..LEGACY_STATE_BYTES].copy_from_slice(&legacy[..LEGACY_STATE_BYTES]);
        out[LEGACY_STATE_BYTES..LEGACY_STATE_BYTES + 16]
            .copy_from_slice(&self.graveyards.to_le_bytes());
        out[LEGACY_STATE_BYTES + 16..STATE_BYTES_V2].copy_from_slice(&self.water.to_le_bytes());
        out[STATE_BYTES_V2..STATE_BYTES_V3].copy_from_slice(&self.turn_cap.to_le_bytes());
        let flags = (if self.spawn_locked {
            FLAG_SPAWN_LOCKED
        } else {
            0
        }) | (if self.post_reset_same_turn {
            FLAG_POST_RESET_SAME_TURN
        } else {
            0
        });
        out[STATE_BYTES_V3..STATE_BYTES].copy_from_slice(&[
            self.scores[0],
            self.scores[1],
            self.points_to_win,
            flags,
        ]);
    }

    /// Encode the v5 fixed prefix (`0..STATE_V5_PREFIX_BYTES`, everything before the 192B roster)
    /// directly at compile-time offsets, optionally zeroing `pstate` and/or `ply`.
    #[inline]
    fn encode_v5_prefix_into(&self, out: &mut [u8], zero_pstate: bool, zero_ply: bool) {
        const OFF_PSTATE: usize = NUM_CELLS;
        const OFF_MONEY: usize = 2 * NUM_CELLS;
        const OFF_REINF_LO_0: usize = OFF_MONEY + 4;
        const OFF_REINF_LO_1: usize = OFF_REINF_LO_0 + LEGACY_NUM_BUYABLE;
        const OFF_NW_HIST: usize = OFF_REINF_LO_1 + LEGACY_NUM_BUYABLE;
        const OFF_SIDE: usize = OFF_NW_HIST + 2 * ADJ_WINDOW;
        const OFF_TURN: usize = OFF_SIDE + 2;
        const OFF_PLY: usize = OFF_TURN + 2;
        const OFF_WINNER: usize = OFF_PLY + 4;
        const OFF_GRAVEYARDS: usize = LEGACY_STATE_BYTES;
        const OFF_WATER: usize = OFF_GRAVEYARDS + 16;
        const OFF_TURN_CAP: usize = STATE_BYTES_V2;
        const OFF_V4_TAIL: usize = STATE_BYTES_V3;
        const EXTRA_BUYABLE: usize = NUM_BUYABLE - LEGACY_NUM_BUYABLE;
        const OFF_REINF_HI_0: usize = STATE_BYTES;
        const OFF_REINF_HI_1: usize = OFF_REINF_HI_0 + EXTRA_BUYABLE;
        const OFF_AVAIL_0: usize = OFF_REINF_HI_1 + EXTRA_BUYABLE;
        const OFF_AVAIL_1: usize = OFF_AVAIL_0 + 4;
        const _: () = {
            assert!(OFF_PLY == PLY_OFFSET);
            assert!(OFF_WINNER + 1 == LEGACY_STATE_BYTES);
            assert!(OFF_WATER + 16 == STATE_BYTES_V2);
            assert!(OFF_V4_TAIL + 4 == STATE_BYTES);
            assert!(OFF_AVAIL_1 + 4 == STATE_BYTES_V5 - MAX_ROSTER_SLOTS * 8);
        };

        out[..NUM_CELLS].copy_from_slice(&self.cells);
        if zero_pstate {
            out[OFF_PSTATE..OFF_MONEY].fill(0);
        } else {
            out[OFF_PSTATE..OFF_MONEY].copy_from_slice(&self.pstate);
        }
        out[OFF_MONEY..OFF_MONEY + 2].copy_from_slice(&self.money[0].to_le_bytes());
        out[OFF_MONEY + 2..OFF_REINF_LO_0].copy_from_slice(&self.money[1].to_le_bytes());
        out[OFF_REINF_LO_0..OFF_REINF_LO_1]
            .copy_from_slice(&self.reinforcements[0][..LEGACY_NUM_BUYABLE]);
        out[OFF_REINF_LO_1..OFF_NW_HIST]
            .copy_from_slice(&self.reinforcements[1][..LEGACY_NUM_BUYABLE]);
        for (i, &v) in self.nw_hist.iter().enumerate() {
            let o = OFF_NW_HIST + 2 * i;
            out[o..o + 2].copy_from_slice(&v.to_le_bytes());
        }
        out[OFF_SIDE] = self.side;
        out[OFF_SIDE + 1] = self.phase;
        out[OFF_TURN..OFF_PLY].copy_from_slice(&self.turn.to_le_bytes());
        let ply = if zero_ply { 0u32 } else { self.ply };
        out[OFF_PLY..OFF_WINNER].copy_from_slice(&ply.to_le_bytes());
        out[OFF_WINNER] = self.winner;
        out[OFF_GRAVEYARDS..OFF_WATER].copy_from_slice(&self.graveyards.to_le_bytes());
        out[OFF_WATER..OFF_TURN_CAP].copy_from_slice(&self.water.to_le_bytes());
        out[OFF_TURN_CAP..OFF_V4_TAIL].copy_from_slice(&self.turn_cap.to_le_bytes());
        let flags = (u8::from(self.spawn_locked) * FLAG_SPAWN_LOCKED)
            | (u8::from(self.post_reset_same_turn) * FLAG_POST_RESET_SAME_TURN);
        out[OFF_V4_TAIL] = self.scores[0];
        out[OFF_V4_TAIL + 1] = self.scores[1];
        out[OFF_V4_TAIL + 2] = self.points_to_win;
        out[OFF_V4_TAIL + 3] = flags;
        out[OFF_REINF_HI_0..OFF_REINF_HI_1]
            .copy_from_slice(&self.reinforcements[0][LEGACY_NUM_BUYABLE..]);
        out[OFF_REINF_HI_1..OFF_AVAIL_0]
            .copy_from_slice(&self.reinforcements[1][LEGACY_NUM_BUYABLE..]);
        out[OFF_AVAIL_0..OFF_AVAIL_1].copy_from_slice(&self.avail[0].to_le_bytes());
        out[OFF_AVAIL_1..OFF_AVAIL_1 + 4].copy_from_slice(&self.avail[1].to_le_bytes());
    }

    /// Fixed-size append-only v5 encoding (513B on board10 / 411B on 7x7):
    /// v4 header with raw `0..=52` cells, followed by the extra 20×2 reinforcement
    /// slots, `avail: [u32; 2]`, and `24 × 8B UnitDef` roster slots.
    pub fn encode_v5_into(&self, out: &mut [u8; STATE_BYTES_V5]) {
        const PREFIX_LEN: usize = STATE_BYTES_V5 - MAX_ROSTER_SLOTS * 8;
        self.encode_v5_prefix_into(&mut out[..PREFIX_LEN], false, false);
        for (i, def) in self.roster.slots().iter().enumerate() {
            let o = PREFIX_LEN + i * 8;
            out[o..o + 8].copy_from_slice(&def.to_bytes());
        }
    }

    /// Fixed-size v5 encoded state bytes (uniform stride across classic & arbitrary rosters).
    pub fn encode_state_v5(&self) -> Vec<u8> {
        let mut buf = [0u8; STATE_BYTES_V5];
        self.encode_v5_into(&mut buf);
        buf.to_vec()
    }

    /// Fixed-size append-only v6 encoding (`STATE_BYTES_V5 + 20`):
    /// v5 layout followed by `[necros[0] (10B), necros[1] (10B)]`.
    pub fn encode_v6_into(&self, out: &mut [u8; STATE_BYTES_V6]) {
        let v5: &mut [u8; STATE_BYTES_V5] = (&mut out[..STATE_BYTES_V5]).try_into().unwrap();
        self.encode_v5_into(v5);
        out[STATE_BYTES_V5..STATE_BYTES_V5 + 10].copy_from_slice(&self.necros[0].to_bytes());
        out[STATE_BYTES_V5 + 10..STATE_BYTES_V6].copy_from_slice(&self.necros[1].to_bytes());
    }

    /// Fixed-size v6 encoded state bytes (uniform stride across arbitrary rosters & Necromancer variants).
    pub fn encode_state_v6(&self) -> Vec<u8> {
        let mut buf = [0u8; STATE_BYTES_V6];
        self.encode_v6_into(&mut buf);
        buf.to_vec()
    }

    #[inline]
    fn v7_pending_flags(&self) -> u8 {
        (if self.necro_pick_pending[0] {
            FLAG_NECRO_PENDING_0
        } else {
            0
        }) | (if self.necro_pick_pending[1] {
            FLAG_NECRO_PENDING_1
        } else {
            0
        }) | (if self.adv_necro_sel {
            FLAG_ADV_NECRO_SEL
        } else {
            0
        }) | (if self.spells_enabled {
            FLAG_SPELLS_ENABLED
        } else {
            0
        })
    }

    /// Fixed-size append-only v7 encoding (`STATE_BYTES_V6 + 3`):
    /// v6 layout followed by `[necros_used[0], necros_used[1], pending_flags]`.
    pub fn encode_v7_into(&self, out: &mut [u8; STATE_BYTES_V7]) {
        let v6: &mut [u8; STATE_BYTES_V6] = (&mut out[..STATE_BYTES_V6]).try_into().unwrap();
        self.encode_v6_into(v6);
        let mask = self.adv_necro_mask();
        out[STATE_BYTES_V6] = self.necros_used[0] & mask;
        out[STATE_BYTES_V6 + 1] = self.necros_used[1] & mask;
        out[STATE_BYTES_V6 + 2] = self.v7_pending_flags();
    }

    /// Fixed-size v7 encoded state bytes (uniform stride across rosters, Necromancers, and board-reset selection).
    pub fn encode_state_v7(&self) -> Vec<u8> {
        let mut buf = [0u8; STATE_BYTES_V7];
        self.encode_v7_into(&mut buf);
        buf.to_vec()
    }

    /// Variable-length V8 wire encoding (`spells_enabled == true`):
    /// v7 header (with `FLAG_SPELLS_ENABLED` set in `v7_pending_flags`) + spell trailer.
    /// Emits `SPELL_WIRE_VERSION_V1` (100% bit-identical to Wave 1/2) when no terrain,
    /// blockade, or `terrain_necro_just_picked` is active, else `SPELL_WIRE_VERSION_V2`.
    pub fn encode_state_v8(&self) -> Vec<u8> {
        debug_assert!(self.spells_enabled);
        let sp = self
            .spells
            .as_deref()
            .expect("spells_enabled requires spells: Some(...)");
        let c = &sp.cold;
        let n_durs = sp.unit_durs.iter().filter(|d| !d.is_empty()).count();
        let n_dmg = sp.dmg_hi.iter().filter(|&&d| d != 0).count();
        let needs_v3 = c.deck_mode != DeckMode::SharedDeck
            || c.offered.is_some_and(|p| p.len() != 2);
        let needs_v2 = needs_v3
            || sp.has_any_terrain_or_blockade()
            || sp.terrain_necro_just_picked != [false; 2];
        let n_blk = if needs_v2 {
            (sp.blockades[0].count_ones() + sp.blockades[1].count_ones()) as usize
        } else {
            0
        };
        let v2_extra = if needs_v2 {
            NUM_TERRAINS + 1 + 1 + n_blk * 2
        } else {
            0
        };
        let extra_offer_len = if needs_v3 {
            c.offered.map_or(0, |p| p.len().saturating_sub(2))
        } else {
            0
        };
        let has_s1_deck = needs_v3 && c.per_team_side1.is_some();
        let v3_extra = if needs_v3 {
            1 + 1 + extra_offer_len + if has_s1_deck { 1 + 2 * NUM_SPELLS } else { 1 }
        } else {
            0
        };
        let trailer_len = 1
            + 1
            + 8
            + 8
            + 1
            + 1
            + 2
            + 2
            + 2
            + 6 * NUM_SPELLS
            + 1
            + n_durs * 9
            + 1
            + n_dmg * 3
            + v2_extra
            + v3_extra;
        let mut out = Vec::with_capacity(STATE_BYTES_V7 + trailer_len);
        let mut v7 = [0u8; STATE_BYTES_V7];
        self.encode_v7_into(&mut v7);
        out.extend_from_slice(&v7);
        out.push(if needs_v3 {
            SPELL_WIRE_VERSION_V3
        } else if needs_v2 {
            SPELL_WIRE_VERSION_V2
        } else {
            SPELL_WIRE_VERSION_V1
        });
        out.push(u8::from(c.offer_mode));
        out.extend_from_slice(&c.active_mask.to_le_bytes());
        out.extend_from_slice(&c.deck_seed.to_le_bytes());
        out.push(sp.mana as u8);
        out.push(u8::from(sp.inf_mana));
        out.extend_from_slice(&sp.mana_drains);
        out.extend_from_slice(&c.pub_passed_cnt);
        match c.offered {
            Some(pool) if pool.len() >= 2 => {
                out.push(pool.cards[0] as u8);
                out.push(pool.cards[1] as u8);
            }
            Some(pool) if pool.len() == 1 => {
                out.push(pool.cards[0] as u8);
                out.push(0xFE);
            }
            _ => {
                out.push(0xFF);
                out.push(0xFF);
            }
        }
        out.extend_from_slice(&c.deck_counts);
        out.extend_from_slice(&c.hands[0]);
        out.extend_from_slice(&c.hands[1]);
        out.extend_from_slice(&c.pub_spent);
        out.extend_from_slice(&c.passed[0]);
        out.extend_from_slice(&c.passed[1]);
        out.push(n_durs as u8);
        for (i, d) in sp.unit_durs.iter().enumerate() {
            if !d.is_empty() {
                out.push(i as u8);
                out.extend_from_slice(&d.to_bytes());
            }
        }
        out.push(n_dmg as u8);
        for (i, &d) in sp.dmg_hi.iter().enumerate() {
            if d != 0 {
                out.push(i as u8);
                out.extend_from_slice(&d.to_le_bytes());
            }
        }
        if needs_v2 {
            out.extend_from_slice(&sp.terrains);
            let just_b = u8::from(sp.terrain_necro_just_picked[0])
                | (u8::from(sp.terrain_necro_just_picked[1]) << 1);
            out.push(just_b);
            out.push(n_blk as u8);
            for owner in 0..2u8 {
                for cell in cells(sp.blockades[owner as usize]) {
                    out.push(owner);
                    out.push(cell);
                }
            }
        }
        if needs_v3 {
            out.push(u8::from(c.deck_mode == DeckMode::PerTeamDeck));
            out.push(extra_offer_len as u8);
            if let Some(pool) = c.offered {
                if pool.len() > 2 {
                    for &card in &pool.as_slice()[2..] {
                        out.push(card as u8);
                    }
                }
            }
            if let Some(ref s1) = c.per_team_side1 {
                out.push(1);
                out.extend_from_slice(&s1.deck_counts);
                out.extend_from_slice(&s1.pub_spent);
            } else {
                out.push(0);
            }
        }
        debug_assert_eq!(out.len(), STATE_BYTES_V7 + trailer_len);
        out
    }

    pub(crate) fn hash_v5_lanes(&self, zero_pstate: bool, zero_ply: bool) -> (u64, u64) {
        const PREFIX_LEN: usize = STATE_BYTES_V5 - MAX_ROSTER_SLOTS * 8;
        const PREFIX_WORDS: usize = PREFIX_LEN.div_ceil(8);
        let mut buf = [0u8; PREFIX_WORDS * 8];
        self.encode_v5_prefix_into(&mut buf[..PREFIX_LEN], zero_pstate, zero_ply);
        let (mut a, mut b) = (0x9e3779b97f4a7c15u64, 0x6a09e667f3bcc909u64);
        for w in buf.chunks_exact(8) {
            let w = u64::from_le_bytes(w.try_into().unwrap());
            mix_hash_lane(&mut a, &mut b, w);
        }
        mix_hash_lane(&mut a, &mut b, self.roster.hash64);
        mix_hash_lane(&mut a, &mut b, STATE_BYTES_V5 as u64);
        if !self.has_basic_necros() {
            let mut nb = [0u8; 24];
            nb[..10].copy_from_slice(&self.necros[0].to_bytes());
            nb[10..20].copy_from_slice(&self.necros[1].to_bytes());
            for chunk in nb.chunks_exact(8) {
                mix_hash_lane(&mut a, &mut b, u64::from_le_bytes(chunk.try_into().unwrap()));
            }
            mix_hash_lane(&mut a, &mut b, STATE_BYTES_V6 as u64);
        }
        if self.needs_v7_encoding() || self.spells_enabled {
            let mask = self.adv_necro_mask();
            let w = u64::from(u32::from_le_bytes([
                self.necros_used[0] & mask,
                self.necros_used[1] & mask,
                self.v7_pending_flags(),
                0,
            ])) ^ ((STATE_BYTES_V7 as u64) << 32);
            mix_hash_lane(&mut a, &mut b, w);
        }
        (a, b)
    }

    fn hash_v5(&self, zero_pstate: bool, zero_ply: bool) -> u128 {
        let (mut a, mut b) = self.hash_v5_lanes(zero_pstate, zero_ply);
        if self.spells_enabled {
            if let Some(sp) = self.spells.as_deref() {
                let c = &sp.cold;
                mix_hash_lane(&mut a, &mut b, c.active_mask);
                mix_hash_lane(&mut a, &mut b, c.deck_seed);
                let (oa, ob) = match c.offered {
                    Some(pool) if pool.len() >= 2 => (pool.cards[0] as u8, pool.cards[1] as u8),
                    Some(pool) if pool.len() == 1 => (pool.cards[0] as u8, 0xFE),
                    _ => (0xFF, 0xFF),
                };
                let hdr = u64::from_le_bytes([
                    u8::from(c.offer_mode),
                    sp.mana as u8,
                    u8::from(sp.inf_mana),
                    sp.mana_drains[0],
                    sp.mana_drains[1],
                    c.pub_passed_cnt[0],
                    c.pub_passed_cnt[1],
                    oa,
                ]);
                mix_hash_lane(&mut a, &mut b, hdr);
                mix_hash_lane(&mut a, &mut b, u64::from(ob));
                if let Some(pool) = c.offered {
                    if pool.len() > 2 {
                        mix_hash_lane(&mut a, &mut b, (pool.len() as u64) ^ 0x0FFE_0001_u64);
                        for (i, &card) in pool.as_slice()[2..].iter().enumerate() {
                            mix_hash_lane(
                                &mut a,
                                &mut b,
                                u64::from(card as u8)
                                    | (((i + 2) as u64) << 8)
                                    | (0x0FFE_u64 << 48),
                            );
                        }
                    }
                }
                if c.deck_mode != DeckMode::SharedDeck {
                    mix_hash_lane(&mut a, &mut b, 0xDEC0_0001_u64);
                }
                if let Some(ref s1) = c.per_team_side1 {
                    mix_hash_lane(&mut a, &mut b, 0xDEC1_0001_u64);
                    mix_spell_counts_46(&mut a, &mut b, &s1.deck_counts);
                    mix_spell_counts_46(&mut a, &mut b, &s1.pub_spent);
                }
                mix_spell_counts_46(&mut a, &mut b, &c.deck_counts);
                mix_spell_counts_46(&mut a, &mut b, &c.hands[0]);
                mix_spell_counts_46(&mut a, &mut b, &c.hands[1]);
                mix_spell_counts_46(&mut a, &mut b, &c.pub_spent);
                mix_spell_counts_46(&mut a, &mut b, &c.passed[0]);
                mix_spell_counts_46(&mut a, &mut b, &c.passed[1]);
                mix_unit_durs(&mut a, &mut b, &sp.unit_durs);
                if sp.turn_spawn_grant != 0 {
                    mix_hash_lane(&mut a, &mut b, (sp.turn_spawn_grant as u64) ^ 0x51A0_0001_u64);
                    mix_hash_lane(
                        &mut a,
                        &mut b,
                        ((sp.turn_spawn_grant >> 64) as u64) ^ 0x51A0_0002_u64,
                    );
                }
                let grants = sp.spawn_grants_slice();
                if !grants.is_empty() {
                    mix_hash_lane(&mut a, &mut b, (grants.len() as u64) ^ 0x51A0_0003_u64);
                    for (idx, g) in grants.iter().enumerate() {
                        let w = u64::from(g.cell)
                            | (u64::from(g.reach) << 8)
                            | (u64::from(g.order) << 16)
                            | ((idx as u64) << 24)
                            | (0x51A0_u64 << 48);
                        mix_hash_lane(&mut a, &mut b, w);
                    }
                }
                if sp.terrains != [NO_CELL; NUM_TERRAINS]
                    || sp.terrain_necro_just_picked != [false; 2]
                {
                    let w = u64::from_le_bytes([
                        sp.terrains[0],
                        sp.terrains[1],
                        sp.terrains[2],
                        sp.terrains[3],
                        u8::from(sp.terrain_necro_just_picked[0]),
                        u8::from(sp.terrain_necro_just_picked[1]),
                        0x7E,
                        0x31,
                    ]);
                    mix_hash_lane(&mut a, &mut b, w);
                }
                if sp.blockades[0] != 0 || sp.blockades[1] != 0 {
                    mix_hash_lane(&mut a, &mut b, (sp.blockades[0] as u64) ^ 0xB10C_0001_u64);
                    mix_hash_lane(
                        &mut a,
                        &mut b,
                        ((sp.blockades[0] >> 64) as u64) ^ 0xB10C_0002_u64,
                    );
                    mix_hash_lane(&mut a, &mut b, (sp.blockades[1] as u64) ^ 0xB10C_0003_u64);
                    mix_hash_lane(
                        &mut a,
                        &mut b,
                        ((sp.blockades[1] >> 64) as u64) ^ 0xB10C_0004_u64,
                    );
                }
                // `#1617 M1.4`: mix Wave-4 turn-local fields ONLY when non-default so
                // spell-less and Wave 1-3 hashes stay 100% bit-identical.
                if sp.repeat_spell {
                    mix_hash_lane(&mut a, &mut b, 0x5245_5045_4154_0001_u64);
                }
                mix_crit_stacks(&mut a, &mut b, &sp.crit_stacks);
                mix_last_attack_target(&mut a, &mut b, &sp.last_attack_target);
                // `W4` & `#1618 M1.3`: skip `dmg_hi` and `force_backed` when `zero_pstate == true`
                // (e.g., `spawn_phase_key`) while hashing them in `key()` and `pos_key()`.
                if !zero_pstate {
                    mix_dmg_hi(&mut a, &mut b, &sp.dmg_hi);
                    if sp.force_backed != 0 {
                        mix_hash_lane(&mut a, &mut b, (sp.force_backed as u64) ^ 0xF0BC_0001_u64);
                        mix_hash_lane(
                            &mut a,
                            &mut b,
                            ((sp.force_backed >> 64) as u64) ^ 0xF0BC_0002_u64,
                        );
                    }
                }
            }
        }
        let (a, b) = (
            fmix64(a ^ b.rotate_left(17)),
            fmix64(b ^ STATE_BYTES_V5 as u64),
        );
        ((a as u128) << 64) | b as u128
    }

    /// Mover-observable-ONLY 128-bit position hash (`W4`):
    /// ignores `ply` and NEVER reads `hands[opp]`, `passed[opp]`, `deck_counts`, or `deck_seed`.
    /// Bit-identical to [`Self::pos_key`] when `!spells_enabled`, and bit-identical to
    /// [`ObservableSpellView::mix_into_hash`] + `dmg_hi` without materializing the 1.3 KiB view.
    pub fn obs_hash(&self) -> u128 {
        self.obs_hash_inner(true)
    }

    /// Mover-observable-ONLY 128-bit position hash with `offered` masked to `None` (`W44-G3`
    /// canonical pre-offer-draw merge key for `chance_merge`).
    pub fn obs_hash_no_offer(&self) -> u128 {
        self.obs_hash_inner(false)
    }

    fn obs_hash_inner(&self, include_offer: bool) -> u128 {
        if !self.spells_enabled {
            return self.pos_key();
        }
        let (mut a, mut b) = self.hash_v5_lanes(false, true);
        if let Some(sp) = self.spells.as_deref() {
            let me = self.side as usize;
            let opp = 1 - me;
            let c = &sp.cold;
            mix_hash_lane(&mut a, &mut b, c.active_mask);
            let (oa, ob) = if include_offer {
                match c.offered {
                    Some(pool) if pool.len() >= 2 => (pool.cards[0] as u8, pool.cards[1] as u8),
                    Some(pool) if pool.len() == 1 => (pool.cards[0] as u8, 0xFE),
                    _ => (0xFF, 0xFF),
                }
            } else {
                (0xFF, 0xFF)
            };
            let hdr = u64::from_le_bytes([
                u8::from(c.offer_mode),
                sp.mana as u8,
                u8::from(sp.inf_mana),
                sp.mana_drains[me],
                sp.mana_drains[opp],
                c.pub_passed_cnt[me],
                c.pub_passed_cnt[opp],
                oa,
            ]);
            mix_hash_lane(&mut a, &mut b, hdr);
            let hdr2 = u64::from(ob) | (u64::from(c.hand_size(opp as u8)) << 8);
            mix_hash_lane(&mut a, &mut b, hdr2);
            if include_offer {
                if let Some(pool) = c.offered {
                    if pool.len() > 2 {
                        mix_hash_lane(&mut a, &mut b, (pool.len() as u64) ^ 0x0FFE_0001_u64);
                        for (i, &card) in pool.as_slice()[2..].iter().enumerate() {
                            mix_hash_lane(
                                &mut a,
                                &mut b,
                                u64::from(card as u8)
                                    | (((i + 2) as u64) << 8)
                                    | (0x0FFE_u64 << 48),
                            );
                        }
                    }
                }
            }
            if c.deck_mode != DeckMode::SharedDeck {
                mix_hash_lane(&mut a, &mut b, 0xDEC0_0001_u64);
            }

            mix_spell_counts_46(&mut a, &mut b, &c.hands[me]);
            mix_spell_counts_46(&mut a, &mut b, &c.pub_spent);
            mix_spell_counts_46(&mut a, &mut b, &c.passed[me]);
            mix_unit_durs(&mut a, &mut b, &sp.unit_durs);

            if sp.turn_spawn_grant != 0 {
                mix_hash_lane(&mut a, &mut b, (sp.turn_spawn_grant as u64) ^ 0x51A0_0001_u64);
                mix_hash_lane(
                    &mut a,
                    &mut b,
                    ((sp.turn_spawn_grant >> 64) as u64) ^ 0x51A0_0002_u64,
                );
            }
            let grants = sp.spawn_grants_slice();
            if !grants.is_empty() {
                mix_hash_lane(&mut a, &mut b, (grants.len() as u64) ^ 0x51A0_0003_u64);
                for (idx, g) in grants.iter().enumerate() {
                    let w = u64::from(g.cell)
                        | (u64::from(g.reach) << 8)
                        | (u64::from(g.order) << 16)
                        | ((idx as u64) << 24)
                        | (0x51A0_u64 << 48);
                    mix_hash_lane(&mut a, &mut b, w);
                }
            }
            let tnp_me = sp.terrain_necro_just_picked[me];
            let tnp_opp = sp.terrain_necro_just_picked[opp];
            if sp.terrains != [NO_CELL; NUM_TERRAINS] || tnp_me || tnp_opp {
                let w = u64::from_le_bytes([
                    sp.terrains[0],
                    sp.terrains[1],
                    sp.terrains[2],
                    sp.terrains[3],
                    u8::from(tnp_me),
                    u8::from(tnp_opp),
                    0x7E,
                    0x31,
                ]);
                mix_hash_lane(&mut a, &mut b, w);
            }
            let blk_me = sp.blockades[me];
            let blk_opp = sp.blockades[opp];
            if blk_me != 0 || blk_opp != 0 {
                mix_hash_lane(&mut a, &mut b, (blk_me as u64) ^ 0xB10C_0001_u64);
                mix_hash_lane(&mut a, &mut b, ((blk_me >> 64) as u64) ^ 0xB10C_0002_u64);
                mix_hash_lane(&mut a, &mut b, (blk_opp as u64) ^ 0xB10C_0003_u64);
                mix_hash_lane(&mut a, &mut b, ((blk_opp >> 64) as u64) ^ 0xB10C_0004_u64);
            }
            if sp.repeat_spell {
                mix_hash_lane(&mut a, &mut b, 0x5245_5045_4154_0001_u64);
            }
            mix_crit_stacks(&mut a, &mut b, &sp.crit_stacks);
            mix_last_attack_target(&mut a, &mut b, &sp.last_attack_target);
            if sp.force_backed != 0 {
                mix_hash_lane(&mut a, &mut b, (sp.force_backed as u64) ^ 0xF0BC_0001_u64);
                mix_hash_lane(
                    &mut a,
                    &mut b,
                    ((sp.force_backed >> 64) as u64) ^ 0xF0BC_0002_u64,
                );
            }
            mix_dmg_hi(&mut a, &mut b, &sp.dmg_hi);
        }
        let (a, b) = (
            fmix64(a ^ b.rotate_left(17)),
            fmix64(b ^ (STATE_BYTES_V7 as u64)),
        );
        ((a as u128) << 64) | b as u128
    }

    fn hash_legacy(
        buf: &[u8; LEGACY_STATE_WORDS * 8],
        graveyards: Bb,
        water: Bb,
        turn_cap: u16,
        turn: u16,
        scores: [u8; 2],
        points_to_win: u8,
        spawn_locked: bool,
        post_reset_same_turn: bool,
    ) -> u128 {
        let fmix = |mut k: u64| {
            k ^= k >> 33;
            k = k.wrapping_mul(0xff51afd7ed558ccd);
            k ^= k >> 33;
            k = k.wrapping_mul(0xc4ceb9fe1a85ec53);
            k ^ (k >> 33)
        };
        let (mut a, mut b) = (0x9e3779b97f4a7c15u64, 0x6a09e667f3bcc909u64);
        for w in buf.chunks_exact(8) {
            let w = u64::from_le_bytes(w.try_into().unwrap());
            a = (a ^ w).wrapping_mul(0x87c37b91114253d5).rotate_left(31);
            b = (b ^ w.rotate_left(29))
                .wrapping_mul(0x4cf5ad432745937f)
                .rotate_left(27);
        }
        if graveyards != DEFAULT_GRAVEYARD_BB || water != 0 {
            for w in [
                graveyards as u64,
                (graveyards >> 64) as u64,
                water as u64,
                (water >> 64) as u64,
                STATE_BYTES_V2 as u64,
            ] {
                a = (a ^ w).wrapping_mul(0x87c37b91114253d5).rotate_left(31);
                b = (b ^ w.rotate_left(29))
                    .wrapping_mul(0x4cf5ad432745937f)
                    .rotate_left(27);
            }
        }
        if turn_cap != MAX_TURNS {
            let w = u64::from(turn_cap) ^ ((STATE_BYTES_V3 as u64) << 32);
            a = (a ^ w).wrapping_mul(0x87c37b91114253d5).rotate_left(31);
            b = (b ^ w.rotate_left(29))
                .wrapping_mul(0x4cf5ad432745937f)
                .rotate_left(27);
        }
        if scores != [0, 0]
            || points_to_win != 1
            || spawn_locked != (turn == 0)
            || post_reset_same_turn
        {
            let flags = (if spawn_locked { FLAG_SPAWN_LOCKED } else { 0 })
                | (if post_reset_same_turn {
                    FLAG_POST_RESET_SAME_TURN
                } else {
                    0
                });
            let w = u64::from(u32::from_le_bytes([
                scores[0],
                scores[1],
                points_to_win,
                flags,
            ])) ^ ((STATE_BYTES as u64) << 32);
            a = (a ^ w).wrapping_mul(0x87c37b91114253d5).rotate_left(31);
            b = (b ^ w.rotate_left(29))
                .wrapping_mul(0x4cf5ad432745937f)
                .rotate_left(27);
        }
        let (a, b) = (
            fmix(a ^ b.rotate_left(17)),
            fmix(b ^ LEGACY_STATE_BYTES as u64),
        );
        ((a as u128) << 64) | b as u128
    }

    /// A 128-bit hash of the encoded state: two independent multiply-mix lanes
    /// over its words, each finished with murmur3's `fmix64`.
    pub fn key(&self) -> u128 {
        if !self.can_encode_v4() {
            return self.hash_v5(false, false);
        }
        let mut buf = [0u8; LEGACY_STATE_WORDS * 8];
        self.encode_legacy_into(&mut buf);
        Self::hash_legacy(
            &buf,
            self.graveyards,
            self.water,
            self.turn_cap,
            self.turn,
            self.scores,
            self.points_to_win,
            self.spawn_locked,
            self.post_reset_same_turn,
        )
    }

    /// Position-only 128-bit hash ignoring `ply` (atomic action count within a turn),
    /// so identical post-turn states reached via different action counts deduplicate cleanly.
    ///
    /// When `spells_enabled == true`, hashes ONLY mover-observable fields ([`Self::obs_hash`], `W4`)
    /// so NN caches never leak opponent private hands/passed/deck state.
    pub fn pos_key(&self) -> u128 {
        if self.spells_enabled {
            return self.obs_hash();
        }
        if !self.can_encode_v4() {
            return self.hash_v5(false, true);
        }
        let mut buf = [0u8; LEGACY_STATE_WORDS * 8];
        self.encode_legacy_into(&mut buf);
        buf[PLY_OFFSET..PLY_OFFSET + 4].fill(0);
        Self::hash_legacy(
            &buf,
            self.graveyards,
            self.water,
            self.turn_cap,
            self.turn,
            self.scores,
            self.points_to_win,
            self.spawn_locked,
            self.post_reset_same_turn,
        )
    }

    /// Spawn-phase 64-bit hash of all canonical spawn-relevant state (`cells`, `money`,
    /// `reinforcements`, `graveyards`, `water`, `side`, `phase`, `winner`, `turn`, `turn_cap`,
    /// `nw_hist`, `scores`, `points_to_win`, `spawn_locked`, `post_reset_same_turn`, `avail`,
    /// `roster`), explicitly zeroing `ply` and `pstate` (attack-phase `MOVED`/`ATTACKED`/damage
    /// flags irrelevant in `PHASE_SPAWN` and wiped at `EndPhase`).
    pub fn spawn_phase_key(&self) -> u64 {
        if !self.can_encode_v4() {
            let h = self.hash_v5(true, true);
            return ((h >> 64) as u64) ^ (h as u64);
        }
        let mut buf = [0u8; LEGACY_STATE_WORDS * 8];
        self.encode_legacy_into(&mut buf);
        buf[NUM_CELLS..2 * NUM_CELLS].fill(0);
        buf[PLY_OFFSET..PLY_OFFSET + 4].fill(0);
        let h = Self::hash_legacy(
            &buf,
            self.graveyards,
            self.water,
            self.turn_cap,
            self.turn,
            self.scores,
            self.points_to_win,
            self.spawn_locked,
            self.post_reset_same_turn,
        );
        ((h >> 64) as u64) ^ (h as u64)
    }

    /// Position equality ignoring `ply`.
    pub fn same_position(&self, other: &Self) -> bool {
        self.cells == other.cells
            && self.pstate == other.pstate
            && self.money == other.money
            && self.reinforcements == other.reinforcements
            && self.nw_hist == other.nw_hist
            && self.side == other.side
            && self.phase == other.phase
            && self.turn == other.turn
            && self.winner == other.winner
            && self.graveyards == other.graveyards
            && self.water == other.water
            && self.turn_cap == other.turn_cap
            && self.scores == other.scores
            && self.points_to_win == other.points_to_win
            && self.spawn_locked == other.spawn_locked
            && self.post_reset_same_turn == other.post_reset_same_turn
            && self.avail == other.avail
            && self.roster == other.roster
            && self.necros == other.necros
            && self.adv_necro_sel == other.adv_necro_sel
            && self.necros_used == other.necros_used
            && self.necro_pick_pending == other.necro_pick_pending
            && self.spells_enabled == other.spells_enabled
            && self.spells == other.spells
    }

    /// Exact full public-field equality guard at the pre-offer-draw boundary (`W44-G3`):
    /// verifies every non-spell field (including `necros_used`, `adv_necro_sel`, `turn_cap`,
    /// `necro_pick_pending`, `nw_hist`, `avail`, `roster`, `necros`) and every mover-observable
    /// spell field, deliberately ignoring `offered`, `hands[opp]`, `passed[opp]`, `deck_counts`,
    /// and `deck_seed`.
    pub fn same_public_pre_offer(&self, other: &Self) -> bool {
        if self.cells != other.cells
            || self.pstate != other.pstate
            || self.money != other.money
            || self.reinforcements != other.reinforcements
            || self.nw_hist != other.nw_hist
            || self.side != other.side
            || self.phase != other.phase
            || self.turn != other.turn
            || self.winner != other.winner
            || self.graveyards != other.graveyards
            || self.water != other.water
            || self.turn_cap != other.turn_cap
            || self.scores != other.scores
            || self.points_to_win != other.points_to_win
            || self.spawn_locked != other.spawn_locked
            || self.post_reset_same_turn != other.post_reset_same_turn
            || self.avail != other.avail
            || self.roster != other.roster
            || self.necros != other.necros
            || self.adv_necro_sel != other.adv_necro_sel
            || self.necros_used != other.necros_used
            || self.necro_pick_pending != other.necro_pick_pending
            || self.spells_enabled != other.spells_enabled
        {
            return false;
        }
        match (self.spells.as_deref(), other.spells.as_deref()) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                let me = self.side as usize;
                let opp = 1 - me;
                a.cold.active_mask == b.cold.active_mask
                    && a.cold.offer_mode == b.cold.offer_mode
                    && a.cold.deck_mode == b.cold.deck_mode
                    && a.cold.hands[me] == b.cold.hands[me]
                    && a.cold.hand_size(opp as u8) == b.cold.hand_size(opp as u8)
                    && a.cold.pub_spent_for(0) == b.cold.pub_spent_for(0)
                    && a.cold.pub_spent_for(1) == b.cold.pub_spent_for(1)
                    && a.cold.passed[me] == b.cold.passed[me]
                    && a.cold.pub_passed_cnt == b.cold.pub_passed_cnt
                    && a.mana == b.mana
                    && a.inf_mana == b.inf_mana
                    && a.mana_drains == b.mana_drains
                    && a.unit_durs == b.unit_durs
                    && a.dmg_hi == b.dmg_hi
                    && a.turn_spawn_grant == b.turn_spawn_grant
                    && a.spawn_grants_slice() == b.spawn_grants_slice()
                    && a.terrains == b.terrains
                    && a.terrain_necro_just_picked == b.terrain_necro_just_picked
                    && a.blockades == b.blockades
                    && a.repeat_spell == b.repeat_spell
                    && a.crit_stacks == b.crit_stacks
                    && a.last_attack_target == b.last_attack_target
                    && a.force_backed == b.force_backed
            }
            _ => false,
        }
    }

    pub fn canonical(&self) -> Self {
        if self.side == 0 {
            self.clone()
        } else {
            self.rotated()
        }
    }

    /// The position rotated 180° with the two seats swapped.
    ///
    /// Unconditional, and a true involution — `rotated().rotated()` is the
    /// identity. [`Self::canonical`] applies it only when it is side 1 to move,
    /// which makes *that* idempotent rather than self-inverse.
    pub fn rotated(&self) -> Self {
        let mut out = self.clone();
        for i in 0..NUM_CELLS {
            let j = rot(i);
            let c = self.cells[i];
            // Flip the owner so the mover's pieces are always side 0.
            out.cells[j] = if c == 0 {
                0
            } else {
                encode_cell(1 - cell_side(c), cell_unit(c))
            };
            out.pstate[j] = self.pstate[i];
        }
        out.money.swap(0, 1);
        out.reinforcements.swap(0, 1);
        out.side = 1 - self.side;
        // `nw_hist` is first-minus-second, so swapping the seats negates it.
        for v in out.nw_hist.iter_mut() {
            *v = -*v;
        }
        out.winner = match self.winner {
            1 => 2,
            2 => 1,
            w => w,
        };
        out.graveyards = rot_bb(self.graveyards);
        out.water = rot_bb(self.water);
        out.scores.swap(0, 1);
        out.avail.swap(0, 1);
        out.necros.swap(0, 1);
        out.necros_used.swap(0, 1);
        out.necro_pick_pending.swap(0, 1);
        if let Some(sp) = self.spells.as_deref() {
            out.spells = Some(Box::new(sp.rotated()));
        }
        out
    }

    /// Opening position on a specific `(graveyards, water)` map with default starting money.
    pub fn with_map(graveyards: Bb, water: Bb) -> Self {
        let mut s = Self::default();
        s.graveyards = graveyards;
        s.water = water;
        s
    }

    /// Opening position on a specific `(graveyards, water)` map with a starting-money handicap.
    pub fn with_map_and_bid(bid: i16, graveyards: Bb, water: Bb) -> Self {
        let mut s = Self::with_bid(bid);
        s.graveyards = graveyards;
        s.water = water;
        s
    }

    /// Opening position with a starting-money handicap, as *blue's* (second
    /// player's) advantage in gold. Negative gives the money to yellow instead.
    ///
    /// This is the quantity the bidding phase settles: both sides name the
    /// compensation they think makes the game even, and the average becomes the
    /// real handicap. Self-play draws it from `BID_MIN..=BID_MAX` so the value
    /// head learns to price it rather than seeing one fixed number.
    pub fn with_bid(bid: i16) -> Self {
        let mut s = Self::default();
        s.money = if bid >= 0 {
            [0, bid as u16]
        } else {
            [(-bid) as u16, 0]
        };
        // The window is primed from the position, so it has to be re-primed
        // after the balance changes or adjudication would use the default one.
        s.prime_nw_hist();
        s
    }

    /// Clone `self` (preserving custom map terrain, `turn_cap`, `cells`,
    /// `reinforcements`, etc.), **set** starting money from `bid` (`>= 0` gives
    /// Blue `bid` gold; `< 0` gives Yellow `|bid|` gold), and re-prime `nw_hist`.
    pub fn with_starting_bid(&self, bid: i16) -> Self {
        let mut s = self.clone();
        s.money = if bid >= 0 {
            [0, bid as u16]
        } else {
            [bid.unsigned_abs(), 0]
        };
        s.prime_nw_hist();
        s
    }
}

impl Default for MinionsState {
    fn default() -> Self {
        let mut cells = [0u8; NUM_CELLS];
        for side in 0..2usize {
            cells[NECRO_START[side] as usize] = encode_cell(side as u8, Unit::NECROMANCER);
            for z in start_zombies(side) {
                cells[z as usize] = encode_cell(side as u8, Unit::ZOMBIE);
            }
        }
        let mut me = Self {
            cells,
            pstate: [0; NUM_CELLS],
            money: [0, START_MONEY_SECOND],
            reinforcements: [START_REINFORCEMENTS; 2],
            nw_hist: [0; ADJ_WINDOW],
            side: 0,
            phase: PHASE_ATTACK,
            turn: 0,
            ply: 0,
            winner: 0,
            graveyards: DEFAULT_GRAVEYARD_BB,
            water: 0,
            turn_cap: MAX_TURNS,
            scores: [0, 0],
            points_to_win: 1,
            spawn_locked: true,
            post_reset_same_turn: false,
            avail: [CLASSIC_AVAIL, CLASSIC_AVAIL],
            roster: &CLASSIC_UNIT_TABLE,
            necros: [NECRO_BASIC; 2],
            adv_necro_sel: false,
            necros_used: [0, 0],
            necro_pick_pending: [false, false],
            spells_enabled: false,
            spells: None,
        };
        me.prime_nw_hist();
        me
    }
}

impl MinionsState {
    /// Fill the adjudication window with the current balance.
    ///
    /// Used for the opening position, where there is no history yet. Without it
    /// a fresh state would adjudicate as a draw regardless of the balance. States
    /// rebuilt from the wire format carry their real history instead.
    pub fn prime_nw_hist(&mut self) {
        let diff = net_worth(self, 0) as i32 - net_worth(self, 1) as i32;
        let v = diff.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        self.nw_hist = [v; ADJ_WINDOW];
    }

    /// The cells holding a `side` unit: [`Self::piece_at`]'s side test on the
    /// cell bytes, without decoding the unit.
    #[inline]
    pub fn side_bb(&self, side: u8) -> Bb {
        let lo = 1 + NUM_UNITS as u8 * side;
        Bb::from(byte_mask(&self.cells, lo, lo + NUM_UNITS as u8 - 1))
    }

    /// The empty cells.
    #[inline]
    pub fn empty_bb(&self) -> Bb {
        Bb::from(byte_mask(&self.cells, 0, 0))
    }

    #[inline]
    pub fn piece_at(&self, i: u8) -> Option<(u8, Unit)> {
        let c = self.cells[i as usize];
        if c == 0 {
            None
        } else {
            Some((cell_side(c), cell_unit(c)))
        }
    }

    /// Graveyards `side` currently occupies — its income, and its progress
    /// toward a graveyard-control win.
    pub fn graveyards_held(&self, side: u8) -> u32 {
        (self.side_bb(side) & self.graveyards).count_ones()
    }

    /// Empty cells adjacent to one of `side`'s spawners (necromancer, zombie).
    ///
    /// A unit spawned **this turn** does not count: spawn chaining is explicitly
    /// illegal, so a freshly placed zombie cannot open further cells until next
    /// turn. Spawned units carry `EXHAUSTED`, which is exactly that predicate.
    pub fn spawn_cells(&self, side: u8) -> Vec<u8> {
        cells(self.spawn_bb(side)).collect()
    }

    /// [`Self::spawn_cells`] as a bitboard: the empty neighbours of `side`'s
    /// spawners that have not themselves spawned this turn, union empty cells
    /// within `1..=g.reach` of active turn-local `LesserSpawn`/`Farspawn` grants
    /// on ready friendly units.
    pub fn spawn_bb(&self, side: u8) -> Bb {
        let empty = self.empty_bb();
        if empty == 0 {
            return 0;
        }
        let sp_opt = if self.spells_enabled {
            self.spells.as_deref()
        } else {
            None
        };
        let tsg = sp_opt.map_or(0, |sp| sp.turn_spawn_grant);
        let mut from: Bb = 0;
        let mut my = self.side_bb(side);
        while my != 0 {
            let i = my.trailing_zeros() as usize;
            my &= my - 1;
            if (self.pstate[i] & EXHAUSTED) == 0 {
                let u = cell_unit(self.cells[i]);
                if self.unit_def_for(side, u).is_spawn() || has(tsg, i as u8) {
                    from |= 1u128 << i;
                }
            }
        }
        let mut out = dilate(from) & empty;
        if let Some(sp) = sp_opt {
            if sp.n_spawn_grants != 0 {
                for g in sp.spawn_grants_slice() {
                    let c = g.cell as usize;
                    if c < NUM_CELLS
                        && self.cells[c] != 0
                        && cell_side(self.cells[c]) == side
                        && (self.pstate[c] & EXHAUSTED) == 0
                    {
                        let r = (g.reach as usize).min(2);
                        if r > 0 {
                            out |= (REACH_BALL[c][r] & !bit(g.cell)) & empty;
                        }
                    }
                }
            }
            out &= !sp.all_blockades();
        }
        out
    }

    /// Whether `unit` may legally be spawned on cell `at` for `side` (hex-filter-only: water,
    /// blockades, and singleton terrains against preview buyable stats including M2.4 enemy
    /// `Sticky` aura -> `speed = 0` on `Earthquake`; does NOT check occupancy `cells[at] == 0`
    /// so `lattice.rs` can query vacated hexes on `base`).
    #[inline]
    pub fn can_spawn_at_for_side(&self, side: u8, unit: Unit, at: u8) -> bool {
        let mut st = self.buyable_stats(unit);
        if !st.necromancer && self.has_adjacent_enemy_sticky(at, side) {
            st.speed = 0;
        }
        !has(self.blocked_enter_bb_for_stats(&st), at)
    }

    /// Whether `unit` may legally be spawned on cell `at` for `self.side` (hex-filter-only:
    /// water, blockades, and singleton terrains against preview stats; does NOT check occupancy).
    #[inline]
    pub fn can_spawn_at(&self, unit: Unit, at: u8) -> bool {
        self.can_spawn_at_for_side(self.side, unit, at)
    }

    /// Filter a candidate spawn bitboard `cand` by `unit`'s terrain/blockade/water legality for
    /// `side`, including M2.4 (`game.py:7379-7381, 814-820`) rejecting `Earthquake` adjacent to
    /// an enemy `Sticky` minion.
    #[inline]
    pub fn filter_spawn_bb_for(&self, side: u8, unit: Unit, cand: Bb) -> Bb {
        let st = self.buyable_stats(unit);
        let mut out = cand & !self.blocked_enter_bb_for_stats(&st);
        if !st.necromancer && self.spells_enabled {
            if let Some(sp) = self.spells.as_deref() {
                let eq = sp.terrains[TerrainKind::Earthquake.index()];
                if eq != NO_CELL && has(out, eq) && self.has_adjacent_enemy_sticky(eq, side) {
                    out &= !bit(eq);
                }
            }
        }
        out
    }

    /// Spawnable empty cells for `side` filtered by `unit`'s terrain/blockade/water/sticky legality.
    #[inline]
    pub fn spawn_bb_for(&self, side: u8, unit: Unit) -> Bb {
        self.filter_spawn_bb_for(side, unit, self.spawn_bb(side))
    }

    /// Cells a piece at `from` may move to: empty, and reachable within its
    /// speed through cells that are empty or friendly (or anything unblocked, if flying).
    pub fn move_targets(&self, from: u8) -> Vec<u8> {
        cells(self.move_target_bb(from)).collect()
    }

    /// [`Self::move_targets`] as a bitboard (no allocation; read it lowest
    /// cell first for the same order).
    pub fn move_target_bb(&self, from: u8) -> Bb {
        let Some((side, _)) = self.piece_at(from) else {
            return 0;
        };
        let stats = self.effective_stats_at(from);
        if stats.speed == 0 {
            return 0;
        }
        if stats.flying && !self.has_any_terrain_or_blockade() {
            return flying_reach_ball(from, stats.speed) & self.empty_bb();
        }
        self.move_target_bb_in(from, self.side_bb(1 - side), self.empty_bb())
    }

    /// (2026-11-16) [`Self::move_target_bb`] before the empty-cell mask: the cells the unit's flood fill reaches
    /// (it changes only with the enemies, not when friends move).
    pub fn move_reach_raw(&self, from: u8) -> Bb {
        let raw = self.cells[from as usize];
        if raw == 0 {
            return 0;
        }
        let side = cell_side(raw);
        let unit = cell_unit(raw);
        if !self.has_any_terrain_or_blockade() {
            let (speed, flying) = self.effective_speed_flying_at(from, side, unit);
            if speed == 0 {
                return bit(from);
            }
            if flying {
                return flying_reach_ball(from, speed);
            }
            let pass = FULL & !(self.side_bb(1 - side) | self.water);
            if speed == 1 {
                return bit(from) | (ADJ_BB[from as usize] & pass);
            }
            return reachable(bit(from), speed, pass);
        }
        let stats = self.effective_stats_at(from);
        if stats.speed == 0 {
            return bit(from);
        }
        let blocked = self.blocked_enter_bb_for_stats(&stats);
        let pass = if stats.flying {
            if blocked == 0 {
                return flying_reach_ball(from, stats.speed);
            }
            FULL & !blocked
        } else {
            FULL & !(self.side_bb(1 - side) | blocked)
        };
        if stats.speed == 1 {
            return bit(from) | (ADJ_BB[from as usize] & pass);
        }
        reachable(bit(from), stats.speed, pass)
    }

    /// [`Self::move_target_bb`] given the mover's enemies and the empty cells.
    /// A flood fill through cells that are empty or friendly (anything unblocked, if
    /// flying) -- the breadth-first search it replaced, three bitboard
    /// dilations at most.
    #[inline]
    pub fn move_target_bb_in(&self, from: u8, enemies: Bb, empty: Bb) -> Bb {
        let raw = self.cells[from as usize];
        if raw == 0 {
            return 0;
        }
        if !self.has_any_terrain_or_blockade() {
            let (speed, flying) =
                self.effective_speed_flying_at(from, cell_side(raw), cell_unit(raw));
            if speed == 0 {
                return 0;
            }
            if flying {
                return flying_reach_ball(from, speed) & empty;
            }
            let pass = FULL & !(enemies | self.water);
            if speed == 1 {
                return (ADJ_BB[from as usize] & pass) & empty;
            }
            return reachable(bit(from), speed, pass) & empty;
        }
        let stats = self.effective_stats_at(from);
        if stats.speed == 0 {
            return 0;
        }
        let blocked = self.blocked_enter_bb_for_stats(&stats);
        let pass = if stats.flying {
            if blocked == 0 {
                return flying_reach_ball(from, stats.speed) & empty;
            }
            FULL & !blocked
        } else {
            FULL & !(enemies | blocked)
        };
        if stats.speed == 1 {
            return (ADJ_BB[from as usize] & pass) & empty;
        }
        reachable(bit(from), stats.speed, pass) & empty
    }

    /// For each of `side`'s units free to move: the cells of the *other* such
    /// units it can reach within its speed (the edges of a cyclic move).
    pub fn cycle_edges(&self, side: u8) -> Vec<(u8, Bb)> {
        let enemies = self.side_bb(1 - side);
        let has_tb = self.has_any_terrain_or_blockade();
        let movable: Bb = cells(self.side_bb(side))
            .filter(|&i| self.can_move_piece(i))
            .fold(0, |b, i| b | bit(i));
        cells(movable)
            .map(|i| {
                let st = self.effective_stats_at(i);
                if st.speed == 0 {
                    return (i, 0);
                }
                let r = if st.flying && !has_tb {
                    flying_reach_ball(i, st.speed)
                } else {
                    let pass = self.passable_bb_for_stats(&st, enemies);
                    if st.speed == 1 {
                        bit(i) | (REACH_BALL[i as usize][1] & pass)
                    } else {
                        reachable(bit(i), st.speed, pass)
                    }
                };
                (i, r & movable & !bit(i))
            })
            .collect()
    }

    /// Append the cyclic moves of two and three units, each cycle once
    /// (starting from its lowest cell; a 3-cycle in both directions).
    pub(crate) fn push_short_cycles(&self, out: &mut Vec<MinionsMove>) {
        let edges = self.cycle_edges(self.side);
        let mut reach = [0 as Bb; NUM_CELLS];
        for &(i, r) in &edges {
            reach[i as usize] = r;
        }
        for &(u, ru) in &edges {
            for v in cells(ru).filter(|&v| v > u) {
                let rv = reach[v as usize];
                if has(rv, u) {
                    out.push(MinionsMove::cycle(&[u, v]));
                }
                for w in cells(rv).filter(|&w| w > u && w != v) {
                    if has(reach[w as usize], u) {
                        out.push(MinionsMove::cycle(&[u, v, w]));
                    }
                }
            }
        }
    }

    /// Whether the cyclic move through `cyc` is legal for the side to move
    /// (phase aside): 2..=[`MAX_CYCLE`] distinct cells, each holding a unit of
    /// the mover's that is free to move and reaches the next cell.
    pub fn cycle_ok(&self, cyc: &[u8]) -> bool {
        let n = cyc.len();
        if !(2..=MAX_CYCLE).contains(&n) {
            return false;
        }
        let mut seen: Bb = 0;
        let enemies = self.side_bb(1 - self.side);
        let has_tb = self.has_any_terrain_or_blockade();
        for i in 0..n {
            let (c, to) = (cyc[i], cyc[(i + 1) % n]);
            if c as usize >= NUM_CELLS || has(seen, c) {
                return false;
            }
            seen |= bit(c);
            let Some((sd, _)) = self.piece_at(c) else {
                return false;
            };
            if sd != self.side || !self.can_move_piece(c) {
                return false;
            }
            let st = self.effective_stats_at(c);
            if st.speed == 0 {
                return false;
            }
            let r = if st.flying && !has_tb {
                flying_reach_ball(c, st.speed)
            } else {
                let pass = self.passable_bb_for_stats(&st, enemies);
                if st.speed == 1 {
                    bit(c) | (REACH_BALL[c as usize][1] & pass)
                } else {
                    reachable(bit(c), st.speed, pass)
                }
            };
            if !has(r, to) {
                return false;
            }
        }
        true
    }

    /// Damage an enemy piece has taken so far this turn (exact `u16` via `dmg_hi`
    /// when `spells_enabled == true`, zero-overhead 5-bit `pstate` read otherwise).
    #[inline]
    pub fn damage_on(&self, i: u8) -> u16 {
        debug_assert!(
            self.piece_at(i).is_none_or(|(s, _)| s != self.side),
            "damage_on({i}) called on active-side piece (bits 3..=7 store attack_spent)"
        );
        if self.spells_enabled {
            if let Some(sp) = self.spells.as_deref() {
                return sp.dmg_hi[i as usize];
            }
        }
        u16::from(damage_of(self.pstate[i as usize]))
    }

    /// Update enemy damage on cell `i`, keeping 5-bit `pstate` (saturated at 31) and
    /// `dmg_hi` (exact `u16`) in lockstep.
    #[inline]
    pub(crate) fn set_damage_on(&mut self, i: u8, total: u16) {
        self.pstate[i as usize] = with_damage(self.pstate[i as usize], total.min(31) as u8);
        if let Some(sp) = self.spells.as_deref_mut() {
            sp.dmg_hi[i as usize] = total;
        }
    }

    /// Move the piece on `from` to `to` in place, keeping `cells`, `pstate`, `unit_durs`,
    /// `dmg_hi`, and turn-local spawn grants in lockstep (fast path for `realize` / `apply`).
    #[inline]
    pub(crate) fn move_cell_in_place(&mut self, from: u8, to: u8) {
        let f = from as usize;
        let t = to as usize;
        assert!(f < NUM_CELLS && t < NUM_CELLS);
        self.cells[t] = self.cells[f];
        self.pstate[t] = self.pstate[f] | MOVED;
        self.cells[f] = 0;
        self.pstate[f] = 0;
        if let Some(sp) = self.spells.as_deref_mut() {
            let dur_f = sp.unit_durs[f];
            if !dur_f.is_empty() || !sp.unit_durs[t].is_empty() {
                sp.unit_durs[t] = dur_f;
                sp.unit_durs[f] = UnitDur::EMPTY;
            }
            let dmg_f = sp.dmg_hi[f];
            if dmg_f != 0 || sp.dmg_hi[t] != 0 {
                sp.dmg_hi[t] = dmg_f;
                sp.dmg_hi[f] = 0;
            }
            if sp.turn_spawn_grant != 0 || sp.n_spawn_grants != 0 {
                sp.relocate_cell_spawn_grants(from, to);
            }
            let crit_f = sp.crit_stacks[f];
            if crit_f != 0 || sp.crit_stacks[t] != 0 {
                sp.crit_stacks[t] = crit_f;
                sp.crit_stacks[f] = 0;
            }
            let lat_f = sp.last_attack_target[f];
            if lat_f != NO_CELL || sp.last_attack_target[t] != NO_CELL {
                sp.last_attack_target[t] = lat_f;
                sp.last_attack_target[f] = NO_CELL;
            }
        }
    }

    /// Atomically displace an enemy unit from `from` to `to` (`#1602` §1.1 + `#1618 M1.1` / Opus A6):
    /// moves `cells`, exact `pstate` (WITHOUT `| MOVED` — enemy bits `3..=7` hold damage!),
    /// `unit_durs`, `dmg_hi`, `crit_stacks`, and `force_backed` bit in lockstep, AND remaps every
    /// friendly `sp.last_attack_target[k] == from as u8` to `to as u8` so Cat 1c identity tracks
    /// the relocated enemy.
    #[inline]
    pub fn displace_enemy_in_place(&mut self, from: usize, to: usize) {
        debug_assert!(from < NUM_CELLS && to < NUM_CELLS);
        if from == to {
            return;
        }
        self.cells[to] = self.cells[from];
        self.pstate[to] = self.pstate[from];
        self.cells[from] = 0;
        self.pstate[from] = 0;
        if let Some(sp) = self.spells.as_deref_mut() {
            let from_u8 = from as u8;
            let to_u8 = to as u8;
            sp.unit_durs[to] = sp.unit_durs[from];
            sp.unit_durs[from] = UnitDur::EMPTY;
            sp.dmg_hi[to] = sp.dmg_hi[from];
            sp.dmg_hi[from] = 0;
            sp.crit_stacks[to] = sp.crit_stacks[from];
            sp.crit_stacks[from] = 0;
            let was_fb = has(sp.force_backed, from_u8);
            sp.force_backed &= !bit(from_u8);
            if was_fb {
                sp.force_backed |= bit(to_u8);
            } else {
                sp.force_backed &= !bit(to_u8);
            }
            for lat in &mut sp.last_attack_target {
                if *lat == from_u8 {
                    *lat = to_u8;
                }
            }
        }
    }

    /// Clear per-cell spell state (`unit_durs`, `dmg_hi`, turn-local spawn grants,
    /// `crit_stacks`, and any `last_attack_target` pointing to `i`) when a unit leaves the board.
    #[inline]
    pub(crate) fn clear_cell_spell_state(&mut self, i: u8) {
        if let Some(sp) = self.spells.as_deref_mut() {
            let idx = i as usize;
            if !sp.unit_durs[idx].is_empty() {
                sp.unit_durs[idx] = UnitDur::EMPTY;
                sp.refresh_has_any_dur();
            }
            if sp.dmg_hi[idx] != 0 {
                sp.dmg_hi[idx] = 0;
            }
            if sp.turn_spawn_grant != 0 {
                sp.turn_spawn_grant &= !bit(i);
            }
            if sp.n_spawn_grants != 0 {
                sp.clear_cell_spawn_grants(i);
            }
            if sp.crit_stacks[idx] != 0 {
                sp.crit_stacks[idx] = 0;
            }
            if sp.last_attack_target[idx] != NO_CELL {
                sp.last_attack_target[idx] = NO_CELL;
            }
            if sp.force_backed != 0 {
                sp.force_backed &= !bit(i);
            }
            sweep_last_attack_target(&mut sp.last_attack_target, i);
        }
    }

    /// Attack budget spent so far this turn by an active-side multi-attacker
    /// (`flurry` damage spent or `Unsummon(k >= 2)` stars spent).
    #[inline]
    pub fn attack_spent(&self, i: u8) -> u8 {
        debug_assert!(
            self.piece_at(i).is_none_or(|(s, _)| s == self.side),
            "attack_spent({i}) called on enemy piece (bits 3..=7 store damage_on)"
        );
        damage_of(self.pstate[i as usize])
    }

    /// Board-local material value for `side` (sum of unit costs on the board and in
    /// reinforcements, excluding global `money[side]`).
    pub fn board_material(&self, side: u8) -> u32 {
        net_worth(self, side).saturating_sub(u32::from(self.money[side as usize]))
    }

    /// Upper bound on mid-turn friendly `ImpendingDoom` rebate collectable by `side` this turn.
    ///
    /// Sums `def.rebate` over all non-necromancer units belonging to `side` currently on the board
    /// whose turn-start `Exile` is guaranteed legal (board not terminal, `!necro_pick_pending[side]`)
    /// and that carry at least one `ImpendingDoom` stack (`doom_count() > 0`) without `Undying` or
    /// `SoulCatcher` blocking the death rebate.
    ///
    /// Because `Exile` is unconditionally legal for every non-necromancer friendly unit on a live
    /// non-pick board, a legal $0-buy completion achieving `adjusted_spend_me == 0` always exists
    /// (exile all clean doomed units, pick any offer if pending, end turn), and actual mid-turn
    /// doom rebate collected satisfies `0 <= doom_rebate_collected <= max_collectable_doom_rebate(side)`.
    pub fn max_collectable_doom_rebate(&self, side: u8) -> u16 {
        if !self.spells_enabled
            || Minions::outcome(self).is_terminal()
            || self.necro_pick_pending[side as usize]
        {
            return 0;
        }
        let Some(sp) = self.spells.as_deref() else {
            return 0;
        };
        if !sp.has_any_dur {
            return 0;
        }
        let mut total = 0u16;
        for cell in cells(self.side_bb(side)) {
            let raw = self.cells[cell as usize];
            let u = cell_unit(raw);
            let def = self.unit_def_for(side, u);
            if def.is_necro() {
                continue;
            }
            let dur = sp.unit_durs[cell as usize];
            if dur.doom_count() > 0 && !dur.has_undying() && dur.soul_catcher_count() == 0 {
                total = total.saturating_add(u16::from(def.rebate));
            }
        }
        total
    }

    /// Execute one complete board turn (or mid-turn match-winning Necromancer kill) for a
    /// multi-board / generaling `MatchState`, injecting `allocated_budget` as `money[me]`,
    /// applying `actions` without mutating global decks/passed/turn/turn_cap, and returning the
    /// exact unsigned [`BoardStepDelta`] relative to the max-doom-rebate baseline.
    ///
    /// Invariant:
    /// `adjusted_spend_me = buy_spend + (max_doom_rebate - doom_rebate_collected) >= 0`,
    /// where collecting all mid-turn doom rebates and buying nothing yields `0`.
    pub fn step_board_for_match(
        &self,
        allocated_budget: u16,
        actions: &[MinionsMove],
        thaumaturgy_penalty: u16,
    ) -> Result<BoardStepDelta> {
        if self.winner != 0 {
            bail!("step_board_for_match called on terminal board (winner={})", self.winner);
        }
        let me = self.side;
        let opp = 1 - me;
        let max_doom_rebate = self.max_collectable_doom_rebate(me);
        let start_scores = self.scores;
        let mut s = self.clone();
        s.money[me as usize] = allocated_budget;
        let opp_money_start = s.money[opp as usize];

        let mut buy_spend: u16 = 0;
        let mut doom_rebate_collected: u16 = 0;
        let mut offer_pick_slot: Option<u8> = None;
        let mut eot_income_me: u16 = 0;
        let mut turn_ended = false;

        for (step_idx, mv) in actions.iter().enumerate() {
            if turn_ended || s.winner != 0 {
                bail!("step_board_for_match: trailing action at index {step_idx} after turn end");
            }
            if !Minions::is_legal(&s, mv) {
                bail!("step_board_for_match: illegal move {mv} at index {step_idx}");
            }
            match *mv {
                MinionsMove::PickSpell { idx } => {
                    let sp = s
                        .spells
                        .as_deref_mut()
                        .expect("PickSpell requires SpellState");
                    let pool = sp.cold.offered.expect("PickSpell requires active offer");
                    let Some(kept) = pool.get(idx as usize) else {
                        bail!("step_board_for_match: PickSpell idx {idx} out of range (len={})", pool.len());
                    };
                    let c = sp.cold_mut();
                    c.hands[me as usize][kept.index()] =
                        c.hands[me as usize][kept.index()].saturating_add(1);
                    c.offered = None;
                    offer_pick_slot = Some(idx);
                    s.ply += 1;
                }
                MinionsMove::EndPhase if s.phase == PHASE_SPAWN || s.spawn_locked => {
                    let m_before_eot_doom = s.money[me as usize];
                    Minions::resolve_end_turn_doom(&mut s, me);
                    let eot_doom_rebate = s.money[me as usize].saturating_sub(m_before_eot_doom);
                    if s.spells_enabled {
                        if let Some(sp) = s.spells.as_deref_mut() {
                            if let Some(pool) = sp.cold.offered {
                                if !pool.is_empty() && pool.all_same() {
                                    let kept = pool.cards[0];
                                    let c = sp.cold_mut();
                                    c.hands[me as usize][kept.index()] =
                                        c.hands[me as usize][kept.index()].saturating_add(1);
                                    c.offered = None;
                                    offer_pick_slot = Some(0);
                                }
                            }
                            if sp.mana < 0 {
                                let _ = sp.settle_mana_debt_random(me);
                            }
                            if sp.n_spawn_grants != 0 || sp.next_grant_order != 0 {
                                sp.clear_turn_local_grants();
                            } else {
                                sp.turn_spawn_grant = 0;
                            }
                            sp.terrain_necro_just_picked[me as usize] = false;
                        }
                    }
                    s.pstate = [0; NUM_CELLS];
                    s.spawn_locked = false;
                    s.post_reset_same_turn = false;
                    let gy_base = s.graveyards_held(me) as u16 + s.base_income(me);
                    let net_base = gy_base.saturating_sub(thaumaturgy_penalty);
                    eot_income_me = eot_doom_rebate.saturating_add(net_base);
                    s.money[me as usize] = s.money[me as usize].saturating_add(net_base);

                    // No simultaneous draws: mover necro-kills already checked `winner` first.
                    if s.winner == 0 && s.graveyards_held(opp) >= GRAVEYARDS_TO_WIN {
                        s.scores[opp as usize] = s.scores[opp as usize].saturating_add(1);
                        if s.scores[opp as usize] >= s.points_to_win {
                            s.winner = opp + 1;
                        } else {
                            s.reset_board(opp, false);
                        }
                    }

                    s.side = opp;
                    s.phase = PHASE_ATTACK;
                    if s.winner == 0 && !s.necro_pick_pending[opp as usize] {
                        let ez = s.extra_zombies(opp);
                        if ez > 0 {
                            s.reinforcements[opp as usize][0] =
                                s.reinforcements[opp as usize][0].saturating_add(ez);
                        }
                    }
                    Minions::expire_start_turn_spells_no_draw(&mut s, opp);
                    s.ply += 1;
                    turn_ended = true;
                }
                MinionsMove::Resign => {
                    let m_before_eot_doom = s.money[me as usize];
                    Minions::resolve_end_turn_doom(&mut s, me);
                    let eot_doom_rebate = s.money[me as usize].saturating_sub(m_before_eot_doom);
                    if s.spells_enabled {
                        if let Some(sp) = s.spells.as_deref_mut() {
                            if sp.mana < 0 {
                                let _ = sp.settle_mana_debt_random(me);
                            }
                            if sp.cold.offered.is_some() {
                                sp.cold_mut().offered = None;
                            }
                            if sp.n_spawn_grants != 0 || sp.next_grant_order != 0 {
                                sp.clear_turn_local_grants();
                            } else {
                                sp.turn_spawn_grant = 0;
                            }
                            sp.terrain_necro_just_picked[me as usize] = false;
                        }
                    }
                    s.pstate = [0; NUM_CELLS];
                    s.spawn_locked = false;
                    s.post_reset_same_turn = false;
                    let gy_base = s.graveyards_held(me) as u16 + s.base_income(me);
                    let net_base = gy_base.saturating_sub(thaumaturgy_penalty);
                    eot_income_me = eot_doom_rebate.saturating_add(net_base);
                    s.money[me as usize] = s.money[me as usize].saturating_add(net_base);

                    s.scores[opp as usize] = s.scores[opp as usize].saturating_add(1);
                    if s.scores[opp as usize] >= s.points_to_win {
                        s.winner = opp + 1;
                    } else {
                        s.reset_board(opp, false);
                    }

                    s.side = opp;
                    s.phase = PHASE_ATTACK;
                    if s.winner == 0 && !s.necro_pick_pending[opp as usize] {
                        let ez = s.extra_zombies(opp);
                        if ez > 0 {
                            s.reinforcements[opp as usize][0] =
                                s.reinforcements[opp as usize][0].saturating_add(ez);
                        }
                    }
                    Minions::expire_start_turn_spells_no_draw(&mut s, opp);
                    s.ply += 1;
                    turn_ended = true;
                }
                _ => {
                    let m_before = s.money[me as usize];
                    s.apply_in_place(mv);
                    let m_after = s.money[me as usize];
                    if m_after < m_before {
                        buy_spend = buy_spend.saturating_add(m_before - m_after);
                    } else if m_after > m_before {
                        doom_rebate_collected =
                            doom_rebate_collected.saturating_add(m_after - m_before);
                    }
                }
            }
        }

        if !turn_ended && s.winner == 0 && !s.post_reset_same_turn {
            bail!("step_board_for_match: action sequence did not complete the turn or win the match");
        }

        let rebate_opp = s.money[opp as usize].saturating_sub(opp_money_start);
        let d_points_me = s.scores[me as usize].saturating_sub(start_scores[me as usize]);
        let d_points_opp = s.scores[opp as usize].saturating_sub(start_scores[opp as usize]);
        debug_assert!(
            doom_rebate_collected <= max_doom_rebate,
            "mid-turn doom rebate {doom_rebate_collected} exceeded max_collectable_doom_rebate {max_doom_rebate}"
        );
        let adjusted_spend_me =
            buy_spend.saturating_add(max_doom_rebate.saturating_sub(doom_rebate_collected));

        Ok(BoardStepDelta {
            buy_spend,
            doom_rebate_collected,
            max_doom_rebate,
            adjusted_spend_me,
            eot_income_me,
            rebate_opp,
            d_points_me,
            d_points_opp,
            offer_pick_slot,
            next_board: s,
        })
    }

    /// Leave-play `ImpendingDoom` hook (`game.py:7559-7567`): called before a minion leaves the
    /// board via `SoulCatcher`, non-persistent unsummon, `Blink`, or `Exile`. If `doom_count() > 0`,
    /// strips ALL doom stacks and calls `kill_unit_in_place`, returning `true`.
    pub(crate) fn destroy_doomed_leaving_unit(&mut self, cell: u8) -> bool {
        if !self.spells_enabled {
            return false;
        }
        let Some((def_side, _)) = self.piece_at(cell) else {
            return false;
        };
        let had_doom = self
            .spells
            .as_deref_mut()
            .is_some_and(|sp| sp.unit_durs[cell as usize].clear_all_doom());
        if !had_doom {
            return false;
        }
        if let Some(sp) = self.spells.as_deref_mut() {
            sp.refresh_has_any_dur();
        }
        self.kill_unit_in_place(cell, 1 - def_side);
        true
    }

    /// Unified unit-kill resolver (`game.py:7513-7556`):
    /// 1. Necromancer -> score / board reset / win.
    /// 2. `SoulCatcher` -> pop 1 stack; if doomed -> `destroy_doomed_leaving_unit`, else bounce to reinforcements ($0 rebate).
    /// 3. `Undying` -> revive in place with 0 damage (`#1620 M2.1`: preserve active-side `pstate` bits 3..=7!) and strip friendly `duration=True` effects via `clear_friendly()`.
    /// 4. Ordinary minion death -> collect rebate and remove from board.
    pub(crate) fn kill_unit_in_place(&mut self, cell: u8, killer: u8) {
        let idx = cell as usize;
        let raw = self.cells[idx];
        if raw == 0 {
            return;
        }
        let def_side = cell_side(raw);
        let def_unit = cell_unit(raw);
        let def = self.unit_def_for(def_side, def_unit);
        if def.is_necro() {
            self.cells[idx] = 0;
            self.pstate[idx] = 0;
            self.clear_cell_spell_state(cell);
            self.scores[killer as usize] = self.scores[killer as usize].saturating_add(1);
            if self.scores[killer as usize] >= self.points_to_win {
                self.winner = killer + 1;
            } else {
                self.reset_board(killer, true);
            }
            return;
        }
        if self.spells_enabled
            && self.spells.as_deref().is_some_and(|sp| sp.has_any_dur)
        {
            let popped_sc = self
                .spells
                .as_deref_mut()
                .is_some_and(|sp| sp.unit_durs[idx].pop_soul_catcher());
            if popped_sc {
                if let Some(sp) = self.spells.as_deref_mut() {
                    sp.refresh_has_any_dur();
                }
                if self.destroy_doomed_leaving_unit(cell) {
                    return;
                }
                self.cells[idx] = 0;
                self.pstate[idx] = 0;
                self.clear_cell_spell_state(cell);
                if let Some(slot) = def_unit.reinforcement_slot() {
                    self.reinforcements[def_side as usize][slot] =
                        self.reinforcements[def_side as usize][slot].saturating_add(1);
                }
                return;
            }
            let has_undying = self
                .spells
                .as_deref()
                .is_some_and(|sp| sp.unit_durs[idx].has_undying());
            if has_undying {
                // `#1620 M2.1`: On an active-side piece, `pstate[cell]` bits `3..=7` store
                // `attack_spent` (Flurry / multi-star), NOT damage! Only touch `pstate` on enemy cells.
                if def_side != self.side {
                    self.set_damage_on(cell, 0);
                } else if let Some(sp) = self.spells.as_deref_mut() {
                    sp.dmg_hi[idx] = 0;
                }
                if let Some(sp) = self.spells.as_deref_mut() {
                    sp.unit_durs[idx].clear_friendly();
                    sp.refresh_has_any_dur();
                }
                return;
            }
        }
        self.cells[idx] = 0;
        self.pstate[idx] = 0;
        self.clear_cell_spell_state(cell);
        self.money[def_side as usize] += u16::from(def.rebate);
    }

    /// Exile the piece on `at` in place, clearing its cell, turn state, and spell durations.
    /// If the piece has `ImpendingDoom`, leave-play doom converts Blink/Exile into `kill_unit_in_place`
    /// (`game.py:7831, 7849`). Otherwise, if the piece has `blink` and is not `EXHAUSTED`,
    /// return it to its owner's reinforcements (`minions-python`'s `blink_unit` semantics).
    #[inline]
    pub fn exile_cell_in_place(&mut self, at: u8) {
        if self.destroy_doomed_leaving_unit(at) {
            return;
        }
        let idx = at as usize;
        let old_pstate = self.pstate[idx];
        if let Some((sd, u)) = self.piece_at(at) {
            if self.effective_stats_at(at).blink && (old_pstate & EXHAUSTED == 0) {
                if let Some(slot) = u.reinforcement_slot() {
                    self.reinforcements[sd as usize][slot] =
                        self.reinforcements[sd as usize][slot].saturating_add(1);
                }
            }
        }
        self.cells[idx] = 0;
        self.pstate[idx] = 0;
        self.clear_cell_spell_state(at);
    }

    /// Remaining attack capacity for active-side piece `unit` at `at`:
    /// - `Damage(0)`: `0` (`game.py:7679`: units with 0 attack cannot attack)
    /// - `flurry` `Damage(d)`: `d - attack_spent`
    /// - `Unsummon(k)` (`k >= 2`): `k - attack_spent`
    /// - single-attack (`Damage(d > 0)` or `Unsummon(1)`): `1` if `!ATTACKED`, else `0`
    /// Returns `0` if `EXHAUSTED` or (`lumbering` and `MOVED`).
    #[inline]
    pub fn remaining_attack_capacity(&self, at: u8, unit: Unit) -> u8 {
        let p = self.pstate[at as usize];
        if (p & EXHAUSTED) != 0 {
            return 0;
        }
        let raw = self.cells[at as usize];
        let def = if raw != 0 {
            self.unit_def_for(cell_side(raw), cell_unit(raw))
        } else {
            self.unit_def_for(self.side, unit)
        };
        let is_multi = def.is_multi_attack();
        if p != 0
            && ((def.is_lumbering() && (p & MOVED) != 0)
                || (!is_multi && (p & ATTACKED) != 0))
        {
            return 0;
        }
        if raw != 0 && self.spells_enabled {
            if let Some(sp) = self.spells.as_deref() {
                if sp.has_any_dur {
                    let flags = sp.unit_durs[at as usize].flags;
                    if (flags & (DUR_LUMBERING | DUR_ATK_MOD | DUR_FROZEN_SYM)) != 0 {
                        return remaining_attack_capacity_with_dur_cold(
                            sp.unit_durs[at as usize],
                            p,
                            def.is_lumbering(),
                            def.is_flurry(),
                            def.attack(),
                        );
                    }
                }
            }
        }
        if is_multi {
            if def.is_unsummon() {
                let k = def.unsummon_count();
                if k > 1 {
                    k.saturating_sub(damage_of(p))
                } else {
                    u8::from((p & ATTACKED) == 0)
                }
            } else {
                def.attack_dmg.saturating_sub(damage_of(p))
            }
        } else {
            u8::from(def.is_unsummon() || def.attack_dmg != 0)
        }
    }

    /// Fast predicate equivalent to `self.can_attack_piece(at, unit)` when caller already holds
    /// `st` from `unsticky_stats_at(at)` or `effective_stats_at(at)`.
    #[inline]
    pub fn can_attack_with_stats(&self, at: u8, st: &UnitStats) -> bool {
        let p = self.pstate[at as usize];
        if p & EXHAUSTED != 0 || (st.lumbering && p & MOVED != 0) {
            return false;
        }
        match st.attack {
            Attack::Damage(0) => false,
            Attack::Damage(d) if st.flurry => d > damage_of(p),
            Attack::Damage(_) => p & ATTACKED == 0,
            Attack::Unsummon(k) => {
                if k > 1 {
                    k > damage_of(p)
                } else {
                    p & ATTACKED == 0
                }
            }
        }
    }

    /// Remaining kill-damage active-side `unit` at `at` can deal to enemy `target_unit`
    /// across its remaining attack capacity this turn (0 for unsummon vs non-persistent).
    /// Prefer [`Self::remaining_kill_damage_against_cell`] when `target_cell` is known.
    #[inline]
    pub fn remaining_kill_damage_against(&self, at: u8, unit: Unit, target_unit: Unit) -> u8 {
        let cap = self.remaining_attack_capacity(at, unit);
        if cap == 0 {
            return 0;
        }
        let side = self.piece_at(at).map_or(self.side, |(s, _)| s);
        let st = if self.piece_at(at).is_some() {
            self.unsticky_stats_at(at)
        } else {
            self.stats_for(side, unit)
        };
        match st.attack {
            Attack::Damage(0) => 0,
            Attack::Damage(_) if st.flurry => cap,
            Attack::Damage(d) => d,
            Attack::Unsummon(_) => {
                if self.stats_for(1 - side, target_unit).persistent {
                    cap
                } else {
                    0
                }
            }
        }
    }

    /// Cell-aware version of [`Self::remaining_kill_damage_against`], honoring both
    /// attacker debuffs and defender `Persistent` durations on `target_cell`.
    #[inline]
    pub fn remaining_kill_damage_against_cell(&self, at: u8, target_cell: u8) -> u8 {
        let Some((_, unit)) = self.piece_at(at) else {
            return 0;
        };
        let cap = self.remaining_attack_capacity(at, unit);
        if cap == 0 {
            return 0;
        }
        let st = self.unsticky_stats_at(at);
        match st.attack {
            Attack::Damage(0) => 0,
            Attack::Damage(_) if st.flurry => cap,
            Attack::Damage(d) => d,
            Attack::Unsummon(_) => {
                if self.effective_persistent_at(target_cell) {
                    cap
                } else {
                    0
                }
            }
        }
    }

    /// True if the piece on `i` may still move this turn.
    #[inline]
    /// The attack phase's moves and attacks in [`Minions::legal_moves`]'s order with those the caller rejects left out
    /// (`keep_move(from, to)`, `keep_attack(to)`), then every short cycle, and no `EndPhase`. Not for terminal
    /// positions or the spawn phase (the caller checks). The exact witness search spent ~5% of self-play CPU listing
    /// moves it then dropped (2026-11-04).
    pub(crate) fn attack_moves_filtered(
        &self,
        keep_move: impl Fn(u8, u8) -> bool,
        keep_attack: impl Fn(u8) -> bool,
        out: &mut Vec<MinionsMove>,
    ) {
        let side = self.side;
        let (enemies, empty) = (self.side_bb(1 - side), self.empty_bb());
        for i in cells(self.side_bb(side)) {
            if self.can_move_piece(i) {
                for to in cells(self.move_target_bb_in(i, enemies, empty)) {
                    if keep_move(i, to) {
                        out.push(MinionsMove::Move { from: i, to });
                    }
                }
            }
            let (_, unit) = self.piece_at(i).expect("own unit");
            if self.can_attack_piece(i, unit) {
                let near = enemies & attack_ring(i, self.unsticky_stats_at(i).range);
                for to in cells(near) {
                    if keep_attack(to) && !self.is_force_backed(to) && self.taunt_allows(i, to) {
                        out.push(MinionsMove::Attack { from: i, to });
                    }
                }
            }
        }
        self.push_short_cycles(out);
    }

    pub fn can_move_piece(&self, i: u8) -> bool {
        let p = self.pstate[i as usize];
        p & (MOVED | EXHAUSTED | ATTACKED) == 0
    }

    /// True if `i` holds a friendly non-necromancer minion that may be exiled
    /// (sacrifice: legal in either phase, regardless of `MOVED`/`ATTACKED`/`EXHAUSTED`).
    #[inline]
    pub fn can_exile_piece(&self, i: u8) -> bool {
        (i as usize) < NUM_CELLS
            && matches!(
                self.piece_at(i),
                Some((s, u)) if s == self.side && !self.stats_for(s, u).necromancer
            )
    }

    /// True if the piece on `i` may still attack this turn. `lumbering` units
    /// that have already moved cannot; `flurry` / `Unsummon(k >= 2)` units remain
    /// able to attack while `remaining_attack_capacity(i, unit) > 0`.
    #[inline]
    pub fn can_attack_piece(&self, i: u8, unit: Unit) -> bool {
        self.remaining_attack_capacity(i, unit) > 0
    }

    /// Enemy pieces a piece at `from` may attack right now.
    pub fn attack_targets(&self, from: u8) -> Vec<u8> {
        let Some((side, unit)) = self.piece_at(from) else {
            return Vec::new();
        };
        if !self.can_attack_piece(from, unit) {
            return Vec::new();
        }
        let near = self.side_bb(1 - side) & attack_ring(from, self.unsticky_stats_at(from).range);
        let mut out = Vec::with_capacity(near.count_ones() as usize);
        for to in cells(near) {
            if !self.is_force_backed(to) && self.taunt_allows(from, to) {
                out.push(to);
            }
        }
        out
    }

    /// Debug render: `y` descending so the second player is at the top, rows
    /// indented to show the rhombus's lean (`+y` runs up and to the right).
    /// Uppercase = first player, `$` = an empty graveyard.
    pub fn render(&self) -> String {
        let mut s = String::new();
        for y in (0..MAP_N).rev() {
            s.push_str(&format!("{y} "));
            for _ in 0..y {
                s.push(' ');
            }
            for x in 0..MAP_N {
                let i = (y * MAP_N + x) as usize;
                let c = self.cells[i];
                let ch = if c == 0 {
                    if has(self.graveyards, i as u8) {
                        '$'
                    } else if has(self.water, i as u8) {
                        '~'
                    } else {
                        '.'
                    }
                } else {
                    let u = self.stats_for(cell_side(c), cell_unit(c)).ch;
                    if cell_side(c) == 0 {
                        u
                    } else {
                        u.to_ascii_lowercase()
                    }
                };
                s.push(ch);
                s.push(' ');
            }
            s.push('\n');
        }
        s.push_str(&format!(
            "side={} phase={} turn={} money={:?} gy={}:{}\n",
            if self.side == 0 { "first" } else { "second" },
            if self.phase == PHASE_ATTACK {
                "attack"
            } else {
                "spawn"
            },
            self.turn,
            self.money,
            self.graveyards_held(0),
            self.graveyards_held(1),
        ));
        s
    }
}

// ── Moves ─────────────────────────────────────────────────────────────────────

/// Longest cyclic move. The rules have no limit; this one only sizes
/// [`MinionsMove::Cycle`] (a ring of more than 16 friendly units, each
/// stepping into the next one's cell, does not happen on a 7x7 board).
pub const MAX_CYCLE: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MinionsMove {
    /// Attack phase: walk a piece to an empty cell within its speed.
    Move { from: u8, to: u8 },
    /// Attack phase: the cyclic move. The unit on `cells[i]` moves to
    /// `cells[i + 1]`, the last one to `cells[0]`, all at once (two cells: a
    /// swap). Each must be the mover's own, free to move, and able to reach
    /// its destination within its speed (friends are passable, as always).
    /// [`Minions::legal_moves`] lists cycles of two and three units only (the
    /// number of longer ones grows exponentially); [`Minions::is_legal`] and
    /// `apply` take any length up to [`MAX_CYCLE`].
    Cycle { cells: [u8; MAX_CYCLE], len: u8 },
    /// Attack phase: strike an enemy within range (for `flurry`, deals
    /// `min(remaining_dmg, target_remaining_hp)`; for `k*`, spends 1 star).
    Attack { from: u8, to: u8 },
    /// Attack phase: deal an explicit damage amount (`1..=remaining_dmg`) from
    /// a `flurry` damage attacker to an enemy within range.
    AttackSplit { from: u8, to: u8, dmg: u8 },
    /// Any phase / turn: pay a unit's cost to put it in reinforcements.
    Buy(Unit),
    /// Spawn phase: place a reinforcement next to one of your spawners.
    Spawn { unit: Unit, at: u8 },
    /// Close the current phase: attack → spawn, spawn → end of turn. On a
    /// spawn-locked opening turn there is no spawn phase, so this ends it.
    EndPhase,
    /// Resign the current board: collect graveyard income, award a board point
    /// to the opponent, and either end the match or reset the board with the
    /// opponent opening.
    Resign,
    /// Any phase: sacrifice a friendly non-necromancer minion ($0 rebate, not
    /// returned to reinforcements, immediately vacating `at`).
    Exile { at: u8 },
    /// Start of a player's first turn on a reset board (`necro_pick_pending[side]`):
    /// select an unused advanced Necromancer slot (`0..6` spell-less, `0..7` Wave-1 spells).
    PickNecro(u8),
    /// Spell Era: cast 0/1-target `spell` from hand (`target = cell` for 1-target spells,
    /// `NO_CELL` for global spells like `Drain` and `ManaWell`).
    CastSpell { spell: SpellId, target: u8 },
    /// Spell Era: cast 2-target `spell` from hand (`Reposition`/`Retreat`: `(minion, dst)`,
    /// `Portal`: `(minion1, minion2)`, `RaiseZombie`: `(anchor, dst)`,
    /// `Firestorm`/`Earthquake`/`Flood`/`Whirlwind`: `(anchor, dst)`). Wire tag `13`.
    CastSpell2 {
        spell: SpellId,
        target: u8,
        target2: u8,
    },
    /// Spell Era Wave 3: native `terrain_spawn` action (`via_spell = false`, 0 cards, 0 mana).
    /// Wire tag `14`.
    SpawnTerrain { unit: u8, terrain: u8, dst: u8 },
    /// Spell Era Wave 3: cast 3-arg `spell` from hand (`Terraform`: `(anchor, dst, terrain_kind)`).
    /// Wire tag `15`.
    CastSpell3 {
        spell: SpellId,
        target: u8,
        target2: u8,
        arg: u8,
    },
    /// Spell Era: voluntarily discard a non-cantrip `spell` from hand for `+1` mana.
    DiscardSpell { spell: SpellId },
    /// Spell Era: pick one of the two 1-of-2 offered spells (`idx = 0` keeps `offered.0`,
    /// `idx = 1` keeps `offered.1`), settling any residual mana debt first and closing the turn's actions.
    PickSpell { idx: u8 },
}

impl MinionsMove {
    /// The cyclic move through `cells` (2..=[`MAX_CYCLE`] of them).
    pub fn cycle(cells: &[u8]) -> Self {
        assert!(
            (2..=MAX_CYCLE).contains(&cells.len()),
            "cycle of {} cells",
            cells.len()
        );
        let mut c = [0u8; MAX_CYCLE];
        c[..cells.len()].copy_from_slice(cells);
        MinionsMove::Cycle {
            cells: c,
            len: cells.len() as u8,
        }
    }

    /// A cyclic move's cells, in order (empty for any other move).
    pub fn cycle_cells(&self) -> &[u8] {
        match self {
            MinionsMove::Cycle { cells, len } => &cells[..*len as usize],
            _ => &[],
        }
    }

    /// Every (origin, destination) this action moves a unit along: one for a
    /// move, one per member for a cycle, none otherwise.
    pub fn relocations(&self) -> impl Iterator<Item = (u8, u8)> + '_ {
        let (single, cyc): (Option<(u8, u8)>, &[u8]) = match self {
            MinionsMove::Move { from, to } => (Some((*from, *to)), &[]),
            _ => (None, self.cycle_cells()),
        };
        single
            .into_iter()
            .chain((0..cyc.len()).map(move |i| (cyc[i], cyc[(i + 1) % cyc.len()])))
    }

    /// The same action on the board rotated 180° ([`MinionsState::rotated`]).
    pub fn rotated(&self) -> Self {
        let r = |c: u8| rot(c as usize) as u8;
        match *self {
            MinionsMove::Cycle { mut cells, len } => {
                for c in &mut cells[..len as usize] {
                    *c = r(*c);
                }
                MinionsMove::Cycle { cells, len }
            }
            MinionsMove::Move { from, to } => MinionsMove::Move {
                from: r(from),
                to: r(to),
            },
            MinionsMove::Attack { from, to } => MinionsMove::Attack {
                from: r(from),
                to: r(to),
            },
            MinionsMove::AttackSplit { from, to, dmg } => MinionsMove::AttackSplit {
                from: r(from),
                to: r(to),
                dmg,
            },
            MinionsMove::Spawn { unit, at } => MinionsMove::Spawn { unit, at: r(at) },
            MinionsMove::Buy(u) => MinionsMove::Buy(u),
            MinionsMove::EndPhase => MinionsMove::EndPhase,
            MinionsMove::Resign => MinionsMove::Resign,
            MinionsMove::Exile { at } => MinionsMove::Exile { at: r(at) },
            MinionsMove::PickNecro(slot) => MinionsMove::PickNecro(slot),
            MinionsMove::CastSpell { spell, target } => MinionsMove::CastSpell {
                spell,
                target: if target == NO_CELL || (target as usize) >= NUM_CELLS {
                    target
                } else {
                    r(target)
                },
            },
            MinionsMove::CastSpell2 {
                spell,
                target,
                target2,
            } => MinionsMove::CastSpell2 {
                spell,
                target: if target == NO_CELL || (target as usize) >= NUM_CELLS {
                    target
                } else {
                    r(target)
                },
                target2: if target2 == NO_CELL || (target2 as usize) >= NUM_CELLS {
                    target2
                } else {
                    r(target2)
                },
            },
            MinionsMove::SpawnTerrain { unit, terrain, dst } => MinionsMove::SpawnTerrain {
                unit: if unit == NO_CELL || (unit as usize) >= NUM_CELLS {
                    unit
                } else {
                    r(unit)
                },
                terrain,
                dst: if dst == NO_CELL || (dst as usize) >= NUM_CELLS {
                    dst
                } else {
                    r(dst)
                },
            },
            MinionsMove::CastSpell3 {
                spell,
                target,
                target2,
                arg,
            } => MinionsMove::CastSpell3 {
                spell,
                target: if target == NO_CELL || (target as usize) >= NUM_CELLS {
                    target
                } else {
                    r(target)
                },
                target2: if target2 == NO_CELL || (target2 as usize) >= NUM_CELLS {
                    target2
                } else {
                    r(target2)
                },
                arg,
            },
            MinionsMove::DiscardSpell { spell } => MinionsMove::DiscardSpell { spell },
            MinionsMove::PickSpell { idx } => MinionsMove::PickSpell { idx },
        }
    }
}

impl Display for MinionsMove {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            MinionsMove::Move { from, to } => {
                write!(f, "move {}{}", cell_name(*from), cell_name(*to))
            }
            MinionsMove::Cycle { .. } => {
                write!(f, "cycle")?;
                for &c in self.cycle_cells() {
                    write!(f, " {}", cell_name(c))?;
                }
                Ok(())
            }
            MinionsMove::Attack { from, to } => {
                write!(f, "attack {}{}", cell_name(*from), cell_name(*to))
            }
            MinionsMove::AttackSplit { from, to, dmg } => {
                write!(f, "attack {}{} ({dmg})", cell_name(*from), cell_name(*to))
            }
            MinionsMove::Buy(u) => write!(f, "buy {}", u.fallback_name()),
            MinionsMove::Spawn { unit, at } => {
                write!(f, "spawn {} {}", unit.fallback_name(), cell_name(*at))
            }
            MinionsMove::EndPhase => write!(f, "end"),
            MinionsMove::Resign => write!(f, "resign"),
            MinionsMove::Exile { at } => write!(f, "exile {}", cell_name(*at)),
            MinionsMove::PickNecro(slot) => {
                let name = ADV_NECRO_FULL_NAMES
                    .get(*slot as usize)
                    .copied()
                    .unwrap_or("?");
                write!(f, "pick_necro {name}")
            }
            MinionsMove::CastSpell { spell, target } => {
                if *target == NO_CELL {
                    write!(f, "cast {spell}")
                } else {
                    write!(f, "cast {spell} {}", cell_name(*target))
                }
            }
            MinionsMove::CastSpell2 {
                spell,
                target,
                target2,
            } => {
                if *spell == SpellId::WildCard && *target2 == WILD_CARD_MODE_DAMAGE {
                    write!(f, "cast2 {spell} {} damage", cell_name(*target))
                } else if *spell == SpellId::WildCard && *target2 == WILD_CARD_MODE_UNSUMMON {
                    write!(f, "cast2 {spell} {} unsummon", cell_name(*target))
                } else {
                    write!(
                        f,
                        "cast2 {spell} {} {}",
                        cell_name(*target),
                        cell_name(*target2)
                    )
                }
            }
            MinionsMove::SpawnTerrain { unit, terrain, dst } => {
                let tname = TerrainKind::from_u8(*terrain).map_or("?", TerrainKind::name);
                write!(f, "spawn_terrain {tname} {} {}", cell_name(*unit), cell_name(*dst))
            }
            MinionsMove::CastSpell3 {
                spell,
                target,
                target2,
                arg,
            } => write!(
                f,
                "cast3 {spell} {} {} {}",
                cell_name(*target),
                cell_name(*target2),
                arg
            ),
            MinionsMove::DiscardSpell { spell } => write!(f, "discard {spell}"),
            MinionsMove::PickSpell { idx } => write!(f, "pick_spell {idx}"),
        }
    }
}

// ── Rules ─────────────────────────────────────────────────────────────────────

pub struct Minions;

impl Minions {
    /// Resolve one attack. Mirrors `minions-python`'s `attack_unit` (handling normal,
    /// `flurry` with default or explicit split damage, `Unsummon(k)` stars, and Wave-4
    /// `CriticalHit` + `last_attack_target`), using effective on-board stats (`effective_stats_at`)
    /// and exact `u16` damage (`dmg_hi`).
    fn resolve_attack(state: &mut MinionsState, from: u8, to: u8, explicit_dmg: Option<u8>) {
        let raw_from = state.cells[from as usize];
        let raw_to = state.cells[to as usize];
        if raw_from == 0 {
            empty_cell_panic_cold("resolve_attack(attacker)");
        }
        if raw_to == 0 {
            empty_cell_panic_cold("resolve_attack(target)");
        }
        let att_side = cell_side(raw_from);
        let def_side = cell_side(raw_to);
        let def_unit = cell_unit(raw_to);
        let att_stats = state.unsticky_stats_at(from);
        let def_defense = state.effective_defense_at(to);
        let def_persistent = state.effective_persistent_at(to);

        let has_crit = if state.spells_enabled {
            if let Some(sp) = state.spells.as_deref_mut() {
                let cs = &mut sp.crit_stacks[to as usize];
                if *cs > 0 {
                    *cs -= 1;
                    true
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };

        let prev_p = state.pstate[from as usize];
        // `#1617 M1.3`: widen `damage` to `u16` so `d >= 128` doubled by `CriticalHit` never
        // overflows `u8`, while Flurry `spent` increments by pre-doubled `spend: u8`.
        let (damage, bounce, next_att_p): (u16, bool, u8) = match att_stats.attack {
            Attack::Damage(d) if att_stats.flurry => {
                let spent = damage_of(prev_p);
                let rem = d.saturating_sub(spent);
                let tgt_rem_hp = def_defense.saturating_sub(state.damage_on(to));
                let needed = if has_crit {
                    tgt_rem_hp.div_ceil(2)
                } else {
                    tgt_rem_hp
                };
                let spend = explicit_dmg.unwrap_or_else(|| (u16::from(rem).min(needed)) as u8);
                debug_assert!(spend >= 1 && spend <= rem);
                let deal = if has_crit {
                    u16::from(spend) * 2
                } else {
                    u16::from(spend)
                };
                (deal, false, with_damage(prev_p | ATTACKED, spent + spend))
            }
            Attack::Damage(d) => {
                debug_assert!(explicit_dmg.is_none() && d > 0);
                let deal = if has_crit {
                    u16::from(d) * 2
                } else {
                    u16::from(d)
                };
                (deal, false, prev_p | ATTACKED)
            }
            // Persistent units shrug off unsummon for 1 damage per star (2 with `CriticalHit`).
            Attack::Unsummon(k) => {
                debug_assert!(explicit_dmg.is_none());
                let next_p = if k > 1 {
                    let spent = damage_of(prev_p);
                    debug_assert!(spent < k);
                    with_damage(prev_p | ATTACKED, spent + 1)
                } else {
                    prev_p | ATTACKED
                };
                if def_persistent {
                    (if has_crit { 2 } else { 1 }, false, next_p)
                } else {
                    (0, true, next_p)
                }
            }
        };
        state.pstate[from as usize] = next_att_p;
        // `#1617 M1.3`: record `last_attack_target[from] = to` BEFORE `clear_cell_spell_state(to)`
        // so lethal/unsummon removals sweep `last_attack_target[from]` back to `NO_CELL`.
        // Gate on Wave-4+ spells (`active_mask & !WAVE3_SPELL_MASK != 0`) so Wave 1-3 mid-turn
        // hashes and V8 wire roundtrips stay 100% bit-identical (`#1617 M1.4`).
        // Wave 5 `Absorb` (`game.py:7724-7806`): negates damage/unsummon AFTER spending
        // attacker budget, setting `ATTACKED`, consuming 1 `CriticalHit`, and updating
        // `last_attack_target`.
        if state.spells_enabled {
            if let Some(sp) = state.spells.as_deref_mut() {
                if (sp.cold.active_mask & !WAVE3_SPELL_MASK) != 0 {
                    sp.last_attack_target[from as usize] = to;
                }
                if sp.has_any_dur && sp.unit_durs[to as usize].pop_absorb() {
                    sp.refresh_has_any_dur();
                    return;
                }
            }
        }

        if bounce {
            if !state.destroy_doomed_leaving_unit(to) {
                state.cells[to as usize] = 0;
                state.pstate[to as usize] = 0;
                state.clear_cell_spell_state(to);
                let slot = def_unit
                    .reinforcement_slot()
                    .expect("necromancers are persistent");
                state.reinforcements[def_side as usize][slot] += 1;
            }
            return;
        }

        let total = state.damage_on(to).saturating_add(damage);
        if total < def_defense {
            state.set_damage_on(to, total);
            return;
        }

        state.kill_unit_in_place(to, att_side);
    }

    /// Apply direct spell damage to an enemy minion at `enemy` (Cat 1a `Fester`/`Dismember`
    /// and Cat 1c `Cleave`/`Sunder`), routing lethal damage through `kill_unit_in_place`
    /// (`SoulCatcher` -> `Undying` -> rebate).
    fn apply_spell_enemy_damage(state: &mut MinionsState, enemy: u8, dmg: u16) {
        let def = state.effective_defense_at(enemy);
        let total = state.damage_on(enemy).saturating_add(dmg);
        if total < def {
            state.set_damage_on(enemy, total);
        } else {
            let killer = state.side;
            state.kill_unit_in_place(enemy, killer);
        }
    }

    /// Apply spell unsummon to an enemy minion at `enemy` (Cat 1a `Unsummon` with
    /// `persistent_damage = 1`, or Cat 1c `IntoTheVoid`/`UnholyMight` with `1` or `2`),
    /// routing non-persistent leave-play through `destroy_doomed_leaving_unit`.
    fn apply_spell_enemy_unsummon(state: &mut MinionsState, enemy: u8, persistent_damage: u16) {
        let (def_side, def_unit) = state.piece_at(enemy).expect("enemy minion exists");
        if state.effective_persistent_at(enemy) {
            Self::apply_spell_enemy_damage(state, enemy, persistent_damage);
        } else if !state.destroy_doomed_leaving_unit(enemy) {
            state.cells[enemy as usize] = 0;
            state.pstate[enemy as usize] = 0;
            state.clear_cell_spell_state(enemy);
            let slot = def_unit
                .reinforcement_slot()
                .expect("enemy minion has reinforcement slot");
            state.reinforcements[def_side as usize][slot] += 1;
        }
    }

    /// Check legality of `MinionsMove::CastSpell { spell, target }` (excluding terminal/necro-pick checks).
    pub fn can_cast_spell(state: &MinionsState, spell: SpellId, target: u8) -> bool {
        if !state.spells_enabled {
            return false;
        }
        let Some(sp) = state.spells.as_deref() else {
            return false;
        };
        let c = &sp.cold;
        if (c.active_mask & spell.bit()) == 0 {
            return false;
        }
        let me = state.side;
        if c.hands[me as usize][spell.index()] == 0 {
            return false;
        }
        // M9: dispatch `spell.is_cat3()` BEFORE `spell.is_friendly_target()` so `Spawn`/`LesserSpawn`
        // enforce `!EXHAUSTED` / `banner_count_at < 3` and never fall through to Cat 4a duration logic.
        let ward_surcharge: i32 = if spell.is_cat3() {
            if (target as usize) >= NUM_CELLS {
                return false;
            }
            let Some((sd, u)) = state.piece_at(target) else {
                return false;
            };
            if sd != me || (state.pstate[target as usize] & EXHAUSTED) != 0 {
                return false;
            }
            match spell {
                SpellId::Spawn => {
                    if state.stats_for(sd, u).necromancer {
                        return false;
                    }
                    0
                }
                SpellId::LesserSpawn => {
                    if state.stats_for(sd, u).necromancer
                        || state.banner_count_at(target as usize) >= 3
                        || (sp.n_spawn_grants as usize) >= MAX_SPAWN_GRANTS
                    {
                        return false;
                    }
                    0
                }
                SpellId::Farspawn => {
                    if state.banner_count_at(target as usize) >= 3
                        || (sp.n_spawn_grants as usize) >= MAX_SPAWN_GRANTS
                    {
                        return false;
                    }
                    0
                }
                _ => return false,
            }
        } else if spell.is_friendly_target() {
            if (target as usize) >= NUM_CELLS {
                return false;
            }
            let Some((sd, u)) = state.piece_at(target) else {
                return false;
            };
            // `_target_minion` (`game.py:7857`) rejects Necromancers for all Cat 4a/4c spells.
            if sd != me || state.stats_for(sd, u).necromancer {
                return false;
            }
            if spell.is_banner() && state.banner_count_at(target as usize) >= 3 {
                return false;
            }
            0
        } else if spell.is_enemy_target() {
            if (target as usize) >= NUM_CELLS {
                return false;
            }
            let Some((sd, u)) = state.piece_at(target) else {
                return false;
            };
            if sd == me || state.stats_for(sd, u).necromancer {
                return false;
            }
            match spell {
                SpellId::Fester | SpellId::Dismember | SpellId::Unsummon => {
                    if state.damage_on(target) == 0 {
                        return false;
                    }
                }
                SpellId::CriticalHit => {}
                SpellId::UnholyMight => {
                    let Some(necro) = state.necro_cell(me) else {
                        return false;
                    };
                    if (state.pstate[necro as usize] & ATTACKED) == 0 {
                        return false;
                    }
                    let nst = state.unsticky_stats_at(necro);
                    if nst.attack == Attack::Damage(0) {
                        return false;
                    }
                    // `game.py:8533, 8535 -> 8711, 8718`: hardcoded `dist <= 1` AND
                    // `dist <= eff_range(necro)` AND `necro.last_attack_target != target`.
                    let d = dist(necro, target);
                    if d > 1 || d > u32::from(nst.range) {
                        return false;
                    }
                    if sp.last_attack_target[necro as usize] == target {
                        return false;
                    }
                    if has(sp.force_backed, target) {
                        return false;
                    }
                }
                SpellId::WingClip => {
                    if has(state.water, target) || state.terrain_at(target).is_some() {
                        return false;
                    }
                }
                SpellId::ImpendingDoom => {
                    if state.damage_on(target) == 0 || state.banner_count_at(target as usize) >= 3 {
                        return false;
                    }
                }
                _ => {}
            }
            i32::from(state.effective_ward_at(target))
        } else if spell.is_global() {
            if target != NO_CELL {
                return false;
            }
            0
        } else if spell == SpellId::Normalize {
            if (target as usize) >= NUM_CELLS || state.terrain_at(target).is_none() {
                return false;
            }
            0
        } else if spell == SpellId::Blockade {
            if (target as usize) >= NUM_CELLS
                || !state.is_empty_plain(target)
                || has(sp.all_blockades(), target)
            {
                return false;
            }
            let adj_friendly = dilate(bit(target)) & state.side_bb(me);
            let has_ready_adj = cells(adj_friendly).any(|c| (state.pstate[c as usize] & EXHAUSTED) == 0);
            if !has_ready_adj {
                return false;
            }
            0
        } else if spell == SpellId::Trap {
            // Canonical lethal Trap (`#1602` & `#1618 M1.2`): legal ONLY when `damage + 1 >= eff_def`.
            if (target as usize) >= NUM_CELLS {
                return false;
            }
            let Some((sd, u)) = state.piece_at(target) else {
                return false;
            };
            if sd == me || state.stats_for(sd, u).necromancer || state.damage_on(target) == 0 {
                return false;
            }
            let eff = state.effective_stats_at(target);
            if state.damage_on(target).saturating_add(1) < eff.defense {
                return false;
            }
            i32::from(eff.ward)
        } else {
            return false;
        };

        let rem_cards = i32::from(c.hand_size(me).saturating_sub(1));
        let cantrip_gain = if spell.is_cantrip() { 1 } else { 0 };
        let cost = if state.side_has_inf_mana(me) {
            0
        } else {
            i32::from(spell.mana_cost()) + ward_surcharge
        };
        let mana_after = i32::from(sp.mana) + cantrip_gain - cost;
        mana_after >= -rem_cards
    }

    /// Check legality of `MinionsMove::CastSpell2 { spell, target, target2 }` (excluding terminal/necro-pick checks).
    pub fn can_cast_spell2(
        state: &MinionsState,
        spell: SpellId,
        target: u8,
        target2: u8,
    ) -> bool {
        if !state.spells_enabled {
            return false;
        }
        let Some(sp) = state.spells.as_deref() else {
            return false;
        };
        let c = &sp.cold;
        if (c.active_mask & spell.bit()) == 0 {
            return false;
        }
        let me = state.side;
        if c.hands[me as usize][spell.index()] == 0 {
            return false;
        }
        if (target as usize) >= NUM_CELLS {
            return false;
        }
        let ward_surcharge: i32 = match spell {
            SpellId::Cleave | SpellId::Sunder | SpellId::IntoTheVoid => {
                if (target2 as usize) >= NUM_CELLS {
                    return false;
                }
                let Some((sd1, u1)) = state.piece_at(target) else {
                    return false;
                };
                let Some((sd2, u2)) = state.piece_at(target2) else {
                    return false;
                };
                if sd1 != me
                    || state.stats_for(sd1, u1).necromancer
                    || sd2 == me
                    || state.stats_for(sd2, u2).necromancer
                {
                    return false;
                }
                // `game.py:8705-8719` @ `b84a5f0`: checks `eff_atk != 0`, `ATTACKED`,
                // `last_attack_target != enemy`, `!force_backed`, `dist <= eff_range` (omits `!EXHAUSTED`).
                if (state.pstate[target as usize] & ATTACKED) == 0 {
                    return false;
                }
                if sp.last_attack_target[target as usize] == target2 {
                    return false;
                }
                if has(sp.force_backed, target2) {
                    return false;
                }
                if !state.taunt_allows(target, target2) {
                    return false;
                }
                let src_st = state.unsticky_stats_at(target);
                if src_st.attack == Attack::Damage(0)
                    || dist(target, target2) > u32::from(src_st.range)
                {
                    return false;
                }
                i32::from(state.effective_ward_at(target2))
            }
            SpellId::Stumble | SpellId::DoubleStumble | SpellId::ForceBack => {
                if (target2 as usize) >= NUM_CELLS {
                    return false;
                }
                let Some((sd, u)) = state.piece_at(target) else {
                    return false;
                };
                if sd == me || state.stats_for(sd, u).necromancer || state.damage_on(target) == 0 {
                    return false;
                }
                if state.cells[target2 as usize] != 0 {
                    return false;
                }
                let d = dist(target, target2);
                let max_d = if spell == SpellId::DoubleStumble {
                    2
                } else {
                    1
                };
                if d == 0 || d > max_d {
                    return false;
                }
                let eff = state.effective_stats_at(target);
                if has(state.blocked_enter_bb_for_stats(&eff), target2) {
                    return false;
                }
                i32::from(eff.ward)
            }
            SpellId::WildCard => {
                let Some((sd, u)) = state.piece_at(target) else {
                    return false;
                };
                if sd == me || state.stats_for(sd, u).necromancer || state.damage_on(target) == 0 {
                    return false;
                }
                let eff = state.effective_stats_at(target);
                if target2 != WILD_CARD_MODE_DAMAGE && target2 != WILD_CARD_MODE_UNSUMMON {
                    if (target2 as usize) >= NUM_CELLS {
                        return false;
                    }
                    if state.cells[target2 as usize] != 0 || dist(target, target2) != 1 {
                        return false;
                    }
                    if has(state.blocked_enter_bb_for_stats(&eff), target2) {
                        return false;
                    }
                }
                i32::from(eff.ward)
            }
            SpellId::Trap => {
                // Canonical non-lethal Trap (`#1602` & `#1618 M1.2`): legal ONLY when `damage + 1 < eff_def`.
                if (target2 as usize) >= NUM_CELLS {
                    return false;
                }
                let Some((sd, u)) = state.piece_at(target) else {
                    return false;
                };
                if sd == me || state.stats_for(sd, u).necromancer || state.damage_on(target) == 0 {
                    return false;
                }
                let eff = state.effective_stats_at(target);
                if state.damage_on(target).saturating_add(1) >= eff.defense {
                    return false;
                }
                if state.cells[target2 as usize] != 0 || dist(target, target2) != 1 {
                    return false;
                }
                if has(state.blocked_enter_bb_for_stats(&eff), target2) {
                    return false;
                }
                i32::from(eff.ward)
            }
            SpellId::Reposition | SpellId::Retreat => {
                if (target2 as usize) >= NUM_CELLS {
                    return false;
                }
                let Some((sd, u)) = state.piece_at(target) else {
                    return false;
                };
                if sd != me || state.stats_for(sd, u).necromancer {
                    return false;
                }
                if spell == SpellId::Retreat && (state.pstate[target as usize] & ATTACKED) == 0 {
                    return false;
                }
                if state.cells[target2 as usize] != 0 || dist(target, target2) != 1 {
                    return false;
                }
                let eff = state.effective_stats_at(target);
                if has(state.blocked_enter_bb_for_stats(&eff), target2) {
                    return false;
                }
                0
            }
            SpellId::Portal => {
                if (target2 as usize) >= NUM_CELLS || target == target2 {
                    return false;
                }
                let Some((sd1, u1)) = state.piece_at(target) else {
                    return false;
                };
                let Some((sd2, u2)) = state.piece_at(target2) else {
                    return false;
                };
                if sd1 != me
                    || sd2 != me
                    || state.stats_for(sd1, u1).necromancer
                    || state.stats_for(sd2, u2).necromancer
                {
                    return false;
                }
                let eff1 = state.effective_stats_at(target);
                let eff2 = state.effective_stats_at(target2);
                if has(state.blocked_enter_bb_for_stats(&eff1), target2)
                    || has(state.blocked_enter_bb_for_stats(&eff2), target)
                {
                    return false;
                }
                0
            }
            SpellId::RaiseZombie => {
                if (target2 as usize) >= NUM_CELLS || state.spawn_locked {
                    return false;
                }
                let Some((sd, u)) = state.piece_at(target) else {
                    return false;
                };
                if sd != me
                    || state.stats_for(sd, u).necromancer
                    || (state.pstate[target as usize] & EXHAUSTED) != 0
                {
                    return false;
                }
                if state.cells[target2 as usize] != 0 || !state.can_spawn_at(Unit::ZOMBIE, target2)
                {
                    return false;
                }
                match dist(target, target2) {
                    1 => {}
                    2 => {
                        if !sp
                            .spawn_grants_slice()
                            .iter()
                            .any(|g| g.cell == target && g.reach >= 2)
                        {
                            return false;
                        }
                    }
                    _ => return false,
                }
                0
            }
            SpellId::Firestorm | SpellId::Earthquake | SpellId::Flood | SpellId::Whirlwind => {
                if (target2 as usize) >= NUM_CELLS {
                    return false;
                }
                let Some((sd, _)) = state.piece_at(target) else {
                    return false;
                };
                if sd != me || (state.pstate[target as usize] & EXHAUSTED) != 0 {
                    return false;
                }
                if dist(target, target2) != 1 || !state.is_empty_plain(target2) {
                    return false;
                }
                0
            }
            _ => return false,
        };
        let rem_cards = i32::from(c.hand_size(me).saturating_sub(1));
        let cantrip_gain = if spell.is_cantrip() { 1 } else { 0 };
        let cost = if state.side_has_inf_mana(me) {
            0
        } else {
            i32::from(spell.mana_cost()) + ward_surcharge
        };
        let mana_after = i32::from(sp.mana) + cantrip_gain - cost;
        mana_after >= -rem_cards
    }

    /// Check legality of `MinionsMove::CastSpell3 { spell, target, target2, arg }`
    /// (`Terraform`: `target = anchor`, `target2 = dst`, `arg = terrain_kind 0..4`).
    pub fn can_cast_spell3(
        state: &MinionsState,
        spell: SpellId,
        target: u8,
        target2: u8,
        arg: u8,
    ) -> bool {
        if !state.spells_enabled {
            return false;
        }
        if spell != SpellId::Terraform {
            return false;
        }
        let Some(sp) = state.spells.as_deref() else {
            return false;
        };
        let c = &sp.cold;
        if (c.active_mask & spell.bit()) == 0 {
            return false;
        }
        let me = state.side;
        if c.hands[me as usize][spell.index()] == 0 {
            return false;
        }
        if (target as usize) >= NUM_CELLS
            || (target2 as usize) >= NUM_CELLS
            || TerrainKind::from_u8(arg).is_none()
        {
            return false;
        }
        let Some((sd, _)) = state.piece_at(target) else {
            return false;
        };
        if (state.pstate[target as usize] & EXHAUSTED) != 0 {
            return false;
        }
        if dist(target, target2) != 1 || !state.is_empty_plain(target2) {
            return false;
        }
        let ward_surcharge = if sd != me {
            i32::from(state.effective_stats_at(target).ward)
        } else {
            0
        };
        let rem_cards = i32::from(c.hand_size(me).saturating_sub(1));
        let cantrip_gain = if spell.is_cantrip() { 1 } else { 0 };
        let cost = if state.side_has_inf_mana(me) {
            0
        } else {
            i32::from(spell.mana_cost()) + ward_surcharge
        };
        let mana_after = i32::from(sp.mana) + cantrip_gain - cost;
        mana_after >= -rem_cards
    }

    /// Check legality of native `MinionsMove::SpawnTerrain { unit, terrain, dst }`
    /// (`via_spell = false`, 0 cards, 0 mana, enforcing E8 `NECRO_TERRAIN` selection-turn ban).
    pub fn can_spawn_terrain(state: &MinionsState, unit: u8, terrain: u8, dst: u8) -> bool {
        if !state.spells_enabled {
            return false;
        }
        let Some(sp) = state.spells.as_deref() else {
            return false;
        };
        if (unit as usize) >= NUM_CELLS || (dst as usize) >= NUM_CELLS {
            return false;
        }
        let Some(kind) = TerrainKind::from_u8(terrain) else {
            return false;
        };
        let Some((sd, u)) = state.piece_at(unit) else {
            return false;
        };
        if sd != state.side || (state.pstate[unit as usize] & EXHAUSTED) != 0 {
            return false;
        }
        if !state.unit_def_for(sd, u).can_spawn_terrain(kind) {
            return false;
        }
        if u == Unit::NECROMANCER && sp.terrain_necro_just_picked[sd as usize] {
            return false;
        }
        dist(unit, dst) == 1 && state.is_empty_plain(dst)
    }

    fn apply_cast_spell(state: &mut MinionsState, spell: SpellId, target: u8) {
        let me = state.side;
        let opp = 1 - me;
        let has_inf = state.side_has_inf_mana(me);
        let is_cat3 = spell.is_cat3();
        let ward_surcharge: i32 = if (!is_cat3 && spell.is_enemy_target()) || spell == SpellId::Trap
        {
            i32::from(state.effective_stats_at(target).ward)
        } else {
            0
        };
        let necro_cell = if spell == SpellId::UnholyMight {
            state.necro_cell(me)
        } else {
            None
        };
        let target_base = if !is_cat3
            && !spell.is_cat1()
            && (spell.is_friendly_target() || spell.is_enemy_target())
        {
            let (tside, tu) = state.piece_at(target).expect("spell target exists");
            Some(state.stats_for(tside, tu))
        } else {
            None
        };
        let cantrip_gain = if spell.is_cantrip() { 1 } else { 0 };
        let cost = if has_inf {
            0
        } else {
            i32::from(spell.mana_cost()) + ward_surcharge
        };
        {
            let sp = state
                .spells
                .as_deref_mut()
                .expect("spells_enabled requires SpellState");
            // `game.py:7950-7975`: clear `repeat_spell` BEFORE resolving effect (so `Repeat`
            // while armed re-arms `repeat_spell = true`) and skip `hands`/`pub_spent` mutation.
            let repeat_this_cast = sp.repeat_spell && !spell.is_duration();
            if repeat_this_cast {
                sp.repeat_spell = false;
            }
            let mana_after = i32::from(sp.mana) + cantrip_gain - cost;
            sp.mana = mana_after.clamp(i32::from(i8::MIN), i32::from(i8::MAX)) as i8;
            if !repeat_this_cast {
                let c = sp.cold_mut();
                debug_assert!(c.hands[me as usize][spell.index()] > 0);
                c.hands[me as usize][spell.index()] -= 1;
                c.record_spent(me, spell);
            }
        }
        match spell {
            SpellId::Fester => {
                // Cat 1a never checks or consumes `crit_stacks`.
                Self::apply_spell_enemy_damage(state, target, 1);
            }
            SpellId::Dismember => {
                Self::apply_spell_enemy_damage(state, target, 3);
            }
            SpellId::Unsummon => {
                Self::apply_spell_enemy_unsummon(state, target, 1);
            }
            SpellId::Trap => {
                // Canonical lethal Trap: deals +1 dmg and calls `kill_unit_in_place` with NO move
                // even if `Undying` revives the target in place (`game.py:8575-8585`).
                Self::apply_spell_enemy_damage(state, target, 1);
            }
            SpellId::CriticalHit => {
                let sp = state.spells.as_deref_mut().expect("SpellState");
                sp.crit_stacks[target as usize] = sp.crit_stacks[target as usize].saturating_add(1);
            }
            SpellId::UnholyMight => {
                let necro = necro_cell.expect("UnholyMight requires friendly Necromancer");
                let (has_crit, absorbed) = {
                    let sp = state.spells.as_deref_mut().expect("SpellState");
                    let hc = if sp.crit_stacks[target as usize] > 0 {
                        sp.crit_stacks[target as usize] -= 1;
                        true
                    } else {
                        false
                    };
                    // `#1617 M1.3`: set `last_attack_target` BEFORE unsummon removal sweep.
                    sp.last_attack_target[necro as usize] = target;
                    let abs = sp.unit_durs[target as usize].pop_absorb();
                    if abs {
                        sp.refresh_has_any_dur();
                    }
                    (hc, abs)
                };
                if !absorbed {
                    Self::apply_spell_enemy_unsummon(state, target, if has_crit { 2 } else { 1 });
                }
            }
            SpellId::Repeat => {
                let sp = state.spells.as_deref_mut().expect("SpellState");
                sp.repeat_spell = true;
            }
            SpellId::Spawn => {
                let sp = state.spells.as_deref_mut().expect("SpellState");
                sp.turn_spawn_grant |= bit(target);
            }
            SpellId::LesserSpawn => {
                let sp = state.spells.as_deref_mut().expect("SpellState");
                let ok = sp.push_spawn_grant(target, 1);
                debug_assert!(ok);
            }
            SpellId::Farspawn => {
                let sp = state.spells.as_deref_mut().expect("SpellState");
                let ok = sp.push_spawn_grant(target, 2);
                debug_assert!(ok);
            }
            SpellId::ManaWell => {
                // `game.py:8510-8511`: sets `inf_mana` without clearing pre-existing negative mana.
                let sp = state.spells.as_deref_mut().expect("SpellState");
                sp.inf_mana = true;
            }
            SpellId::Drain => {
                let sp = state.spells.as_deref_mut().expect("SpellState");
                sp.mana_drains[opp as usize] = sp.mana_drains[opp as usize].saturating_add(1);
            }
            SpellId::Normalize => {
                let sp = state.spells.as_deref_mut().expect("SpellState");
                let kind = sp
                    .terrain_at(target)
                    .expect("Normalize requires active terrain on target");
                sp.terrains[kind.index()] = NO_CELL;
            }
            SpellId::Blockade => {
                let sp = state.spells.as_deref_mut().expect("SpellState");
                sp.blockades[me as usize] |= bit(target);
            }
            _ => {
                if let Some(base) = target_base {
                    let sp = state.spells.as_deref_mut().expect("SpellState");
                    sp.unit_durs[target as usize].apply_spell(&base, spell);
                    sp.has_any_dur = true;
                }
            }
        }
    }

    fn apply_cast_spell2(state: &mut MinionsState, spell: SpellId, target: u8, target2: u8) {
        let me = state.side;
        let has_inf = state.side_has_inf_mana(me);
        let ward_surcharge: i32 = match spell {
            SpellId::Cleave | SpellId::Sunder | SpellId::IntoTheVoid => {
                i32::from(state.effective_ward_at(target2))
            }
            SpellId::Stumble
            | SpellId::DoubleStumble
            | SpellId::ForceBack
            | SpellId::WildCard
            | SpellId::Trap => i32::from(state.effective_ward_at(target)),
            _ => 0,
        };
        let cantrip_gain = if spell.is_cantrip() { 1 } else { 0 };
        let cost = if has_inf {
            0
        } else {
            i32::from(spell.mana_cost()) + ward_surcharge
        };
        {
            let sp = state
                .spells
                .as_deref_mut()
                .expect("spells_enabled requires SpellState");
            let repeat_this_cast = sp.repeat_spell && !spell.is_duration();
            if repeat_this_cast {
                sp.repeat_spell = false;
            }
            let mana_after = i32::from(sp.mana) + cantrip_gain - cost;
            sp.mana = mana_after.clamp(i32::from(i8::MIN), i32::from(i8::MAX)) as i8;
            if !repeat_this_cast {
                let c = sp.cold_mut();
                debug_assert!(c.hands[me as usize][spell.index()] > 0);
                c.hands[me as usize][spell.index()] -= 1;
                c.record_spent(me, spell);
            }
        }
        match spell {
            SpellId::Cleave | SpellId::Sunder | SpellId::IntoTheVoid => {
                let (has_crit, absorbed) = {
                    let sp = state.spells.as_deref_mut().expect("SpellState");
                    let hc = if sp.crit_stacks[target2 as usize] > 0 {
                        sp.crit_stacks[target2 as usize] -= 1;
                        true
                    } else {
                        false
                    };
                    // `#1617 M1.3`: set `last_attack_target` BEFORE damage/unsummon removal sweep.
                    sp.last_attack_target[target as usize] = target2;
                    let abs = sp.unit_durs[target2 as usize].pop_absorb();
                    if abs {
                        sp.refresh_has_any_dur();
                    }
                    (hc, abs)
                };
                if !absorbed {
                    match spell {
                        SpellId::Cleave => {
                            Self::apply_spell_enemy_damage(
                                state,
                                target2,
                                if has_crit { 2 } else { 1 },
                            );
                        }
                        SpellId::Sunder => {
                            Self::apply_spell_enemy_damage(
                                state,
                                target2,
                                if has_crit { 4 } else { 2 },
                            );
                        }
                        SpellId::IntoTheVoid => {
                            Self::apply_spell_enemy_unsummon(
                                state,
                                target2,
                                if has_crit { 2 } else { 1 },
                            );
                        }
                        _ => unreachable!(),
                    }
                }
            }
            SpellId::Stumble | SpellId::DoubleStumble => {
                state.displace_enemy_in_place(target as usize, target2 as usize);
            }
            SpellId::ForceBack => {
                state.displace_enemy_in_place(target as usize, target2 as usize);
                if let Some(sp) = state.spells.as_deref_mut() {
                    sp.force_backed |= bit(target2);
                }
            }
            SpellId::WildCard => {
                if target2 == WILD_CARD_MODE_DAMAGE {
                    Self::apply_spell_enemy_damage(state, target, 1);
                } else if target2 == WILD_CARD_MODE_UNSUMMON {
                    Self::apply_spell_enemy_unsummon(state, target, 1);
                } else {
                    state.displace_enemy_in_place(target as usize, target2 as usize);
                }
            }
            SpellId::Trap => {
                // Canonical non-lethal Trap: deal +1 dmg, then displace 1 hex.
                let next_dmg = state.damage_on(target).saturating_add(1);
                state.set_damage_on(target, next_dmg);
                state.displace_enemy_in_place(target as usize, target2 as usize);
            }
            SpellId::Reposition | SpellId::Retreat => {
                let f = target as usize;
                let t = target2 as usize;
                state.cells[t] = state.cells[f];
                state.pstate[t] = state.pstate[f] | EXHAUSTED;
                state.cells[f] = 0;
                state.pstate[f] = 0;
                if let Some(sp) = state.spells.as_deref_mut() {
                    sp.unit_durs[t] = sp.unit_durs[f];
                    sp.unit_durs[f] = UnitDur::EMPTY;
                    sp.dmg_hi[t] = sp.dmg_hi[f];
                    sp.dmg_hi[f] = 0;
                    sp.relocate_cell_spawn_grants(target, target2);
                    sp.relocate_cell_combat_state(target, target2);
                }
            }
            SpellId::Portal => {
                let a = target as usize;
                let b = target2 as usize;
                state.cells.swap(a, b);
                let pa = state.pstate[a] | EXHAUSTED;
                let pb = state.pstate[b] | EXHAUSTED;
                state.pstate[a] = pb;
                state.pstate[b] = pa;
                if let Some(sp) = state.spells.as_deref_mut() {
                    sp.unit_durs.swap(a, b);
                    sp.dmg_hi.swap(a, b);
                    sp.swap_cell_combat_state(target, target2);
                    let has_a = (sp.turn_spawn_grant & bit(target)) != 0;
                    let has_b = (sp.turn_spawn_grant & bit(target2)) != 0;
                    sp.turn_spawn_grant &= !(bit(target) | bit(target2));
                    if has_a {
                        sp.turn_spawn_grant |= bit(target2);
                    }
                    if has_b {
                        sp.turn_spawn_grant |= bit(target);
                    }
                    let n = (sp.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
                    for g in &mut sp.spawn_grants[..n] {
                        if g.cell == target {
                            g.cell = target2;
                        } else if g.cell == target2 {
                            g.cell = target;
                        }
                    }
                }
            }
            SpellId::RaiseZombie => {
                if dist(target, target2) == 2 {
                    if let Some(sp) = state.spells.as_deref_mut() {
                        if let Some(idx) = sp
                            .spawn_grants_slice()
                            .iter()
                            .position(|g| g.cell == target && g.reach >= 2)
                        {
                            sp.remove_spawn_grant_at(idx);
                        }
                    }
                }
                state.cells[target2 as usize] = encode_cell(me, Unit::ZOMBIE);
                state.pstate[target2 as usize] = EXHAUSTED;
                state.clear_cell_spell_state(target2);
            }
            SpellId::Firestorm | SpellId::Earthquake | SpellId::Flood | SpellId::Whirlwind => {
                let kind = spell.terrain_kind().expect("terrain spell");
                if let Some(sp) = state.spells.as_deref_mut() {
                    sp.terrains[kind.index()] = target2;
                }
            }
            _ => unreachable!("apply_cast_spell2 called with non-2-target spell {spell}"),
        }
    }

    fn apply_cast_spell3(
        state: &mut MinionsState,
        spell: SpellId,
        target: u8,
        target2: u8,
        arg: u8,
    ) {
        let me = state.side;
        let has_inf = state.side_has_inf_mana(me);
        let ward_surcharge: i32 = match state.piece_at(target) {
            Some((sd, _)) if sd != me => i32::from(state.effective_stats_at(target).ward),
            _ => 0,
        };
        let cantrip_gain = if spell.is_cantrip() { 1 } else { 0 };
        let cost = if has_inf {
            0
        } else {
            i32::from(spell.mana_cost()) + ward_surcharge
        };
        let sp = state
            .spells
            .as_deref_mut()
            .expect("spells_enabled requires SpellState");
        let repeat_this_cast = sp.repeat_spell && !spell.is_duration();
        if repeat_this_cast {
            sp.repeat_spell = false;
        }
        let mana_after = i32::from(sp.mana) + cantrip_gain - cost;
        sp.mana = mana_after.clamp(i32::from(i8::MIN), i32::from(i8::MAX)) as i8;
        if !repeat_this_cast {
            let c = sp.cold_mut();
            debug_assert!(c.hands[me as usize][spell.index()] > 0);
            c.hands[me as usize][spell.index()] -= 1;
            c.record_spent(me, spell);
        }
        match spell {
            SpellId::Terraform => {
                let kind = TerrainKind::from_u8(arg).expect("valid TerrainKind for Terraform");
                sp.terrains[kind.index()] = target2;
            }
            _ => unreachable!("apply_cast_spell3 called with non-3-arg spell {spell}"),
        }
    }

    fn apply_discard_spell(state: &mut MinionsState, spell: SpellId) {
        let me = state.side as usize;
        let sp = state
            .spells
            .as_deref_mut()
            .expect("spells_enabled requires SpellState");
        debug_assert!(!spell.is_cantrip());
        {
            let c = sp.cold_mut();
            debug_assert!(c.hands[me][spell.index()] > 0);
            c.hands[me][spell.index()] -= 1;
            c.record_spent(me as u8, spell);
        }
        sp.mana = sp.mana.saturating_add(1);
    }

    fn apply_pick_spell(state: &mut MinionsState, idx: u8) {
        let me = state.side;
        let sp = state
            .spells
            .as_deref_mut()
            .expect("spells_enabled requires SpellState");
        let pool = sp.cold.offered.expect("PickSpell requires active offer");
        let kept = pool
            .get(idx as usize)
            .expect("PickSpell idx out of range for OfferPool");
        let c = sp.cold_mut();
        c.hands[me as usize][kept.index()] = c.hands[me as usize][kept.index()].saturating_add(1);
        for (i, &card) in pool.as_slice().iter().enumerate() {
            if i != idx as usize {
                c.passed[me as usize][card.index()] =
                    c.passed[me as usize][card.index()].saturating_add(1);
            }
        }
        let pass_n = pool.len().saturating_sub(1) as u8;
        c.pub_passed_cnt[me as usize] = c.pub_passed_cnt[me as usize].saturating_add(pass_n);
        c.offered = None;
    }

    /// Expire `side`'s start-of-turn spell durations, blockades, and mana drains WITHOUT drawing
    /// from the deck (used by [`MinionsState::step_board_for_match`] where `MatchState` owns draws).
    fn expire_start_turn_spells_no_draw(state: &mut MinionsState, side: u8) {
        if !state.spells_enabled {
            return;
        }
        let Some(sp) = state.spells.as_deref_mut() else {
            return;
        };
        sp.dmg_hi = [0; NUM_CELLS];
        let mut any_dur = false;
        let mut i = 0usize;
        while i < NUM_CELLS {
            let d = &mut sp.unit_durs[i];
            if !d.is_empty() {
                let c = state.cells[i];
                if c == 0 {
                    *d = UnitDur::EMPTY;
                } else if cell_side(c) == side {
                    d.clear_friendly();
                    any_dur |= !d.is_empty();
                } else {
                    d.clear_enemy();
                    any_dur |= !d.is_empty();
                }
            }
            i += 1;
        }
        sp.has_any_dur = any_dur;
        sp.blockades[side as usize] = 0;
        sp.terrain_necro_just_picked[side as usize] = false;
        sp.mana = -(sp.mana_drains[side as usize].min(127) as i8);
        sp.mana_drains[side as usize] = 0;
        sp.inf_mana = false;
        sp.clear_turn_local_combat(true);
        if sp.cold.offered.is_some() {
            sp.cold_mut().offered = None;
        }
    }

    /// Start-of-turn spell transition for `side` (expire `side`'s durations, apply `mana_drains`,
    /// and draw playable 1-of-2 offer or direct card).
    fn start_turn_spells_inner(
        state: &mut MinionsState,
        side: u8,
        replay_draw: Option<SpellId>,
        pre_offer_out: Option<&mut Option<Arc<SpellColdState>>>,
    ) {
        if !state.spells_enabled {
            return;
        }
        let Some(sp) = state.spells.as_deref_mut() else {
            return;
        };
        sp.dmg_hi = [0; NUM_CELLS];
        // Expire all durations cast by `side` (`game.py:9595-9599`) in a single chunked pass:
        // friendly buffs on `side`'s units, enemy debuffs on `1 - side`'s units.
        let mut any_dur = false;
        let mut i = 0usize;
        while i + 4 <= NUM_CELLS {
            let w0 = unit_dur_raw_u64(&sp.unit_durs[i]);
            let w1 = unit_dur_raw_u64(&sp.unit_durs[i + 1]);
            let w2 = unit_dur_raw_u64(&sp.unit_durs[i + 2]);
            let w3 = unit_dur_raw_u64(&sp.unit_durs[i + 3]);
            if (w0 | w1 | w2 | w3) != 0 {
                for k in 0..4usize {
                    let idx = i + k;
                    let d = &mut sp.unit_durs[idx];
                    if !d.is_empty() {
                        let c = state.cells[idx];
                        if c == 0 {
                            *d = UnitDur::EMPTY;
                        } else if cell_side(c) == side {
                            d.clear_friendly();
                            any_dur |= !d.is_empty();
                        } else {
                            d.clear_enemy();
                            any_dur |= !d.is_empty();
                        }
                    }
                }
            }
            i += 4;
        }
        while i < NUM_CELLS {
            let d = &mut sp.unit_durs[i];
            if !d.is_empty() {
                let c = state.cells[i];
                if c == 0 {
                    *d = UnitDur::EMPTY;
                } else if cell_side(c) == side {
                    d.clear_friendly();
                    any_dur |= !d.is_empty();
                } else {
                    d.clear_enemy();
                    any_dur |= !d.is_empty();
                }
            }
            i += 1;
        }
        sp.has_any_dur = any_dur;
        sp.blockades[side as usize] = 0;
        sp.terrain_necro_just_picked[side as usize] = false;
        sp.mana = -(sp.mana_drains[side as usize].min(127) as i8);
        sp.mana_drains[side as usize] = 0;
        sp.inf_mana = false;
        sp.clear_turn_local_combat(true);

        if state.winner != 0 {
            return;
        }
        if let Some(injected) = replay_draw {
            let c = sp.cold_mut();
            c.hands[side as usize][injected.index()] =
                c.hands[side as usize][injected.index()].saturating_add(1);
            c.offered = None;
            return;
        }
        let offer_mode = sp.cold.offer_mode;
        if let Some(slot) = pre_offer_out {
            if offer_mode && sp.cold.offered.is_none() {
                *slot = Some(Arc::clone(&sp.cold));
            }
        }
        let c = sp.cold_mut();
        if offer_mode {
            c.offered = c.draw_offer_for(side);
        } else {
            if let Some(card) = c.draw_one_for(side) {
                c.hands[side as usize][card.index()] =
                    c.hands[side as usize][card.index()].saturating_add(1);
            }
            c.offered = None;
        }
    }

    /// Resolve Wave-5 `ImpendingDoom` end-of-turn triggers (`game.py:9650-9665`, `#1620 M2.3`):
    /// called FIRST in both `end_turn_with_replay` and `resign_board_with_replay` (BEFORE
    /// mana-debt discards, `pstate` clear, graveyard income, win check, and `start_turn_spells`).
    /// For each active-side (`side`) unit with `doom_count() > 0`, pops ONLY ONE doom stack and
    /// calls `kill_unit_in_place(cell, 1 - side)`.
    fn resolve_end_turn_doom(state: &mut MinionsState, side: u8) {
        if !state.spells_enabled {
            return;
        }
        if !state.spells.as_deref().is_some_and(|sp| sp.has_any_dur) {
            return;
        }
        let opp = 1 - side;
        for cell in 0..NUM_CELLS as u8 {
            let Some((sd, _)) = state.piece_at(cell) else {
                continue;
            };
            if sd != side {
                continue;
            }
            let popped = state
                .spells
                .as_deref_mut()
                .is_some_and(|sp| sp.unit_durs[cell as usize].pop_one_doom());
            if popped {
                if let Some(sp) = state.spells.as_deref_mut() {
                    sp.refresh_has_any_dur();
                }
                state.kill_unit_in_place(cell, opp);
            }
        }
    }

    /// End-of-turn sequence with optional replay hooks for `spell-diff` (`W5`):
    /// - `replay_debt_discards`: if `Some(slice)`, settles residual `mana < 0` using exact cards;
    ///   otherwise uses uniform random discard via `deck_seed`.
    /// - `replay_next_draw`: if `Some(spell)`, injects `spell` directly into next side's hand
    ///   instead of drawing from `deck_counts`.
    pub fn end_turn_with_replay(
        state: &mut MinionsState,
        replay_debt_discards: Option<&[SpellId]>,
        replay_next_draw: Option<SpellId>,
    ) -> Result<()> {
        Self::end_turn_inner(state, replay_debt_discards, replay_next_draw, None)
    }

    fn end_turn_inner(
        state: &mut MinionsState,
        replay_debt_discards: Option<&[SpellId]>,
        replay_next_draw: Option<SpellId>,
        pre_offer_out: Option<&mut Option<Arc<SpellColdState>>>,
    ) -> Result<()> {
        let side = state.side;
        Self::resolve_end_turn_doom(state, side);
        if state.spells_enabled {
            if let Some(sp) = state.spells.as_deref_mut() {
                // Auto-collapse identical 1-of-2 offer `(a, a)` BEFORE mana debt settlement so
                // `EndPhase` matches `[PickSpell(0), EndPhase]` identically under `Drain` (`mana < 0`).
                let _ = sp.auto_collapse_identical_offer(side);
                if let Some(discards) = replay_debt_discards {
                    sp.settle_mana_debt_replay(side, discards)?;
                } else if sp.mana < 0 {
                    let _ = sp.settle_mana_debt_random(side);
                }
                if sp.n_spawn_grants != 0 || sp.next_grant_order != 0 {
                    sp.clear_turn_local_grants();
                } else {
                    sp.turn_spawn_grant = 0;
                }
                sp.terrain_necro_just_picked[side as usize] = false;
            }
        }
        state.pstate = [0; NUM_CELLS];

        let opp = 1 - side;
        state.spawn_locked = false;
        state.post_reset_same_turn = false;
        state.money[side as usize] += state.graveyards_held(side) as u16 + state.base_income(side);

        if state.winner == 0 && state.graveyards_held(opp) >= GRAVEYARDS_TO_WIN {
            state.scores[opp as usize] = state.scores[opp as usize].saturating_add(1);
            if state.scores[opp as usize] >= state.points_to_win {
                state.winner = opp + 1;
            } else {
                state.reset_board(opp, false);
            }
        }

        let diff = net_worth(state, 0) as i32 - net_worth(state, 1) as i32;
        state.nw_hist.rotate_left(1);
        state.nw_hist[ADJ_WINDOW - 1] = diff.clamp(i16::MIN as i32, i16::MAX as i32) as i16;

        state.turn += 1;
        if state.winner == 0 && state.at_turn_cap() {
            state.winner = adjudicate(state);
        }

        state.side = opp;
        state.phase = PHASE_ATTACK;
        if state.winner == 0 && !state.necro_pick_pending[opp as usize] {
            let ez = state.extra_zombies(opp);
            if ez > 0 {
                state.reinforcements[opp as usize][0] =
                    state.reinforcements[opp as usize][0].saturating_add(ez);
            }
        }
        Self::start_turn_spells_inner(state, opp, replay_next_draw, pre_offer_out);
        Ok(())
    }

    /// Apply `MinionsMove::EndPhase` on a clone of `state`, returning `(next_state, pre_offer)`
    /// where `pre_offer` is the O(1) `Arc::clone` of the pre-offer-draw `SpellColdState`
    /// (unrotated frame, `offered == None`, pre-reshuffle) captured right before `draw_offer()`
    /// in `start_turn_spells` (`W44-G1`).
    pub fn apply_end_phase_capturing_pre_offer(
        state: &MinionsState,
    ) -> (MinionsState, Option<Arc<SpellColdState>>) {
        let mut next = state.clone();
        let mut pre_offer = None;
        if next.phase == PHASE_ATTACK && !next.spawn_locked {
            next.phase = PHASE_SPAWN;
        } else {
            Self::end_turn_inner(&mut next, None, None, Some(&mut pre_offer))
                .expect("non-replay end_turn cannot fail");
        }
        next.ply += 1;
        (next, pre_offer)
    }

    /// End-of-turn sequence: clear per-turn piece state, settle residual mana debt,
    /// collect income, check graveyard-control win/reset, then hand over.
    fn end_turn(state: &mut MinionsState) {
        Self::end_turn_with_replay(state, None, None).expect("non-replay end_turn cannot fail");
    }

    /// Resign the current board with optional replay hooks (`#1620 M2.3`): resolves EOT
    /// `ImpendingDoom` FIRST (paying rebates and vacating graveyards before income), settles
    /// residual mana debt, returns unpicked offer to deck, collects active side's income,
    /// awards opponent a board point, and either finishes or resets.
    pub fn resign_board_with_replay(
        state: &mut MinionsState,
        replay_debt_discards: Option<&[SpellId]>,
        replay_next_draw: Option<SpellId>,
    ) -> Result<()> {
        Self::resign_board_inner(state, replay_debt_discards, replay_next_draw, None)
    }

    fn resign_board_inner(
        state: &mut MinionsState,
        replay_debt_discards: Option<&[SpellId]>,
        replay_next_draw: Option<SpellId>,
        pre_offer_out: Option<&mut Option<Arc<SpellColdState>>>,
    ) -> Result<()> {
        let side = state.side;
        Self::resolve_end_turn_doom(state, side);
        if state.spells_enabled {
            if let Some(sp) = state.spells.as_deref_mut() {
                if let Some(discards) = replay_debt_discards {
                    sp.settle_mana_debt_replay(side, discards)?;
                } else if sp.mana < 0 {
                    let _ = sp.settle_mana_debt_random(side);
                }
                if let Some(pool) = sp.cold.offered {
                    let c = sp.cold_mut();
                    for &card in pool.as_slice() {
                        c.deck_counts[card.index()] = c.deck_counts[card.index()].saturating_add(1);
                    }
                    c.offered = None;
                }
                if sp.n_spawn_grants != 0 || sp.next_grant_order != 0 {
                    sp.clear_turn_local_grants();
                } else {
                    sp.turn_spawn_grant = 0;
                }
                sp.terrain_necro_just_picked[side as usize] = false;
            }
        }
        state.pstate = [0; NUM_CELLS];

        let opp = 1 - side;
        state.spawn_locked = false;
        state.post_reset_same_turn = false;
        state.money[side as usize] += state.graveyards_held(side) as u16 + state.base_income(side);

        state.scores[opp as usize] = state.scores[opp as usize].saturating_add(1);
        if state.scores[opp as usize] >= state.points_to_win {
            state.winner = opp + 1;
        } else {
            state.reset_board(opp, false);
        }

        let diff = net_worth(state, 0) as i32 - net_worth(state, 1) as i32;
        state.nw_hist.rotate_left(1);
        state.nw_hist[ADJ_WINDOW - 1] = diff.clamp(i16::MIN as i32, i16::MAX as i32) as i16;

        state.turn += 1;
        if state.winner == 0 && state.at_turn_cap() {
            state.winner = adjudicate(state);
        }

        state.side = opp;
        state.phase = PHASE_ATTACK;
        if state.winner == 0 && !state.necro_pick_pending[opp as usize] {
            let ez = state.extra_zombies(opp);
            if ez > 0 {
                state.reinforcements[opp as usize][0] =
                    state.reinforcements[opp as usize][0].saturating_add(ez);
            }
        }
        Self::start_turn_spells_inner(state, opp, replay_next_draw, pre_offer_out);
        Ok(())
    }

    /// Apply `MinionsMove::Resign` on a clone of `state`, returning `(next_state, pre_offer)`
    /// where `pre_offer` is the pre-offer-draw `Arc<SpellColdState>` captured right before
    /// `draw_offer()` in `start_turn_spells` (`W44-G1`).
    pub fn apply_resign_capturing_pre_offer(
        state: &MinionsState,
    ) -> (MinionsState, Option<Arc<SpellColdState>>) {
        let mut next = state.clone();
        let mut pre_offer = None;
        Self::resign_board_inner(&mut next, None, None, Some(&mut pre_offer))
            .expect("non-replay resign_board cannot fail");
        next.ply += 1;
        (next, pre_offer)
    }

    /// Resign the current board: resolves EOT doom, settles residual mana debt, returns unpicked
    /// offer to deck, collects active side's income, awards opponent a board point, and resets/ends.
    fn resign_board(state: &mut MinionsState) {
        Self::resign_board_with_replay(state, None, None)
            .expect("non-replay resign_board cannot fail");
    }

    /// Deterministic Hook (b) chip planner (`#1620 M7`) shared across `PHASE_ATTACK` and
    /// `PHASE_SPAWN`: finds a deterministic sequence of `Attack` / `AttackSplit { dmg: 1 }` moves
    /// so every distinct undamaged enemy minion in `doom_targets` ends up alive with `damage_on > 0`.
    ///
    /// Deduplicates `doom_targets` to distinct undamaged cells (`2x ImpendingDoom` on one enemy
    /// needs only 1 chip), allows any legal strike to pop `Absorb`, requires the final unabsorbed
    /// chip to be strictly non-lethal accounting for `crit_stacks`, and enforces `!EXHAUSTED`,
    /// `!(lumbering && MOVED)`, and `taunt_allows`.
    pub fn choose_doom_chips(
        state: &MinionsState,
        doom_targets: &[u8],
    ) -> Option<Vec<MinionsMove>> {
        let me = state.side;
        let mut need_buf = [0u8; NUM_CELLS];
        let mut n_need = 0usize;
        for &c in doom_targets {
            if (c as usize) >= NUM_CELLS {
                return None;
            }
            let (sd, u) = state.piece_at(c)?;
            if sd == me || state.stats_for(sd, u).necromancer {
                return None;
            }
            if state.damage_on(c) == 0 && !need_buf[..n_need].contains(&c) {
                need_buf[n_need] = c;
                n_need += 1;
            }
        }
        need_buf[..n_need].sort_unstable();
        if n_need == 0 {
            return Some(Vec::new());
        }

        fn dfs(
            sim: &MinionsState,
            need: &[u8],
            out: &mut Vec<MinionsMove>,
            budget: &mut usize,
        ) -> bool {
            let Some(&target) = need.iter().find(|&&t| sim.damage_on(t) == 0) else {
                return true;
            };
            if *budget == 0 {
                return false;
            }
            *budget -= 1;

            let Some((def_sd, _)) = sim.piece_at(target) else {
                return false;
            };
            if def_sd == sim.side || sim.is_force_backed(target) {
                return false;
            }
            let def_stats = sim.unsticky_stats_at(target);
            let cur_dmg = sim.damage_on(target);
            let rem_hp = def_stats.defense.saturating_sub(cur_dmg);
            let abs_cnt = sim.unit_dur_at(target).absorb_count();
            let rem_crit = sim
                .spells
                .as_deref()
                .map_or(0, |sp| sp.crit_stacks[target as usize]);
            let crit_mult = if rem_crit > 0 { 2u16 } else { 1u16 };
            // Each Absorb-popping strike consumes one `crit_stacks` charge BEFORE Absorb resolves,
            // so the final unabsorbed strike sees `rem_crit > abs_cnt`.
            let final_crit_mult = if rem_crit > abs_cnt { 2u16 } else { 1u16 };

            // Collect candidate legal strikes on stack: `(priority, from, explicit_dmg)`.
            // When `abs_cnt > 0`, pop Absorb with non-chipper/lethal/strongest attackers FIRST
            // (saving non-lethal chippers for the final unabsorbed strike) to eliminate `m!/(m-k)!`
            // factorial permutation blowup!
            let mut cands = [(0u16, 0u8, None); NUM_CELLS];
            let mut n_cands = 0usize;
            let mut total_strikes = 0usize;
            let mut any_final_chip = false;
            let in_range = sim.side_bb(sim.side) & attack_ring(target, sim.max_range());
            for from in cells(in_range) {
                let p = sim.pstate[from as usize];
                if (p & EXHAUSTED) != 0 {
                    continue;
                }
                let att_st = sim.unsticky_stats_at(from);
                if dist(from, target) > u32::from(att_st.range) {
                    continue;
                }
                if att_st.lumbering && (p & MOVED) != 0 {
                    continue;
                }
                let cap = match att_st.attack {
                    Attack::Damage(0) => 0,
                    Attack::Damage(d) if att_st.flurry => {
                        usize::from(d.saturating_sub(damage_of(p)))
                    }
                    Attack::Damage(_) => usize::from((p & ATTACKED) == 0),
                    Attack::Unsummon(k) if k > 1 => usize::from(k.saturating_sub(damage_of(p))),
                    Attack::Unsummon(_) => usize::from((p & ATTACKED) == 0),
                };
                if cap == 0 {
                    continue;
                }
                if !sim.taunt_allows(from, target) {
                    continue;
                }
                if abs_cnt > 0 {
                    let can_final_chip = match att_st.attack {
                        Attack::Damage(0) => false,
                        Attack::Damage(_) if att_st.flurry => final_crit_mult < rem_hp,
                        Attack::Damage(d) => {
                            let deal = u16::from(d).saturating_mul(final_crit_mult);
                            deal >= 1 && deal < rem_hp
                        }
                        Attack::Unsummon(_) => def_stats.persistent && final_crit_mult < rem_hp,
                    };
                    if !matches!(att_st.attack, Attack::Damage(0)) {
                        total_strikes = total_strikes.saturating_add(cap);
                        any_final_chip |= can_final_chip;
                    }
                    let pop_tier: u16 = if !can_final_chip {
                        0
                    } else if cap >= 2 {
                        1000
                    } else {
                        2000
                    };
                    match att_st.attack {
                        Attack::Damage(0) => {}
                        Attack::Damage(_) if att_st.flurry => {
                            cands[n_cands] = (pop_tier + 500, from, Some(1));
                            n_cands += 1;
                        }
                        Attack::Damage(d) => {
                            let strength_key = 400u16.saturating_sub(u16::from(d));
                            cands[n_cands] = (pop_tier + strength_key, from, None);
                            n_cands += 1;
                        }
                        Attack::Unsummon(_) => {
                            cands[n_cands] = (pop_tier, from, None);
                            n_cands += 1;
                        }
                    }
                } else {
                    // Final unabsorbed chip must deal `>= 1` and strictly `< rem_hp`.
                    match att_st.attack {
                        Attack::Damage(0) => {}
                        Attack::Damage(_) if att_st.flurry => {
                            if crit_mult < rem_hp {
                                cands[n_cands] = (0, from, Some(1));
                                n_cands += 1;
                            }
                        }
                        Attack::Damage(d) => {
                            let deal = u16::from(d).saturating_mul(crit_mult);
                            if deal >= 1 && deal < rem_hp {
                                cands[n_cands] = (deal, from, None);
                                n_cands += 1;
                            }
                        }
                        Attack::Unsummon(_) => {
                            if def_stats.persistent && crit_mult < rem_hp {
                                cands[n_cands] = (200 + crit_mult, from, None);
                                n_cands += 1;
                            }
                        }
                    }
                }
            }
            if n_cands == 0 {
                return false;
            }
            if abs_cnt > 0
                && need.len() == 1
                && (total_strikes <= usize::from(abs_cnt) || !any_final_chip)
            {
                return false;
            }
            // Fast leaf exit: when `abs_cnt == 0` and `target` is the last unchipped enemy in
            // `need`, the minimum-priority candidate is guaranteed non-lethal and chips `target`
            // directly without cloning `MinionsState`.
            if abs_cnt == 0
                && need.iter().filter(|&&t| sim.damage_on(t) == 0).count() == 1
            {
                let &(_, from, explicit_dmg) = cands[..n_cands].iter().min().unwrap();
                let mv = match explicit_dmg {
                    Some(dmg) => MinionsMove::AttackSplit {
                        from,
                        to: target,
                        dmg,
                    },
                    None => MinionsMove::Attack { from, to: target },
                };
                out.push(mv);
                return true;
            }
            cands[..n_cands].sort_unstable();

            let mut next_scratch: Option<MinionsState> = None;
            for &(_, from, explicit_dmg) in &cands[..n_cands] {
                let next = match &mut next_scratch {
                    Some(st) => {
                        st.clone_from(sim);
                        st
                    }
                    None => next_scratch.insert(sim.clone()),
                };
                Minions::resolve_attack(next, from, target, explicit_dmg);
                // Guard: target must remain on the board as the enemy minion.
                if next.piece_at(target).is_none_or(|(s, _)| s == next.side) {
                    continue;
                }
                let mv = match explicit_dmg {
                    Some(dmg) => MinionsMove::AttackSplit {
                        from,
                        to: target,
                        dmg,
                    },
                    None => MinionsMove::Attack { from, to: target },
                };
                out.push(mv);
                if dfs(next, need, out, budget) {
                    return true;
                }
                out.pop();
            }
            false
        }

        let mut out = Vec::new();
        let mut budget = 256usize;
        if dfs(state, &need_buf[..n_need], &mut out, &mut budget) {
            Some(out)
        } else {
            None
        }
    }

    /// Apply the deterministic Hook (b) chip sequence returned by [`Self::choose_doom_chips`]
    /// directly in place via `resolve_attack` (works identically in `PHASE_ATTACK` and
    /// `PHASE_SPAWN`, `#1620 M7`). Returns `Some(moves)` on success, `None` if unchippable.
    pub fn apply_doom_chips_in_place(
        state: &mut MinionsState,
        doom_targets: &[u8],
    ) -> Option<Vec<MinionsMove>> {
        let moves = Self::choose_doom_chips(state, doom_targets)?;
        for &mv in &moves {
            match mv {
                MinionsMove::Attack { from, to } => {
                    Self::resolve_attack(state, from, to, None);
                }
                MinionsMove::AttackSplit { from, to, dmg } => {
                    Self::resolve_attack(state, from, to, Some(dmg));
                }
                _ => unreachable!("choose_doom_chips only emits Attack / AttackSplit"),
            }
        }
        Some(moves)
    }
}

impl Game for Minions {
    type State = MinionsState;
    type Move = MinionsMove;

    fn id() -> u32 {
        6
    }

    fn initial_state() -> Self::State {
        MinionsState::default()
    }

    fn to_move(state: &Self::State) -> Player {
        if state.side == 0 {
            Player::First
        } else {
            Player::Second
        }
    }

    fn outcome(state: &Self::State) -> Outcome {
        match state.winner {
            1 => Outcome::FirstWins,
            2 => Outcome::SecondWins,
            3 => Outcome::Draw,
            _ => Outcome::InProgress,
        }
    }

    fn legal_moves(state: &Self::State) -> Vec<Self::Move> {
        if Self::outcome(state).is_terminal() {
            return Vec::new();
        }
        let side = state.side;
        if state.necro_pick_pending[side as usize] {
            let avail = state.avail_adv_necros_mask(side);
            let n_adv = state.adv_necro_count();
            let mut out = Vec::with_capacity(n_adv);
            for k in 0..n_adv as u8 {
                if (avail & (1u8 << k)) != 0 {
                    out.push(MinionsMove::PickNecro(k));
                }
            }
            return out;
        }
        // Sized to a typical mid-game branching factor (~30-50 moves) so the
        // per-action enumeration in `random_playout` stops reallocating.
        let mut out = Vec::with_capacity(64);

        if state.phase == PHASE_ATTACK {
            // Bitboards read lowest cell first: the same order as scanning the
            // cells, without two vectors per unit (this runs at every node of
            // the exact witness search).
            let (enemies, empty) = (state.side_bb(1 - side), state.empty_bb());
            for i in cells(state.side_bb(side)) {
                if state.can_move_piece(i) {
                    for to in cells(state.move_target_bb_in(i, enemies, empty)) {
                        out.push(MinionsMove::Move { from: i, to });
                    }
                }
                let (_, unit) = state.piece_at(i).expect("own unit");
                let st = state.effective_stats_at(i);
                if state.can_attack_piece(i, unit) {
                    let near = enemies & attack_ring(i, st.range);
                    for to in cells(near) {
                        if !state.is_force_backed(to) && state.taunt_allows(i, to) {
                            out.push(MinionsMove::Attack { from: i, to });
                        }
                    }
                }
                if st.blink && !st.necromancer && (state.pstate[i as usize] & EXHAUSTED == 0) {
                    out.push(MinionsMove::Exile { at: i });
                }
            }
            state.push_short_cycles(&mut out);
        } else if !state.spawn_locked {
            let all_spawn = state.spawn_bb(side);
            if all_spawn != 0 {
                for unit in BUYABLE {
                    let slot = unit
                        .reinforcement_slot()
                        .expect("buyable units have a slot");
                    if !state.roster.is_occupied(unit)
                        || state.reinforcements[side as usize][slot] == 0
                    {
                        continue;
                    }
                    let allowed = state.filter_spawn_bb_for(side, unit, all_spawn);
                    for at in cells(allowed) {
                        out.push(MinionsMove::Spawn { unit, at });
                    }
                }
            }
        }

        // Buying into reinforcements is legal on every turn and in either phase
        // whenever the mover has the unit available and can afford it (spawning
        // existing reinforcements still works regardless of `avail`).
        for unit in BUYABLE {
            if state.can_buy(side, unit)
                && state.money[side as usize] >= state.buyable_stats(unit).cost
            {
                out.push(MinionsMove::Buy(unit));
            }
        }

        let mut must_pick_offer = false;
        if state.spells_enabled {
            if let Some(sp) = state.spells.as_deref() {
                let c = &sp.cold;
                let hand = &c.hands[side as usize];
                let my_bb = state.side_bb(side);
                let opp_bb = state.side_bb(1 - side);
                let empty_bb = state.empty_bb();
                for spell in SpellId::ALL {
                    if hand[spell.index()] == 0 {
                        continue;
                    }
                    if !spell.is_cantrip() {
                        out.push(MinionsMove::DiscardSpell { spell });
                    }
                    if (c.active_mask & spell.bit()) == 0 {
                        continue;
                    }
                    // M9: dispatch `spell.is_cat3()` BEFORE `spell.is_friendly_target()`.
                    if spell.is_cat3() {
                        match spell {
                            SpellId::Spawn | SpellId::LesserSpawn | SpellId::Farspawn => {
                                for cell in cells(my_bb) {
                                    if Self::can_cast_spell(state, spell, cell) {
                                        out.push(MinionsMove::CastSpell {
                                            spell,
                                            target: cell,
                                        });
                                    }
                                }
                            }
                            SpellId::Reposition | SpellId::Retreat => {
                                for src in cells(my_bb) {
                                    for dst in cells(dilate(bit(src)) & empty_bb) {
                                        if Self::can_cast_spell2(state, spell, src, dst) {
                                            out.push(MinionsMove::CastSpell2 {
                                                spell,
                                                target: src,
                                                target2: dst,
                                            });
                                        }
                                    }
                                }
                            }
                            SpellId::Portal => {
                                for a in cells(my_bb) {
                                    for b in cells(my_bb) {
                                        if a < b && Self::can_cast_spell2(state, spell, a, b) {
                                            out.push(MinionsMove::CastSpell2 {
                                                spell,
                                                target: a,
                                                target2: b,
                                            });
                                        }
                                    }
                                }
                            }
                            SpellId::RaiseZombie => {
                                if !state.spawn_locked {
                                    let zombie_ok = empty_bb
                                        & !state.blocked_enter_bb_for_stats(
                                            &state.buyable_stats(Unit::ZOMBIE),
                                        );
                                    for anchor in cells(my_bb) {
                                        if (state.pstate[anchor as usize] & EXHAUSTED) != 0 {
                                            continue;
                                        }
                                        let max_r = if sp
                                            .spawn_grants_slice()
                                            .iter()
                                            .any(|g| g.cell == anchor && g.reach >= 2)
                                        {
                                            2
                                        } else {
                                            1
                                        };
                                        for dst in cells(
                                            (REACH_BALL[anchor as usize][max_r] & !bit(anchor))
                                                & zombie_ok,
                                        ) {
                                            if Self::can_cast_spell2(state, spell, anchor, dst) {
                                                out.push(MinionsMove::CastSpell2 {
                                                    spell,
                                                    target: anchor,
                                                    target2: dst,
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    } else if spell == SpellId::Normalize {
                        for &tcell in &sp.terrains {
                            if tcell != NO_CELL && Self::can_cast_spell(state, spell, tcell) {
                                out.push(MinionsMove::CastSpell {
                                    spell,
                                    target: tcell,
                                });
                            }
                        }
                    } else if spell == SpellId::Blockade {
                        let empty_plain = empty_bb
                            & !(state.water
                                | state.graveyards
                                | sp.terrains_bb()
                                | sp.all_blockades());
                        let mut ready_my: Bb = 0;
                        for cell in cells(my_bb) {
                            if (state.pstate[cell as usize] & EXHAUSTED) == 0 {
                                ready_my |= bit(cell);
                            }
                        }
                        for dst in cells(dilate(ready_my) & empty_plain) {
                            if Self::can_cast_spell(state, spell, dst) {
                                out.push(MinionsMove::CastSpell { spell, target: dst });
                            }
                        }
                    } else if spell.terrain_kind().is_some() {
                        let empty_plain =
                            empty_bb & !(state.water | state.graveyards | sp.terrains_bb());
                        for anchor in cells(my_bb) {
                            if (state.pstate[anchor as usize] & EXHAUSTED) != 0 {
                                continue;
                            }
                            for dst in cells(dilate(bit(anchor)) & empty_plain) {
                                if Self::can_cast_spell2(state, spell, anchor, dst) {
                                    out.push(MinionsMove::CastSpell2 {
                                        spell,
                                        target: anchor,
                                        target2: dst,
                                    });
                                }
                            }
                        }
                    } else if spell == SpellId::Terraform {
                        let empty_plain =
                            empty_bb & !(state.water | state.graveyards | sp.terrains_bb());
                        for anchor in cells(my_bb | opp_bb) {
                            if (state.pstate[anchor as usize] & EXHAUSTED) != 0 {
                                continue;
                            }
                            for dst in cells(dilate(bit(anchor)) & empty_plain) {
                                for kind in TerrainKind::ALL {
                                    let arg = kind as u8;
                                    if Self::can_cast_spell3(state, spell, anchor, dst, arg) {
                                        out.push(MinionsMove::CastSpell3 {
                                            spell,
                                            target: anchor,
                                            target2: dst,
                                            arg,
                                        });
                                    }
                                }
                            }
                        }
                    } else if matches!(
                        spell,
                        SpellId::Cleave | SpellId::Sunder | SpellId::IntoTheVoid
                    ) {
                        // `#1617 M1.1`: explicit `(src in my_bb, enemy in opp_bb)` enumeration.
                        for src in cells(my_bb) {
                            if (state.pstate[src as usize] & ATTACKED) == 0 {
                                continue;
                            }
                            for enemy in cells(opp_bb) {
                                if Self::can_cast_spell2(state, spell, src, enemy) {
                                    out.push(MinionsMove::CastSpell2 {
                                        spell,
                                        target: src,
                                        target2: enemy,
                                    });
                                }
                            }
                        }
                    } else if spell.is_cat2a_disp() {
                        for enemy in cells(opp_bb) {
                            if state.damage_on(enemy) == 0 {
                                continue;
                            }
                            let Some((sd, u)) = state.piece_at(enemy) else {
                                continue;
                            };
                            if state.stats_for(sd, u).necromancer {
                                continue;
                            }
                            match spell {
                                SpellId::Stumble | SpellId::ForceBack => {
                                    for dst in cells(dilate(bit(enemy)) & empty_bb) {
                                        if Self::can_cast_spell2(state, spell, enemy, dst) {
                                            out.push(MinionsMove::CastSpell2 {
                                                spell,
                                                target: enemy,
                                                target2: dst,
                                            });
                                        }
                                    }
                                }
                                SpellId::DoubleStumble => {
                                    for dst in cells(
                                        (REACH_BALL[enemy as usize][2] & !bit(enemy)) & empty_bb,
                                    ) {
                                        if Self::can_cast_spell2(state, spell, enemy, dst) {
                                            out.push(MinionsMove::CastSpell2 {
                                                spell,
                                                target: enemy,
                                                target2: dst,
                                            });
                                        }
                                    }
                                }
                                SpellId::WildCard => {
                                    if Self::can_cast_spell2(
                                        state,
                                        spell,
                                        enemy,
                                        WILD_CARD_MODE_DAMAGE,
                                    ) {
                                        out.push(MinionsMove::CastSpell2 {
                                            spell,
                                            target: enemy,
                                            target2: WILD_CARD_MODE_DAMAGE,
                                        });
                                    }
                                    if Self::can_cast_spell2(
                                        state,
                                        spell,
                                        enemy,
                                        WILD_CARD_MODE_UNSUMMON,
                                    ) {
                                        out.push(MinionsMove::CastSpell2 {
                                            spell,
                                            target: enemy,
                                            target2: WILD_CARD_MODE_UNSUMMON,
                                        });
                                    }
                                    for dst in cells(dilate(bit(enemy)) & empty_bb) {
                                        if Self::can_cast_spell2(state, spell, enemy, dst) {
                                            out.push(MinionsMove::CastSpell2 {
                                                spell,
                                                target: enemy,
                                                target2: dst,
                                            });
                                        }
                                    }
                                }
                                SpellId::Trap => {
                                    if Self::can_cast_spell(state, spell, enemy) {
                                        out.push(MinionsMove::CastSpell {
                                            spell,
                                            target: enemy,
                                        });
                                    } else {
                                        for dst in cells(dilate(bit(enemy)) & empty_bb) {
                                            if Self::can_cast_spell2(state, spell, enemy, dst) {
                                                out.push(MinionsMove::CastSpell2 {
                                                    spell,
                                                    target: enemy,
                                                    target2: dst,
                                                });
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    } else if spell.is_global() {
                        // `#1617 M1.2`: omit `Repeat` from `legal_moves` when already armed to
                        // prevent infinite 0M self-bounce loops under `inf_mana` (kept legal in
                        // `can_cast_spell` / `is_legal` for 100% `game.py` parity).
                        if !(spell == SpellId::Repeat && sp.repeat_spell)
                            && Self::can_cast_spell(state, spell, NO_CELL)
                        {
                            out.push(MinionsMove::CastSpell {
                                spell,
                                target: NO_CELL,
                            });
                        }
                    } else if spell.is_friendly_target() {
                        for cell in cells(my_bb) {
                            if Self::can_cast_spell(state, spell, cell) {
                                out.push(MinionsMove::CastSpell {
                                    spell,
                                    target: cell,
                                });
                            }
                        }
                    } else if spell.is_enemy_target() {
                        for cell in cells(opp_bb) {
                            if Self::can_cast_spell(state, spell, cell) {
                                out.push(MinionsMove::CastSpell {
                                    spell,
                                    target: cell,
                                });
                            }
                        }
                    }
                }
                // Native `SpawnTerrain` actions (0 cards, 0 mana, ready friendly unit with FLAG2_TERRAIN_*).
                let empty_plain = empty_bb & !(state.water | state.graveyards | sp.terrains_bb());
                if empty_plain != 0 {
                    for unit_cell in cells(my_bb) {
                        if (state.pstate[unit_cell as usize] & EXHAUSTED) != 0 {
                            continue;
                        }
                        let Some((sd, u)) = state.piece_at(unit_cell) else {
                            continue;
                        };
                        let ts_mask = state.unit_def_for(sd, u).terrain_spawn_mask();
                        if ts_mask == 0 {
                            continue;
                        }
                        if u == Unit::NECROMANCER && sp.terrain_necro_just_picked[sd as usize] {
                            continue;
                        }
                        let adj = dilate(bit(unit_cell)) & empty_plain;
                        if adj == 0 {
                            continue;
                        }
                        for kind in TerrainKind::ALL {
                            if (ts_mask & kind.flag2_bit()) != 0 {
                                for dst in cells(adj) {
                                    if Self::can_spawn_terrain(state, unit_cell, kind as u8, dst) {
                                        out.push(MinionsMove::SpawnTerrain {
                                            unit: unit_cell,
                                            terrain: kind as u8,
                                            dst,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                let final_phase = state.phase == PHASE_SPAWN || state.spawn_locked;
                if let Some(pool) = c.offered {
                    let mut mask = pool.canon_mask();
                    while mask != 0 {
                        let idx = mask.trailing_zeros() as u8;
                        mask &= mask - 1;
                        out.push(MinionsMove::PickSpell { idx });
                    }
                    if final_phase && pool.has_distinct() {
                        must_pick_offer = true;
                    }
                }
            }
        }

        // Always available (except when a distinct 1-of-2 offer must be picked first, in which case
        // both `PickSpell { idx: 0 }` and `PickSpell { idx: 1 }` are legal).
        if !must_pick_offer {
            out.push(MinionsMove::EndPhase);
        }
        out
    }

    fn is_legal(state: &Self::State, mv: &Self::Move) -> bool {
        let fast = (|| -> bool {
        if Self::outcome(state).is_terminal() {
            return false;
        }
        if state.necro_pick_pending[state.side as usize] {
            return matches!(
                *mv,
                MinionsMove::PickNecro(slot)
                    if (slot as usize) < state.adv_necro_count()
                        && (state.avail_adv_necros_mask(state.side) & (1u8 << slot)) != 0
            );
        }
        if matches!(*mv, MinionsMove::PickNecro(_)) {
            return false;
        }
        match mv {
            MinionsMove::Move { from, to } => {
                let (from, to) = (*from, *to);
                if state.phase != PHASE_ATTACK
                    || (from as usize) >= NUM_CELLS
                    || (to as usize) >= NUM_CELLS
                    || state.cells[to as usize] != 0
                {
                    return false;
                }
                let raw = state.cells[from as usize];
                if raw == 0 || cell_side(raw) != state.side || !state.can_move_piece(from) {
                    return false;
                }
                if !state.has_any_terrain_or_blockade() {
                    let (speed, flying) =
                        state.effective_speed_flying_at(from, state.side, cell_unit(raw));
                    let d = dist(from, to);
                    if d == 0 || d > u32::from(speed) {
                        return false;
                    }
                    if flying {
                        return true;
                    }
                    if has(state.water, to) {
                        return false;
                    }
                    if d == 1 {
                        return true;
                    }
                    let pass = FULL & !(state.side_bb(1 - state.side) | state.water);
                    return has(reachable(bit(from), speed, pass), to);
                }
                let st = state.effective_stats_at(from);
                let d = dist(from, to);
                if d == 0 || d > u32::from(st.speed) {
                    return false;
                }
                let blocked = state.blocked_enter_bb_for_stats(&st);
                if has(blocked, to) {
                    return false;
                }
                if d == 1 {
                    return true;
                }
                let pass = if st.flying {
                    FULL & !blocked
                } else {
                    FULL & !(state.side_bb(1 - state.side) | blocked)
                };
                has(reachable(bit(from), st.speed, pass), to)
            }
            MinionsMove::Cycle { len, .. } => {
                state.phase == PHASE_ATTACK
                    && (*len as usize) <= MAX_CYCLE
                    && state.cycle_ok(mv.cycle_cells())
            }
            MinionsMove::Attack { from, to } => {
                let (from, to) = (*from, *to);
                if state.phase != PHASE_ATTACK
                    || (from as usize) >= NUM_CELLS
                    || (to as usize) >= NUM_CELLS
                    || (state.pstate[from as usize] & EXHAUSTED) != 0
                {
                    return false;
                }
                let raw_from = state.cells[from as usize];
                let raw_to = state.cells[to as usize];
                if raw_from == 0 || raw_to == 0 {
                    return false;
                }
                let s = cell_side(raw_from);
                if s != state.side || cell_side(raw_to) == s {
                    return false;
                }
                let u = cell_unit(raw_from);
                let mut range = state.unit_def_for(s, u).range;
                if state.spells_enabled {
                    if let Some(sp) = state.spells.as_deref() {
                        if sp.has_any_dur
                            && (sp.unit_durs[from as usize].flags & DUR_SHACKLE) != 0
                        {
                            range = range.min(1);
                        }
                    }
                }
                dist(from, to) <= u32::from(range)
                    && state.can_attack_piece(from, u)
                    && !state.is_force_backed(to)
                    && state.taunt_allows(from, to)
            }
            MinionsMove::AttackSplit { from, to, dmg } => {
                let (from, to, dmg) = (*from, *to, *dmg);
                if state.phase != PHASE_ATTACK
                    || (from as usize) >= NUM_CELLS
                    || (to as usize) >= NUM_CELLS
                    || dmg < 1
                {
                    return false;
                }
                let p = state.pstate[from as usize];
                if (p & EXHAUSTED) != 0 {
                    return false;
                }
                let raw_from = state.cells[from as usize];
                let raw_to = state.cells[to as usize];
                if raw_from == 0 || raw_to == 0 {
                    return false;
                }
                let s = cell_side(raw_from);
                if s != state.side || cell_side(raw_to) == s {
                    return false;
                }
                let st = state.unsticky_stats_at(from);
                let rem_cap = if !st.flurry || (st.lumbering && (p & MOVED) != 0) {
                    0
                } else if let Attack::Damage(d) = st.attack {
                    d.saturating_sub(damage_of(p))
                } else {
                    0
                };
                dmg <= rem_cap
                    && dist(from, to) <= u32::from(st.range)
                    && !state.is_force_backed(to)
                    && state.taunt_allows(from, to)
            }
            MinionsMove::Buy(unit) => {
                state.can_buy(state.side, *unit)
                    && state.money[state.side as usize]
                        >= u16::from(state.roster.non_necro_def(*unit).cost)
            }
            MinionsMove::Spawn { unit, at } => {
                let at = *at;
                if state.phase == PHASE_ATTACK
                    || state.spawn_locked
                    || (at as usize) >= NUM_CELLS
                    || state.cells[at as usize] != 0
                {
                    return false;
                }
                let Some(slot) = unit.reinforcement_slot() else {
                    return false;
                };
                let side = state.side;
                if !state.roster.is_occupied(*unit)
                    || state.reinforcements[side as usize][slot] == 0
                    || state.filter_spawn_bb_for(side, *unit, bit(at)) == 0
                {
                    return false;
                }
                for &n in &NEIGHBORS[at as usize] {
                    if n == NO_CELL {
                        continue;
                    }
                    let c = state.cells[n as usize];
                    if c != 0
                        && cell_side(c) == side
                        && (state.pstate[n as usize] & EXHAUSTED) == 0
                        && state.has_spawn_at(n, side, cell_unit(c))
                    {
                        return true;
                    }
                }
                if state.spells_enabled {
                    if let Some(sp) = state.spells.as_deref() {
                        if sp.n_spawn_grants != 0 {
                            for g in sp.spawn_grants_slice() {
                                let gc = g.cell as usize;
                                if gc < NUM_CELLS
                                    && state.cells[gc] != 0
                                    && cell_side(state.cells[gc]) == side
                                    && (state.pstate[gc] & EXHAUSTED) == 0
                                {
                                    let r = (g.reach as usize).min(2);
                                    if r > 0 && has(REACH_BALL[gc][r] & !bit(g.cell), at) {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
                false
            }
            MinionsMove::EndPhase => {
                let must_pick_offer = state.spells_enabled
                    && (state.phase == PHASE_SPAWN || state.spawn_locked)
                    && state
                        .spells
                        .as_deref()
                        .is_some_and(|sp| sp.cold.offered.is_some_and(|p| p.has_distinct()));
                !must_pick_offer
            }
            MinionsMove::Resign => !state.post_reset_same_turn,
            MinionsMove::Exile { at } => state.can_exile_piece(*at),
            MinionsMove::PickNecro(_) => false,
            MinionsMove::CastSpell { spell, target } => {
                Self::can_cast_spell(state, *spell, *target)
            }
            MinionsMove::CastSpell2 {
                spell,
                target,
                target2,
            } => Self::can_cast_spell2(state, *spell, *target, *target2),
            MinionsMove::SpawnTerrain { unit, terrain, dst } => {
                Self::can_spawn_terrain(state, *unit, *terrain, *dst)
            }
            MinionsMove::CastSpell3 {
                spell,
                target,
                target2,
                arg,
            } => Self::can_cast_spell3(state, *spell, *target, *target2, *arg),
            MinionsMove::DiscardSpell { spell } => {
                state.spells_enabled
                    && !spell.is_cantrip()
                    && state
                        .spells
                        .as_deref()
                        .is_some_and(|sp| sp.cold.hands[state.side as usize][spell.index()] > 0)
            }
            MinionsMove::PickSpell { idx } => {
                state.spells_enabled
                    && state
                        .spells
                        .as_deref()
                        .is_some_and(|sp| sp.cold.offered.is_some_and(|p| (*idx as usize) < p.len()))
            }
        }
        })();
        #[cfg(debug_assertions)]
        if matches!(
            mv,
            MinionsMove::Move { .. }
                | MinionsMove::Attack { .. }
                | MinionsMove::Buy(_)
                | MinionsMove::Spawn { .. }
                | MinionsMove::EndPhase
        ) {
            debug_assert_eq!(
                fast,
                Self::legal_moves(state).contains(mv),
                "is_legal diverged from legal_moves on {mv:?}"
            );
        }
        fast
    }

    fn apply(state: &Self::State, mv: &Self::Move) -> Self::State {
        let mut next = state.clone();
        next.apply_in_place(mv);
        next
    }

    fn ply(state: &Self::State) -> u32 {
        state.ply
    }

    fn to_features(state: &Self::State) -> Vec<u8> {
        assert!(
            state.is_canonical_classic(),
            "legacy 26-plane Minions::to_features requires canonical classic roster"
        );
        // Canonical frame: own units first, so the net sees one point of view.
        let me = state.side;
        let mut out = Vec::with_capacity(PLANES * NUM_CELLS);
        fn plane(f: &mut dyn FnMut(usize) -> u8, out: &mut Vec<u8>) {
            for i in 0..NUM_CELLS {
                out.push(f(i));
            }
        }

        for side in [me, 1 - me] {
            for u in 0..LEGACY_NUM_UNITS as u8 {
                let want = encode_cell(side, Unit(u));
                plane(&mut |i| (state.cells[i] == want) as u8, &mut out);
            }
        }
        // No per-piece turn-state planes (damage / moved / attacked / exhausted)
        // and no phase plane. The action space is a whole turn, so the only
        // positions the net ever sees are turn boundaries — and `end_turn`
        // clears every `pstate`, leaving all five constant. Asserted over real
        // games by `turn_boundary_states_have_no_piece_state`.
        //
        // No `side` plane either: the sampler canonicalises to the mover's frame
        // (`MinionsState::canonical`), so it would be a constant 0 — and while
        // the frame was absolute it was a direct seat signal for the value head
        // to shortcut on instead of reading the position.
        //
        // The graveyard mask stays. It is constant across *examples* but varies
        // across *cells*, and the trunk is fully convolutional — this plane is
        // the only thing telling it which six cells decide the game.
        plane(&mut |i| has(state.graveyards, i as u8) as u8, &mut out);
        for side in [me, 1 - me] {
            let m = state.money[side as usize].min(255) as u8;
            plane(&mut |_| m, &mut out);
        }
        for side in [me, 1 - me] {
            for slot in 0..LEGACY_NUM_BUYABLE {
                let n = state.reinforcements[side as usize][slot];
                plane(&mut |_| n, &mut out);
            }
        }
        // Turns remaining before the cap forces adjudication. Raw count, like
        // money and reinforcements — the net sees 0..=MAX_TURNS, not a fraction.
        //
        // Appended **last** on purpose: every earlier plane index keeps its
        // meaning, so the watchdog's hardcoded offsets and any older reasoning
        // about the layout stay correct.
        let left = state.turns_left().min(MAX_TURNS).min(255) as u8;
        plane(&mut |_| left, &mut out);
        debug_assert_eq!(out.len(), PLANES * NUM_CELLS);
        out
    }

    fn encode_state(state: &Self::State) -> Vec<u8> {
        if state.spells_enabled {
            state.encode_state_v8()
        } else if state.can_encode_v4() {
            let mut buf = [0u8; STATE_WORDS * 8];
            state.encode_into(&mut buf);
            buf[..STATE_BYTES].to_vec()
        } else if state.needs_v7_encoding() {
            state.encode_state_v7()
        } else if state.has_basic_necros() {
            state.encode_state_v5()
        } else {
            state.encode_state_v6()
        }
    }

    fn decode_state(bytes: &[u8]) -> Result<Self::State> {
        let is_v8 = bytes.len() > STATE_BYTES_V7
            && (bytes[STATE_BYTES_V6 + 2] & FLAG_SPELLS_ENABLED) != 0;
        let (has_map, has_turn_cap, has_mp, has_v5, has_v6, has_v7) = if is_v8 {
            (true, true, true, true, true, true)
        } else {
            match bytes.len() {
                LEGACY_STATE_BYTES => (false, false, false, false, false, false),
                STATE_BYTES_V2 => (true, false, false, false, false, false),
                STATE_BYTES_V3 => (true, true, false, false, false, false),
                STATE_BYTES => (true, true, true, false, false, false),
                STATE_BYTES_V5 => (true, true, true, true, false, false),
                STATE_BYTES_V6 => (true, true, true, true, true, false),
                STATE_BYTES_V7 => (true, true, true, true, true, true),
                got => bail!(
                    "minions state: expected >{STATE_BYTES_V7} (v8) / {STATE_BYTES_V7} (v7) / {STATE_BYTES_V6} (v6) / {STATE_BYTES_V5} (v5) / {STATE_BYTES} (v4) / {STATE_BYTES_V3} (v3) / {STATE_BYTES_V2} (v2) / {LEGACY_STATE_BYTES} (legacy) bytes, got {got}"
                ),
            }
        };
        let mut s = MinionsState {
            cells: [0; NUM_CELLS],
            pstate: [0; NUM_CELLS],
            money: [0; 2],
            reinforcements: [[0; NUM_BUYABLE]; 2],
            nw_hist: [0; ADJ_WINDOW],
            side: 0,
            phase: PHASE_ATTACK,
            turn: 0,
            ply: 0,
            winner: 0,
            graveyards: DEFAULT_GRAVEYARD_BB,
            water: 0,
            turn_cap: MAX_TURNS,
            scores: [0, 0],
            points_to_win: 1,
            spawn_locked: false,
            post_reset_same_turn: false,
            avail: [CLASSIC_AVAIL, CLASSIC_AVAIL],
            roster: &CLASSIC_UNIT_TABLE,
            necros: [NECRO_BASIC; 2],
            adv_necro_sel: false,
            necros_used: [0, 0],
            necro_pick_pending: [false, false],
            spells_enabled: is_v8,
            spells: None,
        };
        let mut o = 0;
        s.cells.copy_from_slice(&bytes[o..o + NUM_CELLS]);
        o += NUM_CELLS;
        s.pstate.copy_from_slice(&bytes[o..o + NUM_CELLS]);
        o += NUM_CELLS;
        for m in s.money.iter_mut() {
            *m = u16::from_le_bytes([bytes[o], bytes[o + 1]]);
            o += 2;
        }
        for side in s.reinforcements.iter_mut() {
            side[..LEGACY_NUM_BUYABLE].copy_from_slice(&bytes[o..o + LEGACY_NUM_BUYABLE]);
            o += LEGACY_NUM_BUYABLE;
        }
        for v in s.nw_hist.iter_mut() {
            *v = i16::from_le_bytes([bytes[o], bytes[o + 1]]);
            o += 2;
        }
        s.side = bytes[o];
        s.phase = bytes[o + 1];
        s.turn = u16::from_le_bytes([bytes[o + 2], bytes[o + 3]]);
        s.ply = u32::from_le_bytes([bytes[o + 4], bytes[o + 5], bytes[o + 6], bytes[o + 7]]);
        s.winner = bytes[o + 8];
        if has_map {
            let gy_off = LEGACY_STATE_BYTES;
            s.graveyards = u128::from_le_bytes(bytes[gy_off..gy_off + 16].try_into().unwrap());
            s.water = u128::from_le_bytes(bytes[gy_off + 16..gy_off + 32].try_into().unwrap());
            if s.graveyards & !FULL != 0 {
                bail!("minions state: graveyards mask has out-of-board bits");
            }
            if s.water & !FULL != 0 {
                bail!("minions state: water mask has out-of-board bits");
            }
            if s.graveyards & s.water != 0 {
                bail!("minions state: graveyards and water masks overlap");
            }
        }
        if has_turn_cap {
            s.turn_cap = u16::from_le_bytes([bytes[STATE_BYTES_V2], bytes[STATE_BYTES_V2 + 1]]);
        }
        if has_mp {
            s.scores = [bytes[STATE_BYTES_V3], bytes[STATE_BYTES_V3 + 1]];
            s.points_to_win = bytes[STATE_BYTES_V3 + 2];
            let flags = bytes[STATE_BYTES_V3 + 3];
            if flags & !(FLAG_SPAWN_LOCKED | FLAG_POST_RESET_SAME_TURN) != 0 {
                bail!("minions state: reserved flags bits set ({flags:#04x})");
            }
            if s.points_to_win < 1 || s.scores[0] > s.points_to_win || s.scores[1] > s.points_to_win
            {
                bail!(
                    "minions state: invalid scores {:?} for points_to_win {}",
                    s.scores,
                    s.points_to_win
                );
            }
            s.spawn_locked = flags & FLAG_SPAWN_LOCKED != 0;
            s.post_reset_same_turn = flags & FLAG_POST_RESET_SAME_TURN != 0;
        } else {
            s.spawn_locked = s.turn == 0;
        }

        if has_v5 {
            let mut v5_off = STATE_BYTES;
            let extra = NUM_BUYABLE - LEGACY_NUM_BUYABLE;
            for side in s.reinforcements.iter_mut() {
                side[LEGACY_NUM_BUYABLE..].copy_from_slice(&bytes[v5_off..v5_off + extra]);
                v5_off += extra;
            }
            s.avail[0] = u32::from_le_bytes(bytes[v5_off..v5_off + 4].try_into().unwrap());
            s.avail[1] = u32::from_le_bytes(bytes[v5_off + 4..v5_off + 8].try_into().unwrap());
            v5_off += 8;
            let mut slots = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
            for (si, slot) in slots.iter_mut().enumerate() {
                let raw: [u8; 8] = bytes[v5_off..v5_off + 8].try_into().unwrap();
                let def = UnitDef::from_bytes(raw);
                if !def.is_valid_slot() {
                    bail!("minions state: invalid UnitDef in v5 roster slot {si}: {def:?}");
                }
                *slot = def;
                v5_off += 8;
            }
            debug_assert_eq!(v5_off, STATE_BYTES_V5);
            s.roster = UnitTable::intern(&slots);
            for (side, &mask) in s.avail.iter().enumerate() {
                if mask & 1 != 0 || (mask & !s.roster.occupied_mask) != 0 {
                    bail!(
                        "minions state: invalid avail[{side}]={mask:#010x} for occupied_mask={:#010x}",
                        s.roster.occupied_mask
                    );
                }
            }
            if has_v6 {
                for side in 0..2usize {
                    let off = STATE_BYTES_V5 + side * 10;
                    let raw: [u8; 10] = bytes[off..off + 10].try_into().unwrap();
                    let spec = NecroSpec::from_bytes(raw);
                    if !spec.is_valid() {
                        bail!("minions state: invalid NecroSpec for side {side}: {spec:?}");
                    }
                    s.necros[side] = spec;
                }
                if has_v7 {
                    let used0 = bytes[STATE_BYTES_V6];
                    let used1 = bytes[STATE_BYTES_V6 + 1];
                    let pflags = bytes[STATE_BYTES_V6 + 2];
                    let valid_pflags = if is_v8 {
                        FLAG_V8_VALID_MASK
                    } else {
                        FLAG_V7_VALID_MASK
                    };
                    if (pflags & !valid_pflags) != 0 {
                        bail!("minions state: reserved v7/v8 pending_flags bits set ({pflags:#04x})");
                    }
                    s.necros_used = [used0, used1];
                    s.necro_pick_pending = [
                        (pflags & FLAG_NECRO_PENDING_0) != 0,
                        (pflags & FLAG_NECRO_PENDING_1) != 0,
                    ];
                    s.adv_necro_sel = (pflags & FLAG_ADV_NECRO_SEL) != 0;
                    if is_v8 {
                        let mut cur = STATE_BYTES_V7;
                        let fixed_min = 1 + 1 + 8 + 8 + 1 + 1 + 2 + 2 + 2 + 6 * NUM_SPELLS + 1 + 1;
                        if bytes.len() < cur + fixed_min {
                            bail!("minions state: truncated v8 spell trailer");
                        }
                        let spell_ver = bytes[cur];
                        cur += 1;
                        if spell_ver != SPELL_WIRE_VERSION_V1
                            && spell_ver != SPELL_WIRE_VERSION_V2
                            && spell_ver != SPELL_WIRE_VERSION_V3
                        {
                            bail!("minions state: unsupported v8 spell_ver {spell_ver}");
                        }
                        let offer_mode_b = bytes[cur];
                        cur += 1;
                        if offer_mode_b > 1 {
                            bail!("minions state: invalid v8 offer_mode {offer_mode_b}");
                        }
                        let offer_mode = offer_mode_b != 0;
                        let active_mask =
                            u64::from_le_bytes(bytes[cur..cur + 8].try_into().unwrap());
                        cur += 8;
                        let deck_seed =
                            u64::from_le_bytes(bytes[cur..cur + 8].try_into().unwrap());
                        cur += 8;
                        let mana = bytes[cur] as i8;
                        cur += 1;
                        let inf_mana_b = bytes[cur];
                        cur += 1;
                        if inf_mana_b > 1 {
                            bail!("minions state: invalid v8 inf_mana {inf_mana_b}");
                        }
                        let inf_mana = inf_mana_b != 0;
                        let mana_drains = [bytes[cur], bytes[cur + 1]];
                        cur += 2;
                        let pub_passed_cnt = [bytes[cur], bytes[cur + 1]];
                        cur += 2;
                        let oa = bytes[cur];
                        let ob = bytes[cur + 1];
                        cur += 2;
                        let mut offered = if oa == 0xFF && ob == 0xFF {
                            None
                        } else if ob == 0xFE {
                            let Some(sa) = SpellId::from_u8(oa) else {
                                bail!("minions state: invalid v8 offered[0] {oa}");
                            };
                            Some(OfferPool::from_slice(&[sa]))
                        } else {
                            let Some(sa) = SpellId::from_u8(oa) else {
                                bail!("minions state: invalid v8 offered[0] {oa}");
                            };
                            let Some(sb) = SpellId::from_u8(ob) else {
                                bail!("minions state: invalid v8 offered[1] {ob}");
                            };
                            Some(OfferPool::from_pair(sa, sb))
                        };
                        let mut deck_counts = [0u8; NUM_SPELLS];
                        deck_counts.copy_from_slice(&bytes[cur..cur + NUM_SPELLS]);
                        cur += NUM_SPELLS;
                        let mut hands = [[0u8; NUM_SPELLS]; 2];
                        hands[0].copy_from_slice(&bytes[cur..cur + NUM_SPELLS]);
                        cur += NUM_SPELLS;
                        hands[1].copy_from_slice(&bytes[cur..cur + NUM_SPELLS]);
                        cur += NUM_SPELLS;
                        let mut pub_spent = [0u8; NUM_SPELLS];
                        pub_spent.copy_from_slice(&bytes[cur..cur + NUM_SPELLS]);
                        cur += NUM_SPELLS;
                        let mut passed = [[0u8; NUM_SPELLS]; 2];
                        passed[0].copy_from_slice(&bytes[cur..cur + NUM_SPELLS]);
                        cur += NUM_SPELLS;
                        passed[1].copy_from_slice(&bytes[cur..cur + NUM_SPELLS]);
                        cur += NUM_SPELLS;

                        let n_durs = bytes[cur] as usize;
                        cur += 1;
                        if bytes.len() < cur + n_durs * 9 + 1 {
                            bail!("minions state: truncated v8 unit_durs trailer");
                        }
                        let mut unit_durs = [UnitDur::EMPTY; NUM_CELLS];
                        for _ in 0..n_durs {
                            let cell = bytes[cur] as usize;
                            cur += 1;
                            if cell >= NUM_CELLS {
                                bail!("minions state: invalid v8 dur cell {cell}");
                            }
                            let raw: [u8; 8] = bytes[cur..cur + 8].try_into().unwrap();
                            cur += 8;
                            unit_durs[cell] = UnitDur::from_bytes(raw);
                        }
                        let n_dmg = bytes[cur] as usize;
                        cur += 1;
                        if bytes.len() < cur + n_dmg * 3 {
                            bail!("minions state: truncated v8 dmg_hi trailer");
                        }
                        let mut dmg_hi = [0u16; NUM_CELLS];
                        for _ in 0..n_dmg {
                            let cell = bytes[cur] as usize;
                            cur += 1;
                            if cell >= NUM_CELLS {
                                bail!("minions state: invalid v8 dmg_hi cell {cell}");
                            }
                            dmg_hi[cell] = u16::from_le_bytes([bytes[cur], bytes[cur + 1]]);
                            cur += 2;
                        }
                        let mut terrains = [NO_CELL; NUM_TERRAINS];
                        let mut blockades = [0 as Bb; 2];
                        let mut terrain_necro_just_picked = [false; 2];
                        let mut deck_mode = DeckMode::SharedDeck;
                        let mut per_team_side1: Option<Box<PerTeamSide1Deck>> = None;
                        if spell_ver == SPELL_WIRE_VERSION_V1 {
                            if bytes.len() != cur {
                                bail!(
                                    "minions state: v8 v1 trailer length mismatch (got {}, expected {})",
                                    bytes.len(),
                                    cur
                                );
                            }
                        } else {
                            if bytes.len() < cur + NUM_TERRAINS + 2 {
                                bail!("minions state: truncated v8 v2 terrain/blockade trailer");
                            }
                            terrains.copy_from_slice(&bytes[cur..cur + NUM_TERRAINS]);
                            cur += NUM_TERRAINS;
                            let just_b = bytes[cur];
                            cur += 1;
                            if just_b > 3 {
                                bail!("minions state: invalid v8 v2 terrain_necro_just_picked {just_b}");
                            }
                            terrain_necro_just_picked = [(just_b & 1) != 0, (just_b & 2) != 0];
                            let n_blk = bytes[cur] as usize;
                            cur += 1;
                            if spell_ver == SPELL_WIRE_VERSION_V2 {
                                if bytes.len() != cur + n_blk * 2 {
                                    bail!(
                                        "minions state: v8 v2 trailer length mismatch (got {}, expected {})",
                                        bytes.len(),
                                        cur + n_blk * 2
                                    );
                                }
                            } else if bytes.len() < cur + n_blk * 2 + 2 {
                                bail!("minions state: truncated v8 v3 trailer");
                            }
                            let mut seen_terr: Bb = 0;
                            for (ti, &tcell) in terrains.iter().enumerate() {
                                if tcell == NO_CELL {
                                    continue;
                                }
                                if (tcell as usize) >= NUM_CELLS {
                                    bail!("minions state: invalid v8 v2 terrain[{ti}] cell {tcell}");
                                }
                                if has(s.water | s.graveyards, tcell) {
                                    bail!(
                                        "minions state: v8 v2 terrain[{ti}] on water/graveyard cell {tcell}"
                                    );
                                }
                                if has(seen_terr, tcell) {
                                    bail!("minions state: duplicate v8 v2 terrain cell {tcell}");
                                }
                                seen_terr |= bit(tcell);
                            }
                            for _ in 0..n_blk {
                                let owner = bytes[cur];
                                let cell = bytes[cur + 1];
                                cur += 2;
                                if owner > 1 || (cell as usize) >= NUM_CELLS {
                                    bail!("minions state: invalid v8 v2 blockade ({owner}, {cell})");
                                }
                                if s.cells[cell as usize] != 0
                                    || has(s.water | s.graveyards, cell)
                                    || has(blockades[0] | blockades[1], cell)
                                {
                                    bail!(
                                        "minions state: invalid v8 v2 blockade placement on cell {cell}"
                                    );
                                }
                                blockades[owner as usize] |= bit(cell);
                            }
                            if spell_ver == SPELL_WIRE_VERSION_V3 {
                                let dm_b = bytes[cur];
                                cur += 1;
                                deck_mode = match dm_b {
                                    0 => DeckMode::SharedDeck,
                                    1 => DeckMode::PerTeamDeck,
                                    _ => bail!("minions state: invalid v8 v3 deck_mode {dm_b}"),
                                };
                                let extra_len = bytes[cur] as usize;
                                cur += 1;
                                if cur + extra_len > bytes.len() {
                                    bail!(
                                        "minions state: v8 v3 trailer truncated (len={}, need={})",
                                        bytes.len(),
                                        cur + extra_len
                                    );
                                }
                                if extra_len > 0 {
                                    let Some(ref mut pool) = offered else {
                                        bail!("minions state: v8 v3 extra offer cards without base pair");
                                    };
                                    for _ in 0..extra_len {
                                        let cid = bytes[cur];
                                        cur += 1;
                                        let Some(sp_id) = SpellId::from_u8(cid) else {
                                            bail!("minions state: invalid v8 v3 offered card {cid}");
                                        };
                                        if !pool.push(sp_id) {
                                            bail!("minions state: v8 v3 offered pool exceeded MAX_OFFER");
                                        }
                                    }
                                }
                                if cur < bytes.len() {
                                    let has_s1 = bytes[cur];
                                    cur += 1;
                                    match has_s1 {
                                        0 => {
                                            if cur != bytes.len() {
                                                bail!("minions state: trailing bytes after v8 v3 header");
                                            }
                                        }
                                        1 => {
                                            if bytes.len() != cur + 2 * NUM_SPELLS {
                                                bail!("minions state: truncated v8 v3 per_team_side1");
                                            }
                                            let mut s1_deck = [0u8; NUM_SPELLS];
                                            let mut s1_spent = [0u8; NUM_SPELLS];
                                            s1_deck.copy_from_slice(&bytes[cur..cur + NUM_SPELLS]);
                                            cur += NUM_SPELLS;
                                            s1_spent.copy_from_slice(&bytes[cur..cur + NUM_SPELLS]);
                                            per_team_side1 = Some(Box::new(PerTeamSide1Deck {
                                                deck_counts: s1_deck,
                                                pub_spent: s1_spent,
                                            }));
                                        }
                                        _ => bail!("minions state: invalid v8 v3 has_s1 flag {has_s1}"),
                                    }
                                }
                            }
                        }
                        let has_any_dur = unit_durs.iter().any(|d| !d.is_empty());
                        let cold = SpellColdState {
                            active_mask,
                            offer_mode,
                            deck_mode,
                            deck_seed,
                            deck_counts,
                            hands,
                            pub_spent,
                            passed,
                            pub_passed_cnt,
                            offered,
                            per_team_side1,
                        };
                        s.spells = Some(Box::new(SpellState {
                            unit_durs,
                            dmg_hi,
                            mana,
                            inf_mana,
                            mana_drains,
                            has_any_dur,
                            turn_spawn_grant: 0,
                            spawn_grants: [SpawnGrant::default(); MAX_SPAWN_GRANTS],
                            n_spawn_grants: 0,
                            next_grant_order: 0,
                            terrains,
                            blockades,
                            terrain_necro_just_picked,
                            repeat_spell: false,
                            crit_stacks: [0; NUM_CELLS],
                            last_attack_target: [NO_CELL; NUM_CELLS],
                            force_backed: 0,
                            cold: Arc::new(cold),
                        }));
                    }
                    // M1 fix: validate `necros_used` AFTER decoding V8 `s.spells` (`active_mask`),
                    // so Wave-3 states validate against `0xFF` (8 adv necros) while Wave 1/2 use `0x7F` (7).
                    let adv_mask = s.adv_necro_mask();
                    if (used0 & !adv_mask) != 0 || (used1 & !adv_mask) != 0 {
                        bail!(
                            "minions state: invalid v7/v8 necros_used masks [{used0:#04x}, {used1:#04x}] for adv_mask={adv_mask:#04x}"
                        );
                    }
                    for side in 0..2usize {
                        if s.necro_pick_pending[side] {
                            if s.necros[side] != NECRO_BASIC {
                                bail!(
                                    "minions state: v7/v8 side {side} has necro_pick_pending=true with non-basic necro {:?}",
                                    s.necros[side]
                                );
                            }
                            if s.necros_used[side] == adv_mask {
                                bail!(
                                    "minions state: v7/v8 side {side} has necro_pick_pending=true with unwrapped necros_used={adv_mask:#04x}"
                                );
                            }
                        } else if let Some(k) = s.necro_adv_slot(s.necros[side]) {
                            if (s.necros_used[side] & (1u8 << k)) == 0 {
                                bail!(
                                    "minions state: v7/v8 side {side} active advanced necro slot {k} missing from necros_used={:#04x}",
                                    s.necros_used[side]
                                );
                            }
                        }
                    }
                } else {
                    for side in 0..2usize {
                        if let Some(k) = s.necros[side].adv_slot() {
                            s.necros_used[side] |= 1u8 << k;
                        }
                    }
                }
            }
        } else {
            // Remap legacy v1..v4 side-1 cell bytes `7..=12` -> `27..=32`.
            for (i, c) in s.cells.iter_mut().enumerate() {
                if *c as usize > 2 * LEGACY_NUM_UNITS {
                    bail!("minions state: bad legacy cell byte {} at {}", *c, cell_name(i as u8));
                }
                if *c > LEGACY_NUM_UNITS as u8 {
                    *c = (*c - LEGACY_NUM_UNITS as u8) + NUM_UNITS as u8;
                }
            }
        }

        for (i, &c) in s.cells.iter().enumerate() {
            if c as usize > 2 * NUM_UNITS {
                bail!("minions state: bad cell byte {c} at {}", cell_name(i as u8));
            }
            if c != 0 {
                let u = cell_unit(c);
                if !s.roster.is_occupied(u) {
                    bail!(
                        "minions state: unoccupied unit {:?} at {}",
                        u,
                        cell_name(i as u8)
                    );
                }
                if has(s.water, i as u8) && !s.effective_stats_at(i as u8).flying {
                    bail!(
                        "minions state: non-flying unit {:?} on water cell {}",
                        u,
                        cell_name(i as u8)
                    );
                }
            }
        }
        if s.side > 1 || s.phase > PHASE_SPAWN || s.winner > 3 {
            bail!("minions state: bad side/phase/winner byte");
        }

        Ok(s)
    }

    fn encode_move(mv: &Self::Move) -> Vec<u8> {
        match *mv {
            MinionsMove::Move { from, to } => vec![0, from, to],
            MinionsMove::Cycle { .. } => {
                let mut v = vec![5];
                v.extend_from_slice(mv.cycle_cells());
                v
            }
            MinionsMove::Attack { from, to } => vec![1, from, to],
            MinionsMove::Buy(u) => vec![2, u.0],
            MinionsMove::Spawn { unit, at } => vec![3, unit.0, at],
            MinionsMove::EndPhase => vec![4],
            MinionsMove::Resign => vec![6],
            MinionsMove::Exile { at } => vec![7, at],
            MinionsMove::AttackSplit { from, to, dmg } => vec![8, from, to, dmg],
            MinionsMove::PickNecro(slot) => vec![9, slot],
            MinionsMove::CastSpell { spell, target } => vec![10, spell as u8, target],
            MinionsMove::CastSpell2 {
                spell,
                target,
                target2,
            } => vec![13, spell as u8, target, target2],
            MinionsMove::SpawnTerrain { unit, terrain, dst } => vec![14, unit, terrain, dst],
            MinionsMove::CastSpell3 {
                spell,
                target,
                target2,
                arg,
            } => vec![15, spell as u8, target, target2, arg],
            MinionsMove::DiscardSpell { spell } => vec![11, spell as u8],
            MinionsMove::PickSpell { idx } => vec![12, idx],
        }
    }

    fn decode_move(bytes: &[u8]) -> Result<Self::Move> {
        let unit = |b: u8| Unit::from_index(b).ok_or_else(|| anyhow!("bad unit index {b}"));
        let spell = |b: u8| SpellId::from_u8(b).ok_or_else(|| anyhow!("bad spell index {b}"));
        Ok(match *bytes {
            [0, from, to] => MinionsMove::Move { from, to },
            [1, from, to] => MinionsMove::Attack { from, to },
            [2, u] => MinionsMove::Buy(unit(u)?),
            [3, u, at] => MinionsMove::Spawn { unit: unit(u)?, at },
            [4] => MinionsMove::EndPhase,
            [5, ref cells @ ..] if (2..=MAX_CYCLE).contains(&cells.len()) => {
                MinionsMove::cycle(cells)
            }
            [6] => MinionsMove::Resign,
            [7, at] => MinionsMove::Exile { at },
            [8, from, to, dmg] => MinionsMove::AttackSplit { from, to, dmg },
            [9, slot] if (slot as usize) < N_ADV_NECROS_FULL => MinionsMove::PickNecro(slot),
            [10, sp, target] => MinionsMove::CastSpell {
                spell: spell(sp)?,
                target,
            },
            [11, sp] => MinionsMove::DiscardSpell { spell: spell(sp)? },
            [12, idx] if (idx as usize) < MAX_OFFER => MinionsMove::PickSpell { idx },
            [13, sp, target, target2] => MinionsMove::CastSpell2 {
                spell: spell(sp)?,
                target,
                target2,
            },
            [14, unit, terrain, dst] => MinionsMove::SpawnTerrain { unit, terrain, dst },
            [15, sp, target, target2, arg] => MinionsMove::CastSpell3 {
                spell: spell(sp)?,
                target,
                target2,
                arg,
            },
            _ => bail!("invalid minions move bytes (len={})", bytes.len()),
        })
    }
}

/// Wire size of a legacy encoded state (before per-state `graveyards` / `water` bitmasks).
pub const LEGACY_STATE_BYTES: usize = NUM_CELLS // cells
    + NUM_CELLS                                 // pstate
    + 4                                         // money
    + 2 * LEGACY_NUM_BUYABLE                    // legacy 5 reinforcements/side
    + 2 * ADJ_WINDOW                            // nw_hist
    + 1 + 1 + 2 + 4 + 1;                        // side, phase, turn, ply, winner

/// Byte offset of `ply` (`u32 LE`) in legacy through v5 encoded states.
pub const PLY_OFFSET: usize = LEGACY_STATE_BYTES - 5;

/// [`LEGACY_STATE_BYTES`] in whole 8-byte words, for [`MinionsState::key`].
pub const LEGACY_STATE_WORDS: usize = LEGACY_STATE_BYTES.div_ceil(8);

/// Wire size of a v2 encoded state: legacy layout plus `graveyards` (16B) and `water` (16B) u128 LE bitmasks.
pub const STATE_BYTES_V2: usize = LEGACY_STATE_BYTES + 32;

/// Wire size of a v3 encoded state: v2 layout plus `turn_cap` (2B u16 LE; `0` = no turn cap).
pub const STATE_BYTES_V3: usize = STATE_BYTES_V2 + 2;

/// Flags bit in v4 wire suffix: active side is spawn-locked on a fresh board.
pub const FLAG_SPAWN_LOCKED: u8 = 0x01;
/// Flags bit in v4 wire suffix: mid-turn post-reset Phase B (`Resign` disabled until `end_turn`).
pub const FLAG_POST_RESET_SAME_TURN: u8 = 0x02;

/// Wire size of a v4 encoded state: v3 layout plus `[scores[0], scores[1], points_to_win, flags]` (4B).
pub const STATE_BYTES: usize = STATE_BYTES_V3 + 4;

/// [`STATE_BYTES`] in whole 8-byte words.
pub const STATE_WORDS: usize = STATE_BYTES.div_ceil(8);

/// Wire size of a v5 encoded state (append-only over v4):
/// v4 layout (with raw `0..=52` cells) plus extra `2 * 20` reinforcements, `avail: [u32; 2]` (8B),
/// and `24 * 8B UnitDef` roster slots (`513 B` on board10 / `411 B` on 7x7).
pub const STATE_BYTES_V5: usize =
    STATE_BYTES + 2 * (NUM_BUYABLE - LEGACY_NUM_BUYABLE) + 8 + MAX_ROSTER_SLOTS * 8;

/// [`STATE_BYTES_V5`] in whole 8-byte words.
pub const STATE_V5_WORDS: usize = STATE_BYTES_V5.div_ceil(8);

/// Wire size of a v6 encoded state (append-only over v5):
/// v5 layout plus `2 * 10B` per-side [`NecroSpec`] (`533 B` on board10 / `431 B` on 7x7).
pub const STATE_BYTES_V6: usize = STATE_BYTES_V5 + 20;

/// Flags bit in v7 wire suffix: side 0 must pick an advanced Necromancer before acting.
pub const FLAG_NECRO_PENDING_0: u8 = 0x01;
/// Flags bit in v7 wire suffix: side 1 must pick an advanced Necromancer before acting.
pub const FLAG_NECRO_PENDING_1: u8 = 0x02;
/// Flags bit in v7 wire suffix: board-reset advanced Necromancer selection is enabled.
pub const FLAG_ADV_NECRO_SEL: u8 = 0x04;
/// Flags bit in v8 wire suffix: Spell Era enabled (variable-length V8 spell trailer follows).
pub const FLAG_SPELLS_ENABLED: u8 = 0x08;
/// Valid bitmask for the v7 `pending_flags` byte (when `!spells_enabled`).
pub const FLAG_V7_VALID_MASK: u8 = FLAG_NECRO_PENDING_0 | FLAG_NECRO_PENDING_1 | FLAG_ADV_NECRO_SEL;
/// Valid bitmask for the v8 `pending_flags` byte (when `spells_enabled`).
pub const FLAG_V8_VALID_MASK: u8 = FLAG_V7_VALID_MASK | FLAG_SPELLS_ENABLED;
/// Version tag byte at the start of the V8 spell wire trailer (Wave 1/2 compatible).
pub const SPELL_WIRE_VERSION: u8 = 1;
/// Alias for Wave 1/2 V8 spell wire trailer version (`1`).
pub const SPELL_WIRE_VERSION_V1: u8 = 1;
/// Wave-3+ V8 spell wire trailer version (`2`), appending terrains, `terrain_necro_just_picked`, and blockades.
pub const SPELL_WIRE_VERSION_V2: u8 = 2;
/// Generaling / `OfferPool` V8 spell wire trailer version (`3`), appending `deck_mode` and extra offer slots.
pub const SPELL_WIRE_VERSION_V3: u8 = 3;

/// Per-board transition delta returned by [`MinionsState::step_board_for_match`], expressed
/// relative to the turn-start max-doom-rebate baseline so `adjusted_spend_me` is strictly `u16`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoardStepDelta {
    /// Raw mid-turn gold spent on `Buy` moves on this board.
    pub buy_spend: u16,
    /// Actual mid-turn friendly `ImpendingDoom` rebate collected on this board (via Exile/Blink).
    pub doom_rebate_collected: u16,
    /// Turn-start `max_collectable_doom_rebate(me)` baseline for this board.
    pub max_doom_rebate: u16,
    /// Strictly unsigned adjusted spend: `buy_spend + (max_doom_rebate - doom_rebate_collected)`.
    /// Collecting all mid-turn doom rebates and buying nothing equals `0`.
    pub adjusted_spend_me: u16,
    /// End-of-turn income on this board: EOT doom rebates + `max(0, graveyards_held + base_income - thaumaturgy_penalty)`.
    pub eot_income_me: u16,
    /// Immediate opponent rebates from enemy units killed on this board.
    pub rebate_opp: u16,
    /// Board points scored by the mover on this board (`0` or `1`).
    pub d_points_me: u8,
    /// Board points scored by the opponent on this board (`0` or `1`).
    pub d_points_opp: u8,
    /// Offer-row slot index claimed by this board (for `MatchState` single EOT flush of unpicked offers).
    pub offer_pick_slot: Option<u8>,
    /// Resulting post-turn board state (ready for opponent's turn; global deck/turn untouched).
    pub next_board: MinionsState,
}

/// Wire size of a v7 encoded state (append-only over v6):
/// v6 layout plus `[necros_used[0], necros_used[1], pending_flags]` (`536 B` on board10 / `434 B` on 7x7).
pub const STATE_BYTES_V7: usize = STATE_BYTES_V6 + 3;

impl Solver for Minions {
    fn choose_move(state: &Self::State) -> SearchOutcome<Self::Move> {
        greedy_move(state)
    }

    /// The trained net, playing a whole turn per search — see
    /// [`crate::net_seat`]. Returns `None` unless `serve --net-dir` configured
    /// one, so asking to play the net without weights is a clear failure rather
    /// than a silent fallback to the greedy heuristic.
    fn choose_move_external(
        state: &Self::State,
        budget: SolverBudget,
    ) -> Option<Result<SearchOutcome<Self::Move>>> {
        net_seat_choose(state, budget)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::idx;
    use crate::solver::greedy_move;

    /// (2026-11-15) byte_mask (SIMD with an overlapping tail load) against the scalar definition.
    #[test]
    fn byte_mask_matches_scalar() {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..2000 {
            let mut cells = [0u8; NUM_CELLS];
            for c in cells.iter_mut() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *c = if x & 3 == 0 { 0 } else { (x >> 8) as u8 % 40 };
            }
            for lo in 0..40u8 {
                for hi in lo..40u8 {
                    let want = cells.iter().enumerate().fold(0u128, |m, (i, &c)| m | u128::from(lo <= c && c <= hi) << i);
                    assert_eq!(byte_mask(&cells, lo, hi), want, "lo {lo} hi {hi}");
                }
            }
        }
    }

    fn play(state: &MinionsState, mvs: &[MinionsMove]) -> MinionsState {
        let mut s = state.clone();
        for mv in mvs {
            assert!(
                Minions::is_legal(&s, mv),
                "illegal move {mv} in\n{}",
                s.render()
            );
            s = Minions::apply(&s, mv);
        }
        s
    }

    /// Get both sides past the opening turn, into normal attack→spawn turns.
    fn after_opening() -> MinionsState {
        let s = Minions::initial_state();
        let s = play(&s, &[MinionsMove::EndPhase]); // first player, no spawn phase
        assert_eq!(s.side, 1);
        s
    }

    #[test]
    fn initial_position_matches_the_reference_setup() {
        let s = Minions::initial_state();
        assert_eq!(Minions::outcome(&s), Outcome::InProgress);
        assert_eq!(s.piece_at(NECRO_START[0]), Some((0, Unit::NECROMANCER)));
        assert_eq!(s.piece_at(NECRO_START[1]), Some((1, Unit::NECROMANCER)));
        for side in 0..2u8 {
            let zombies = (0..NUM_CELLS as u8)
                .filter(|&i| s.piece_at(i) == Some((side, Unit::ZOMBIE)))
                .count();
            assert_eq!(zombies, 6, "side {side} should open with six zombies");
        }
        assert_eq!(s.money, [0, START_MONEY_SECOND]);
        assert_eq!(s.reinforcements, [START_REINFORCEMENTS; 2]);
        assert_eq!(
            s.nw_hist,
            [-(START_MONEY_SECOND as i16); ADJ_WINDOW],
            "equal starting reinforcements must leave initial net-worth balance unchanged"
        );
    }

    #[test]
    fn starting_zombie_reinforcement_and_free_turn1_spawn() {
        let z_slot = Unit::ZOMBIE.reinforcement_slot().unwrap();
        let expected_reinf = [START_REINFORCEMENTS; 2];

        for s in [
            MinionsState::default(),
            MinionsState::with_bid(0),
            MinionsState::with_bid(5),
            MinionsState::with_bid(-4),
            MinionsState::with_map(DEFAULT_GRAVEYARD_BB, 0),
            MinionsState::with_map_and_bid(-3, DEFAULT_GRAVEYARD_BB, 0),
        ] {
            assert_eq!(s.reinforcements, expected_reinf);
            assert_eq!(s.reinforcements[0][z_slot], 1);
            assert_eq!(s.reinforcements[1][z_slot], 1);
        }

        // Balanced starting net worth with bid 0 includes the starting Zombie reinforcement.
        let even = MinionsState::with_bid(0);
        let board_and_reinf = (6 + 1) * even.buyable_stats(Unit::ZOMBIE).cost as u32;
        assert_eq!(net_worth(&even, 0), board_and_reinf);
        assert_eq!(net_worth(&even, 1), board_and_reinf);
        assert_eq!(even.nw_hist, [0; ADJ_WINDOW]);

        // On Turn 1 PHASE_SPAWN, side 1 can spawn its starting Zombie reinforcement for free.
        let s = after_opening();
        let money_before = s.money[1];
        let s = play(&s, &[MinionsMove::EndPhase]);
        assert_eq!(s.phase, PHASE_SPAWN);
        let at = *s
            .spawn_cells(1)
            .first()
            .expect("second player has spawn cells");
        let spawn_mv = MinionsMove::Spawn {
            unit: Unit::ZOMBIE,
            at,
        };
        assert!(Minions::is_legal(&s, &spawn_mv));
        let s = play(&s, &[spawn_mv]);
        assert_eq!(s.money[1], money_before, "spawning a reinforcement costs 0 gold");
        assert_eq!(s.reinforcements[1][z_slot], 0);
        assert_eq!(s.piece_at(at), Some((1, Unit::ZOMBIE)));
    }

    #[test]
    fn buy_allowed_all_turns_and_phases_while_spawn_stays_restricted() {
        let z_slot = Unit::ZOMBIE.reinforcement_slot().unwrap();

        // Turn 0 with negative bid: side 0 has 3 gold in PHASE_ATTACK.
        let t0 = MinionsState::with_bid(-3);
        assert_eq!((t0.turn, t0.side, t0.phase), (0, 0, PHASE_ATTACK));
        let legal_t0 = Minions::legal_moves(&t0);
        assert!(legal_t0.contains(&MinionsMove::Buy(Unit::ZOMBIE)));
        assert!(legal_t0.contains(&MinionsMove::Buy(Unit::WARG)));
        assert!(legal_t0.contains(&MinionsMove::Buy(Unit::GHOST)));
        assert!(
            !legal_t0.contains(&MinionsMove::Buy(Unit::SKELETON)),
            "Skeleton costs 4, unaffordable with 3 gold"
        );
        assert!(
            !legal_t0.contains(&MinionsMove::Buy(Unit::SERPENT)),
            "Serpent costs 4, unaffordable with 3 gold"
        );
        assert!(
            !legal_t0.iter().any(|m| matches!(m, MinionsMove::Spawn { .. })),
            "Spawn must remain illegal on Turn 0"
        );

        // Buying on Turn 0 spends gold, increments reinforcements, and stays in PHASE_ATTACK on Turn 0.
        let t0_after_buy = play(&t0, &[MinionsMove::Buy(Unit::ZOMBIE)]);
        assert_eq!((t0_after_buy.turn, t0_after_buy.side, t0_after_buy.phase), (0, 0, PHASE_ATTACK));
        assert_eq!(t0_after_buy.money[0], 1);
        assert_eq!(t0_after_buy.reinforcements[0][z_slot], 2);

        // Even a synthetic Turn 0 state with PHASE_SPAWN keeps Spawn disallowed while allowing Buy.
        let mut t0_syn_spawn = t0.clone();
        t0_syn_spawn.phase = PHASE_SPAWN;
        let legal_t0_syn = Minions::legal_moves(&t0_syn_spawn);
        assert!(legal_t0_syn.contains(&MinionsMove::Buy(Unit::ZOMBIE)));
        assert!(!legal_t0_syn.iter().any(|m| matches!(m, MinionsMove::Spawn { .. })));

        // Turn 1 PHASE_ATTACK: side 1 has START_MONEY_SECOND (3 gold).
        let t1_atk = after_opening();
        assert_eq!((t1_atk.turn, t1_atk.side, t1_atk.phase), (1, 1, PHASE_ATTACK));
        let legal_t1_atk = Minions::legal_moves(&t1_atk);
        assert!(legal_t1_atk.contains(&MinionsMove::Buy(Unit::ZOMBIE)));
        assert!(legal_t1_atk.contains(&MinionsMove::Buy(Unit::WARG)));
        assert!(!legal_t1_atk.contains(&MinionsMove::Buy(Unit::SKELETON)));
        assert!(!legal_t1_atk.iter().any(|m| matches!(m, MinionsMove::Spawn { .. })));

        // Greedy solver still refrains from buying during PHASE_ATTACK.
        let mut rich_atk = t1_atk.clone();
        rich_atk.money[1] = 20;
        assert!(!matches!(greedy_move(&rich_atk).best_move, MinionsMove::Buy(_)));

        // Buying during Turn 1 PHASE_ATTACK stays in PHASE_ATTACK; EndPhase enters PHASE_SPAWN where both Buy & Spawn work.
        let t1_atk_bought = play(&t1_atk, &[MinionsMove::Buy(Unit::ZOMBIE)]);
        assert_eq!(t1_atk_bought.phase, PHASE_ATTACK);
        assert_eq!(t1_atk_bought.money[1], 1);
        assert_eq!(t1_atk_bought.reinforcements[1][z_slot], 2);

        let mut t1_sp = play(&t1_atk_bought, &[MinionsMove::EndPhase]);
        t1_sp.money[1] = 4;
        assert_eq!(t1_sp.phase, PHASE_SPAWN);
        let legal_t1_sp = Minions::legal_moves(&t1_sp);
        assert!(legal_t1_sp.contains(&MinionsMove::Buy(Unit::SKELETON)));
        assert!(legal_t1_sp.iter().any(|m| matches!(m, MinionsMove::Spawn { unit: Unit::ZOMBIE, .. })));
    }

    #[test]
    fn opening_turn_has_no_spawn_phase() {
        let s = Minions::initial_state();
        let s = Minions::apply(&s, &MinionsMove::EndPhase);
        assert_eq!(
            s.side, 1,
            "opening EndPhase should hand over, not open a spawn phase"
        );
        assert_eq!(s.phase, PHASE_ATTACK);
        // The second player does get one.
        let s = Minions::apply(&s, &MinionsMove::EndPhase);
        assert_eq!(s.side, 1);
        assert_eq!(s.phase, PHASE_SPAWN);
    }

    #[test]
    fn a_position_always_has_a_legal_move() {
        let mut s = Minions::initial_state();
        // Up to the cap: past it the game is over and having no moves is correct.
        while !Minions::outcome(&s).is_terminal() {
            let moves = Minions::legal_moves(&s);
            assert!(!moves.is_empty(), "no legal move at turn {}", s.turn);
            s = Minions::apply(&s, &MinionsMove::EndPhase);
        }
        assert_eq!(s.turn, MAX_TURNS, "passing should run to the cap");
    }

    #[test]
    fn zombies_are_lumbering() {
        let mut s = Minions::initial_state();
        // Put an enemy zombie next to one of ours, then move ours and try to attack.
        let from = idx(0, 4);
        let target = idx(0, 6);
        s.cells[from as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[target as usize] = encode_cell(1, Unit::ZOMBIE);
        let dest = idx(0, 5);
        assert!(s.move_targets(from).contains(&dest));
        let moved = Minions::apply(&s, &MinionsMove::Move { from, to: dest });
        assert!(
            moved.attack_targets(dest).is_empty(),
            "a lumbering zombie must not move and attack in the same turn"
        );
        // Without moving first, the attack is on.
        s.cells[dest as usize] = encode_cell(0, Unit::ZOMBIE);
        assert!(s.attack_targets(dest).contains(&target));
    }

    #[test]
    #[cfg_attr(feature = "board10", ignore = "7x7 positions or fixtures")]
    fn enemies_block_a_path_but_friends_do_not() {
        let mut s = Minions::initial_state();
        // From d0 the only two-step route to d2 runs through d1, so whatever
        // sits on d1 decides whether d2 is reachable.
        let from = idx(3, 0);
        let corridor = idx(3, 1);
        let behind = idx(3, 2);
        s.cells[from as usize] = encode_cell(0, Unit::SERPENT); // speed 2, grounded
        assert!(s.move_targets(from).contains(&behind));

        let mut blocked = s.clone();
        blocked.cells[corridor as usize] = encode_cell(1, Unit::ZOMBIE);
        assert!(
            !blocked.move_targets(from).contains(&behind),
            "an enemy blocks the path"
        );
        assert!(
            !blocked.move_targets(from).contains(&corridor),
            "and cannot be landed on"
        );

        let mut friendly = s.clone();
        friendly.cells[corridor as usize] = encode_cell(0, Unit::ZOMBIE);
        assert!(
            friendly.move_targets(from).contains(&behind),
            "a friend does not block"
        );
        assert!(
            !friendly.move_targets(from).contains(&corridor),
            "but still occupies the cell"
        );
    }

    #[test]
    fn flying_ignores_enemy_units_on_the_way() {
        // Both fliers in this roster have speed 1, so flying never actually
        // changes a legal move here — the rule is implemented against the day a
        // faster flier or water is added, and this pins the mechanic itself.
        let mut s = Minions::initial_state();
        for u in [Unit::SKELETON, Unit::GHOST] {
            assert_eq!(
                s.buyable_stats(u).speed,
                1,
                "{} is no longer speed 1",
                s.buyable_stats(u).name
            );
        }
        let from = idx(5, 2);
        let occupied = idx(5, 3);
        s.cells[from as usize] = encode_cell(0, Unit::GHOST);
        s.cells[occupied as usize] = encode_cell(1, Unit::ZOMBIE);
        let targets = s.move_targets(from);
        assert!(
            !targets.contains(&occupied),
            "no unit lands on an occupied cell"
        );
        assert!(targets.iter().all(|&t| s.cells[t as usize] == 0));
    }

    #[test]
    fn damage_accumulates_within_a_turn_and_clears_after_it() {
        let mut s = after_opening();
        // Second player's ghost (defense 4) next to two of its enemies is not
        // our concern; put a first-player ghost next to a second-player warg.
        let ghost = idx(5, 5);
        let warg = idx(5, 6);
        s.side = 1;
        s.cells[ghost as usize] = encode_cell(0, Unit::GHOST);
        s.cells[warg as usize] = encode_cell(1, Unit::WARG); // 1 damage per hit

        let s1 = Minions::apply(
            &s,
            &MinionsMove::Attack {
                from: warg,
                to: ghost,
            },
        );
        assert_eq!(damage_of(s1.pstate[ghost as usize]), 1);
        assert!(
            s1.attack_targets(warg).is_empty(),
            "one attack per unit per turn"
        );

        // End the turn: damage is wiped.
        let s2 = play(&s1, &[MinionsMove::EndPhase, MinionsMove::EndPhase]);
        assert_eq!(damage_of(s2.pstate[ghost as usize]), 0);
        assert_eq!(s2.side, 0);
    }

    #[test]
    fn a_kill_pays_the_rebate_to_the_owner() {
        let mut s = after_opening();
        let skeleton = idx(5, 5); // 5 damage
        let serpent = idx(5, 6); // defense 1, rebate 2
        s.side = 0;
        s.cells[skeleton as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[serpent as usize] = encode_cell(1, Unit::SERPENT);
        let before = s.money[1];

        let s = Minions::apply(
            &s,
            &MinionsMove::Attack {
                from: skeleton,
                to: serpent,
            },
        );
        assert_eq!(s.cells[serpent as usize], 0, "serpent should be dead");
        assert_eq!(
            s.money[1],
            before + 2,
            "rebate goes to the dead unit's owner"
        );
    }

    #[test]
    fn unsummon_bounces_a_normal_unit_and_only_dents_a_persistent_one() {
        let mut s = after_opening();
        s.side = 0;
        let necro = NECRO_START[0];
        let victim = NEIGHBORS[necro as usize][0];

        // Non-persistent target: back to its owner's reinforcements.
        let mut a = s.clone();
        a.cells[victim as usize] = encode_cell(1, Unit::WARG);
        let a = Minions::apply(
            &a,
            &MinionsMove::Attack {
                from: necro,
                to: victim,
            },
        );
        assert_eq!(a.cells[victim as usize], 0);
        assert_eq!(
            a.reinforcements[1][Unit::WARG.reinforcement_slot().unwrap()],
            1
        );
        assert_eq!(a.money[1], s.money[1], "an unsummon pays no rebate");

        // Persistent target: 1 damage, stays put.
        let mut b = s.clone();
        b.cells[victim as usize] = encode_cell(1, Unit::GHOST); // persistent, defense 4
        let b = Minions::apply(
            &b,
            &MinionsMove::Attack {
                from: necro,
                to: victim,
            },
        );
        assert_eq!(b.piece_at(victim), Some((1, Unit::GHOST)));
        assert_eq!(damage_of(b.pstate[victim as usize]), 1);
    }

    #[test]
    fn killing_the_necromancer_wins_immediately() {
        let mut s = after_opening();
        s.side = 0;
        let target = NECRO_START[1];
        // Two skeletons (5 damage each) beat defense 7 in one turn.
        let a = NEIGHBORS[target as usize][0];
        let b = NEIGHBORS[target as usize][3];
        s.cells[a as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[b as usize] = encode_cell(0, Unit::SKELETON);

        let s1 = Minions::apply(
            &s,
            &MinionsMove::Attack {
                from: a,
                to: target,
            },
        );
        assert_eq!(Minions::outcome(&s1), Outcome::InProgress);
        assert_eq!(damage_of(s1.pstate[target as usize]), 5);
        let s2 = Minions::apply(
            &s1,
            &MinionsMove::Attack {
                from: b,
                to: target,
            },
        );
        assert_eq!(Minions::outcome(&s2), Outcome::FirstWins);
        assert!(Minions::legal_moves(&s2).is_empty());
    }

    #[test]
    fn income_is_graveyards_plus_three() {
        let mut s = after_opening();
        s.side = 1;
        s.phase = PHASE_SPAWN;
        let before = s.money[1];
        let held = s.graveyards_held(1);
        let s = Minions::apply(&s, &MinionsMove::EndPhase);
        assert_eq!(s.money[1], before + held as u16 + BASE_INCOME);
    }

    #[test]
    fn holding_eight_graveyards_takes_the_board() {
        let mut s = after_opening();
        s.side = 0; // first player is about to end its turn
        s.phase = PHASE_SPAWN;
        for (n, &(x, y)) in GRAVEYARD_XY.iter().enumerate() {
            if n < GRAVEYARDS_TO_WIN as usize {
                s.cells[idx(x, y) as usize] = encode_cell(1, Unit::ZOMBIE);
            }
        }
        let s = Minions::apply(&s, &MinionsMove::EndPhase);
        assert_eq!(Minions::outcome(&s), Outcome::SecondWins);
    }

    #[test]
    fn buying_and_spawning_moves_money_to_the_board() {
        let mut s = after_opening();
        s.money[1] = 10;
        let s = play(
            &s,
            &[MinionsMove::EndPhase, MinionsMove::Buy(Unit::SKELETON)],
        );
        assert_eq!(s.money[1], 6);
        assert_eq!(
            s.reinforcements[1][Unit::SKELETON.reinforcement_slot().unwrap()],
            1
        );

        let at = *s
            .spawn_cells(1)
            .first()
            .expect("second player has spawn cells");
        let s = play(
            &s,
            &[MinionsMove::Spawn {
                unit: Unit::SKELETON,
                at,
            }],
        );
        assert_eq!(s.piece_at(at), Some((1, Unit::SKELETON)));
        assert_eq!(
            s.pstate[at as usize] & EXHAUSTED,
            EXHAUSTED,
            "spawned units are exhausted"
        );
        assert!(!s.move_targets(at).is_empty());
        assert!(
            !s.can_move_piece(at),
            "an exhausted unit cannot move this turn"
        );
    }

    /// The two necromancers only; the first player to move, attack phase.
    fn bare() -> MinionsState {
        let mut s = Minions::initial_state();
        for i in 0..NUM_CELLS {
            if s.piece_at(i as u8)
                .is_some_and(|(_, u)| u != Unit::NECROMANCER)
            {
                s.cells[i] = 0;
            }
        }
        s
    }

    /// Empty cells forming a ring of `n` (each adjacent to the next).
    fn empty_ring(s: &MinionsState, n: usize) -> Vec<u8> {
        fn grow(s: &MinionsState, n: usize, ring: &mut Vec<u8>) -> bool {
            let last = *ring.last().unwrap();
            if ring.len() == n {
                return dist(last, ring[0]) == 1;
            }
            for c in 0..NUM_CELLS as u8 {
                if s.cells[c as usize] == 0 && dist(last, c) == 1 && !ring.contains(&c) {
                    ring.push(c);
                    if grow(s, n, ring) {
                        return true;
                    }
                    ring.pop();
                }
            }
            false
        }
        for c in 0..NUM_CELLS as u8 {
            let mut ring = vec![c];
            if s.cells[c as usize] == 0 && grow(s, n, &mut ring) {
                return ring;
            }
        }
        panic!("no empty ring of {n}")
    }

    #[test]
    fn cyclic_moves_trade_cells_at_once() {
        let mut s = bare();
        let r = empty_ring(&s, 3);
        let (a, b, c) = (r[0], r[1], r[2]);
        s.cells[a as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[b as usize] = encode_cell(0, Unit::WARG);
        s.cells[c as usize] = encode_cell(0, Unit::SERPENT);
        let legal = Minions::legal_moves(&s);
        let (lo, hi) = (a.min(b), a.max(b));
        let swap = MinionsMove::cycle(&[lo, hi]);
        assert!(legal.contains(&swap), "a swap is listed");
        let threes = legal
            .iter()
            .filter(|m| m.cycle_cells().len() == 3 && m.cycle_cells().iter().all(|x| r.contains(x)))
            .count();
        assert_eq!(
            threes, 2,
            "the ring's 3-cycle, listed once in each direction"
        );
        let t = Minions::apply(&s, &MinionsMove::cycle(&[a, b, c]));
        assert_eq!(t.piece_at(b), Some((0, Unit::ZOMBIE)));
        assert_eq!(t.piece_at(c), Some((0, Unit::WARG)));
        assert_eq!(t.piece_at(a), Some((0, Unit::SERPENT)));
        for x in [a, b, c] {
            assert!(!t.can_move_piece(x), "every member has moved");
        }
        assert!(
            !Minions::is_legal(&t, &MinionsMove::cycle(&[a, b])),
            "no second move"
        );
        // Wire format and rotation.
        let m = MinionsMove::cycle(&[a, b, c]);
        assert_eq!(Minions::decode_move(&Minions::encode_move(&m)).unwrap(), m);
        assert_eq!(m.rotated().rotated(), m);
        // A unit that attacked, or an enemy in the ring, breaks it.
        let mut u = s.clone();
        u.pstate[a as usize] |= ATTACKED;
        assert!(!Minions::is_legal(&u, &m));
        let mut u = s.clone();
        u.cells[c as usize] = encode_cell(1, Unit::SERPENT);
        assert!(!Minions::is_legal(&u, &m));
        // The spawn phase has none.
        let mut u = s.clone();
        u.phase = PHASE_SPAWN;
        assert!(!Minions::is_legal(&u, &m));
    }

    #[test]
    fn long_cycles_are_legal_but_not_listed() {
        let mut s = bare();
        let r = empty_ring(&s, 4);
        for &c in &r {
            s.cells[c as usize] = encode_cell(0, Unit::GHOST);
        }
        let m = MinionsMove::cycle(&r);
        assert!(Minions::is_legal(&s, &m));
        assert!(!Minions::legal_moves(&s).contains(&m));
        let t = Minions::apply(&s, &m);
        assert!(r
            .iter()
            .all(|&c| t.piece_at(c) == Some((0, Unit::GHOST)) && !t.can_move_piece(c)));
    }

    /// Spawn chaining is illegal: a zombie spawned this turn opens no new
    /// spawn cells, so a cell next to it alone is not a legal spawn target.
    #[test]
    fn spawned_units_do_not_chain_spawn() {
        let mut s = after_opening();
        s.phase = PHASE_SPAWN;
        s.reinforcements[1][Unit::ZOMBIE.reinforcement_slot().unwrap()] = 2;
        let before = s.spawn_bb(1);
        // A spawn cell with an empty neighbour outside the current spawn zone.
        let (at, beyond) = s
            .spawn_cells(1)
            .into_iter()
            .find_map(|c| {
                NEIGHBORS[c as usize]
                    .iter()
                    .find(|&&n| {
                        n != NO_CELL
                            && s.cells[n as usize] == 0
                            && before & crate::bitboard::bit(n) == 0
                    })
                    .map(|&n| (c, n))
            })
            .expect("a spawn cell with an empty cell beyond the zone");
        let s = play(
            &s,
            &[MinionsMove::Spawn {
                unit: Unit::ZOMBIE,
                at,
            }],
        );
        assert!(
            !s.spawn_cells(1).contains(&beyond),
            "the new zombie opened {beyond}"
        );
        assert!(
            !Minions::is_legal(
                &s,
                &MinionsMove::Spawn {
                    unit: Unit::ZOMBIE,
                    at: beyond
                }
            ),
            "chained spawn at {beyond} is legal"
        );
    }

    #[test]
    fn spawning_needs_a_spawner_and_an_empty_neighbour() {
        let mut s = after_opening();
        s.phase = PHASE_SPAWN;
        s.reinforcements[1][Unit::WARG.reinforcement_slot().unwrap()] = 1;
        let cells = s.spawn_cells(1);
        assert!(!cells.is_empty());
        for &c in &cells {
            assert_eq!(s.cells[c as usize], 0);
            let touches_spawner = NEIGHBORS[c as usize].iter().any(|&n| {
                n != NO_CELL
                    && s.piece_at(n)
                        .is_some_and(|(sd, u)| sd == 1 && s.stats_for(sd, u).spawn)
            });
            assert!(touches_spawner);
        }
        // Strip the second player's spawners and the spawn zone disappears.
        for i in 0..NUM_CELLS {
            if s.cells[i] != 0 && cell_side(s.cells[i]) == 1 {
                s.cells[i] = 0;
            }
        }
        assert!(s.spawn_cells(1).is_empty());
        assert_eq!(
            Minions::legal_moves(&s)
                .iter()
                .filter(|m| matches!(m, MinionsMove::Spawn { .. }))
                .count(),
            0
        );
    }

    #[test]
    /// Buying and spawning must not move net worth. This is the property the
    /// whole rule rests on: gold converts into units at par, so the only way to
    /// gain is to take material the opponent does not take back. Valuing units
    /// at `rebate` instead of `cost` would break it (a skeleton costs 4, rebates
    /// 2) and leave a weaker form of the hoarding incentive.
    #[test]
    fn buying_and_spawning_leave_net_worth_unchanged() {
        // Accounting test: it drives `apply` directly rather than going through
        // legal-move generation, because the point is the bookkeeping, not when
        // the moves happen to be legal.
        let mut s = Minions::initial_state();
        s.money[0] = 20; // the opening bank is under a skeleton's price
        let before = net_worth(&s, 0);

        let bought = Minions::apply(&s, &MinionsMove::Buy(Unit::SKELETON));
        assert_eq!(
            bought.money[0],
            s.money[0] - s.buyable_stats(Unit::SKELETON).cost,
            "buying must actually cost gold"
        );
        assert_eq!(
            net_worth(&bought, 0),
            before,
            "gold -> reinforcements is not par"
        );

        // ...and the reinforcement converting to a unit on the board is also par.
        let at = (0..NUM_CELLS)
            .find(|&i| bought.cells[i] == 0)
            .expect("an empty cell") as u8;
        let spawned = Minions::apply(
            &bought,
            &MinionsMove::Spawn {
                unit: Unit::SKELETON,
                at,
            },
        );
        assert_eq!(
            net_worth(&spawned, 0),
            before,
            "reinforcements -> board is not par"
        );
    }

    /// The behaviour that changed: material beats a bank balance.
    #[test]
    fn adjudication_counts_units_not_just_gold() {
        let mut s = after_opening();
        // Second player is richer in raw gold but has spent nothing; first player
        // converted gold into a skeleton on the board. Under the old gold rule the
        // hoarder won; under net worth the position is what counts.
        // Both sides open symmetrically, so their starting material cancels and
        // only the gold and the added unit move the comparison.
        s.money = [0, 4];
        assert_eq!(
            net_worth(&s, 0) + 4,
            net_worth(&s, 1),
            "setup: second is 4 ahead"
        );
        let cell = (0..NUM_CELLS)
            .find(|&i| s.cells[i] == 0)
            .expect("an empty cell");
        s.cells[cell] = encode_cell(0, Unit::SKELETON);
        s.prime_nw_hist();
        assert!(
            s.money[1] > s.money[0],
            "second player must be ahead on raw gold"
        );
        assert_eq!(adjudicate(&s), 3, "a skeleton exactly offsets 4 gold");

        // One more zombie of material and the first player is simply ahead.
        let cell2 = (0..NUM_CELLS)
            .find(|&i| s.cells[i] == 0)
            .expect("another empty cell");
        s.cells[cell2] = encode_cell(0, Unit::ZOMBIE);
        s.prime_nw_hist();
        assert_eq!(adjudicate(&s), 1);
    }

    /// Unsummoning costs its victim tempo, not material: the unit returns to the
    /// owner's pool and can be respawned for free, so net worth is unchanged. A
    /// kill removes it outright. The scoring must keep those distinct.
    #[test]
    fn unsummon_preserves_net_worth_but_a_kill_does_not() {
        let mut s = after_opening();
        let cell = (0..NUM_CELLS)
            .find(|&i| s.cells[i] == 0)
            .expect("an empty cell");
        s.cells[cell] = encode_cell(0, Unit::SKELETON);
        let with_unit = net_worth(&s, 0);

        // Unsummon: board -> reinforcements.
        let mut unsummoned = s.clone();
        unsummoned.cells[cell] = 0;
        let slot = BUYABLE.iter().position(|u| *u == Unit::SKELETON).unwrap();
        unsummoned.reinforcements[0][slot] += 1;
        assert_eq!(
            net_worth(&unsummoned, 0),
            with_unit,
            "unsummon must not cost material"
        );

        // Killed: gone entirely.
        let mut killed = s.clone();
        killed.cells[cell] = 0;
        assert_eq!(
            net_worth(&killed, 0),
            with_unit - s.buyable_stats(Unit::SKELETON).cost as u32,
            "a kill must cost the unit's full value"
        );
    }

    #[test]
    fn stalling_to_the_cap_is_adjudicated_on_net_worth() {
        let mut s = Minions::initial_state();
        while Minions::outcome(&s) == Outcome::InProgress {
            s = Minions::apply(&s, &MinionsMove::EndPhase);
        }
        assert_eq!(s.turn, MAX_TURNS);
        // Both sides pass, so neither takes a graveyard, neither spends, and both
        // bank BASE_INCOME a turn — the second player wins on its
        // START_MONEY_SECOND head start. Net worth reduces to gold here precisely
        // because nothing was bought, which is what makes "pass forever" still a
        // *win* for the second player rather than a draw: net worth removes the
        // incentive to hoard over developing, it does not erase the head start.
        assert!(s.money[1] > s.money[0]);
        assert_eq!(Minions::outcome(&s), Outcome::SecondWins);
    }

    #[test]
    fn adjudication_follows_gold_and_draws_exact_ties() {
        let mut s = after_opening();
        // Adjudication reads the history, so each position has to be given
        // one — `prime_nw_hist` states "this balance has held".
        s.money = [11, 4];
        s.prime_nw_hist();
        assert_eq!(adjudicate(&s), 1);
        s.money = [4, 11];
        s.prime_nw_hist();
        assert_eq!(adjudicate(&s), 2);
        s.money = [7, 7];
        s.prime_nw_hist();
        assert_eq!(adjudicate(&s), 3);
    }

    /// The window is the point: a lead that only exists on the final turn — the
    /// side to move having just banked income the opponent has not answered —
    /// must not decide the game.
    #[test]
    /// A bid is a signed handicap: positive gives blue (second) the money,
    /// negative gives it to yellow (first), and it must reach adjudication.
    #[test]
    fn a_bid_hands_the_starting_money_to_the_named_side() {
        let even = MinionsState::with_bid(0);
        assert_eq!(even.money, [0, 0]);
        assert_eq!(
            adjudicate(&even),
            3,
            "no handicap, identical armies: a draw"
        );

        let blue = MinionsState::with_bid(7);
        assert_eq!(blue.money, [0, 7]);
        assert_eq!(
            adjudicate(&blue),
            2,
            "blue's handicap must win the tiebreak"
        );

        let yellow = MinionsState::with_bid(-4);
        assert_eq!(yellow.money, [4, 0]);
        assert_eq!(adjudicate(&yellow), 1, "a negative bid pays yellow instead");

        // The adjudication window is primed from the position, so a handicap
        // applied after construction has to be reflected in it — otherwise
        // adjudication reads a balance the game never had.
        assert!(
            blue.nw_hist.iter().all(|&v| v < 0),
            "window must see blue ahead"
        );
        assert!(
            yellow.nw_hist.iter().all(|&v| v > 0),
            "window must see yellow ahead"
        );
    }

    #[test]
    fn adjudication_is_the_final_balance() {
        let mut s = after_opening();
        s.money = [0, 0];
        s.prime_nw_hist();
        // Behind for five turns, ahead at the end of the last: a win.
        for v in s.nw_hist.iter_mut() {
            *v = -2;
        }
        s.nw_hist[ADJ_WINDOW - 1] = 4;
        assert_eq!(adjudicate(&s), 1, "only the final balance counts");
        s.nw_hist[ADJ_WINDOW - 1] = 0;
        assert_eq!(adjudicate(&s), 3, "level at the end is a draw");
    }

    #[test]
    fn a_win_on_the_board_outranks_adjudication() {
        // The cap only decides games nobody has already won.
        let mut s = after_opening();
        s.turn = MAX_TURNS - 1;
        s.side = 0;
        s.phase = PHASE_SPAWN;
        s.money = [0, 99]; // second player would win on gold
        s.winner = 1; // but first already killed the necromancer
        let s = Minions::apply(&s, &MinionsMove::EndPhase);
        assert_eq!(Minions::outcome(&s), Outcome::FirstWins);
    }

    #[test]
    fn state_round_trips() {
        let mut s = after_opening();
        s.money = [13, 41];
        s.reinforcements[0][2] = 3;
        s.pstate[NECRO_START[0] as usize] = MOVED | with_damage(0, 4);
        let bytes = Minions::encode_state(&s);
        assert_eq!(bytes.len(), STATE_BYTES);
        assert_eq!(Minions::decode_state(&bytes).unwrap(), s);
    }

    #[test]
    fn moves_round_trip() {
        let mvs = [
            MinionsMove::Move { from: 4, to: 14 },
            MinionsMove::Attack { from: 22, to: 23 },
            MinionsMove::Buy(Unit::GHOST),
            MinionsMove::Spawn {
                unit: Unit::ZOMBIE,
                at: 77,
            },
            MinionsMove::EndPhase,
        ];
        for mv in mvs {
            assert_eq!(
                Minions::decode_move(&Minions::encode_move(&mv)).unwrap(),
                mv
            );
        }
    }

    #[test]
    fn features_have_the_declared_shape() {
        let s = Minions::initial_state();
        let f = Minions::to_features(&s);
        assert_eq!(f.len(), PLANES * NUM_CELLS);
        // Plane 0 is the side-to-move's necromancer: exactly one cell set.
        assert_eq!(f[..NUM_CELLS].iter().filter(|&&v| v == 1).count(), 1);
        assert_eq!(f[NECRO_START[0] as usize], 1);
        // After the handover the canonical frame flips.
        let s = Minions::apply(&s, &MinionsMove::EndPhase);
        let f = Minions::to_features(&s);
        assert_eq!(f[NECRO_START[1] as usize], 1);
    }

    #[test]
    fn a_greedy_self_play_game_terminates() {
        let mut s = Minions::initial_state();
        let mut plies = 0;
        while Minions::outcome(&s) == Outcome::InProgress {
            let mv = Minions::choose_move(&s).best_move;
            assert!(Minions::is_legal(&s, &mv), "solver played {mv} illegally");
            s = Minions::apply(&s, &mv);
            plies += 1;
            assert!(plies < 200_000, "greedy self-play failed to terminate");
        }
        assert!(Minions::outcome(&s).is_terminal());
    }
}

#[cfg(test)]
mod move_targets_bench {
    use super::*;
    use rand::SeedableRng;

    /// `move_targets` exactly as it was before the stack-buffer rewrite, so the
    /// speedup is a paired A/B in one binary rather than a before/after across
    /// two builds. Delete once the change is settled.
    fn legacy_move_targets(st: &MinionsState, from: u8) -> Vec<u8> {
        let Some((side, unit)) = st.piece_at(from) else {
            return Vec::new();
        };
        let stats = st.stats_for(side, unit);
        let flying = stats.flying;
        let mut steps = [u8::MAX; NUM_CELLS];
        steps[from as usize] = 0;
        let mut frontier = vec![from];
        let mut out = Vec::new();
        for step in 1..=stats.speed {
            let mut next = Vec::new();
            for &cur in &frontier {
                for &n in &NEIGHBORS[cur as usize] {
                    if n == NO_CELL || steps[n as usize] != u8::MAX {
                        continue;
                    }
                    if !flying && has(st.water, n) {
                        continue;
                    }
                    let occ = st.cells[n as usize];
                    if occ != 0 && !flying && cell_side(occ) != side {
                        continue;
                    }
                    steps[n as usize] = step;
                    if occ == 0 {
                        out.push(n);
                    }
                    next.push(n);
                }
            }
            frontier = next;
            if frontier.is_empty() {
                break;
            }
        }
        out.sort_unstable();
        out
    }

    /// `key` follows the encoding: equal states agree, a change to any one
    /// byte of the encoding changes it, and random positions never collide.
    #[test]
    fn key_separates_every_byte_and_does_not_collide() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(9);
        let mut keys: std::collections::HashMap<u128, Vec<u8>> = Default::default();
        let mut st = Minions::initial_state();
        for step in 0..3000 {
            if Minions::outcome(&st).is_terminal() {
                st = Minions::initial_state();
            }
            let enc = Minions::encode_state(&st);
            assert_eq!(st.key(), st.clone().key());
            if let Some(prev) = keys.insert(st.key(), enc.clone()) {
                assert_eq!(prev, enc, "two encodings share a key");
            }
            if step % 50 == 0 {
                for i in 0..enc.len() {
                    let mut e = enc.clone();
                    e[i] ^= 1 << (step / 50 % 8);
                    if let Ok(t) = Minions::decode_state(&e) {
                        assert_ne!(t.key(), st.key(), "byte {i} did not change the key");
                    }
                }
            }
            let mvs = Minions::legal_moves(&st);
            st = Minions::apply(&st, &mvs[rng.gen_range(0..mvs.len())]);
        }
    }

    /// The pre-bitboard `spawn_cells`, walking the neighbour table.
    fn legacy_spawn_cells(s: &MinionsState, side: u8) -> Vec<u8> {
        let mut seen = [false; NUM_CELLS];
        let mut out = Vec::new();
        for (i, &c) in s.cells.iter().enumerate() {
            if c == 0 || cell_side(c) != side || !s.stats_for(side, cell_unit(c)).spawn {
                continue;
            }
            if s.pstate[i] & EXHAUSTED != 0 {
                continue;
            }
            for &n in &NEIGHBORS[i] {
                if n != NO_CELL && s.cells[n as usize] == 0 && !seen[n as usize] {
                    seen[n as usize] = true;
                    out.push(n);
                }
            }
        }
        out.sort_unstable();
        out
    }

    #[test]
    fn spawn_bb_matches_the_neighbour_walk() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(5);
        let mut checked = 0;
        for _ in 0..40 {
            let mut st = Minions::initial_state();
            // Single moves, so mid-phase states (spawners exhausted by a
            // spawn this turn) are covered too.
            for _ in 0..400 {
                if Minions::outcome(&st).is_terminal() {
                    break;
                }
                for side in 0..2 {
                    assert_eq!(st.spawn_cells(side), legacy_spawn_cells(&st, side));
                    checked += 1;
                }
                let mvs = Minions::legal_moves(&st);
                st = Minions::apply(&st, &mvs[rng.gen_range(0..mvs.len())]);
            }
        }
        assert!(checked > 1000, "only {checked} states checked");
    }

    #[test]
    #[ignore = "timing measurement; run with --ignored --nocapture"]
    fn move_targets_paired_ab() {
        let mut st = MinionsState::default();
        let mut prng = rand_chacha::ChaCha8Rng::seed_from_u64(11);
        for _ in 0..12 {
            if Minions::outcome(&st).is_terminal() {
                break;
            }
            let spec = crate::turn::TurnSpec::random_playout(&st, &mut prng);
            st = crate::turn::realize(&st, &spec).next;
        }
        let own: Vec<u8> = (0..NUM_CELLS as u8)
            .filter(|&i| st.piece_at(i).map(|(s, _)| s == st.side).unwrap_or(false))
            .collect();
        // Identical output is the precondition for the timing to mean anything.
        for &i in &own {
            assert_eq!(st.move_targets(i), legacy_move_targets(&st, i), "cell {i}");
        }
        let reps = 20000;
        let run = |legacy: bool| -> f64 {
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                for &i in &own {
                    let v = if legacy {
                        legacy_move_targets(&st, i)
                    } else {
                        st.move_targets(i)
                    };
                    std::hint::black_box(v.len());
                }
            }
            t0.elapsed().as_secs_f64() * 1e9 / (reps as f64 * own.len() as f64)
        };
        run(true);
        run(false);
        let (mut la, mut nu) = (0.0, 0.0);
        for _ in 0..4 {
            la += run(true);
            nu += run(false);
            nu += run(false);
            la += run(true);
        }
        println!(
            "move_targets  legacy {:.0} ns   new {:.0} ns   {:+.1}%   ({} own units)",
            la / 8.0,
            nu / 8.0,
            (la - nu) / la * 100.0,
            own.len()
        );
    }
}

#[cfg(test)]
mod game_score_tests {
    use super::*;
    use playground_core::Game;

    fn at(turn: u16, winner: u8) -> MinionsState {
        let mut s = Minions::initial_state();
        s.turn = turn;
        s.winner = winner;
        s
    }

    #[test]
    fn speed_term_matches_the_stated_schedule() {
        // The schedule the score was specified by: 0 at the cap, 10 a turn
        // earlier, 100 at turn 10. Material is level from `initial_state`
        // except for the second player's starting money, so compare the
        // *difference* between two turns rather than the absolute value.
        let base = game_score(&at(20, 1), 0);
        assert_eq!(game_score(&at(19, 1), 0) - base, 10.0);
        assert_eq!(game_score(&at(10, 1), 0) - base, 100.0);
    }

    #[test]
    fn a_game_that_goes_the_distance_scores_material_only() {
        let s = at(MAX_TURNS, 1);
        let material = net_worth(&s, 0) as f32 - net_worth(&s, 1) as f32;
        assert_eq!(game_score(&s, 0), material, "no speed bonus at the cap");
    }

    #[test]
    fn score_is_antisymmetric_between_the_seats() {
        for (turn, winner) in [(12u16, 1u8), (17, 2), (20, 3), (14, 2)] {
            let s = at(turn, winner);
            assert_eq!(
                game_score(&s, 0),
                -game_score(&s, 1),
                "turn {turn} winner {winner}: one seat's score must be the other's negated"
            );
        }
    }

    #[test]
    fn losing_fast_is_worse_than_losing_slowly() {
        // The mirror of the speed bonus, and the reason `sign` is applied to it
        // rather than to the whole score: a net that is going to lose should
        // still prefer to lose late.
        assert!(game_score(&at(12, 2), 0) < game_score(&at(19, 2), 0));
    }

    #[test]
    fn a_draw_scores_no_speed_either_way() {
        let s = at(20, 3);
        let material = net_worth(&s, 0) as f32 - net_worth(&s, 1) as f32;
        assert_eq!(game_score(&s, 0), material);
    }

    #[test]
    fn an_early_win_can_outscore_a_material_deficit() {
        // The point of the speed term: finishing on turn 12 while behind on
        // material still reads as a better game than grinding to the cap.
        let mut fast = at(12, 1);
        // Hand side 1 a large material edge; side 0 still won.
        fast.money[1] = 40;
        let slow = at(20, 1);
        assert!(
            game_score(&fast, 0) > game_score(&slow, 0),
            "an 80-point speed bonus must outweigh a 40-point material deficit"
        );
    }
}

#[cfg(test)]
mod rmap_state_tests {
    use playground_core::Game;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::{
        encode_cell, Minions, MinionsMove, MinionsState, LEGACY_STATE_BYTES, MAX_TURNS,
        PHASE_SPAWN, PLY_OFFSET, STATE_BYTES, STATE_BYTES_V2, STATE_BYTES_V3, STATE_WORDS,
    };
    use crate::bitboard::{bit, cells, has, Bb, FULL};
    use crate::map::{
        generate_random_map, reflect_necro, rot, rot_bb, DEFAULT_GRAVEYARD_BB, NUM_CELLS,
    };
    use crate::units::Unit;

    #[test]
    fn wire_sizes_and_legacy_decode_round_trip() {
        #[cfg(not(feature = "board10"))]
        {
            assert_eq!(LEGACY_STATE_BYTES, 133);
            assert_eq!(STATE_BYTES_V2, 165);
            assert_eq!(STATE_BYTES_V3, 167);
            assert_eq!(STATE_BYTES, 171);
            assert_eq!(STATE_WORDS, 22);
            assert_eq!(PLY_OFFSET, 128);
        }
        #[cfg(feature = "board10")]
        {
            assert_eq!(LEGACY_STATE_BYTES, 235);
            assert_eq!(STATE_BYTES_V2, 267);
            assert_eq!(STATE_BYTES_V3, 269);
            assert_eq!(STATE_BYTES, 273);
            assert_eq!(STATE_WORDS, 35);
            assert_eq!(PLY_OFFSET, 230);
        }

        let mut base = MinionsState::with_bid(5);
        base.ply = 42;
        let v4 = Minions::encode_state(&base);
        assert_eq!(v4.len(), STATE_BYTES);
        assert_eq!(
            u32::from_le_bytes(v4[PLY_OFFSET..PLY_OFFSET + 4].try_into().unwrap()),
            42
        );
        assert_eq!(
            u16::from_le_bytes(v4[STATE_BYTES_V2..STATE_BYTES_V3].try_into().unwrap()),
            MAX_TURNS
        );

        // Legacy v1 payload is exact prefix of v4 payload; decodes with default map + MAX_TURNS.
        let legacy = &v4[..LEGACY_STATE_BYTES];
        let dec_legacy = Minions::decode_state(legacy).expect("legacy decode");
        assert_eq!(dec_legacy, base);
        assert_eq!(dec_legacy.graveyards, DEFAULT_GRAVEYARD_BB);
        assert_eq!(dec_legacy.water, 0);
        assert_eq!(dec_legacy.turn_cap, MAX_TURNS);
        assert_eq!(Minions::encode_state(&dec_legacy), v4);

        // v2 payload is exact prefix of v4 payload; decodes with map + MAX_TURNS.
        let v2_prefix = &v4[..STATE_BYTES_V2];
        let dec_v2 = Minions::decode_state(v2_prefix).expect("v2 decode");
        assert_eq!(dec_v2, base);
        assert_eq!(dec_v2.turn_cap, MAX_TURNS);
        assert_eq!(Minions::encode_state(&dec_v2), v4);

        // v3 payload is exact prefix of v4 payload; decodes with default scores/ptw/spawn_locked.
        let v3_prefix = &v4[..STATE_BYTES_V3];
        let dec_v3 = Minions::decode_state(v3_prefix).expect("v3 decode");
        assert_eq!(dec_v3, base);
        assert_eq!(Minions::encode_state(&dec_v3), v4);

        // Random map v3 round-trip with explicit turn_cap (0, 30, 40, 50).
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let (gy, water) = generate_random_map(&mut rng, false);
        assert_ne!(gy, DEFAULT_GRAVEYARD_BB);
        for cap in [0u16, 30, 40, 50] {
            let rstate = MinionsState::with_map_and_bid(4, gy, water).with_turn_cap(cap);
            let enc = Minions::encode_state(&rstate);
            assert_eq!(enc.len(), STATE_BYTES);
            let dec = Minions::decode_state(&enc).expect("v3 decode");
            assert_eq!(dec, rstate);
            assert_eq!(dec.graveyards, gy);
            assert_eq!(dec.water, 0);
            assert_eq!(dec.turn_cap, cap);
            if cap == MAX_TURNS {
                let dec_v2_rmap = Minions::decode_state(&enc[..STATE_BYTES_V2]).expect("v2 rmap");
                assert_eq!(dec_v2_rmap, rstate);
            }
        }
    }

    #[test]
    fn turn_cap_hashing_same_position_rotated_and_adjudication() {
        // 1. Hashing distinguishes turn_cap across both key() and pos_key(), while preserving
        //    v2 parity at default turn_cap == MAX_TURNS (even on non-default maps!).
        let mut rng = ChaCha8Rng::seed_from_u64(2026_1204);
        let (gy, _) = generate_random_map(&mut rng, false);
        let s30 = MinionsState::with_map_and_bid(3, gy, 0);
        let s0 = s30.clone().with_turn_cap(0);
        let s40 = s30.clone().with_turn_cap(40);
        let s50 = s30.clone().with_turn_cap(50);

        let keys = [s30.key(), s0.key(), s40.key(), s50.key()];
        let pkeys = [s30.pos_key(), s0.pos_key(), s40.pos_key(), s50.pos_key()];
        for i in 0..keys.len() {
            for j in (i + 1)..keys.len() {
                assert_ne!(keys[i], keys[j], "key() must distinguish turn_cap pair ({i},{j})");
                assert_ne!(pkeys[i], pkeys[j], "pos_key() must distinguish turn_cap pair ({i},{j})");
            }
        }
        // same_position compares turn_cap and ignores ply; rotated preserves turn_cap.
        let mut s40_ply = s40.clone();
        s40_ply.ply = 77;
        assert!(s40.same_position(&s40_ply));
        assert!(!s30.same_position(&s40));
        assert!(!s30.same_position(&s0));
        assert_eq!(s0.rotated().turn_cap, 0);
        assert_eq!(s40.rotated().turn_cap, 40);
        assert_eq!(s40.rotated().rotated(), s40);

        // 2. No-cap (turn_cap == 0): end_turn NEVER adjudicates past Turn 30/50/80.
        let mut uncapped = MinionsState::with_bid(4).with_turn_cap(0);
        for expected_turn in 1..=85u16 {
            // Turn 0 has no spawn phase; later turns need two EndPhase moves.
            let was_turn0 = uncapped.turn == 0;
            uncapped = Minions::apply(&uncapped, &MinionsMove::EndPhase);
            if !was_turn0 {
                uncapped = Minions::apply(&uncapped, &MinionsMove::EndPhase);
            }
            assert_eq!(uncapped.turn, expected_turn);
            assert_eq!(uncapped.winner, 0, "turn_cap=0 must never adjudicate at turn {expected_turn}");
            assert!(!uncapped.at_turn_cap());
            assert_eq!(uncapped.turns_left(), MAX_TURNS);
            assert_eq!(uncapped.virtual_turn(), 0);
            let feat = Minions::to_features(&uncapped);
            assert_eq!(feat[feat.len() - 1], MAX_TURNS as u8);
        }

        // 3. Capped (turn_cap == 40 and opening-invariant turn=4, turn_cap=44):
        //    does not adjudicate at Turn 30, adjudicates cleanly at Turn 40 / 44.
        let mut cap40 = MinionsState::with_bid(4).with_turn_cap(40);
        cap40.turn = 29;
        cap40.phase = PHASE_SPAWN;
        let at30 = Minions::apply(&cap40, &MinionsMove::EndPhase);
        assert_eq!(at30.turn, 30);
        assert_eq!(at30.winner, 0, "cap=40 must not adjudicate at turn 30");
        assert_eq!(at30.turns_left(), 10);
        assert_eq!(at30.virtual_turn(), 20);

        let mut at39 = at30.clone();
        at39.turn = 39;
        at39.phase = PHASE_SPAWN;
        let at40 = Minions::apply(&at39, &MinionsMove::EndPhase);
        assert_eq!(at40.turn, 40);
        assert!(at40.at_turn_cap());
        assert_ne!(at40.winner, 0, "cap=40 must adjudicate at turn 40");
        assert_eq!(at40.turns_left(), 0);
        assert_eq!(at40.virtual_turn(), MAX_TURNS);

        // Opening-invariant turn=4, turn_cap=44: turns_left=40 clamps to 30 in to_features & virtual_turn=0.
        let mut open44 = MinionsState::with_bid(4).with_turn_cap(44);
        open44.turn = 4;
        assert_eq!(open44.turns_left(), 40);
        assert_eq!(open44.virtual_turn(), 0);
        let feat44 = Minions::to_features(&open44);
        assert_eq!(feat44[feat44.len() - 1], MAX_TURNS as u8);
    }

    #[test]
    fn decode_state_rejects_invalid_map_masks_and_step1_water() {
        let base = MinionsState::with_bid(3);
        let good = Minions::encode_state(&base);

        // 1. Out-of-board graveyard bit.
        let mut bad_gy = good.clone();
        let oob: Bb = DEFAULT_GRAVEYARD_BB | (1u128 << NUM_CELLS);
        bad_gy[LEGACY_STATE_BYTES..LEGACY_STATE_BYTES + 16].copy_from_slice(&oob.to_le_bytes());
        assert!(Minions::decode_state(&bad_gy).is_err());

        // 2. Out-of-board water bit.
        let mut bad_w = good.clone();
        let oob_w: Bb = 1u128 << NUM_CELLS;
        bad_w[LEGACY_STATE_BYTES + 16..LEGACY_STATE_BYTES + 32]
            .copy_from_slice(&oob_w.to_le_bytes());
        assert!(Minions::decode_state(&bad_w).is_err());

        // 3. Overlapping graveyards and water.
        let first_gy = cells(DEFAULT_GRAVEYARD_BB).next().unwrap();
        let mut overlap = good.clone();
        overlap[LEGACY_STATE_BYTES + 16..LEGACY_STATE_BYTES + 32]
            .copy_from_slice(&bit(first_gy).to_le_bytes());
        assert!(Minions::decode_state(&overlap).is_err());

        // 4. Valid non-overlapping water decodes cleanly (empty or with a flyer),
        //    whereas a non-flying unit on water is rejected.
        let free = cells(FULL & !DEFAULT_GRAVEYARD_BB & !base.side_bb(0) & !base.side_bb(1))
            .next()
            .unwrap();
        let mut water_state = base.clone();
        water_state.water = bit(free);
        let enc_water = Minions::encode_state(&water_state);
        let dec_water = Minions::decode_state(&enc_water).expect("empty water should decode");
        assert_eq!(dec_water, water_state);

        // Flying unit (Skeleton, Ghost) on water decodes cleanly.
        for flyer in [Unit::SKELETON, Unit::GHOST] {
            let mut flying_water = water_state.clone();
            flying_water.cells[free as usize] = 1 + flyer.0;
            let enc = Minions::encode_state(&flying_water);
            let dec = Minions::decode_state(&enc).expect("flyer on water should decode");
            assert_eq!(dec, flying_water);
        }

        // Non-flying unit (Zombie, Serpent, Warg, Necromancer) on water is rejected.
        for ground in [Unit::NECROMANCER, Unit::ZOMBIE, Unit::SERPENT, Unit::WARG] {
            let mut bad_ground = water_state.clone();
            bad_ground.cells[free as usize] = 1 + ground.0;
            let enc = Minions::encode_state(&bad_ground);
            let err = Minions::decode_state(&enc).unwrap_err();
            assert!(
                err.to_string().contains("non-flying"),
                "expected non-flying water error for {ground:?}, got: {err}"
            );
        }
    }

    #[test]
    fn pos_key_and_same_position_ignore_ply_but_distinguish_graveyards() {
        let mut rng = ChaCha8Rng::seed_from_u64(777);
        let (gy_a, _) = generate_random_map(&mut rng, false);
        let mut gy_b = gy_a;
        while gy_b == gy_a {
            gy_b = generate_random_map(&mut rng, false).0;
        }

        let mut a1 = MinionsState::with_map_and_bid(3, gy_a, 0);
        let mut a2 = a1.clone();
        a1.ply = 1;
        a2.ply = 19;
        assert_ne!(a1.key(), a2.key());
        assert_eq!(a1.pos_key(), a2.pos_key());
        assert!(a1.same_position(&a2));

        let b1 = MinionsState::with_map_and_bid(3, gy_b, 0);
        let mut b2 = b1.clone();
        b2.ply = a1.ply;
        assert_ne!(a1.key(), b2.key());
        assert_ne!(a1.pos_key(), b2.pos_key());
        assert!(!a1.same_position(&b2));

        let mut def = MinionsState::with_bid(3);
        def.ply = a1.ply;
        if gy_a != DEFAULT_GRAVEYARD_BB {
            assert_ne!(a1.key(), def.key());
            assert_ne!(a1.pos_key(), def.pos_key());
            assert!(!a1.same_position(&def));
        }
    }

    #[test]
    fn rotated_is_exact_automorphism_on_rotational_and_reflectional_maps() {
        let mut found_rot_only = None;
        let mut found_refl_only = None;
        for seed in 0..500u64 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let (gy, _) = generate_random_map(&mut rng, false);
            let is_rot = rot_bb(gy) == gy;
            let refl_bb = cells(gy).fold(0u128, |acc, c| acc | bit(reflect_necro(c as usize) as u8));
            let is_refl = refl_bb == gy;
            if is_rot && !is_refl && found_rot_only.is_none() {
                found_rot_only = Some(gy);
            }
            if is_refl && !is_rot && found_refl_only.is_none() {
                found_refl_only = Some(gy);
            }
            if found_rot_only.is_some() && found_refl_only.is_some() {
                break;
            }
        }
        let rot_gy = found_rot_only.expect("rotational-only map");
        let refl_gy = found_refl_only.expect("reflectional-only map");

        for gy in [rot_gy, refl_gy] {
            let mut s = MinionsState::with_map_and_bid(4, gy, 0);
            // Place a friendly zombie on one graveyard and enemy zombie on another.
            let g_list: Vec<u8> = cells(gy).collect();
            let g0 = g_list[0];
            let g1 = g_list[1];
            s.cells[g0 as usize] = encode_cell(0, Unit::ZOMBIE);
            s.cells[g1 as usize] = encode_cell(1, Unit::ZOMBIE);
            s.prime_nw_hist();

            let r = s.rotated();
            assert_eq!(r.rotated(), s, "rotated() must be an involution");
            assert_eq!(r.graveyards, rot_bb(s.graveyards));
            assert_eq!(r.graveyards_held(0), s.graveyards_held(1));
            assert_eq!(r.graveyards_held(1), s.graveyards_held(0));

            // Plane 12 (graveyards) in to_features must reflect dynamic graveyards and rotate cleanly.
            let f_s = Minions::to_features(&s);
            let f_r = Minions::to_features(&r);
            let off = 12 * NUM_CELLS;
            for i in 0..NUM_CELLS {
                assert_eq!(f_s[off + i], has(s.graveyards, i as u8) as u8);
                assert_eq!(f_r[off + rot(i)], f_s[off + i]);
            }

            // End-of-turn income + transition must commute with rotated().
            let s_end = Minions::apply(&s, &MinionsMove::EndPhase);
            let r_end = Minions::apply(&r, &MinionsMove::EndPhase);
            assert_eq!(s_end.rotated(), r_end);
        }
    }
}

#[cfg(test)]
mod water_tests {
    use playground_core::Game;

    use super::{Minions, MinionsMove, MinionsState, PHASE_ATTACK, PHASE_SPAWN};
    use crate::bitboard::{bit, has};
    use crate::map::{idx, NEIGHBORS, NO_CELL};
    use crate::solver::greedy_move;
    use crate::units::{Unit, CLASSIC_BUYABLE, NUM_BUYABLE, NUM_UNITS};

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = 1 + u.0 + NUM_UNITS as u8 * side;
    }

    #[test]
    fn water_move_cycle_attack_spawn_and_greedy_rules() {
        // Use a small center patch valid on both 7x7 and 10x10.
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.turn = 2;
        s.spawn_locked = false;
        s.side = 0;
        s.phase = PHASE_ATTACK;

        let c_n0 = idx(0, 0);
        let c_n1 = idx(6, 6);
        let c_land = idx(3, 3);
        let c_water = idx(4, 3); // adjacent to (3,3)
        let c_beyond = idx(5, 3); // adjacent to (4,3), dist 2 from (3,3)
        // Wall off all neighbors of (3,3) except one land hex so ground cannot detour around c_water.
        let mut water = bit(c_water);
        for &nb in &NEIGHBORS[c_land as usize] {
            if nb != NO_CELL && nb != c_water {
                water |= bit(nb);
            }
        }
        s.water = water;
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);

        // 1. Ground units (Z, R, W) surrounded by water cannot move anywhere; flyers (K, G) can enter & traverse water.
        for ground in [Unit::ZOMBIE, Unit::SERPENT, Unit::WARG] {
            let mut st = s.clone();
            put(&mut st, c_land, 0, ground);
            assert!(
                st.move_targets(c_land).is_empty(),
                "ground unit {ground:?} must not enter water"
            );
            assert_eq!(st.move_reach_raw(c_land), bit(c_land));
        }
        for flyer in [Unit::SKELETON, Unit::GHOST] {
            let mut st = s.clone();
            put(&mut st, c_land, 0, flyer);
            let tgts = st.move_targets(c_land);
            assert!(tgts.contains(&c_water), "flyer {flyer:?} must enter water");
        }

        // 2. Speed-3 Warg detours around a single water hex (cannot step onto or straight through it).
        let mut detour = s.clone();
        detour.water = bit(c_water);
        put(&mut detour, c_land, 0, Unit::WARG);
        let warg_tgts = detour.move_targets(c_land);
        assert!(!warg_tgts.contains(&c_water));
        assert!(warg_tgts.contains(&c_beyond));

        // 3. Cyclic swap: ground CANNOT swap with flyer on water; two flyers CAN swap across water.
        let mut swap_bad = s.clone();
        swap_bad.water = bit(c_water);
        put(&mut swap_bad, c_land, 0, Unit::ZOMBIE);
        put(&mut swap_bad, c_water, 0, Unit::GHOST);
        assert!(!swap_bad.cycle_ok(&[c_land, c_water]));
        let mut cycs = Vec::new();
        swap_bad.push_short_cycles(&mut cycs);
        assert!(cycs.is_empty());

        let mut swap_ok = s.clone();
        swap_ok.water = bit(c_water);
        put(&mut swap_ok, c_land, 0, Unit::SKELETON);
        put(&mut swap_ok, c_water, 0, Unit::GHOST);
        assert!(swap_ok.cycle_ok(&[c_land, c_water]));
        let mut cycs_ok = Vec::new();
        swap_ok.push_short_cycles(&mut cycs_ok);
        assert!(cycs_ok.contains(&MinionsMove::cycle(&[c_land, c_water])));

        // 4. Attacks completely ignore water: ground on land CAN attack enemy flyer on water, and vice versa.
        let mut atk = s.clone();
        atk.water = bit(c_water);
        put(&mut atk, c_land, 0, Unit::SERPENT);
        put(&mut atk, c_water, 1, Unit::SKELETON);
        assert!(atk.attack_targets(c_land).contains(&c_water));
        assert!(Minions::is_legal(
            &atk,
            &MinionsMove::Attack {
                from: c_land,
                to: c_water,
            }
        ));
        let after = Minions::apply(
            &atk,
            &MinionsMove::Attack {
                from: c_land,
                to: c_water,
            },
        );
        assert_eq!(after.cells[c_water as usize], 0, "Serpent (3 dmg) kills 2-HP Skeleton on water");

        // 5. Spawning on water is flyer-only (`K, G`), and `greedy_move` never buys ground units when only water spawn hexes exist.
        let mut sp = s.clone();
        sp.phase = PHASE_SPAWN;
        sp.money = [10, 0];
        // Surround our Necromancer at c_n0 with water so EVERY spawn hex of side 0 is water!
        let mut sp_water = 0u128;
        for &nb in &NEIGHBORS[c_n0 as usize] {
            if nb != NO_CELL {
                sp_water |= bit(nb);
            }
        }
        sp.water = sp_water;
        sp.reinforcements[0] = [0; NUM_BUYABLE];
        for u in CLASSIC_BUYABLE {
            sp.reinforcements[0][u.reinforcement_slot().unwrap()] = 1;
        }
        let legal = Minions::legal_moves(&sp);
        for &u in &CLASSIC_BUYABLE {
            let has_spawn = legal
                .iter()
                .any(|m| matches!(m, MinionsMove::Spawn { unit, at } if *unit == u && has(sp_water, *at)));
            assert_eq!(
                has_spawn,
                sp.buyable_stats(u).flying,
                "water spawn legality mismatch for {u:?}"
            );
        }

        // Greedy bot with $2 (only Zombie affordable) and water-only spawn hexes must NOT buy Zombie!
        let mut greedy_st = sp.clone();
        greedy_st.reinforcements[0] = [0; NUM_BUYABLE];
        greedy_st.money = [2, 0];
        let mv = greedy_move(&greedy_st).best_move;
        assert_eq!(
            mv,
            MinionsMove::EndPhase,
            "greedy_move must not buy unspawnable ground Zombie on water-only spawn hexes, got {mv:?}"
        );
    }
}

#[cfg(test)]
mod starting_bid_tests {
    use playground_core::Game;

    use super::{net_worth, Minions, MinionsState, ADJ_WINDOW, BID_MAX, BID_MIN, MAX_TURNS};
    use crate::bitboard::bit;
    use crate::map::idx;

    #[test]
    fn with_starting_bid_preserves_map_water_turn_cap_and_updates_nw_hist() {
        let custom_gy = bit(idx(0, 5)) | bit(idx(3, 4)) | bit(idx(5, 0));
        let custom_water = bit(idx(0, 6)) | bit(idx(6, 0));
        for turn_cap in [0u16, MAX_TURNS, 50] {
            let mut base = MinionsState::with_map(custom_gy, custom_water).with_turn_cap(turn_cap);
            // Non-zero pre-existing money must be replaced, never added.
            base.money = [4, 7];
            base.reinforcements[0][..5].copy_from_slice(&[2, 1, 0, 0, 0]);
            base.reinforcements[1][..5].copy_from_slice(&[1, 0, 1, 0, 0]);
            base.prime_nw_hist();
            let base_nw_units_diff = net_worth(&base, 0) as i32
                - base.money[0] as i32
                - (net_worth(&base, 1) as i32 - base.money[1] as i32);

            for bid in [BID_MIN, -3, -1, 0, 1, 3, BID_MAX] {
                let s = base.with_starting_bid(bid);
                let expected_money = if bid >= 0 {
                    [0, bid as u16]
                } else {
                    [bid.unsigned_abs(), 0]
                };
                assert_eq!(s.money, expected_money, "bid={bid}");
                assert_eq!(s.graveyards, custom_gy);
                assert_eq!(s.water, custom_water);
                assert_eq!(s.turn_cap, turn_cap);
                assert_eq!(s.cells, base.cells);
                assert_eq!(s.pstate, base.pstate);
                assert_eq!(s.reinforcements, base.reinforcements);
                assert_eq!(s.side, base.side);
                assert_eq!(s.phase, base.phase);
                assert_eq!(s.turn, base.turn);
                assert_eq!(s.ply, base.ply);
                assert_eq!(s.winner, base.winner);

                let expected_nw_diff = (base_nw_units_diff - i32::from(bid)) as i16;
                assert_eq!(s.nw_hist, [expected_nw_diff; ADJ_WINDOW], "bid={bid}");

                // Wire round-trip preserves exact state.
                let encoded = Minions::encode_state(&s);
                let decoded = Minions::decode_state(&encoded).expect("decode v3 state");
                assert_eq!(decoded, s);
            }
        }
    }

    #[test]
    fn with_starting_bid_sets_not_adds_and_handles_negative_extremes() {
        // Default state already starts with money = [0, 3].
        let def = MinionsState::default();
        assert_eq!(def.money, [0, 3]);

        let zero = def.with_starting_bid(0);
        assert_eq!(zero.money, [0, 0]);
        assert_eq!(zero.nw_hist, [0; ADJ_WINDOW]);

        let pos = def.with_starting_bid(2);
        assert_eq!(pos.money, [0, 2]);
        assert_eq!(pos.nw_hist, [-2; ADJ_WINDOW]);

        let neg = def.with_starting_bid(-5);
        assert_eq!(neg.money, [5, 0]);
        assert_eq!(neg.nw_hist, [5; ADJ_WINDOW]);

        // i16::MIN must not overflow in debug builds.
        let min_bid = def.with_starting_bid(i16::MIN);
        assert_eq!(min_bid.money, [i16::MIN.unsigned_abs(), 0]);
        assert_eq!(min_bid.nw_hist, [i16::MAX; ADJ_WINDOW]);
    }
}

#[cfg(test)]
mod mp_tests {
    use playground_core::{Game, Outcome};

    use super::{
        adjudicate, encode_cell, match_equity, match_equity_even, match_equity_slope, Minions,
        MinionsMove, MinionsState, ADJ_WINDOW, BASE_INCOME, FLAG_POST_RESET_SAME_TURN,
        FLAG_SPAWN_LOCKED, GRAVEYARDS_TO_WIN, LEGACY_STATE_BYTES, MAX_TURNS, PHASE_ATTACK,
        PHASE_SPAWN, START_REINFORCEMENTS, STATE_BYTES, STATE_BYTES_V2, STATE_BYTES_V3,
    };
    use crate::bitboard::cells;
    use crate::map::{idx, NECRO_START, NUM_CELLS};
    use crate::units::Unit;

    fn empty_state(ptw: u8) -> MinionsState {
        let mut s = MinionsState::default().with_points_to_win(ptw);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.turn = 2;
        s.spawn_locked = false;
        s.post_reset_same_turn = false;
        s.money = [10, 12];
        s
    }

    #[test]
    fn v4_wire_round_trip_validation_and_v3_hash_parity() {
        // v3 state with non-default turn_cap must preserve v3 hash tag (`STATE_BYTES_V3`).
        let s_v3 = MinionsState::with_bid(4).with_turn_cap(0);
        let enc_v4 = Minions::encode_state(&s_v3);
        assert_eq!(enc_v4.len(), STATE_BYTES);
        let dec_v3 = Minions::decode_state(&enc_v4[..STATE_BYTES_V3]).expect("v3 decode");
        assert_eq!(dec_v3, s_v3);
        assert_eq!(dec_v3.key(), s_v3.key());
        assert_eq!(dec_v3.pos_key(), s_v3.pos_key());
        assert_eq!(dec_v3.scores, [0, 0]);
        assert_eq!(dec_v3.points_to_win, 1);
        assert!(dec_v3.spawn_locked);
        assert!(!dec_v3.post_reset_same_turn);

        // Non-zero turn v1/v2/v3 decodes with spawn_locked = false.
        let mut t1 = Minions::apply(&MinionsState::default(), &MinionsMove::EndPhase);
        t1.turn_cap = 40;
        let enc_t1 = Minions::encode_state(&t1);
        for len in [LEGACY_STATE_BYTES, STATE_BYTES_V2, STATE_BYTES_V3] {
            let dec = Minions::decode_state(&enc_t1[..len]).expect("legacy decode");
            assert!(!dec.spawn_locked);
            assert!(!dec.post_reset_same_turn);
            assert_eq!(dec.scores, [0, 0]);
            assert_eq!(dec.points_to_win, 1);
        }

        // Full v4 multi-point state round-trip, rotated(), same_position(), and hash sensitivity.
        let mut mp = MinionsState::default().with_points_to_win(3);
        mp.scores = [2, 1];
        mp.turn = 7;
        mp.spawn_locked = true;
        mp.post_reset_same_turn = true;
        let enc = Minions::encode_state(&mp);
        assert_eq!(enc[STATE_BYTES_V3], 2);
        assert_eq!(enc[STATE_BYTES_V3 + 1], 1);
        assert_eq!(enc[STATE_BYTES_V3 + 2], 3);
        assert_eq!(
            enc[STATE_BYTES_V3 + 3],
            FLAG_SPAWN_LOCKED | FLAG_POST_RESET_SAME_TURN
        );
        let dec = Minions::decode_state(&enc).expect("v4 decode");
        assert_eq!(dec, mp);
        assert!(dec.same_position(&mp));
        assert_ne!(mp.key(), MinionsState::default().key());

        let rot = mp.rotated();
        assert_eq!(rot.scores, [1, 2]);
        assert_eq!(rot.points_to_win, 3);
        assert!(rot.spawn_locked);
        assert!(rot.post_reset_same_turn);
        assert_eq!(rot.rotated(), mp);

        let mut diff_lock = mp.clone();
        diff_lock.spawn_locked = false;
        assert!(!mp.same_position(&diff_lock));
        assert_ne!(mp.key(), diff_lock.key());

        // Validation failures: points_to_win == 0, score > ptw, reserved flags bits set.
        let mut bad_ptw = enc.clone();
        bad_ptw[STATE_BYTES_V3 + 2] = 0;
        assert!(Minions::decode_state(&bad_ptw).is_err());

        let mut bad_score = enc.clone();
        bad_score[STATE_BYTES_V3] = 4;
        assert!(Minions::decode_state(&bad_score).is_err());

        let mut bad_flags = enc;
        bad_flags[STATE_BYTES_V3 + 3] = 0x04;
        assert!(Minions::decode_state(&bad_flags).is_err());
    }

    #[test]
    fn necro_kill_mid_turn_reset_and_match_end() {
        // Non-match-ending Necro kill (ptw = 2, scores = [0, 0]): resets mid-turn!
        let mut s = empty_state(2);
        let att = idx(2, 2);
        let def = idx(3, 2);
        s.cells[NECRO_START[0] as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[att as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[def as usize] = encode_cell(1, Unit::NECROMANCER);
        s.reinforcements[0][..5].copy_from_slice(&[0, 2, 0, 0, 0]);
        s.reinforcements[1][..5].copy_from_slice(&[0, 0, 1, 0, 0]);
        let turn_before = s.turn;
        let money_before = s.money;

        // First Skeleton attack deals 5 damage (Necro has 7 defense), second Serpent (3) finishes it.
        let att2 = idx(3, 1);
        s.cells[att2 as usize] = encode_cell(0, Unit::SERPENT);
        let s1 = Minions::apply(&s, &MinionsMove::Attack { from: att, to: def });
        assert_eq!(s1.scores, [0, 0]);
        assert_eq!(s1.winner, 0);

        let s2 = Minions::apply(&s1, &MinionsMove::Attack { from: att2, to: def });
        assert_eq!(s2.winner, 0);
        assert_eq!(s2.scores, [1, 0]);
        assert_eq!(s2.side, 0, "killer stays active for Phase B");
        assert_eq!(s2.phase, PHASE_ATTACK);
        assert_eq!(s2.turn, turn_before, "mid-turn reset does not increment turn");
        assert!(s2.spawn_locked);
        assert!(s2.post_reset_same_turn);
        assert_eq!(s2.money, money_before);
        assert_eq!(s2.reinforcements, [START_REINFORCEMENTS; 2]);
        assert_eq!(
            s2.piece_at(NECRO_START[0]),
            Some((0, Unit::NECROMANCER))
        );
        assert_eq!(
            s2.piece_at(NECRO_START[1]),
            Some((1, Unit::NECROMANCER))
        );
        // Resign is blocked during Phase B!
        assert!(!Minions::is_legal(&s2, &MinionsMove::Resign));
        // EndPhase in Phase B ends the turn immediately (no spawn phase) and clears flags.
        let s3 = Minions::apply(&s2, &MinionsMove::EndPhase);
        assert_eq!(s3.side, 1);
        assert_eq!(s3.phase, PHASE_ATTACK);
        assert_eq!(s3.turn, turn_before + 1);
        assert!(!s3.spawn_locked);
        assert!(!s3.post_reset_same_turn);
        assert_eq!(s3.money[0], money_before[0] + BASE_INCOME);

        // Match-ending Necro kill (ptw = 2, scores = [1, 0]): sets winner WITHOUT wiping cells!
        let mut mp_end = s1;
        mp_end.scores = [1, 0];
        let fin = Minions::apply(&mp_end, &MinionsMove::Attack { from: att2, to: def });
        assert_eq!(fin.winner, 1);
        assert_eq!(fin.scores, [2, 0]);
        assert_eq!(fin.piece_at(att), Some((0, Unit::SKELETON)));
        assert_eq!(fin.piece_at(def), None);
    }

    #[test]
    fn graveyard_win_reset_no_double_flip_and_match_end() {
        let mut s = empty_state(2);
        s.side = 0;
        s.phase = PHASE_SPAWN;
        s.cells[NECRO_START[0] as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[NECRO_START[1] as usize] = encode_cell(1, Unit::NECROMANCER);
        // Place side 1 units on GRAVEYARDS_TO_WIN graveyards.
        let gys: Vec<u8> = cells(s.graveyards).take(GRAVEYARDS_TO_WIN as usize).collect();
        for &g in &gys {
            s.cells[g as usize] = encode_cell(1, Unit::ZOMBIE);
        }
        let m0 = s.money[0];
        let turn0 = s.turn;

        // End side 0's turn -> side 1 scores 1 point and opens the fresh board (NO double-flip!).
        let next = Minions::apply(&s, &MinionsMove::EndPhase);
        assert_eq!(next.winner, 0);
        assert_eq!(next.scores, [0, 1]);
        assert_eq!(next.money[0], m0 + BASE_INCOME);
        assert_eq!(next.side, 1, "winner of 8-GY opens the reset board");
        assert_eq!(next.phase, PHASE_ATTACK);
        assert!(next.spawn_locked);
        assert!(!next.post_reset_same_turn);
        assert_eq!(next.turn, turn0 + 1);
        assert_eq!(next.reinforcements, [START_REINFORCEMENTS; 2]);
        // Opening turn on reset board is spawn-locked (EndPhase skips PHASE_SPAWN).
        let after_open = Minions::apply(&next, &MinionsMove::EndPhase);
        assert_eq!(after_open.side, 0);
        assert!(!after_open.spawn_locked);

        // Match-ending 8-GY win (scores = [0, 1], ptw = 2): sets winner without wiping cells.
        let mut s_match = s;
        s_match.scores = [0, 1];
        let fin = Minions::apply(&s_match, &MinionsMove::EndPhase);
        assert_eq!(fin.winner, 2);
        assert_eq!(fin.scores, [0, 2]);
        assert_eq!(fin.piece_at(gys[0]), Some((1, Unit::ZOMBIE)));
    }

    #[test]
    fn resign_rules_wire_income_reset_and_match_end() {
        // Wire round-trip, Display, and rotated().
        let bytes = Minions::encode_move(&MinionsMove::Resign);
        assert_eq!(bytes, vec![6]);
        assert_eq!(Minions::decode_move(&bytes).unwrap(), MinionsMove::Resign);
        assert_eq!(format!("{}", MinionsMove::Resign), "resign");
        assert_eq!(MinionsMove::Resign.rotated(), MinionsMove::Resign);

        // Resign must NOT appear in legal_moves(), but IS legal via is_legal().
        let mut s = empty_state(2);
        s.cells[NECRO_START[0] as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[NECRO_START[1] as usize] = encode_cell(1, Unit::NECROMANCER);
        let gys: Vec<u8> = cells(s.graveyards).take(2).collect();
        s.cells[gys[0] as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[gys[1] as usize] = encode_cell(0, Unit::ZOMBIE);

        assert!(!Minions::legal_moves(&s).contains(&MinionsMove::Resign));
        assert!(Minions::is_legal(&s, &MinionsMove::Resign));

        // Resign in PHASE_ATTACK collects 3 + 2 graveyards and resets with opp opening.
        let r1 = Minions::apply(&s, &MinionsMove::Resign);
        assert_eq!(r1.winner, 0);
        assert_eq!(r1.scores, [0, 1]);
        assert_eq!(r1.money[0], s.money[0] + BASE_INCOME + 2);
        assert_eq!(r1.side, 1);
        assert_eq!(r1.phase, PHASE_ATTACK);
        assert!(r1.spawn_locked);
        assert!(!r1.post_reset_same_turn);
        assert_eq!(r1.turn, s.turn + 1);
        assert_eq!(r1.ply, s.ply + 1);

        // Resign in PHASE_SPAWN also works and collects income after spawning.
        let sp = Minions::apply(&s, &MinionsMove::EndPhase);
        assert_eq!(sp.phase, PHASE_SPAWN);
        assert!(Minions::is_legal(&sp, &MinionsMove::Resign));
        let r_sp = Minions::apply(&sp, &MinionsMove::Resign);
        assert_eq!(r_sp.scores, [0, 1]);
        assert_eq!(r_sp.money[0], s.money[0] + BASE_INCOME + 2);
        assert_eq!(r_sp.side, 1);
        assert!(r_sp.spawn_locked);

        // Match-ending Resign preserves final board cells (no wipe!).
        let mut s_match = s;
        s_match.scores = [0, 1];
        let fin = Minions::apply(&s_match, &MinionsMove::Resign);
        assert_eq!(fin.winner, 2);
        assert_eq!(Minions::outcome(&fin), Outcome::SecondWins);
        assert_eq!(fin.scores, [0, 2]);
        assert_eq!(fin.piece_at(gys[0]), Some((0, Unit::ZOMBIE)));
        assert!(!Minions::is_legal(&fin, &MinionsMove::Resign));
    }

    #[test]
    fn adjudicate_score_first_then_nw_tiebreak() {
        let mut s = MinionsState::default().with_points_to_win(3);
        s.scores = [1, 0];
        s.nw_hist = [-50; ADJ_WINDOW];
        assert_eq!(adjudicate(&s), 1);

        s.scores = [0, 1];
        s.nw_hist = [50; ADJ_WINDOW];
        assert_eq!(adjudicate(&s), 2);

        s.scores = [1, 1];
        s.nw_hist = [10; ADJ_WINDOW];
        assert_eq!(adjudicate(&s), 1);
        s.nw_hist = [-10; ADJ_WINDOW];
        assert_eq!(adjudicate(&s), 2);
        s.nw_hist = [0; ADJ_WINDOW];
        assert_eq!(adjudicate(&s), 3);

        // Turn-cap adjudication respects score-first rule.
        s.scores = [2, 1];
        s.nw_hist = [-99; ADJ_WINDOW];
        s.turn = MAX_TURNS - 1;
        s.phase = PHASE_SPAWN;
        s.spawn_locked = false;
        let end = Minions::apply(&s, &MinionsMove::EndPhase);
        assert_eq!(end.winner, 1);
    }

    #[test]
    fn match_equity_identity_and_antisymmetry() {
        // Bit-for-bit identity at points_to_win == 1.
        for p in [0.0, 0.123456789, 0.5, 0.87654321, 1.0] {
            assert_eq!(match_equity([0, 0], 1, p).to_bits(), p.to_bits());
        }
        // Known exact points for ptw = 2 with f = 0.5.
        assert!((match_equity([1, 0], 2, 0.5) - 0.75).abs() < 1e-12);
        assert!((match_equity([0, 1], 2, 0.5) - 0.25).abs() < 1e-12);
        assert!((match_equity([0, 0], 2, 0.5) - 0.5).abs() < 1e-12);

        // Exact antisymmetry across all ptw in 1..=4, all in-progress scores, and board_p.
        for ptw in 1..=4u8 {
            for a in 0..ptw {
                for b in 0..ptw {
                    for &p in &[0.0, 0.2, 0.5, 0.8, 1.0] {
                        let v_me = match_equity([a, b], ptw, p);
                        let v_opp = match_equity([b, a], ptw, 1.0 - p);
                        assert!(
                            (v_me + v_opp - 1.0).abs() < 1e-12,
                            "antisymmetry failed: ptw={ptw} scores=[{a},{b}] p={p} v_me={v_me} v_opp={v_opp}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn match_equity_slope_and_even_values() {
        // 1-pt: exact bit-for-bit 1.0 slope and 0.5 even.
        assert_eq!(match_equity_slope([0, 0], 1).to_bits(), 1.0f64.to_bits());
        assert_eq!(match_equity_even([0, 0], 1).to_bits(), 0.5f64.to_bits());
        assert_eq!(match_equity_slope([0, 0], 0).to_bits(), 1.0f64.to_bits());
        assert_eq!(match_equity_even([0, 0], 0).to_bits(), 0.5f64.to_bits());

        // 2-pt all scores (including terminal clamp).
        let cases_2pt = [
            ([0, 0], 0.5, 0.5),
            ([1, 0], 0.5, 0.75),
            ([0, 1], 0.5, 0.25),
            ([1, 1], 1.0, 0.5),
            ([2, 0], 0.1, 1.0),
            ([0, 2], 0.1, 0.0),
        ];
        for (scores, exp_slope, exp_even) in cases_2pt {
            assert!(
                (match_equity_slope(scores, 2) - exp_slope).abs() < 1e-12,
                "2-pt slope mismatch at {scores:?}"
            );
            assert!(
                (match_equity_even(scores, 2) - exp_even).abs() < 1e-12,
                "2-pt even mismatch at {scores:?}"
            );
        }

        // 3-pt all in-progress scores (plus terminal clamp).
        let cases_3pt = [
            ([0, 0], 0.375, 0.5),
            ([1, 0], 0.375, 0.6875),
            ([0, 1], 0.375, 0.3125),
            ([2, 0], 0.25, 0.875),
            ([0, 2], 0.25, 0.125),
            ([1, 1], 0.5, 0.5),
            ([2, 1], 0.5, 0.75),
            ([1, 2], 0.5, 0.25),
            ([2, 2], 1.0, 0.5),
            ([3, 0], 0.1, 1.0),
            ([0, 3], 0.1, 0.0),
        ];
        for (scores, exp_slope, exp_even) in cases_3pt {
            assert!(
                (match_equity_slope(scores, 3) - exp_slope).abs() < 1e-12,
                "3-pt slope mismatch at {scores:?}"
            );
            assert!(
                (match_equity_even(scores, 3) - exp_even).abs() < 1e-12,
                "3-pt even mismatch at {scores:?}"
            );
        }

        // Affine identity: match_equity(p) - match_equity(q) == slope * (p - q) for all in-progress scores.
        let ps = [0.0, 0.15, 0.5, 0.73, 1.0];
        for ptw in 1..=4u8 {
            for a in 0..ptw {
                for b in 0..ptw {
                    let slope = match_equity_slope([a, b], ptw);
                    let even = match_equity_even([a, b], ptw);
                    assert!((even - match_equity([a, b], ptw, 0.5)).abs() < 1e-12);
                    for &p in &ps {
                        for &q in &ps {
                            let lhs = match_equity([a, b], ptw, p) - match_equity([a, b], ptw, q);
                            let rhs = slope * (p - q);
                            assert!(
                                (lhs - rhs).abs() < 1e-12,
                                "affine identity failed: ptw={ptw} scores=[{a},{b}] p={p} q={q} lhs={lhs} rhs={rhs}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod exile_tests {
    use playground_core::Game;

    use crate::game::{
        encode_cell, Minions, MinionsMove, MinionsState, ATTACKED, EXHAUSTED, MOVED, PHASE_ATTACK,
        PHASE_SPAWN,
    };
    use crate::map::{cell_name, idx, rot, N, NECRO_START, NUM_CELLS};
    use crate::units::{Unit, NUM_UNITS};

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = 1 + u.0 + NUM_UNITS as u8 * side;
    }

    #[test]
    fn exile_wire_legality_apply_and_omitted_from_legal_moves() {
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.money = [5, 5];

        let c_n0 = idx(0, 0);
        let c_z0 = idx(1, 0);
        let c_k0 = idx(2, 0);
        let c_empty = idx(3, 0);
        let c_n1 = idx((N - 1) as u8, (N - 1) as u8);
        let c_z1 = idx((N - 2) as u8, (N - 1) as u8);

        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_z0, 0, Unit::ZOMBIE);
        put(&mut s, c_k0, 0, Unit::SKELETON);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_z1, 1, Unit::ZOMBIE);

        // Wire tag 7 encode/decode, rotated(), and Display.
        let mv = MinionsMove::Exile { at: c_k0 };
        let enc = Minions::encode_move(&mv);
        assert_eq!(enc, vec![7, c_k0]);
        assert_eq!(Minions::decode_move(&enc).unwrap(), mv);
        assert!(Minions::decode_move(&[7]).is_err());
        assert!(Minions::decode_move(&[7, c_k0, 0]).is_err());
        assert_eq!(mv.rotated(), MinionsMove::Exile { at: rot(c_k0 as usize) as u8 });
        assert_eq!(format!("{mv}"), format!("exile {}", cell_name(c_k0)));

        // CRITICAL-1: Exile MUST be omitted from Minions::legal_moves() in both phases.
        assert!(!Minions::legal_moves(&s)
            .iter()
            .any(|m| matches!(m, MinionsMove::Exile { .. })));

        // Legality in PHASE_ATTACK: friendly minions yes; Necromancer, enemy, empty, OOB no.
        assert!(Minions::is_legal(&s, &MinionsMove::Exile { at: c_z0 }));
        assert!(Minions::is_legal(&s, &MinionsMove::Exile { at: c_k0 }));
        assert!(!Minions::is_legal(&s, &MinionsMove::Exile { at: c_n0 }));
        assert!(!Minions::is_legal(&s, &MinionsMove::Exile { at: c_z1 }));
        assert!(!Minions::is_legal(&s, &MinionsMove::Exile { at: c_n1 }));
        assert!(!Minions::is_legal(&s, &MinionsMove::Exile { at: c_empty }));
        assert!(!Minions::is_legal(&s, &MinionsMove::Exile { at: NUM_CELLS as u8 }));

        // Ignores MOVED, ATTACKED, EXHAUSTED, spawn_locked, post_reset_same_turn, and PHASE_SPAWN.
        let mut spent = s.clone();
        spent.pstate[c_k0 as usize] = MOVED | ATTACKED | EXHAUSTED;
        spent.spawn_locked = true;
        spent.post_reset_same_turn = true;
        assert!(Minions::is_legal(&spent, &MinionsMove::Exile { at: c_k0 }));

        let mut spawn_s = s.clone();
        spawn_s.phase = PHASE_SPAWN;
        spawn_s.pstate[c_z0 as usize] = EXHAUSTED;
        assert!(Minions::is_legal(&spawn_s, &MinionsMove::Exile { at: c_z0 }));
        assert!(!Minions::legal_moves(&spawn_s)
            .iter()
            .any(|m| matches!(m, MinionsMove::Exile { .. })));

        // Forbidden on terminal states.
        let mut term = s.clone();
        term.winner = 1;
        assert!(!Minions::is_legal(&term, &MinionsMove::Exile { at: c_k0 }));

        // apply(): clears cell and pstate, increments ply, $0 rebate, no reinforcement return.
        let before_money = s.money;
        let before_reinf = s.reinforcements;
        let before_ply = s.ply;
        let after = Minions::apply(&s, &MinionsMove::Exile { at: c_k0 });
        assert_eq!(after.cells[c_k0 as usize], 0);
        assert_eq!(after.pstate[c_k0 as usize], 0);
        assert_eq!(after.ply, before_ply + 1);
        assert_eq!(after.money, before_money);
        assert_eq!(after.reinforcements, before_reinf);
    }

    #[test]
    fn spawn_phase_key_ignores_ply_and_pstate_and_hashes_canonical_fields() {
        let mut a = MinionsState::with_bid(3).with_points_to_win(2);
        a.phase = PHASE_SPAWN;
        a.turn = 4;
        a.ply = 17;
        a.pstate[NECRO_START[0] as usize] = MOVED | ATTACKED;
        a.scores = [1, 0];

        let mut b = a.clone();
        b.ply = 42;
        b.pstate.fill(0);
        b.pstate[NECRO_START[1] as usize] = EXHAUSTED | (3 << 3);

        assert_ne!(a.key(), b.key());
        assert_eq!(a.spawn_phase_key(), b.spawn_phase_key());

        let base = a.spawn_phase_key();
        let mut diff_cells = a.clone();
        diff_cells.cells[idx(2, 2) as usize] = encode_cell(0, Unit::ZOMBIE);
        assert_ne!(diff_cells.spawn_phase_key(), base);

        let mut diff_money = a.clone();
        diff_money.money[0] += 1;
        assert_ne!(diff_money.spawn_phase_key(), base);

        let mut diff_reinf = a.clone();
        diff_reinf.reinforcements[0][0] += 1;
        assert_ne!(diff_reinf.spawn_phase_key(), base);

        let mut diff_scores = a.clone();
        diff_scores.scores[1] = 1;
        assert_ne!(diff_scores.spawn_phase_key(), base);

        let mut diff_water = a.clone();
        diff_water.water |= 1u128 << idx(3, 3);
        assert_ne!(diff_water.spawn_phase_key(), base);

        let mut diff_flags = a.clone();
        diff_flags.post_reset_same_turn = true;
        assert_ne!(diff_flags.spawn_phase_key(), base);
    }
}

#[cfg(test)]
mod arb_roster_tests {
    use playground_core::Game;

    use super::{
        attack_ring, damage_of, encode_cell, flying_reach_ball, net_worth, with_damage, Minions,
        MinionsMove, MinionsState, ATTACKED, EXHAUSTED, MOVED, PHASE_ATTACK, PHASE_SPAWN,
        REACH_BALL, STATE_BYTES, STATE_BYTES_V5,
    };
    use crate::bitboard::{bit, has, reachable, FULL};
    use crate::map::{dist, idx, rot, NECRO_START, NUM_CELLS};
    use crate::units::{
        asym4_kw_vs_rg_roster, Unit, UnitDef, UnitTable, CAT_SORCERER, CAT_VOID, CAT_WIGHT,
        CLASSIC_AVAIL, CLASSIC_SKELETON, CLASSIC_UNIT_TABLE, CLASSIC_WARG, LEGACY_NUM_BUYABLE,
        MAX_ROSTER_SLOTS, NUM_BUYABLE,
    };

    #[test]
    fn five_bit_damage_accumulates_up_to_31_and_preserves_flags() {
        let mut p = MOVED | ATTACKED | EXHAUSTED;
        for d in 0..=31u8 {
            p = with_damage(p, d);
            assert_eq!(damage_of(p), d);
            assert_eq!(p & (MOVED | ATTACKED | EXHAUSTED), MOVED | ATTACKED | EXHAUSTED);
        }

        // Unit with defense 20 takes 19 damage and survives; 20th damage kills it.
        let tank = UnitDef::new(9, 4, 2, 20, 1, 1, false, false, false, false);
        let hitter = UnitDef::new(7, 3, 10, 4, 1, 1, false, false, false, false);
        let mut slots = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        slots[0] = tank;
        slots[1] = hitter;
        let roster = UnitTable::intern(&slots);
        let avail = [roster.all_buyable_mask(); 2];

        let mut s = MinionsState::with_bid(0).with_roster(roster, avail);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;

        let c_n0 = idx(0, 0);
        let c_n1 = idx(6, 6);
        let c_tank = idx(3, 3);
        let c_h1 = idx(3, 2);
        let c_h2 = idx(2, 3);
        s.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[c_tank as usize] = encode_cell(1, Unit::slot(0));
        s.cells[c_h1 as usize] = encode_cell(0, Unit::slot(1));
        s.cells[c_h2 as usize] = encode_cell(0, Unit::slot(1));
        s.pstate[c_tank as usize] = with_damage(0, 9);

        let s1 = Minions::apply(&s, &MinionsMove::Attack { from: c_h1, to: c_tank });
        assert_eq!(s1.piece_at(c_tank), Some((1, Unit::slot(0))));
        assert_eq!(damage_of(s1.pstate[c_tank as usize]), 19);

        let s2 = Minions::apply(&s1, &MinionsMove::Attack { from: c_h2, to: c_tank });
        assert_eq!(s2.cells[c_tank as usize], 0, "20+ total damage must kill def-20 tank");
    }

    #[test]
    fn avail_gates_buy_only_not_existing_reinforcement_spawn() {
        let (roster, avail) = asym4_kw_vs_rg_roster();
        let mut s = MinionsState::with_bid(0).with_roster(roster, avail);
        s.turn = 2;
        s.spawn_locked = false;
        s.side = 0;
        s.phase = PHASE_SPAWN;
        s.money = [20, 20];
        // Side 0 can buy Z, K, W (NOT R or G), but already holds a Serpent reinforcement in hand.
        s.reinforcements[0][Unit::SERPENT.reinforcement_slot().unwrap()] = 1;

        assert!(s.can_buy(0, Unit::ZOMBIE));
        assert!(s.can_buy(0, Unit::SKELETON));
        assert!(s.can_buy(0, Unit::WARG));
        assert!(!s.can_buy(0, Unit::SERPENT));
        assert!(!s.can_buy(0, Unit::GHOST));

        let legal = Minions::legal_moves(&s);
        assert!(legal.contains(&MinionsMove::Buy(Unit::SKELETON)));
        assert!(legal.contains(&MinionsMove::Buy(Unit::WARG)));
        assert!(!legal.contains(&MinionsMove::Buy(Unit::SERPENT)));
        assert!(!legal.contains(&MinionsMove::Buy(Unit::GHOST)));
        assert!(
            legal
                .iter()
                .any(|m| matches!(m, MinionsMove::Spawn { unit, .. } if *unit == Unit::SERPENT)),
            "existing reinforcement must remain spawnable even when !can_buy"
        );

        // rotated() swaps avail and preserves roster.
        let r = s.rotated();
        assert_eq!(r.avail, [avail[1], avail[0]]);
        assert_eq!(r.roster, s.roster);
        assert_eq!(r.rotated(), s);

        // reset_board preserves roster and avail.
        let mut mp = s.clone().with_points_to_win(2);
        mp.reset_board(1, false);
        assert_eq!(mp.roster, s.roster);
        assert_eq!(mp.avail, s.avail);
    }

    #[test]
    fn v4_canonical_classic_and_v5_custom_roster_wire_roundtrip_and_keys() {
        // Canonical classic emits exact STATE_BYTES v4 (273B at board10, 171B at 7x7).
        let classic = MinionsState::with_bid(3);
        assert!(classic.is_canonical_classic());
        let enc_v4 = Minions::encode_state(&classic);
        assert_eq!(enc_v4.len(), STATE_BYTES);
        let dec_v4 = Minions::decode_state(&enc_v4).expect("decode v4");
        assert_eq!(dec_v4, classic);
        assert_eq!(dec_v4.avail, [CLASSIC_AVAIL, CLASSIC_AVAIL]);

        // encode_state_v5 emits exact STATE_BYTES_V5 even for canonical classic, and decodes back equal.
        let enc_classic_v5 = classic.encode_state_v5();
        assert_eq!(enc_classic_v5.len(), STATE_BYTES_V5);
        #[cfg(feature = "board10")]
        assert_eq!(STATE_BYTES_V5, 513);
        #[cfg(not(feature = "board10"))]
        assert_eq!(STATE_BYTES_V5, 411);
        let dec_classic_v5 = Minions::decode_state(&enc_classic_v5).expect("decode classic v5");
        assert_eq!(dec_classic_v5, classic);

        // Non-classic roster in high slots (slot 15 & slot 23) + asymmetric avail + high-slot board & reinf.
        let mut slots = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        slots[15] = UnitDef::new_unsummon(7, 2, 5, 2, 3, false, true, false, true);
        slots[23] = UnitDef::new(5, 2, 4, 12, 2, 2, false, false, true, false);
        let roster = UnitTable::intern(&slots);
        let avail = [
            (1u32 << Unit::ZOMBIE.0) | (1u32 << Unit::slot(15).0),
            (1u32 << Unit::ZOMBIE.0) | (1u32 << Unit::slot(23).0),
        ];

        let mut custom = MinionsState::with_bid(-2).with_roster(roster, avail);
        custom.turn = 5;
        custom.spawn_locked = false;
        custom.cells[idx(2, 2) as usize] = encode_cell(0, Unit::slot(15));
        custom.cells[idx(4, 4) as usize] = encode_cell(1, Unit::slot(23));
        custom.pstate[idx(4, 4) as usize] = with_damage(MOVED, 11);
        custom.reinforcements[0][Unit::slot(15).reinforcement_slot().unwrap()] = 2;
        custom.reinforcements[1][Unit::slot(23).reinforcement_slot().unwrap()] = 3;

        assert!(!custom.is_canonical_classic());
        let enc_v5 = Minions::encode_state(&custom);
        assert_eq!(enc_v5.len(), STATE_BYTES_V5);
        let dec_v5 = Minions::decode_state(&enc_v5).expect("decode custom v5");
        assert_eq!(dec_v5, custom);
        assert_eq!(dec_v5.piece_at(idx(2, 2)), Some((0, Unit::slot(15))));
        assert_eq!(dec_v5.piece_at(idx(4, 4)), Some((1, Unit::slot(23))));
        assert_eq!(damage_of(dec_v5.pstate[idx(4, 4) as usize]), 11);

        // Keys & same_position distinguish avail and roster changes.
        let mut diff_avail = custom.clone();
        diff_avail.avail[0] |= 1u32 << Unit::slot(23).0;
        assert_ne!(custom.key(), diff_avail.key());
        assert_ne!(custom.pos_key(), diff_avail.pos_key());
        assert_ne!(custom.spawn_phase_key(), diff_avail.spawn_phase_key());
        assert!(!custom.same_position(&diff_avail));

        // Canonical-classic table with asymmetric avail must emit v5 (NOT v4) and round-trip.
        let (_, asym_avail) = asym4_kw_vs_rg_roster();
        let asym = MinionsState::with_bid(0).with_roster(&CLASSIC_UNIT_TABLE, asym_avail);
        assert!(!asym.is_canonical_classic());
        let enc_asym = Minions::encode_state(&asym);
        assert_eq!(enc_asym.len(), STATE_BYTES_V5);
        assert_eq!(Minions::decode_state(&enc_asym).unwrap(), asym);

        // Validation: v5 rejects invalid avail bit (pointing to unoccupied slot) and occupied cell on unoccupied slot.
        let mut bad_avail = enc_v5.clone();
        let avail_off = STATE_BYTES + 2 * (NUM_BUYABLE - LEGACY_NUM_BUYABLE);
        let bad_mask = custom.avail[0] | (1u32 << Unit::slot(0).0);
        bad_avail[avail_off..avail_off + 4].copy_from_slice(&bad_mask.to_le_bytes());
        assert!(Minions::decode_state(&bad_avail).is_err());

        let mut bad_cell = enc_v5;
        bad_cell[idx(3, 3) as usize] = encode_cell(0, Unit::slot(0));
        assert!(Minions::decode_state(&bad_cell).is_err());

        // Different roster with same board cells (only Necromancers) still has distinct keys.
        let mut slots2 = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        slots2[0] = CLASSIC_SKELETON;
        slots2[1] = CLASSIC_WARG;
        let r2 = UnitTable::intern(&slots2);
        let mut s_a = MinionsState::with_bid(0);
        s_a.cells.fill(0);
        s_a.cells[NECRO_START[0] as usize] = encode_cell(0, Unit::NECROMANCER);
        s_a.cells[NECRO_START[1] as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut s_b = s_a.clone().with_roster(r2, [r2.all_buyable_mask(); 2]);
        s_b.cells = s_a.cells;
        assert_eq!(s_a.cells.len(), NUM_CELLS);
        assert_ne!(s_a.key(), s_b.key());
        assert_ne!(s_a.pos_key(), s_b.pos_key());
        assert!(!s_a.same_position(&s_b));
    }

    #[test]
    fn reach_ball_and_attack_ring_exact_parity() {
        for a in 0..NUM_CELLS as u8 {
            for r in 0u8..=6 {
                let ref_ball = reachable(bit(a), r, FULL);
                assert_eq!(REACH_BALL[a as usize][r as usize], ref_ball);
                assert_eq!(flying_reach_ball(a, r), ref_ball);
                assert_eq!(attack_ring(a, r), ref_ball & !bit(a));
                for b in 0..NUM_CELLS as u8 {
                    assert_eq!(
                        has(REACH_BALL[a as usize][r as usize], b),
                        dist(a, b) <= u32::from(r)
                    );
                }
            }
        }
        // Verify move_target_bb, move_reach_raw, move_target_bb_in, attack_targets, and attack_moves_filtered
        // match reference flood-fill & dist() scan on flying, speed-1, speed-3, and range-1..=3 units.
        let r3_fly = UnitDef::new(5, 2, 3, 2, 3, 3, false, true, false, false);
        let r2_walk1 = UnitDef::new(4, 1, 2, 2, 1, 2, false, false, false, false);
        let r1_walk3 = UnitDef::new(4, 1, 2, 2, 3, 1, false, false, false, false);
        let roster = UnitTable::from_slice(&[r3_fly, r2_walk1, r1_walk3]);
        let mask = roster.all_buyable_mask();
        let mut s = MinionsState::with_bid(0).with_roster(roster, [mask, mask]);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.water = bit(idx(2, 2)) | bit(idx(3, 2)) | bit(idx(2, 3));
        let f0 = idx(1, 2);
        let f1 = idx(2, 1);
        let f2 = idx(3, 3);
        let e0 = idx(4, 2);
        let e1 = idx(3, 1);
        let e2 = idx(1, 4);
        s.cells[f0 as usize] = encode_cell(0, Unit::slot(0));
        s.cells[f1 as usize] = encode_cell(0, Unit::slot(1));
        s.cells[f2 as usize] = encode_cell(0, Unit::slot(2));
        s.cells[e0 as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[e1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[e2 as usize] = encode_cell(1, Unit::NECROMANCER);
        let enemies = s.side_bb(1);
        let empty = s.empty_bb();
        for &p in &[f0, f1, f2] {
            let (sd, u) = s.piece_at(p).unwrap();
            let st = s.stats_for(sd, u);
            let pass = if st.flying { FULL } else { !(enemies | s.water) };
            let ref_raw = reachable(bit(p), st.speed, pass);
            assert_eq!(s.move_reach_raw(p), ref_raw);
            assert_eq!(s.move_target_bb(p), ref_raw & empty);
            assert_eq!(s.move_target_bb_in(p, enemies, empty), ref_raw & empty);
            let ref_atk: Vec<u8> = (0..NUM_CELLS as u8)
                .filter(|&c| {
                    s.piece_at(c).is_some_and(|(sd, _)| sd == 1)
                        && dist(p, c) <= u32::from(st.range)
                })
                .collect();
            assert_eq!(s.attack_targets(p), ref_atk);
        }
        let mut filt = Vec::new();
        s.attack_moves_filtered(|_, _| true, |_| true, &mut filt);
        let all_legal = Minions::legal_moves(&s);
        let mut ref_atks: Vec<MinionsMove> = all_legal
            .into_iter()
            .filter(|m| matches!(m, MinionsMove::Attack { .. }))
            .collect();
        let mut got_atks: Vec<MinionsMove> = filt
            .into_iter()
            .filter(|m| matches!(m, MinionsMove::Attack { .. }))
            .collect();
        ref_atks.sort_by_key(|m| format!("{m:?}"));
        got_atks.sort_by_key(|m| format!("{m:?}"));
        assert_eq!(got_atks, ref_atks);
    }

    #[test]
    fn blink_exile_returns_non_exhausted_only_and_allows_same_turn_respawn() {
        let roster = UnitTable::from_slice(&[CAT_VOID, CAT_WIGHT]);
        let u_void = Unit::slot(0);
        let u_wight = Unit::slot(1);
        // Side 0 cannot buy Void (`avail` only has Zombie + Wight), testing unbuyable same-turn respawn!
        let avail0 = (1u32 << Unit::ZOMBIE.0) | (1u32 << u_wight.0);
        let avail1 = roster.all_buyable_mask();
        let mut s = MinionsState::with_bid(0).with_roster(roster, [avail0, avail1]);
        s.turn = 2;
        s.spawn_locked = false;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.cells.fill(0);
        s.pstate.fill(0);
        let c_n0 = idx(1, 1);
        let c_n1 = idx(5, 5);
        let c_void = idx(3, 3);
        let c_wight = idx(2, 3);
        s.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[c_void as usize] = encode_cell(0, u_void);
        s.cells[c_wight as usize] = encode_cell(0, u_wight);

        // Non-exhausted blink unit appears as Exile in legal_moves; non-blink Wight does not.
        let legal = Minions::legal_moves(&s);
        assert!(legal.contains(&MinionsMove::Exile { at: c_void }));
        assert!(!legal.contains(&MinionsMove::Exile { at: c_wight }));

        // Blinking Void returns +1 to reinforcements[0] and keeps net_worth invariant.
        let nw_before = net_worth(&s, 0);
        let void_slot = u_void.reinforcement_slot().unwrap();
        let s1 = Minions::apply(&s, &MinionsMove::Exile { at: c_void });
        assert_eq!(s1.cells[c_void as usize], 0);
        assert_eq!(s1.reinforcements[0][void_slot], 1);
        assert_eq!(net_worth(&s1, 0), nw_before);

        // Non-blink Wight exile destroys with +0 reinforcements.
        let wight_slot = u_wight.reinforcement_slot().unwrap();
        let s_w = Minions::apply(&s1, &MinionsMove::Exile { at: c_wight });
        assert_eq!(s_w.reinforcements[0][wight_slot], 0);

        // Same-turn respawn of blinked Void in PHASE_SPAWN (even though !can_buy).
        let s2 = Minions::apply(&s1, &MinionsMove::EndPhase);
        assert_eq!(s2.phase, PHASE_SPAWN);
        let spawn_cell = s2.spawn_cells(0)[0];
        let sp = MinionsMove::Spawn {
            unit: u_void,
            at: spawn_cell,
        };
        assert!(Minions::is_legal(&s2, &sp));
        let s3 = Minions::apply(&s2, &sp);
        assert_eq!(s3.piece_at(spawn_cell), Some((0, u_void)));
        assert_ne!(s3.pstate[spawn_cell as usize] & EXHAUSTED, 0);
        assert_eq!(s3.reinforcements[0][void_slot], 0);

        // Exiling an EXHAUSTED blink unit must NOT return it to reinforcements (prevents loops).
        assert!(!Minions::legal_moves(&s3).contains(&MinionsMove::Exile { at: spawn_cell }));
        let s4 = Minions::apply(&s3, &MinionsMove::Exile { at: spawn_cell });
        assert_eq!(s4.cells[spawn_cell as usize], 0);
        assert_eq!(s4.reinforcements[0][void_slot], 0);
    }

    #[test]
    fn flurry_attack_split_and_multi_unsummon_semantics() {
        let roster =
            UnitTable::from_slice(&[CAT_WIGHT, CAT_SORCERER, CLASSIC_SKELETON, CLASSIC_WARG]);
        let u_wight = Unit::slot(0);
        let u_sorc = Unit::slot(1);
        let u_skel = Unit::slot(2);
        let u_warg = Unit::slot(3);
        let mask = roster.all_buyable_mask();
        let mut s = MinionsState::with_bid(0).with_roster(roster, [mask, mask]);
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.cells.fill(0);
        s.pstate.fill(0);

        let c_n0 = idx(0, 0);
        let c_n1 = idx(6, 6);
        let c_wight = idx(3, 3);
        let c_e1 = idx(3, 4); // Skel (def 2, pers)
        let c_e2 = idx(4, 3); // Wight (def 3)
        s.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[c_wight as usize] = encode_cell(0, u_wight);
        s.cells[c_e1 as usize] = encode_cell(1, u_skel);
        s.cells[c_e2 as usize] = encode_cell(1, u_wight);

        // Encode/decode/rotate round-trip for AttackSplit (tag 8, 4 bytes).
        let split1 = MinionsMove::AttackSplit {
            from: c_wight,
            to: c_e2,
            dmg: 2,
        };
        let enc = Minions::encode_move(&split1);
        assert_eq!(enc, vec![8, c_wight, c_e2, 2]);
        assert_eq!(Minions::decode_move(&enc).unwrap(), split1);
        assert_eq!(
            split1.rotated(),
            MinionsMove::AttackSplit {
                from: rot(c_wight as usize) as u8,
                to: rot(c_e2 as usize) as u8,
                dmg: 2,
            }
        );

        // Invalid AttackSplit amounts rejected.
        assert!(!Minions::is_legal(
            &s,
            &MinionsMove::AttackSplit {
                from: c_wight,
                to: c_e2,
                dmg: 0
            }
        ));
        assert!(!Minions::is_legal(
            &s,
            &MinionsMove::AttackSplit {
                from: c_wight,
                to: c_e2,
                dmg: 6
            }
        ));

        // Wight splits 2 dmg onto c_e2 (def 3 -> 1 HP left), then kills c_e1 (def 2), then finishes c_e2 (1 HP).
        assert!(Minions::is_legal(&s, &split1));
        let s1 = Minions::apply(&s, &split1);
        assert_eq!(s1.attack_spent(c_wight), 2);
        assert_eq!(s1.remaining_attack_capacity(c_wight, u_wight), 3);
        assert!(!s1.can_move_piece(c_wight));
        assert!(s1.can_attack_piece(c_wight, u_wight));
        assert_eq!(s1.damage_on(c_e2), 2);

        // Default Attack on c_e1 (def 2) spends min(3, 2) = 2 damage -> kills c_e1, leaving 1 flurry dmg.
        let s2 = Minions::apply(
            &s1,
            &MinionsMove::Attack {
                from: c_wight,
                to: c_e1,
            },
        );
        assert_eq!(s2.piece_at(c_e1), None);
        assert_eq!(s2.attack_spent(c_wight), 4);
        assert_eq!(s2.remaining_attack_capacity(c_wight, u_wight), 1);

        // Final 1 damage finishes c_e2 and exhausts Wight's flurry budget.
        let s3 = Minions::apply(
            &s2,
            &MinionsMove::Attack {
                from: c_wight,
                to: c_e2,
            },
        );
        assert_eq!(s3.piece_at(c_e2), None);
        assert_eq!(s3.remaining_attack_capacity(c_wight, u_wight), 0);
        assert!(!s3.can_attack_piece(c_wight, u_wight));

        // Sorcerer (`**`) bounces 2 non-persistent Wargs in one turn OR kills 2-HP persistent Skeleton.
        let mut s_sorc = s.clone();
        s_sorc.cells[c_wight as usize] = encode_cell(0, u_sorc);
        s_sorc.cells[c_e1 as usize] = encode_cell(1, u_warg);
        s_sorc.cells[c_e2 as usize] = encode_cell(1, u_warg);
        let warg_slot = u_warg.reinforcement_slot().unwrap();
        let b1 = Minions::apply(
            &s_sorc,
            &MinionsMove::Attack {
                from: c_wight,
                to: c_e1,
            },
        );
        assert_eq!(b1.remaining_attack_capacity(c_wight, u_sorc), 1);
        assert_eq!(b1.reinforcements[1][warg_slot], 1);
        let b2 = Minions::apply(
            &b1,
            &MinionsMove::Attack {
                from: c_wight,
                to: c_e2,
            },
        );
        assert_eq!(b2.remaining_attack_capacity(c_wight, u_sorc), 0);
        assert_eq!(b2.reinforcements[1][warg_slot], 2);

        // Persistent 2-HP Skeleton killed by 2 stars from Sorcerer.
        let mut s_pers = s.clone();
        s_pers.cells[c_wight as usize] = encode_cell(0, u_sorc);
        s_pers.cells[c_e1 as usize] = encode_cell(1, u_skel);
        s_pers.cells[c_e2 as usize] = 0;
        let p1 = Minions::apply(
            &s_pers,
            &MinionsMove::Attack {
                from: c_wight,
                to: c_e1,
            },
        );
        assert_eq!(p1.damage_on(c_e1), 1);
        assert_eq!(p1.remaining_attack_capacity(c_wight, u_sorc), 1);
        let p2 = Minions::apply(
            &p1,
            &MinionsMove::Attack {
                from: c_wight,
                to: c_e1,
            },
        );
        assert_eq!(p2.piece_at(c_e1), None);
        assert_eq!(p2.remaining_attack_capacity(c_wight, u_sorc), 0);
    }
}

#[cfg(test)]
mod necro_variant_tests {
    use playground_core::Game;

    use super::{
        encode_cell, net_worth, Minions, MinionsMove, MinionsState, FLAG_NECRO_PENDING_0,
        GRAVEYARDS_TO_WIN, PHASE_ATTACK, PHASE_SPAWN, START_REINFORCEMENTS, STATE_BYTES,
        STATE_BYTES_V5, STATE_BYTES_V6, STATE_BYTES_V7,
    };
    use crate::bitboard::{bit, cells};
    use crate::map::{idx, DEFAULT_GRAVEYARD_BB, NECRO_START};
    use crate::units::{
        NecroSpec, Unit, ALL_ADV_NECROS_MASK, NECRO_ARCANE, NECRO_BASIC, NECRO_DEADLY,
        NECRO_FLURRY, NECRO_MOUNTED, NECRO_RANGED, NECRO_ZOMBIE, NUM_BUYABLE, N_ADV_NECROS,
        N_ADV_NECROS_FULL,
    };

    fn blank_necro_state(necros: [NecroSpec; 2]) -> MinionsState {
        let mut s = MinionsState::default().with_necros(necros);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.money = [10, 10];
        s.turn = 2;
        s.spawn_locked = false;
        s.phase = PHASE_ATTACK;
        s
    }

    #[test]
    fn deadly_necro_deals_10_damage_and_never_unsummons() {
        let mut s = blank_necro_state([NECRO_DEADLY, NECRO_ARCANE]);
        let n0 = idx(2, 2);
        let z1 = idx(3, 2);
        let n1 = idx(2, 3);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[z1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

        // Deadly kills a non-persistent Zombie outright (does NOT bounce it to reinforcements!).
        let after_z = Minions::apply(&s, &MinionsMove::Attack { from: n0, to: z1 });
        assert_eq!(after_z.piece_at(z1), None);
        assert_eq!(after_z.reinforcements[1][0], 0, "Deadly must kill, not unsummon");

        // Deadly deals 10 damage and one-shots Arcane (def 10), winning the game!
        let after_n = Minions::apply(&s, &MinionsMove::Attack { from: n0, to: n1 });
        assert_eq!(after_n.winner, 1);
        assert_eq!(after_n.piece_at(n1), None);

        // Against Deadly (def 15), one 10-damage strike leaves 5 HP remaining.
        let mut s2 = s.clone();
        s2.necros[1] = NECRO_DEADLY;
        let chip = Minions::apply(&s2, &MinionsMove::Attack { from: n0, to: n1 });
        assert_eq!(chip.winner, 0);
        assert_eq!(chip.damage_on(n1), 10);
        assert_eq!(chip.piece_at(n1), Some((1, Unit::NECROMANCER)));
    }

    #[test]
    fn ranged_necro_hits_distance_2_on_range_1_roster() {
        let mut s = blank_necro_state([NECRO_RANGED, NECRO_BASIC]);
        assert_eq!(s.roster.max_range, 1);
        assert_eq!(s.max_range(), 2);

        let n0 = idx(1, 2);
        let z_d2 = idx(3, 2); // distance 2
        let z_d3 = idx(4, 2); // distance 3
        let n1 = idx(1, 4); // distance 2 (persistent)
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[z_d2 as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[z_d3 as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

        let targets = s.attack_targets(n0);
        assert!(targets.contains(&z_d2));
        assert!(targets.contains(&n1));
        assert!(!targets.contains(&z_d3));

        // Unsummons distance-2 Zombie into opponent's reinforcements.
        let after = Minions::apply(&s, &MinionsMove::Attack { from: n0, to: z_d2 });
        assert_eq!(after.piece_at(z_d2), None);
        assert_eq!(after.reinforcements[1][0], 1);
    }

    #[test]
    fn flurry_necro_flies_over_water_and_unsummons_three_targets() {
        let mut s = blank_necro_state([NECRO_FLURRY, NECRO_BASIC]);
        let n0 = idx(2, 2);
        let water_hex = idx(3, 2);
        let z1 = idx(2, 3);
        let z2 = idx(1, 2);
        let z3 = idx(2, 1);
        let n1 = idx(5, 5);
        s.water = bit(water_hex);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[z1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[z2 as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[z3 as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

        // Flying Necro can move onto water and round-trip through v6 wire encoding while on water.
        assert!(s.move_targets(n0).contains(&water_hex));
        let on_water = Minions::apply(&s, &MinionsMove::Move { from: n0, to: water_hex });
        let enc = Minions::encode_state(&on_water);
        assert_eq!(enc.len(), STATE_BYTES_V6);
        let dec = Minions::decode_state(&enc).expect("flying necro on water must decode");
        assert_eq!(dec, on_water);

        // `***` (`Unsummon(3)`) bounces all 3 Zombies in one turn.
        assert_eq!(s.remaining_attack_capacity(n0, Unit::NECROMANCER), 3);
        let s1 = Minions::apply(&s, &MinionsMove::Attack { from: n0, to: z1 });
        assert_eq!(s1.remaining_attack_capacity(n0, Unit::NECROMANCER), 2);
        let s2 = Minions::apply(&s1, &MinionsMove::Attack { from: n0, to: z2 });
        assert_eq!(s2.remaining_attack_capacity(n0, Unit::NECROMANCER), 1);
        let s3 = Minions::apply(&s2, &MinionsMove::Attack { from: n0, to: z3 });
        assert_eq!(s3.remaining_attack_capacity(n0, Unit::NECROMANCER), 0);
        assert_eq!(s3.reinforcements[1][0], 3);
        assert!(!s3.can_attack_piece(n0, Unit::NECROMANCER));
    }

    #[test]
    fn mounted_necro_speed_2_lumbering_blocks_move_attack_not_spawn() {
        let mut s = blank_necro_state([NECRO_MOUNTED, NECRO_BASIC]);
        let n0 = idx(1, 2);
        let dest = idx(3, 2); // distance 2
        let z1 = idx(4, 2); // adjacent to dest
        let n1 = idx(5, 5);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[z1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.reinforcements[0][0] = 1;

        assert!(s.move_targets(n0).contains(&dest));
        let moved = Minions::apply(&s, &MinionsMove::Move { from: n0, to: dest });
        // Lumbering prevents attacking after moving.
        assert!(!moved.can_attack_piece(dest, Unit::NECROMANCER));
        assert!(moved.attack_targets(dest).is_empty());

        // Lumbering NEVER prevents spawning adjacent to the moved Necromancer!
        let spawn_phase = Minions::apply(&moved, &MinionsMove::EndPhase);
        assert_eq!(spawn_phase.phase, PHASE_SPAWN);
        let sp_cell = idx(3, 1);
        let sp_mv = MinionsMove::Spawn {
            unit: Unit::ZOMBIE,
            at: sp_cell,
        };
        assert!(Minions::is_legal(&spawn_phase, &sp_mv));
        let after_sp = Minions::apply(&spawn_phase, &sp_mv);
        assert_eq!(after_sp.piece_at(sp_cell), Some((0, Unit::ZOMBIE)));
    }

    #[test]
    fn zombie_necro_timing_turn0_turns_gy_reset_midturn_necro_kill_resign_and_cap() {
        // 1. Turn 0 opener (`with_necros` is idempotent and re-primes `nw_hist`).
        let s0 = MinionsState::with_bid(0)
            .with_necros([NECRO_ZOMBIE, NECRO_ZOMBIE])
            .with_necros([NECRO_ZOMBIE, NECRO_ZOMBIE]);
        assert_eq!(s0.reinforcements[0][0], START_REINFORCEMENTS[0] + 1);
        assert_eq!(s0.reinforcements[1][0], START_REINFORCEMENTS[0]);
        assert_eq!(
            s0.nw_hist[0],
            (net_worth(&s0, 0) as i32 - net_worth(&s0, 1) as i32) as i16
        );

        // Turn 0 -> Turn 1: P0 collects $2 base_income, P1 gets +1Z -> 2Z ready to spawn.
        let s1 = Minions::apply(&s0, &MinionsMove::EndPhase);
        assert_eq!(s1.side, 1);
        assert_eq!(s1.money[0], 2, "Zombie Necro base_income must be 2");
        assert_eq!(s1.reinforcements[0][0], 2);
        assert_eq!(s1.reinforcements[1][0], 2);

        // Turn 1 -> Turn 2: P1 passes attack+spawn, collects $2, P0 gets +1Z -> 3Z ready to spawn.
        let s1_sp = Minions::apply(&s1, &MinionsMove::EndPhase);
        let s2 = Minions::apply(&s1_sp, &MinionsMove::EndPhase);
        assert_eq!(s2.side, 0);
        assert_eq!(s2.money[1], 2);
        assert_eq!(s2.reinforcements[0][0], 3);
        assert_eq!(s2.reinforcements[1][0], 2);

        // 2. Mid-turn Necro-kill reset (`N1`): P0 kills P1's Necro with `points_to_win = 2`.
        let mut mk = MinionsState::with_bid(0)
            .with_points_to_win(2)
            .with_necros([NECRO_ZOMBIE, NECRO_ZOMBIE]);
        mk.turn = 4;
        mk.spawn_locked = false;
        mk.cells.fill(0);
        let k0 = idx(2, 2);
        let n1 = idx(3, 2);
        mk.cells[NECRO_START[0] as usize] = encode_cell(0, Unit::NECROMANCER);
        mk.cells[k0 as usize] = encode_cell(0, Unit::SKELETON);
        mk.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        // Pre-damage enemy Zombie Necro (def=10) to 5 so Skeleton's 5 dmg kills it.
        mk.pstate[n1 as usize] = 5 << 3;
        let phase_b = Minions::apply(&mk, &MinionsMove::Attack { from: k0, to: n1 });
        assert_eq!(phase_b.winner, 0);
        assert_eq!(phase_b.scores, [1, 0]);
        assert!(phase_b.post_reset_same_turn && phase_b.spawn_locked);
        assert_eq!(phase_b.side, 0);
        assert_eq!(
            phase_b.reinforcements[0][0], 2,
            "N1: opener of mid-turn reset must start Phase B with 1 + extra_zombies = 2 Zombies"
        );
        assert_eq!(phase_b.reinforcements[1][0], 1);

        // Ending Phase B hands to P1 with 2 Zombies; ending P1's turn gives P0 3 Zombies!
        let after_b = Minions::apply(&phase_b, &MinionsMove::EndPhase);
        assert_eq!(after_b.side, 1);
        assert_eq!(after_b.reinforcements[0][0], 2);
        assert_eq!(after_b.reinforcements[1][0], 2);
        let after_p1 = Minions::apply(
            &Minions::apply(&after_b, &MinionsMove::EndPhase),
            &MinionsMove::EndPhase,
        );
        assert_eq!(after_p1.side, 0);
        assert_eq!(after_p1.reinforcements[0][0], 3);

        // 3. GY-win reset (`points_to_win = 2`): P1 holds GRAVEYARDS_TO_WIN at end of P0's turn.
        let mut gy = MinionsState::with_bid(0)
            .with_points_to_win(2)
            .with_necros([NECRO_ZOMBIE, NECRO_ZOMBIE]);
        gy.turn = 2;
        gy.spawn_locked = false;
        gy.cells.fill(0);
        gy.cells[NECRO_START[0] as usize] = encode_cell(0, Unit::NECROMANCER);
        gy.cells[NECRO_START[1] as usize] = encode_cell(1, Unit::NECROMANCER);
        for c in cells(DEFAULT_GRAVEYARD_BB).take(GRAVEYARDS_TO_WIN as usize) {
            gy.cells[c as usize] = encode_cell(1, Unit::ZOMBIE);
        }
        let gy_reset = Minions::apply(
            &Minions::apply(&gy, &MinionsMove::EndPhase),
            &MinionsMove::EndPhase,
        );
        assert_eq!(gy_reset.scores, [0, 1]);
        assert_eq!(gy_reset.side, 1);
        assert!(gy_reset.spawn_locked && !gy_reset.post_reset_same_turn);
        assert_eq!(gy_reset.reinforcements[1][0], 2);
        assert_eq!(gy_reset.reinforcements[0][0], 1);

        // 4. `resign_board` reset + asymmetric `base_income` ($3 Arcane vs $2 Zombie).
        let mut rs = MinionsState::with_bid(0)
            .with_points_to_win(2)
            .with_necros([NECRO_ARCANE, NECRO_ZOMBIE]);
        rs.turn = 2;
        rs.spawn_locked = false;
        let after_rs = Minions::apply(&rs, &MinionsMove::Resign);
        assert_eq!(after_rs.scores, [0, 1]);
        assert_eq!(after_rs.money[0], 3, "Arcane base_income on resign must be 3");
        assert_eq!(after_rs.side, 1);
        assert_eq!(after_rs.reinforcements[1][0], 2, "Zombie opener after resign gets +1Z");
        assert_eq!(after_rs.reinforcements[0][0], 1);

        // 5. `turn_cap` terminal: NO phantom zombie granted to opponent when game ends!
        let mut cap = MinionsState::with_bid(0)
            .with_turn_cap(1)
            .with_necros([NECRO_ZOMBIE, NECRO_ZOMBIE]);
        let mut r0 = [0u8; NUM_BUYABLE];
        r0[0] = 2;
        cap.reinforcements = [r0, START_REINFORCEMENTS];
        let ended = Minions::apply(&cap, &MinionsMove::EndPhase);
        assert_ne!(ended.winner, 0);
        assert_eq!(
            ended.reinforcements[1][0], 1,
            "must NOT grant phantom zombie to opponent after turn_cap ends the game"
        );
    }

    #[test]
    fn asymmetric_necros_rotated_involution_wire_v6_and_hashes() {
        let base = MinionsState::with_bid(2).with_necros([NECRO_DEADLY, NECRO_RANGED]);
        assert!(!base.is_canonical_classic());
        let rot = base.rotated();
        assert_eq!(rot.necros, [NECRO_RANGED, NECRO_DEADLY]);
        assert_eq!(rot.rotated(), base);

        // Wire v6 round-trip (533B on board10 / 431B on 7x7).
        let v6 = Minions::encode_state(&base);
        assert_eq!(v6.len(), STATE_BYTES_V6);
        assert_eq!(Minions::decode_state(&v6).unwrap(), base);

        // Legacy v4/v5 still encode cleanly for Basic Necros and decode as [NECRO_BASIC; 2].
        let basic = MinionsState::default();
        assert_eq!(Minions::encode_state(&basic).len(), STATE_BYTES);
        let v5 = basic.encode_state_v5();
        assert_eq!(v5.len(), STATE_BYTES_V5);
        assert_eq!(Minions::decode_state(&v5).unwrap().necros, [NECRO_BASIC; 2]);

        // Hashes MUST distinguish different Necromancers on identical boards.
        let mut a = blank_necro_state([NECRO_BASIC, NECRO_BASIC]);
        let mut b = blank_necro_state([NECRO_ARCANE, NECRO_BASIC]);
        let mut c = blank_necro_state([NECRO_DEADLY, NECRO_RANGED]);
        a.cells[idx(1, 1) as usize] = encode_cell(0, Unit::NECROMANCER);
        b.cells[idx(1, 1) as usize] = encode_cell(0, Unit::NECROMANCER);
        c.cells[idx(1, 1) as usize] = encode_cell(0, Unit::NECROMANCER);
        assert_ne!(a.key(), b.key());
        assert_ne!(b.key(), c.key());
        assert_ne!(a.pos_key(), b.pos_key());
        assert_ne!(a.spawn_phase_key(), b.spawn_phase_key());
        assert!(!a.same_position(&b));
    }

    #[test]
    fn adv_necro_sel_wire_v7_wraparound_resets_and_is_legal_guard() {
        // 1. Move encode/decode tag 9, rotated(), Display.
        for slot in 0..N_ADV_NECROS as u8 {
            let mv = MinionsMove::PickNecro(slot);
            assert_eq!(mv.rotated(), mv);
            let enc = Minions::encode_move(&mv);
            assert_eq!(enc, vec![9, slot]);
            assert_eq!(Minions::decode_move(&enc).unwrap(), mv);
            assert!(format!("{mv}").starts_with("pick_necro "));
        }
        assert!(Minions::decode_move(&[9, N_ADV_NECROS_FULL as u8]).is_err());

        // 2. Wire v7 round-trip, rotated() involution, and hash/same_position isolation.
        let s_pend = MinionsState::with_bid(2)
            .with_points_to_win(3)
            .with_adv_necro_sel(true)
            .with_necro_pick_pending([true, false])
            .with_necros_used([0b00_0101, 0b00_1000]);
        assert!(s_pend.has_basic_necros() || s_pend.necros[0] == NECRO_BASIC);
        assert!(!s_pend.has_default_necro_sel());
        assert!(!s_pend.is_canonical_classic());
        let enc7 = Minions::encode_state(&s_pend);
        assert_eq!(enc7.len(), STATE_BYTES_V7);
        assert_eq!(Minions::decode_state(&enc7).unwrap(), s_pend);
        assert_eq!(s_pend.rotated().necros_used, [0b00_1000, 0b00_0101]);
        assert_eq!(s_pend.rotated().necro_pick_pending, [false, true]);
        assert_eq!(s_pend.rotated().rotated(), s_pend);

        // Distinct necros_used / adv_necro_sel / pending must differ in key(), pos_key(), same_position().
        let s_basic_off = MinionsState::with_bid(2).with_points_to_win(3);
        let s_basic_on = s_basic_off.clone().with_adv_necro_sel(true);
        assert_ne!(s_basic_off.key(), s_basic_on.key());
        assert_ne!(s_basic_off.pos_key(), s_basic_on.pos_key());
        assert!(!s_basic_off.same_position(&s_basic_on));
        assert_eq!(Minions::encode_state(&s_basic_on).len(), STATE_BYTES_V7);

        let s_u1 = s_pend.clone().with_necros_used([0b00_0111, 0b00_1000]);
        assert_ne!(s_pend.key(), s_u1.key());
        assert_ne!(s_pend.pos_key(), s_u1.pos_key());
        assert!(!s_pend.same_position(&s_u1));

        // 3. Reject invalid v7 wire invariants: reserved flag, high used bit, pending+non-basic, pending+0x3F, missing active bit.
        let mut bad_flag = enc7.clone();
        bad_flag[STATE_BYTES_V6 + 2] |= 0x80;
        assert!(Minions::decode_state(&bad_flag).is_err());

        let mut bad_used_hi = enc7.clone();
        bad_used_hi[STATE_BYTES_V6] |= 0x40;
        assert!(Minions::decode_state(&bad_used_hi).is_err());

        let mut bad_unwrap = enc7.clone();
        bad_unwrap[STATE_BYTES_V6] = ALL_ADV_NECROS_MASK;
        assert!(Minions::decode_state(&bad_unwrap).is_err());

        let mut bad_non_basic = MinionsState::with_bid(2)
            .with_necros([NECRO_ARCANE, NECRO_BASIC])
            .with_adv_necro_sel(true)
            .encode_state_v7();
        bad_non_basic[STATE_BYTES_V6 + 2] |= FLAG_NECRO_PENDING_0;
        assert!(Minions::decode_state(&bad_non_basic).is_err());

        let mut bad_missing_active = MinionsState::with_bid(2)
            .with_necros([NECRO_ARCANE, NECRO_BASIC])
            .with_adv_necro_sel(true)
            .encode_state_v7();
        bad_missing_active[STATE_BYTES_V6] = 0; // slot 0 missing while NECRO_ARCANE is active
        assert!(Minions::decode_state(&bad_missing_active).is_err());

        // Legacy v6 decode auto-populates necros_used from active advanced necros.
        let v6_only = MinionsState::with_bid(1)
            .with_necros([NECRO_DEADLY, NECRO_MOUNTED])
            .encode_state_v6();
        let dec_v6 = Minions::decode_state(&v6_only).unwrap();
        assert_eq!(dec_v6.necros_used, [1 << 2, 1 << 5]);
        assert!(!dec_v6.adv_necro_sel);
        assert_eq!(dec_v6.necro_pick_pending, [false, false]);

        // 4. is_legal guard blocks fast-path arms (Cycle, Resign, Exile, AttackSplit) + EndPhase when pending!
        let mut s_guard = MinionsState::with_bid(0)
            .with_points_to_win(2)
            .with_adv_necro_sel(true)
            .with_necro_pick_pending([true, true])
            .with_necros_used([0b00_0001, 0]);
        s_guard.post_reset_same_turn = false;
        let mut zs = s_guard
            .cells
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| (c == encode_cell(0, Unit::ZOMBIE)).then_some(i as u8));
        let z0 = zs.next().unwrap();
        let z1 = zs.next().unwrap();
        assert!(!Minions::is_legal(&s_guard, &MinionsMove::Resign));
        assert!(!Minions::is_legal(&s_guard, &MinionsMove::Exile { at: z0 }));
        assert!(!Minions::is_legal(&s_guard, &MinionsMove::cycle(&[z0, z1])));
        assert!(!Minions::is_legal(
            &s_guard,
            &MinionsMove::AttackSplit {
                from: z0,
                to: NECRO_START[1],
                dmg: 1,
            }
        ));
        assert!(!Minions::is_legal(&s_guard, &MinionsMove::EndPhase));
        assert!(!Minions::is_legal(&s_guard, &MinionsMove::PickNecro(0))); // already used
        assert!(!Minions::is_legal(
            &s_guard,
            &MinionsMove::PickNecro(N_ADV_NECROS as u8)
        )); // spell-only slot illegal when !spells_enabled
        assert!(Minions::is_legal(&s_guard, &MinionsMove::PickNecro(1)));
        assert_eq!(Minions::legal_moves(&s_guard).len(), 5);

        // After PickNecro(1) (Zombie), PickNecro is illegal and +1 Zombie is granted immediately.
        let after_pick = Minions::apply(&s_guard, &MinionsMove::PickNecro(1));
        assert!(!after_pick.necro_pick_pending[0]);
        assert!(after_pick.necro_pick_pending[1]);
        assert_eq!(after_pick.necros[0], NECRO_ZOMBIE);
        assert_eq!(after_pick.necros_used[0], 0b00_0011);
        assert_eq!(after_pick.reinforcements[0][0], START_REINFORCEMENTS[0] + 1);
        assert!(!Minions::is_legal(&after_pick, &MinionsMove::PickNecro(2)));
        assert!(Minions::is_legal(&after_pick, &MinionsMove::EndPhase));

        // End opener's spawn-locked turn -> opponent is still pending, so opponent gets +0 extra zombie until picking!
        let opp_turn = Minions::apply(&after_pick, &MinionsMove::EndPhase);
        assert_eq!(opp_turn.side, 1);
        assert!(opp_turn.necro_pick_pending[1]);
        assert_eq!(opp_turn.reinforcements[1][0], START_REINFORCEMENTS[0]);
        let opp_picked = Minions::apply(&opp_turn, &MinionsMove::PickNecro(1));
        assert_eq!(opp_picked.necros[1], NECRO_ZOMBIE);
        assert_eq!(opp_picked.reinforcements[1][0], START_REINFORCEMENTS[0] + 1);
        assert!(!opp_picked.necro_pick_pending[1]);

        // 5. Canonical wrap-around 0x3F -> 0x00 on reset_board (and Resign path).
        let mut s_wrap = MinionsState::with_bid(0)
            .with_points_to_win(3)
            .with_adv_necro_sel(true)
            .with_necros([NECRO_MOUNTED, NECRO_ARCANE])
            .with_necros_used([0b01_1111, 0b11_1110]); // adding mounted (bit 5) => 0x3F; arcane (bit 0) => 0x3F
        assert_eq!(s_wrap.necros_used, [ALL_ADV_NECROS_MASK, ALL_ADV_NECROS_MASK]);
        let after_resign = Minions::apply(&s_wrap, &MinionsMove::Resign);
        assert_eq!(after_resign.scores, [0, 1]);
        assert_eq!(after_resign.necros, [NECRO_BASIC; 2]);
        assert_eq!(after_resign.necro_pick_pending, [true, true]);
        assert_eq!(after_resign.necros_used, [0, 0]);
        assert_eq!(Minions::legal_moves(&after_resign).len(), N_ADV_NECROS);
        let picked_after_wrap = Minions::apply(&after_resign, &MinionsMove::PickNecro(3));
        assert_eq!(picked_after_wrap.necros_used[1], 1 << 3);

        // 6. When adv_necro_sel == false, reset_board preserves existing persist-necros behavior.
        s_wrap.adv_necro_sel = false;
        let classic_resign = Minions::apply(&s_wrap, &MinionsMove::Resign);
        assert_eq!(classic_resign.necros, [NECRO_MOUNTED, NECRO_ARCANE]);
        assert_eq!(classic_resign.necro_pick_pending, [false, false]);
    }
}

#[cfg(test)]
mod spell_wave1_tests {
    use std::hint::black_box;
    use std::mem::size_of;
    use std::time::Instant;

    use playground_core::Game;

    use crate::bitboard::{bit, cells, dilate, has, Bb};
    use crate::game::{
        cell_side, cell_unit, encode_cell, net_worth, Minions, MinionsMove, MinionsState, ATTACKED,
        EXHAUSTED, MAX_CYCLE, MOVED, PHASE_ATTACK, PHASE_SPAWN, REACH_BALL,
        SPELL_WIRE_VERSION_V1, SPELL_WIRE_VERSION_V2, STATE_BYTES_V5, STATE_BYTES_V7,
    };
    use crate::map::{dist, idx, rot, DEFAULT_GRAVEYARD_BB, NEIGHBORS, NO_CELL, NUM_CELLS};
    use crate::spells::{
        multiset_total, ObservableSpellView, OfferPool, SpawnGrant, SpellId, UnitDur,
        FULL_46_SPELL_MASK, NUM_SPELLS, WAVE1_SPELLS, WAVE1_SPELL_MASK, WAVE2_SPELL_MASK,
        WAVE3_SPELL_MASK, WAVE4_SPELL_MASK, WAVE5_SPELL_MASK, WAVE6_SPELL_MASK,
        WILD_CARD_MODE_DAMAGE, WILD_CARD_MODE_UNSUMMON,
    };
    use crate::units::{
        Attack, TerrainKind, Unit, UnitDef, UnitStats, UnitTable, ADV_NECROS_FULL,
        ALL_ADV_NECROS_WAVE1_MASK, ALL_ADV_NECROS_WAVE3_MASK, BUYABLE, CATALOG_SPELLS_WAVE3,
        CAT_GARGOYLE, CAT_SORCERER, CLASSIC_GHOST, CLASSIC_SERPENT, CLASSIC_SKELETON,
        CLASSIC_WARG, MAX_ROSTER_SLOTS, NECRO_ARCANE, NECRO_BASIC, NECRO_MANA, NECRO_TERRAIN,
        NUM_UNITS,
    };
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn play(state: &MinionsState, mvs: &[MinionsMove]) -> MinionsState {
        let mut s = state.clone();
        for mv in mvs {
            assert!(
                Minions::is_legal(&s, mv),
                "illegal move {mv} in\n{}",
                s.render()
            );
            s = Minions::apply(&s, mv);
        }
        s
    }

    fn spell_sandbox() -> MinionsState {
        let mut slots = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        slots[0] = CLASSIC_SKELETON;
        slots[1] = CLASSIC_SERPENT;
        slots[2] = CLASSIC_WARG;
        slots[3] = CLASSIC_GHOST.with_ward(true);
        slots[4] = CAT_SORCERER;
        slots[5] = CAT_GARGOYLE.with_ward(true);
        let roster = UnitTable::intern(&slots);
        let avail = roster.all_buyable_mask();
        let mut s = MinionsState::with_bid(0)
            .with_roster(roster, [avail, avail])
            .with_spells_empty_hands(WAVE1_SPELL_MASK, false, 0xA11CE_CAFE);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.turn = 2;
        s.spawn_locked = false;
        s.phase = PHASE_ATTACK;
        s.side = 0;
        s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(6, 6) as usize] = encode_cell(1, Unit::NECROMANCER);
        s
    }

    fn give_cards(s: &mut MinionsState, side: u8, cards: &[SpellId]) {
        let sp = s.spells.as_deref_mut().unwrap();
        let c = sp.cold_mut();
        for &card in cards {
            c.hands[side as usize][card.index()] += 1;
        }
    }

    #[test]
    fn wave1_all_12_spells_targeting_expiration_and_rules() {
        let mut s = spell_sandbox();
        let my_m = idx(2, 2); // Skeleton (5/2, flying, pers)
        let my_w = idx(2, 3); // Warg (1/1, spd 3, non-pers)
        let en_f = idx(4, 4); // Enemy Skeleton (5/2, flying)
        let en_g = idx(4, 3); // Enemy Serpent (3/1, spd 2, non-flying)
        let en_s = idx(3, 4); // Enemy Sorcerer (**, def 3, spd 2, pers)
        let en_water = idx(5, 4); // Enemy Skeleton on water
        s.water = bit(en_water);
        s.cells[my_m as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[my_w as usize] = encode_cell(0, Unit::WARG);
        s.cells[en_f as usize] = encode_cell(1, Unit::SKELETON);
        s.cells[en_g as usize] = encode_cell(1, Unit::SERPENT);
        s.cells[en_s as usize] = encode_cell(1, Unit::slot(4)); // Sorcerer
        s.cells[en_water as usize] = encode_cell(1, Unit::SKELETON);

        // Give side 0 all 12 Wave-1 spells (+ extra Shield/Weaken/Nerf/Protection).
        give_cards(&mut s, 0, &WAVE1_SPELLS);
        give_cards(&mut s, 0, &[SpellId::Shield, SpellId::Protection, SpellId::Nerf]);

        // Minion-only targeting: Necromancers rejected for all Cat 4a spells!
        assert!(!Minions::is_legal(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Shield,
                target: idx(0, 0),
            }
        ));
        assert!(!Minions::is_legal(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Weaken,
                target: idx(6, 6),
            }
        ));

        // WingClip forbids targets on water, allows non-flying enemy minions (Cantrip cycling!).
        assert!(!Minions::is_legal(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::WingClip,
                target: en_water,
            }
        ));
        assert!(Minions::is_legal(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::WingClip,
                target: en_g,
            }
        ));
        assert!(Minions::is_legal(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::WingClip,
                target: en_f,
            }
        ));

        // Protection then Shield on my_m (base def 2): (2 + 3) * 2 = 10, ward = 1.
        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Protection,
                target: my_m,
            },
        );
        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Shield,
                target: my_m,
            },
        );
        assert_eq!(s.effective_stats_at(my_m).defense, 10);
        assert_eq!(s.effective_stats_at(my_m).ward, 1);

        // Shield then Protection on my_w (base def 1): 1 * 2 + 3 = 5, plus Persistent.
        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Shield,
                target: my_w,
            },
        );
        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Protection,
                target: my_w,
            },
        );
        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Persistent,
                target: my_w,
            },
        );
        assert_eq!(s.effective_stats_at(my_w).defense, 5);
        assert!(s.effective_stats_at(my_w).persistent);

        // Enemy debuffs: Nerf + Weaken on en_g (atk 3 -> 1 -> 0); Ray + Lumbering + Shackle + WingClip on en_f;
        // FreezeRay on symbolic en_s (`**` -> Damage(0)); Drain + ManaWell.
        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Nerf,
                target: en_g,
            },
        );
        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Weaken,
                target: en_g,
            },
        );
        assert_eq!(s.effective_stats_at(en_g).attack, Attack::Damage(0));

        // Nerf on 0-atk en_g raises attack back to 1!
        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Nerf,
                target: en_g,
            },
        );
        assert_eq!(s.effective_stats_at(en_g).attack, Attack::Damage(1));

        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::RayOfEnfeeblement,
                target: en_f,
            },
        );
        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Lumbering,
                target: en_f,
            },
        );
        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Shackle,
                target: en_f,
            },
        );
        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::WingClip,
                target: en_f,
            },
        );
        let eff_f = s.effective_stats_at(en_f);
        assert_eq!(eff_f.attack, Attack::Damage(1));
        assert!(eff_f.lumbering);
        assert_eq!(eff_f.speed, 1);
        assert_eq!(eff_f.range, 1);
        assert!(!eff_f.flying);

        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::ManaWell,
                target: NO_CELL,
            },
        );
        assert!(s.spells.as_deref().unwrap().inf_mana);
        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::FreezeRay,
                target: en_s,
            },
        );
        assert_eq!(s.effective_stats_at(en_s).attack, Attack::Damage(0));
        s = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Drain,
                target: NO_CELL,
            },
        );
        assert_eq!(s.spells.as_deref().unwrap().mana_drains[1], 1);

        // End side 0's turn -> side 1's turn: side 0's buffs & debuffs STILL active, side 1 drained to -1!
        s = Minions::apply(&s, &MinionsMove::EndPhase); // -> PHASE_SPAWN
        s = Minions::apply(&s, &MinionsMove::EndPhase); // -> side 1
        assert_eq!(s.side, 1);
        assert_eq!(s.spells.as_deref().unwrap().mana, -1);
        assert_eq!(s.effective_stats_at(my_m).defense, 10);
        assert_eq!(s.effective_stats_at(en_s).attack, Attack::Damage(0));
        // Frozen Sorcerer cannot attack!
        assert_eq!(s.remaining_attack_capacity(en_s, Unit::slot(4)), 0);
        assert!(s.attack_targets(en_s).is_empty());

        // End side 1's turn -> side 0's turn: side 0's durations EXPIRE!
        s = Minions::apply(&s, &MinionsMove::EndPhase);
        s = Minions::apply(&s, &MinionsMove::EndPhase);
        assert_eq!(s.side, 0);
        assert_eq!(s.effective_stats_at(my_m).defense, 2);
        assert_eq!(s.effective_stats_at(en_s).attack, Attack::Unsummon(2));
        assert!(!s.spells.as_deref().unwrap().has_any_dur);
    }

    #[test]
    fn ward_surcharge_cantrip_under_inf_mana_and_drain_debt() {
        let mut s = spell_sandbox();
        let en_garg = idx(4, 4); // Gargoyle with base ward=1
        s.cells[en_garg as usize] = encode_cell(1, Unit::slot(5));
        assert_eq!(s.effective_stats_at(en_garg).ward, 1);

        // Stacking Shield on enemy Gargoyle raises ward to 2 (so Ray costs 0 + 2 = 2 mana!).
        {
            let base = s.stats_for(1, Unit::slot(5));
            let sp = s.spells.as_deref_mut().unwrap();
            sp.unit_durs[en_garg as usize].apply_spell(&base, SpellId::Shield);
            sp.has_any_dur = true;
        }
        assert_eq!(s.effective_stats_at(en_garg).ward, 2);

        // With 1 card in hand (RayOfEnfeeblement, cost 0, ward 2 => mana_after = -2 < -rem_cards(0)): ILLEGAL!
        give_cards(&mut s, 0, &[SpellId::RayOfEnfeeblement]);
        assert!(!Minions::is_legal(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::RayOfEnfeeblement,
                target: en_garg,
            }
        ));
        // Add 2 more cards so rem_cards = 2: now mana_after = -2 >= -2: LEGAL!
        give_cards(&mut s, 0, &[SpellId::Shield, SpellId::Weaken]);
        assert!(Minions::is_legal(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::RayOfEnfeeblement,
                target: en_garg,
            }
        ));

        // Cantrip +1 applies BEFORE ward charge, AND applies even under inf_mana + drain debt!
        let mut s2 = spell_sandbox().with_necros([NECRO_MANA, NECRO_BASIC]);
        s2.cells[en_garg as usize] = encode_cell(1, Unit::slot(5));
        s2.spells.as_deref_mut().unwrap().mana = -2; // drained twice!
        give_cards(&mut s2, 0, &[SpellId::Weaken, SpellId::Drain, SpellId::ManaWell]);
        // ManaWell sets inf_mana without clearing negative mana!
        s2 = Minions::apply(
            &s2,
            &MinionsMove::CastSpell {
                spell: SpellId::ManaWell,
                target: NO_CELL,
            },
        );
        assert_eq!(s2.spells.as_deref().unwrap().mana, -2);
        // Casting Weaken (Cantrip) under NECRO_MANA + ManaWell pays 0 cost and STILL grants +1 mana -> -1!
        s2 = Minions::apply(
            &s2,
            &MinionsMove::CastSpell {
                spell: SpellId::Weaken,
                target: en_garg,
            },
        );
        assert_eq!(s2.spells.as_deref().unwrap().mana, -1);
        // Casting Drain (Cantrip) brings mana from -1 -> 0!
        s2 = Minions::apply(
            &s2,
            &MinionsMove::CastSpell {
                spell: SpellId::Drain,
                target: NO_CELL,
            },
        );
        assert_eq!(s2.spells.as_deref().unwrap().mana, 0);
    }

    #[test]
    fn random_eot_debt_settlement_offer_pick_tempo_and_necro_mana_wrap() {
        // 1. Start tempo (`W43`): Turn 0 Yellow and Turn 1 Blue start with empty hands + 1-of-2 playable offer.
        let s0 = MinionsState::with_bid(0).with_spells_wave1(0x1357_2468);
        {
            let sp = s0.spells.as_deref().unwrap();
            assert!(sp.cold.check_conservation());
            assert_eq!(sp.cold.hand_size(0), 0);
            assert_eq!(sp.cold.hand_size(1), 0);
            assert!(sp.cold.offered.is_some());
        }
        // Finish Turn 0 (spawn_locked = true): pick offer if distinct (phase stays PHASE_ATTACK!), then EndPhase -> Turn 1 Blue.
        let mut s1 = s0.clone();
        if let Some(pool) = s1.spells.as_deref().unwrap().cold.offered {
            if pool.has_distinct() {
                assert!(!Minions::is_legal(&s1, &MinionsMove::EndPhase));
                s1 = Minions::apply(&s1, &MinionsMove::PickSpell { idx: 0 });
                assert_eq!(s1.phase, PHASE_ATTACK);
            }
        }
        s1 = Minions::apply(&s1, &MinionsMove::EndPhase);
        assert_eq!(s1.side, 1);
        assert_eq!(s1.turn, 1);
        {
            let sp1 = s1.spells.as_deref().unwrap();
            assert!(sp1.cold.check_conservation());
            assert_eq!(sp1.cold.hand_size(0), 1); // picked Turn-0 offer
            assert_eq!(sp1.cold.hand_size(1), 0); // Blue starts Turn 1 with empty hand + offer
            assert!(sp1.cold.offered.is_some());
        }

        // 2. Under W43, PickSpell does NOT settle debt or change phase: picked card enters hand
        //    immediately, can be voluntarily discarded to pay mana debt, or discarded at EOT.
        let mut sd = spell_sandbox();
        sd.phase = PHASE_SPAWN;
        {
            let sp = sd.spells.as_deref_mut().unwrap();
            sp.mana = -2;
            let c = sp.cold_mut();
            c.offer_mode = true;
            c.hands[0][SpellId::Weaken.index()] = 1; // only 1 cantrip in hand, debt is 2!
            c.offered = Some(OfferPool::from_pair(SpellId::Shield, SpellId::FreezeRay));
        }
        // Voluntary DiscardSpell rejects cantrip Weaken!
        assert!(!Minions::is_legal(
            &sd,
            &MinionsMove::DiscardSpell {
                spell: SpellId::Weaken,
            }
        ));
        let after_pick = Minions::apply(&sd, &MinionsMove::PickSpell { idx: 1 }); // keep FreezeRay, pass Shield
        {
            let sp = after_pick.spells.as_deref().unwrap();
            assert_eq!(after_pick.phase, PHASE_SPAWN, "PickSpell preserves phase");
            assert_eq!(sp.mana, -2, "PickSpell must NOT settle debt prematurely");
            assert_eq!(sp.cold.hands[0][SpellId::Weaken.index()], 1);
            assert_eq!(sp.cold.hands[0][SpellId::FreezeRay.index()], 1);
            assert_eq!(sp.cold.passed[0][SpellId::Shield.index()], 1);
            assert_eq!(sp.cold.pub_passed_cnt[0], 1);
        }
        // EndPhase settles mana debt -2 over BOTH hand cards (Weaken + FreezeRay -> both discarded).
        let after_end = Minions::apply(&after_pick, &MinionsMove::EndPhase);
        {
            let sp = after_end.spells.as_deref().unwrap();
            assert_eq!(sp.cold.hands[0][SpellId::Weaken.index()], 0);
            assert_eq!(sp.cold.hands[0][SpellId::FreezeRay.index()], 0);
            assert_eq!(sp.cold.pub_spent[SpellId::Weaken.index()], 1);
            assert_eq!(sp.cold.pub_spent[SpellId::FreezeRay.index()], 1);
        }

        // 3. `a == b` auto-collapse on direct EndPhase still increments hands, passed, pub_passed_cnt!
        let mut s_dup = spell_sandbox();
        s_dup.phase = PHASE_SPAWN;
        {
            let c = s_dup.spells.as_deref_mut().unwrap().cold_mut();
            c.offer_mode = true;
            c.offered = Some(OfferPool::from_pair(SpellId::Shield, SpellId::Shield));
        }
        assert!(Minions::is_legal(&s_dup, &MinionsMove::EndPhase));
        let after_dup = Minions::apply(&s_dup, &MinionsMove::EndPhase);
        {
            let c = &after_dup.spells.as_deref().unwrap().cold;
            assert_eq!(c.hands[0][SpellId::Shield.index()], 1);
            assert_eq!(c.passed[0][SpellId::Shield.index()], 1);
            assert_eq!(c.pub_passed_cnt[0], 1);
        }

        // 4. Wave-1 adv_necro_sel uses 7-bit 0x7F mask and allows PickNecro(6) = NECRO_MANA!
        let mut s_nm = MinionsState::with_bid(0)
            .with_points_to_win(3)
            .with_adv_necro_sel(true)
            .with_spells_wave1(99)
            .with_necros([NECRO_MANA, NECRO_ARCANE])
            .with_necros_used([0b011_1111, 0b111_1110]); // + mana(6) => 0x7F; + arcane(0) => 0x7F
        assert_eq!(s_nm.necros_used, [ALL_ADV_NECROS_WAVE1_MASK; 2]);
        let after_resign = Minions::apply(&s_nm, &MinionsMove::Resign);
        assert_eq!(after_resign.necros_used, [0, 0]);
        assert!(after_resign.necro_pick_pending[1]);
        let pick_moves = Minions::legal_moves(&after_resign);
        assert_eq!(pick_moves.len(), 7);
        assert!(pick_moves.contains(&MinionsMove::PickNecro(6)));
        let picked = Minions::apply(&after_resign, &MinionsMove::PickNecro(6));
        assert_eq!(picked.necros[1], NECRO_MANA);
        assert!(picked.side_has_inf_mana(1));
        // Wrap test: non-spell still has 6 choices.
        s_nm.spells_enabled = false;
        s_nm.spells = None;
        assert_eq!(s_nm.adv_necro_count(), 6);
    }

    #[test]
    fn dmg_hi_over_31_rotated_zero_leak_hash_and_v8_wire_roundtrip() {
        let mut s = spell_sandbox();
        let att1 = idx(3, 2);
        let att2 = idx(3, 4);
        let target = idx(3, 3);
        s.cells[att1 as usize] = encode_cell(0, Unit::SKELETON); // 5 dmg
        s.cells[att2 as usize] = encode_cell(0, Unit::SKELETON); // 5 dmg
        s.cells[target as usize] = encode_cell(1, Unit::slot(5)); // Gargoyle def 7
        // Stack 3 Shields on Gargoyle: def = 7 << 3 = 56 (> 31!).
        let base_g = s.stats_for(1, Unit::slot(5));
        {
            let sp = s.spells.as_deref_mut().unwrap();
            for _ in 0..3 {
                sp.unit_durs[target as usize].apply_spell(&base_g, SpellId::Shield);
            }
            sp.has_any_dur = true;
            sp.dmg_hi[target as usize] = 48; // already took 48 dmg (> 31!)
            sp.mana = -1;
            sp.mana_drains = [1, 2];
            let c = sp.cold_mut();
            c.hands[0][SpellId::Shield.index()] = 2;
            c.hands[1][SpellId::FreezeRay.index()] = 1;
            c.passed[0][SpellId::Weaken.index()] = 1;
            c.passed[1][SpellId::Drain.index()] = 1;
            c.pub_passed_cnt = [1, 1];
            c.offered = Some(OfferPool::from_pair(SpellId::Protection, SpellId::Shackle));
        }
        assert_eq!(s.effective_stats_at(target).defense, 56);
        assert_eq!(s.damage_on(target), 48);

        // First Skeleton hits for 5 -> 53 < 56 (survives with dmg_hi = 53!).
        let s1 = Minions::apply(
            &s,
            &MinionsMove::Attack {
                from: att1,
                to: target,
            },
        );
        assert!(s1.piece_at(target).is_some());
        assert_eq!(s1.damage_on(target), 53);

        // Second Skeleton hits for 5 -> 58 >= 56 (kills Gargoyle and clears unit_durs/dmg_hi!).
        let s2 = Minions::apply(
            &s1,
            &MinionsMove::Attack {
                from: att2,
                to: target,
            },
        );
        assert!(s2.piece_at(target).is_none());
        assert_eq!(s2.damage_on(target), 0);
        assert_eq!(
            s2.spells.as_deref().unwrap().unit_durs[target as usize],
            UnitDur::EMPTY
        );

        // `rotated()` involution & exact field swapping/rotation!
        let r1 = s1.rotated();
        assert_eq!(r1.damage_on(rot(target as usize) as u8), 53);
        {
            let sp_orig = s1.spells.as_deref().unwrap();
            let sp_rot = r1.spells.as_deref().unwrap();
            assert_eq!(sp_rot.cold.hands[0], sp_orig.cold.hands[1]);
            assert_eq!(sp_rot.cold.hands[1], sp_orig.cold.hands[0]);
            assert_eq!(sp_rot.cold.passed[0], sp_orig.cold.passed[1]);
            assert_eq!(sp_rot.cold.pub_passed_cnt, [sp_orig.cold.pub_passed_cnt[1], sp_orig.cold.pub_passed_cnt[0]]);
            assert_eq!(sp_rot.mana_drains, [sp_orig.mana_drains[1], sp_orig.mana_drains[0]]);
            assert_eq!(
                sp_rot.unit_durs[rot(target as usize)],
                sp_orig.unit_durs[target as usize]
            );
        }
        assert_eq!(r1.rotated(), s1);

        // Split hashing (`W4`): mutating hidden opponent fields does NOT change `obs_hash` or `pos_key`,
        // DOES change full `key()`, and `spawn_phase_key` skips `dmg_hi`!
        let mut s_hidden = s1.clone();
        {
            let c = s_hidden.spells.as_deref_mut().unwrap().cold_mut();
            c.hands[1][SpellId::FreezeRay.index()] = 0;
            c.hands[1][SpellId::Nerf.index()] = 1; // same opp_hand_size!
            c.passed[1][SpellId::Drain.index()] = 0;
            c.passed[1][SpellId::Weaken.index()] = 1; // same pub_passed_cnt[1]!
            c.deck_seed ^= 0x5555_AAAA;
        }
        assert_eq!(s1.observable_spell_view(), s_hidden.observable_spell_view());
        assert_eq!(s1.obs_hash(), s_hidden.obs_hash());
        assert_eq!(s1.pos_key(), s_hidden.pos_key());
        assert_ne!(s1.key(), s_hidden.key());

        let mut s_dmg2 = s1.clone();
        s_dmg2.spells.as_deref_mut().unwrap().dmg_hi[target as usize] = 55;
        assert_eq!(s1.spawn_phase_key(), s_dmg2.spawn_phase_key());
        assert_ne!(s1.key(), s_dmg2.key());

        // V8 wire roundtrip + move encode/decode roundtrip!
        let wire = Minions::encode_state(&s1);
        let decoded = Minions::decode_state(&wire).expect("valid v8 state");
        assert_eq!(decoded, s1);
        assert_eq!(decoded.key(), s1.key());

        for mv in [
            MinionsMove::CastSpell {
                spell: SpellId::Shield,
                target,
            },
            MinionsMove::CastSpell {
                spell: SpellId::ManaWell,
                target: NO_CELL,
            },
            MinionsMove::DiscardSpell {
                spell: SpellId::FreezeRay,
            },
            MinionsMove::PickSpell { idx: 0 },
            MinionsMove::PickSpell { idx: 1 },
            MinionsMove::PickNecro(6),
        ] {
            let b = Minions::encode_move(&mv);
            assert_eq!(Minions::decode_move(&b).unwrap(), mv);
            assert_eq!(mv.rotated().rotated(), mv);
        }

        // B2: `with_necros([NECRO_MANA, ...]).with_spells_wave1(...)` builder order must
        // re-sync `necros_used` bit `1 << 6` and survive V8 encode/decode round-trip!
        let s_builder = MinionsState::with_bid(0)
            .with_necros([NECRO_MANA, NECRO_BASIC])
            .with_spells_wave1(0xB2B2);
        assert_eq!(s_builder.necros_used[0] & (1 << 6), 1 << 6);
        let wire_b2 = Minions::encode_state(&s_builder);
        assert_eq!(Minions::decode_state(&wire_b2).unwrap(), s_builder);

        let s_builder_empty = MinionsState::with_bid(0)
            .with_necros([NECRO_BASIC, NECRO_MANA])
            .with_spells_empty_hands(WAVE1_SPELL_MASK, true, 0xB2B3);
        assert_eq!(s_builder_empty.necros_used[1] & (1 << 6), 1 << 6);
        let wire_b2e = Minions::encode_state(&s_builder_empty);
        assert_eq!(Minions::decode_state(&wire_b2e).unwrap(), s_builder_empty);
    }

    #[test]
    fn wave2_cat3_rules_grants_banners_and_wire() {
        // Zero enum bloat for CastSpell2.
        assert_eq!(size_of::<MinionsMove>(), 18);

        let mut s = MinionsState::with_bid(0).with_spells_empty_hands(WAVE2_SPELL_MASK, false, 0x2026);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.spawn_locked = false;
        s.water = bit(idx(4, 3));
        s.reinforcements[0][Unit::SKELETON.reinforcement_slot().unwrap()] = 4;

        let my_necro = idx(0, 0);
        let my_skel = idx(2, 2);
        let my_ghost = idx(3, 3); // flying
        let en_necro = idx(6, 6);
        s.cells[my_necro as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[my_skel as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[my_ghost as usize] = encode_cell(0, Unit::GHOST);
        s.cells[en_necro as usize] = encode_cell(1, Unit::NECROMANCER);
        {
            let sp = s.spells.as_deref_mut().unwrap();
            let h = &mut sp.cold_mut().hands[0];
            h[SpellId::Reposition.index()] = 4;
            h[SpellId::Portal.index()] = 2;
            h[SpellId::Retreat.index()] = 2;
            h[SpellId::Spawn.index()] = 2;
            h[SpellId::LesserSpawn.index()] = 3;
            h[SpellId::Farspawn.index()] = 3;
            h[SpellId::RaiseZombie.index()] = 3;
            h[SpellId::Shield.index()] = 2;
        }

        // CastSpell2 wire roundtrip & rotation involution.
        let mv2 = MinionsMove::CastSpell2 {
            spell: SpellId::Reposition,
            target: my_skel,
            target2: idx(3, 2),
        };
        let enc2 = Minions::encode_move(&mv2);
        assert_eq!(enc2[0], 13);
        assert_eq!(Minions::decode_move(&enc2).unwrap(), mv2);
        assert_eq!(mv2.rotated().rotated(), mv2);

        // Farspawn allows Necromancer; Spawn & LesserSpawn reject Necromancer.
        assert!(Minions::is_legal(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Farspawn,
                target: my_necro,
            }
        ));
        assert!(!Minions::is_legal(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Spawn,
                target: my_necro,
            }
        ));
        assert!(!Minions::is_legal(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::LesserSpawn,
                target: my_necro,
            }
        ));

        // 3-banner cap on my_skel: 2 LesserSpawn + 1 Farspawn allowed, 4th rejected.
        let k_before = s.key();
        let o_before = s.obs_hash();
        let mut s1 = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::LesserSpawn,
                target: my_skel,
            },
        );
        assert_ne!(s1.key(), k_before);
        assert_ne!(s1.obs_hash(), o_before);
        assert!(!s1.spells.as_deref().unwrap().has_any_dur);
        s1 = Minions::apply(
            &s1,
            &MinionsMove::CastSpell {
                spell: SpellId::Farspawn,
                target: my_skel,
            },
        );
        s1 = Minions::apply(
            &s1,
            &MinionsMove::CastSpell {
                spell: SpellId::LesserSpawn,
                target: my_skel,
            },
        );
        assert_eq!(s1.banner_count_at(my_skel as usize), 3);
        assert!(!Minions::is_legal(
            &s1,
            &MinionsMove::CastSpell {
                spell: SpellId::Farspawn,
                target: my_skel,
            }
        ));
        // SpellId::Spawn is NOT a banner, so it is legal even at 3 banners!
        assert!(Minions::is_legal(
            &s1,
            &MinionsMove::CastSpell {
                spell: SpellId::Spawn,
                target: my_skel,
            }
        ));

        // Dist-2 RaiseZombie consumes the oldest Farspawn grant on my_skel, freeing a banner slot!
        let rz_dist2 = idx(2, 4);
        assert_eq!(dist(my_skel, rz_dist2), 2);
        assert!(Minions::is_legal(
            &s1,
            &MinionsMove::CastSpell2 {
                spell: SpellId::RaiseZombie,
                target: my_skel,
                target2: rz_dist2,
            }
        ));
        let s2 = Minions::apply(
            &s1,
            &MinionsMove::CastSpell2 {
                spell: SpellId::RaiseZombie,
                target: my_skel,
                target2: rz_dist2,
            },
        );
        assert_eq!(s2.piece_at(rz_dist2), Some((0, Unit::ZOMBIE)));
        assert_ne!(s2.pstate[rz_dist2 as usize] & EXHAUSTED, 0);
        assert_eq!(s2.pstate[my_skel as usize] & EXHAUSTED, 0);
        assert_eq!(s2.banner_count_at(my_skel as usize), 2);

        // Portal accepts both orders in is_legal, emits canonical target < target2 in legal_moves,
        // checks mutual water passability, and exhausts both minions while relocating grants.
        let mut sp_w = s.clone();
        sp_w.cells[my_skel as usize] = encode_cell(0, Unit::WARG); // non-flying warg on land
        sp_w.cells[idx(4, 3) as usize] = encode_cell(0, Unit::GHOST); // flying ghost on water
        sp_w.cells[my_ghost as usize] = 0;
        assert!(
            !Minions::is_legal(
                &sp_w,
                &MinionsMove::CastSpell2 {
                    spell: SpellId::Portal,
                    target: my_skel,
                    target2: idx(4, 3),
                }
            ),
            "non-flying warg cannot enter water via Portal"
        );
        assert!(Minions::is_legal(
            &s2,
            &MinionsMove::CastSpell2 {
                spell: SpellId::Portal,
                target: my_ghost,
                target2: my_skel,
            }
        ));
        let lm = Minions::legal_moves(&s2);
        assert!(lm.contains(&MinionsMove::CastSpell2 {
            spell: SpellId::Portal,
            target: my_skel.min(my_ghost),
            target2: my_skel.max(my_ghost),
        }));
        assert!(!lm.contains(&MinionsMove::CastSpell2 {
            spell: SpellId::Portal,
            target: my_skel.max(my_ghost),
            target2: my_skel.min(my_ghost),
        }));
        let s3 = Minions::apply(
            &s2,
            &MinionsMove::CastSpell2 {
                spell: SpellId::Portal,
                target: my_ghost,
                target2: my_skel,
            },
        );
        assert_eq!(s3.piece_at(my_ghost), Some((0, Unit::SKELETON)));
        assert_eq!(s3.piece_at(my_skel), Some((0, Unit::GHOST)));
        assert_ne!(s3.pstate[my_ghost as usize] & EXHAUSTED, 0);
        assert_ne!(s3.pstate[my_skel as usize] & EXHAUSTED, 0);
        assert_eq!(s3.banner_count_at(my_ghost as usize), 2);
        assert_eq!(s3.banner_count_at(my_skel as usize), 0);

        // Reposition preserves ATTACKED so Reposition -> Retreat is legal, and exhausts target.
        let mut sr = s.clone();
        sr.pstate[my_skel as usize] = ATTACKED;
        let mid = idx(3, 2);
        let dst = idx(4, 2);
        sr = Minions::apply(
            &sr,
            &MinionsMove::CastSpell2 {
                spell: SpellId::Reposition,
                target: my_skel,
                target2: mid,
            },
        );
        assert_ne!(sr.pstate[mid as usize] & EXHAUSTED, 0);
        assert_ne!(sr.pstate[mid as usize] & ATTACKED, 0);
        assert!(Minions::is_legal(
            &sr,
            &MinionsMove::CastSpell2 {
                spell: SpellId::Retreat,
                target: mid,
                target2: dst,
            }
        ));
        let sr2 = Minions::apply(
            &sr,
            &MinionsMove::CastSpell2 {
                spell: SpellId::Retreat,
                target: mid,
                target2: dst,
            },
        );
        assert_eq!(sr2.piece_at(dst), Some((0, Unit::SKELETON)));
        assert_eq!(sr2.spells.as_deref().unwrap().mana, 1, "Retreat cantrip +1");

        // Spawn grant consumption: newest grant consumed; SpellId::Spawn prevents consuming grant.
        let mut sg = s.clone();
        sg = Minions::apply(&sg, &MinionsMove::EndPhase); // PHASE_SPAWN
        sg = Minions::apply(
            &sg,
            &MinionsMove::CastSpell {
                spell: SpellId::LesserSpawn,
                target: my_skel,
            },
        );
        sg = Minions::apply(
            &sg,
            &MinionsMove::CastSpell {
                spell: SpellId::Farspawn,
                target: my_skel,
            },
        );
        let adj_cell = idx(3, 2);
        let sg_after_far = Minions::apply(
            &sg,
            &MinionsMove::Spawn {
                unit: Unit::SKELETON,
                at: adj_cell,
            },
        );
        // Farspawn was newest (order 2), so LesserSpawn (order 1, reach 1) remains!
        let rem = sg_after_far.spells.as_deref().unwrap().spawn_grants_slice();
        assert_eq!(rem.len(), 1);
        assert_eq!(rem[0].reach, 1);

        // With SpellId::Spawn on my_skel, spawning adjacent consumes NO grant!
        let sg_sp = Minions::apply(
            &sg,
            &MinionsMove::CastSpell {
                spell: SpellId::Spawn,
                target: my_skel,
            },
        );
        let sg_sp_after = Minions::apply(
            &sg_sp,
            &MinionsMove::Spawn {
                unit: Unit::SKELETON,
                at: adj_cell,
            },
        );
        assert_eq!(sg_sp_after.spells.as_deref().unwrap().n_spawn_grants, 2);

        // end_turn clears turn_spawn_grant and spawn_grants.
        let sg_eot = Minions::apply(&sg_sp_after, &MinionsMove::EndPhase);
        let sp_eot = sg_eot.spells.as_deref().unwrap();
        assert_eq!(sp_eot.turn_spawn_grant, 0);
        assert_eq!(sp_eot.n_spawn_grants, 0);
        assert_eq!(sp_eot.next_grant_order, 0);
    }

    #[test]
    fn wave3_engine_terrain_blockade_necro_and_wire_v2() {
        // MinionsMove stays 18B; tags 14/15 decode any u8 terrain/arg and reject >= 4 in is_legal.
        assert_eq!(size_of::<MinionsMove>(), 18);
        let mv_st = MinionsMove::SpawnTerrain {
            unit: idx(2, 2),
            terrain: TerrainKind::Flood as u8,
            dst: idx(2, 3),
        };
        assert_eq!(Minions::decode_move(&Minions::encode_move(&mv_st)).unwrap(), mv_st);
        assert_eq!(mv_st.rotated().rotated(), mv_st);
        let mv_st_bad = MinionsMove::SpawnTerrain {
            unit: idx(2, 2),
            terrain: 99,
            dst: idx(2, 3),
        };
        assert_eq!(
            Minions::decode_move(&Minions::encode_move(&mv_st_bad)).unwrap(),
            mv_st_bad
        );
        let mv_c3 = MinionsMove::CastSpell3 {
            spell: SpellId::Terraform,
            target: idx(2, 2),
            target2: idx(2, 3),
            arg: TerrainKind::Firestorm as u8,
        };
        assert_eq!(Minions::decode_move(&Minions::encode_move(&mv_c3)).unwrap(), mv_c3);
        assert_eq!(mv_c3.rotated().rotated(), mv_c3);
        let mv_c3_bad = MinionsMove::CastSpell3 {
            spell: SpellId::Terraform,
            target: idx(2, 2),
            target2: idx(2, 3),
            arg: 4,
        };
        assert_eq!(
            Minions::decode_move(&Minions::encode_move(&mv_c3_bad)).unwrap(),
            mv_c3_bad
        );

        // Wave-3 sandbox with native terrain_spawn units from CATALOG_SPELLS_WAVE3.
        let mut slots = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        slots[0] = CLASSIC_SKELETON; // def 2, spd 1, fly, pers
        slots[1] = CLASSIC_SERPENT; // def 1, spd 2, ground
        slots[2] = CLASSIC_WARG; // def 1, spd 3, ground
        slots[3] = CATALOG_SPELLS_WAVE3[14].def; // ghost: def 4, spd 1, fly, pers, ward, Flood
        slots[4] = CATALOG_SPELLS_WAVE3[19].def; // haunt: def 2, spd 2, Earth
        slots[5] = CATALOG_SPELLS_WAVE3[21].def; // cerberus: def 3, spd 3, pers, Fire
        slots[6] = CATALOG_SPELLS_WAVE3[17].def; // gargoyle: def 7, spd 1, fly, ward
        let roster = UnitTable::intern(&slots);
        let avail = roster.all_buyable_mask();
        let mut s = MinionsState::with_map_and_bid(0, 0, 0)
            .with_roster(roster, [avail, avail])
            .with_adv_necro_sel(true)
            .with_spells_empty_hands(WAVE3_SPELL_MASK, false, 0x3030);
        assert_eq!(s.adv_necro_mask(), ALL_ADV_NECROS_WAVE3_MASK);
        assert_eq!(s.adv_necro_count(), 8);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.turn = 2;
        s.spawn_locked = false;
        s.phase = PHASE_ATTACK;

        let yn = idx(0, 0);
        let bn = idx(5, 5);
        let yg = idx(2, 2); // ghost (Flood native, def 4, fly, pers)
        let yw = idx(2, 1); // warg (spd 3, def 1)
        let ys = idx(3, 1); // skeleton (spd 1, def 2, fly, pers)
        let eg = idx(3, 3); // enemy gargoyle (ward 1, fly, def 7)
        s.cells[yn as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[bn as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[yg as usize] = encode_cell(0, Unit::slot(3)); // ghost
        s.cells[yw as usize] = encode_cell(0, Unit::slot(2)); // warg
        s.cells[ys as usize] = encode_cell(0, Unit::slot(0)); // skeleton
        s.cells[eg as usize] = encode_cell(1, Unit::slot(6)); // enemy gargoyle
        s.reinforcements[0][Unit::ZOMBIE.reinforcement_slot().unwrap()] = 2;
        s.reinforcements[0][Unit::slot(2).reinforcement_slot().unwrap()] = 1; // warg
        s.reinforcements[0][Unit::slot(3).reinforcement_slot().unwrap()] = 1; // ghost

        // Out-of-range terrain/arg rejected by is_legal.
        assert!(!Minions::is_legal(&s, &mv_st_bad));
        assert!(!Minions::is_legal(&s, &mv_c3_bad));

        // Conditional V8 V1 encoding when no terrain/blockade/just_picked is active.
        let enc_v1 = Minions::encode_state(&s);
        assert_eq!(enc_v1[STATE_BYTES_V7], SPELL_WIRE_VERSION_V1);
        assert_eq!(Minions::decode_state(&enc_v1).unwrap(), s);

        // E8: PickNecro(7) (`NECRO_TERRAIN`) sets terrain_necro_just_picked, blocking native
        // SpawnTerrain from NECRO_TERRAIN on selection turn, while allowing terrain spells &
        // allowing native SpawnTerrain from Ghost, and clearing after end_turn.
        let mut s_pick = s.clone().with_necro_pick_pending([true, false]);
        assert!(Minions::is_legal(&s_pick, &MinionsMove::PickNecro(7)));
        s_pick = Minions::apply(&s_pick, &MinionsMove::PickNecro(7));
        assert_eq!(s_pick.necros[0], NECRO_TERRAIN);
        assert_eq!(s_pick.necros_used[0], 1 << 7);
        assert!(s_pick.spells.as_deref().unwrap().terrain_necro_just_picked[0]);
        // V8 V2 roundtrip with NECRO_TERRAIN bit 7 in necros_used[0] (M1 decode_state fix!).
        let enc_nt = Minions::encode_state(&s_pick);
        assert_eq!(enc_nt[STATE_BYTES_V7], SPELL_WIRE_VERSION_V2);
        assert_eq!(Minions::decode_state(&enc_nt).unwrap(), s_pick);

        let adj_yn = idx(1, 0);
        // Native from NECRO_TERRAIN rejected on selection turn:
        assert!(!Minions::is_legal(
            &s_pick,
            &MinionsMove::SpawnTerrain {
                unit: yn,
                terrain: TerrainKind::Firestorm as u8,
                dst: adj_yn,
            }
        ));
        // Native from Ghost SUCCEEDS on same turn:
        let adj_yg = idx(2, 3);
        assert!(Minions::is_legal(
            &s_pick,
            &MinionsMove::SpawnTerrain {
                unit: yg,
                terrain: TerrainKind::Flood as u8,
                dst: adj_yg,
            }
        ));
        // Terrain spell anchored on NECRO_TERRAIN SUCCEEDS on selection turn:
        s_pick.spells.as_deref_mut().unwrap().cold_mut().hands[0][SpellId::Firestorm.index()] = 1;
        assert!(Minions::is_legal(
            &s_pick,
            &MinionsMove::CastSpell2 {
                spell: SpellId::Firestorm,
                target: yn,
                target2: adj_yn,
            }
        ));
        // After Yellow ends turn and Blue ends turn, NECRO_TERRAIN native SpawnTerrain SUCCEEDS:
        let mut s_next = Minions::apply(&s_pick, &MinionsMove::EndPhase); // -> spawn
        s_next = Minions::apply(&s_next, &MinionsMove::EndPhase); // -> blue attack
        s_next = Minions::apply(&s_next, &MinionsMove::EndPhase); // -> blue spawn
        s_next = Minions::apply(&s_next, &MinionsMove::EndPhase); // -> yellow attack
        assert!(!s_next.spells.as_deref().unwrap().terrain_necro_just_picked[0]);
        assert!(Minions::is_legal(
            &s_next,
            &MinionsMove::SpawnTerrain {
                unit: yn,
                terrain: TerrainKind::Firestorm as u8,
                dst: adj_yn,
            }
        ));

        // E1 & Opus R4: Blockade on plain hex -> Terrain CAN be placed ONTO that blockaded hex;
        // conversely Blockade CANNOT be placed onto a terrain hex or already-blockaded hex!
        let h_blk = idx(2, 3); // adj to yg(2,2)
        let h_ter = idx(3, 2); // adj to yg(2,2), ys(3,1), eg(3,3)
        {
            let c = s.spells.as_deref_mut().unwrap().cold_mut();
            c.hands[0][SpellId::Blockade.index()] = 2;
            c.hands[0][SpellId::Firestorm.index()] = 1;
            c.hands[0][SpellId::Normalize.index()] = 2;
            c.hands[0][SpellId::WingClip.index()] = 1;
            c.hands[0][SpellId::Terraform.index()] = 2;
            c.hands[0][SpellId::RaiseZombie.index()] = 1;
            c.hands[0][SpellId::ManaWell.index()] = 1;
        }
        let s_blk = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Blockade,
                target: h_blk,
            },
        );
        // Duplicate blockade rejected:
        assert!(!Minions::is_legal(
            &s_blk,
            &MinionsMove::CastSpell {
                spell: SpellId::Blockade,
                target: h_blk,
            }
        ));
        // Blockade blocks flying unit entry & pass-through (E5 / M1 all 5 reach helpers):
        assert!(!has(s_blk.move_target_bb(yg), h_blk));
        assert!(!has(s_blk.move_reach_raw(yg), h_blk));
        assert!(!has(s_blk.move_target_bb_in(yg, s_blk.side_bb(1), s_blk.empty_bb()), h_blk));
        assert!(!s_blk.can_spawn_at(Unit::slot(3), h_blk));
        // E1: Placing Flood ONTO blockaded h_blk SUCCEEDS (both coexist)!
        let s_both = Minions::apply(
            &s_blk,
            &MinionsMove::SpawnTerrain {
                unit: yg,
                terrain: TerrainKind::Flood as u8,
                dst: h_blk,
            },
        );
        assert_eq!(s_both.terrain_at(h_blk), Some(TerrainKind::Flood));
        assert!(has(s_both.all_blockades(), h_blk));
        // E2: Self-relocation onto h_blk rejected:
        assert!(!Minions::is_legal(
            &s_both,
            &MinionsMove::SpawnTerrain {
                unit: yg,
                terrain: TerrainKind::Flood as u8,
                dst: h_blk,
            }
        ));
        // V8 V2 roundtrip preserves same-hex Blockade + Terrain!
        let enc_both = Minions::encode_state(&s_both);
        assert_eq!(enc_both[STATE_BYTES_V7], SPELL_WIRE_VERSION_V2);
        assert_eq!(Minions::decode_state(&enc_both).unwrap(), s_both);
        assert_eq!(s_both.rotated().rotated(), s_both);

        // Place Firestorm on h_ter -> Blockade on h_ter REJECTED (E1 asymmetry),
        // RaiseZombie on h_ter REJECTED (E6), can_spawn_at stays hex-filter-only on occupied cell!
        let s_fire = Minions::apply(
            &s_both,
            &MinionsMove::CastSpell2 {
                spell: SpellId::Firestorm,
                target: yg,
                target2: h_ter,
            },
        );
        assert!(!Minions::is_legal(
            &s_fire,
            &MinionsMove::CastSpell {
                spell: SpellId::Blockade,
                target: h_ter,
            }
        ));
        assert!(!Minions::is_legal(
            &s_fire,
            &MinionsMove::CastSpell2 {
                spell: SpellId::RaiseZombie,
                target: yg,
                target2: h_ter,
            }
        ));
        // M1 invariant: can_spawn_at is strictly hex-filter-only (true on occupied plain cell yg).
        assert!(s_fire.cells[yg as usize] != 0);
        assert!(s_fire.can_spawn_at(Unit::ZOMBIE, yg));
        assert!(!s_fire.can_spawn_at(Unit::ZOMBIE, h_ter)); // Firestorm blocks def 1 Zombie
        assert!(s_fire.can_spawn_at(Unit::slot(3), h_ter)); // Ghost def 4 >= 4 allowed on Firestorm

        // E4: WingClip rejected when enemy stands on terrain, accepted after Normalize!
        let mut s_wc = s.clone();
        s_wc.spells.as_deref_mut().unwrap().terrains[TerrainKind::Firestorm.index()] = eg;
        assert!(!Minions::is_legal(
            &s_wc,
            &MinionsMove::CastSpell {
                spell: SpellId::WingClip,
                target: eg,
            }
        ));
        let s_wc_norm = Minions::apply(
            &s_wc,
            &MinionsMove::CastSpell {
                spell: SpellId::Normalize,
                target: eg,
            },
        );
        assert_eq!(s_wc_norm.terrain_at(eg), None);
        assert_eq!(s_wc_norm.spells.as_deref().unwrap().mana, 1, "Normalize cantrip +1M");
        assert!(Minions::is_legal(
            &s_wc_norm,
            &MinionsMove::CastSpell {
                spell: SpellId::WingClip,
                target: eg,
            }
        ));

        // E6-E8: Terraform on warded enemy costs 1 + ward = 2, waived by ManaWell.
        let mut s_tf = s.clone();
        {
            let sp = s_tf.spells.as_deref_mut().unwrap();
            sp.mana = 0;
            let c = sp.cold_mut();
            c.hands[0] = [0; NUM_SPELLS];
            c.hands[0][SpellId::Terraform.index()] = 1;
            c.hands[0][SpellId::ManaWell.index()] = 1;
        }
        let tf_enemy = MinionsMove::CastSpell3 {
            spell: SpellId::Terraform,
            target: eg, // enemy gargoyle with ward 1 => cost 2; rem_cards = 1 => -2 < -1 => ILLEGAL!
            target2: h_ter,
            arg: TerrainKind::Earthquake as u8,
        };
        assert!(!Minions::is_legal(&s_tf, &tf_enemy));
        // Casting ManaWell first waives cost (0) => LEGAL!
        let s_tf_well = Minions::apply(
            &s_tf,
            &MinionsMove::CastSpell {
                spell: SpellId::ManaWell,
                target: NO_CELL,
            },
        );
        assert!(Minions::is_legal(&s_tf_well, &tf_enemy));
        let s_tf_done = Minions::apply(&s_tf_well, &tf_enemy);
        assert_eq!(s_tf_done.terrain_at(h_ter), Some(TerrainKind::Earthquake));
        assert_eq!(s_tf_done.spells.as_deref().unwrap().mana, 0);

        // Blockade expiry: persists through opponent's turn, expires at caster's next turn start.
        let mut s_exp = Minions::apply(&s_blk, &MinionsMove::EndPhase); // yellow spawn
        s_exp = Minions::apply(&s_exp, &MinionsMove::EndPhase); // blue attack
        assert!(has(s_exp.all_blockades(), h_blk), "Yellow blockade must persist on Blue's turn");
        s_exp = Minions::apply(&s_exp, &MinionsMove::EndPhase); // blue spawn
        s_exp = Minions::apply(&s_exp, &MinionsMove::EndPhase); // yellow attack
        assert!(!has(s_exp.all_blockades(), h_blk), "Yellow blockade must expire at Yellow's next turn start");
    }

    #[test]
    fn wave4_cat1_repeat_crit_flurry_and_m1_rules() {
        // Custom roster:
        // slot 0: flurry attacker (atk 3, def 5, rng 2, flurry)
        // slot 1: unsummon_2 attacker (`**`, def 4, rng 2)
        // slot 2: persistent warded tank (atk 2, def 7, ward 1, persistent)
        // slot 3: big numeric hitter (atk 150, def 5, rng 1) — tests M1.3 u16 crit non-overflow
        let defs = [
            UnitDef::new(4, 2, 3, 5, 2, 2, false, false, false, false).with_keywords(true, false),
            UnitDef::new_unsummon_k(5, 2, 2, 4, 2, 2, false, false, false, false, false),
            UnitDef::new(6, 3, 2, 7, 1, 1, false, true, false, false).with_ward(true),
            UnitDef::new(5, 2, 150, 5, 1, 1, false, false, false, false),
        ];
        let roster = UnitTable::from_slice(&defs);
        let avail = roster.all_buyable_mask();
        let mut s = MinionsState::with_map_and_bid(0, 0, 0)
            .with_roster(roster, [avail, avail])
            .with_points_to_win(2)
            .with_spells_wave4(0x4040);
        // Check Wave 4 conservation on fresh state.
        assert!(s.spells.as_deref().unwrap().cold.check_conservation());
        // M1.4: hash_v5 and obs_hash unchanged when Wave 4 fields are at default.
        let h_default = s.hash_v5(false, false);
        let oh_default = s.obs_hash();

        // Set up controlled board.
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.spawn_locked = false;
        let c_n0 = idx(1, 1);
        let c_n1 = idx(5, 5);
        let c_flurry = idx(2, 2);
        let c_star = idx(2, 3);
        let c_big = idx(1, 2);
        let c_tank = idx(3, 2); // enemy persistent ward=1 def=7
        let c_z1 = idx(2, 1); // enemy zombie adj to c_n0 & c_flurry
        let c_z2 = idx(1, 0); // enemy zombie adj to c_n0
        s.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[c_flurry as usize] = encode_cell(0, Unit::slot(0));
        s.cells[c_star as usize] = encode_cell(0, Unit::slot(1));
        s.cells[c_big as usize] = encode_cell(0, Unit::slot(3));
        s.cells[c_tank as usize] = encode_cell(1, Unit::slot(2));
        s.cells[c_z1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[c_z2 as usize] = encode_cell(1, Unit::ZOMBIE);
        {
            let sp = s.spells.as_deref_mut().unwrap();
            sp.mana = 10;
            let c = sp.cold_mut();
            c.offered = None;
            c.hands[0] = [0; NUM_SPELLS];
            for sp_id in [
                SpellId::Fester,
                SpellId::Dismember,
                SpellId::Unsummon,
                SpellId::CriticalHit,
                SpellId::Cleave,
                SpellId::Sunder,
                SpellId::IntoTheVoid,
                SpellId::UnholyMight,
                SpellId::Repeat,
                SpellId::Shield,
                SpellId::ManaWell,
            ] {
                c.hands[0][sp_id.index()] = 2;
            }
        }
        assert_ne!(s.hash_v5(false, false), h_default);
        assert_ne!(s.obs_hash(), oh_default);

        // 1. Cat 1a rejects undamaged target; CriticalHit accepted on undamaged target.
        assert!(!Minions::is_legal(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Fester,
                target: c_tank,
            }
        ));
        let s1 = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::CriticalHit,
                target: c_tank,
            },
        );
        assert_eq!(s1.spells.as_deref().unwrap().crit_stacks[c_tank as usize], 1);
        assert_eq!(s1.spells.as_deref().unwrap().mana, 8, "1 cost + 1 ward");

        // 2. Flurry default Attack on crit target (def=7, rem_hp=7, ceil(7/2)=4 > flurry_rem=3):
        // spends 3, deals 6, consumes crit stack -> tank at 6/7 dmg!
        let s2 = Minions::apply(
            &s1,
            &MinionsMove::Attack {
                from: c_flurry,
                to: c_tank,
            },
        );
        assert_eq!(s2.damage_on(c_tank), 6);
        assert_eq!(s2.attack_spent(c_flurry), 3);
        assert_eq!(s2.spells.as_deref().unwrap().crit_stacks[c_tank as usize], 0);
        assert_eq!(
            s2.spells.as_deref().unwrap().last_attack_target[c_flurry as usize],
            c_tank
        );

        // 3. Cat 1a (Fester) NEVER consumes crit_stacks!
        let s3 = Minions::apply(
            &s2,
            &MinionsMove::CastSpell {
                spell: SpellId::CriticalHit,
                target: c_tank,
            },
        );
        assert_eq!(s3.spells.as_deref().unwrap().crit_stacks[c_tank as usize], 1);
        // Apply Fester (+1 dmg -> 7/7 lethal kill, rebate paid = 3) — check Unsummon(persistent) too:
        // First check M1.1 legal_moves emits Cleave(c_flurry, c_z1) but NOT Cleave(c_flurry, c_tank)!
        let legal_s3 = Minions::legal_moves(&s3);
        let cleave_z1 = MinionsMove::CastSpell2 {
            spell: SpellId::Cleave,
            target: c_flurry,
            target2: c_z1,
        };
        let cleave_tank = MinionsMove::CastSpell2 {
            spell: SpellId::Cleave,
            target: c_flurry,
            target2: c_tank,
        };
        assert!(legal_s3.contains(&cleave_z1), "M1.1: Cleave must appear in legal_moves");
        assert!(!legal_s3.contains(&cleave_tank), "cannot Cleave last_attack_target");

        // 4. Ping-pong chaining: c_flurry hit c_tank -> Cleave(c_flurry, c_z1) kills c_z1
        // -> M1.3 sweep clears last_attack_target[c_flurry] to NO_CELL -> Sunder(c_flurry, c_tank) LEGAL!
        let s4 = Minions::apply(&s3, &cleave_z1);
        assert_eq!(s4.cells[c_z1 as usize], 0);
        assert_eq!(
            s4.spells.as_deref().unwrap().last_attack_target[c_flurry as usize],
            NO_CELL,
            "M1.3: killing c_z1 sweeps last_attack_target back to NO_CELL"
        );
        let sunder_tank = MinionsMove::CastSpell2 {
            spell: SpellId::Sunder,
            target: c_flurry,
            target2: c_tank,
        };
        assert!(Minions::is_legal(&s4, &sunder_tank));

        // 5. M1.2: Repeat-while-armed legal in is_legal, OMITTED from legal_moves!
        let repeat_mv = MinionsMove::CastSpell {
            spell: SpellId::Repeat,
            target: NO_CELL,
        };
        let s_rep = Minions::apply(&s, &repeat_mv);
        assert!(s_rep.spells.as_deref().unwrap().repeat_spell);
        assert!(Minions::is_legal(&s_rep, &repeat_mv), "M1.2: legal in is_legal");
        assert!(
            !Minions::legal_moves(&s_rep).contains(&repeat_mv),
            "M1.2: omitted from legal_moves while armed"
        );
        // Casting Repeat while armed bounces Repeat and keeps repeat_spell == true!
        let rep_before = s_rep.spells.as_deref().unwrap().cold.hands[0][SpellId::Repeat.index()];
        let s_rep2 = Minions::apply(&s_rep, &repeat_mv);
        assert!(s_rep2.spells.as_deref().unwrap().repeat_spell);
        assert_eq!(
            s_rep2.spells.as_deref().unwrap().cold.hands[0][SpellId::Repeat.index()],
            rep_before,
            "bounced Repeat must stay in hand"
        );

        // 6. M1.3 u16 non-overflow: atk=150 * 2 = 300 > 255 on Shield-buffed enemy!
        let mut s_big = s.clone();
        let big_tgt = idx(1, 3);
        s_big.cells[big_tgt as usize] = encode_cell(1, Unit::slot(2)); // def 7
        {
            let sp = s_big.spells.as_deref_mut().unwrap();
            // Shield x6: 7 << 6 = 448 HP!
            for _ in 0..6 {
                sp.unit_durs[big_tgt as usize]
                    .apply_spell(&defs[2].to_unit_stats(), SpellId::Shield);
            }
            sp.has_any_dur = true;
            sp.crit_stacks[big_tgt as usize] = 1;
        }
        let s_big_after = Minions::apply(
            &s_big,
            &MinionsMove::Attack {
                from: c_big,
                to: big_tgt,
            },
        );
        assert_eq!(s_big_after.damage_on(big_tgt), 300, "M1.3: 150 * 2 = 300 without u8 overflow");

        // 7. same_turn reset preserves repeat_spell while clearing crit_stacks & last_attack_target!
        let mut s_rst = s_rep.clone();
        s_rst.spells.as_deref_mut().unwrap().crit_stacks[c_tank as usize] = 2;
        s_rst.spells.as_deref_mut().unwrap().last_attack_target[c_flurry as usize] = c_tank;
        s_rst.reset_board(0, true);
        let sp_rst = s_rst.spells.as_deref().unwrap();
        assert!(sp_rst.repeat_spell, "same_turn reset must preserve repeat_spell");
        assert_eq!(sp_rst.crit_stacks, [0; NUM_CELLS]);
        assert_eq!(sp_rst.last_attack_target, [NO_CELL; NUM_CELLS]);
    }

    #[test]
    fn wave5_taunt_sticky_absorb_undying_soul_catcher_doom_and_m2_rules() {
        // Custom roster:
        // slot 0: flurry attacker (atk 3, def 5, spd 2, rng 2, flurry, cost 4, rebate 2)
        // slot 1: unsummon_2 attacker (`**`, def 4, spd 2, rng 2, cost 5, rebate 2)
        // slot 2: flying fast minion (atk 2, def 4, spd 2, rng 1, flying, cost 4, rebate 2)
        // slot 3: spawner minion (atk 1, def 4, spd 2, rng 1, spawn, cost 4, rebate 2)
        let defs = [
            UnitDef::new(4, 2, 3, 5, 2, 2, false, false, false, false).with_keywords(true, false),
            UnitDef::new_unsummon_k(5, 2, 2, 4, 2, 2, false, false, false, false, false),
            UnitDef::new(4, 2, 2, 4, 2, 1, true, false, false, false),
            UnitDef::new(4, 2, 1, 4, 2, 1, false, false, false, true),
        ];
        let roster = UnitTable::from_slice(&defs);
        let avail = roster.all_buyable_mask();
        let mut s = MinionsState::with_map_and_bid(0, 0, 0)
            .with_roster(roster, [avail, avail])
            .with_points_to_win(2)
            .with_spells_wave5(0x5050);
        assert!(s.spells.as_deref().unwrap().cold.check_conservation());

        // Set up controlled board.
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.graveyards = bit(idx(1, 2));
        s.spawn_locked = false;
        let c_n0 = idx(1, 1);
        let c_n1 = idx(5, 5);
        let c_flurry = idx(2, 2);
        let c_fly = idx(1, 2); // on graveyard!
        let c_spawner = idx(0, 4); // adj to Earthquake(0,3)
        let c_taunter = idx(2, 1); // enemy adj to c_flurry, c_n0, c_fly
        let c_other = idx(3, 2); // enemy adj to c_flurry (dist 1), NOT taunting
        let c_sticky = idx(0, 2); // enemy adj to c_fly & c_spawner & c_n0
        s.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[c_flurry as usize] = encode_cell(0, Unit::slot(0));
        s.cells[c_fly as usize] = encode_cell(0, Unit::slot(2));
        s.cells[c_spawner as usize] = encode_cell(0, Unit::slot(3));
        s.cells[c_taunter as usize] = encode_cell(1, Unit::slot(2)); // def 4, rebate 2
        s.cells[c_other as usize] = encode_cell(1, Unit::slot(1)); // def 4, rebate 2
        s.cells[c_sticky as usize] = encode_cell(1, Unit::slot(3)); // def 4, rebate 2
        s.reinforcements[0][Unit::slot(2).reinforcement_slot().unwrap()] = 2;
        {
            let sp = s.spells.as_deref_mut().unwrap();
            sp.mana = 12;
            sp.unit_durs[c_taunter as usize].apply_spell(&defs[2].to_unit_stats(), SpellId::Taunt);
            sp.unit_durs[c_sticky as usize].apply_spell(&defs[3].to_unit_stats(), SpellId::Sticky);
            sp.terrains[TerrainKind::Earthquake.index()] = idx(0, 3); // adj to c_spawner AND c_sticky!
            sp.has_any_dur = true;
            let c = sp.cold_mut();
            c.offered = None;
            c.hands[0] = [0; NUM_SPELLS];
            for sp_id in [
                SpellId::Taunt,
                SpellId::Sticky,
                SpellId::Absorb,
                SpellId::Undying,
                SpellId::SoulCatcher,
                SpellId::ImpendingDoom,
                SpellId::Cleave,
                SpellId::Fester,
                SpellId::CriticalHit,
                SpellId::Reposition,
                SpellId::UnholyMight,
                SpellId::LesserSpawn,
                SpellId::Repeat,
            ] {
                c.hands[0][sp_id.index()] = 3;
            }
        }

        // 1. Taunt: c_flurry (ranged minion) adj to c_taunter MUST attack c_taunter, NOT c_other;
        //    Necromancer (c_n0) is EXEMPT from Taunt!
        assert!(s.taunt_allows(c_flurry, c_taunter));
        assert!(!s.taunt_allows(c_flurry, c_other));
        assert!(Minions::is_legal(
            &s,
            &MinionsMove::AttackSplit {
                from: c_flurry,
                to: c_taunter,
                dmg: 1
            }
        ));
        assert!(!Minions::is_legal(
            &s,
            &MinionsMove::AttackSplit {
                from: c_flurry,
                to: c_other,
                dmg: 1
            }
        ));
        assert!(s.taunt_allows(c_n0, c_sticky)); // Necro exempt even though adj to c_taunter!

        // 2. Sticky: flying minion c_fly adj to c_sticky has speed=0 (Move & Cycle rejected);
        //    Necro c_n0 adj to c_sticky is EXEMPT (speed > 0)!
        //    M2.4: spawning flying spd=2 unit onto Earthquake(0,3) adj to c_sticky is REJECTED!
        assert_eq!(s.effective_stats_at(c_fly).speed, 0);
        assert_eq!(s.unsticky_stats_at(c_fly).speed, 2);
        assert_eq!(s.move_target_bb(c_fly), 0);
        assert!(!s.cycle_ok(&[c_fly, c_flurry]));
        assert!(s.effective_stats_at(c_n0).speed > 0);
        assert!(!s.can_spawn_at(Unit::slot(2), idx(0, 3)), "M2.4: Sticky+Earthquake spawn ban");
        let s_spawn_phase = Minions::apply(&s, &MinionsMove::EndPhase);
        assert!(!Minions::is_legal(
            &s_spawn_phase,
            &MinionsMove::Spawn {
                unit: Unit::slot(2),
                at: idx(0, 3)
            }
        ));
        // Reposition still works on sticky-pinned minion to a plain hex (not Earthquake)!
        assert!(Minions::is_legal(
            &s,
            &MinionsMove::CastSpell2 {
                spell: SpellId::Reposition,
                target: c_fly,
                target2: idx(1, 3)
            }
        ));

        // 3. Absorb (1x/2x) + Flurry Attack vs AttackSplit(1) + CriticalHit + Cat 1c + Cat 1a bypass.
        let mut s_abs = s.clone();
        {
            let sp = s_abs.spells.as_deref_mut().unwrap();
            sp.unit_durs[c_taunter as usize].apply_spell(&defs[2].to_unit_stats(), SpellId::Absorb);
            sp.unit_durs[c_taunter as usize].apply_spell(&defs[2].to_unit_stats(), SpellId::Absorb);
            sp.crit_stacks[c_taunter as usize] = 1;
            sp.has_any_dur = true;
        }
        // AttackSplit(1) pops 1 Absorb AND consumes CriticalHit while spending only 1 Flurry!
        let s_abs1 = Minions::apply(
            &s_abs,
            &MinionsMove::AttackSplit {
                from: c_flurry,
                to: c_taunter,
                dmg: 1,
            },
        );
        assert_eq!(s_abs1.unit_dur_at(c_taunter).absorb_count(), 1);
        assert_eq!(s_abs1.damage_on(c_taunter), 0);
        assert_eq!(s_abs1.attack_spent(c_flurry), 1);
        assert_eq!(s_abs1.spells.as_deref().unwrap().crit_stacks[c_taunter as usize], 0);
        assert_eq!(
            s_abs1.spells.as_deref().unwrap().last_attack_target[c_flurry as usize],
            c_taunter
        );
        // Default unsplit Flurry Attack computes spend = min(rem=2, tgt_rem=4) = 2 BEFORE Absorb!
        let s_abs2 = Minions::apply(
            &s_abs1,
            &MinionsMove::Attack {
                from: c_flurry,
                to: c_taunter,
            },
        );
        assert_eq!(s_abs2.unit_dur_at(c_taunter).absorb_count(), 0);
        assert_eq!(s_abs2.damage_on(c_taunter), 0);
        assert_eq!(s_abs2.attack_spent(c_flurry), 3);
        // Cat 1c Cleave blocked on c_other by Taunt!
        assert!(!Minions::is_legal(
            &s_abs1,
            &MinionsMove::CastSpell2 {
                spell: SpellId::Cleave,
                target: c_flurry,
                target2: c_other,
            }
        ));
        // Cat 1a Fester bypasses Absorb when target is already damaged!
        let mut s_fest = s_abs.clone();
        s_fest.set_damage_on(c_taunter, 1);
        let s_fest2 = Minions::apply(
            &s_fest,
            &MinionsMove::CastSpell {
                spell: SpellId::Fester,
                target: c_taunter,
            },
        );
        assert_eq!(s_fest2.damage_on(c_taunter), 2);
        assert_eq!(s_fest2.unit_dur_at(c_taunter).absorb_count(), 2, "Fester bypasses Absorb");

        // 4. M2.1 Active-side Undying + ImpendingDoom + Exile preserves Flurry attack_spent!
        let mut s_m21 = s.clone();
        {
            let sp = s_m21.spells.as_deref_mut().unwrap();
            sp.unit_durs[c_flurry as usize]
                .apply_spell(&defs[0].to_unit_stats(), SpellId::Undying);
            sp.unit_durs[c_flurry as usize]
                .apply_spell(&defs[0].to_unit_stats(), SpellId::ImpendingDoom);
            sp.has_any_dur = true;
        }
        let s_m21_a = Minions::apply(
            &s_m21,
            &MinionsMove::AttackSplit {
                from: c_flurry,
                to: c_taunter,
                dmg: 1,
            },
        );
        assert_eq!(s_m21_a.attack_spent(c_flurry), 1);
        let s_m21_b = Minions::apply(&s_m21_a, &MinionsMove::Exile { at: c_flurry });
        // Leave-play doom stripped all doom -> kill_unit_in_place -> Undying revived in place!
        assert_eq!(s_m21_b.piece_at(c_flurry), Some((0, Unit::slot(0))));
        assert_eq!(
            s_m21_b.attack_spent(c_flurry),
            1,
            "M2.1: active-side Undying revive must preserve Flurry attack_spent"
        );
        assert!(!s_m21_b.unit_dur_at(c_flurry).has_undying());
        assert_eq!(s_m21_b.unit_dur_at(c_flurry).doom_count(), 0);

        // 5. EOT ImpendingDoom + SoulCatcher:
        //    1x Doom + 1x SC -> saved to reinforcements ($0 rebate)!
        //    2x Doom + 1x SC -> dies (+rebate)!
        let mut s_eot1 = s.clone();
        {
            let sp = s_eot1.spells.as_deref_mut().unwrap();
            sp.unit_durs[c_fly as usize].apply_spell(&defs[2].to_unit_stats(), SpellId::SoulCatcher);
            sp.unit_durs[c_fly as usize]
                .apply_spell(&defs[2].to_unit_stats(), SpellId::ImpendingDoom);
            sp.has_any_dur = true;
        }
        let m0_before = s_eot1.money[0];
        let bi = s_eot1.base_income(0);
        let r0_before = s_eot1.reinforcements[0][Unit::slot(2).reinforcement_slot().unwrap()];
        Minions::end_turn_with_replay(&mut s_eot1, Some(&[]), None).unwrap();
        assert_eq!(s_eot1.piece_at(c_fly), None);
        assert_eq!(
            s_eot1.reinforcements[0][Unit::slot(2).reinforcement_slot().unwrap()],
            r0_before + 1,
            "1x Doom + 1x SC at EOT -> saved to reinforcements"
        );
        assert_eq!(
            s_eot1.money[0], m0_before + bi, // 0 rebate, 0 graveyard (vacated before income!)
            "1x Doom + 1x SC vacates graveyard BEFORE income with $0 rebate"
        );

        let mut s_eot2 = s.clone();
        {
            let sp = s_eot2.spells.as_deref_mut().unwrap();
            sp.unit_durs[c_fly as usize].apply_spell(&defs[2].to_unit_stats(), SpellId::SoulCatcher);
            sp.unit_durs[c_fly as usize]
                .apply_spell(&defs[2].to_unit_stats(), SpellId::ImpendingDoom);
            sp.unit_durs[c_fly as usize]
                .apply_spell(&defs[2].to_unit_stats(), SpellId::ImpendingDoom);
            sp.has_any_dur = true;
        }
        let m0_b2 = s_eot2.money[0];
        let r0_b2 = s_eot2.reinforcements[0][Unit::slot(2).reinforcement_slot().unwrap()];
        Minions::end_turn_with_replay(&mut s_eot2, Some(&[]), None).unwrap();
        assert_eq!(s_eot2.piece_at(c_fly), None);
        assert_eq!(
            s_eot2.reinforcements[0][Unit::slot(2).reinforcement_slot().unwrap()],
            r0_b2,
            "2x Doom + 1x SC at EOT -> dies, NOT returned to reinforcements"
        );
        assert_eq!(
            s_eot2.money[0], m0_b2 + 2 + bi, // rebate=2 + base_income, 0 graveyard (vacated!)
            "2x Doom + 1x SC pays rebate and vacates graveyard before income"
        );

        // 6. M2.3 Resign with doomed unit on graveyard in points_to_win=2:
        let mut s_res = s.clone();
        {
            let sp = s_res.spells.as_deref_mut().unwrap();
            sp.unit_durs[c_fly as usize]
                .apply_spell(&defs[2].to_unit_stats(), SpellId::ImpendingDoom);
            sp.has_any_dur = true;
        }
        let m0_res = s_res.money[0];
        let s_res_after = Minions::apply(&s_res, &MinionsMove::Resign);
        // Doomed c_fly on graveyard dies BEFORE income -> +2 rebate, 0 graveyard, +base_income!
        assert_eq!(s_res_after.money[0], m0_res + 2 + bi, "M2.3: Resign resolves EOT doom before income");
        assert_eq!(s_res_after.scores, [0, 1]);
        assert_eq!(s_res_after.winner, 0);

        // 7. M6.1 SoulCatcher(1) + 1x Doom + `*` unsummon -> reinforcements vs lethal damage -> death!
        let mut s_sc_star = s.clone();
        let c_star_att = idx(3, 3); // adj to c_other
        s_sc_star.cells[c_star_att as usize] = encode_cell(0, Unit::slot(1)); // `**`
        {
            let sp = s_sc_star.spells.as_deref_mut().unwrap();
            sp.unit_durs[c_other as usize]
                .apply_spell(&defs[1].to_unit_stats(), SpellId::SoulCatcher);
            sp.unit_durs[c_other as usize]
                .apply_spell(&defs[1].to_unit_stats(), SpellId::ImpendingDoom);
            sp.has_any_dur = true;
        }
        let r1_before = s_sc_star.reinforcements[1][Unit::slot(1).reinforcement_slot().unwrap()];
        let s_sc_star_after = Minions::apply(
            &s_sc_star,
            &MinionsMove::Attack {
                from: c_star_att,
                to: c_other,
            },
        );
        assert_eq!(
            s_sc_star_after.reinforcements[1][Unit::slot(1).reinforcement_slot().unwrap()],
            r1_before + 1,
            "M6.1: SC(1) + 1x Doom + `*` -> reinforcements (doom stripped first, SC saves!)"
        );

        // 8. 3-banner cap across friendly banners + LesserSpawn + ImpendingDoom, Repeat never bounces, V8 roundtrip!
        let s_b1 = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::LesserSpawn,
                target: c_flurry,
            },
        );
        let s_b2 = Minions::apply(
            &s_b1,
            &MinionsMove::CastSpell {
                spell: SpellId::Taunt,
                target: c_flurry,
            },
        );
        let s_b3 = Minions::apply(
            &s_b2,
            &MinionsMove::CastSpell {
                spell: SpellId::Taunt,
                target: c_flurry,
            },
        );
        assert_eq!(s_b3.banner_count_at(c_flurry as usize), 3);
        assert!(!Minions::is_legal(
            &s_b3,
            &MinionsMove::CastSpell {
                spell: SpellId::Absorb,
                target: c_flurry
            }
        ));
        // V8 wire roundtrip (on turn-boundary persistent Wave-5 banners) & rotated() parity!
        let mut s_v8 = Minions::apply(
            &s,
            &MinionsMove::CastSpell {
                spell: SpellId::Taunt,
                target: c_flurry,
            },
        );
        s_v8 = Minions::apply(
            &s_v8,
            &MinionsMove::CastSpell {
                spell: SpellId::Taunt,
                target: c_flurry,
            },
        );
        s_v8 = Minions::apply(
            &s_v8,
            &MinionsMove::CastSpell {
                spell: SpellId::Absorb,
                target: c_flurry,
            },
        );
        let v8 = s_v8.encode_state_v8();
        assert_eq!(Minions::decode_state(&v8).unwrap(), s_v8);
        assert_eq!(s_v8.rotated().rotated(), s_v8);
        assert_eq!(s_b3.rotated().rotated(), s_b3);
    }

    #[test]
    fn wave5_choose_doom_chips_m7_and_phase_parity() {
        let defs = [
            UnitDef::new(4, 2, 3, 5, 2, 2, false, false, false, false).with_keywords(true, false),
            UnitDef::new(4, 2, 2, 5, 2, 1, false, false, false, false),
            UnitDef::new(5, 2, 5, 5, 1, 1, false, true, false, false), // persistent def=5
        ];
        let roster = UnitTable::from_slice(&defs);
        let avail = roster.all_buyable_mask();
        let mut s = MinionsState::with_map_and_bid(0, 0, 0)
            .with_roster(roster, [avail, avail])
            .with_spells_wave5(0x7070);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.spawn_locked = false;

        let c_n0 = idx(0, 0);
        let c_n1 = idx(6, 6);
        let c_flurry = idx(2, 2); // atk 3 flurry rng 2
        let c_heavy = idx(2, 3); // atk 5 rng 1 (lethal alone, legal to pop Absorb!)
        let c_tgt = idx(3, 2); // enemy persistent def 5, 2x Absorb, 1x CriticalHit
        let c_zomb = idx(1, 2); // enemy zombie def 1 (unchippable!)
        s.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[c_flurry as usize] = encode_cell(0, Unit::slot(0));
        s.cells[c_heavy as usize] = encode_cell(0, Unit::slot(2));
        s.cells[c_tgt as usize] = encode_cell(1, Unit::slot(2));
        s.cells[c_zomb as usize] = encode_cell(1, Unit::ZOMBIE);
        {
            let sp = s.spells.as_deref_mut().unwrap();
            sp.unit_durs[c_tgt as usize].apply_spell(&defs[2].to_unit_stats(), SpellId::Absorb);
            sp.unit_durs[c_tgt as usize].apply_spell(&defs[2].to_unit_stats(), SpellId::Absorb);
            sp.crit_stacks[c_tgt as usize] = 1;
            sp.has_any_dur = true;
            sp.cold_mut().offered = None;
        }

        // Duplicate target `[c_tgt, c_tgt]` deduplicated to 1 chip sequence (2 Absorb pops + 1 chip)!
        let moves = Minions::choose_doom_chips(&s, &[c_tgt, c_tgt]).expect("chippable");
        assert_eq!(moves.len(), 3);
        let mut s_atk = s.clone();
        for mv in &moves {
            assert!(Minions::is_legal(&s_atk, mv), "chip move {mv} must be legal in PHASE_ATTACK");
            s_atk = Minions::apply(&s_atk, mv);
        }
        assert!(s_atk.damage_on(c_tgt) > 0 && s_atk.damage_on(c_tgt) < 5);
        assert_eq!(s_atk.unit_dur_at(c_tgt).absorb_count(), 0);

        // Exact parity with `apply_doom_chips_in_place` in PHASE_SPAWN!
        let mut s_spawn = Minions::apply(&s, &MinionsMove::EndPhase);
        assert_eq!(s_spawn.phase, PHASE_SPAWN);
        let moves_sp = Minions::apply_doom_chips_in_place(&mut s_spawn, &[c_tgt, c_tgt])
            .expect("chippable in PHASE_SPAWN");
        assert_eq!(moves_sp, moves);
        let s_atk_spawn = Minions::apply(&s_atk, &MinionsMove::EndPhase);
        s_spawn.ply = s_atk_spawn.ply;
        assert_eq!(s_spawn, s_atk_spawn, "M7: PHASE_ATTACK vs PHASE_SPAWN chip parity");

        // Def=1 zombie is unchippable (non-lethal chip impossible).
        assert!(Minions::choose_doom_chips(&s, &[c_zomb]).is_none());
    }

    #[test]
    fn wave6_cat2a_spells_force_back_wild_card_trap_and_m1_invariants() {
        // Roster:
        // slot 0: flurry attacker (atk 3, def 5, spd 2, rng 2)
        // slot 1: ground tank with ward 1 (atk 2, def 6, spd 2, rng 1, ward 1)
        // slot 2: persistent minion (atk 2, def 4, spd 2, rng 1, persistent)
        let defs = [
            UnitDef::new(4, 2, 3, 5, 2, 2, false, false, false, false).with_keywords(true, false),
            UnitDef::new(5, 2, 2, 6, 2, 1, false, false, false, false).with_ward(true),
            UnitDef::new(4, 2, 2, 4, 2, 1, false, true, false, false),
        ];
        let roster = UnitTable::from_slice(&defs);
        let avail = roster.all_buyable_mask();
        let mut s = MinionsState::with_map_and_bid(0, 0, 0)
            .with_roster(roster, [avail, avail])
            .with_spells_wave6(0x6060);
        assert!(s.spells.as_deref().unwrap().cold.check_conservation());
        assert_eq!(
            s.spells.as_deref().unwrap().cold.active_mask,
            FULL_46_SPELL_MASK
        );
        // Also verify with_spells_full builder.
        let s_full = MinionsState::with_map_and_bid(0, 0, 0).with_spells_full(0x6161);
        assert_eq!(
            s_full.spells.as_deref().unwrap().cold.active_mask,
            FULL_46_SPELL_MASK
        );

        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        let c_water = idx(3, 2); // water hex adj to (2,2), directly between (2,2) and (4,2)!
        s.water = bit(c_water);
        s.graveyards = bit(idx(0, 6)) | bit(idx(6, 0));
        s.spawn_locked = false;

        let c_n0 = idx(0, 0);
        let c_n1 = idx(6, 6);
        let c_att = idx(2, 1); // friendly flurry (adj to (2,2) and (3,1))
        let c_sticky_ally = idx(1, 2); // friendly sticky anchor adj to (2,2)
        let c_e1 = idx(2, 2); // enemy tank (def 6, ward 1, spd 2 -> sticky pins to 0!)
        let c_e2 = idx(1, 3); // enemy persistent (def 4)
        let c_eq = idx(2, 3); // Earthquake hex adj to (2,2)!
        let c_plain = idx(3, 1); // plain empty hex adj to (2,2) & (2,1)
        let c_jump = idx(4, 2); // dist 2 from (2,2) across water (3,2)!

        s.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[c_att as usize] = encode_cell(0, Unit::slot(0));
        s.cells[c_sticky_ally as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[c_e1 as usize] = encode_cell(1, Unit::slot(1));
        s.cells[c_e2 as usize] = encode_cell(1, Unit::slot(2));

        let z_st = s.stats_for(0, Unit::ZOMBIE);
        {
            let sp = s.spells.as_deref_mut().unwrap();
            sp.mana = 0;
            sp.terrains[TerrainKind::Earthquake.index()] = c_eq;
            sp.unit_durs[c_sticky_ally as usize].apply_spell(&z_st, SpellId::Sticky);
            sp.unit_durs[c_e1 as usize].apply_spell(&defs[1].to_unit_stats(), SpellId::Undying);
            sp.has_any_dur = true;
            let c = sp.cold_mut();
            c.offered = None;
            c.hands[0] = [0; NUM_SPELLS];
            c.hands[0][SpellId::ForceBack.index()] = 1;
            c.hands[0][SpellId::Stumble.index()] = 2;
            c.hands[0][SpellId::DoubleStumble.index()] = 1;
            c.hands[0][SpellId::WildCard.index()] = 3;
            c.hands[0][SpellId::Trap.index()] = 2;
            c.hands[0][SpellId::Cleave.index()] = 1;
            c.hands[0][SpellId::Fester.index()] = 1;
            c.hands[0][SpellId::Repeat.index()] = 1;
        }

        // 1. Undamaged enemy rejected for all 5 Wave-6 spells.
        assert!(!Minions::is_legal(
            &s,
            &MinionsMove::CastSpell2 {
                spell: SpellId::Stumble,
                target: c_e1,
                target2: c_plain,
            }
        ));
        assert!(!Minions::is_legal(
            &s,
            &MinionsMove::CastSpell2 {
                spell: SpellId::WildCard,
                target: c_e1,
                target2: WILD_CARD_MODE_DAMAGE,
            }
        ));

        // Chip c_e1 by 1 via AttackSplit(1) from c_att -> c_e1 dmg=1/6, last_attack_target[c_att] = c_e1.
        let s1 = play(
            &s,
            &[MinionsMove::AttackSplit {
                from: c_att,
                to: c_e1,
                dmg: 1,
            }],
        );
        assert_eq!(s1.damage_on(c_e1), 1);
        assert_eq!(
            s1.spells.as_deref().unwrap().last_attack_target[c_att as usize],
            c_e1
        );

        // 2. Sticky-pinned c_e1 (speed=0 at origin) CANNOT be displaced onto Earthquake (c_eq),
        //    even though base speed is 2; CAN be displaced onto plain hex (c_plain)!
        assert!(!Minions::is_legal(
            &s1,
            &MinionsMove::CastSpell2 {
                spell: SpellId::Stumble,
                target: c_e1,
                target2: c_eq,
            }
        ));
        // DoubleStumble jumps directly over water(3,3) from (2,2) to (4,4)!
        assert!(Minions::is_legal(
            &s1,
            &MinionsMove::CastSpell2 {
                spell: SpellId::DoubleStumble,
                target: c_e1,
                target2: c_jump,
            }
        ));
        // Cannot land on water itself.
        assert!(!Minions::is_legal(
            &s1,
            &MinionsMove::CastSpell2 {
                spell: SpellId::Stumble,
                target: c_e1,
                target2: c_water,
            }
        ));

        // 3. ForceBack Cantrip (+1M) pays Ward 1 on self-cast (mana 0 -> 0!), moves c_e1 -> c_plain,
        //    sets force_backed[c_plain], remaps last_attack_target[c_att] = c_plain (M1.1),
        //    keeps pstate WITHOUT MOVED, and preserves spawn_phase_key (M1.3)!
        let mut s_stumble_cmp = s1.clone();
        s_stumble_cmp.spells.as_deref_mut().unwrap().mana = 1;
        let s_stumbled = play(
            &s_stumble_cmp,
            &[MinionsMove::CastSpell2 {
                spell: SpellId::Stumble,
                target: c_e1,
                target2: c_plain,
            }],
        );
        let s_fb = play(
            &s1,
            &[MinionsMove::CastSpell2 {
                spell: SpellId::ForceBack,
                target: c_e1,
                target2: c_plain,
            }],
        );
        assert_eq!(s_fb.spells.as_deref().unwrap().mana, 0);
        assert!(s_fb.is_force_backed(c_plain));
        assert!(!s_fb.is_force_backed(c_e1));
        assert_eq!(s_fb.damage_on(c_plain), 1);
        assert_eq!(s_fb.pstate[c_plain as usize] & MOVED, 0);
        assert_eq!(
            s_fb.spells.as_deref().unwrap().last_attack_target[c_att as usize],
            c_plain,
            "M1.1: last_attack_target must remap from -> to on enemy displacement"
        );
        // M1.3: spawn_phase_key (hash_v5(true, true)) ignores force_backed, while pos_key/key/obs_hash include it!
        let mut s_fb_no_flag = s_fb.clone();
        s_fb_no_flag.spells.as_deref_mut().unwrap().force_backed = 0;
        assert_eq!(s_fb.spawn_phase_key(), s_fb_no_flag.spawn_phase_key());
        assert_ne!(s_fb.key(), s_fb_no_flag.key());
        assert_ne!(s_fb.pos_key(), s_fb_no_flag.pos_key());
        assert_ne!(s_fb.obs_hash(), s_fb_no_flag.obs_hash());

        // M1.1: Stumbled enemy at c_plain is STILL blocked from Cleave by c_att (last_attack_target == c_plain)!
        assert!(!Minions::is_legal(
            &s_stumbled,
            &MinionsMove::CastSpell2 {
                spell: SpellId::Cleave,
                target: c_att,
                target2: c_plain,
            }
        ));

        // ForceBack blocks Attack, AttackSplit, attack_targets, attack_moves_filtered, Cat 1c Cleave,
        // and choose_doom_chips, while ALLOWING Fester / WildCard / Trap / Stumble!
        assert!(!Minions::is_legal(
            &s_fb,
            &MinionsMove::Attack {
                from: c_att,
                to: c_plain,
            }
        ));
        assert!(!Minions::is_legal(
            &s_fb,
            &MinionsMove::AttackSplit {
                from: c_att,
                to: c_plain,
                dmg: 1,
            }
        ));
        assert!(!s_fb.attack_targets(c_att).contains(&c_plain));
        let mut filt = Vec::new();
        s_fb.attack_moves_filtered(|_, _| false, |_| true, &mut filt);
        assert!(!filt.contains(&MinionsMove::Attack {
            from: c_att,
            to: c_plain,
        }));
        assert!(!Minions::is_legal(
            &s_fb,
            &MinionsMove::CastSpell2 {
                spell: SpellId::Cleave,
                target: c_att,
                target2: c_plain,
            }
        ));
        // Fester & WildCard modes ARE legal on force_backed target!
        let wc_dmg = MinionsMove::CastSpell2 {
            spell: SpellId::WildCard,
            target: c_plain,
            target2: WILD_CARD_MODE_DAMAGE,
        };
        let wc_uns = MinionsMove::CastSpell2 {
            spell: SpellId::WildCard,
            target: c_plain,
            target2: WILD_CARD_MODE_UNSUMMON,
        };
        assert!(Minions::is_legal(&s_fb, &wc_dmg));
        assert!(Minions::is_legal(&s_fb, &wc_uns));
        assert!(Minions::legal_moves(&s_fb).contains(&wc_dmg));
        assert!(Minions::legal_moves(&s_fb).contains(&wc_uns));
        // rotated() preserves 0xFE / 0xFD and Display doesn't panic!
        assert_eq!(
            wc_dmg.rotated(),
            MinionsMove::CastSpell2 {
                spell: SpellId::WildCard,
                target: rot(c_plain as usize) as u8,
                target2: WILD_CARD_MODE_DAMAGE,
            }
        );
        assert_eq!(
            wc_uns.rotated(),
            MinionsMove::CastSpell2 {
                spell: SpellId::WildCard,
                target: rot(c_plain as usize) as u8,
                target2: WILD_CARD_MODE_UNSUMMON,
            }
        );
        assert!(format!("{wc_dmg}").contains("damage"));
        assert!(format!("{wc_uns}").contains("unsummon"));

        // 4. Trap canonical dual encoding + Undying revive-in-place without moving + ForceBack survival!
        let mut s_trap = s_fb.clone();
        s_trap.set_damage_on(c_plain, 5); // 5/6 -> Trap is LETHAL (5+1 >= 6) with Undying!
        s_trap.spells.as_deref_mut().unwrap().mana = 5;
        let trap_lethal = MinionsMove::CastSpell {
            spell: SpellId::Trap,
            target: c_plain,
        };
        let trap_nonlethal = MinionsMove::CastSpell2 {
            spell: SpellId::Trap,
            target: c_plain,
            target2: c_e1,
        };
        assert!(Minions::is_legal(&s_trap, &trap_lethal));
        assert!(!Minions::is_legal(&s_trap, &trap_nonlethal));
        assert!(Minions::legal_moves(&s_trap).contains(&trap_lethal));
        let s_after_lethal_trap = play(&s_trap, &[trap_lethal]);
        // Undying revived c_plain IN PLACE (did NOT move!), damage reset to 0, force_backed SURVIVED!
        assert!(s_after_lethal_trap.piece_at(c_plain).is_some());
        assert!(s_after_lethal_trap.piece_at(c_e1).is_none());
        assert_eq!(s_after_lethal_trap.damage_on(c_plain), 0);
        assert!(s_after_lethal_trap.is_force_backed(c_plain));
        // choose_doom_chips must respect force_backed on undamaged c_plain!
        assert!(Minions::choose_doom_chips(&s_after_lethal_trap, &[c_plain]).is_none());

        // Non-lethal Trap: CastSpell rejected, CastSpell2 deals +1 dmg and displaces!
        let mut s_trap_nl = s_fb.clone();
        s_trap_nl.spells.as_deref_mut().unwrap().mana = 5;
        assert!(!Minions::is_legal(&s_trap_nl, &trap_lethal));
        assert!(Minions::is_legal(&s_trap_nl, &trap_nonlethal));
        assert!(Minions::legal_moves(&s_trap_nl).contains(&trap_nonlethal));
        let s_after_nl_trap = play(&s_trap_nl, &[trap_nonlethal]);
        assert!(s_after_nl_trap.piece_at(c_plain).is_none());
        assert_eq!(s_after_nl_trap.damage_on(c_e1), 2);
        assert!(s_after_nl_trap.is_force_backed(c_e1));

        // 5. Repeat bounces Wave-6 non-duration spell back to hand!
        let mut s_rep = s_fb.clone();
        s_rep.spells.as_deref_mut().unwrap().mana = 5;
        let hand_wc_before = s_rep.spells.as_deref().unwrap().cold.hands[0][SpellId::WildCard.index()];
        let s_rep_after = play(
            &s_rep,
            &[
                MinionsMove::CastSpell {
                    spell: SpellId::Repeat,
                    target: NO_CELL,
                },
                wc_dmg,
            ],
        );
        assert_eq!(
            s_rep_after.spells.as_deref().unwrap().cold.hands[0][SpellId::WildCard.index()],
            hand_wc_before
        );
        assert_eq!(s_rep_after.damage_on(c_plain), 2);

        // 6. ForceBack clears at EOT!
        let s_eot = play(&s_fb, &[MinionsMove::EndPhase, MinionsMove::EndPhase]);
        assert_eq!(s_eot.spells.as_deref().unwrap().force_backed, 0);
    }

    #[test]
    fn with_spells_wave_deals_exact_wave_decks_and_full46_draws() {
        // Wave 0 is a no-op (spells remain disabled).
        let s0 = MinionsState::with_bid(0).with_spells_wave(0, 0x1234);
        assert!(!s0.spells_enabled);
        assert!(s0.spells.is_none());
        assert_eq!(s0.adv_necro_count(), 6);

        let expected: [(u8, u64, u16, usize); 6] = [
            (1, WAVE1_SPELL_MASK, 32, 7),
            (2, WAVE2_SPELL_MASK, 54, 7),
            (3, WAVE3_SPELL_MASK, 68, 8),
            (4, WAVE4_SPELL_MASK, 102, 8),
            (5, WAVE5_SPELL_MASK, 114, 8),
            (6, WAVE6_SPELL_MASK, 132, 8),
        ];
        for (wave, mask, total_cards, n_adv) in expected {
            let s = MinionsState::with_bid(0).with_spells_wave(wave, 0x1000 + u64::from(wave));
            assert!(s.spells_enabled);
            assert_eq!(s.adv_necro_count(), n_adv);
            let sp = s.spells.as_deref().unwrap();
            assert_eq!(sp.cold.active_mask, mask);
            assert!(sp.cold.offer_mode);
            assert!(sp.cold.check_conservation());
            assert_eq!(multiset_total(&sp.cold.hands[0]), 0);
            assert_eq!(multiset_total(&sp.cold.hands[1]), 0);
            assert!(sp.cold.offered.is_some());
            assert_eq!(multiset_total(&sp.cold.deck_counts), total_cards - 2);
            let offered_cnt = u16::from(sp.cold.offered.is_some()) * 2;
            let live_total = multiset_total(&sp.cold.deck_counts)
                + multiset_total(&sp.cold.hands[0])
                + multiset_total(&sp.cold.hands[1])
                + offered_cnt;
            assert_eq!(live_total, total_cards);
        }

        // Wave 6 deals Full-46 (132 cards) and draws non-Wave-1 spells into offer across seeds.
        let mut saw_non_wave1_offer = false;
        for seed in 1u64..=64 {
            let s6 = MinionsState::with_bid(0)
                .with_spells_wave(6, seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let cold = &s6.spells.as_deref().unwrap().cold;
            assert_eq!(cold.active_mask, FULL_46_SPELL_MASK);
            assert_eq!(multiset_total(&cold.hands[0]), 0);
            if let Some(pool) = cold.offered {
                if pool
                    .as_slice()
                    .iter()
                    .any(|&card| (card.bit() & !WAVE1_SPELL_MASK) != 0)
                {
                    saw_non_wave1_offer = true;
                }
            }
        }
        assert!(
            saw_non_wave1_offer,
            "wave 6 must draw non-Wave-1 spells into starting offer"
        );
    }

    #[test]
    fn is_legal_exact_parity_with_legal_moves_wave6() {
        fn next_u64(rng: &mut u64) -> u64 {
            *rng ^= *rng << 13;
            *rng ^= *rng >> 7;
            *rng ^= *rng << 17;
            *rng
        }

        // Documented intentional supersets of `is_legal` over `legal_moves`:
        // - `Resign`, `AttackSplit`, `Exile` (non-blink / spawn-phase), `Cycle` len >= 4
        // - `CastSpell { spell: Repeat, target: NO_CELL }` while `repeat_spell` is armed
        // - `CastSpell2 { spell: Portal, target, target2 }` with `target > target2`
        // - `PickSpell { idx: 1 }` when `offered == Some((a, b))` and `a == b`
        fn is_documented_superset(state: &MinionsState, mv: &MinionsMove) -> bool {
            match *mv {
                MinionsMove::Resign
                | MinionsMove::AttackSplit { .. }
                | MinionsMove::Exile { .. } => true,
                MinionsMove::Cycle { len, .. } => len >= 4 && (len as usize) <= MAX_CYCLE,
                MinionsMove::CastSpell {
                    spell: SpellId::Repeat,
                    target,
                } => {
                    target == NO_CELL
                        && state
                            .spells
                            .as_deref()
                            .is_some_and(|sp| sp.repeat_spell)
                }
                MinionsMove::CastSpell2 {
                    spell: SpellId::Portal,
                    target,
                    target2,
                } => target > target2,
                MinionsMove::PickSpell { idx } => state
                    .spells
                    .as_deref()
                    .is_some_and(|sp| {
                        sp.cold.offered.is_some_and(|p| {
                            (idx as usize) < p.len() && p.canon_idx(idx) != idx
                        })
                    }),
                _ => false,
            }
        }

        let mut total_checks: usize = 0;
        let mut positive_checks: usize = 0;
        let mut negative_checks: usize = 0;

        let mut check_state = |s: &MinionsState, rng: &mut u64, tag: &str| {
            let lm = Minions::legal_moves(s);

            // 1. Every move emitted by `legal_moves` MUST return `is_legal == true`.
            for mv in &lm {
                assert!(
                    Minions::is_legal(s, mv),
                    "{tag}: legal_moves emitted {mv:?} but is_legal returned false\n{}",
                    s.render()
                );
                total_checks += 1;
                positive_checks += 1;
            }

            let mut verify = |mv: MinionsMove| {
                let got = Minions::is_legal(s, &mv);
                if !is_documented_superset(s, &mv) {
                    let want = lm.contains(&mv);
                    assert_eq!(
                        got, want,
                        "{tag}: is_legal({mv:?})={got} != legal_moves.contains={want} \
                         (side={}, phase={}, spawn_locked={}, winner={}, necro_pick={:?})\n{}",
                        s.side,
                        s.phase,
                        s.spawn_locked,
                        s.winner,
                        s.necro_pick_pending,
                        s.render()
                    );
                    if want {
                        positive_checks += 1;
                    } else {
                        negative_checks += 1;
                    }
                    total_checks += 1;
                }
            };

            // 2. Always check EndPhase and every Buy(u) including Necromancer & OOB units.
            verify(MinionsMove::EndPhase);
            for u_raw in (0..=NUM_UNITS as u8).chain([255u8]) {
                verify(MinionsMove::Buy(Unit(u_raw)));
            }

            // 3. Always check PickNecro(k) & PickSpell(idx) including OOB values.
            for k in [0u8, 1, 2, 5, 6, 7, 8, 9, 255] {
                verify(MinionsMove::PickNecro(k));
            }
            for idx_p in [0u8, 1, 2, 255] {
                verify(MinionsMove::PickSpell { idx: idx_p });
            }

            // 4. Exhaustive Attack & Move edge checks for own/enemy pieces + OOB + mutations.
            let my_cells: Vec<u8> = cells(s.side_bb(s.side)).collect();
            let opp_cells: Vec<u8> = cells(s.side_bb(1 - s.side)).collect();
            for &src in &my_cells {
                // Attack against every enemy, self, and OOB.
                for &dst in &opp_cells {
                    verify(MinionsMove::Attack { from: src, to: dst });
                    verify(MinionsMove::Move { from: src, to: dst });
                }
                verify(MinionsMove::Attack { from: src, to: src });
                verify(MinionsMove::Move { from: src, to: src });
                verify(MinionsMove::Attack {
                    from: src,
                    to: NUM_CELLS as u8,
                });
                verify(MinionsMove::Move {
                    from: src,
                    to: NO_CELL,
                });
                // Move to every neighbor and a few random cells (including terrains/water/blockades).
                for &n in &NEIGHBORS[src as usize] {
                    if n != NO_CELL {
                        verify(MinionsMove::Move { from: src, to: n });
                        verify(MinionsMove::Attack { from: src, to: n });
                    }
                }
                for _ in 0..4 {
                    let dst = (next_u64(rng) as usize % NUM_CELLS) as u8;
                    verify(MinionsMove::Move { from: src, to: dst });
                }
            }
            // Enemy / empty / OOB as `from`.
            for &src in opp_cells.iter().take(4) {
                let dst = (next_u64(rng) as usize % NUM_CELLS) as u8;
                verify(MinionsMove::Move { from: src, to: dst });
                verify(MinionsMove::Attack { from: src, to: dst });
            }
            verify(MinionsMove::Move {
                from: NUM_CELLS as u8,
                to: 0,
            });
            verify(MinionsMove::Move {
                from: NO_CELL,
                to: 0,
            });
            verify(MinionsMove::Attack {
                from: NUM_CELLS as u8,
                to: 0,
            });
            verify(MinionsMove::Attack {
                from: NO_CELL,
                to: 0,
            });

            // 5. Spawn checks: occupied, neighbors of own units, terrains, water, blockades, OOB, invalid units.
            let mut spawn_probe_cells: Vec<u8> = vec![0, NUM_CELLS as u8, NO_CELL];
            for &c in my_cells.iter().take(5) {
                spawn_probe_cells.push(c);
                for &n in &NEIGHBORS[c as usize] {
                    if n != NO_CELL {
                        spawn_probe_cells.push(n);
                    }
                }
            }
            if let Some(sp) = s.spells.as_deref() {
                for &tc in &sp.terrains {
                    if tc != NO_CELL {
                        spawn_probe_cells.push(tc);
                    }
                }
                for g in sp.spawn_grants_slice() {
                    if (g.cell as usize) < NUM_CELLS {
                        for c in cells(REACH_BALL[g.cell as usize][2]) {
                            spawn_probe_cells.push(c);
                        }
                    }
                }
            }
            for _ in 0..4 {
                spawn_probe_cells.push((next_u64(rng) as usize % NUM_CELLS) as u8);
            }
            spawn_probe_cells.sort_unstable();
            spawn_probe_cells.dedup();
            let probe_units = [
                Unit::NECROMANCER,
                Unit::ZOMBIE,
                Unit::slot(0),
                Unit::slot(1),
                Unit::slot(2),
                Unit::slot(3),
                Unit::slot(4),
                Unit::slot(5),
                Unit(NUM_UNITS as u8),
                Unit(255),
            ];
            for &at in spawn_probe_cells.iter().take(18) {
                for &u in &probe_units {
                    verify(MinionsMove::Spawn { unit: u, at });
                }
            }

            // 6. Malformed Cycle lengths (must not panic and must return false) + Discard/Spells.
            let bad_cyc_0 = MinionsMove::Cycle {
                cells: [0; MAX_CYCLE],
                len: 0,
            };
            let bad_cyc_1 = MinionsMove::Cycle {
                cells: [0; MAX_CYCLE],
                len: 1,
            };
            let bad_cyc_17 = MinionsMove::Cycle {
                cells: [0; MAX_CYCLE],
                len: (MAX_CYCLE + 1) as u8,
            };
            verify(bad_cyc_0);
            verify(bad_cyc_1);
            verify(bad_cyc_17);
            if my_cells.len() >= 2 {
                verify(MinionsMove::cycle(&[my_cells[0], my_cells[1]]));
                verify(MinionsMove::cycle(&[my_cells[0], NUM_CELLS as u8]));
            }
            for _ in 0..4 {
                let sp_idx = (next_u64(rng) as usize) % SpellId::ALL.len();
                let sp_id = SpellId::ALL[sp_idx];
                verify(MinionsMove::DiscardSpell { spell: sp_id });
                let t1 = (next_u64(rng) as usize % (NUM_CELLS + 2)) as u8;
                let t2 = (next_u64(rng) as usize % (NUM_CELLS + 2)) as u8;
                verify(MinionsMove::CastSpell {
                    spell: sp_id,
                    target: t1,
                });
                verify(MinionsMove::CastSpell2 {
                    spell: sp_id,
                    target: t1,
                    target2: t2,
                });
                verify(MinionsMove::CastSpell3 {
                    spell: sp_id,
                    target: t1,
                    target2: t2,
                    arg: (next_u64(rng) % 6) as u8,
                });
            }
            verify(MinionsMove::SpawnTerrain {
                unit: my_cells.first().copied().unwrap_or(0),
                terrain: (next_u64(rng) % 6) as u8,
                dst: (next_u64(rng) as usize % (NUM_CELLS + 1)) as u8,
            });

            // 7. Mutate up to 16 actual legal moves (wrong cell / wrong unit / OOB).
            for mv in lm.iter().take(16) {
                match *mv {
                    MinionsMove::Move { from, to } => {
                        verify(MinionsMove::Move { from: to, to: from });
                        verify(MinionsMove::Attack { from, to });
                    }
                    MinionsMove::Attack { from, to } => {
                        verify(MinionsMove::Attack { from: to, to: from });
                        verify(MinionsMove::Move { from, to });
                    }
                    MinionsMove::Spawn { unit, at } => {
                        verify(MinionsMove::Spawn {
                            unit: Unit::NECROMANCER,
                            at,
                        });
                        verify(MinionsMove::Spawn {
                            unit,
                            at: NUM_CELLS as u8,
                        });
                    }
                    _ => {}
                }
            }
        };

        // Rich Wave-6 roster covering Lumbering, Flying, Flurry, Persistent, Blink, Unsummon(2),
        // Ward, Spawn, and Terrain-spawning.
        let rich_defs = [
            // slot 0: flying speed-3 flanker
            UnitDef::new(3, 1, 2, 3, 3, 1, false, false, true, false),
            // slot 1: lumbering heavy hitter (def 5, atk 4, spd 2, rng 1)
            UnitDef::new(4, 2, 4, 5, 2, 1, true, false, false, false),
            // slot 2: flurry ranged attacker (atk 3, def 4, spd 2, rng 2)
            UnitDef::new(5, 2, 3, 4, 2, 2, false, false, false, false).with_keywords(true, false),
            // slot 3: persistent warded spawner
            UnitDef::new(4, 1, 2, 5, 2, 1, false, true, false, true).with_ward(true),
            // slot 4: blink skirmisher
            UnitDef::new(3, 1, 2, 3, 2, 1, false, false, false, false).with_keywords(false, true),
            // slot 5: unsummon persistent
            UnitDef::new_unsummon(4, 1, 4, 2, 1, false, false, true, false),
        ];
        let roster = UnitTable::from_slice(&rich_defs);
        let avail = roster.all_buyable_mask();

        let mut rng: u64 = 0xD1FF_7E57_CAFE_BABEu64;

        // Part A: Targeted stress states covering EVERY tricky rule & edge case.
        {
            let mut base = MinionsState::with_map_and_bid(0, 0, 0)
                .with_roster(roster, [avail, avail])
                .with_spells_wave6(0xA11_E06E);
            base.cells = [0; NUM_CELLS];
            base.pstate = [0; NUM_CELLS];
            base.water = bit(idx(3, 2)) | bit(idx(4, 4));
            base.graveyards = bit(idx(0, 6)) | bit(idx(6, 0));
            base.spawn_locked = false;
            base.money = [12, 12];
            base.reinforcements[0][0] = 2;
            base.reinforcements[0][1] = 2;
            base.reinforcements[0][2] = 2;
            base.reinforcements[0][3] = 2;
            base.reinforcements[0][4] = 2;
            base.reinforcements[0][5] = 2;
            base.reinforcements[0][6] = 2;

            let c_n0 = idx(1, 1);
            let c_n1 = idx(5, 5);
            let c_fly = idx(2, 2); // adj to water (3,2)
            let c_lumb = idx(2, 1); // lumbering
            let c_flurry = idx(1, 2); // flurry ranged
            let c_spawner = idx(1, 0); // spawner
            let c_exh_spawner = idx(0, 1); // exhausted spawner
            let c_e_taunt = idx(2, 3); // enemy with Taunt + Sticky
            let c_e_fb = idx(3, 3); // enemy with ForceBack + Absorb + Undying
            let c_e_plain = idx(3, 1); // enemy adj to lumbering

            base.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            base.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            base.cells[c_fly as usize] = encode_cell(0, Unit::slot(0));
            base.cells[c_lumb as usize] = encode_cell(0, Unit::slot(1));
            base.cells[c_flurry as usize] = encode_cell(0, Unit::slot(2));
            base.cells[c_spawner as usize] = encode_cell(0, Unit::slot(3));
            base.cells[c_exh_spawner as usize] = encode_cell(0, Unit::slot(3));
            base.pstate[c_exh_spawner as usize] = EXHAUSTED;
            base.pstate[c_lumb as usize] = MOVED; // lumbering already moved!
            base.cells[c_e_taunt as usize] = encode_cell(1, Unit::slot(3));
            base.cells[c_e_fb as usize] = encode_cell(1, Unit::slot(1));
            base.cells[c_e_plain as usize] = encode_cell(1, Unit::ZOMBIE);

            {
                let sp = base.spells.as_deref_mut().unwrap();
                sp.terrains[TerrainKind::Firestorm.index()] = idx(0, 2);
                sp.terrains[TerrainKind::Earthquake.index()] = idx(2, 4); // adj to Sticky enemy at (2,3)!
                sp.terrains[TerrainKind::Flood.index()] = idx(2, 0);
                sp.terrains[TerrainKind::Whirlwind.index()] = idx(0, 0);
                sp.blockades[1] |= bit(idx(1, 3));
                sp.force_backed |= bit(c_e_fb);
                sp.turn_spawn_grant |= bit(c_lumb);
                sp.spawn_grants[0] = SpawnGrant {
                    cell: c_flurry,
                    reach: 2,
                    order: 1,
                };
                sp.spawn_grants[1] = SpawnGrant {
                    cell: c_exh_spawner,
                    reach: 2,
                    order: 2,
                };
                sp.n_spawn_grants = 2;
                let st_e_taunt = rich_defs[3].to_unit_stats();
                let st_e_fb = rich_defs[1].to_unit_stats();
                sp.unit_durs[c_e_taunt as usize].apply_spell(&st_e_taunt, SpellId::Taunt);
                sp.unit_durs[c_e_taunt as usize].apply_spell(&st_e_taunt, SpellId::Sticky);
                sp.unit_durs[c_e_fb as usize].apply_spell(&st_e_fb, SpellId::Absorb);
                sp.unit_durs[c_e_fb as usize].apply_spell(&st_e_fb, SpellId::Undying);
                sp.has_any_dur = true;
                sp.mana = -1; // mana debt!
                let c = sp.cold_mut();
                c.offered = Some(OfferPool::from_pair(SpellId::Fester, SpellId::Shield));
                c.hands[0][SpellId::Repeat.index()] = 1;
                c.hands[0][SpellId::Portal.index()] = 1;
                c.hands[0][SpellId::ForceBack.index()] = 1;
                c.hands[0][SpellId::Blockade.index()] = 1;
            }

            // PHASE_ATTACK with all statuses + distinct offer + debt
            check_state(&base, &mut rng, "stress_attack_all");

            // WingClip on flying unit + Repeat armed
            let mut s_wc = base.clone();
            {
                let sp = s_wc.spells.as_deref_mut().unwrap();
                let st_fly = rich_defs[0].to_unit_stats();
                sp.unit_durs[c_fly as usize].apply_spell(&st_fly, SpellId::WingClip);
                sp.repeat_spell = true;
            }
            check_state(&s_wc, &mut rng, "stress_wingclip_repeat");

            // PHASE_SPAWN with distinct offer (must_pick_offer = true -> EndPhase false!)
            let mut s_spawn_distinct = base.clone();
            s_spawn_distinct.phase = PHASE_SPAWN;
            check_state(&s_spawn_distinct, &mut rng, "stress_spawn_distinct_offer");

            // PHASE_SPAWN with duplicate offer (must_pick_offer = false -> EndPhase true!)
            let mut s_spawn_dup = s_spawn_distinct.clone();
            s_spawn_dup
                .spells
                .as_deref_mut()
                .unwrap()
                .cold_mut()
                .offered = Some(OfferPool::from_pair(SpellId::Fester, SpellId::Fester));
            check_state(&s_spawn_dup, &mut rng, "stress_spawn_dup_offer");

            // PHASE_SPAWN with offered = None
            let mut s_spawn_none = s_spawn_distinct.clone();
            s_spawn_none
                .spells
                .as_deref_mut()
                .unwrap()
                .cold_mut()
                .offered = None;
            check_state(&s_spawn_none, &mut rng, "stress_spawn_no_offer");

            // PHASE_ATTACK with spawn_locked = true AND distinct offer (final_phase == true!)
            let mut s_locked_offer = base.clone();
            s_locked_offer.spawn_locked = true;
            check_state(&s_locked_offer, &mut rng, "stress_locked_distinct_offer");

            // PHASE_SPAWN with spawn_locked = true (Spawn disallowed, Buy allowed!)
            let mut s_spawn_locked = s_spawn_none.clone();
            s_spawn_locked.spawn_locked = true;
            check_state(&s_spawn_locked, &mut rng, "stress_spawn_locked");

            // PHASE_ATTACK with post_reset_same_turn = true
            let mut s_post_reset = base.clone();
            s_post_reset.post_reset_same_turn = true;
            check_state(&s_post_reset, &mut rng, "stress_attack_post_reset");

            // necro_pick_pending (partial used & full wraparound)
            let mut s_np = base.clone();
            s_np.necro_pick_pending[0] = true;
            s_np.necros_used[0] = 0b0101_0101;
            check_state(&s_np, &mut rng, "stress_necro_pick_partial");
            s_np.necros_used[0] = ALL_ADV_NECROS_WAVE3_MASK;
            check_state(&s_np, &mut rng, "stress_necro_pick_wrap");

            // Terminal states (FirstWins, SecondWins, Draw)
            for w in [1u8, 2, 3] {
                let mut s_term = base.clone();
                s_term.winner = w;
                check_state(&s_term, &mut rng, "stress_terminal");
            }

            // Classic spell-less state (both PHASE_ATTACK and PHASE_SPAWN)
            let classic_atk = Minions::apply(&Minions::initial_state(), &MinionsMove::EndPhase);
            check_state(&classic_atk, &mut rng, "stress_classic_attack");
            let classic_sp = Minions::apply(&classic_atk, &MinionsMove::EndPhase);
            check_state(&classic_sp, &mut rng, "stress_classic_spawn");
        }

        // Part B: Diverse random Full-46 Wave-6 rollouts across 20 games × up to 40 plies.
        for game_idx in 0..20u64 {
            let mut s = MinionsState::with_map_and_bid(
                (game_idx as i16 % 7) - 3,
                DEFAULT_GRAVEYARD_BB,
                0,
            )
                .with_roster(roster, [avail, avail])
                .with_spells_wave6(0x5EED_0001u64.wrapping_add(game_idx.wrapping_mul(997)));
            s.adv_necro_sel = (game_idx & 1) == 0;
            if game_idx % 4 == 0 {
                s.necro_pick_pending = [true, true];
            }

            for ply in 0..40usize {
                check_state(&s, &mut rng, "rollout_wave6");
                let lm = Minions::legal_moves(&s);
                if lm.is_empty() {
                    break;
                }
                // Bias slightly toward non-EndPhase actions early in a turn to reach rich mid-turn
                // board/spell/terrain/cycle/spawn states, while still advancing phases & turns.
                let pick = if ply % 5 != 4 {
                    let non_end: Vec<&MinionsMove> = lm
                        .iter()
                        .filter(|m| !matches!(m, MinionsMove::EndPhase))
                        .collect();
                    if !non_end.is_empty() {
                        *non_end[next_u64(&mut rng) as usize % non_end.len()]
                    } else {
                        lm[next_u64(&mut rng) as usize % lm.len()]
                    }
                } else {
                    lm[next_u64(&mut rng) as usize % lm.len()]
                };
                s = Minions::apply(&s, &pick);
            }
        }

        eprintln!(
            "is_legal_exact_parity_with_legal_moves_wave6: total_checks={total_checks} \
             (positive={positive_checks}, negative={negative_checks}, mismatches=0)"
        );
        assert!(
            total_checks >= 50_000,
            "expected >= 50,000 differential checks, got {total_checks}"
        );
    }

    #[test]
    fn bench_is_legal_vs_legal_moves_contains_wave6() {
        let defs = [
            UnitDef::new(3, 1, 2, 3, 3, 1, false, false, true, false),
            UnitDef::new(4, 2, 4, 5, 2, 1, true, false, false, false),
            UnitDef::new(5, 2, 3, 4, 2, 2, false, false, false, false).with_keywords(true, false),
            UnitDef::new(4, 1, 2, 5, 2, 1, false, true, false, true).with_ward(true),
        ];
        let roster = UnitTable::from_slice(&defs);
        let avail = roster.all_buyable_mask();

        let mut s_atk = MinionsState::with_map_and_bid(0, 0, 0)
            .with_roster(roster, [avail, avail])
            .with_spells_wave6(0xBEEF_6060);
        s_atk.cells = [0; NUM_CELLS];
        s_atk.pstate = [0; NUM_CELLS];
        s_atk.spawn_locked = false;
        s_atk.money = [9, 9];
        s_atk.reinforcements[0][0] = 3;
        s_atk.reinforcements[0][1] = 2;
        s_atk.reinforcements[0][2] = 2;

        // Populate a realistic late-game Full-46 board (~14 pieces + spells + terrains + blockade).
        let my_layout = [
            (idx(1, 1), Unit::NECROMANCER),
            (idx(2, 1), Unit::slot(0)),
            (idx(2, 2), Unit::slot(1)),
            (idx(1, 2), Unit::slot(2)),
            (idx(3, 1), Unit::slot(3)),
            (idx(1, 3), Unit::ZOMBIE),
            (idx(2, 3), Unit::ZOMBIE),
        ];
        let opp_layout = [
            (idx(5, 5), Unit::NECROMANCER),
            (idx(4, 4), Unit::slot(0)),
            (idx(3, 3), Unit::slot(1)),
            (idx(3, 2), Unit::slot(2)),
            (idx(4, 3), Unit::slot(3)),
            (idx(4, 2), Unit::ZOMBIE),
            (idx(2, 4), Unit::ZOMBIE),
        ];
        for (c, u) in my_layout {
            s_atk.cells[c as usize] = encode_cell(0, u);
        }
        for (c, u) in opp_layout {
            s_atk.cells[c as usize] = encode_cell(1, u);
        }
        {
            let sp = s_atk.spells.as_deref_mut().unwrap();
            sp.mana = 2;
            sp.terrains[TerrainKind::Firestorm.index()] = idx(0, 3);
            sp.terrains[TerrainKind::Earthquake.index()] = idx(5, 2);
            sp.blockades[1] |= bit(idx(0, 2));
            let c = sp.cold_mut();
            c.hands[0][SpellId::Portal.index()] = 1;
            c.hands[0][SpellId::Reposition.index()] = 1;
            c.hands[0][SpellId::ForceBack.index()] = 1;
            c.hands[0][SpellId::DoubleStumble.index()] = 1;
            c.hands[0][SpellId::Cleave.index()] = 1;
            c.hands[0][SpellId::RaiseZombie.index()] = 1;
            c.hands[0][SpellId::Terraform.index()] = 1;
        }
        let mut s_sp = s_atk.clone();
        s_sp.phase = PHASE_SPAWN;

        let queries: Vec<(&MinionsState, MinionsMove)> = vec![
            (&s_atk, MinionsMove::Move { from: idx(2, 1), to: idx(3, 0) }),
            (&s_atk, MinionsMove::Move { from: idx(2, 1), to: idx(3, 2) }), // illegal (occupied)
            (&s_atk, MinionsMove::Attack { from: idx(2, 2), to: idx(3, 2) }),
            (&s_atk, MinionsMove::Attack { from: idx(2, 2), to: idx(5, 5) }), // illegal (OOR)
            (&s_atk, MinionsMove::Buy(Unit::slot(0))),
            (&s_atk, MinionsMove::Buy(Unit::NECROMANCER)), // illegal
            (&s_atk, MinionsMove::EndPhase),
            (&s_sp, MinionsMove::Spawn { unit: Unit::ZOMBIE, at: idx(0, 1) }),
            (&s_sp, MinionsMove::Spawn { unit: Unit::ZOMBIE, at: idx(6, 6) }), // illegal
            (&s_sp, MinionsMove::EndPhase),
        ];

        // Verify 100% parity before timing.
        for &(st, ref mv) in &queries {
            assert_eq!(
                Minions::is_legal(st, mv),
                Minions::legal_moves(st).contains(mv)
            );
        }

        let iters_slow = 50usize;
        let t0 = Instant::now();
        let mut acc_slow = 0usize;
        for _ in 0..iters_slow {
            for &(st, ref mv) in &queries {
                acc_slow += usize::from(black_box(Minions::legal_moves(black_box(st)).contains(black_box(mv))));
            }
        }
        let slow_ns = t0.elapsed().as_nanos() as f64 / (iters_slow * queries.len()) as f64;

        let iters_fast = 5_000usize;
        let t1 = Instant::now();
        let mut acc_fast = 0usize;
        for _ in 0..iters_fast {
            for &(st, ref mv) in &queries {
                acc_fast += usize::from(black_box(Minions::is_legal(black_box(st), black_box(mv))));
            }
        }
        let fast_ns = t1.elapsed().as_nanos() as f64 / (iters_fast * queries.len()) as f64;
        assert_eq!(acc_slow * (iters_fast / iters_slow), acc_fast);

        let speedup = slow_ns / fast_ns.max(0.01);
        eprintln!(
            "bench_is_legal_vs_legal_moves_contains_wave6: \
             legal_moves().contains()={slow_ns:.1} ns/call, \
             is_legal()={fast_ns:.1} ns/call, speedup={speedup:.1}x"
        );
        #[cfg(not(debug_assertions))]
        assert!(
            speedup > 20.0,
            "expected is_legal to be >20x faster than legal_moves().contains(), got {speedup:.1}x"
        );
    }

    #[test]
    fn w22_stats_fast_paths_bit_exact_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x22_57A75);
        let dur_spells = [
            SpellId::Shield,
            SpellId::Protection,
            SpellId::Persistent,
            SpellId::Weaken,
            SpellId::Nerf,
            SpellId::RayOfEnfeeblement,
            SpellId::FreezeRay,
            SpellId::Lumbering,
            SpellId::Shackle,
            SpellId::WingClip,
            SpellId::Taunt,
            SpellId::Sticky,
            SpellId::Absorb,
            SpellId::Undying,
            SpellId::SoulCatcher,
            SpellId::ImpendingDoom,
        ];
        let defs = [
            CLASSIC_SKELETON,
            CLASSIC_SERPENT,
            CLASSIC_WARG,
            CLASSIC_GHOST,
            CAT_SORCERER,
            CAT_GARGOYLE,
        ];
        let table = UnitTable::from_slice(&defs);
        let avail = (1u32 << 1) | (((1u32 << defs.len()) - 1) << 2);

        let mut total_cells_checked = 0usize;
        for trial in 0..200usize {
            let mut s = Minions::initial_state().with_roster(table, [avail, avail]);
            if trial % 5 != 0 {
                s = s.with_spells_empty_hands(FULL_46_SPELL_MASK, false, trial as u64);
            }
            s.necros[0] = ADV_NECROS_FULL[rng.gen_range(0..ADV_NECROS_FULL.len())];
            s.necros[1] = ADV_NECROS_FULL[rng.gen_range(0..ADV_NECROS_FULL.len())];

            for _ in 0..16 {
                let c = rng.gen_range(0..NUM_CELLS as u8);
                if s.cells[c as usize] != 0 {
                    continue;
                }
                let sd = u8::from(rng.gen_bool(0.5));
                let u = match rng.gen_range(0..7) {
                    0 => Unit::ZOMBIE,
                    1 => Unit::slot(0),
                    2 => Unit::slot(1),
                    3 => Unit::slot(2),
                    4 => Unit::slot(3),
                    5 => Unit::slot(4),
                    _ => Unit::slot(5),
                };
                s.cells[c as usize] = encode_cell(sd, u);
                let flags = rng.gen_range(0u8..8);
                let dmg = rng.gen_range(0u8..6);
                s.pstate[c as usize] = flags | (dmg << 3);
            }
            if s.spells_enabled {
                let any_dur = trial % 3 != 0;
                if any_dur {
                    for c in 0..NUM_CELLS as u8 {
                        if let Some((sd, u)) = s.piece_at(c) {
                            let base_st = s.stats_for(sd, u);
                            let n_casts = rng.gen_range(0..=3);
                            for _ in 0..n_casts {
                                let sp_id = dur_spells[rng.gen_range(0..dur_spells.len())];
                                if let Some(sp) = s.spells.as_deref_mut() {
                                    sp.unit_durs[c as usize].apply_spell(&base_st, sp_id);
                                    sp.has_any_dur = true;
                                }
                            }
                        }
                    }
                }
                if rng.gen_bool(0.35) {
                    let mut grant = 0 as Bb;
                    for c in cells(s.side_bb(0)) {
                        if rng.gen_bool(0.2) {
                            grant |= bit(c);
                        }
                    }
                    if let Some(sp) = s.spells.as_deref_mut() {
                        sp.turn_spawn_grant = grant;
                    }
                }
            }

            let staying_enemies = s.side_bb(1) & rng.gen::<u128>();
            for c in 0..NUM_CELLS as u8 {
                let Some((sd, u)) = s.piece_at(c) else {
                    // Check `remaining_attack_capacity` on empty cells as well.
                    let cap = s.remaining_attack_capacity(c, Unit::slot(4));
                    let p = s.pstate[c as usize];
                    let base_st = s.stats_for(s.side, Unit::slot(4));
                    let exp_cap = if (p & EXHAUSTED != 0) || (base_st.lumbering && p & MOVED != 0) {
                        0
                    } else {
                        match base_st.attack {
                            Attack::Damage(0) => 0,
                            Attack::Damage(d) if base_st.flurry => d.saturating_sub((p & 0xF8) >> 3),
                            Attack::Damage(_) => u8::from(p & ATTACKED == 0),
                            Attack::Unsummon(k) if k > 1 => k.saturating_sub((p & 0xF8) >> 3),
                            Attack::Unsummon(_) => u8::from(p & ATTACKED == 0),
                        }
                    };
                    assert_eq!(cap, exp_cap, "trial={trial} empty cell={c}");
                    continue;
                };
                total_cells_checked += 1;

                // Naive reference `unsticky_stats_at` + `effective_stats_at`.
                let mut ref_unsticky = if u == Unit::NECROMANCER {
                    s.necros[sd as usize].to_unit_stats()
                } else {
                    s.roster.non_necro_stats(u)
                };
                if s.spells_enabled {
                    if let Some(sp) = s.spells.as_deref() {
                        let dur = sp.unit_durs[c as usize];
                        if dur != UnitDur::EMPTY {
                            ref_unsticky = dur.apply_to(ref_unsticky);
                        }
                        if has(sp.turn_spawn_grant, c) {
                            ref_unsticky.spawn = true;
                        }
                    }
                }
                let ref_adj_sticky = s.spells_enabled
                    && s.spells.as_deref().is_some_and(|sp| {
                        cells(dilate(bit(c)) & s.side_bb(1 - sd))
                            .any(|nb| sp.unit_durs[nb as usize].has_sticky())
                    });
                let mut ref_eff = ref_unsticky;
                if !ref_eff.necromancer && ref_adj_sticky {
                    ref_eff.speed = 0;
                }

                let got_unsticky = s.unsticky_stats_at(c);
                let got_eff = s.effective_stats_at(c);
                assert_eq!(got_unsticky, ref_unsticky, "trial={trial} cell={c} unsticky");
                assert_eq!(got_eff, ref_eff, "trial={trial} cell={c} eff");
                assert_eq!(s.has_adjacent_enemy_sticky(c, sd), ref_adj_sticky);
                assert_eq!(s.effective_ward_at(c), ref_eff.ward);
                assert_eq!(s.effective_defense_at(c), ref_eff.defense);
                assert_eq!(s.effective_persistent_at(c), ref_eff.persistent);

                // Check `post_fates_move_stats_at`.
                let mut ref_pf = ref_unsticky;
                if s.spells_enabled && !ref_pf.necromancer {
                    if let Some(sp) = s.spells.as_deref() {
                        if cells(dilate(bit(c)) & staying_enemies).any(|nb| {
                            let d = sp.unit_durs[nb as usize];
                            d.has_sticky() && !d.has_undying()
                        }) {
                            ref_pf.speed = 0;
                        }
                    }
                }
                assert_eq!(s.post_fates_move_stats_at(c, staying_enemies), ref_pf);

                // Check `remaining_attack_capacity` & `can_attack_with_stats`.
                let p = s.pstate[c as usize];
                let ref_cap = if (p & EXHAUSTED != 0) || (ref_eff.lumbering && p & MOVED != 0) {
                    0
                } else {
                    match ref_eff.attack {
                        Attack::Damage(0) => 0,
                        Attack::Damage(d) if ref_eff.flurry => d.saturating_sub((p & 0xF8) >> 3),
                        Attack::Damage(_) => u8::from(p & ATTACKED == 0),
                        Attack::Unsummon(k) if k > 1 => k.saturating_sub((p & 0xF8) >> 3),
                        Attack::Unsummon(_) => u8::from(p & ATTACKED == 0),
                    }
                };
                assert_eq!(s.remaining_attack_capacity(c, u), ref_cap);
                assert_eq!(s.can_attack_with_stats(c, &got_unsticky), ref_cap > 0);

                // Check `taunt_allows` against every neighbor.
                for &nb in &NEIGHBORS[c as usize] {
                    if nb == NO_CELL {
                        continue;
                    }
                    let ref_taunt = if !s.spells_enabled || ref_eff.necromancer {
                        true
                    } else if let Some(sp) = s.spells.as_deref() {
                        let mut taunters = 0 as Bb;
                        for x in cells(dilate(bit(c)) & s.side_bb(1 - sd)) {
                            if sp.unit_durs[x as usize].has_taunt() {
                                taunters |= bit(x);
                            }
                        }
                        taunters == 0 || has(taunters, nb)
                    } else {
                        true
                    };
                    assert_eq!(s.taunt_allows(c, nb), ref_taunt);
                }
            }
        }
        assert!(total_cells_checked >= 2_500);

        // Quick microbench timing on a spell-enabled board with active durations.
        let mut bench_s = Minions::initial_state()
            .with_roster(table, [avail, avail])
            .with_spells_empty_hands(FULL_46_SPELL_MASK, false, 42);
        let occupied: Vec<(u8, Unit)> = cells(bench_s.side_bb(0) | bench_s.side_bb(1))
            .map(|c| (c, bench_s.piece_at(c).unwrap().1))
            .collect();
        let c0 = occupied[0].0;
        let st0 = bench_s.stats_for(0, occupied[0].1);
        if let Some(sp) = bench_s.spells.as_deref_mut() {
            sp.unit_durs[c0 as usize].apply_spell(&st0, SpellId::Shield);
            sp.has_any_dur = true;
        }
        let reps = 20_000usize;
        let t0 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..reps {
            for &(c, _) in &occupied {
                acc = acc.wrapping_add(u64::from(black_box(bench_s.unsticky_stats_at(black_box(c))).defense));
            }
        }
        let unsticky_ns = t0.elapsed().as_nanos() as f64 / (reps * occupied.len()) as f64;

        let t1 = Instant::now();
        for _ in 0..reps {
            for &(c, _) in &occupied {
                acc = acc.wrapping_add(u64::from(black_box(bench_s.effective_ward_at(black_box(c)))));
            }
        }
        let ward_ns = t1.elapsed().as_nanos() as f64 / (reps * occupied.len()) as f64;

        let t2 = Instant::now();
        for _ in 0..reps {
            for &(c, u) in &occupied {
                acc = acc.wrapping_add(u64::from(black_box(bench_s.remaining_attack_capacity(black_box(c), black_box(u)))));
            }
        }
        let cap_ns = t2.elapsed().as_nanos() as f64 / (reps * occupied.len()) as f64;
        black_box(acc);
        eprintln!(
            "w22_stats_bench (has_any_dur=true): unsticky_stats_at={unsticky_ns:.2} ns/call, \
             effective_ward_at={ward_ns:.2} ns/call, remaining_attack_capacity={cap_ns:.2} ns/call"
        );
    }

    #[test]
    fn w26_effective_stats_12k_diff_and_bench() {
        let defs = [
            UnitDef::new(2, 1, 1, 2, 1, 1, false, false, false, false),
            UnitDef::new(4, 2, 2, 4, 2, 1, true, false, false, false),
            UnitDef::new(4, 2, 3, 4, 1, 2, false, true, false, false),
            UnitDef::new(5, 2, 3, 5, 2, 1, false, false, true, false),
            UnitDef::new_unsummon(5, 2, 3, 2, 2, false, false, true, false),
            CAT_SORCERER,
            UnitDef::new(3, 1, 0, 3, 1, 1, false, false, false, false),
        ];
        let table = UnitTable::from_slice(&defs);
        let avail = table.all_buyable_mask();
        let all_durs = [
            SpellId::Shield,
            SpellId::Protection,
            SpellId::Persistent,
            SpellId::Weaken,
            SpellId::FreezeRay,
            SpellId::Shackle,
            SpellId::WingClip,
            SpellId::Taunt,
            SpellId::Sticky,
            SpellId::Absorb,
            SpellId::Undying,
            SpellId::SoulCatcher,
            SpellId::ImpendingDoom,
        ];
        let necros = [NECRO_BASIC, NECRO_MANA, NECRO_TERRAIN, NECRO_ARCANE];

        let mut rng = ChaCha8Rng::seed_from_u64(0x26E5_7A75_u64);
        let mut cells_checked = 0usize;
        let mut empty_cap_checked = 0usize;

        for trial in 0..1_200usize {
            let mut s = MinionsState::with_bid(0).with_roster(table, [avail, avail]);
            s.cells = [0; NUM_CELLS];
            s.pstate = [0; NUM_CELLS];
            s.necros = [
                necros[rng.gen_range(0..necros.len())],
                necros[rng.gen_range(0..necros.len())],
            ];
            s.side = rng.gen_range(0..2);
            s.phase = PHASE_ATTACK;
            s.water = 0;
            for _ in 0..rng.gen_range(0..6) {
                s.water |= bit(rng.gen_range(0..NUM_CELLS as u8));
            }
            let spells_on = trial % 10 != 0;
            if spells_on {
                s = s.with_spells_empty_hands(FULL_46_SPELL_MASK, false, trial as u64 + 17);
            }
            let mut used = 0 as Bb;
            let mut place_one =
                |rng: &mut ChaCha8Rng, s: &mut MinionsState, sd: u8, u: Unit| -> u8 {
                    loop {
                        let c = rng.gen_range(0..NUM_CELLS as u8);
                        if !has(used, c) {
                            used |= bit(c);
                            s.cells[c as usize] = encode_cell(sd, u);
                            let mut p = 0u8;
                            if rng.gen_range(0..5) == 0 {
                                p |= EXHAUSTED;
                            }
                            if rng.gen_range(0..3) == 0 {
                                p |= MOVED;
                            }
                            if rng.gen_range(0..3) == 0 {
                                p |= ATTACKED;
                            }
                            let spent = rng.gen_range(0..4u8);
                            p |= spent << 3;
                            s.pstate[c as usize] = p;
                            return c;
                        }
                    }
                };
            place_one(&mut rng, &mut s, 0, Unit::NECROMANCER);
            place_one(&mut rng, &mut s, 1, Unit::NECROMANCER);
            for _ in 0..rng.gen_range(8..14) {
                let sd = rng.gen_range(0..2);
                let u = Unit::slot(rng.gen_range(0..defs.len() as u8));
                place_one(&mut rng, &mut s, sd, u);
            }
            if spells_on {
                let mut cell_base_stats = Vec::new();
                for c in cells(used) {
                    let (sd, u) = s.piece_at(c).unwrap();
                    cell_base_stats.push((c, s.stats_for(sd, u)));
                }
                if let Some(sp) = s.spells.as_deref_mut() {
                    // Add terrains & blockades.
                    for ti in 0..4 {
                        if rng.gen_range(0..4) == 0 {
                            sp.terrains[ti] = rng.gen_range(0..NUM_CELLS as u8);
                        }
                    }
                    if rng.gen_range(0..3) == 0 {
                        sp.blockades[rng.gen_range(0..2)] |=
                            bit(rng.gen_range(0..NUM_CELLS as u8));
                    }
                    // Apply random durations/banners + spawn grants.
                    if rng.gen_range(0..6) != 0 {
                        for (c, base_st) in cell_base_stats {
                            if !base_st.necromancer && rng.gen_range(0..3) == 0 {
                                let k = rng.gen_range(1..=3);
                                for _ in 0..k {
                                    let sp_id = all_durs[rng.gen_range(0..all_durs.len())];
                                    sp.unit_durs[c as usize].apply_spell(&base_st, sp_id);
                                    sp.has_any_dur = true;
                                }
                            }
                            if rng.gen_range(0..7) == 0 {
                                sp.turn_spawn_grant |= bit(c);
                            }
                        }
                    }
                }
            }

            let staying_enemies = s.side_bb(1 - s.side);
            for c in 0..NUM_CELLS as u8 {
                let Some((sd, u)) = s.piece_at(c) else {
                    if empty_cap_checked < 4_000 {
                        let probe_u = Unit::slot(rng.gen_range(0..defs.len() as u8));
                        let p = s.pstate[c as usize];
                        let base_st = s.stats_for(s.side, probe_u);
                        let exp_cap =
                            if (p & EXHAUSTED != 0) || (base_st.lumbering && p & MOVED != 0) {
                                0
                            } else {
                                match base_st.attack {
                                    Attack::Damage(0) => 0,
                                    Attack::Damage(d) if base_st.flurry => {
                                        d.saturating_sub((p & 0xF8) >> 3)
                                    }
                                    Attack::Damage(_) => u8::from(p & ATTACKED == 0),
                                    Attack::Unsummon(k) if k > 1 => {
                                        k.saturating_sub((p & 0xF8) >> 3)
                                    }
                                    Attack::Unsummon(_) => u8::from(p & ATTACKED == 0),
                                }
                            };
                        assert_eq!(s.remaining_attack_capacity(c, probe_u), exp_cap);
                        empty_cap_checked += 1;
                    }
                    continue;
                };
                cells_checked += 1;

                // Naive reference computation (independent of fast-paths).
                let mut ref_unsticky = if u == Unit::NECROMANCER {
                    s.necros[sd as usize].to_unit_stats()
                } else {
                    s.roster.non_necro_stats(u)
                };
                if s.spells_enabled {
                    if let Some(sp) = s.spells.as_deref() {
                        let dur = sp.unit_durs[c as usize];
                        if dur != UnitDur::EMPTY {
                            ref_unsticky = dur.apply_to(ref_unsticky);
                        }
                        if has(sp.turn_spawn_grant, c) {
                            ref_unsticky.spawn = true;
                        }
                    }
                }
                let ref_adj_sticky = s.spells_enabled
                    && s.spells.as_deref().is_some_and(|sp| {
                        cells(dilate(bit(c)) & s.side_bb(1 - sd))
                            .any(|nb| sp.unit_durs[nb as usize].has_sticky())
                    });
                let mut ref_eff = ref_unsticky;
                if !ref_eff.necromancer && ref_adj_sticky {
                    ref_eff.speed = 0;
                }

                assert_eq!(s.unsticky_stats_at(c), ref_unsticky, "trial={trial} cell={c}");
                assert_eq!(s.effective_stats_at(c), ref_eff, "trial={trial} cell={c}");
                assert_eq!(s.effective_ward_at(c), ref_eff.ward);
                assert_eq!(s.effective_defense_at(c), ref_eff.defense);
                assert_eq!(s.effective_persistent_at(c), ref_eff.persistent);
                assert_eq!(s.has_adjacent_enemy_sticky(c, sd), ref_adj_sticky);

                let p = s.pstate[c as usize];
                let ref_cap = if (p & EXHAUSTED != 0) || (ref_eff.lumbering && p & MOVED != 0) {
                    0
                } else {
                    match ref_eff.attack {
                        Attack::Damage(0) => 0,
                        Attack::Damage(d) if ref_eff.flurry => d.saturating_sub((p & 0xF8) >> 3),
                        Attack::Damage(_) => u8::from(p & ATTACKED == 0),
                        Attack::Unsummon(k) if k > 1 => k.saturating_sub((p & 0xF8) >> 3),
                        Attack::Unsummon(_) => u8::from(p & ATTACKED == 0),
                    }
                };
                assert_eq!(s.remaining_attack_capacity(c, u), ref_cap);
                assert_eq!(s.can_attack_with_stats(c, &ref_unsticky), ref_cap > 0);

                for &nb in &NEIGHBORS[c as usize] {
                    if nb == NO_CELL {
                        continue;
                    }
                    let ref_taunt = if !s.spells_enabled || ref_eff.necromancer {
                        true
                    } else if let Some(sp) = s.spells.as_deref() {
                        let mut taunters = 0 as Bb;
                        for x in cells(dilate(bit(c)) & s.side_bb(1 - sd)) {
                            if sp.unit_durs[x as usize].has_taunt() {
                                taunters |= bit(x);
                            }
                        }
                        taunters == 0 || has(taunters, nb)
                    } else {
                        true
                    };
                    assert_eq!(s.taunt_allows(c, nb), ref_taunt);
                }
                let _ = staying_enemies;
            }
        }
        assert!(cells_checked >= 12_000, "checked {cells_checked} cells");

        // Microbench: legacy durs-first sticky scan vs new cells-first `effective_stats_at` +
        // `unsticky_stats_at` + `remaining_attack_capacity` (fresh & attacked).
        let mut bench_s = Minions::initial_state()
            .with_roster(table, [avail, avail])
            .with_spells_empty_hands(FULL_46_SPELL_MASK, false, 77);
        let occupied: Vec<(u8, Unit)> = cells(bench_s.side_bb(0) | bench_s.side_bb(1))
            .map(|c| (c, bench_s.piece_at(c).unwrap().1))
            .collect();
        let c0 = occupied[0].0;
        let st0 = bench_s.stats_for(0, occupied[0].1);
        if let Some(sp) = bench_s.spells.as_deref_mut() {
            sp.unit_durs[c0 as usize].apply_spell(&st0, SpellId::Shield);
            sp.has_any_dur = true;
        }
        let mut bench_atk = bench_s.clone();
        for &(c, _) in &occupied {
            bench_atk.pstate[c as usize] |= ATTACKED;
        }
        let reps = 40_000usize;
        let n_calls = (reps * occupied.len()) as f64;
        let mut acc = 0u64;

        let t_eff = Instant::now();
        for _ in 0..reps {
            for &(c, _) in &occupied {
                acc = acc.wrapping_add(u64::from(black_box(bench_s.effective_stats_at(black_box(c))).speed));
            }
        }
        let eff_ns = t_eff.elapsed().as_nanos() as f64 / n_calls;

        let t_uns = Instant::now();
        for _ in 0..reps {
            for &(c, _) in &occupied {
                acc = acc.wrapping_add(u64::from(black_box(bench_s.unsticky_stats_at(black_box(c))).defense));
            }
        }
        let uns_ns = t_uns.elapsed().as_nanos() as f64 / n_calls;

        let t_cap0 = Instant::now();
        for _ in 0..reps {
            for &(c, u) in &occupied {
                acc = acc.wrapping_add(u64::from(black_box(bench_s.remaining_attack_capacity(black_box(c), black_box(u)))));
            }
        }
        let cap0_ns = t_cap0.elapsed().as_nanos() as f64 / n_calls;

        let t_cap_atk = Instant::now();
        for _ in 0..reps {
            for &(c, u) in &occupied {
                acc = acc.wrapping_add(u64::from(black_box(bench_atk.remaining_attack_capacity(black_box(c), black_box(u)))));
            }
        }
        let cap_atk_ns = t_cap_atk.elapsed().as_nanos() as f64 / n_calls;
        black_box(acc);

        eprintln!(
            "[w26_stats_12k] cells_checked={cells_checked} empty_checked={empty_cap_checked} mismatches=0 | \
             effective_stats_at={eff_ns:.2} ns, unsticky_stats_at={uns_ns:.2} ns, \
             rem_cap(fresh)={cap0_ns:.2} ns, rem_cap(attacked)={cap_atk_ns:.2} ns"
        );
    }

    /// Wave 30 Track 3 differential test + microbench:
    /// proves `MinionsState::apply_in_place` and `MinionsState::clone_from` are 100% bit-exact
    /// with `Minions::apply` across `>= 10,000` moves/turns covering classic play, cycles,
    /// exiles, PickNecro, Resign, and ALL 46 spells, while preserving `Arc<SpellColdState>` CoW!
    #[test]
    fn w30_apply_in_place_bit_exact_and_cow_10k() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x30_73_a991_e10c);
        let mut total_moves = 0usize;
        let mut spell_seen = [false; NUM_SPELLS];
        let mut scratch = MinionsState::default();

        let check_move = |s: &MinionsState,
                          mv: &MinionsMove,
                          scratch: &mut MinionsState,
                          total_moves: &mut usize| {
            let base_bytes = Minions::encode_state(s);
            let expected = Minions::apply(s, mv);
            let expected_bytes = Minions::encode_state(&expected);

            // 1. Fresh clone -> apply_in_place (tests shared Arc<SpellColdState> CoW).
            let mut got = s.clone();
            got.apply_in_place(mv);
            assert_eq!(got, expected, "apply_in_place state mismatch on {mv:?}");
            assert_eq!(
                Minions::encode_state(&got),
                expected_bytes,
                "apply_in_place wire mismatch on {mv:?}"
            );
            // Source state `s` (and its shared `Arc<SpellColdState>`) must remain 100% untouched!
            assert_eq!(
                Minions::encode_state(s),
                base_bytes,
                "apply_in_place mutated shared source state on {mv:?}"
            );

            // 2. Reused scratch via `clone_from` -> `apply_in_place` (tests Box/Arc reuse).
            scratch.clone_from(s);
            assert_eq!(
                Minions::encode_state(scratch),
                base_bytes,
                "clone_from mismatch before {mv:?}"
            );
            scratch.apply_in_place(mv);
            assert_eq!(
                *scratch, expected,
                "clone_from + apply_in_place mismatch on {mv:?}"
            );
            assert_eq!(
                Minions::encode_state(scratch),
                expected_bytes,
                "clone_from + apply_in_place wire mismatch on {mv:?}"
            );
            assert_eq!(
                Minions::encode_state(s),
                base_bytes,
                "clone_from + apply_in_place mutated source state on {mv:?}"
            );
            *total_moves += 1;
            expected
        };

        // Part A: Explicit coverage of ALL 46 spells + DiscardSpell + PickSpell + SpawnTerrain + Cycle.
        {
            let grunt = UnitDef::new(2, 1, 2, 4, 2, 1, false, false, false, false);
            let archer = UnitDef::new(2, 1, 2, 3, 1, 2, false, false, false, false);
            let flyer = UnitDef::new(3, 1, 2, 3, 2, 1, false, true, false, false);
            let mut raw = [grunt; MAX_ROSTER_SLOTS];
            raw[1] = archer;
            raw[2] = flyer;
            let roster = UnitTable::intern(&raw);
            let avail = roster.all_buyable_mask();

            for spell_idx in 0..NUM_SPELLS {
                let sp_id = SpellId::from_u8(spell_idx as u8).expect("valid SpellId");
                let mut s = MinionsState::with_bid(0)
                    .with_roster(roster, [avail, avail])
                    .with_spells_empty_hands(FULL_46_SPELL_MASK, true, 1000 + spell_idx as u64);
                s.cells = [0; NUM_CELLS];
                s.pstate = [0; NUM_CELLS];
                s.side = 0;
                s.phase = PHASE_ATTACK;
                s.turn = 3;
                s.spawn_locked = false;
                s.money = [10, 10];
                s.reinforcements[0][0] = 2;
                s.reinforcements[0][1] = 2;
                let n0 = idx(2, 2);
                let f1 = idx(3, 2);
                let f2 = idx(3, 3);
                let e1 = idx(2, 3);
                let e2 = idx(4, 3);
                let n1 = idx(7, 7);
                s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
                s.cells[f1 as usize] = encode_cell(0, Unit::slot(0));
                s.cells[f2 as usize] = encode_cell(0, Unit::slot(1));
                s.cells[e1 as usize] = encode_cell(1, Unit::slot(0));
                s.cells[e2 as usize] = encode_cell(1, Unit::slot(2));
                s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
                // Mark n0 and f2 as attacked so UnholyMight / Retreat / Cat 1c are legal;
                // damage e1/e2 so B1/Cat2a/Doom spells are legal.
                s.pstate[n0 as usize] |= ATTACKED;
                s.pstate[f2 as usize] |= ATTACKED;
                s.set_damage_on(e1, 1);
                s.set_damage_on(e2, 1);
                if let Some(sp) = s.spells.as_deref_mut() {
                    sp.mana = 8;
                    sp.terrains[TerrainKind::Firestorm.index()] = idx(5, 5);
                    sp.terrains[TerrainKind::Flood.index()] = idx(6, 5);
                    let cold = sp.cold_mut();
                    cold.hands[0][spell_idx] = 2;
                    cold.hands[0][SpellId::Repeat.index()] =
                        cold.hands[0][SpellId::Repeat.index()].max(1);
                    cold.offered = Some(OfferPool::from_pair(SpellId::Shield, SpellId::Weaken));
                }

                // Test legal moves containing this spell in attack phase and spawn phase.
                for phase_step in 0..2 {
                    let mut st = s.clone();
                    if phase_step == 1 {
                        st.phase = PHASE_SPAWN;
                    }
                    for mv in Minions::legal_moves(&st) {
                        let matches_sp = match mv {
                            MinionsMove::CastSpell { spell, .. }
                            | MinionsMove::CastSpell2 { spell, .. }
                            | MinionsMove::CastSpell3 { spell, .. } => spell == sp_id,
                            _ => false,
                        };
                        if matches_sp {
                            spell_seen[spell_idx] = true;
                            let _ = check_move(&st, &mv, &mut scratch, &mut total_moves);
                            // Also test with Repeat pre-armed!
                            let mut st_rep = st.clone();
                            if let Some(sp) = st_rep.spells.as_deref_mut() {
                                sp.repeat_spell = true;
                            }
                            if Minions::is_legal(&st_rep, &mv) {
                                let _ = check_move(&st_rep, &mv, &mut scratch, &mut total_moves);
                            }
                            break;
                        }
                    }
                    if spell_seen[spell_idx] {
                        break;
                    }
                }
                // Test DiscardSpell on non-cantrips, PickSpell in spawn phase, and Cycle with spells!
                if !sp_id.is_cantrip() {
                    let dmv = MinionsMove::DiscardSpell { spell: sp_id };
                    if Minions::is_legal(&s, &dmv) {
                        let _ = check_move(&s, &dmv, &mut scratch, &mut total_moves);
                    }
                }
                let mut s_sp = s.clone();
                s_sp.phase = PHASE_SPAWN;
                for pick in [0u8, 1u8] {
                    let pmv = MinionsMove::PickSpell { idx: pick };
                    if Minions::is_legal(&s_sp, &pmv) {
                        let _ = check_move(&s_sp, &pmv, &mut scratch, &mut total_moves);
                    }
                }
                // Test 2-unit Cycle with unit_durs + spawn_grants + turn_spawn_grant!
                let mut s_cyc = s.clone();
                s_cyc.pstate[f2 as usize] = 0;
                if let Some(sp) = s_cyc.spells.as_deref_mut() {
                    sp.turn_spawn_grant |= bit(f1);
                    let _ = sp.push_spawn_grant(f1, 1);
                    sp.unit_durs[f1 as usize].apply_spell(&grunt.to_unit_stats(), SpellId::Shield);
                    sp.has_any_dur = true;
                }
                let cmv = MinionsMove::cycle(&[f1, f2]);
                if Minions::is_legal(&s_cyc, &cmv) {
                    let _ = check_move(&s_cyc, &cmv, &mut scratch, &mut total_moves);
                }
            }
            for (i, &seen) in spell_seen.iter().enumerate() {
                let sp_id = SpellId::from_u8(i as u8).unwrap();
                assert!(seen, "spell {sp_id:?} (idx {i}) was not exercised");
            }
        }

        // Part B: >= 10,000 random legal moves across classic + Full-46 spell games (incl. multi-turn,
        // EndPhase, Buy, Spawn, Move, Attack, AttackSplit, Exile, CastSpell*, DiscardSpell, PickSpell).
        let mut game_idx = 0u64;
        while total_moves < 10_500 {
            game_idx += 1;
            let spells_on = (game_idx % 5) != 0;
            let mut s = if spells_on {
                MinionsState::with_bid(0).with_spells(
                    FULL_46_SPELL_MASK,
                    (game_idx & 1) == 0,
                    0x5EED_0000 + game_idx,
                )
            } else {
                Minions::initial_state()
            };
            // Seed extra hands & mana on half the spell games so combat/disp/terrain spells fire heavily.
            if spells_on && (game_idx % 2) == 0 {
                if let Some(sp) = s.spells.as_deref_mut() {
                    sp.mana = rng.gen_range(0..=5);
                    let c = sp.cold_mut();
                    for _ in 0..4 {
                        let k = rng.gen_range(0..NUM_SPELLS);
                        c.hands[0][k] = c.hands[0][k].saturating_add(1);
                        let k2 = rng.gen_range(0..NUM_SPELLS);
                        c.hands[1][k2] = c.hands[1][k2].saturating_add(1);
                    }
                }
            }
            for _step in 0..160 {
                if s.winner != 0 || total_moves >= 10_500 {
                    break;
                }
                let mvs = Minions::legal_moves(&s);
                if mvs.is_empty() {
                    break;
                }
                let mv = mvs[rng.gen_range(0..mvs.len())];
                s = check_move(&s, &mv, &mut scratch, &mut total_moves);
            }
        }
        assert!(total_moves >= 10_000);

        // Microbench: 10-move replay loop on a spell-enabled state (`Minions::apply` vs `apply_in_place`).
        let bench_base = MinionsState::with_bid(0).with_spells(FULL_46_SPELL_MASK, true, 42);
        let mut bench_seq: Vec<MinionsMove> = Vec::new();
        {
            let mut st = bench_base.clone();
            for _ in 0..10 {
                let mvs = Minions::legal_moves(&st);
                let mv = mvs
                    .iter()
                    .copied()
                    .find(|m| !matches!(m, MinionsMove::EndPhase | MinionsMove::Resign))
                    .unwrap_or(MinionsMove::EndPhase);
                st.apply_in_place(&mv);
                bench_seq.push(mv);
            }
        }
        let reps = 2_000usize;
        let t_old = Instant::now();
        let mut acc = 0u64;
        for _ in 0..reps {
            let mut s = bench_base.clone();
            for mv in &bench_seq {
                s = Minions::apply(&s, mv);
            }
            acc = acc.wrapping_add(u64::from(black_box(s.ply)));
        }
        let old_ns = t_old.elapsed().as_nanos() as f64;

        let t_new = Instant::now();
        let mut s_reuse = bench_base.clone();
        for _ in 0..reps {
            s_reuse.clone_from(&bench_base);
            for mv in &bench_seq {
                s_reuse.apply_in_place(mv);
            }
            acc = acc.wrapping_add(u64::from(black_box(s_reuse.ply)));
        }
        let new_ns = t_new.elapsed().as_nanos() as f64;
        black_box(acc);
        eprintln!(
            "[w30_apply_in_place_10k] moves_checked={total_moves} all_46_spells=ok | \
             10-move replay: apply={:.0}ns vs apply_in_place={:.0}ns ({:.2}x speedup)",
            old_ns / reps as f64,
            new_ns / reps as f64,
            old_ns / new_ns.max(1.0)
        );
    }

    #[test]
    fn w38_game_hotspots_diff_and_bench() {
        let defs = [
            CLASSIC_SKELETON,
            CLASSIC_SERPENT,
            CLASSIC_WARG,
            CLASSIC_GHOST.with_ward(true),
            CAT_SORCERER,
            CAT_GARGOYLE.with_ward(true),
            UnitDef::new(4, 2, 3, 4, 2, 2, false, false, false, false).with_keywords(true, true),
        ];
        let table = UnitTable::from_slice(&defs);
        let avail = table.all_buyable_mask();
        let all_durs = [
            SpellId::Shield,
            SpellId::Protection,
            SpellId::Persistent,
            SpellId::Weaken,
            SpellId::Nerf,
            SpellId::RayOfEnfeeblement,
            SpellId::FreezeRay,
            SpellId::Lumbering,
            SpellId::Shackle,
            SpellId::WingClip,
            SpellId::Taunt,
            SpellId::Sticky,
            SpellId::Absorb,
            SpellId::Undying,
            SpellId::SoulCatcher,
            SpellId::ImpendingDoom,
        ];

        let mut rng = ChaCha8Rng::seed_from_u64(0x38_6A3E_7E57_u64);

        // 1. Differential parity across 600 randomized board10 states (spell-less, has_any_dur=false,
        //    has_any_dur=true with all durations/auras/terrains/blockades/spawn grants/crit/last_atk).
        let mut checked_states = 0usize;
        let mut checked_moves = 0usize;
        for trial in 0..600usize {
            let spells_on = (trial % 6) != 0;
            let want_durs = spells_on && (trial % 3) != 0;
            let n0 = if trial % 4 == 0 {
                NECRO_BASIC
            } else {
                ADV_NECROS_FULL[rng.gen_range(0..ADV_NECROS_FULL.len())]
            };
            let n1 = if trial % 5 == 0 {
                NECRO_BASIC
            } else {
                ADV_NECROS_FULL[rng.gen_range(0..ADV_NECROS_FULL.len())]
            };
            let mut s = MinionsState::with_bid(rng.gen_range(-3..=5))
                .with_roster(table, [avail, avail])
                .with_necros([n0, n1]);
            if spells_on {
                s = s.with_spells(FULL_46_SPELL_MASK, (trial & 1) == 0, 0x9000 + trial as u64);
            }
            s.cells = [0; NUM_CELLS];
            s.pstate = [0; NUM_CELLS];
            s.side = (trial & 1) as u8;
            s.phase = if trial % 3 == 0 { PHASE_SPAWN } else { PHASE_ATTACK };
            s.spawn_locked = false;
            s.turn = rng.gen_range(1..12);
            s.money = [rng.gen_range(0..=15), rng.gen_range(0..=15)];
            for sd in 0..2 {
                for slot in 0..=defs.len() {
                    s.reinforcements[sd][slot] = rng.gen_range(0..=2);
                }
            }
            // Place both necromancers + 10..16 units.
            let nc0 = rng.gen_range(0..NUM_CELLS as u8);
            let mut nc1 = rng.gen_range(0..NUM_CELLS as u8);
            while nc1 == nc0 {
                nc1 = rng.gen_range(0..NUM_CELLS as u8);
            }
            s.cells[nc0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[nc1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let n_units = rng.gen_range(10..=16);
            for _ in 0..n_units {
                let c = rng.gen_range(0..NUM_CELLS as u8);
                if s.cells[c as usize] != 0 {
                    continue;
                }
                let sd = rng.gen_range(0..2u8);
                let u = if rng.gen_range(0..4) == 0 {
                    Unit::ZOMBIE
                } else {
                    Unit::slot(rng.gen_range(0..defs.len() as u8))
                };
                s.cells[c as usize] = encode_cell(sd, u);
                if sd == s.side {
                    let mut p = 0u8;
                    if rng.gen_range(0..4) == 0 {
                        p |= MOVED;
                    }
                    if rng.gen_range(0..4) == 0 {
                        p |= ATTACKED;
                    }
                    if rng.gen_range(0..8) == 0 {
                        p |= EXHAUSTED;
                    }
                    if s.unit_def_for(sd, u).is_multi_attack() && (p & ATTACKED) != 0 {
                        p |= rng.gen_range(1..=2u8) << 3;
                    }
                    s.pstate[c as usize] = p;
                } else if rng.gen_range(0..4) == 0 {
                    let dmg = rng.gen_range(1..=3u16);
                    s.set_damage_on(c, dmg);
                }
            }
            if spells_on {
                let occ: Vec<(u8, UnitStats)> = cells(s.side_bb(0) | s.side_bb(1))
                    .map(|c| {
                        let raw = s.cells[c as usize];
                        (c, s.stats_for(cell_side(raw), cell_unit(raw)))
                    })
                    .collect();
                if let Some(sp) = s.spells.as_deref_mut() {
                    sp.mana = rng.gen_range(-2..=5);
                    if rng.gen_range(0..3) == 0 {
                        let tk = rng.gen_range(0..4);
                        let tc = rng.gen_range(0..NUM_CELLS as u8);
                        if s.cells[tc as usize] == 0 {
                            sp.terrains[tk] = tc;
                        }
                    }
                    if rng.gen_range(0..4) == 0 {
                        let bc = rng.gen_range(0..NUM_CELLS as u8);
                        if s.cells[bc as usize] == 0 {
                            sp.blockades[rng.gen_range(0..2)] |= bit(bc);
                        }
                    }
                    if rng.gen_range(0..4) == 0 && !occ.is_empty() {
                        let c = occ[rng.gen_range(0..occ.len())].0;
                        sp.turn_spawn_grant |= bit(c);
                    }
                    if rng.gen_range(0..4) == 0 && !occ.is_empty() {
                        let c = occ[rng.gen_range(0..occ.len())].0;
                        let _ = sp.push_spawn_grant(c, rng.gen_range(1..=2));
                    }
                    if rng.gen_range(0..3) == 0 && !occ.is_empty() {
                        let c = occ[rng.gen_range(0..occ.len())].0;
                        sp.crit_stacks[c as usize] = rng.gen_range(1..=2);
                    }
                    if rng.gen_range(0..3) == 0 && occ.len() >= 2 {
                        let f = occ[rng.gen_range(0..occ.len())].0;
                        let t = occ[rng.gen_range(0..occ.len())].0;
                        sp.last_attack_target[f as usize] = t;
                    }
                    if rng.gen_range(0..4) == 0 && !occ.is_empty() {
                        let c = occ[rng.gen_range(0..occ.len())].0;
                        sp.force_backed |= bit(c);
                    }
                    if want_durs {
                        for &(c, base) in &occ {
                            if rng.gen_range(0..3) == 0 {
                                for _ in 0..rng.gen_range(1..=3) {
                                    let dur_sp = all_durs[rng.gen_range(0..all_durs.len())];
                                    sp.unit_durs[c as usize].apply_spell(&base, dur_sp);
                                }
                            }
                        }
                        sp.refresh_has_any_dur();
                    }
                }
            }
            checked_states += 1;

            // Verify `net_worth` against naive scalar reference.
            for sd in 0..2u8 {
                let mut ref_nw = u32::from(s.money[sd as usize]);
                for &c in &s.cells {
                    if c != 0 && cell_side(c) == sd {
                        ref_nw += u32::from(s.stats_for(sd, cell_unit(c)).cost);
                    }
                }
                for (slot, &n) in s.reinforcements[sd as usize].iter().enumerate() {
                    ref_nw += u32::from(n) * u32::from(s.buyable_stats(BUYABLE[slot]).cost);
                }
                assert_eq!(net_worth(&s, sd), ref_nw, "net_worth mismatch trial={trial}");
            }

            // Verify `spawn_bb` against naive scalar reference.
            for sd in 0..2u8 {
                let (mut from, mut empty) = (0 as Bb, 0 as Bb);
                for (i, &c) in s.cells.iter().enumerate() {
                    if c == 0 {
                        empty |= bit(i as u8);
                    } else if cell_side(c) == sd
                        && s.effective_stats_at(i as u8).spawn
                        && (s.pstate[i] & EXHAUSTED) == 0
                    {
                        from |= bit(i as u8);
                    }
                }
                let mut ref_sp = dilate(from) & empty;
                if s.spells_enabled {
                    if let Some(sp) = s.spells.as_deref() {
                        for g in sp.spawn_grants_slice() {
                            let gc = g.cell as usize;
                            if gc < NUM_CELLS
                                && s.cells[gc] != 0
                                && cell_side(s.cells[gc]) == sd
                                && (s.pstate[gc] & EXHAUSTED) == 0
                            {
                                let r = (g.reach as usize).min(2);
                                if r > 0 {
                                    ref_sp |= (REACH_BALL[gc][r] & !bit(g.cell)) & empty;
                                }
                            }
                        }
                    }
                }
                ref_sp &= !s.all_blockades();
                assert_eq!(s.spawn_bb(sd), ref_sp, "spawn_bb mismatch trial={trial}");
            }

            // Verify `obs_hash` vs ObservableSpellView reference, `pos_key`, `key`, `encode_v5_into`, `clone`, `clone_from`.
            let c1 = s.clone();
            assert_eq!(c1, s);
            let mut c2 = MinionsState::default().with_spells(FULL_46_SPELL_MASK, true, 123);
            c2.clone_from(&s);
            assert_eq!(c2, s);
            if spells_on {
                let (mut a_ref, mut b_ref) = s.hash_v5_lanes(false, true);
                if let Some(obs) = s.observable_spell_view() {
                    obs.mix_into_hash(&mut a_ref, &mut b_ref);
                }
                if let Some(sp) = s.spells.as_deref() {
                    for (i, &d) in sp.dmg_hi.iter().enumerate() {
                        if d != 0 {
                            let w = (u64::from(d) << 16) | (i as u64) | (1u64 << 48);
                            a_ref = (a_ref ^ w).wrapping_mul(0x87c37b91114253d5).rotate_left(31);
                            b_ref = (b_ref ^ w.rotate_left(29))
                                .wrapping_mul(0x4cf5ad432745937f)
                                .rotate_left(27);
                        }
                    }
                }
                let fmix = |mut k: u64| {
                    k ^= k >> 33;
                    k = k.wrapping_mul(0xff51afd7ed558ccd);
                    k ^= k >> 33;
                    k = k.wrapping_mul(0xc4ceb9fe1a85ec53);
                    k ^ (k >> 33)
                };
                let exp_obs = ((fmix(a_ref ^ b_ref.rotate_left(17)) as u128) << 64)
                    | (fmix(b_ref ^ (STATE_BYTES_V7 as u64)) as u128);
                assert_eq!(s.obs_hash(), exp_obs, "obs_hash mismatch trial={trial}");
                assert_eq!(s.pos_key(), exp_obs, "pos_key mismatch trial={trial}");
                assert_eq!(
                    ObservableSpellView::from_spell_state(s.spells.as_deref().unwrap(), s.side),
                    s.observable_spell_view().unwrap()
                );
            }
            let mut v5_buf = [0u8; STATE_BYTES_V5];
            s.encode_v5_into(&mut v5_buf);
            assert_eq!(v5_buf.as_slice(), s.encode_state_v5().as_slice());
            assert_eq!(c1.key(), s.key());
            assert_eq!(c2.pos_key(), s.pos_key());
            assert_eq!(c2.spawn_phase_key(), s.spawn_phase_key());

            // Verify `move_reach_raw`, `post_fates_move_stats_at`, `is_legal`, `apply_in_place` on sampled legal moves.
            let staying_enemies = s.side_bb(1 - s.side);
            for c in cells(s.side_bb(0) | s.side_bb(1)) {
                let reach = s.move_reach_raw(c);
                assert_eq!(
                    reach & s.empty_bb(),
                    s.move_target_bb(c),
                    "move_reach_raw mismatch trial={trial} cell={c}"
                );
                let pf = s.post_fates_move_stats_at(c, staying_enemies);
                let mut ref_pf = s.unsticky_stats_at(c);
                if s.spells_enabled && !ref_pf.necromancer {
                    if let Some(sp) = s.spells.as_deref() {
                        for &nb in &NEIGHBORS[c as usize] {
                            if nb != NO_CELL && has(staying_enemies, nb) {
                                let d = sp.unit_durs[nb as usize];
                                if d.has_sticky() && !d.has_undying() {
                                    ref_pf.speed = 0;
                                    break;
                                }
                            }
                        }
                    }
                }
                assert_eq!(pf, ref_pf, "post_fates_move_stats_at mismatch trial={trial} cell={c}");
            }

            let mvs = Minions::legal_moves(&s);
            let mut scratch = s.clone();
            for mv in mvs.iter().take(12) {
                assert!(Minions::is_legal(&s, mv), "is_legal false on legal move {mv:?}");
                let via_apply = Minions::apply(&s, mv);
                scratch.clone_from(&s);
                scratch.apply_in_place(mv);
                assert_eq!(scratch, via_apply, "apply_in_place mismatch on {mv:?}");
                checked_moves += 1;
            }
            // Test EndPhase transition too (exercises start_turn_spells / end_turn).
            if Minions::is_legal(&s, &MinionsMove::EndPhase) {
                let via_apply = Minions::apply(&s, &MinionsMove::EndPhase);
                scratch.clone_from(&s);
                scratch.apply_in_place(&MinionsMove::EndPhase);
                assert_eq!(scratch, via_apply);
            }
        }
        assert_eq!(checked_states, 600);
        assert!(checked_moves > 3_000);

        // 2. Microbenchmarks covering ALL targeted game.rs hotspots on realistic board10 spell states.
        let mut s_nodur = MinionsState::with_bid(0)
            .with_roster(table, [avail, avail])
            .with_necros([NECRO_ARCANE, NECRO_MANA])
            .with_spells(FULL_46_SPELL_MASK, true, 0xB34C_0001);
        s_nodur.turn = 4;
        s_nodur.spawn_locked = false;
        s_nodur.phase = PHASE_ATTACK;
        // Add a few extra units across the board for realistic midgame density.
        let extra = [
            (idx(3, 3), 0u8, Unit::slot(0)),
            (idx(4, 3), 0u8, Unit::slot(2)),
            (idx(4, 4), 0u8, Unit::slot(4)),
            (idx(5, 4), 1u8, Unit::slot(1)),
            (idx(5, 5), 1u8, Unit::slot(3)),
            (idx(6, 5), 1u8, Unit::slot(5)),
        ];
        for (c, sd, u) in extra {
            s_nodur.cells[c as usize] = encode_cell(sd, u);
        }
        let mut s_dur = s_nodur.clone();
        if let Some(sp) = s_dur.spells.as_deref_mut() {
            let st_a = s_nodur.stats_for(0, Unit::slot(0));
            let st_b = s_nodur.stats_for(1, Unit::slot(1));
            sp.unit_durs[idx(3, 3) as usize].apply_spell(&st_a, SpellId::Shield);
            sp.unit_durs[idx(5, 4) as usize].apply_spell(&st_b, SpellId::Sticky);
            sp.unit_durs[idx(5, 5) as usize].apply_spell(&st_b, SpellId::Absorb);
            sp.unit_durs[idx(6, 5) as usize].apply_spell(&st_b, SpellId::ImpendingDoom);
            sp.has_any_dur = true;
        }
        let occ: Vec<(u8, Unit)> = cells(s_dur.side_bb(0) | s_dur.side_bb(1))
            .map(|c| (c, s_dur.piece_at(c).unwrap().1))
            .collect();
        let staying_en = s_dur.side_bb(1);

        let mut acc = 0u64;
        let reps_fast = 40_000usize;
        let reps_med = 10_000usize;

        let t = Instant::now();
        for _ in 0..reps_fast {
            for &(c, _) in &occ {
                acc = acc.wrapping_add(u64::from(black_box(s_nodur.effective_stats_at(black_box(c))).speed));
            }
        }
        let eff_nodur_ns = t.elapsed().as_nanos() as f64 / (reps_fast * occ.len()) as f64;

        let t = Instant::now();
        for _ in 0..reps_fast {
            for &(c, _) in &occ {
                acc = acc.wrapping_add(u64::from(black_box(s_dur.effective_stats_at(black_box(c))).speed));
            }
        }
        let eff_dur_ns = t.elapsed().as_nanos() as f64 / (reps_fast * occ.len()) as f64;

        let t = Instant::now();
        for _ in 0..reps_fast {
            for &(c, _) in &occ {
                acc = acc.wrapping_add(u64::from(black_box(s_dur.unsticky_stats_at(black_box(c))).defense));
            }
        }
        let unsticky_ns = t.elapsed().as_nanos() as f64 / (reps_fast * occ.len()) as f64;

        let t = Instant::now();
        for _ in 0..reps_fast {
            for &(c, _) in &occ {
                acc = acc.wrapping_add(u64::from(black_box(s_dur.post_fates_move_stats_at(black_box(c), black_box(staying_en))).speed));
            }
        }
        let pf_ns = t.elapsed().as_nanos() as f64 / (reps_fast * occ.len()) as f64;

        let t = Instant::now();
        for _ in 0..reps_fast {
            for &(c, u) in &occ {
                acc = acc.wrapping_add(u64::from(black_box(s_dur.remaining_attack_capacity(black_box(c), black_box(u)))));
            }
        }
        let rem_cap_ns = t.elapsed().as_nanos() as f64 / (reps_fast * occ.len()) as f64;

        let t = Instant::now();
        for _ in 0..reps_med {
            let c = black_box(&s_dur).clone();
            acc = acc.wrapping_add(u64::from(black_box(c.ply)));
        }
        let clone_ns = t.elapsed().as_nanos() as f64 / reps_med as f64;

        let mut dst = s_nodur.clone();
        let t = Instant::now();
        for _ in 0..reps_med {
            dst.clone_from(black_box(&s_dur));
            acc = acc.wrapping_add(u64::from(black_box(dst.ply)));
        }
        let clone_from_ns = t.elapsed().as_nanos() as f64 / reps_med as f64;

        let t = Instant::now();
        for _ in 0..reps_med {
            acc = acc.wrapping_add(black_box(s_dur.obs_hash()) as u64);
        }
        let obs_hash_ns = t.elapsed().as_nanos() as f64 / reps_med as f64;

        let t = Instant::now();
        for _ in 0..reps_med {
            acc = acc.wrapping_add(black_box(s_dur.key()) as u64);
        }
        let key_ns = t.elapsed().as_nanos() as f64 / reps_med as f64;

        let mut v5 = [0u8; STATE_BYTES_V5];
        let t = Instant::now();
        for _ in 0..reps_med {
            black_box(&s_dur).encode_v5_into(black_box(&mut v5));
            acc = acc.wrapping_add(u64::from(black_box(v5[STATE_BYTES_V5 - 1])));
        }
        let enc_v5_ns = t.elapsed().as_nanos() as f64 / reps_med as f64;

        let t = Instant::now();
        for _ in 0..reps_fast {
            acc = acc.wrapping_add(u64::from(black_box(net_worth(black_box(&s_dur), 0))));
        }
        let nw_ns = t.elapsed().as_nanos() as f64 / reps_fast as f64;

        let t = Instant::now();
        for _ in 0..reps_fast {
            acc = acc.wrapping_add(black_box(s_dur.spawn_bb(0)) as u64);
        }
        let spawn_bb_ns = t.elapsed().as_nanos() as f64 / reps_fast as f64;

        let t = Instant::now();
        for _ in 0..reps_med {
            for &(c, _) in &occ {
                acc = acc.wrapping_add(black_box(s_dur.move_reach_raw(black_box(c))) as u64);
            }
        }
        let move_reach_ns = t.elapsed().as_nanos() as f64 / (reps_med * occ.len()) as f64;

        let legal_sample: Vec<MinionsMove> = Minions::legal_moves(&s_dur)
            .into_iter()
            .filter(|m| {
                matches!(
                    m,
                    MinionsMove::Move { .. }
                        | MinionsMove::Attack { .. }
                        | MinionsMove::Buy(_)
                        | MinionsMove::EndPhase
                )
            })
            .take(16)
            .collect();
        let t = Instant::now();
        for _ in 0..reps_med {
            for mv in &legal_sample {
                acc = acc.wrapping_add(u64::from(black_box(Minions::is_legal(black_box(&s_dur), black_box(mv)))));
            }
        }
        let is_legal_ns = t.elapsed().as_nanos() as f64 / (reps_med * legal_sample.len().max(1)) as f64;

        let mut s_turn = s_dur.clone();
        s_turn.phase = PHASE_SPAWN;
        let mut s_tmp = s_turn.clone();
        let t = Instant::now();
        for _ in 0..reps_med {
            s_tmp.clone_from(&s_turn);
            s_tmp.apply_in_place(&MinionsMove::EndPhase);
            acc = acc.wrapping_add(u64::from(black_box(s_tmp.turn)));
        }
        let end_turn_ns = t.elapsed().as_nanos() as f64 / reps_med as f64;

        let mut s_clr = s_dur.clone();
        let t = Instant::now();
        for _ in 0..reps_fast {
            s_clr.clear_cell_spell_state(black_box(idx(4, 4)));
            acc = acc.wrapping_add(u64::from(black_box(s_clr.ply)));
        }
        let clear_spell_ns = t.elapsed().as_nanos() as f64 / reps_fast as f64;

        let doom_targets = [idx(5, 5), idx(6, 5)];
        let t = Instant::now();
        for _ in 0..reps_med {
            let res = black_box(Minions::choose_doom_chips(black_box(&s_dur), black_box(&doom_targets)));
            acc = acc.wrapping_add(u64::from(res.is_some()));
        }
        let doom_ns = t.elapsed().as_nanos() as f64 / reps_med as f64;

        black_box(acc);
        eprintln!(
            "[w38_game_bench] eff_nodur={eff_nodur_ns:.2}ns eff_dur={eff_dur_ns:.2}ns unsticky={unsticky_ns:.2}ns \
             post_fates={pf_ns:.2}ns rem_cap={rem_cap_ns:.2}ns | clone={clone_ns:.1}ns clone_from={clone_from_ns:.1}ns | \
             obs_hash={obs_hash_ns:.1}ns key={key_ns:.1}ns enc_v5={enc_v5_ns:.1}ns | \
             nw={nw_ns:.2}ns spawn_bb={spawn_bb_ns:.2}ns move_reach={move_reach_ns:.2}ns is_legal={is_legal_ns:.2}ns | \
             end_turn={end_turn_ns:.1}ns clear_spell={clear_spell_ns:.2}ns doom_chips={doom_ns:.1}ns"
        );
    }
}

#[cfg(test)]
mod generaling_game_step_tests {
    use playground_core::Game;

    use super::{
        encode_cell, Minions, MinionsMove, MinionsState, EXHAUSTED, PHASE_ATTACK, PHASE_SPAWN,
    };
    use crate::bitboard::bit;
    use crate::map::{idx, NUM_CELLS};
    use crate::spells::{
        full_deck_counts, DeckMode, OfferPool, SpellId, SpellState, BANNER_SOUL_CATCHER_SHIFT,
        BANNER_UNDYING, DUR_DOOM_SHIFT, DUR_FROZEN_SYM, DUR_SHACKLE, FULL_46_SPELL_MASK,
        NUM_SPELLS,
    };
    use crate::units::{Unit, NECRO_BASIC, NUM_BUYABLE};

    fn make_doom_test_board() -> (MinionsState, u8, u8, u8) {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.graveyards = 0;
        s.side = 0;
        s.phase = PHASE_SPAWN;
        s.turn = 4;
        s.spawn_locked = false;
        s.money = [0, 0];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        let n0 = idx(1, 1);
        let skel_c = idx(2, 1);
        let serp_c = idx(1, 2);
        let n1 = idx(7, 7);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[skel_c as usize] = encode_cell(0, Unit::SKELETON); // rebate = 2
        s.cells[serp_c as usize] = encode_cell(0, Unit::SERPENT); // rebate = 2
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

        let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, true, 0xD00A_0001);
        sp.has_any_dur = true;
        sp.unit_durs[skel_c as usize].flags |= 1u8 << DUR_DOOM_SHIFT;
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));
        (s, n0, skel_c, serp_c)
    }

    #[test]
    fn max_collectable_doom_rebate_exact_cases() {
        let (mut s, _n0, skel_c, serp_c) = make_doom_test_board();
        let skel_rebate = u16::from(s.unit_def_for(0, Unit::SKELETON).rebate);
        let serp_rebate = u16::from(s.unit_def_for(0, Unit::SERPENT).rebate);
        assert!(skel_rebate > 0 && serp_rebate > 0);

        // Single clean doomed friendly Skeleton.
        assert_eq!(s.max_collectable_doom_rebate(0), skel_rebate);
        assert_eq!(s.max_collectable_doom_rebate(1), 0);

        // Add doom to friendly Serpent as well -> exact sum.
        {
            let sp = s.spells.as_deref_mut().unwrap();
            sp.unit_durs[serp_c as usize].flags |= 1u8 << DUR_DOOM_SHIFT;
        }
        assert_eq!(s.max_collectable_doom_rebate(0), skel_rebate + serp_rebate);

        // Undying on Skeleton blocks mid-turn death rebate -> only Serpent remains.
        {
            let sp = s.spells.as_deref_mut().unwrap();
            sp.unit_durs[skel_c as usize].banners |= BANNER_UNDYING;
        }
        assert_eq!(s.max_collectable_doom_rebate(0), serp_rebate);

        // SoulCatcher on Serpent also blocks death rebate -> 0.
        {
            let sp = s.spells.as_deref_mut().unwrap();
            sp.unit_durs[serp_c as usize].banners |= 1u8 << BANNER_SOUL_CATCHER_SHIFT;
        }
        assert_eq!(s.max_collectable_doom_rebate(0), 0);
    }

    #[test]
    fn step_board_for_match_adjusted_spend_nonneg_and_doom_rebate_baseline() {
        let (s, _n0, skel_c, _serp_c) = make_doom_test_board();
        let skel_rebate = u16::from(s.unit_def_for(0, Unit::SKELETON).rebate);
        let zombie_cost = s.buyable_stats(Unit::ZOMBIE).cost;
        assert!(skel_rebate >= zombie_cost);
        let base_inc = s.base_income(0);

        // Case 1: Exile doomed Skeleton mid-turn and buy nothing -> adjusted_spend_me == 0!
        let d_exile_only = s
            .step_board_for_match(0, &[MinionsMove::Exile { at: skel_c }, MinionsMove::EndPhase], 0)
            .expect("exile + end ok");
        assert_eq!(d_exile_only.max_doom_rebate, skel_rebate);
        assert_eq!(d_exile_only.doom_rebate_collected, skel_rebate);
        assert_eq!(d_exile_only.buy_spend, 0);
        assert_eq!(d_exile_only.adjusted_spend_me, 0);
        assert_eq!(d_exile_only.eot_income_me, base_inc);
        assert_eq!(d_exile_only.next_board.side, 1);

        // Case 2: Do NOT exile doomed Skeleton and buy nothing -> adjusted_spend_me == max_doom_rebate,
        //         while EOT doom resolution pays `skel_rebate` into `eot_income_me`!
        let d_pass = s
            .step_board_for_match(0, &[MinionsMove::EndPhase], 0)
            .expect("pass ok");
        assert_eq!(d_pass.max_doom_rebate, skel_rebate);
        assert_eq!(d_pass.doom_rebate_collected, 0);
        assert_eq!(d_pass.buy_spend, 0);
        assert_eq!(d_pass.adjusted_spend_me, skel_rebate);
        assert_eq!(d_pass.eot_income_me, base_inc + skel_rebate);

        // Case 3: Exile doomed Skeleton mid-turn (+skel_rebate) and immediately spend it on a
        //         same-turn Buy(Zombie) + Spawn(Zombie) with `allocated_budget = 0`!
        let spawn_cell = idx(2, 1); // freed by exiling Skeleton!
        let d_exile_buy = s
            .step_board_for_match(
                0,
                &[
                    MinionsMove::Exile { at: skel_c },
                    MinionsMove::Buy(Unit::ZOMBIE),
                    MinionsMove::Spawn {
                        unit: Unit::ZOMBIE,
                        at: spawn_cell,
                    },
                    MinionsMove::EndPhase,
                ],
                0,
            )
            .expect("exile + buy + spawn + end ok");
        assert_eq!(d_exile_buy.doom_rebate_collected, skel_rebate);
        assert_eq!(d_exile_buy.buy_spend, zombie_cost);
        assert_eq!(d_exile_buy.adjusted_spend_me, zombie_cost);
        assert_eq!(d_exile_buy.eot_income_me, base_inc);
        assert_eq!(d_exile_buy.next_board.piece_at(spawn_cell), Some((0, Unit::ZOMBIE)));

        // Case 4: Thaumaturgy penalty reduces per-board EOT income (clamped at 0 on gy_base).
        let mut s_gy = s.clone();
        s_gy.graveyards = bit(idx(1, 1)); // side 0 necro holds 1 graveyard
        let gy_base = s_gy.graveyards_held(0) as u16 + s_gy.base_income(0);
        let d_thaum = s_gy
            .step_board_for_match(0, &[MinionsMove::Exile { at: skel_c }, MinionsMove::EndPhase], 2)
            .expect("thaum ok");
        assert_eq!(d_thaum.eot_income_me, gy_base.saturating_sub(2));

        // Case 5: PickSpell on a 6-card OfferPool inside `step_board_for_match` records
        //         `offer_pick_slot = Some(4)` without mutating `cold.passed` or `deck_counts`.
        let mut s_off = s.clone();
        let pool6 = OfferPool::from_slice(&[
            SpellId::Fester,
            SpellId::Shield,
            SpellId::Drain,
            SpellId::Portal,
            SpellId::ManaWell,
            SpellId::Repeat,
        ]);
        let deck_before;
        let passed_before;
        {
            let c = s_off.spells.as_deref_mut().unwrap().cold_mut();
            c.offered = Some(pool6);
            deck_before = c.deck_counts;
            passed_before = c.passed[0];
        }
        let d_pick = s_off
            .step_board_for_match(
                0,
                &[MinionsMove::PickSpell { idx: 4 }, MinionsMove::EndPhase],
                0,
            )
            .expect("pick slot 4 ok");
        assert_eq!(d_pick.offer_pick_slot, Some(4));
        let next_cold = &d_pick.next_board.spells.as_deref().unwrap().cold;
        assert_eq!(next_cold.offered, None);
        assert_eq!(next_cold.hands[0][SpellId::ManaWell.index()], 1);
        assert_eq!(next_cold.deck_counts, deck_before);
        assert_eq!(next_cold.passed[0], passed_before);
    }

    #[test]
    fn wire_v3_roundtrip_wide_offer_and_per_team_deck_preserves_v1_v2_legacy() {
        // Legacy SharedDeck + 2-card offer keeps legacy wire format (v1/v2).
        let s_legacy = MinionsState::with_bid(0).with_spells_wave6(0x1234_5678);
        let enc_leg = Minions::encode_state(&s_legacy);
        let dec_leg = Minions::decode_state(&enc_leg).expect("legacy decode ok");
        assert_eq!(dec_leg, s_legacy);

        // Wide offer (len = 8) + PerTeamDeck uses V3 wire encoding and roundtrips losslessly.
        let mut s_wide = s_legacy.clone();
        s_wide.phase = PHASE_ATTACK;
        {
            let c = s_wide.spells.as_deref_mut().unwrap().cold_mut();
            c.deck_mode = DeckMode::PerTeamDeck;
            c.offered = Some(OfferPool::from_slice(&[
                SpellId::Fester,
                SpellId::Shield,
                SpellId::Fester,
                SpellId::ManaWell,
                SpellId::Repeat,
                SpellId::Portal,
                SpellId::Drain,
                SpellId::Terraform,
            ]));
        }
        let enc_wide = Minions::encode_state(&s_wide);
        let dec_wide = Minions::decode_state(&enc_wide).expect("v3 wide offer decode ok");
        assert_eq!(dec_wide, s_wide);
        assert_ne!(s_wide.key(), s_legacy.key());
        assert_ne!(s_wide.obs_hash(), s_legacy.obs_hash());
    }

    #[test]
    fn per_team_deck_ply1_to_ply2_end_phase_conservation_and_no_leak() {
        let full = full_deck_counts(FULL_46_SPELL_MASK);
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.side = 0;
        s.phase = PHASE_SPAWN;
        s.turn = 2;
        s.spawn_locked = false;
        s.cells[idx(1, 1) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(7, 7) as usize] = encode_cell(1, Unit::NECROMANCER);

        let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, true, 0x9E27_3333);
        {
            let c = sp.cold_mut();
            c.deck_mode = DeckMode::PerTeamDeck;
            // Side 0 holds ALL 10 copies of Shield in hand + offer (zero Shields left in side 0's deck!).
            let n_shield = full[SpellId::Shield.index()];
            c.hands[0][SpellId::Shield.index()] = n_shield;
            c.deck_counts[SpellId::Shield.index()] = 0;
            // Side 1 holds ALL 2 copies of Drain in hand (zero Drains left in side 1's deck!),
            // and side 1's remaining deck has ONLY Shield copies so Ply-2 draw MUST draw Shield (never Drain!).
            let n_drain = full[SpellId::Drain.index()];
            c.hands[1][SpellId::Drain.index()] = n_drain;
            let s1 = c.ensure_per_team_side1();
            // Move all non-Shield cards of side 1 into side 1's pub_spent except Drain (in hand) & Shield (in deck).
            for i in 0..NUM_SPELLS {
                if i != SpellId::Shield.index() && i != SpellId::Drain.index() {
                    s1.pub_spent[i] = s1.deck_counts[i];
                    s1.deck_counts[i] = 0;
                }
            }
            assert_eq!(s1.deck_counts[SpellId::Shield.index()], n_shield);
            assert_eq!(s1.deck_counts[SpellId::Drain.index()], 0);
            assert!(c.check_conservation());
        }
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));

        // Wire V3 roundtrip preserves per_team_side1 losslessly!
        let enc = Minions::encode_state(&s);
        let dec = Minions::decode_state(&enc).expect("v3 decode with per_team_side1");
        assert_eq!(dec, s);

        // EndPhase (Ply 1 -> Ply 2): side 1 draws its Ply-2 offer strictly from per_team_side1!
        let next = Minions::apply(&s, &MinionsMove::EndPhase);
        assert_eq!(next.side, 1);
        let next_cold = &next.spells.as_deref().unwrap().cold;
        assert!(
            next_cold.check_conservation(),
            "Ply-1 -> Ply-2 EndPhase in PerTeamDeck must conserve both team decks"
        );
        // Side 1 MUST have drawn (Shield, Shield) from its own independent deck (despite side 0
        // holding all 10 Shields in hand!) and NEVER a 3rd Drain!
        assert_eq!(
            next_cold.offered,
            Some(OfferPool::from_pair(SpellId::Shield, SpellId::Shield))
        );
        assert_eq!(
            next_cold.per_team_side1.as_ref().unwrap().deck_counts[SpellId::Shield.index()],
            full[SpellId::Shield.index()] - 2
        );
        assert_eq!(next_cold.deck_counts[SpellId::Shield.index()], 0);
    }

    #[test]
    fn max_collectable_doom_rebate_strand_proof_on_zero_m_eff_rem() {
        let (base, _n0, skel_c, serp_c) = make_doom_test_board();
        let skel_rebate = u16::from(base.unit_def_for(0, Unit::SKELETON).rebate);
        let serp_rebate = u16::from(base.unit_def_for(0, Unit::SERPENT).rebate);

        // 1. Terminal (`winner != 0`) and `necro_pick_pending[0]` boards MUST report 0 collectable doom rebate.
        let mut s_term = base.clone();
        s_term.winner = 1;
        assert_eq!(s_term.max_collectable_doom_rebate(0), 0);

        let mut s_pick = base.clone();
        s_pick.necro_pick_pending[0] = true;
        assert_eq!(s_pick.max_collectable_doom_rebate(0), 0);

        // 2. Across normal, `spawn_locked`, `EXHAUSTED + FROZEN + SHACKLE`, and distinct-offer
        //    boards with `m_eff_rem == 0` (`allocated_budget == 0`), a legal completion achieving
        //    `adjusted_spend_me == 0` ALWAYS exists (generalizing can never strand the board phase!).
        let mut s_both_doomed = base.clone();
        s_both_doomed.phase = PHASE_ATTACK;
        {
            let sp = s_both_doomed.spells.as_deref_mut().unwrap();
            sp.unit_durs[serp_c as usize].flags |= 1u8 << DUR_DOOM_SHIFT;
        }
        assert_eq!(
            s_both_doomed.max_collectable_doom_rebate(0),
            skel_rebate + serp_rebate
        );

        let variants: Vec<(&str, MinionsState)> = vec![
            ("normal_attack", s_both_doomed.clone()),
            ("spawn_locked", {
                let mut v = s_both_doomed.clone();
                v.spawn_locked = true;
                v
            }),
            ("exhausted_frozen_shackled", {
                let mut v = s_both_doomed.clone();
                v.pstate[skel_c as usize] |= EXHAUSTED;
                v.pstate[serp_c as usize] |= EXHAUSTED;
                let sp = v.spells.as_deref_mut().unwrap();
                sp.unit_durs[skel_c as usize].flags |= DUR_FROZEN_SYM | DUR_SHACKLE;
                sp.unit_durs[serp_c as usize].flags |= DUR_FROZEN_SYM | DUR_SHACKLE;
                v
            }),
            ("distinct_4card_offer", {
                let mut v = s_both_doomed.clone();
                v.spells.as_deref_mut().unwrap().cold_mut().offered = Some(OfferPool::from_slice(
                    &[SpellId::Fester, SpellId::Shield, SpellId::Drain, SpellId::Portal],
                ));
                v
            }),
        ];

        for (label, st) in variants {
            let max_r = st.max_collectable_doom_rebate(0);
            assert_eq!(max_r, skel_rebate + serp_rebate, "{label}: max doom rebate");
            let mut acts = Vec::new();
            if st
                .spells
                .as_deref()
                .and_then(|sp| sp.cold.offered)
                .is_some_and(|p| p.has_distinct())
            {
                acts.push(MinionsMove::PickSpell { idx: 0 });
            }
            acts.push(MinionsMove::Exile { at: skel_c });
            acts.push(MinionsMove::Exile { at: serp_c });
            acts.push(MinionsMove::EndPhase);
            if !st.spawn_locked && st.phase == PHASE_ATTACK {
                acts.push(MinionsMove::EndPhase);
            }
            let delta = st
                .step_board_for_match(0, &acts, 0)
                .unwrap_or_else(|e| panic!("{label}: m_eff_rem=0 completion failed: {e}"));
            assert_eq!(delta.buy_spend, 0, "{label}: buy_spend == 0");
            assert_eq!(delta.doom_rebate_collected, max_r, "{label}: collected all doom rebate");
            assert_eq!(delta.adjusted_spend_me, 0, "{label}: adjusted_spend_me == 0 <= m_eff_rem");
        }
    }
}
