//! The flat whole-turn action space, and the realizer that compiles it into
//! legal [`MinionsMove`]s.
//!
//! A turn is declared, not sequenced — three board-shaped fields:
//!
//! | field | per cell | meaning |
//! |---|---|---|
//! | [`TurnSpec::moves`] | one of 37 offsets | where the unit standing here goes (offset 0 = stay) |
//! | [`TurnSpec::targets`] | stay / kill / unsummon | what happens to the enemy standing here |
//! | [`TurnSpec::spawns`] | none, or a unit | what is created here |
//!
//! Three properties of the rules make this the *exact* action space rather than
//! a lossy summary of it:
//!
//! - Max speed is 3 (warg) and there are exactly 37 hexes within distance 3, so
//!   a 37-way relative offset covers every unit's every destination.
//! - Damage clears at end of turn (`Minions::end_turn` zeroes every `pstate`),
//!   so damage that doesn't kill *this turn* is wasted. There is nothing between
//!   "kill" and "leave alone" worth expressing.
//! - Buying without spawning is dominated — money and reinforcements both
//!   persist — so a purchase is implied by its spawn and never declared.
//!
//! # Realization
//!
//! Moves and attacks interleave: an enemy may have to die before a friendly can
//! path through or occupy its hex, and that unblocked move may in turn put
//! another unit in range for the next kill. So [`realize`] runs a fixed point,
//! not a pipeline of passes.
//!
//! It always terminates: each unit moves at most once and attacks at most once
//! (every unit here has one attack), so at most `2n` actions fire and the loop
//! runs at most `2n + 1` times.
//!
//! It is additionally *confluent* — the result does not depend on the order
//! cells are visited — **provided the declared destinations are pairwise
//! distinct**, which the sampler guarantees by masking claimed hexes. Under that
//! hypothesis the process is monotone:
//!
//! - Within one side's turn friendly units are passable, so the movement mask is
//!   just `!enemy`, shared by every unit of that side. Moving a friendly never
//!   changes another friendly's reachability — only destination emptiness.
//! - Only a kill changes `!enemy`, and only ever by growing it. Kills grow the
//!   empty set too.
//!
//! so no action can un-enable a previously enabled action, and the loop reaches
//! the unique maximal executable subset. It settles in two or three rounds in
//! practice.
//!
//! Without distinctness the guarantee is weaker but still safe: two units naming
//! one hex contend for it, the lower cell index wins, and the loser's move is
//! dropped. The result stays deterministic and legal — just order-dependent.
//!
//! The realizer is deliberately **best-effort and deterministic, not optimal**.
//! It *decodes* a declaration; it does not *choose* the turn. The reference
//! engine reaches for a SAT solver because it is picking the combat itself —
//! here the policy already picked, and unachievable declarations are simply
//! dropped and reported back through [`Realized::spec`], which is what the nets
//! train on.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::mem::{align_of, size_of};

use anyhow::{bail, Result};
use rand::Rng;

use crate::assign::{
    greedy as assign_greedy, hall_violated as assign_hall_violated, solve as assign_solve,
    Assignment, Attacker, Target,
};
use crate::bitboard::{bit, cells, has, reachable, Bb, FULL};
#[cfg(test)]
use crate::game::encode_cell;
use crate::game::{
    attack_ring, byte_mask, flying_reach_ball, Minions, MinionsMove, MinionsState, ATTACKED,
    MAX_CYCLE, MOVED, PHASE_ATTACK, PHASE_SPAWN,
};
use crate::legal::query_from as legal_query_from;
use crate::direct_spell_dp::{
    direct_spell_dp_enabled, spell_combat_complete, try_solve_direct, DirectResult,
};
use crate::map::{cell_name, dist, rot, rot_bb, NO_CELL, NUM_CELLS};
use crate::pcb::{pcb_enumerate_pareto, pcb_realize_to_moves, PcbCtx, PcbRealization};
use crate::post_cat3::realize_post_cat3_from_spec;
use crate::sat::{
    enumerate_combat_pareto, has_cached_pure_sat, has_cached_spell_sat, has_combat_spells,
    has_disp_spells, populate_combat_spell_spec, pure_sat_complete, verify as sat_verify, Fix,
    SatResult,
};
use crate::spells::{
    compat_offer_pick_idx, DurCast, EnemyDisp, PhiEval, SpellId, SpellTurnSpec, TerrainOp,
    MAX_CS_TERRAIN_OPS, MAX_DUR_CASTS, NUM_SPELLS, SPELL_TURN_SPEC_BYTES, SPELL_TURN_SPEC_BYTES_W1,
    SPELL_TURN_SPEC_BYTES_W2, TERRAIN_OP_NATIVE, TERRAIN_OP_NORMALIZE, TERRAIN_OP_SPELL,
    TERRAIN_OP_TERRAFORM,
};
use crate::steps::{combat_core_masks, turn_actions};
use crate::terrain_solve::{
    apply_end_durations_and_settlement, combat_decide_with_terrain, terrain_op_to_move,
    verify_actions_legal, TerrainClearCtx, TerrainCombatVerdict, TerrainSolveGuard,
};
use crate::units::{
    Attack, TerrainKind, Unit, UnitStats, ADV_NECRO_FULL_NAMES, BUYABLE, N_ADV_NECROS,
    N_ADV_NECROS_FULL,
};
use playground_core::{Game, Outcome};

/// No declared move for this cell.
pub const NO_MOVE: u8 = 255;
/// Sentinel value of [`TurnSpec::necro_pick`] for a normal (non-`PickNecro`) turn.
pub const NO_NECRO_PICK: u8 = 0xFF;
/// Legacy byte width of [`TurnSpec`] (`3 * NUM_CELLS` board arrays + 1-byte `necro_pick`).
pub const TURN_SPEC_BYTES: usize = 3 * NUM_CELLS + 1;
/// Legacy Wave-1 full byte width of [`TurnSpec`] including 45B [`SpellTurnSpec`].
pub const TURN_SPEC_FULL_BYTES_W1: usize = TURN_SPEC_BYTES + SPELL_TURN_SPEC_BYTES_W1;
/// Legacy Wave-2 full byte width of [`TurnSpec`] including 59B [`SpellTurnSpec`].
pub const TURN_SPEC_FULL_BYTES_W2: usize = TURN_SPEC_BYTES + SPELL_TURN_SPEC_BYTES_W2;
/// Full Wave-3 byte width of [`TurnSpec`] including 101B [`SpellTurnSpec`].
pub const TURN_SPEC_FULL_BYTES: usize = TURN_SPEC_BYTES + SPELL_TURN_SPEC_BYTES;

/// Node budget for the complete assignment search. Generous relative to how
/// rarely it runs (greedy leaves work undone on the order of 1e-6 of kills), but
/// bounded so a pathological melee cannot stall self-play.
pub const SOLVER_BUDGET: u64 = 20_000;

/// Hexes within distance 3 — the whole movement space of the fastest unit.
pub const N_OFFSETS: usize = 37;
/// Move choice encoding exile (sacrifice) of a friendly non-necromancer minion.
pub const MOVE_EXILE: u8 = N_OFFSETS as u8;
/// Total per-unit move choices: `0..N_OFFSETS` plus [`MOVE_EXILE`].
pub const N_MOVE_CHOICES: usize = N_OFFSETS + 1;

/// Target classes: stay / kill / unsummon.
pub const N_TARGETS: usize = 3;
/// Spawn classes: nothing, plus the five buyable units.
pub const N_SPAWNS: usize = 6;
/// Planes describing a partially committed declaration, fed to the diffusion and
/// energy heads. Move destinations go in as `(dx, dy)` rather than a 37-way
/// one-hot — same information, 34 fewer planes.
///
/// `0,1` move dx/3, dy/3 · `2` move committed · `3..5` target one-hot ·
/// `6..11` spawn one-hot.
///
/// Only *moves* carry a commit flag. Target and spawn are one-hot over class
/// sets that already contain the "nothing" option, so all-zeros already means
/// uncommitted; their old commit planes were exactly the sum of their one-hots.
/// A move committed to offset 0 ("stay") writes (0, 0), which is why that one
/// cannot be inferred and keeps its flag.
pub const DECL_PLANES: usize = 12;

/// Planes for the **energy** head, which only ever scores complete
/// declarations. With everything committed the move-commit flag degenerates
/// into a liveness mask — something `h` already carries — so it is dropped:
/// `0,1` move dx/3, dy/3 · `2..4` target one-hot · `5..10` spawn one-hot.
pub const ENERGY_PLANES: usize = DECL_PLANES - 1;

pub const TARGET_STAY: u8 = 0;
pub const TARGET_KILL: u8 = 1;
pub const TARGET_UNSUMMON: u8 = 2;

/// Relative move offsets, `(dx, dy)`. Index 0 is `(0, 0)` — stay put.
pub const OFFSETS: [(i8, i8); N_OFFSETS] = build_offsets();

const fn build_offsets() -> [(i8, i8); N_OFFSETS] {
    let mut out = [(0i8, 0i8); N_OFFSETS];
    let mut n = 1; // slot 0 is (0, 0)
    let mut dy = -3i32;
    while dy <= 3 {
        let mut dx = -3i32;
        while dx <= 3 {
            let s = dx + dy;
            let ax = if dx < 0 { -dx } else { dx };
            let ay = if dy < 0 { -dy } else { dy };
            let asum = if s < 0 { -s } else { s };
            let mut m = ax;
            if ay > m {
                m = ay;
            }
            if asum > m {
                m = asum;
            }
            if m <= 3 && !(dx == 0 && dy == 0) {
                out[n] = (dx as i8, dy as i8);
                n += 1;
            }
            dx += 1;
        }
        dy += 1;
    }
    out
}

/// `MOVE_DEST[cell][offset]` — the destination cell, or [`NO_CELL`] off-board.
pub const MOVE_DEST: [[u8; N_OFFSETS]; NUM_CELLS] = build_move_dest();

/// (2026-11-15) `MOVE_OFF[cell][dest]` — the offset slot walking `cell` to `dest` (255: none); the inverse of
/// [`MOVE_DEST`] as a table, for walking a reach bitboard in offset order.
pub const MOVE_OFF: [[u8; NUM_CELLS]; NUM_CELLS] = {
    let mut t = [[255u8; NUM_CELLS]; NUM_CELLS];
    let mut c = 0;
    while c < NUM_CELLS {
        let mut k = 0;
        while k < N_OFFSETS {
            let d = MOVE_DEST[c][k];
            if d != NO_CELL {
                t[c][d as usize] = k as u8;
            }
            k += 1;
        }
        c += 1;
    }
    t
};

/// The offset slot that walks `from` to `to`, if one exists.
#[inline]
pub fn offset_index(from: u8, to: u8) -> Option<u8> {
    let k = MOVE_OFF[from as usize][to as usize];
    (k != 255).then_some(k)
}

/// Destination cell for move choice `k` from `c`, or `None` for [`MOVE_EXILE`],
/// [`NO_MOVE`], or an off-board offset.
#[inline]
pub fn move_dest_opt(c: usize, k: u8) -> Option<usize> {
    if (k as usize) >= N_OFFSETS {
        return None;
    }
    let d = MOVE_DEST[c][k as usize];
    (d != NO_CELL).then_some(d as usize)
}

const fn build_move_dest() -> [[u8; N_OFFSETS]; NUM_CELLS] {
    // Board width comes from `map::N`; it used to be hardcoded to 10, which
    // silently produced wrong destinations (and off-board indices) the moment
    // the board was resized.
    let n = crate::map::N as i32;
    let mut t = [[NO_CELL; N_OFFSETS]; NUM_CELLS];
    let mut c = 0;
    while c < NUM_CELLS {
        let x = (c as i32) % n;
        let y = (c as i32) / n;
        let mut k = 0;
        while k < N_OFFSETS {
            let nx = x + OFFSETS[k].0 as i32;
            let ny = y + OFFSETS[k].1 as i32;
            if nx >= 0 && nx < n && ny >= 0 && ny < n {
                t[c][k] = (ny * n + nx) as u8;
            }
            k += 1;
        }
        c += 1;
    }
    t
}

// ── The declaration ───────────────────────────────────────────────────────────

/// (2026-11-16) `repr(C)`: the arrays in declaration order, so a spec's bytes are moves, targets, spawns, necro_pick
/// (the lattice's witness diffs index the first `3 * NUM_CELLS` bytes as `array * NUM_CELLS + cell`).
#[derive(Clone, Copy, Eq)]
#[repr(C)]
pub struct TurnSpec {
    /// Offset index into [`OFFSETS`] for the unit here, or [`NO_MOVE`].
    pub moves: [u8; NUM_CELLS],
    /// [`TARGET_STAY`] / [`TARGET_KILL`] / [`TARGET_UNSUMMON`] for the enemy here.
    pub targets: [u8; NUM_CELLS],
    /// 0 = nothing, else `unit as u8` (1..=5) to create here.
    pub spawns: [u8; NUM_CELLS],
    /// Selected advanced Necromancer slot (`0..6` spell-less, `0..7` Wave 1) for a `Stage::PickNecro`
    /// micro-turn, or [`NO_NECRO_PICK`].
    pub necro_pick: u8,
    /// Spell Era declarations (`EndDurations` + `CardSettlement`), all-zero default when spell-less.
    pub spells: SpellTurnSpec,
}

impl TurnSpec {
    /// Full bytes of the spec: moves, targets, spawns, `necro_pick`, `spells` (`repr(C)`, no padding).
    #[inline]
    pub fn as_bytes(&self) -> &[u8; TURN_SPEC_FULL_BYTES] {
        const _: () = assert!(
            size_of::<TurnSpec>() == TURN_SPEC_FULL_BYTES && align_of::<TurnSpec>() == 1
        );
        // SAFETY: u8 arrays + u8 + repr(C) align-1 SpellTurnSpec (size and alignment asserted): every byte initialized.
        unsafe { &*(self as *const TurnSpec as *const [u8; TURN_SPEC_FULL_BYTES]) }
    }

    /// Board-only bytes of the spec (`moves`, `targets`, `spawns`, excluding `necro_pick`) for witness diffs.
    #[inline]
    pub fn board_bytes(&self) -> &[u8; 3 * NUM_CELLS] {
        // SAFETY: first `3 * NUM_CELLS` bytes of `self.as_bytes()`.
        unsafe { &*(self as *const TurnSpec as *const [u8; 3 * NUM_CELLS]) }
    }
}

/// (2026-11-16) Equal iff all three arrays are (the derived one): one 300-byte compare instead of three calls.
impl PartialEq for TurnSpec {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl Default for TurnSpec {
    fn default() -> Self {
        Self::empty()
    }
}

/// For each move offset, the index of its negation — the same displacement seen
/// from the rotated frame. Built at compile time from [`OFFSETS`].
pub const NEG_OFFSET: [u8; N_OFFSETS] = build_neg_offsets();

const fn build_neg_offsets() -> [u8; N_OFFSETS] {
    let mut out = [0u8; N_OFFSETS];
    let mut i = 0;
    while i < N_OFFSETS {
        let (dx, dy) = OFFSETS[i];
        let mut j = 0;
        // The offset set is closed under negation (asserted in tests), so this
        // always finds a match.
        while j < N_OFFSETS {
            if OFFSETS[j].0 == -dx && OFFSETS[j].1 == -dy {
                out[i] = j as u8;
                break;
            }
            j += 1;
        }
        i += 1;
    }
    out
}

impl TurnSpec {
    /// The same declaration expressed in the 180°-rotated frame.
    ///
    /// Cells reverse and every move offset becomes its negation, so a turn
    /// planned in the mover's canonical view maps back onto the real board.
    /// Self-inverse.
    pub fn rotated(&self) -> Self {
        let mut out = Self::empty();
        for i in 0..NUM_CELLS {
            let j = rot(i);
            out.moves[j] = match self.moves[i] {
                NO_MOVE => NO_MOVE,
                k if (k as usize) < N_OFFSETS => NEG_OFFSET[k as usize],
                other => other,
            };
            out.targets[j] = self.targets[i];
            out.spawns[j] = self.spawns[i];
        }
        out.necro_pick = self.necro_pick;
        out.spells = self.spells.rotated();
        out
    }
}

impl TurnSpec {
    pub const fn empty() -> Self {
        Self {
            moves: [NO_MOVE; NUM_CELLS],
            targets: [TARGET_STAY; NUM_CELLS],
            spawns: [0; NUM_CELLS],
            necro_pick: NO_NECRO_PICK,
            spells: SpellTurnSpec::EMPTY,
        }
    }

    /// Construct a `Stage::PickNecro` micro-turn spec choosing advanced Necromancer slot `slot`.
    #[inline]
    pub const fn pick_necro(slot: u8) -> Self {
        let mut s = Self::empty();
        s.necro_pick = slot;
        s
    }

    /// Wire form: `3 * NUM_CELLS` bytes for normal spell-less turns (`necro_pick == NO_NECRO_PICK`),
    /// `TURN_SPEC_BYTES` (`3 * NUM_CELLS + 1`) when legacy `necro_pick < N_ADV_NECROS` is set
    /// without spells, or `TURN_SPEC_FULL_BYTES` when `spells` is non-empty or
    /// `necro_pick >= N_ADV_NECROS` (`NECRO_MANA`/`NECRO_TERRAIN`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let emit_full = !self.spells.is_empty()
            || (self.necro_pick != NO_NECRO_PICK && (self.necro_pick as usize) >= N_ADV_NECROS);
        let cap = if emit_full {
            TURN_SPEC_FULL_BYTES
        } else if self.necro_pick == NO_NECRO_PICK {
            3 * NUM_CELLS
        } else {
            TURN_SPEC_BYTES
        };
        let mut v = Vec::with_capacity(cap);
        v.extend_from_slice(&self.moves);
        v.extend_from_slice(&self.targets);
        v.extend_from_slice(&self.spawns);
        if emit_full {
            v.push(self.necro_pick);
            v.extend_from_slice(&self.spells.to_bytes());
        } else if self.necro_pick != NO_NECRO_PICK {
            v.push(self.necro_pick);
        }
        v
    }

    /// Decode a wire-encoded [`TurnSpec`], accepting legacy `3 * NUM_CELLS`, `TURN_SPEC_BYTES`,
    /// and any supported [`SpellTurnSpec`] tier (`45B` W1, `59B` W2, `101B` W3, `113B` W4).
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        let is_full_spell = b.len() > TURN_SPEC_BYTES;
        if b.len() != 3 * NUM_CELLS && b.len() != TURN_SPEC_BYTES && !is_full_spell {
            bail!(
                "turn spec: expected {}, {}, or >{} bytes, got {}",
                3 * NUM_CELLS,
                TURN_SPEC_BYTES,
                TURN_SPEC_BYTES,
                b.len()
            );
        }
        let mut s = Self::empty();
        s.moves.copy_from_slice(&b[..NUM_CELLS]);
        s.targets.copy_from_slice(&b[NUM_CELLS..2 * NUM_CELLS]);
        s.spawns.copy_from_slice(&b[2 * NUM_CELLS..3 * NUM_CELLS]);
        if b.len() >= TURN_SPEC_BYTES {
            let pk = b[3 * NUM_CELLS];
            let max_necro = if is_full_spell {
                N_ADV_NECROS_FULL
            } else {
                N_ADV_NECROS
            };
            if pk != NO_NECRO_PICK && (pk as usize) >= max_necro {
                bail!("turn spec: invalid necro_pick slot {pk}");
            }
            s.necro_pick = pk;
        }
        if is_full_spell {
            s.spells = SpellTurnSpec::from_bytes(&b[TURN_SPEC_BYTES..])?;
        }
        Ok(s)
    }

    /// A declaration drawn uniformly over the whole space, ignoring legality
    /// entirely. Stress input for the realizer — most of it is unachievable and
    /// must be dropped rather than panicked on.
    pub fn wild<R: rand::Rng + ?Sized>(rng: &mut R) -> Self {
        let mut s = Self::empty();
        for c in 0..NUM_CELLS {
            s.moves[c] = rng.gen_range(0..N_OFFSETS as u8);
            s.targets[c] = rng.gen_range(0..3u8);
            s.spawns[c] = rng.gen_range(0..6u8);
        }
        s
    }

    /// A declaration sampled only from things that are individually plausible:
    /// reachable destinations, live enemies, affordable units on real spawn
    /// cells. Joint feasibility is still not guaranteed — that is the
    /// realizer's job — but this is a usable random *player*, where [`wild`]
    /// is not.
    ///
    /// [`wild`]: TurnSpec::wild
    /// A random turn built by **actually playing one**: pick uniformly among the
    /// engine's legal moves, apply, repeat until the turn ends, then read the
    /// declaration back off what happened.
    ///
    /// This exists because [`random_plausible`](Self::random_plausible) declares
    /// kill/unsummon per enemy *at random*, with no regard for whether any
    /// attacker could achieve it — and the soak measures only **3.7% of those
    /// declared kills surviving realization** (against 100% of its moves). The
    /// injected candidates were therefore move-only in practice, leaving combat
    /// — the coordinated "three units converge and that skeleton dies" that the
    /// joint sampler exists for — essentially uncovered. Support collapse in the
    /// combat dimension is exactly what random injection is supposed to prevent.
    ///
    /// Playing the turn out instead makes every declaration achievable by
    /// construction, so fidelity is ~100% on all three fields and the candidate
    /// genuinely samples the reachable turn space.
    ///
    /// It costs more than `random_plausible` — a `legal_moves` enumeration per
    /// action rather than a few bitboard ops — but it uses the engine's own
    /// definition of legality rather than reimplementing the rules, which is the
    /// right trade for a correctness-critical exploration path.
    pub fn random_playout<R: rand::Rng + ?Sized>(state: &MinionsState, rng: &mut R) -> Self {
        Self::from_play(state, |s| {
            let moves = Minions::legal_moves(s);
            if moves.is_empty() {
                None
            } else {
                Some(moves[rng.gen_range(0..moves.len())])
            }
        })
    }

    /// Play one turn with `choose` and read back the declaration describing what
    /// happened.
    ///
    /// Shared by [`Self::random_playout`] and by the greedy seat in `eval.rs`,
    /// which needs the same thing for a different chooser. Reconstructing this
    /// by *diffing* the before and after boards does not work — with several
    /// units moving there is no way to tell which one ended where — so the
    /// origin of each unit is tracked as it moves.
    pub fn from_play<F>(state: &MinionsState, mut choose: F) -> Self
    where
        F: FnMut(&MinionsState) -> Option<MinionsMove>,
    {
        let me = state.side;
        let mut spec = Self::empty();

        // Where each of our units started, tracked as they move so a declaration
        // can be written against the unit's *original* cell.
        let mut origin = [NO_CELL; NUM_CELLS];
        // Turn-start cell of each enemy minion (remapped across Cat 2a displacements).
        let mut enemy_orig_at = [NO_CELL; NUM_CELLS];
        for c in 0..NUM_CELLS {
            if let Some((side, _)) = state.piece_at(c as u8) {
                if side == me {
                    origin[c] = c as u8;
                } else {
                    enemy_orig_at[c] = c as u8;
                }
            }
        }

        let mut cur = state.clone();
        // Track terrain ops `(op, vacated_old_hex, must_be_cs, in_spawn_phase)` (`X5`):
        let mut terrain_log: Vec<(TerrainOp, u8, bool, bool)> = Vec::new();
        // Track `ImpendingDoom` casts `(orig_enemy_cell, ward)` so `#1620 M6.3` classifies
        // surviving targets into `spec.spells.durs` and combat-killed targets into `combat_dooms`.
        let mut doom_casts: Vec<(u8, u8)> = Vec::new();
        // Track `(orig_enemy_cell, disp)` so EOT filters `spec.spells.disps` strictly to
        // surviving `TARGET_STAY` enemies (`#1618 M2.1`).
        let mut disp_log: Vec<(u8, EnemyDisp)> = Vec::new();
        let start_post_reset = state.post_reset_same_turn;
        let record_enemy_removal = |spec: &mut TurnSpec,
                                    enemy_orig_at: &mut [u8; NUM_CELLS],
                                    cur_st: &MinionsState,
                                    after_st: &MinionsState,
                                    cell: u8| {
            if let Some((def_side, def_unit)) = cur_st.piece_at(cell) {
                if def_side != me && after_st.piece_at(cell) != Some((def_side, def_unit)) {
                    let board_reset = (!start_post_reset && after_st.post_reset_same_turn)
                        || after_st.scores != cur_st.scores;
                    let unsummon = after_st.winner == 0
                        && !board_reset
                        && def_unit.reinforcement_slot().is_some_and(|slot| {
                            after_st.reinforcements[def_side as usize][slot]
                                > cur_st.reinforcements[def_side as usize][slot]
                        });
                    let orig_c = if enemy_orig_at[cell as usize] != NO_CELL {
                        enemy_orig_at[cell as usize]
                    } else {
                        cell
                    };
                    spec.targets[orig_c as usize] = if unsummon {
                        TARGET_UNSUMMON
                    } else {
                        TARGET_KILL
                    };
                    enemy_orig_at[cell as usize] = NO_CELL;
                }
            }
        };
        let cap = 6 * NUM_CELLS;
        for _ in 0..cap {
            if cur.side != me
                || Minions::outcome(&cur) != Outcome::InProgress
                || (!start_post_reset && cur.post_reset_same_turn)
            {
                break;
            }
            let Some(mv) = choose(&cur) else { break };
            let in_spawn = cur.phase == PHASE_SPAWN;
            let repeat_armed = cur.spells.as_deref().is_some_and(|sp| sp.repeat_spell);
            match mv {
                MinionsMove::Move { .. } | MinionsMove::Cycle { .. } => {
                    for entry in &mut terrain_log {
                        if !entry.3 {
                            entry.2 = true;
                        }
                    }
                    // All at once: a cycle's members trade cells.
                    let moved: Vec<(u8, u8)> = mv
                        .relocations()
                        .map(|(f, t)| (origin[f as usize], t))
                        .collect();
                    for (f, _) in mv.relocations() {
                        origin[f as usize] = NO_CELL;
                    }
                    for (o, to) in moved {
                        if o != NO_CELL {
                            if let Some(k) = offset_index(o, to) {
                                spec.moves[o as usize] = k;
                            }
                        }
                        origin[to as usize] = o;
                    }
                }
                MinionsMove::Attack { from: _, to }
                | MinionsMove::AttackSplit { from: _, to, .. } => {
                    for entry in &mut terrain_log {
                        if !entry.3 {
                            entry.2 = true;
                        }
                    }
                    let after = Minions::apply(&cur, &mv);
                    record_enemy_removal(&mut spec, &mut enemy_orig_at, &cur, &after, to);
                    cur = after;
                    continue;
                }
                MinionsMove::Spawn { unit, at } => {
                    for entry in &mut terrain_log {
                        if entry.1 == at && (entry.0.op == TERRAIN_OP_NORMALIZE || !entry.3) {
                            entry.2 = true;
                        }
                    }
                    spec.spawns[at as usize] = unit.0;
                }
                MinionsMove::Exile { at } => {
                    let o = origin[at as usize];
                    let after = Minions::apply(&cur, &mv);
                    // Doomed `Undying` revives in place at `at`; only mark `MOVE_EXILE` when
                    // the unit actually left `at` (`B10`).
                    if after.piece_at(at).is_none_or(|(sd, _)| sd != me) {
                        if o != NO_CELL {
                            spec.moves[o as usize] = MOVE_EXILE;
                            origin[at as usize] = NO_CELL;
                        } else {
                            spec.spawns[at as usize] = 0;
                        }
                    }
                    cur = after;
                    continue;
                }
                MinionsMove::PickNecro(slot) => {
                    spec.necro_pick = slot;
                    break;
                }
                MinionsMove::CastSpell { spell, target } => {
                    let repeated = repeat_armed && !spell.is_duration();
                    if spell == SpellId::ManaWell {
                        spec.spells.use_mana_well = 1;
                        if repeated {
                            let _ = spec.spells.push_repeat_bounced(spell);
                        }
                    } else if spell == SpellId::Repeat {
                        spec.spells.repeat_spent = spec.spells.repeat_spent.saturating_add(1);
                    } else if spell == SpellId::Normalize {
                        if let Some(kind) = cur.terrain_at(target) {
                            terrain_log.push((
                                TerrainOp::new(kind, TERRAIN_OP_NORMALIZE, target, NO_CELL),
                                target,
                                false,
                                in_spawn,
                            ));
                        }
                        if repeated {
                            let _ = spec.spells.push_repeat_bounced(spell);
                        }
                    } else if spell == SpellId::ImpendingDoom {
                        let ward = if (target as usize) < NUM_CELLS && cur.piece_at(target).is_some()
                        {
                            cur.effective_stats_at(target).ward
                        } else {
                            0
                        };
                        let orig_e = if (target as usize) < NUM_CELLS
                            && enemy_orig_at[target as usize] != NO_CELL
                        {
                            enemy_orig_at[target as usize]
                        } else {
                            target
                        };
                        doom_casts.push((orig_e, ward));
                    } else if spell.is_cat1() {
                        if !in_spawn {
                            for entry in &mut terrain_log {
                                if !entry.3 {
                                    entry.2 = true;
                                }
                            }
                        }
                        let ward = if (target as usize) < NUM_CELLS && cur.piece_at(target).is_some()
                        {
                            cur.effective_stats_at(target).ward
                        } else {
                            0
                        };
                        spec.spells.combat_ward_mana =
                            spec.spells.combat_ward_mana.saturating_add(ward);
                        if repeated {
                            let _ = spec.spells.push_repeat_bounced(spell);
                        } else {
                            spec.spells.combat_cards[spell.index()] =
                                spec.spells.combat_cards[spell.index()].saturating_add(1);
                        }
                        let after = Minions::apply(&cur, &mv);
                        if (target as usize) < NUM_CELLS {
                            record_enemy_removal(
                                &mut spec,
                                &mut enemy_orig_at,
                                &cur,
                                &after,
                                target,
                            );
                        }
                        cur = after;
                        continue;
                    } else if spell == SpellId::Trap {
                        if !in_spawn {
                            for entry in &mut terrain_log {
                                if !entry.3 {
                                    entry.2 = true;
                                }
                            }
                        }
                        let ward = if (target as usize) < NUM_CELLS && cur.piece_at(target).is_some()
                        {
                            cur.effective_stats_at(target).ward
                        } else {
                            0
                        };
                        spec.spells.combat_ward_mana =
                            spec.spells.combat_ward_mana.saturating_add(ward);
                        if repeated {
                            let _ = spec.spells.push_repeat_bounced(spell);
                        } else {
                            let ci = spell.index() - SpellId::Stumble.index();
                            spec.spells.cat2a_cards[ci] =
                                spec.spells.cat2a_cards[ci].saturating_add(1);
                        }
                        let after = Minions::apply(&cur, &mv);
                        if (target as usize) < NUM_CELLS {
                            record_enemy_removal(
                                &mut spec,
                                &mut enemy_orig_at,
                                &cur,
                                &after,
                                target,
                            );
                        }
                        cur = after;
                        continue;
                    } else if spell.is_duration() {
                        let _ = spec.spells.push_dur(DurCast::new(spell, target));
                    }
                }
                MinionsMove::CastSpell2 {
                    spell,
                    target,
                    target2,
                } => {
                    let repeated = repeat_armed && !spell.is_duration();
                    if let Some(kind) = spell.terrain_kind() {
                        let vacated = cur.terrains()[kind.index()];
                        terrain_log.push((
                            TerrainOp::new(kind, TERRAIN_OP_SPELL, target2, target),
                            vacated,
                            false,
                            in_spawn,
                        ));
                        if repeated {
                            let _ = spec.spells.push_repeat_bounced(spell);
                        }
                    } else if spell.is_cat1() {
                        if !in_spawn {
                            for entry in &mut terrain_log {
                                if !entry.3 {
                                    entry.2 = true;
                                }
                            }
                        }
                        let ward =
                            if (target2 as usize) < NUM_CELLS && cur.piece_at(target2).is_some() {
                                cur.effective_stats_at(target2).ward
                            } else {
                                0
                            };
                        spec.spells.combat_ward_mana =
                            spec.spells.combat_ward_mana.saturating_add(ward);
                        if repeated {
                            let _ = spec.spells.push_repeat_bounced(spell);
                        } else {
                            spec.spells.combat_cards[spell.index()] =
                                spec.spells.combat_cards[spell.index()].saturating_add(1);
                        }
                        let after = Minions::apply(&cur, &mv);
                        if (target2 as usize) < NUM_CELLS {
                            record_enemy_removal(
                                &mut spec,
                                &mut enemy_orig_at,
                                &cur,
                                &after,
                                target2,
                            );
                        }
                        cur = after;
                        continue;
                    } else if spell.is_cat2a_disp() {
                        if !in_spawn {
                            for entry in &mut terrain_log {
                                if !entry.3 {
                                    entry.2 = true;
                                }
                            }
                        }
                        let ward = if (target as usize) < NUM_CELLS && cur.piece_at(target).is_some()
                        {
                            cur.effective_stats_at(target).ward
                        } else {
                            0
                        };
                        spec.spells.combat_ward_mana =
                            spec.spells.combat_ward_mana.saturating_add(ward);
                        if repeated {
                            let _ = spec.spells.push_repeat_bounced(spell);
                        } else {
                            let ci = spell.index() - SpellId::Stumble.index();
                            spec.spells.cat2a_cards[ci] =
                                spec.spells.cat2a_cards[ci].saturating_add(1);
                        }
                        if (target2 as usize) < NUM_CELLS {
                            let orig_e = enemy_orig_at[target as usize];
                            disp_log.push((orig_e, EnemyDisp::new(target, target2)));
                            enemy_orig_at[target as usize] = NO_CELL;
                            enemy_orig_at[target2 as usize] = orig_e;
                        } else {
                            let after = Minions::apply(&cur, &mv);
                            if (target as usize) < NUM_CELLS {
                                record_enemy_removal(
                                    &mut spec,
                                    &mut enemy_orig_at,
                                    &cur,
                                    &after,
                                    target,
                                );
                            }
                            cur = after;
                            continue;
                        }
                    } else if spell.is_cat3() {
                        for entry in &mut terrain_log {
                            let hit = entry.1 != NO_CELL
                                && (entry.1 == target2
                                    || (spell == SpellId::Portal && entry.1 == target));
                            if hit && (entry.0.op == TERRAIN_OP_NORMALIZE || !entry.3) {
                                entry.2 = true;
                            }
                        }
                        if repeated {
                            let _ = spec.spells.push_repeat_bounced(spell);
                        }
                    }
                }
                MinionsMove::SpawnTerrain { unit, terrain, dst } => {
                    if let Some(kind) = TerrainKind::from_u8(terrain) {
                        let vacated = cur.terrains()[kind.index()];
                        terrain_log.push((
                            TerrainOp::new(kind, TERRAIN_OP_NATIVE, dst, unit),
                            vacated,
                            false,
                            in_spawn,
                        ));
                    }
                }
                MinionsMove::CastSpell3 {
                    spell,
                    target,
                    target2,
                    arg,
                } => {
                    if spell == SpellId::Terraform {
                        if let Some(kind) = TerrainKind::from_u8(arg) {
                            let vacated = cur.terrains()[kind.index()];
                            terrain_log.push((
                                TerrainOp::new(kind, TERRAIN_OP_TERRAFORM, target2, target),
                                vacated,
                                false,
                                in_spawn,
                            ));
                        }
                    }
                }
                MinionsMove::DiscardSpell { spell } => {
                    let _ = spec.spells.push_discard(spell);
                }
                MinionsMove::PickSpell { idx } => {
                    spec.spells.pick_offer = idx + 1;
                }
                MinionsMove::Buy(_) | MinionsMove::EndPhase | MinionsMove::Resign => {}
            }
            cur.apply_in_place(&mv);
        }
        // `#1620 M6.3`: classify each `ImpendingDoom` cast as EOT `durs` iff the target
        // survived to EOT; otherwise record in `combat_dooms` + `combat_doom_ward_mana`.
        for (orig_e, ward) in doom_casts {
            let survived_at = (0..NUM_CELLS as u8).find(|&c| {
                enemy_orig_at[c as usize] == orig_e
                    && cur.piece_at(c).is_some_and(|(sd, _)| sd != me)
            });
            if let Some(cur_c) = survived_at {
                let _ = spec
                    .spells
                    .push_dur(DurCast::new(SpellId::ImpendingDoom, cur_c));
            } else {
                spec.spells.combat_dooms = spec.spells.combat_dooms.saturating_add(1);
                spec.spells.combat_doom_ward_mana =
                    spec.spells.combat_doom_ward_mana.saturating_add(ward);
            }
        }
        // `#1618 M2.1`: keep ONLY surviving `TARGET_STAY` enemy displacements in `spec.spells.disps`.
        for (orig_e, disp) in disp_log {
            if (orig_e as usize) < NUM_CELLS && spec.targets[orig_e as usize] == TARGET_STAY {
                let survived = (0..NUM_CELLS as u8).any(|c| {
                    enemy_orig_at[c as usize] == orig_e
                        && cur.piece_at(c).is_some_and(|(sd, _)| sd != me)
                });
                if survived {
                    let _ = spec.spells.push_disp(disp);
                }
            }
        }
        for (op, _, must_be_cs, _) in terrain_log {
            if must_be_cs {
                let _ = spec.spells.push_cs_terrain_op(op);
            } else {
                let _ = spec.spells.push_end_terrain_op(op);
            }
        }
        spec.spells.canonicalize();
        spec
    }

    pub fn random_plausible<R: Rng + ?Sized>(state: &MinionsState, rng: &mut R) -> Self {
        let mut s = Self::empty();
        let me = state.side;
        let enemy = side_bb(state, 1 - me);
        let mut claimed: Bb = 0;

        for c in 0..NUM_CELLS as u8 {
            let Some((side, _)) = state.piece_at(c) else {
                continue;
            };
            if side != me {
                continue;
            }
            let st = state.effective_stats_at(c);
            let pass = state.passable_bb_for_stats(&st, enemy);
            // Destination must be empty and unclaimed, so declarations don't
            // collide — the same masking the diffusion sampler will do.
            let open = reachable(bit(c), st.speed, pass) & empty_bb(state) & !claimed;
            let choices: Vec<u8> = (0..N_OFFSETS as u8)
                .filter(|&k| {
                    let d = MOVE_DEST[c as usize][k as usize];
                    k == 0 || (d != NO_CELL && has(open, d))
                })
                .collect();
            let k = choices[rng.gen_range(0..choices.len())];
            s.moves[c as usize] = k;
            let d = MOVE_DEST[c as usize][k as usize];
            if k != 0 && d != NO_CELL {
                claimed |= bit(d);
            }
        }

        for c in cells(enemy) {
            let can_unsummon = !state.effective_stats_at(c).persistent;
            s.targets[c as usize] = match rng.gen_range(0..3u8) {
                0 => TARGET_STAY,
                1 => TARGET_KILL,
                _ if can_unsummon => TARGET_UNSUMMON,
                _ => TARGET_KILL,
            };
        }

        let mut purse = state.money[me as usize];
        for at in state.spawn_cells(me) {
            let affordable: Vec<Unit> = BUYABLE
                .iter()
                .copied()
                .filter(|&u| {
                    if !state.roster.is_occupied(u) || !state.can_spawn_at(u, at) {
                        return false;
                    }
                    let st = state.buyable_stats(u);
                    let slot = u.reinforcement_slot().expect("buyable");
                    state.reinforcements[me as usize][slot] > 0
                        || (state.can_buy(me, u) && st.cost <= purse)
                })
                .collect();
            if affordable.is_empty() || rng.gen_bool(0.5) {
                continue;
            }
            let u = affordable[rng.gen_range(0..affordable.len())];
            s.spawns[at as usize] = u.0;
            purse = purse.saturating_sub(state.buyable_stats(u).cost);
        }
        s
    }
}

impl Debug for TurnSpec {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        writeln!(f, "TurnSpec {{")?;
        if self.necro_pick != NO_NECRO_PICK {
            let name = ADV_NECRO_FULL_NAMES
                .get(self.necro_pick as usize)
                .copied()
                .unwrap_or("?");
            writeln!(f, "  pick_necro {name}")?;
        }
        for (c, &m) in self.moves.iter().enumerate() {
            let (t, sp) = (self.targets[c], self.spawns[c]);
            if m == NO_MOVE && t == TARGET_STAY && sp == 0 {
                continue;
            }
            write!(f, "  {}:", cell_name(c as u8))?;
            if m == MOVE_EXILE {
                write!(f, " exile")?;
            } else if m != NO_MOVE && m != 0 {
                if let Some(d) = move_dest_opt(c, m) {
                    write!(f, " ->{}", cell_name(d as u8))?;
                }
            }
            match t {
                TARGET_KILL => write!(f, " kill")?,
                TARGET_UNSUMMON => write!(f, " unsummon")?,
                _ => {}
            }
            if sp != 0 {
                if let Some(u) = Unit::from_index(sp) {
                    write!(f, " spawn {}", u.fallback_name())?;
                }
            }
            writeln!(f)?;
        }
        write!(f, "}}")
    }
}

/// Which declaration variables actually exist in a position. Cells outside these
/// masks have nothing to declare, so the sampler never proposes for them and the
/// trainer never masks them.
#[derive(Clone, Copy, Debug)]
pub struct LiveMask {
    /// Cells holding one of our units — these have a move to declare.
    pub moves: Bb,
    /// Cells holding an enemy — these have a fate to declare.
    pub targets: Bb,
    /// Empty cells next to one of our spawners.
    pub spawns: Bb,
}

impl LiveMask {
    pub fn of(state: &MinionsState) -> Self {
        let me = state.side;
        let spawns = state.spawn_bb(me);
        Self {
            moves: side_bb(state, me),
            targets: side_bb(state, 1 - me),
            spawns,
        }
    }

    /// Total number of variables to decide — the `n` that sets `T = n` in the
    /// sampler's exact-density diagnostic mode.
    pub fn count(&self) -> usize {
        (self.moves.count_ones() + self.targets.count_ones() + self.spawns.count_ones()) as usize
    }
}

/// A declaration under construction: values, plus which of them are committed.
#[derive(Clone, Copy)]
pub struct Partial {
    pub spec: TurnSpec,
    /// Bit 0 move, bit 1 target, bit 2 spawn.
    pub committed: [u8; NUM_CELLS],
}

pub const C_MOVE: u8 = 1;
pub const C_TARGET: u8 = 2;
pub const C_SPAWN: u8 = 4;

impl Default for Partial {
    fn default() -> Self {
        Self::new()
    }
}

impl Partial {
    pub const fn new() -> Self {
        Self {
            spec: TurnSpec::empty(),
            committed: [0; NUM_CELLS],
        }
    }

    #[inline]
    pub fn is_committed(&self, cell: u8, field: u8) -> bool {
        self.committed[cell as usize] & field != 0
    }

    #[inline]
    pub fn commit(&mut self, cell: u8, field: u8, value: u8) {
        match field {
            C_MOVE => self.spec.moves[cell as usize] = value,
            C_TARGET => self.spec.targets[cell as usize] = value,
            _ => self.spec.spawns[cell as usize] = value,
        }
        self.committed[cell as usize] |= field;
    }

    /// A [`Partial`] with every live variable of `spec` marked committed — the
    /// form the energy head scores, since `f` sees whole declarations.
    pub fn fully_committed(spec: &TurnSpec, live: &LiveMask) -> Self {
        let mut p = Self {
            spec: *spec,
            committed: [0; NUM_CELLS],
        };
        for c in crate::bitboard::cells(live.moves) {
            p.committed[c as usize] |= C_MOVE;
        }
        for c in crate::bitboard::cells(live.targets) {
            p.committed[c as usize] |= C_TARGET;
        }
        for c in crate::bitboard::cells(live.spawns) {
            p.committed[c as usize] |= C_SPAWN;
        }
        p
    }

    /// Write the `DECL_PLANES × NUM_CELLS` conditioning planes, channel-major to
    /// match a `(C, H, W)` conv input.
    pub fn write_planes(&self, out: &mut [f32]) {
        self.write_planes_inner(out, true)
    }

    /// As [`Self::write_planes`] but without the move-commit plane, for the
    /// energy head — see [`ENERGY_PLANES`].
    pub fn write_energy_planes(&self, out: &mut [f32]) {
        self.write_planes_inner(out, false)
    }

    fn write_planes_inner(&self, out: &mut [f32], commit_plane: bool) {
        let width = if commit_plane {
            DECL_PLANES
        } else {
            ENERGY_PLANES
        };
        debug_assert_eq!(out.len(), width * NUM_CELLS);
        out.fill(0.0);
        // Everything after the move fields shifts down one when the commit
        // plane is absent.
        let base = if commit_plane { 3 } else { 2 };
        let plane = |i: usize, c: usize| i * NUM_CELLS + c;
        for c in 0..NUM_CELLS {
            if self.committed[c] & C_MOVE != 0 {
                let k = self.spec.moves[c];
                if (k as usize) < N_OFFSETS {
                    let (dx, dy) = OFFSETS[k as usize];
                    out[plane(0, c)] = dx as f32 / 3.0;
                    out[plane(1, c)] = dy as f32 / 3.0;
                }
                if commit_plane {
                    out[plane(2, c)] = 1.0;
                }
            }
            // No separate commit plane for targets or spawns: both are one-hot
            // over a class set that already includes the "nothing" option, so an
            // uncommitted variable is all-zeros and a committed one always has
            // exactly one bit set. The old planes 6 and 13 were exactly
            // `sum(planes 3..5)` and `sum(planes 7..12)`.
            //
            // Moves are different, and plane 2 stays: offset 0 is "stay", so a
            // cell committed to staying writes (0, 0) — indistinguishable from
            // the uncommitted default without the flag.
            if self.committed[c] & C_TARGET != 0 {
                let t = (self.spec.targets[c] as usize).min(N_TARGETS - 1);
                out[plane(base + t, c)] = 1.0;
            }
            if self.committed[c] & C_SPAWN != 0 {
                let sp = (self.spec.spawns[c] as usize).min(N_SPAWNS - 1);
                out[plane(base + N_TARGETS + sp, c)] = 1.0;
            }
        }
    }
}

// ── Realization ───────────────────────────────────────────────────────────────

/// How much of a declaration actually happened. Low fidelity means the policy is
/// declaring fantasies and the realizer is quietly papering over it, so this is
/// logged per generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fidelity {
    pub declared_moves: u32,
    pub done_moves: u32,
    pub declared_kills: u32,
    pub done_kills: u32,
    pub declared_spawns: u32,
    pub done_spawns: u32,
    /// Fixed-point iterations used, for tuning the loop bound.
    pub iterations: u32,
    /// Times the *complete search* ran — greedy fell short and the cheap
    /// deficiency certificate could not settle it.
    pub solver_calls: u32,
    /// Times that search found an assignment greedy had missed.
    pub solver_rescued: u32,
    /// Times the declaration was *proven* unrealizable — by the deficiency
    /// bound or by an exhausted search — so dropping it is correct rather than
    /// a guess.
    pub certified_infeasible: u32,
    /// Times it ran out of budget — neither realized nor disproven. This is the
    /// only case where the realizer is genuinely guessing, so watch it.
    pub unresolved: u32,
}

#[derive(Clone, Debug)]
pub struct Realized {
    /// The legal atomic sequence, including the `EndPhase`s that close the turn.
    pub actions: Vec<MinionsMove>,
    /// State after applying `actions`.
    pub next: MinionsState,
    /// What actually happened — the spec the nets score and train on.
    pub spec: TurnSpec,
    pub fidelity: Fidelity,
}

#[inline]
fn side_bb(s: &MinionsState, side: u8) -> Bb {
    s.side_bb(side)
}

#[inline]
fn empty_bb(s: &MinionsState) -> Bb {
    s.empty_bb()
}

/// Damage `attacker` contributes toward killing `target`.
///
/// `Unsummon` is target-dependent, which is easy to get wrong: against a
/// *non-persistent* unit it removes the unit outright rather than damaging it —
/// that is a [`TARGET_UNSUMMON`] declaration, not a contribution to a damage
/// pool, and the owner keeps the unit instead of paying a rebate. Against a
/// *persistent* unit it deals 1, which can be the finishing blow: a ghost
/// (defense 4) dies to a serpent's 3 plus a necromancer's 1.
#[inline]
pub(crate) fn kill_damage_against(
    state: &MinionsState,
    att_side: u8,
    attacker: Unit,
    def_side: u8,
    target: Unit,
) -> u8 {
    match state.stats_for(att_side, attacker).attack {
        Attack::Damage(d) => d,
        Attack::Unsummon(k) => {
            if state.stats_for(def_side, target).persistent {
                k
            } else {
                0
            }
        }
    }
}

/// Cell-aware kill damage `att_cell` contributes against `def_cell`, honoring active durations (`W6`).
#[inline]
pub(crate) fn kill_damage_against_cells(state: &MinionsState, att_cell: u8, def_cell: u8) -> u8 {
    match state.effective_stats_at(att_cell).attack {
        Attack::Damage(d) => d,
        Attack::Unsummon(k) => {
            if state.effective_stats_at(def_cell).persistent {
                k
            } else {
                0
            }
        }
    }
}

#[inline]
fn can_exile_hit(state: &MinionsState, att_cell: u8, def_cell: u8, want_target: u8) -> bool {
    if state.is_force_backed(def_cell) || !state.taunt_allows(att_cell, def_cell) {
        return false;
    }
    match want_target {
        TARGET_KILL => kill_damage_against_cells(state, att_cell, def_cell) > 0,
        TARGET_UNSUMMON => {
            if !state.can_enemy_have_unsummon_fate(def_cell) {
                return false;
            }
            let sc = state.unit_dur_at(def_cell).soul_catcher_count() > 0;
            if sc {
                kill_damage_against_cells(state, att_cell, def_cell) > 0
                    || (!state.effective_stats_at(def_cell).persistent
                        && matches!(state.effective_stats_at(att_cell).attack, Attack::Unsummon(_)))
            } else {
                !state.effective_stats_at(def_cell).persistent
                    && matches!(state.effective_stats_at(att_cell).attack, Attack::Unsummon(_))
            }
        }
        _ => false,
    }
}

/// Compile `spec` into a legal turn from `state`.
/// Field weights for [`distance`].
///
/// Deliberately asymmetric. Movement is smooth in value — a unit one hex off is
/// a nearly equivalent turn — but combat is not: a declaration that kills the
/// necromancer and one that does not are worlds apart no matter how similar the
/// movement. Blurring those together is the way a kernel makes search *worse*
/// than plain PUCT, so target mismatches count double.
pub const W_MOVE: f32 = 1.0;
pub const W_TARGET: f32 = 2.0;
pub const W_SPAWN: f32 = 1.0;

/// Resolve a declared move to its destination cell, or the origin for "stay".
#[inline]
fn declared_dest(c: u8, k: u8) -> u8 {
    move_dest_opt(c as usize, k).map_or(c, |d| d as u8)
}

/// Distance between two turn declarations at the same state, in `[0, W_MOVE +
/// W_TARGET + W_SPAWN]`.
///
/// This is the metric the KR-PUCT kernel regresses over: turns that move the
/// same units to nearby hexes, assign the same fates to the same enemies and
/// buy the same things are "near", and near turns share search statistics.
///
/// Indexed by **origin cell** throughout, because within one turn each unit
/// moves at most once, so its origin identifies it for the whole turn — the
/// same invariant `realize` relies on. A unit that stays has `dest == origin`,
/// so "moved vs did not move" needs no special case; it falls out as distance.
///
/// Denominators are properties of the *state*, not of the pair, so the metric
/// is comparable across candidates at one node — which is all the kernel needs.
pub fn distance(state: &MinionsState, a: &TurnSpec, b: &TurnSpec) -> f32 {
    let me = state.side;

    let (mut move_sum, mut n_units) = (0.0f32, 0u32);
    let (mut target_diff, mut n_enemies) = (0u32, 0u32);
    for c in 0..NUM_CELLS as u8 {
        match state.piece_at(c) {
            Some((sd, _)) if sd == me => {
                n_units += 1;
                let ka = a.moves[c as usize];
                let kb = b.moves[c as usize];
                if ka == MOVE_EXILE || kb == MOVE_EXILE {
                    if ka != kb {
                        move_sum += 3.0;
                    }
                } else {
                    let da = declared_dest(c, ka);
                    let db = declared_dest(c, kb);
                    move_sum += dist(da, db) as f32;
                }
            }
            Some(_) => {
                n_enemies += 1;
                if a.targets[c as usize] != b.targets[c as usize] {
                    target_diff += 1;
                }
            }
            None => {}
        }
    }

    let mut spawn_diff = 0u32;
    let mut n_spawn = 0u32;
    for c in state.spawn_cells(me) {
        n_spawn += 1;
        if a.spawns[c as usize] != b.spawns[c as usize] {
            spawn_diff += 1;
        }
    }

    // MAX_SPEED normalises the move term: 3 is the largest hex distance any unit
    // can declare, so a unit sent to opposite extremes contributes 1.0.
    const MAX_SPEED: f32 = 3.0;
    let mv = if n_units == 0 {
        0.0
    } else {
        move_sum / (MAX_SPEED * n_units as f32)
    };
    let tg = if n_enemies == 0 {
        0.0
    } else {
        target_diff as f32 / n_enemies as f32
    };
    let sp = if n_spawn == 0 {
        0.0
    } else {
        spawn_diff as f32 / n_spawn as f32
    };
    W_MOVE * mv + W_TARGET * tg + W_SPAWN * sp
}

/// Gaussian kernel over [`distance`]. `sigma <= 0` yields a hard delta, which
/// makes KR-PUCT collapse to exactly the PUCT it replaces — the identity that
/// keeps the flat search available as a mode.
#[inline]
pub fn kernel(state: &MinionsState, a: &TurnSpec, b: &TurnSpec, sigma: f32) -> f32 {
    if sigma <= 0.0 {
        return if a == b { 1.0 } else { 0.0 };
    }
    let d = distance(state, a, b);
    (-(d * d) / (2.0 * sigma * sigma)).exp()
}

/// Execute declaration `spec` at `state`: the legal turn it describes, as far as
/// the position allows.
///
/// Resolved in the mover's canonical frame (the side to move as side 0), then
/// rotated back. Resolution is order-dependent -- units move in cell order, and
/// a unit that moves first can free or take a cell another one wanted -- and
/// the 180° rotation reverses that order. Resolved in the real frame, the same
/// declaration reached a different position for 2.1% of side-1 turns than it
/// did in the canonical frame the sampler proposes and scores in, so the
/// search played a turn the nets never saw. Pinning the frame to the mover
/// makes `realize` commute with the rotation exactly.
pub fn realize(state: &MinionsState, spec: &TurnSpec) -> Realized {
    if spec.spells.pcb_mode >= 1 {
        if let Ok(actions) = realize_pcb_turn(state, spec) {
            let mut next = state.clone();
            for mv in &actions {
                next.apply_in_place(mv);
            }
            return Realized {
                actions,
                next,
                spec: *spec,
                fidelity: Fidelity::default(),
            };
        }
    }
    if state.side == 0 {
        return realize_canonical(state, spec);
    }
    let r = realize_canonical(&state.rotated(), &spec.rotated());
    Realized {
        actions: r.actions.iter().map(MinionsMove::rotated).collect(),
        next: r.next.rotated(),
        spec: r.spec.rotated(),
        fidelity: r.fidelity,
    }
}

/// Hoist `CastSpell(ManaWell, NO_CELL)` (or `Repeat -> ManaWell` if bounced) at `t_pre`
/// before mid-turn combat/displacement/terrain spells (`#1617 M7`, `#1618 M3.1`).
fn maybe_hoist_mana_well(
    s: &mut MinionsState,
    spec: &SpellTurnSpec,
    out_spells: Option<&mut SpellTurnSpec>,
    actions: &mut Vec<MinionsMove>,
) {
    if !s.spells_enabled || spec.use_mana_well == 0 || s.side_has_inf_mana(s.side) {
        return;
    }
    let mw_mv = MinionsMove::CastSpell {
        spell: SpellId::ManaWell,
        target: NO_CELL,
    };
    let mw_code = (SpellId::ManaWell as u8) + 1;
    let mw_bounced = spec.repeat_bounced_plus1.contains(&mw_code);
    let mut rep_cast = false;
    if mw_bounced && !s.spells.as_deref().is_some_and(|sp| sp.repeat_spell) {
        let rep_mv = MinionsMove::CastSpell {
            spell: SpellId::Repeat,
            target: NO_CELL,
        };
        if Minions::is_legal(s, &rep_mv) {
            let probe = Minions::apply(s, &rep_mv);
            if Minions::is_legal(&probe, &mw_mv) {
                *s = probe;
                actions.push(rep_mv);
                rep_cast = true;
            }
        }
    }
    if Minions::is_legal(s, &mw_mv) {
        let was_armed = s.spells.as_deref().is_some_and(|sp| sp.repeat_spell);
        s.apply_in_place(&mw_mv);
        actions.push(mw_mv);
        if let Some(out) = out_spells {
            out.use_mana_well = 1;
            if rep_cast {
                out.repeat_spent = out.repeat_spent.saturating_add(1);
            }
            if rep_cast || was_armed {
                let _ = out.push_repeat_bounced(SpellId::ManaWell);
            }
        }
    }
}

/// Remove already-emitted Hook (f2) `WingClip` entries from `spec.durs` so EOT `realize_spells`
/// does not attempt to cast them a second time (`#1618 M3.2`).
fn strip_emitted_durs(spec: &SpellTurnSpec, emitted: &[bool; MAX_DUR_CASTS]) -> SpellTurnSpec {
    if !emitted.iter().any(|&b| b) {
        return *spec;
    }
    let mut filtered = *spec;
    filtered.n_durs = 0;
    filtered.durs = [DurCast {
        spell: 0,
        target: 0,
    }; MAX_DUR_CASTS];
    for (idx, &dc) in spec.durs_slice().iter().enumerate() {
        if idx < MAX_DUR_CASTS && emitted[idx] {
            continue;
        }
        let _ = filtered.push_dur(dc);
    }
    filtered
}

/// Try chipping undamaged enemy `target` using a legal non-lethal `Attack`/`AttackSplit(1)`
/// Select and apply a single non-lethal Keep -> Chip attack onto undamaged enemy `target`,
/// matching `steps.rs::find_best_keep_chipper_with_deal` (`(tier, deg, deal, from)` priority and
/// `used_chippers` exclusion) when `absorb_count() == 0`, and delegating to
/// `Minions::choose_doom_chips(s, &[target])` when `absorb_count() > 0`.
fn chip_enemy_preferring_ex(
    s: &mut MinionsState,
    target: u8,
    preferred_chippers: Bb,
    used_chippers: &mut Bb,
    actions: &mut Vec<MinionsMove>,
) {
    let me = s.side;
    if s.piece_at(target).is_none_or(|(sd, _)| sd == me)
        || s.damage_on(target) > 0
        || s.is_force_backed(target)
    {
        return;
    }
    let est_t = s.effective_stats_at(target);
    if est_t.necromancer {
        return;
    }
    let rem_hp = est_t.defense.saturating_sub(s.damage_on(target));
    if rem_hp <= 1 {
        return;
    }
    if s.unit_dur_at(target).absorb_count() == 0 {
        let rem_crit = s
            .spells
            .as_deref()
            .map_or(0, |sp| sp.crit_stacks[target as usize]);
        let crit_mult = if rem_crit > 0 { 2u16 } else { 1u16 };
        let enemies = s.side_bb(1 - me);
        let all_friends = side_bb(s, me);
        for skip_used in [true, false] {
            if !skip_used && *used_chippers == 0 {
                break;
            }
            let cand_bb = if skip_used {
                all_friends & !*used_chippers
            } else {
                all_friends
            };
            let mut best: Option<((u8, u8, u16, u8), MinionsMove, MinionsState)> = None;
            for from in cells(cand_bb) {
                let Some((_, u)) = s.piece_at(from) else {
                    continue;
                };
                if !s.can_attack_piece(from, u) {
                    continue;
                }
                let fst = s.effective_stats_at(from);
                if dist(from, target) > u32::from(fst.range) || !s.taunt_allows(from, target) {
                    continue;
                }
                let (deal, mv) = match fst.attack {
                    Attack::Damage(0) => continue,
                    Attack::Damage(_) if fst.flurry => {
                        if crit_mult < rem_hp {
                            (
                                crit_mult,
                                MinionsMove::AttackSplit {
                                    from,
                                    to: target,
                                    dmg: 1,
                                },
                            )
                        } else {
                            continue;
                        }
                    }
                    Attack::Damage(d) => {
                        let eff = u16::from(d).saturating_mul(crit_mult);
                        if eff >= 1 && eff < rem_hp {
                            (eff, MinionsMove::Attack { from, to: target })
                        } else {
                            continue;
                        }
                    }
                    Attack::Unsummon(_) => {
                        if est_t.persistent && crit_mult < rem_hp {
                            (crit_mult, MinionsMove::Attack { from, to: target })
                        } else {
                            continue;
                        }
                    }
                };
                let moved = (s.pstate[from as usize] & MOVED) != 0;
                let in_c = has(preferred_chippers, from);
                let tier = match (in_c, moved) {
                    (true, true) => 0u8,
                    (true, false) => 1u8,
                    (false, true) => 2u8,
                    (false, false) => 3u8,
                };
                let deg = (cells(enemies & attack_ring(from, fst.range))
                    .filter(|&e| s.damage_on(e) == 0)
                    .count())
                .min(255) as u8;
                let key = (tier, deg, deal, from);
                if best.as_ref().is_some_and(|(bk, _, _)| key >= *bk) {
                    continue;
                }
                if Minions::is_legal(s, &mv) {
                    let probe = Minions::apply(s, &mv);
                    if probe.piece_at(target).is_some_and(|(sd, _)| sd != me)
                        && probe.damage_on(target) > 0
                    {
                        best = Some((key, mv, probe));
                    }
                }
            }
            if let Some(((_, _, _, from), mv, probe)) = best {
                *s = probe;
                actions.push(mv);
                *used_chippers |= bit(from);
                return;
            }
        }
        return;
    }
    if let Some(chips) = Minions::choose_doom_chips(s, &[target]) {
        for cmv in chips {
            if Minions::is_legal(s, &cmv) {
                if let MinionsMove::Attack { from, .. } | MinionsMove::AttackSplit { from, .. } =
                    cmv
                {
                    *used_chippers |= bit(from);
                }
                s.apply_in_place(&cmv);
                actions.push(cmv);
            }
        }
    }
}

#[cfg(test)]
fn chip_enemy_preferring(
    s: &mut MinionsState,
    target: u8,
    preferred_chippers: Bb,
    actions: &mut Vec<MinionsMove>,
) {
    let mut used_chippers: Bb = 0;
    chip_enemy_preferring_ex(s, target, preferred_chippers, &mut used_chippers, actions);
}

/// Realize mid-turn `PHASE_ATTACK` surviving-enemy Cat 2a displacements (`spec.spells.disps`)
/// with Hook (f2) pre-displacement `WingClip` (`#1618 M3.2`) AND Wave-5 Hook (b) `choose_doom_chips`
/// (`#1620 M7.3`), strictly BEFORE `EndPhase`.
///
/// Returns `emitted_durs[idx] == true` for any `DurCast` in `spec.spells.durs` already cast via
/// Hook (f2) so EOT `realize_spells` skips it.
fn realize_phase_attack_disps_and_doom_chips(
    s: &mut MinionsState,
    spec: &TurnSpec,
    preferred_chippers: Bb,
    mut out_spells: Option<&mut SpellTurnSpec>,
    actions: &mut Vec<MinionsMove>,
) -> [bool; MAX_DUR_CASTS] {
    let mut emitted_durs = [false; MAX_DUR_CASTS];
    if !s.spells_enabled || s.winner != 0 || s.phase != PHASE_ATTACK {
        return emitted_durs;
    }
    let me = s.side;

    // 1. Wave-6 mid-turn `PHASE_ATTACK` displacements + Hook (f2) `WingClip` (`#1618 M3.2`).
    let disps = spec.spells.disps_slice();
    if !disps.is_empty() {
        maybe_hoist_mana_well(s, &spec.spells, out_spells.as_deref_mut(), actions);
        let mut rem_cat2a = spec.spells.cat2a_cards;
        let mut rem_bounced = spec.spells.repeat_bounced_plus1;
        let mut used_chippers: Bb = 0;
        for (di, &disp) in disps.iter().enumerate() {
            let h1 = disp.src;
            let h2 = disp.dst;
            if (h1 as usize) >= NUM_CELLS || (h2 as usize) >= NUM_CELLS {
                continue;
            }
            if s.piece_at(h1).is_none_or(|(sd, _)| sd == me) {
                continue;
            }
            // Trace final resting cell of this enemy across subsequent `disps` for Hook (f2).
            let mut h_final = h2;
            for next_d in &disps[(di + 1)..] {
                if next_d.src == h_final {
                    h_final = next_d.dst;
                }
            }
            // Hook (f2) Pre-Displacement `WingClip`: cast strictly at the plain->terrain
            // transition (`terrain_at(h1).is_none() && terrain_at(h2).is_some()`) matching
            // `dc.target == h_final` so flyers aren't grounded before water hexes and another
            // enemy's `WingClip` is never stolen (`B9`).
            if s.terrain_at(h1).is_none() && s.terrain_at(h2).is_some() {
                for (dur_idx, &dc) in spec.spells.durs_slice().iter().enumerate() {
                    if dur_idx >= MAX_DUR_CASTS || emitted_durs[dur_idx] {
                        continue;
                    }
                    if dc.spell_id() == Some(SpellId::WingClip) && dc.target == h_final {
                        let wc_mv = MinionsMove::CastSpell {
                            spell: SpellId::WingClip,
                            target: h1,
                        };
                        if Minions::is_legal(s, &wc_mv) {
                            s.apply_in_place(&wc_mv);
                            actions.push(wc_mv);
                            emitted_durs[dur_idx] = true;
                            if let Some(out) = out_spells.as_deref_mut() {
                                let _ = out.push_dur(dc);
                            }
                        }
                    }
                }
            }
            // Keep -> Chip in `PHASE_ATTACK` if enemy is undamaged (`#1618 M3.2`), preferring
            // committed combat chippers so non-combat PCB walkers stay mobile (`B9`).
            if s.damage_on(h1) == 0 {
                chip_enemy_preferring_ex(
                    s,
                    h1,
                    preferred_chippers,
                    &mut used_chippers,
                    actions,
                );
            }
            if s.piece_at(h1).is_none_or(|(sd, _)| sd == me) || s.damage_on(h1) == 0 {
                continue;
            }
            // Select legal Cat 2a displacement card for `h1 -> h2` (preferring declared `cat2a_cards`
            // / bounced cards, prioritizing `Trap` on non-lethal targets when `rem_cat2a[Trap] > 0`).
            let d12 = dist(h1, h2);
            let trap_non_lethal =
                u16::from(s.damage_on(h1)).saturating_add(1) < s.effective_stats_at(h1).defense;
            let order: &[SpellId] = if d12 == 2 {
                &[SpellId::DoubleStumble]
            } else if rem_cat2a[4] > 0 && trap_non_lethal {
                &[
                    SpellId::Trap,
                    SpellId::ForceBack,
                    SpellId::Stumble,
                    SpellId::WildCard,
                    SpellId::DoubleStumble,
                ]
            } else {
                &[
                    SpellId::ForceBack,
                    SpellId::Stumble,
                    SpellId::WildCard,
                    SpellId::Trap,
                    SpellId::DoubleStumble,
                ]
            };
            let mut cast_done = false;
            for pass_declared_first in [true, false] {
                for &sp_id in order {
                    let ci = sp_id.index() - SpellId::Stumble.index();
                    let bounced_code = (sp_id as u8) + 1;
                    let bounce_slot = rem_bounced.iter().position(|&c| c == bounced_code);
                    if pass_declared_first && rem_cat2a[ci] == 0 && bounce_slot.is_none() {
                        continue;
                    }
                    let mv = MinionsMove::CastSpell2 {
                        spell: sp_id,
                        target: h1,
                        target2: h2,
                    };
                    let hand_now = s
                        .spells
                        .as_deref()
                        .map_or(0, |sp| sp.cold.hands[me as usize][sp_id.index()]);
                    let already_armed = s.spells.as_deref().is_some_and(|sp| sp.repeat_spell);
                    // Check target spell legality BEFORE casting `Repeat` so an illegal `mv`
                    // never leaves `Repeat` armed (`B9`)!
                    if let Some(bslot) = bounce_slot {
                        if hand_now >= 1 && !already_armed {
                            let rmv = MinionsMove::CastSpell {
                                spell: SpellId::Repeat,
                                target: NO_CELL,
                            };
                            if Minions::is_legal(s, &rmv) {
                                let mut probe = s.clone();
                                probe.apply_in_place(&rmv);
                                if Minions::is_legal(&probe, &mv) {
                                    probe.apply_in_place(&mv);
                                    *s = probe;
                                    actions.push(rmv);
                                    actions.push(mv);
                                    rem_bounced[bslot] = 0;
                                    if let Some(out) = out_spells.as_deref_mut() {
                                        let _ = out.push_disp(disp);
                                        out.repeat_spent = out.repeat_spent.saturating_add(1);
                                        let _ = out.push_repeat_bounced(sp_id);
                                    }
                                    cast_done = true;
                                    break;
                                }
                            }
                        }
                    }
                    if Minions::is_legal(s, &mv) {
                        s.apply_in_place(&mv);
                        actions.push(mv);
                        if already_armed {
                            if let Some(bslot) = bounce_slot {
                                rem_bounced[bslot] = 0;
                            }
                            if let Some(out) = out_spells.as_deref_mut() {
                                let _ = out.push_disp(disp);
                                let _ = out.push_repeat_bounced(sp_id);
                            }
                        } else {
                            rem_cat2a[ci] = rem_cat2a[ci].saturating_sub(1);
                            if let Some(out) = out_spells.as_deref_mut() {
                                let _ = out.push_disp(disp);
                                out.cat2a_cards[ci] = out.cat2a_cards[ci].saturating_add(1);
                            }
                        }
                        cast_done = true;
                        break;
                    }
                }
                if cast_done {
                    break;
                }
            }
        }
    }

    // 2. Wave-5 Hook (b) `choose_doom_chips` (`#1620 M7.3`): emit real `Attack`/`AttackSplit`
    //    moves in `PHASE_ATTACK` for every undamaged `ImpendingDoom` target in `spec.spells.durs`.
    let mut doom_targets: Vec<u8> = Vec::new();
    for &dc in spec.spells.durs_slice() {
        if dc.spell_id() == Some(SpellId::ImpendingDoom)
            && (dc.target as usize) < NUM_CELLS
            && s.piece_at(dc.target).is_some_and(|(sd, _)| sd != me)
            && s.damage_on(dc.target) == 0
            && !doom_targets.contains(&dc.target)
        {
            doom_targets.push(dc.target);
        }
    }
    if !doom_targets.is_empty() {
        if let Some(chips) = Minions::choose_doom_chips(s, &doom_targets) {
            for cmv in chips {
                if Minions::is_legal(s, &cmv) {
                    s.apply_in_place(&cmv);
                    actions.push(cmv);
                }
            }
        }
    }

    emitted_durs
}

/// Extract strictly combat-phase `(combat_rep, combat_bounced_plus1, combat_cat2a_casts)` from
/// a whole-turn `SpellTurnSpec` (`N3`), excluding post-combat/hoisted bounces (`ManaWell`,
/// `Stumble`, `DoubleStumble`, `ForceBack`, `Normalize`, terrain/PCB spells) and Cat 2a cards
/// accounted for by `spec.disps`.
fn combat_spell_intent(sp: &SpellTurnSpec) -> (u8, [u8; 2], u8) {
    let cat2a_sum: u8 = sp.cat2a_cards.iter().copied().sum();
    let mut cat2a_bounced = 0u8;
    for &code in &sp.repeat_bounced_plus1 {
        if code > 0 {
            if let Some(sid) = SpellId::from_u8(code - 1) {
                if sid.is_cat2a_disp() {
                    cat2a_bounced = cat2a_bounced.saturating_add(1);
                }
            }
        }
    }
    let combat_cat2a_casts = cat2a_sum
        .saturating_add(cat2a_bounced)
        .saturating_sub(sp.n_disps);

    let mut combat_bounced = [0u8; 2];
    let mut n_cb = 0usize;
    let mut rem_cat2a_budget = combat_cat2a_casts;
    for &code in &sp.repeat_bounced_plus1 {
        if code == 0 {
            continue;
        }
        let Some(sid) = SpellId::from_u8(code - 1) else {
            continue;
        };
        let is_combat_bounce = if sid.is_cat1() {
            true
        } else if matches!(sid, SpellId::WildCard | SpellId::Trap) && rem_cat2a_budget > 0 {
            rem_cat2a_budget -= 1;
            true
        } else {
            false
        };
        if is_combat_bounce && n_cb < 2 {
            combat_bounced[n_cb] = code;
            n_cb += 1;
        }
    }
    if combat_bounced[0] > combat_bounced[1] && combat_bounced[1] != 0 {
        combat_bounced.swap(0, 1);
    }

    let combat_rep = if sp.repeat_bounced_plus1 != [0; 2] {
        (n_cb as u8).min(sp.repeat_spent)
    } else if sp.n_disps == 0
        && sp.pcb_cards == [0; 7]
        && sp.use_mana_well == 0
        && sp.cs_terrain_ops_slice().is_empty()
        && sp.end_terrain_ops_slice().is_empty()
    {
        sp.repeat_spent
    } else {
        0
    };
    (combat_rep, combat_bounced, combat_cat2a_casts)
}

#[inline]
pub(crate) fn wants_combat_spells(sp: &SpellTurnSpec) -> bool {
    let (combat_rep, _, combat_cat2a_casts) = combat_spell_intent(sp);
    sp.combat_cards_total() > 0
        || sp.combat_dooms > 0
        || combat_rep > 0
        || combat_cat2a_casts > 0
}

enum SatRealizeOutcome {
    Realized(MinionsState, Vec<MinionsMove>),
    Refuted,
    Unresolved,
}

#[inline]
fn has_sat_unencoded_midturn(base: &MinionsState) -> bool {
    let Some(sp) = base.spells.as_deref() else {
        return false;
    };
    if sp.repeat_spell || sp.force_backed != 0 || sp.crit_stacks.iter().any(|&c| c > 0) {
        return true;
    }
    if sp.has_any_dur {
        for e in cells(base.side_bb(1 - base.side)) {
            if sp.unit_durs[e as usize].doom_count() > 0 {
                return true;
            }
        }
    }
    false
}

/// Replay a verified SAT/direct-DP witness `order` on `base`, skipping harmless overkill attacks
/// on already-removed enemies and stopping immediately on win or board reset (matching `sat::verify`).
fn replay_sat_order(
    base: &MinionsState,
    order: &[MinionsMove],
    hoist_spec: Option<&SpellTurnSpec>,
    pick_idx_override: Option<u8>,
) -> Option<(MinionsState, Vec<MinionsMove>)> {
    let start_post_reset = base.post_reset_same_turn;
    let start_scores = base.scores;
    let mut s = base.clone();
    let mut acts = Vec::with_capacity(
        order.len() + usize::from(hoist_spec.is_some()) + usize::from(pick_idx_override.is_some()),
    );
    // Wave 43 (`W43A-4`): Move-#0 `PickSpell` MUST ALWAYS precede `maybe_hoist_mana_well`!
    let mut rest = order;
    if let Some(&first @ MinionsMove::PickSpell { .. }) = order.first() {
        if !Minions::is_legal(&s, &first) {
            return None;
        }
        s.apply_in_place(&first);
        acts.push(first);
        rest = &order[1..];
    } else if s.spells_enabled {
        let offered = s.spells.as_deref().and_then(|sp| sp.cold.offered);
        let need_mw_pick = hoist_spec.is_some_and(|sp| {
            sp.use_mana_well != 0
                && s.spells
                    .as_deref()
                    .is_some_and(|st_sp| st_sp.cold.hands[0][SpellId::ManaWell.index()] == 0)
        });
        let eff_pick = if let Some(idx) = pick_idx_override {
            offered.map(|pool| pool.canon_idx(idx))
        } else if need_mw_pick {
            offered.and_then(|pool| pool.first_alive_slot_for(SpellId::ManaWell, pool.canon_mask()))
        } else {
            None
        };
        if let Some(idx) = eff_pick {
            let mv = MinionsMove::PickSpell { idx };
            if !Minions::is_legal(&s, &mv) {
                return None;
            }
            s.apply_in_place(&mv);
            acts.push(mv);
        }
    }
    if let Some(sp) = hoist_spec {
        let order_has_mw = rest.iter().any(|m| {
            matches!(
                m,
                MinionsMove::CastSpell {
                    spell: SpellId::ManaWell,
                    ..
                }
            )
        });
        if sp.use_mana_well != 0 && !order_has_mw {
            maybe_hoist_mana_well(&mut s, sp, None, &mut acts);
        }
    }
    for &mv in rest {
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
        s.apply_in_place(&mv);
        acts.push(mv);
    }
    Some((s, acts))
}

/// Realize pure-unit (0-spell) combat via pure-Rust `direct_spell_dp::try_solve_direct` first
/// (avoiding cold C++ `TurnSat::new` builds on both feasible and refuted post-terrain
/// boards), falling back to cached incremental `pure_sat_complete` only on `EscalateToSat` and
/// when `allow_cold_sat || has_cached_pure_sat(base)`.
fn realize_combat_with_pure_sat(
    base: &MinionsState,
    spec: &TurnSpec,
    allow_cold_sat: bool,
) -> SatRealizeOutcome {
    if has_sat_unencoded_midturn(base) {
        return SatRealizeOutcome::Unresolved;
    }
    let mut fixes: Vec<Fix> = Vec::new();
    for c in 0..NUM_CELLS as u8 {
        match base.piece_at(c) {
            Some((0, _)) => {
                let k = spec.moves[c as usize];
                if k != NO_MOVE {
                    fixes.push(Fix::Move { cell: c, k });
                } else if spec.spells.pcb_mode >= 1 {
                    fixes.push(Fix::Move { cell: c, k: 0 });
                }
            }
            Some((1, _)) => {
                fixes.push(Fix::Fate {
                    cell: c,
                    t: spec.targets[c as usize],
                });
            }
            _ => {}
        }
    }

    if base.spells_enabled && direct_spell_dp_enabled() {
        let needs_strip = has_combat_spells(base)
            || has_disp_spells(base)
            || base.spells.as_deref().is_some_and(|sp| sp.repeat_spell);
        let direct_res = if needs_strip {
            thread_local! {
                static PURE_REALIZE_SCRATCH: RefCell<Option<MinionsState>> = const { RefCell::new(None) };
            }
            PURE_REALIZE_SCRATCH.with(|cell| {
                if let Ok(mut slot) = cell.try_borrow_mut() {
                    let s_pure = match slot.as_mut() {
                        Some(s) => {
                            s.clone_from(base);
                            s
                        }
                        None => slot.insert(base.clone()),
                    };
                    if let Some(sp) = s_pure.spells.as_deref_mut() {
                        let cold = sp.cold_mut();
                        cold.hands[0] = [0; NUM_SPELLS];
                        cold.offered = None;
                        sp.repeat_spell = false;
                    }
                    try_solve_direct(s_pure, &fixes)
                } else {
                    let mut s_pure = base.clone();
                    if let Some(sp) = s_pure.spells.as_deref_mut() {
                        let cold = sp.cold_mut();
                        cold.hands[0] = [0; NUM_SPELLS];
                        cold.offered = None;
                        sp.repeat_spell = false;
                    }
                    try_solve_direct(&s_pure, &fixes)
                }
            })
        } else {
            try_solve_direct(base, &fixes)
        };
        match direct_res {
            DirectResult::Witness(w, order) => {
                if sat_verify(base, &w, &order).is_ok() {
                    if let Some((s, acts)) = replay_sat_order(base, &order, None, None) {
                        return SatRealizeOutcome::Realized(s, acts);
                    }
                }
            }
            DirectResult::Refuted(_) => {
                return SatRealizeOutcome::Refuted;
            }
            DirectResult::EscalateToSat => {}
        }
    }

    if !allow_cold_sat && !has_cached_pure_sat(base) {
        return SatRealizeOutcome::Unresolved;
    }

    match pure_sat_complete(base, &fixes) {
        SatResult::Witness(w, order) => {
            if sat_verify(base, &w, &order).is_ok() {
                if let Some((s, acts)) = replay_sat_order(base, &order, None, None) {
                    return SatRealizeOutcome::Realized(s, acts);
                }
            }
            SatRealizeOutcome::Unresolved
        }
        SatResult::Refuted(_) => SatRealizeOutcome::Refuted,
        SatResult::Unknown => SatRealizeOutcome::Unresolved,
    }
}

/// Realize combat using cached incremental `spell_combat_complete` (or `enumerate_combat_pareto`
/// when `allow_pareto` is true to match explicit Wave 4/5/6 declared combat spells).
fn realize_combat_with_spells_sat(
    base: &MinionsState,
    spec: &TurnSpec,
    allow_pareto: bool,
) -> SatRealizeOutcome {
    if !base.spells_enabled || !has_combat_spells(base) || has_sat_unencoded_midturn(base) {
        return SatRealizeOutcome::Unresolved;
    }
    let mut fixes: Vec<Fix> = Vec::new();
    for c in 0..NUM_CELLS as u8 {
        match base.piece_at(c) {
            Some((0, _)) => {
                let k = spec.moves[c as usize];
                if k != NO_MOVE {
                    fixes.push(Fix::Move { cell: c, k });
                } else if spec.spells.pcb_mode >= 1 {
                    fixes.push(Fix::Move { cell: c, k: 0 });
                }
            }
            Some((1, _)) => {
                fixes.push(Fix::Fate {
                    cell: c,
                    t: spec.targets[c as usize],
                });
            }
            _ => {}
        }
    }

    // Consult `enumerate_combat_pareto` only when `allow_pareto` is requested (matching explicit
    // declared `(declared_cards, combat_rep, combat_bounced)` so non-combat spends aren't stolen).
    if allow_pareto {
        let declared_cards = spec.spells.combat_cards;
        let (combat_rep, combat_bounced, _) = combat_spell_intent(&spec.spells);
        let pareto = enumerate_combat_pareto(base, &fixes);
        let chosen = pareto
            .iter()
            .find(|p| {
                p.combat_cards == declared_cards
                    && p.repeat_spent == combat_rep
                    && p.repeat_bounced_plus1 == combat_bounced
            })
            .or_else(|| {
                if combat_bounced == [0; 2] {
                    pareto
                        .iter()
                        .find(|p| p.combat_cards == declared_cards && p.repeat_spent == combat_rep)
                } else {
                    None
                }
            })
            .or_else(|| {
                pareto
                    .iter()
                    .find(|p| p.combat_cards == declared_cards && p.repeat_spent == 0)
            })
            .or_else(|| pareto.first());
        if let Some(plan) = chosen {
            let offered = base.spells.as_deref().and_then(|sp| sp.cold.offered);
            let pick_idx = if let Some(pool) = offered.filter(|p| {
                spec.spells.pick_offer >= 1 && (spec.spells.pick_offer as usize) <= p.len()
            }) {
                Some(pool.canon_idx(spec.spells.pick_offer - 1))
            } else if plan.offer_alive.count_ones() == 1 {
                compat_offer_pick_idx(offered, plan.offer_alive)
            } else {
                None
            };
            if let Some((s, acts)) =
                replay_sat_order(base, &plan.actions, Some(&spec.spells), pick_idx).or_else(|| {
                    // W43A-R1: multi-slot collateral mana-debt plans need Move-#0 `PickSpell` for
                    // `+1` hand-size headroom when unpicked replay fails `can_cast_spell`.
                    if pick_idx.is_none()
                        && plan.offer_alive.count_ones() > 1
                        && offered.is_some()
                    {
                        replay_sat_order(
                            base,
                            &plan.actions,
                            Some(&spec.spells),
                            compat_offer_pick_idx(offered, plan.offer_alive),
                        )
                    } else {
                        None
                    }
                })
            {
                return SatRealizeOutcome::Realized(s, acts);
            }
        }
    }

    match spell_combat_complete(base, &fixes) {
        SatResult::Witness(w, order) => {
            if sat_verify(base, &w, &order).is_ok() {
                if let Some((s, acts)) = replay_sat_order(base, &order, Some(&spec.spells), None) {
                    return SatRealizeOutcome::Realized(s, acts);
                }
            }
            SatRealizeOutcome::Unresolved
        }
        SatResult::Refuted(_) => SatRealizeOutcome::Refuted,
        SatResult::Unknown => SatRealizeOutcome::Unresolved,
    }
}

/// Fast pure-unit (`realize_canonical_into`) combat-only check with ZERO SAT and ZERO `turn_actions`.
pub(crate) fn attack_part_combat_only_fast(
    base: &MinionsState,
    spec: &TurnSpec,
) -> Result<(MinionsState, Vec<MinionsMove>), &'static str> {
    if base.side == 1 {
        let (s_rot, acts_rot) = attack_part_combat_only_fast(&base.rotated(), &spec.rotated())?;
        return Ok((
            s_rot.rotated(),
            acts_rot.iter().map(MinionsMove::rotated).collect(),
        ));
    }
    let mut fc = *spec;
    fc.spawns = [0; NUM_CELLS];
    fc.spells = SpellTurnSpec::EMPTY;
    fc.spells.pick_offer = spec.spells.pick_offer;
    if spec.spells.pcb_mode >= 1 {
        let (combat_mask, _) = combat_mask_with_cspell_relocators(base, spec);
        for c in 0..NUM_CELLS {
            if !has(combat_mask, c as u8) {
                fc.moves[c] = NO_MOVE;
            }
        }
    }
    let start_post_reset = base.post_reset_same_turn;
    let start_scores = base.scores;
    let mut fast_acts = Vec::with_capacity(32);
    let (mut s_fast, out_fast, fid_fast) = realize_canonical_into(base, &fc, true, &mut fast_acts);
    let fast_reset =
        (!start_post_reset && s_fast.post_reset_same_turn) || s_fast.scores != start_scores;
    if s_fast.winner != 0 || fast_reset {
        return Ok((s_fast, fast_acts));
    }
    if fid_fast.done_moves == fid_fast.declared_moves
        && fid_fast.done_kills == fid_fast.declared_kills
        && out_fast.targets == fc.targets
    {
        if matches!(fast_acts.last(), Some(MinionsMove::EndPhase))
            && s_fast.phase == PHASE_SPAWN
            && !s_fast.spawn_locked
        {
            fast_acts.pop();
            s_fast.phase = PHASE_ATTACK;
            s_fast.ply = s_fast.ply.saturating_sub(1);
        }
        return Ok((s_fast, fast_acts));
    }
    Err("fast pure-unit combat did not realize")
}

/// Complete combat-only realization skipping `realize_combat_with_spells_sat` (used when the
/// caller has already queried cached `spell_sat_complete` or `enumerate_combat_pareto`).
pub(crate) fn attack_part_combat_only_no_spell_sat(
    base: &MinionsState,
    spec: &TurnSpec,
) -> Result<(MinionsState, Vec<MinionsMove>), &'static str> {
    attack_part_combat_only_inner_with_mask(base, spec, false, None)
}

/// Realize only the `(Fates, CombatMoves)` attack phase of `spec` from `base`, stopping
/// BEFORE the trailing `EndPhase` so `s_cs.phase == PHASE_ATTACK` (unless the enemy
/// Necromancer was killed / board reset mid-turn, in which case it returns immediately).
///
/// Used by `Stage::PostCombatBoard` (`M2`) and [`realize_pcb_turn`] (`M3`).
pub fn attack_part_combat_only(
    base: &MinionsState,
    spec: &TurnSpec,
) -> Result<(MinionsState, Vec<MinionsMove>), &'static str> {
    attack_part_combat_only_inner_with_mask(base, spec, true, None)
}

fn attack_part_combat_only_inner_with_mask(
    base: &MinionsState,
    spec: &TurnSpec,
    allow_spell_sat: bool,
    combat_mask_override: Option<Bb>,
) -> Result<(MinionsState, Vec<MinionsMove>), &'static str> {
    if base.side == 1 {
        let cm_rot = combat_mask_override.map(rot_bb);
        let (s_rot, acts_rot) = attack_part_combat_only_inner_with_mask(
            &base.rotated(),
            &spec.rotated(),
            allow_spell_sat,
            cm_rot,
        )?;
        return Ok((
            s_rot.rotated(),
            acts_rot.iter().map(MinionsMove::rotated).collect(),
        ));
    }

    let mut fc = *spec;
    fc.spawns = [0; NUM_CELLS];
    fc.spells = SpellTurnSpec::EMPTY;
    fc.spells.pick_offer = spec.spells.pick_offer;
    if spec.spells.pcb_mode >= 1 {
        let combat_mask = combat_mask_override
            .unwrap_or_else(|| combat_mask_with_cspell_relocators(base, spec).0);
        for c in 0..NUM_CELLS {
            if !has(combat_mask, c as u8) {
                fc.moves[c] = NO_MOVE;
            }
        }
    }

    let mut fc_sp = fc;
    fc_sp.spells = spec.spells;

    let start_post_reset = base.post_reset_same_turn;
    let start_scores = base.scores;

    // Fast path: if `spec` declares Wave 4/5/6 combat spells (`combat_cards`, `combat_dooms`,
    // combat `repeat_spent`, or non-disp `WildCard`/`Trap`), realize directly via
    // `TurnSat::new_with_spells` / Pareto first, passing PCB-masked `fc_sp` (`B7a`, `N3`).
    if allow_spell_sat && base.spells_enabled && wants_combat_spells(&spec.spells) {
        if let SatRealizeOutcome::Realized(s_sp, sp_acts) =
            realize_combat_with_spells_sat(base, &fc_sp, true)
        {
            return Ok((s_sp, sp_acts));
        }
    }

    // Fast path: `realize_canonical_into` with `stop_at_spawn = true`, stripping any trailing `EndPhase`.
    let mut fast_acts = Vec::with_capacity(32);
    let (mut s_fast, out_fast, fid_fast) = realize_canonical_into(base, &fc, true, &mut fast_acts);
    let fast_reset =
        (!start_post_reset && s_fast.post_reset_same_turn) || s_fast.scores != start_scores;
    if s_fast.winner != 0 || fast_reset {
        return Ok((s_fast, fast_acts));
    }
    if fid_fast.done_moves == fid_fast.declared_moves
        && fid_fast.done_kills == fid_fast.declared_kills
        && out_fast.targets == fc.targets
    {
        if matches!(fast_acts.last(), Some(MinionsMove::EndPhase))
            && s_fast.phase == PHASE_SPAWN
            && !s_fast.spawn_locked
        {
            fast_acts.pop();
            s_fast.phase = PHASE_ATTACK;
            s_fast.ply = s_fast.ply.saturating_sub(1);
        }
        return Ok((s_fast, fast_acts));
    }

    let has_cspells = base.spells_enabled && has_combat_spells(base);
    let mut sat_refuted = false;

    // Pure-unit DP/SAT before spell-SAT when no combat spells are declared and no spell-SAT solver
    // is already cached for `base`. When `has_cspells` is true, allow pure-Rust
    // `try_solve_direct` and already-cached `pure_sat` ONLY (`allow_cold_sat = !has_cspells`) so
    // we never waste a cold `TurnSat::new` build right before `spell_sat_complete`.
    if allow_spell_sat
        && !wants_combat_spells(&spec.spells)
        && (!base.spells_enabled || !has_cached_spell_sat(base))
    {
        match realize_combat_with_pure_sat(base, &fc_sp, !has_cspells) {
            SatRealizeOutcome::Realized(s_p, p_acts) => return Ok((s_p, p_acts)),
            SatRealizeOutcome::Refuted if !has_cspells => sat_refuted = true,
            SatRealizeOutcome::Refuted | SatRealizeOutcome::Unresolved => {}
        }
    }

    // Spell-combat DP/SAT fallback when pure-unit realization fell short and combat spells are held
    // (reuses `direct_spell_dp` + cached incremental `spell_sat_complete` without Pareto enumeration).
    if allow_spell_sat && has_cspells {
        match realize_combat_with_spells_sat(base, &fc_sp, false) {
            SatRealizeOutcome::Realized(s_sp, sp_acts) => return Ok((s_sp, sp_acts)),
            SatRealizeOutcome::Refuted => sat_refuted = true,
            SatRealizeOutcome::Unresolved => {}
        }
    }

    // If pure-unit or spell SAT already proved UNSAT and neither displacement spells, enemy
    // Necromancer kills, nor SAT-unencoded mid-turn state can rescue it, skip `turn_actions`.
    if sat_refuted && !has_disp_spells(base) && !has_sat_unencoded_midturn(base) {
        let enemy_necro_kill = cells(base.side_bb(1)).any(|e| {
            fc.targets[e as usize] == TARGET_KILL
                && base
                    .piece_at(e)
                    .is_some_and(|(sd, u)| base.stats_for(sd, u).necromancer)
        });
        if !enemy_necro_kill {
            return Err("combat attack part refuted");
        }
    }

    // Complete fallback via `steps::turn_actions` (runs DP, sequential, exact DFS, and SAT),
    // stopping strictly before `EndPhase` / spawn / non-combat EOT spells so `s_cs` stays in
    // `PHASE_ATTACK` without truncating `fpt_spell_lift` / `disp_tier3_search` combat traces (`B7c`).
    // Guarded by `TerrainSolveGuard` so `turn_actions` never re-enters
    // `combat_decide_with_terrain` or clears additional terrains outside the caller's accounted
    // terrain schedule.
    let full_acts = {
        let _no_terrain = TerrainSolveGuard::enter();
        turn_actions(base, &fc).map_err(|_| "combat attack part failed to realize")?
    };
    let mut s = base.clone();
    let mut kept = Vec::with_capacity(full_acts.len());
    for mv in full_acts {
        let stop_here = match mv {
            MinionsMove::EndPhase
            | MinionsMove::Buy(_)
            | MinionsMove::Spawn { .. }
            | MinionsMove::CastSpell3 { .. }
            | MinionsMove::SpawnTerrain { .. }
            | MinionsMove::DiscardSpell { .. } => true,
            MinionsMove::PickSpell { .. } => !kept.is_empty(),
            MinionsMove::CastSpell { spell, .. } => {
                !(spell == SpellId::ManaWell
                    || spell == SpellId::Repeat
                    || spell.is_cat1()
                    || spell == SpellId::ImpendingDoom
                    || spell == SpellId::Trap)
            }
            MinionsMove::CastSpell2 { spell, .. } => {
                !(spell.is_cat1() || spell.is_cat2a_disp())
            }
            _ => false,
        };
        if stop_here {
            if !matches!(mv, MinionsMove::EndPhase) {
                return Err("combat fallback emitted non-combat move");
            }
            break;
        }
        if !Minions::is_legal(&s, &mv) {
            return Err("illegal combat move");
        }
        s.apply_in_place(&mv);
        kept.push(mv);
        let reset = (!start_post_reset && s.post_reset_same_turn) || s.scores != start_scores;
        if s.winner != 0 || reset {
            break;
        }
    }
    Ok((s, kept))
}

/// Extend `combat_core_masks` with any friendly relocator unit whose declared destination is the
/// anchor of a non-`Normalize` `cs_terrain_ops` relocation (capturing `midturnInst` in `pcb_mode == 1`).
fn combat_mask_with_cspell_relocators(base: &MinionsState, spec: &TurnSpec) -> (Bb, Bb) {
    let (mut combat_mask, mut committed_combat_dests, _, _) = combat_core_masks(base, spec);
    // In a complete `pcb_mode == 1` TurnSpec with zero `CombatSpells` displacements (e.g. a
    // sibling-world turn shared into a world that holds `Stumble`), Hook (e) may promote a
    // non-killing chipper into `combat_mask` even though `Stage::Moves` never moved it
    // (`spec.moves[f] == NO_MOVE`) and `PostCombatBoard` moved it freely. Drop those unmoved
    // Hook-(e) promotions so `PcbCtx::new` does not falsely pin them as `forced_stay`.
    if spec.spells.pcb_mode >= 1 && spec.spells.n_disps == 0 && combat_mask != 0 {
        let mut filtered: Bb = 0;
        let mut filtered_dests: Bb = 0;
        for f in cells(combat_mask) {
            let k = spec.moves[f as usize];
            if k == NO_MOVE {
                continue;
            }
            filtered |= bit(f);
            let d = if k == 0 {
                f
            } else if (k as usize) < N_OFFSETS {
                MOVE_DEST[f as usize][k as usize]
            } else {
                NO_CELL
            };
            if d != NO_CELL {
                filtered_dests |= bit(d);
            }
        }
        combat_mask = filtered;
        committed_combat_dests = filtered_dests;
    }
    let cs_ops = spec.spells.cs_terrain_ops_slice();
    if !cs_ops.is_empty() {
        let mut anchors: Bb = 0;
        for op in cs_ops {
            if op.op != TERRAIN_OP_NORMALIZE && (op.anchor as usize) < NUM_CELLS {
                anchors |= bit(op.anchor);
            }
        }
        if anchors != 0 {
            let all_friends = side_bb(base, 0);
            for f in cells(all_friends) {
                let k = spec.moves[f as usize];
                if k == NO_MOVE || k == MOVE_EXILE || (k as usize) >= N_OFFSETS {
                    continue;
                }
                if spec.spells.pcb_mode >= 1
                    && (k == 0
                        || base
                            .piece_at(f)
                            .is_some_and(|(sd, u)| base.stats_for(sd, u).necromancer))
                {
                    continue;
                }
                let d = MOVE_DEST[f as usize][k as usize];
                if spec.spells.pcb_mode >= 1
                    && d != NO_CELL
                    && d != f
                    && has(all_friends, d)
                    && spec.moves[d as usize] == NO_MOVE
                {
                    continue;
                }
                if d != NO_CELL && has(anchors, d) && !has(combat_mask, f) {
                    combat_mask |= bit(f);
                    committed_combat_dests |= bit(d);
                }
            }
            loop {
                let mut added: Bb = 0;
                for f in cells(combat_mask) {
                    let k = spec.moves[f as usize];
                    if k == NO_MOVE || k == 0 || k == MOVE_EXILE || (k as usize) >= N_OFFSETS {
                        continue;
                    }
                    let d = MOVE_DEST[f as usize][k as usize];
                    if d != NO_CELL && has(all_friends, d) && !has(combat_mask, d) {
                        added |= bit(d);
                        let kd = spec.moves[d as usize];
                        let dd = if kd == NO_MOVE || kd == 0 {
                            d
                        } else if (kd as usize) < N_OFFSETS {
                            MOVE_DEST[d as usize][kd as usize]
                        } else {
                            NO_CELL
                        };
                        if dd != NO_CELL {
                            committed_combat_dests |= bit(dd);
                        }
                    }
                }
                if added == 0 {
                    break;
                }
                combat_mask |= added;
            }
        }
    }
    (combat_mask, committed_combat_dests)
}

/// Live combat-fixpoint progress state shared by [`realize_canonical_into`],
/// [`realize_combat_with_cspell`], and `terrain_solve::has_valid_reloc_schedule`.
pub(crate) struct CombatFixpointTracker {
    pub want: [u8; NUM_CELLS],
    pub pending: Bb,
    pub exile_pending: Bb,
    pub exile_at: [u8; NUM_CELLS],
    pub out: TurnSpec,
    pub fid: Fidelity,
}

/// Initialize a [`CombatFixpointTracker`] from live canonical state `s` and declared `spec`.
pub(crate) fn init_combat_tracker(s: &MinionsState, spec: &TurnSpec) -> CombatFixpointTracker {
    let me = s.side;
    let mut want = [NO_CELL; NUM_CELLS];
    let mut pending: Bb = 0;
    let mut exile_pending: Bb = 0;
    let mut exile_at = [NO_CELL; NUM_CELLS];
    let mut out = TurnSpec::empty();
    let mut fid = Fidelity::default();

    for c in cells(side_bb(s, me)) {
        let k = spec.moves[c as usize];
        if k == MOVE_EXILE {
            if s.can_exile_piece(c) {
                exile_pending |= bit(c);
                exile_at[c as usize] = c;
                fid.declared_moves += 1;
            }
            continue;
        }
        if k == NO_MOVE || k as usize >= N_OFFSETS {
            continue;
        }
        let d = MOVE_DEST[c as usize][k as usize];
        if d != NO_CELL && d != c {
            want[c as usize] = d;
            pending |= bit(c);
            fid.declared_moves += 1;
        } else if k == 0 {
            out.moves[c as usize] = 0;
        }
    }
    for c in cells(side_bb(s, 1 - me)) {
        if spec.targets[c as usize] != TARGET_STAY {
            fid.declared_kills += 1;
        }
    }
    CombatFixpointTracker {
        want,
        pending,
        exile_pending,
        exile_at,
        out,
        fid,
    }
}

/// Exile the friendly unit on `at` and, if a doomed `Undying` unit revived in place at `at`,
/// immediately emit a 2nd `Exile { at }` so the hex is cleanly vacated (`N4`).
#[inline]
fn emit_clearing_exile(s: &mut MinionsState, at: u8, me: u8, actions: &mut Vec<MinionsMove>) {
    let ex = MinionsMove::Exile { at };
    s.exile_cell_in_place(at);
    s.ply += 1;
    actions.push(ex);
    if s.piece_at(at).is_some_and(|(sd, _)| sd == me) && s.can_exile_piece(at) {
        s.exile_cell_in_place(at);
        s.ply += 1;
        actions.push(ex);
    }
}

/// Execute the greedy `E1 / M / A / C / E2` combat fixpoint on live state `s` (canonical side 0),
/// using `s.passable_bb_for_stats(&st, enemy)` so terrains and blockades are honored exactly
/// (`#1621 M1.2`). When `flush_exiles` is true, also flushes remaining `exile_pending` at the end.
pub(crate) fn combat_fixpoint_step(
    s: &mut MinionsState,
    spec: &TurnSpec,
    tr: &mut CombatFixpointTracker,
    actions: &mut Vec<MinionsMove>,
    start_post_reset: bool,
    start_scores: [u8; 2],
    flush_exiles: bool,
) {
    let me = s.side;
    let round_ended = |st: &MinionsState| {
        st.winner != 0 || (!start_post_reset && st.post_reset_same_turn) || st.scores != start_scores
    };
    loop {
        tr.fid.iterations += 1;
        let mut progress = false;

        // ── E1: exile any pending-exile unit that has already attacked, and execute
        // attack-exile / move-attack-exile relays for declared kill targets before
        // non-exiling movers occupy the relay hex.
        if tr.exile_pending != 0 && !round_ended(s) {
            for o in cells(tr.exile_pending) {
                let cur = tr.exile_at[o as usize];
                if cur == NO_CELL || !s.can_exile_piece(cur) {
                    tr.exile_pending &= !bit(o);
                    tr.exile_at[o as usize] = NO_CELL;
                    continue;
                }
                if let Some((_, u)) = s.piece_at(cur) {
                    if s.pstate[cur as usize] & ATTACKED != 0 && !s.can_attack_piece(cur, u) {
                        emit_clearing_exile(s, cur, me, actions);
                        tr.out.moves[o as usize] = MOVE_EXILE;
                        tr.exile_pending &= !bit(o);
                        tr.exile_at[o as usize] = NO_CELL;
                        tr.fid.done_moves += 1;
                        progress = true;
                    }
                }
            }
            if tr.exile_pending != 0 && tr.fid.done_kills < tr.fid.declared_kills {
                let enemies = side_bb(s, 1 - me);
                let mut tgt_bb: Bb = 0;
                for e in cells(enemies) {
                    let want_t = spec.targets[e as usize];
                    if want_t == TARGET_KILL
                        || (want_t == TARGET_UNSUMMON
                            && s.piece_at(e)
                                .is_some_and(|_| s.can_enemy_have_unsummon_fate(e)))
                    {
                        tgt_bb |= bit(e);
                    }
                }
                if tgt_bb != 0 {
                    let mut non_exile_kill_cover: Bb = 0;
                    let mut non_exile_unsummon_cover: Bb = 0;
                    for f in cells(side_bb(s, me)) {
                        if has(tr.exile_pending, f) {
                            continue;
                        }
                        let Some((_, fu)) = s.piece_at(f) else {
                            continue;
                        };
                        if !s.can_attack_piece(f, fu) {
                            continue;
                        }
                        let fst = s.effective_stats_at(f);
                        let dest = if tr.want[f as usize] != NO_CELL {
                            tr.want[f as usize]
                        } else {
                            f
                        };
                        if dest != f && (fst.lumbering || !s.can_move_piece(f)) {
                            continue;
                        }
                        let cover = attack_ring(dest, fst.range);
                        non_exile_kill_cover |= cover;
                        if matches!(fst.attack, Attack::Unsummon(_)) {
                            non_exile_unsummon_cover |= cover;
                        }
                    }
                    let mut prio_tgt_bb: Bb = 0;
                    for e in cells(tgt_bb) {
                        let covered = if spec.targets[e as usize] == TARGET_UNSUMMON {
                            has(non_exile_unsummon_cover, e)
                        } else {
                            has(non_exile_kill_cover, e)
                        };
                        if !covered {
                            prio_tgt_bb |= bit(e);
                        }
                    }
                    for o in cells(tr.exile_pending) {
                        let cur = tr.exile_at[o as usize];
                        let Some((_, u)) = s.piece_at(cur) else {
                            continue;
                        };
                        if !s.can_attack_piece(cur, u) {
                            continue;
                        }
                        let mut struck = false;
                        while !round_ended(s) && s.can_attack_piece(cur, u) {
                            let adj = tgt_bb & attack_ring(cur, s.effective_stats_at(cur).range);
                            let mut best_e = NO_CELL;
                            for cand_bb in [adj & prio_tgt_bb, adj] {
                                for e in cells(cand_bb) {
                                    if s.piece_at(e).is_some_and(|(sd, _)| sd != me)
                                        && can_exile_hit(s, cur, e, spec.targets[e as usize])
                                    {
                                        best_e = e;
                                        break;
                                    }
                                }
                                if best_e != NO_CELL {
                                    break;
                                }
                            }
                            if best_e == NO_CELL {
                                break;
                            }
                            let atk = MinionsMove::Attack {
                                from: cur,
                                to: best_e,
                            };
                            s.apply_in_place(&atk);
                            actions.push(atk);
                            struck = true;
                            if round_ended(s) {
                                break;
                            }
                            if s.piece_at(best_e).is_none() {
                                tr.out.targets[best_e as usize] = spec.targets[best_e as usize];
                                tr.fid.done_kills += 1;
                                tgt_bb &= !bit(best_e);
                                prio_tgt_bb &= !bit(best_e);
                            }
                        }
                        if struck {
                            if !round_ended(s) && s.can_exile_piece(cur) {
                                emit_clearing_exile(s, cur, me, actions);
                                tr.out.moves[o as usize] = MOVE_EXILE;
                                tr.exile_pending &= !bit(o);
                                tr.exile_at[o as usize] = NO_CELL;
                                tr.fid.done_moves += 1;
                            }
                            progress = true;
                            if round_ended(s) {
                                break;
                            }
                        }
                    }
                    if !round_ended(s) && tr.exile_pending != 0 && tgt_bb != 0 {
                        // Next try move -> attack -> exile relays onto empty attack-ring hexes.
                        let enemy = side_bb(s, 1 - me);
                        let empty = empty_bb(s);
                        for o in cells(tr.exile_pending) {
                            let cur = tr.exile_at[o as usize];
                            let Some((_, u)) = s.piece_at(cur) else {
                                continue;
                            };
                            let st = s.effective_stats_at(cur);
                            if st.lumbering || !s.can_move_piece(cur) || !s.can_attack_piece(cur, u)
                            {
                                continue;
                            }
                            let pass = s.passable_bb_for_stats(&st, enemy);
                            let reach_base = reachable(bit(cur), st.speed, pass) & empty;
                            let mut relay: Option<(u8, u8)> = None;
                            'find_relay: for cand_tgt_bb in [prio_tgt_bb, tgt_bb] {
                                if cand_tgt_bb == 0 {
                                    continue;
                                }
                                let hit_ring = reachable(cand_tgt_bb, st.range, FULL);
                                for m in cells(reach_base & hit_ring) {
                                    for e in cells(cand_tgt_bb & attack_ring(m, st.range)) {
                                        if s.piece_at(e).is_some()
                                            && can_exile_hit(s, cur, e, spec.targets[e as usize])
                                        {
                                            relay = Some((m, e));
                                            break 'find_relay;
                                        }
                                    }
                                }
                            }
                            if let Some((m, first_e)) = relay {
                                let mv = MinionsMove::Move { from: cur, to: m };
                                s.move_cell_in_place(cur, m);
                                s.ply += 1;
                                actions.push(mv);
                                let mut next_e = first_e;
                                while !round_ended(s) && s.can_attack_piece(m, u) {
                                    let atk = MinionsMove::Attack {
                                        from: m,
                                        to: next_e,
                                    };
                                    s.apply_in_place(&atk);
                                    actions.push(atk);
                                    if round_ended(s) {
                                        break;
                                    }
                                    if s.piece_at(next_e).is_none() {
                                        tr.out.targets[next_e as usize] =
                                            spec.targets[next_e as usize];
                                        tr.fid.done_kills += 1;
                                        tgt_bb &= !bit(next_e);
                                        prio_tgt_bb &= !bit(next_e);
                                    }
                                    if !s.can_attack_piece(m, u) {
                                        break;
                                    }
                                    let adj = tgt_bb & attack_ring(m, st.range);
                                    next_e = NO_CELL;
                                    for cand_bb in [adj & prio_tgt_bb, adj] {
                                        for e in cells(cand_bb) {
                                            if s.piece_at(e).is_some_and(|(sd, _)| sd != me)
                                                && can_exile_hit(s, m, e, spec.targets[e as usize])
                                            {
                                                next_e = e;
                                                break;
                                            }
                                        }
                                        if next_e != NO_CELL {
                                            break;
                                        }
                                    }
                                    if next_e == NO_CELL {
                                        break;
                                    }
                                }
                                if !round_ended(s) && s.can_exile_piece(m) {
                                    emit_clearing_exile(s, m, me, actions);
                                    tr.out.moves[o as usize] = MOVE_EXILE;
                                    tr.exile_pending &= !bit(o);
                                    tr.exile_at[o as usize] = NO_CELL;
                                    tr.fid.done_moves += 1;
                                }
                                progress = true;
                                if round_ended(s) {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        // ── M: every pending move whose destination is now free and reachable.
        if !round_ended(s) && tr.pending != 0 {
            let enemy = side_bb(s, 1 - me);
            let mut empty = empty_bb(s);
            for o in cells(tr.pending) {
                let d = tr.want[o as usize];
                let Some((sd, _)) = s.piece_at(o) else {
                    tr.want[o as usize] = NO_CELL;
                    tr.pending &= !bit(o);
                    continue;
                };
                if sd != me || !s.can_move_piece(o) {
                    continue;
                }
                if !has(empty, d) {
                    continue;
                }
                let st = s.effective_stats_at(o);
                if !has(flying_reach_ball(o, st.speed), d) {
                    continue;
                }
                let pass = s.passable_bb_for_stats(&st, enemy);
                if !has(reachable(bit(o), st.speed, pass), d) {
                    continue;
                }
                let mv = MinionsMove::Move { from: o, to: d };
                s.move_cell_in_place(o, d);
                s.ply += 1;
                actions.push(mv);
                empty = (empty | bit(o)) & !bit(d);
                tr.out.moves[o as usize] = spec.moves[o as usize];
                tr.want[o as usize] = NO_CELL;
                tr.pending &= !bit(o);
                tr.fid.done_moves += 1;
                progress = true;
            }
        }

        // ── A: every declared kill/unsummon that can now be completed.
        if !round_ended(s) && tr.fid.done_kills < tr.fid.declared_kills {
            progress |= attack_pass(
                s,
                spec,
                &mut tr.out,
                actions,
                &mut tr.fid,
                &tr.want,
                me,
                start_post_reset,
                start_scores,
            );
        }

        let board_reset =
            (!start_post_reset && s.post_reset_same_turn) || s.scores != start_scores;
        if s.winner != 0 || board_reset {
            break;
        }

        // ── C: when nothing else moves, the declared cycles.
        if !progress && tr.pending != 0 {
            for mv in declared_cycles(s, &tr.want, me) {
                s.apply_in_place(&mv);
                actions.push(mv);
                for (o, _) in mv.relocations() {
                    tr.out.moves[o as usize] = spec.moves[o as usize];
                    tr.want[o as usize] = NO_CELL;
                    tr.pending &= !bit(o);
                    tr.fid.done_moves += 1;
                }
                progress = true;
            }
        }

        // ── E2: bare exile to free a hex for pending movers / relays when nothing else progressed.
        if !progress && s.winner == 0 && tr.exile_pending != 0 {
            let mut wanted: Bb = 0;
            for p in cells(tr.pending) {
                let d = tr.want[p as usize];
                if d != NO_CELL {
                    wanted |= bit(d);
                }
            }
            let pick = cells(tr.exile_pending)
                .find(|&o| {
                    let cur = tr.exile_at[o as usize];
                    cur != NO_CELL && s.can_exile_piece(cur) && has(wanted, cur)
                })
                .or_else(|| {
                    cells(tr.exile_pending).find(|&o| {
                        let cur = tr.exile_at[o as usize];
                        cur != NO_CELL && s.can_exile_piece(cur)
                    })
                });
            if let Some(o) = pick {
                let cur = tr.exile_at[o as usize];
                emit_clearing_exile(s, cur, me, actions);
                tr.out.moves[o as usize] = MOVE_EXILE;
                tr.exile_pending &= !bit(o);
                tr.exile_at[o as usize] = NO_CELL;
                tr.fid.done_moves += 1;
                progress = true;
            }
        }

        if !progress || s.winner != 0 {
            break;
        }
    }

    let board_reset = (!start_post_reset && s.post_reset_same_turn) || s.scores != start_scores;
    if flush_exiles && s.winner == 0 && !board_reset && tr.exile_pending != 0 {
        for o in cells(tr.exile_pending) {
            let cur = tr.exile_at[o as usize];
            if cur != NO_CELL && s.can_exile_piece(cur) {
                emit_clearing_exile(s, cur, me, actions);
                tr.out.moves[o as usize] = MOVE_EXILE;
                tr.exile_pending &= !bit(o);
                tr.exile_at[o as usize] = NO_CELL;
                tr.fid.done_moves += 1;
            }
        }
    }
}

/// Generate all permutations of `0..n` (`n <= 4` -> at most 24 permutations).
fn index_permutations(n: usize) -> Vec<Vec<usize>> {
    let mut cur: Vec<usize> = (0..n).collect();
    let mut out = Vec::new();
    fn gen(k: usize, a: &mut [usize], out: &mut Vec<Vec<usize>>) {
        if k <= 1 {
            out.push(a.to_vec());
            return;
        }
        gen(k - 1, a, out);
        for i in 0..(k - 1) {
            if k % 2 == 0 {
                a.swap(i, k - 1);
            } else {
                a.swap(0, k - 1);
            }
            gen(k - 1, a, out);
        }
    }
    gen(n, &mut cur, &mut out);
    out
}

/// Realize the pre-PCB combat + `CombatSpells` terrain clearing/relocation phase (`#1605 §2.1.3`,
/// `#1621 M2`):
/// 1. Hoists `ManaWell` to `t = 0` if `spec.spells.use_mana_well != 0` (waiving enemy-Ward
///    `Terraform` surcharges!).
/// 2. Applies all `Normalize` ops in `spec.spells.cs_terrain_ops` at `t = 0` (`normalize_commutes_to_t0`).
/// 3. If no non-`Normalize` relocations exist, delegates directly to [`attack_part_combat_only`].
/// 4. Otherwise searches `<= k! <= 24` causal permutations interleaving `relocs[π[j]]` with the
///    live greedy combat fixpoint [`combat_fixpoint_step`], verifying every emitted move via
///    `Minions::is_legal`!
pub fn realize_combat_with_cspell(
    base: &MinionsState,
    spec: &TurnSpec,
) -> Result<(MinionsState, Vec<MinionsMove>), &'static str> {
    realize_combat_with_cspell_with_mask(base, spec, None)
}

fn realize_combat_with_cspell_with_mask(
    base: &MinionsState,
    spec: &TurnSpec,
    combat_mask_override: Option<Bb>,
) -> Result<(MinionsState, Vec<MinionsMove>), &'static str> {
    if base.side == 1 {
        let cm_rot = combat_mask_override.map(rot_bb);
        let (s_rot, acts_rot) =
            realize_combat_with_cspell_with_mask(&base.rotated(), &spec.rotated(), cm_rot)?;
        return Ok((
            s_rot.rotated(),
            acts_rot.iter().map(MinionsMove::rotated).collect(),
        ));
    }

    let cs_ops = spec.spells.cs_terrain_ops_slice();
    let pick_mv = if base.spells_enabled
        && !base.necro_pick_pending[0]
        && spec.spells.pick_offer >= 1
    {
        base.spells
            .as_deref()
            .and_then(|sp| sp.cold.offered)
            .filter(|pool| (spec.spells.pick_offer as usize) <= pool.len())
            .map(|pool| MinionsMove::PickSpell {
                idx: pool.canon_idx(spec.spells.pick_offer - 1),
            })
    } else {
        None
    };
    if let Some(mv) = pick_mv {
        if !Minions::is_legal(base, &mv) {
            return Err("illegal start-of-turn PickSpell");
        }
        // Compute pre-`PickSpell` `combat_mask` on `base` BEFORE dropping the passed offered card
        // so `combat_mask` stays 100% identical to `StepState`'s turn-start `combat_mask`!
        let pre_cm = if spec.spells.pcb_mode >= 1 {
            Some(
                combat_mask_override
                    .unwrap_or_else(|| combat_mask_with_cspell_relocators(base, spec).0),
            )
        } else {
            combat_mask_override
        };
        let mut s_picked = base.clone();
        s_picked.apply_in_place(&mv);
        let (s_after, rest) = realize_combat_with_cspell_with_mask(&s_picked, spec, pre_cm)?;
        let mut acts = Vec::with_capacity(1 + rest.len());
        acts.push(mv);
        acts.extend(rest);
        return Ok((s_after, acts));
    }

    let hoist_well = base.spells_enabled
        && spec.spells.use_mana_well != 0
        && !base.side_has_inf_mana(0);

    // Zero-overhead fast path when no pre-PCB terrain ops and no ManaWell hoisting needed.
    if cs_ops.is_empty() && !hoist_well {
        return attack_part_combat_only_inner_with_mask(base, spec, true, combat_mask_override);
    }

    // Modified post-ManaWell / post-Normalize / relocated boards are one-shot relative to the turn
    // root: enter `TerrainSolveGuard` so inner SAT solves never evict main turn-root LRU solvers.
    let _terrain_guard = TerrainSolveGuard::enter();
    let mut s0 = base.clone();
    let mut acts0: Vec<MinionsMove> = Vec::with_capacity(cs_ops.len() + 1);

    // Step 0a: Hoist `ManaWell` (supporting `Repeat -> ManaWell`, `#1617 M7`, `B7b`) to `t = 0`.
    let mut hoisted_out = SpellTurnSpec::EMPTY;
    if hoist_well {
        maybe_hoist_mana_well(&mut s0, &spec.spells, Some(&mut hoisted_out), &mut acts0);
    }

    // Step 0b: Apply all `Normalize` ops at `t = 0` (`normalize_commutes_to_t0`).
    let mut relocs: Vec<TerrainOp> = Vec::with_capacity(cs_ops.len());
    for &op in cs_ops {
        if op.op == TERRAIN_OP_NORMALIZE {
            let mv = terrain_op_to_move(op)?;
            if !Minions::is_legal(&s0, &mv) {
                return Err("illegal combat Normalize");
            }
            s0.apply_in_place(&mv);
            acts0.push(mv);
        } else {
            relocs.push(op);
        }
    }

    // Build combat-core spec (honoring `pcb_mode == 1`, relocator anchor units, combat spells,
    // `cs_terrain_ops`, `disps`, and `pcb_cards`, `N2`).
    let mut fc = *spec;
    fc.spawns = [0; NUM_CELLS];
    fc.spells = SpellTurnSpec::EMPTY;
    fc.spells.pick_offer = spec.spells.pick_offer;
    fc.spells.pcb_mode = spec.spells.pcb_mode;
    fc.spells.pcb_cards = spec.spells.pcb_cards;
    for &op in spec.spells.cs_terrain_ops_slice() {
        let _ = fc.spells.push_cs_terrain_op(op);
    }
    fc.spells.disps = spec.spells.disps;
    fc.spells.n_disps = spec.spells.n_disps;
    fc.spells.combat_cards = spec.spells.combat_cards;
    fc.spells.repeat_spent = spec
        .spells
        .repeat_spent
        .saturating_sub(hoisted_out.repeat_spent);
    fc.spells.repeat_bounced_plus1 = spec.spells.repeat_bounced_plus1;
    if hoisted_out.repeat_spent > 0 {
        let mw_code = (SpellId::ManaWell as u8) + 1;
        for slot in &mut fc.spells.repeat_bounced_plus1 {
            if *slot == mw_code {
                *slot = 0;
                break;
            }
        }
        if fc.spells.repeat_bounced_plus1[0] == 0 && fc.spells.repeat_bounced_plus1[1] != 0 {
            fc.spells.repeat_bounced_plus1.swap(0, 1);
        }
    }
    fc.spells.combat_ward_mana = spec.spells.combat_ward_mana;
    fc.spells.combat_dooms = spec.spells.combat_dooms;
    fc.spells.combat_doom_ward_mana = spec.spells.combat_doom_ward_mana;
    fc.spells.cat2a_cards = spec.spells.cat2a_cards;
    fc.spells.use_mana_well = if hoist_well { 0 } else { spec.spells.use_mana_well };
    let eff_cm: Option<Bb> = if spec.spells.pcb_mode >= 1 {
        let combat_mask = combat_mask_override
            .unwrap_or_else(|| combat_mask_with_cspell_relocators(base, spec).0);
        for c in 0..NUM_CELLS {
            if !has(combat_mask, c as u8) {
                fc.moves[c] = NO_MOVE;
            }
        }
        Some(combat_mask)
    } else {
        None
    };
    // Fast path: no relocations (only `ManaWell` / `Normalize`).
    if relocs.is_empty() {
        let (s_after, combat_acts) = attack_part_combat_only_inner_with_mask(&s0, &fc, true, eff_cm)?;
        acts0.extend(combat_acts);
        if !verify_actions_legal(base, &acts0) {
            return Err("combat cspell trace failed is_legal");
        }
        return Ok((s_after, acts0));
    }

    // Sub-fast-path: try applying all `relocs` at `t = 0` in declared order.
    {
        let mut s_batch = s0.clone();
        let mut batch_acts = acts0.clone();
        let mut all_ok = true;
        for &op in &relocs {
            let Ok(mv) = terrain_op_to_move(op) else {
                all_ok = false;
                break;
            };
            if !Minions::is_legal(&s_batch, &mv) {
                all_ok = false;
                break;
            }
            s_batch.apply_in_place(&mv);
            batch_acts.push(mv);
        }
        if all_ok {
            if let Ok((s_after, combat_acts)) =
                attack_part_combat_only_inner_with_mask(&s_batch, &fc, true, eff_cm)
            {
                batch_acts.extend(combat_acts);
                if verify_actions_legal(base, &batch_acts) {
                    return Ok((s_after, batch_acts));
                }
            }
        }
    }

    // General causal permutation search (`<= k! <= 24`, per-step advance bitmask `0..(1<<k)`
    // matching `search_reloc_perm`, `X2`): interleave `relocs[π[j]]` with `combat_fixpoint_step`
    // on live state `s` and verify every move via `Minions::is_legal`!
    let start_post_reset = base.post_reset_same_turn;
    let start_scores = base.scores;
    let mut cur = s0.clone();
    let mut cur_acts = Vec::with_capacity(acts0.len() + 32);
    for perm in index_permutations(relocs.len()) {
        for advance_mask in 0usize..(1usize << relocs.len()) {
            cur.clone_from(&s0);
            cur_acts.clear();
            cur_acts.extend_from_slice(&acts0);
            let mut tr = init_combat_tracker(&cur, &fc);
            let mut perm_ok = true;

            for (step_pos, &idx) in perm.iter().enumerate() {
                let op = relocs[idx];
                let Ok(mv) = terrain_op_to_move(op) else {
                    perm_ok = false;
                    break;
                };
                let advance_before = ((advance_mask >> step_pos) & 1) != 0;
                if advance_before || !Minions::is_legal(&cur, &mv) {
                    combat_fixpoint_step(
                        &mut cur,
                        &fc,
                        &mut tr,
                        &mut cur_acts,
                        start_post_reset,
                        start_scores,
                        false,
                    );
                    let reset = (!start_post_reset && cur.post_reset_same_turn)
                        || cur.scores != start_scores;
                    if cur.winner != 0 || reset {
                        break;
                    }
                }
                if !Minions::is_legal(&cur, &mv) {
                    perm_ok = false;
                    break;
                }
                cur.apply_in_place(&mv);
                cur_acts.push(mv);
            }
            if !perm_ok {
                continue;
            }
            // Finish remaining combat moves/attacks/exiles after all relocations fired.
            let reset_now =
                (!start_post_reset && cur.post_reset_same_turn) || cur.scores != start_scores;
            if cur.winner == 0 && !reset_now {
                combat_fixpoint_step(
                    &mut cur,
                    &fc,
                    &mut tr,
                    &mut cur_acts,
                    start_post_reset,
                    start_scores,
                    true,
                );
            }
            let reset_after =
                (!start_post_reset && cur.post_reset_same_turn) || cur.scores != start_scores;
            if cur.winner != 0 || reset_after {
                if verify_actions_legal(base, &cur_acts) {
                    return Ok((cur, cur_acts));
                }
                continue;
            }
            let done_all = tr.pending == 0
                && tr.exile_pending == 0
                && tr.fid.done_kills == tr.fid.declared_kills
                && cells(side_bb(&cur, 1)).all(|e| fc.targets[e as usize] == TARGET_STAY);
            if done_all && verify_actions_legal(base, &cur_acts) {
                return Ok((cur, cur_acts));
            }
            // Residual complete fallback via `attack_part_combat_only`: pin every friendly unit
            // already settled (not in `tr.pending` / `tr.exile_pending`) to `k = 0` so residual
            // SAT does not move already-relocated or non-combat PCB units (`N2`).
            let mut rem = TurnSpec::empty();
            rem.spells = fc.spells;
            rem.spells.pcb_mode = 0;
            for c in cells(side_bb(&cur, 0)) {
                rem.moves[c as usize] = 0;
            }
            for o in cells(tr.pending) {
                let d = tr.want[o as usize];
                if d != NO_CELL && cur.piece_at(o).is_some_and(|(sd, _)| sd == 0) {
                    if let Some(k) = offset_index(o, d) {
                        rem.moves[o as usize] = k;
                    }
                }
            }
            for o in cells(tr.exile_pending) {
                let c_ex = tr.exile_at[o as usize];
                if c_ex != NO_CELL && cur.piece_at(c_ex).is_some_and(|(sd, _)| sd == 0) {
                    rem.moves[c_ex as usize] = MOVE_EXILE;
                }
            }
            for e in cells(side_bb(&cur, 1)) {
                if fc.targets[e as usize] != TARGET_STAY {
                    rem.targets[e as usize] = fc.targets[e as usize];
                }
            }
            if let Ok((s_fin, rem_acts)) = attack_part_combat_only(&cur, &rem) {
                cur_acts.extend(rem_acts);
                if verify_actions_legal(base, &cur_acts) {
                    return Ok((s_fin, cur_acts));
                }
            }
        }
    }

    Err("combat terrain relocation schedule failed")
}

/// Hard cap on `attack_part_combat_only` solves inside [`realize_pcb_combat_cspell_fallback`].
const MAX_PCB_CSPELL_FALLBACK_SOLVES: usize = 16;

/// Strict replay + combat-spec + `pcb_mode == 1` pin preservation verifier for
/// [`realize_pcb_combat_cspell_fallback`]:
/// 1. Every emitted atomic action replays legally from `base` (`Minions::is_legal`).
/// 2. Unless a mid-turn win or board reset occurred:
///    - All declared enemy kills/unsummons in `fc.targets` are removed and all staying enemies remain.
///    - Every friendly unit with `fc.moves[c] == NO_MOVE` (non-combat PCB unit) stays on `c`
///      (identical piece, unchanged `MOVED` bit; and unchanged `ATTACKED` bit whenever no
///      combat-phase Cat-2a displacement spell was cast). When a combat-phase displacement
///      (`disp_tier3_search`) pulled an enemy next to a stationary `NO_MOVE` unit and let it
///      attack in place, downstream [`finish_pcb_from_combat_state`] still replay-verifies
///      exact `PcbCtx` / `Retreat` / `PcbRealization` compatibility on `s_fin`.
///    - Every friendly unit with declared move `fc.moves[c] == k < N_OFFSETS` arrives at
///      `MOVE_DEST[c][k]` with its exact unit type, and surviving friendly count matches exiles.
///    - Every terrain kind touched by `cs_ops` ends on its final declared cell (or cleared).
fn verify_pcb_combat_fallback(
    base: &MinionsState,
    s_fin: &MinionsState,
    fc: &TurnSpec,
    cs_ops: &[TerrainOp],
    acts: &[MinionsMove],
    start_post_reset: bool,
    start_scores: [u8; 2],
) -> bool {
    if !verify_actions_legal(base, acts) {
        return false;
    }
    let ended = s_fin.winner != 0
        || (!start_post_reset && s_fin.post_reset_same_turn)
        || s_fin.scores != start_scores;
    if ended {
        return true;
    }
    let has_disp = acts.iter().any(|mv| {
        matches!(
            mv,
            MinionsMove::CastSpell2 { spell, .. } if spell.is_cat2a_disp()
        )
    });
    if !has_disp {
        if !cells(side_bb(s_fin, 1)).all(|e| fc.targets[e as usize] == TARGET_STAY) {
            return false;
        }
        for e in cells(side_bb(base, 1)) {
            if fc.targets[e as usize] == TARGET_STAY
                && !s_fin.piece_at(e).is_some_and(|(sd, _)| sd == 1)
            {
                return false;
            }
        }
    } else {
        let stay_count = cells(side_bb(base, 1))
            .filter(|&e| fc.targets[e as usize] == TARGET_STAY)
            .count();
        if side_bb(s_fin, 1).count_ones() as usize != stay_count {
            return false;
        }
    }
    // Verify EVERY friendly unit matches `fc.moves` AND `pcb_mode == 1` `NO_MOVE` units NEVER moved!
    let mut base_friends = 0usize;
    let mut declared_exiles = 0usize;
    for c in cells(side_bb(base, 0)) {
        base_friends += 1;
        let k = fc.moves[c as usize];
        if k == NO_MOVE {
            if s_fin.piece_at(c) != base.piece_at(c) {
                return false;
            }
            let mask = if has_disp { MOVED } else { MOVED | ATTACKED };
            if (s_fin.pstate[c as usize] & mask) != (base.pstate[c as usize] & mask) {
                return false;
            }
        } else if k == MOVE_EXILE {
            declared_exiles += 1;
        } else if (k as usize) < N_OFFSETS {
            let d = MOVE_DEST[c as usize][k as usize];
            if d == NO_CELL || s_fin.piece_at(d) != base.piece_at(c) {
                return false;
            }
        } else {
            return false;
        }
    }
    if side_bb(s_fin, 0).count_ones() as usize + declared_exiles != base_friends {
        return false;
    }
    // Verify final terrain placements for all terrain kinds declared in `cs_ops`.
    let mut expected_terr = base.terrains();
    let mut touched_mask = 0u8;
    for &op in cs_ops {
        let Some(tk) = op.terrain_kind() else {
            return false;
        };
        let ti = tk.index();
        touched_mask |= 1u8 << ti;
        expected_terr[ti] = if op.op == TERRAIN_OP_NORMALIZE {
            NO_CELL
        } else {
            op.dst
        };
    }
    let fin_terr = s_fin.terrains();
    for ti in 0..expected_terr.len() {
        if (touched_mask & (1u8 << ti)) != 0 && fin_terr[ti] != expected_terr[ti] {
            return false;
        }
    }
    true
}

/// Apply `ops` in any valid permutation on `s_start`, returning the resulting state & appended moves.
fn try_apply_reloc_subset(
    s_start: &MinionsState,
    ops: &[TerrainOp],
) -> Option<(MinionsState, Vec<MinionsMove>)> {
    if ops.is_empty() {
        return Some((s_start.clone(), Vec::new()));
    }
    let mut s_try = s_start.clone();
    let mut out = Vec::with_capacity(ops.len());
    for perm in index_permutations(ops.len()) {
        s_try.clone_from(s_start);
        out.clear();
        let mut ok = true;
        for &idx in &perm {
            let Ok(mv) = terrain_op_to_move(ops[idx]) else {
                ok = false;
                break;
            };
            if !Minions::is_legal(&s_try, &mv) {
                ok = false;
                break;
            }
            s_try.apply_in_place(&mv);
            out.push(mv);
        }
        if ok {
            return Some((s_try, out));
        }
    }
    None
}

/// Finish a single candidate post-combat state `(s_after, cand_acts)` inside
/// [`try_pcb_combat_cspell_fallback_candidates`]: handles mid-turn win/reset, applies `post_ops`
/// (with an optional post-combat `ManaWell` hoist when `allow_post_hoist_well` is set and a
/// trailing terrain spell / `Normalize` needs the extra mana), gates through
/// [`verify_pcb_combat_fallback`], and passes the verified `(s_fin, acts)` to `accept`.
#[allow(clippy::too_many_arguments)]
fn try_post_combat_ops_and_accept<T, F>(
    base: &MinionsState,
    fc: &TurnSpec,
    spec: &TurnSpec,
    cs_ops: &[TerrainOp],
    post_ops: &[TerrainOp],
    allow_post_hoist_well: bool,
    s_after: MinionsState,
    mut cand_acts: Vec<MinionsMove>,
    start_post_reset: bool,
    start_scores: [u8; 2],
    accept: &mut F,
) -> Option<T>
where
    F: FnMut(MinionsState, Vec<MinionsMove>) -> Result<T, &'static str>,
{
    let ended = s_after.winner != 0
        || (!start_post_reset && s_after.post_reset_same_turn)
        || s_after.scores != start_scores;
    if ended {
        if verify_pcb_combat_fallback(
            base,
            &s_after,
            fc,
            cs_ops,
            &cand_acts,
            start_post_reset,
            start_scores,
        ) {
            if let Ok(res) = accept(s_after, cand_acts) {
                return Some(res);
            }
        }
        return None;
    }

    // 1. Apply `post_ops` directly on `s_after`.
    if let Some((s_fin, post_acts)) = try_apply_reloc_subset(&s_after, post_ops) {
        if allow_post_hoist_well {
            let mut full_acts = cand_acts.clone();
            full_acts.extend(post_acts);
            if verify_pcb_combat_fallback(
                base,
                &s_fin,
                fc,
                cs_ops,
                &full_acts,
                start_post_reset,
                start_scores,
            ) {
                if let Ok(res) = accept(s_fin, full_acts) {
                    return Some(res);
                }
            }
        } else {
            cand_acts.extend(post_acts);
            if verify_pcb_combat_fallback(
                base,
                &s_fin,
                fc,
                cs_ops,
                &cand_acts,
                start_post_reset,
                start_scores,
            ) {
                if let Ok(res) = accept(s_fin, cand_acts) {
                    return Some(res);
                }
            }
            return None;
        }
    }

    // 2. If `hoist_well` is active and combat ran on unmodified `base` without casting `ManaWell`,
    //    try hoisting `ManaWell` right before `post_ops` so terrain spells / `Normalize` can pay.
    if allow_post_hoist_well {
        let mut s_mw = s_after;
        let before_len = cand_acts.len();
        maybe_hoist_mana_well(&mut s_mw, &spec.spells, None, &mut cand_acts);
        if cand_acts.len() > before_len {
            if let Some((s_fin, post_acts)) = try_apply_reloc_subset(&s_mw, post_ops) {
                cand_acts.extend(post_acts);
                if verify_pcb_combat_fallback(
                    base,
                    &s_fin,
                    fc,
                    cs_ops,
                    &cand_acts,
                    start_post_reset,
                    start_scores,
                ) {
                    if let Ok(res) = accept(s_fin, cand_acts) {
                        return Some(res);
                    }
                }
            }
        }
    }

    None
}

/// Strictly failure-only candidate iterator called EXCLUSIVELY from [`realize_pcb_turn`] (and
/// [`realize_pcb_combat_cspell_fallback`]) when [`realize_combat_with_cspell`] OR
/// [`finish_pcb_from_combat_state`] returns `Err(_)` (leaving `steps.rs` search calls to
/// `realize_combat_with_cspell` 100% untouched):
/// 1. Stage 2a: combat-first on unmodified `base` (matching `finish_combat_for_pcb` on the
///    `NO_MOVE -> 0` pinned spec, then applying ALL `cs_ops` including `Normalize` on `s_after`;
///    plus combat-first on `s0` when `hoist_well` or `t=0` `Normalize` is needed).
/// 2. Stage 1 (1 call): `combat_decide_with_terrain` on `fc_pinned` + remaining post-combat
///    `Stage::CombatSpells` terrain ops (`rem_post_ops`).
/// 3. Stage 2b (bounded `<= MAX_PCB_CSPELL_FALLBACK_SOLVES = 16` solves, strictly keeping
///    `pcb_mode == 1` pins — NEVER moving any `NO_MOVE` PCB unit!): `(pre_ops, post_ops)` splits
///    for `relocs.len() <= MAX_CS_TERRAIN_OPS` (4).
///
/// Every candidate is strictly gated by [`verify_pcb_combat_fallback`] before being handed to
/// `accept`, returning the first `Ok(res)`.
fn try_pcb_combat_cspell_fallback_candidates<T, F>(
    base: &MinionsState,
    spec: &TurnSpec,
    combat_mask_override: Option<Bb>,
    mut accept: F,
) -> Result<T, &'static str>
where
    F: FnMut(MinionsState, Vec<MinionsMove>) -> Result<T, &'static str>,
{
    let cs_ops = spec.spells.cs_terrain_ops_slice();
    let hoist_well = base.spells_enabled
        && spec.spells.use_mana_well != 0
        && !base.side_has_inf_mana(0);
    if cs_ops.is_empty() && !hoist_well {
        return Err("combat terrain relocation schedule failed");
    }

    let start_post_reset = base.post_reset_same_turn;
    let start_scores = base.scores;

    // Build exact combat-core spec `fc` (identical to `realize_combat_with_cspell`) and
    // `fc_pinned` (`NO_MOVE -> 0` on all non-combat friends, matching `finish_combat_for_pcb`).
    let mut fc = *spec;
    fc.spawns = [0; NUM_CELLS];
    fc.spells = SpellTurnSpec::EMPTY;
    fc.spells.pick_offer = spec.spells.pick_offer;
    fc.spells.pcb_mode = spec.spells.pcb_mode;
    fc.spells.pcb_cards = spec.spells.pcb_cards;
    for &op in cs_ops {
        let _ = fc.spells.push_cs_terrain_op(op);
    }
    fc.spells.disps = spec.spells.disps;
    fc.spells.n_disps = spec.spells.n_disps;
    fc.spells.combat_cards = spec.spells.combat_cards;
    fc.spells.repeat_spent = spec.spells.repeat_spent;
    fc.spells.repeat_bounced_plus1 = spec.spells.repeat_bounced_plus1;
    fc.spells.combat_ward_mana = spec.spells.combat_ward_mana;
    fc.spells.combat_dooms = spec.spells.combat_dooms;
    fc.spells.combat_doom_ward_mana = spec.spells.combat_doom_ward_mana;
    fc.spells.cat2a_cards = spec.spells.cat2a_cards;
    fc.spells.use_mana_well = spec.spells.use_mana_well;
    let eff_cm: Option<Bb> = if spec.spells.pcb_mode >= 1 {
        let combat_mask = combat_mask_override
            .unwrap_or_else(|| combat_mask_with_cspell_relocators(base, spec).0);
        for c in 0..NUM_CELLS {
            if !has(combat_mask, c as u8) {
                fc.moves[c] = NO_MOVE;
            }
        }
        Some(combat_mask)
    } else {
        None
    };

    let mut fc_pinned = fc;
    fc_pinned.spells = SpellTurnSpec::EMPTY;
    fc_pinned.spells.pcb_mode = spec.spells.pcb_mode;
    for f in cells(side_bb(base, 0)) {
        if fc_pinned.moves[f as usize] == NO_MOVE {
            fc_pinned.moves[f as usize] = 0;
        }
    }

    // Prepare `s0` (optional `t=0` `ManaWell` + `Normalize` prefix) and non-`Normalize` `relocs`
    // for `s0`-based Stage 2a and Stage 2b splits (never failing early if a `Normalize` is only
    // legal post-combat!).
    let mut s0 = base.clone();
    let mut acts0: Vec<MinionsMove> = Vec::with_capacity(cs_ops.len() + 1);
    let mut hoisted_out = SpellTurnSpec::EMPTY;
    if hoist_well {
        maybe_hoist_mana_well(&mut s0, &spec.spells, Some(&mut hoisted_out), &mut acts0);
    }
    let mut relocs: Vec<TerrainOp> = Vec::with_capacity(cs_ops.len());
    let mut s0_ok = true;
    for &op in cs_ops {
        if op.op == TERRAIN_OP_NORMALIZE {
            if let Ok(mv) = terrain_op_to_move(op) {
                if Minions::is_legal(&s0, &mv) {
                    s0.apply_in_place(&mv);
                    acts0.push(mv);
                } else {
                    s0_ok = false;
                }
            } else {
                s0_ok = false;
            }
        } else {
            relocs.push(op);
        }
    }

    let mut fc_s2 = fc;
    fc_s2.spells.repeat_spent = spec
        .spells
        .repeat_spent
        .saturating_sub(hoisted_out.repeat_spent);
    if hoisted_out.repeat_spent > 0 {
        let mw_code = (SpellId::ManaWell as u8) + 1;
        for slot in &mut fc_s2.spells.repeat_bounced_plus1 {
            if *slot == mw_code {
                *slot = 0;
                break;
            }
        }
        if fc_s2.spells.repeat_bounced_plus1[0] == 0 && fc_s2.spells.repeat_bounced_plus1[1] != 0 {
            fc_s2.spells.repeat_bounced_plus1.swap(0, 1);
        }
    }
    fc_s2.spells.use_mana_well = if hoist_well { 0 } else { spec.spells.use_mana_well };

    let mut solves_used = 0usize;

    // Priority (i) — Stage 2a: Combat FIRST on unmodified `base` (matching `finish_combat_for_pcb`),
    // then apply ALL `cs_ops` (including `Normalize`) on `s_after`.
    {
        let _terrain_guard = TerrainSolveGuard::enter();
        let has_explicit_combat_cards =
            spec.spells.combat_cards_total() > 0 || spec.spells.combat_dooms > 0;
        let wants_cs = wants_combat_spells(&fc.spells);

        if has_explicit_combat_cards && solves_used < MAX_PCB_CSPELL_FALLBACK_SOLVES {
            solves_used += 1;
            if let Ok((s_after, combat_acts)) =
                attack_part_combat_only_inner_with_mask(base, &fc, true, eff_cm)
            {
                if let Some(res) = try_post_combat_ops_and_accept(
                    base,
                    &fc,
                    spec,
                    cs_ops,
                    cs_ops,
                    hoist_well,
                    s_after,
                    combat_acts,
                    start_post_reset,
                    start_scores,
                    &mut accept,
                ) {
                    return Ok(res);
                }
            }
        }

        if solves_used < MAX_PCB_CSPELL_FALLBACK_SOLVES {
            solves_used += 1;
            if let Ok((s_after, combat_acts)) =
                attack_part_combat_only_inner_with_mask(base, &fc_pinned, false, eff_cm)
            {
                if let Some(res) = try_post_combat_ops_and_accept(
                    base,
                    &fc,
                    spec,
                    cs_ops,
                    cs_ops,
                    hoist_well,
                    s_after,
                    combat_acts,
                    start_post_reset,
                    start_scores,
                    &mut accept,
                ) {
                    return Ok(res);
                }
            }
        }

        if !has_explicit_combat_cards && wants_cs && solves_used < MAX_PCB_CSPELL_FALLBACK_SOLVES {
            solves_used += 1;
            if let Ok((s_after, combat_acts)) =
                attack_part_combat_only_inner_with_mask(base, &fc, true, eff_cm)
            {
                if let Some(res) = try_post_combat_ops_and_accept(
                    base,
                    &fc,
                    spec,
                    cs_ops,
                    cs_ops,
                    hoist_well,
                    s_after,
                    combat_acts,
                    start_post_reset,
                    start_scores,
                    &mut accept,
                ) {
                    return Ok(res);
                }
            }
        }

        if s0_ok
            && (hoist_well || relocs.len() < cs_ops.len())
            && solves_used < MAX_PCB_CSPELL_FALLBACK_SOLVES
        {
            solves_used += 1;
            if let Ok((s_after, combat_acts)) =
                attack_part_combat_only_inner_with_mask(&s0, &fc_s2, true, eff_cm)
            {
                let mut cand_acts = acts0.clone();
                cand_acts.extend(combat_acts);
                if let Some(res) = try_post_combat_ops_and_accept(
                    base,
                    &fc,
                    spec,
                    cs_ops,
                    &relocs,
                    false,
                    s_after,
                    cand_acts,
                    start_post_reset,
                    start_scores,
                    &mut accept,
                ) {
                    return Ok(res);
                }
            }
        }
    }

    // Priority (ii) — Stage 1 (1 call): Reconstruct `steps.rs:2921`'s exact verified
    // `TerrainRelocSchedule` (`sched.actions` + `sched.end_state`) via `combat_decide_with_terrain`,
    // then append any remaining post-combat `Stage::CombatSpells` terrain ops not yet present on
    // `sched.end_state`.
    if base.spells_enabled && base.has_any_terrain_or_blockade() {
        let ctx = TerrainClearCtx::new(base);
        let root0 = ctx.root_for_mask(0);
        let fated: Vec<u8> = cells(side_bb(base, 1)).collect();
        let moved: Vec<u8> = cells(side_bb(base, 0)).collect();
        let q = legal_query_from(&root0, &fc_pinned, &fated, &moved);
        let sched_opt: Option<(MinionsState, Vec<MinionsMove>)> =
            match combat_decide_with_terrain(&ctx, &q) {
                TerrainCombatVerdict::Accept {
                    schedule: Some(sched),
                    ..
                } => Some((sched.end_state, sched.actions)),
                TerrainCombatVerdict::Accept {
                    schedule: None,
                    plan,
                    ..
                } => Some((plan.end, plan.actions)),
                _ => None,
            };
        if let Some((s_sched, sched_acts)) = sched_opt {
            let rem_post_ops: Vec<TerrainOp> = cs_ops
                .iter()
                .copied()
                .filter(|op| match op.op {
                    TERRAIN_OP_NORMALIZE => s_sched.terrain_at(op.dst).is_some(),
                    _ => op
                        .terrain_kind()
                        .is_some_and(|tk| s_sched.terrain_at(op.dst) != Some(tk)),
                })
                .collect();
            if let Some(res) = try_post_combat_ops_and_accept(
                base,
                &fc,
                spec,
                cs_ops,
                &rem_post_ops,
                hoist_well,
                s_sched,
                sched_acts,
                start_post_reset,
                start_scores,
                &mut accept,
            ) {
                return Ok(res);
            }
        }
    }

    // Priority (iii) — Stage 2b (bounded `<= MAX_PCB_CSPELL_FALLBACK_SOLVES = 16` solves):
    // `(pre_ops, post_ops)` subset splits for `relocs.len() in 2..=MAX_CS_TERRAIN_OPS`, keeping
    // exact `pcb_mode == 1` pins.
    if s0_ok && relocs.len() >= 2 && relocs.len() <= MAX_CS_TERRAIN_OPS {
        let _terrain_guard = TerrainSolveGuard::enter();
        for pre_mask in 1usize..((1usize << relocs.len()) - 1) {
            if solves_used >= MAX_PCB_CSPELL_FALLBACK_SOLVES {
                break;
            }
            let mut pre_ops = Vec::with_capacity(relocs.len());
            let mut post_ops = Vec::with_capacity(relocs.len());
            for (i, &op) in relocs.iter().enumerate() {
                if ((pre_mask >> i) & 1) != 0 {
                    pre_ops.push(op);
                } else {
                    post_ops.push(op);
                }
            }
            if let Some((s_pre, pre_acts)) = try_apply_reloc_subset(&s0, &pre_ops) {
                solves_used += 1;
                if let Ok((s_mid, combat_acts)) =
                    attack_part_combat_only_inner_with_mask(&s_pre, &fc_s2, true, eff_cm)
                {
                    let mut cand_acts = acts0.clone();
                    cand_acts.extend_from_slice(&pre_acts);
                    cand_acts.extend(combat_acts);
                    if let Some(res) = try_post_combat_ops_and_accept(
                        base,
                        &fc,
                        spec,
                        cs_ops,
                        &post_ops,
                        false,
                        s_mid,
                        cand_acts,
                        start_post_reset,
                        start_scores,
                        &mut accept,
                    ) {
                        return Ok(res);
                    }
                }
            }
        }
    }

    Err("combat terrain relocation schedule failed")
}

/// Single-candidate wrapper around [`try_pcb_combat_cspell_fallback_candidates`] returning the
/// first [`verify_pcb_combat_fallback`]-verified `(s_cs, acts)` pair.
#[cfg_attr(not(test), allow(dead_code))]
fn realize_pcb_combat_cspell_fallback(
    base: &MinionsState,
    spec: &TurnSpec,
) -> Result<(MinionsState, Vec<MinionsMove>), &'static str> {
    try_pcb_combat_cspell_fallback_candidates(base, spec, None, |s_cs, acts| Ok((s_cs, acts)))
}

/// Complete a `pcb_mode == 1` [`TurnSpec`] from a post-combat `(s_cs, acts)` state: guards
/// mid-turn Necro kill / board reset, applies Wave-6 `CombatSpells` displacements + Hook (f2)
/// `WingClip`, compiles the post-combat board via [`pcb_realize_to_moves`] against the declared
/// `PcbRealization` (strictly validating `ATTACKED` / `Retreat` / `pstate` compatibility),
/// splices Hook (b) `ImpendingDoom` chips, applies `EndDurations` + `CardSettlement`, and closes
/// with `EndPhase`.
fn finish_pcb_from_combat_state(
    base: &MinionsState,
    spec: &TurnSpec,
    committed_combat_dests: Bb,
    mut s_cs: MinionsState,
    mut acts: Vec<MinionsMove>,
) -> Result<Vec<MinionsMove>, &'static str> {
    let board_reset =
        (!base.post_reset_same_turn && s_cs.post_reset_same_turn) || s_cs.scores != base.scores;
    if s_cs.winner != 0 || board_reset {
        return Ok(acts);
    }

    // Wave-6 mid-turn `CombatSpells` displacements + Hook (f2) pre-displacement `WingClip`
    // run strictly between `CombatMoves` and `PostCombatBoard` (`#1618 M3.2`).
    let mut emitted_durs = [false; MAX_DUR_CASTS];
    if s_cs.spells_enabled && !spec.spells.disps_slice().is_empty() && s_cs.phase == PHASE_ATTACK {
        let mut s_tmp = *spec;
        // Run ONLY `disps` + Hook (f2) here; Hook (b) doom chips splice right before `EndPhase` below.
        let mut only_wc = SpellTurnSpec::EMPTY;
        only_wc.use_mana_well = spec.spells.use_mana_well;
        only_wc.disps = spec.spells.disps;
        only_wc.n_disps = spec.spells.n_disps;
        only_wc.cat2a_cards = spec.spells.cat2a_cards;
        only_wc.repeat_bounced_plus1 = spec.spells.repeat_bounced_plus1;
        only_wc.durs = spec.spells.durs;
        only_wc.n_durs = spec.spells.n_durs;
        // Temporarily mask non-WingClip durs so Hook (b) runs after PCB walks.
        for i in 0..(only_wc.n_durs as usize).min(MAX_DUR_CASTS) {
            if only_wc.durs[i].spell_id() == Some(SpellId::ImpendingDoom) {
                only_wc.durs[i] = DurCast {
                    spell: 0,
                    target: NO_CELL,
                };
            }
        }
        s_tmp.spells = only_wc;
        emitted_durs = realize_phase_attack_disps_and_doom_chips(
            &mut s_cs,
            &s_tmp,
            committed_combat_dests,
            None,
            &mut acts,
        );
    }

    let pcb_moves = if spec.spells.pcb_mode == 2 {
        realize_post_cat3_from_spec(&s_cs, base, spec)
            .map_err(|_| "post_cat3 realize failed")?
            .1
    } else {
        let combat_units_alive = committed_combat_dests & s_cs.side_bb(0);
        let ctx = PcbCtx::new(base, &s_cs, combat_units_alive);
        let mut necro_move = if ctx.necro_orig != NO_CELL {
            spec.moves[ctx.necro_orig as usize]
        } else {
            NO_MOVE
        };
        if necro_move == NO_MOVE && ctx.forced_necro_move != NO_MOVE {
            necro_move = ctx.forced_necro_move;
        }

        // Match declared `(pcb_cards, pcb_money_spent, pcb_exiled_mask)` against `pcb_enumerate_pareto`
        // (or construct target directly if caller declared a non-Pareto valid realization).
        let declared_cards = spec.spells.pcb_cards;
        let declared_gold = spec.spells.pcb_money_spent();
        let declared_exiled = spec.spells.pcb_exiled_mask();
        let pareto = pcb_enumerate_pareto(&s_cs, &ctx, necro_move, &spec.spawns);
        let target = pareto
            .iter()
            .find(|r| {
                r.counts == declared_cards
                    && r.gold_spent == declared_gold
                    && r.exiled_mask == declared_exiled
            })
            .or_else(|| {
                pareto
                    .iter()
                    .find(|r| r.counts == declared_cards && r.gold_spent == declared_gold)
            })
            .or_else(|| pareto.iter().find(|r| r.counts == declared_cards))
            .cloned()
            .unwrap_or_else(|| {
                PcbRealization::from_parts(declared_cards, declared_gold, ctx.reinf_0, declared_exiled)
            });

        pcb_realize_to_moves(&s_cs, &ctx, necro_move, &spec.spawns, &target)?
    };
    let mut doom_chipped = false;
    for mv in pcb_moves {
        // `#1620 M7.3`: splice Hook (b) `choose_doom_chips` strictly BEFORE `EndPhase`
        // closes `PHASE_ATTACK`!
        if !doom_chipped && mv == MinionsMove::EndPhase && s_cs.phase == PHASE_ATTACK {
            doom_chipped = true;
            let mut doom_only = *spec;
            doom_only.spells.n_disps = 0;
            let _ =
                realize_phase_attack_disps_and_doom_chips(&mut s_cs, &doom_only, 0, None, &mut acts);
        }
        if !Minions::is_legal(&s_cs, &mv) {
            return Err("illegal pcb move");
        }
        s_cs.apply_in_place(&mv);
        acts.push(mv);
    }
    if !doom_chipped && s_cs.phase == PHASE_ATTACK && s_cs.winner == 0 && s_cs.side == 0 {
        let mut doom_only = *spec;
        doom_only.spells.n_disps = 0;
        let _ =
            realize_phase_attack_disps_and_doom_chips(&mut s_cs, &doom_only, 0, None, &mut acts);
    }

    if s_cs.winner == 0 && s_cs.side == 0 {
        if s_cs.spells_enabled {
            let eot_spells = strip_emitted_durs(&spec.spells, &emitted_durs);
            apply_end_durations_and_settlement(&mut s_cs, &eot_spells, None, Some(&mut acts))?;
        }
        if s_cs.winner == 0 && s_cs.side == 0 {
            if !Minions::is_legal(&s_cs, &MinionsMove::EndPhase) {
                return Err("final EndPhase illegal");
            }
            acts.push(MinionsMove::EndPhase);
        }
    }
    Ok(acts)
}

/// Strictly failure-only recovery for [`realize_pcb_turn`]: when the primary combat witness had a
/// different `ATTACKED` mask / `pstate` than `steps.rs::finish_combat_for_pcb`'s
/// `enumerate_combat_pareto` witness (e.g. `direct_spell_dp` / `pure_sat` vs `enumerate_combat_pareto`
/// on a 0-combat-card turn with `Retreat`, or a multi-plan `combat_pareto` where a non-first plan's
/// `attacked_mask` enabled `Retreat`), iterate every combat-intent-matching plan in
/// `enumerate_combat_pareto(base, &fixes)` and return the first fully replay-verified turn.
fn try_pcb_combat_pareto_recovery(
    base: &MinionsState,
    spec: &TurnSpec,
    combat_mask: Bb,
    committed_combat_dests: Bb,
) -> Option<Vec<MinionsMove>> {
    if !base.spells_enabled {
        return None;
    }
    let mut fixes: Vec<Fix> = Vec::new();
    for e in cells(side_bb(base, 1)) {
        fixes.push(Fix::Fate {
            cell: e,
            t: spec.targets[e as usize],
        });
    }
    for f in cells(side_bb(base, 0)) {
        let k = if has(combat_mask, f) {
            match spec.moves[f as usize] {
                NO_MOVE => 0,
                k => k,
            }
        } else {
            0
        };
        fixes.push(Fix::Move { cell: f, k });
    }
    let pareto = enumerate_combat_pareto(base, &fixes);
    if pareto.is_empty() {
        return None;
    }

    let declared_cards = spec.spells.combat_cards;
    let (combat_rep, combat_bounced, combat_cat2a_casts) = combat_spell_intent(&spec.spells);
    let declared_dooms = spec.spells.combat_dooms;
    let cs_ops = spec.spells.cs_terrain_ops_slice();
    let hoist_well = base.spells_enabled
        && spec.spells.use_mana_well != 0
        && !base.side_has_inf_mana(0);
    let start_post_reset = base.post_reset_same_turn;
    let start_scores = base.scores;

    let mut fc_verify = *spec;
    fc_verify.spawns = [0; NUM_CELLS];
    fc_verify.spells = SpellTurnSpec::EMPTY;
    fc_verify.spells.pcb_mode = spec.spells.pcb_mode;
    for &op in cs_ops {
        let _ = fc_verify.spells.push_cs_terrain_op(op);
    }
    if spec.spells.pcb_mode >= 1 {
        for c in 0..NUM_CELLS {
            if !has(combat_mask, c as u8) {
                fc_verify.moves[c] = NO_MOVE;
            }
        }
    }

    let mut tried = vec![false; pareto.len()];
    for pass in 0..4u8 {
        if pass == 2 && combat_bounced != [0; 2] {
            continue;
        }
        for (pi, p) in pareto.iter().enumerate() {
            if tried[pi] {
                continue;
            }
            let (p_dooms, p_cat2a) = if pass == 0 {
                let mut d = 0u8;
                let mut c2 = 0u8;
                for mv in p.actions.iter() {
                    match *mv {
                        MinionsMove::CastSpell {
                            spell: SpellId::ImpendingDoom,
                            ..
                        } => d = d.saturating_add(1),
                        MinionsMove::CastSpell { spell, .. }
                        | MinionsMove::CastSpell2 { spell, .. }
                            if spell.is_cat2a_disp() =>
                        {
                            c2 = c2.saturating_add(1);
                        }
                        _ => {}
                    }
                }
                (d, c2)
            } else {
                (0, 0)
            };
            let matches = match pass {
                0 => {
                    p.combat_cards == declared_cards
                        && p.repeat_spent == combat_rep
                        && p.repeat_bounced_plus1 == combat_bounced
                        && p_dooms == declared_dooms
                        && p_cat2a == combat_cat2a_casts
                }
                1 => {
                    p.combat_cards == declared_cards
                        && p.repeat_spent == combat_rep
                        && p.repeat_bounced_plus1 == combat_bounced
                }
                2 => p.combat_cards == declared_cards && p.repeat_spent == combat_rep,
                _ => p.combat_cards == declared_cards && p.repeat_spent == 0,
            };
            if !matches {
                continue;
            }
            tried[pi] = true;
            let offered_base = base.spells.as_deref().and_then(|sp| sp.cold.offered);
            let pick_idx = if let Some(pool) = offered_base.filter(|p| {
                spec.spells.pick_offer >= 1 && (spec.spells.pick_offer as usize) <= p.len()
            }) {
                Some(pool.canon_idx(spec.spells.pick_offer - 1))
            } else if p.offer_alive.count_ones() == 1 {
                compat_offer_pick_idx(offered_base, p.offer_alive)
            } else {
                None
            };
            let Some((s_after, combat_acts)) =
                replay_sat_order(base, &p.actions, Some(&spec.spells), pick_idx).or_else(|| {
                    // W43A-R1: retry with `PickSpell` on multi-slot mana-debt collateral plans.
                    if pick_idx.is_none()
                        && p.offer_alive.count_ones() > 1
                        && offered_base.is_some()
                    {
                        replay_sat_order(
                            base,
                            &p.actions,
                            Some(&spec.spells),
                            compat_offer_pick_idx(offered_base, p.offer_alive),
                        )
                    } else {
                        None
                    }
                })
            else {
                continue;
            };
            if cs_ops.is_empty() {
                if verify_pcb_combat_fallback(
                    base,
                    &s_after,
                    &fc_verify,
                    &[],
                    &combat_acts,
                    start_post_reset,
                    start_scores,
                ) {
                    if let Ok(out) = finish_pcb_from_combat_state(
                        base,
                        spec,
                        committed_combat_dests,
                        s_after,
                        combat_acts,
                    ) {
                        if verify_actions_legal(base, &out) {
                            return Some(out);
                        }
                    }
                }
            } else {
                let mut accept = |s_fin: MinionsState, fin_acts: Vec<MinionsMove>| {
                    let out = finish_pcb_from_combat_state(
                        base,
                        spec,
                        committed_combat_dests,
                        s_fin,
                        fin_acts,
                    )?;
                    if !verify_actions_legal(base, &out) {
                        return Err("pcb pareto recovery trace failed is_legal");
                    }
                    Ok(out)
                };
                let did_hoist_well = combat_acts.iter().any(|mv| {
                    matches!(
                        mv,
                        MinionsMove::CastSpell {
                            spell: SpellId::ManaWell,
                            ..
                        }
                    )
                });
                if let Some(out) = try_post_combat_ops_and_accept(
                    base,
                    &fc_verify,
                    spec,
                    cs_ops,
                    cs_ops,
                    hoist_well && !did_hoist_well,
                    s_after,
                    combat_acts,
                    start_post_reset,
                    start_scores,
                    &mut accept,
                ) {
                    return Some(out);
                }
            }
        }
    }
    None
}

/// Realize a complete Wave-2/3 `pcb_mode == 1` [`TurnSpec`] from `base` (`M2` + `M3` single source
/// of truth): runs [`realize_combat_with_cspell`] -> [`finish_pcb_from_combat_state`] on the fast
/// path, with strictly failure-only recovery via [`try_pcb_combat_cspell_fallback_candidates`],
/// [`try_pcb_combat_pareto_recovery`], and `attack_part_combat_only_no_spell_sat`.
pub fn realize_pcb_turn(
    base: &MinionsState,
    spec: &TurnSpec,
) -> Result<Vec<MinionsMove>, &'static str> {
    realize_pcb_turn_with_masks(base, spec, None)
}

fn realize_pcb_turn_with_masks(
    base: &MinionsState,
    spec: &TurnSpec,
    masks_override: Option<(Bb, Bb)>,
) -> Result<Vec<MinionsMove>, &'static str> {
    if spec.necro_pick != NO_NECRO_PICK {
        let mv = MinionsMove::PickNecro(spec.necro_pick);
        if Minions::is_legal(base, &mv) {
            return Ok(vec![mv]);
        }
        return Err("illegal necro pick");
    }
    if base.side == 1 {
        let m_rot = masks_override.map(|(cm, ccd)| (rot_bb(cm), rot_bb(ccd)));
        let acts_rot = realize_pcb_turn_with_masks(&base.rotated(), &spec.rotated(), m_rot)?;
        return Ok(acts_rot.iter().map(MinionsMove::rotated).collect());
    }

    let (combat_mask, committed_combat_dests) =
        masks_override.unwrap_or_else(|| combat_mask_with_cspell_relocators(base, spec));

    // Wave 43 canonical Move #0: hoist `PickSpell` BEFORE combat / `ManaWell` / `Normalize` / PCB
    // whenever `spec.spells.pick_offer != 0` and an offer is pending on `base`.
    // Preserve the pre-`PickSpell` `(combat_mask, committed_combat_dests)` so `StepState` and
    // `realize_pcb_turn` agree 100% on `combat_units_alive` even when the passed offered card was
    // `Cleave`/Cat-2a/`ManaWell`.
    if base.spells_enabled && !base.necro_pick_pending[0] && spec.spells.pick_offer >= 1 {
        if let Some(pool) = base
            .spells
            .as_deref()
            .and_then(|sp| sp.cold.offered)
            .filter(|p| (spec.spells.pick_offer as usize) <= p.len())
        {
            let mv = MinionsMove::PickSpell {
                idx: pool.canon_idx(spec.spells.pick_offer - 1),
            };
            if !Minions::is_legal(base, &mv) {
                return Err("illegal start-of-turn PickSpell");
            }
            let mut base_picked = base.clone();
            base_picked.apply_in_place(&mv);
            match realize_pcb_turn_with_masks(
                &base_picked,
                spec,
                Some((combat_mask, committed_combat_dests)),
            ) {
                Ok(rest) => {
                    let mut out = Vec::with_capacity(1 + rest.len());
                    out.push(mv);
                    out.extend(rest);
                    return Ok(out);
                }
                Err(err) => {
                    // Failure-only fallback on the ORIGINAL pre-`PickSpell` `base`: ensures
                    // `enumerate_combat_pareto(base, &fixes)` hits the exact same CNF / `ATTACKED`
                    // mask as `StepState::finish_combat_for_pcb` (e.g. `CAT3_RETREAT` after an
                    // offered combat spell!).
                    if let Some(full_acts) = try_pcb_combat_pareto_recovery(
                        base,
                        spec,
                        combat_mask,
                        committed_combat_dests,
                    ) {
                        return Ok(full_acts);
                    }
                    return Err(err);
                }
            }
        }
    }

    // Fast path (100% unchanged): `realize_combat_with_cspell` -> `finish_pcb_from_combat_state`.
    let primary_err = match realize_combat_with_cspell_with_mask(base, spec, Some(combat_mask)) {
        Ok((s_cs, acts)) => {
            match finish_pcb_from_combat_state(base, spec, committed_combat_dests, s_cs, acts) {
                Ok(full_acts) => return Ok(full_acts),
                Err(e) => e,
            }
        }
        Err(e) => e,
    };

    // Failure-only recovery when EITHER `realize_combat_with_cspell` OR
    // `finish_pcb_from_combat_state` failed (leaving `realize_combat_with_cspell` 100% unchanged!).
    let cs_ops = spec.spells.cs_terrain_ops_slice();
    let hoist_well = base.spells_enabled
        && spec.spells.use_mana_well != 0
        && !base.side_has_inf_mana(0);
    if !cs_ops.is_empty() || hoist_well {
        if let Ok(full_acts) = try_pcb_combat_cspell_fallback_candidates(
            base,
            spec,
            Some(combat_mask),
            |s_cs, acts| {
                let out =
                    finish_pcb_from_combat_state(base, spec, committed_combat_dests, s_cs, acts)?;
                if !verify_actions_legal(base, &out) {
                    return Err("pcb recovery trace failed is_legal");
                }
                Ok(out)
            },
        ) {
            return Ok(full_acts);
        }
    }

    // Failure-only combat Pareto recovery (`W39 Track 1`): handles `ATTACKED` / `pstate` witness
    // drift between `direct_spell_dp`/`pure_sat`/`realize_canonical_into` and
    // `steps.rs::finish_combat_for_pcb`'s `enumerate_combat_pareto` witness (including multi-plan
    // `combat_pareto` turns where a non-first plan enabled `Retreat`).
    if let Some(full_acts) =
        try_pcb_combat_pareto_recovery(base, spec, combat_mask, committed_combat_dests)
    {
        return Ok(full_acts);
    }

    // When `cs_ops.is_empty()` and `finish_pcb_from_combat_state` failed (e.g. witness drift
    // between `allow_spell_sat` / `realize_combat_with_spells_sat` and `finish_combat_for_pcb`),
    // retry combat via `attack_part_combat_only_no_spell_sat` on the `NO_MOVE -> 0` pinned
    // `fc_spec` -> `finish_pcb_from_combat_state`.
    if cs_ops.is_empty() {
        let mut fc_verify = *spec;
        fc_verify.spawns = [0; NUM_CELLS];
        fc_verify.spells = SpellTurnSpec::EMPTY;
        fc_verify.spells.pcb_mode = spec.spells.pcb_mode;
        if spec.spells.pcb_mode >= 1 {
            for c in 0..NUM_CELLS {
                if !has(combat_mask, c as u8) {
                    fc_verify.moves[c] = NO_MOVE;
                }
            }
        }
        let mut fc_pinned = fc_verify;
        for f in cells(side_bb(base, 0)) {
            if fc_pinned.moves[f as usize] == NO_MOVE {
                fc_pinned.moves[f as usize] = 0;
            }
        }
        let start_post_reset = base.post_reset_same_turn;
        let start_scores = base.scores;
        if let Ok((s_cs, acts)) =
            attack_part_combat_only_inner_with_mask(base, &fc_pinned, false, Some(combat_mask))
        {
            if verify_pcb_combat_fallback(
                base,
                &s_cs,
                &fc_verify,
                &[],
                &acts,
                start_post_reset,
                start_scores,
            ) {
                if let Ok(out) =
                    finish_pcb_from_combat_state(base, spec, committed_combat_dests, s_cs, acts)
                {
                    if verify_actions_legal(base, &out) {
                        return Ok(out);
                    }
                }
            }
        }
    }

    Err(primary_err)
}

/// [`realize`] for a position whose mover is side 0.
fn realize_canonical(state: &MinionsState, spec: &TurnSpec) -> Realized {
    realize_canonical_to(state, spec, false)
}

/// The attack part of [`realize`] only, for a side-0 (canonical) state: `next`
/// is the position right after the attack phase closes -- the spawn phase, or
/// the next turn on turn 0, or a finished game. Spawns are not declared.
pub fn realize_attack(state: &MinionsState, spec: &TurnSpec) -> Realized {
    debug_assert_eq!(state.side, 0);
    realize_canonical_to(state, spec, true)
}

/// [`realize_attack`] without the action list (`actions` is empty): for
/// checks that only read the outcome. No allocation.
pub fn realize_attack_quiet(state: &MinionsState, spec: &TurnSpec) -> Realized {
    debug_assert_eq!(state.side, 0);
    thread_local! {
        static BUF: RefCell<Vec<MinionsMove>> = RefCell::new(Vec::with_capacity(64));
    }
    BUF.with(|b| {
        let mut b = b.borrow_mut();
        b.clear();
        let (next, spec, fidelity) = realize_canonical_into(state, spec, true, &mut b);
        Realized {
            actions: Vec::new(),
            next,
            spec,
            fidelity,
        }
    })
}

#[inline]
fn realize_canonical_to(state: &MinionsState, spec: &TurnSpec, stop_at_spawn: bool) -> Realized {
    let mut actions = Vec::with_capacity(32);
    let (next, spec, fidelity) = realize_canonical_into(state, spec, stop_at_spawn, &mut actions);
    Realized {
        actions,
        next,
        spec,
        fidelity,
    }
}

/// The realizer, appending the actions to `actions`: the end state, what
/// happened, and the fidelity.
#[inline]
fn realize_canonical_into(
    state: &MinionsState,
    spec: &TurnSpec,
    stop_at_spawn: bool,
    actions: &mut Vec<MinionsMove>,
) -> (MinionsState, TurnSpec, Fidelity) {
    debug_assert_eq!(state.side, 0);
    let me = state.side;
    let mut s = state.clone();
    let mut out = TurnSpec::empty();
    let mut fid = Fidelity::default();

    // `B3`: Handle post-reset `PickNecro` turns directly (never emit an illegal `EndPhase`
    // while `necro_pick_pending[me]` is true).
    if spec.necro_pick != NO_NECRO_PICK {
        let mv = MinionsMove::PickNecro(spec.necro_pick);
        if Minions::is_legal(&s, &mv) {
            s.apply_in_place(&mv);
            actions.push(mv);
            out.necro_pick = spec.necro_pick;
            return (s, out, fid);
        }
    }
    if s.necro_pick_pending[me as usize] {
        return (s, out, fid);
    }

    let start_post_reset = s.post_reset_same_turn;
    let start_scores = s.scores;

    // Wave 43 canonical Move #0: hoist `PickSpell` BEFORE `ManaWell` / combat / `disps` / EOT
    // whenever `spec.spells.pick_offer` is explicitly `1` or `2` (never blindly picking under
    // `stop_at_spawn` or mid-turn Necro-kill specs where `pick_offer == 0`).
    let mut picked_offer = 0u8;
    if s.spells_enabled && spec.spells.pick_offer >= 1 {
        if let Some(pool) = s
            .spells
            .as_deref()
            .and_then(|sp| sp.cold.offered)
            .filter(|p| (spec.spells.pick_offer as usize) <= p.len())
        {
            let idx = pool.canon_idx(spec.spells.pick_offer - 1);
            let mv = MinionsMove::PickSpell { idx };
            if Minions::is_legal(&s, &mv) {
                s.apply_in_place(&mv);
                actions.push(mv);
                picked_offer = idx + 1;
                out.spells.pick_offer = picked_offer;
            }
        }
    }
    let s_post_pick = if picked_offer != 0 {
        Some(s.clone())
    } else {
        None
    };
    let combat_base = s_post_pick.as_ref().unwrap_or(state);

    // Pre-combat `CombatSpells` terrain ops or Wave 4/5 spell-assisted combat:
    // hoist `ManaWell` (if requested) before any mid-turn combat/displacement spells (`#1618 M3.1`).
    let mut tr = init_combat_tracker(&s, spec);
    if picked_offer != 0 {
        tr.out.spells.pick_offer = picked_offer;
    }
    let wants_spell_combat = s.spells_enabled && wants_combat_spells(&spec.spells);
    if s.spells_enabled && !spec.spells.cs_terrain_ops_slice().is_empty() {
        if let Ok((s_after, cs_acts)) = realize_combat_with_cspell(&s, spec) {
            s = s_after;
            populate_combat_spell_spec(combat_base, &cs_acts, &mut out);
            if picked_offer != 0 {
                out.spells.pick_offer = picked_offer;
            }
            actions.extend(cs_acts);
            out.moves = spec.moves;
            out.targets = spec.targets;
            for &op in spec.spells.cs_terrain_ops_slice() {
                let _ = out.spells.push_cs_terrain_op(op);
            }
            fid.declared_moves = tr.fid.declared_moves;
            fid.done_moves = tr.fid.declared_moves;
            fid.declared_kills = tr.fid.declared_kills;
            fid.done_kills = tr.fid.declared_kills;
        } else {
            combat_fixpoint_step(
                &mut s,
                spec,
                &mut tr,
                actions,
                start_post_reset,
                start_scores,
                true,
            );
            out = tr.out;
            if picked_offer != 0 {
                out.spells.pick_offer = picked_offer;
            }
            fid = tr.fid;
        }
    } else if wants_spell_combat {
        if let SatRealizeOutcome::Realized(s_sp, sp_acts) =
            realize_combat_with_spells_sat(&s, spec, true)
        {
            s = s_sp;
            populate_combat_spell_spec(combat_base, &sp_acts, &mut out);
            if picked_offer != 0 {
                out.spells.pick_offer = picked_offer;
            }
            actions.extend(sp_acts);
            out.moves = spec.moves;
            out.targets = spec.targets;
            fid.declared_moves = tr.fid.declared_moves;
            fid.done_moves = tr.fid.declared_moves;
            fid.declared_kills = tr.fid.declared_kills;
            fid.done_kills = tr.fid.declared_kills;
        } else {
            maybe_hoist_mana_well(&mut s, &spec.spells, Some(&mut out.spells), actions);
            combat_fixpoint_step(
                &mut s,
                spec,
                &mut tr,
                actions,
                start_post_reset,
                start_scores,
                true,
            );
            out = tr.out;
            if picked_offer != 0 {
                out.spells.pick_offer = picked_offer;
            }
            fid = tr.fid;
        }
    } else {
        if s.spells_enabled && spec.spells.has_combat_spells() {
            maybe_hoist_mana_well(&mut s, &spec.spells, Some(&mut out.spells), actions);
        }
        combat_fixpoint_step(
            &mut s,
            spec,
            &mut tr,
            actions,
            start_post_reset,
            start_scores,
            true,
        );
        out = tr.out;
        if picked_offer != 0 {
            out.spells.pick_offer = picked_offer;
        }
        fid = tr.fid;
    }

    let mut board_reset = (!start_post_reset && s.post_reset_same_turn) || s.scores != start_scores;

    // `#1618 M3.2` + `#1620 M7.3`: emit Wave-6 mid-turn displacements + Hook (f2) `WingClip`
    // AND Wave-5 Hook (b) `choose_doom_chips` strictly AFTER `exile_pending` flush and BEFORE `EndPhase`.
    // When `disps` vacates a choke hex or breaks a `Taunt`/`Sticky` aura, run a follow-up
    // `combat_fixpoint_step` pass so unblocked declared moves/attacks actually execute (`B7c`).
    let mut emitted_durs = [false; MAX_DUR_CASTS];
    if s.winner == 0 && !board_reset && s.spells_enabled && s.phase == PHASE_ATTACK && !stop_at_spawn
    {
        let mut pref_chippers: Bb = 0;
        for c in cells(side_bb(&s, me)) {
            if spec.moves[c as usize] == 0 {
                pref_chippers |= bit(c);
            }
        }
        emitted_durs = realize_phase_attack_disps_and_doom_chips(
            &mut s,
            spec,
            pref_chippers,
            Some(&mut out.spells),
            actions,
        );
        if !spec.spells.disps_slice().is_empty()
            && (fid.done_moves < fid.declared_moves || fid.done_kills < fid.declared_kills)
        {
            tr.out.spells = out.spells;
            combat_fixpoint_step(
                &mut s,
                spec,
                &mut tr,
                actions,
                start_post_reset,
                start_scores,
                true,
            );
            out = tr.out;
            fid = tr.fid;
            board_reset =
                (!start_post_reset && s.post_reset_same_turn) || s.scores != start_scores;
        }
    }

    // ── Close the attack phase. When spawn-locked this ends the turn outright
    // (after realizing Spell Era durations/settlement when `spells_enabled`).
    // Under `stop_at_spawn` (`realize_attack`) on a spawn-locked Spell Era turn
    // (Turn 0 or post-reset), leave the turn open so `EndDurations -> CardSettlement`
    // can run before `PickSpell`/`EndPhase` (`B3`).
    let eot_spells = strip_emitted_durs(&spec.spells, &emitted_durs);
    if s.winner == 0 && !board_reset {
        if s.phase == PHASE_ATTACK && !s.spawn_locked {
            actions.push(MinionsMove::EndPhase);
            s.phase = PHASE_SPAWN;
            s.ply += 1;
        } else if s.spells_enabled && stop_at_spawn && s.spawn_locked {
            // Keep `s.side == me, s.phase == PHASE_ATTACK, s.spawn_locked == true`.
        } else {
            if s.spells_enabled && !stop_at_spawn {
                realize_spells(&mut s, &eot_spells, &mut out.spells, actions);
            }
            actions.push(MinionsMove::EndPhase);
            s.apply_in_place(&MinionsMove::EndPhase);
        }
    }

    // ── S: spawns + Spell Era end-of-turn durations & settlement.
    if s.winner == 0 && !board_reset && s.phase == PHASE_SPAWN && !stop_at_spawn {
        fid.declared_spawns = spec
            .spawns
            .iter()
            .filter(|&&c| c != 0 && Unit::from_index(c).is_some())
            .count() as u32;
        // One pass suffices: spawn chaining is illegal, so the set of open cells
        // is fixed for the whole phase and cannot grow as units are placed.
        let open = s.spawn_bb(me);
        for at in 0..NUM_CELLS as u8 {
            let code = spec.spawns[at as usize];
            if code == 0 || !has(open, at) {
                continue;
            }
            let Some(unit) = Unit::from_index(code) else {
                continue;
            };
            if !s.can_spawn_at(unit, at) {
                continue;
            }
            let Some(slot) = unit.reinforcement_slot() else {
                continue;
            };
            if s.reinforcements[me as usize][slot] == 0 {
                if !s.can_buy(me, unit) || s.money[me as usize] < s.buyable_stats(unit).cost {
                    continue;
                }
                let buy = MinionsMove::Buy(unit);
                s.apply_in_place(&buy);
                actions.push(buy);
            }
            let sp = MinionsMove::Spawn { unit, at };
            s.apply_in_place(&sp);
            actions.push(sp);
            out.spawns[at as usize] = code;
            fid.done_spawns += 1;
        }
        if s.spells_enabled && s.winner == 0 {
            realize_spells(&mut s, &eot_spells, &mut out.spells, actions);
        }
        actions.push(MinionsMove::EndPhase);
        s.apply_in_place(&MinionsMove::EndPhase);
    }

    (s, out, fid)
}

/// Realize `SpellTurnSpec` in exact `#1621 M3` + Wave 43 unified topological order:
/// `PickSpell` (if still pending) -> `ManaWell` (if requested & not already active) ->
/// `EndDurations Normalize` -> `(EndTerrainPlace ∪ Blockade)` in unified topological order ->
/// Cat 4a/4b/4c unit durations (including `WingClip`!) -> voluntary `DiscardSpell`s.
fn realize_spells(
    s: &mut MinionsState,
    spec: &SpellTurnSpec,
    out: &mut SpellTurnSpec,
    actions: &mut Vec<MinionsMove>,
) {
    let _ = apply_end_durations_and_settlement(s, spec, Some(out), Some(actions));
}

/// The cyclic moves among the pending declared moves `want` (by origin;
/// units that have not moved stand on their origins) that are legal now.
pub(crate) fn declared_cycles(
    s: &MinionsState,
    want: &[u8; NUM_CELLS],
    me: u8,
) -> Vec<MinionsMove> {
    let mut out = Vec::new();
    // (2026-11-16) a cycle is emitted only on `me`'s turn; and only cells with a pending move start one (found by
    // one SIMD mask, ascending as the loop over every cell was)
    if s.side != me {
        return out;
    }
    let mut done: Bb = 0;
    let pending = !byte_mask(want, NO_CELL, NO_CELL) & FULL;
    for o in cells(pending) {
        if has(done, o) {
            continue;
        }
        // On the stack: this runs for every pending move.
        let mut buf = [0u8; MAX_CYCLE + 1];
        buf[0] = o;
        let mut len = 1;
        let mut x = want[o as usize];
        while x != o && len <= MAX_CYCLE {
            if want[x as usize] == NO_CELL || has(done, x) || buf[..len].contains(&x) {
                break;
            }
            buf[len] = x;
            len += 1;
            x = want[x as usize];
        }
        let cyc = &buf[..len];
        if x == o && cyc.len() >= 2 && s.cycle_ok(cyc) {
            for &c in cyc {
                done |= bit(c);
            }
            out.push(MinionsMove::cycle(cyc));
        }
    }
    out
}

/// One attack pass: execute every declared kill/unsummon that the current
/// position can complete. Returns whether anything fired.
///
/// Assignment is greedy, **most-constrained target first** — a target with only
/// one possible attacker is served before one with five, which is what keeps a
/// shared attacker from being squandered. Exact assignment is bin covering and
/// NP-hard in general, but range is 1 so the bipartite graph has degree ≤ 6 and
/// components are 2–5 units wide; a per-component exact DP is a cheap upgrade if
/// the fidelity metric ever says greedy is leaving kills on the table.
fn attack_pass(
    s: &mut MinionsState,
    spec: &TurnSpec,
    out: &mut TurnSpec,
    actions: &mut Vec<MinionsMove>,
    fid: &mut Fidelity,
    want: &[u8; NUM_CELLS],
    me: u8,
    start_post_reset: bool,
    start_scores: [u8; 2],
) -> bool {
    let mut fired = false;

    // Solve `TARGET_UNSUMMON` and `TARGET_KILL` jointly in one assignment pass
    // (unsummon targets ordered first so classic single-necromancer execution order
    // is preserved, while multiple `*` units and `*` vs persistent-kill competition
    // are solved jointly and soundly).
    let enemies = side_bb(s, 1 - me);
    let (mut tgt_buf, mut nt) = ([0u8; NUM_CELLS], 0usize);
    let (mut kill_buf, mut nk) = ([0u8; NUM_CELLS], 0usize);
    for e in cells(enemies) {
        let want_t = spec.targets[e as usize];
        if want_t == TARGET_STAY || s.is_force_backed(e) {
            continue;
        }
        if want_t == TARGET_UNSUMMON {
            if s.can_enemy_have_unsummon_fate(e) {
                tgt_buf[nt] = e;
                nt += 1;
            }
        } else if want_t == TARGET_KILL {
            kill_buf[nk] = e;
            nk += 1;
        }
    }
    if nk > 0 {
        tgt_buf[nt..nt + nk].copy_from_slice(&kill_buf[..nk]);
        nt += nk;
    }
    let target_cells = &tgt_buf[..nt];
    if target_cells.is_empty() {
        return false;
    }

    // Wave-5 `Absorb` weakest-first stripping pass (flurry `AttackSplit(1)` -> min dmg -> stars)
    // and combat `ImpendingDoom` (`#1620 M6.2`) for declared targets carrying `Absorb` / `SoulCatcher`.
    if s.spells_enabled {
        for &e in target_cells {
            while s.unit_dur_at(e).absorb_count() > 0 {
                // Pick weakest legal ready attacker in range respecting `taunt_allows`.
                let mut best: Option<(u16, u8, Option<u8>)> = None;
                for a in cells(side_bb(s, me)) {
                    let Some((_, u)) = s.piece_at(a) else {
                        continue;
                    };
                    if !s.can_attack_piece(a, u) {
                        continue;
                    }
                    let st = s.effective_stats_at(a);
                    if !has(attack_ring(a, st.range), e) || !s.taunt_allows(a, e) {
                        continue;
                    }
                    let cand = match st.attack {
                        Attack::Damage(0) => continue,
                        Attack::Damage(_) if st.flurry => (0u16, a, Some(1u8)),
                        Attack::Damage(d) => (u16::from(d), a, None),
                        Attack::Unsummon(_) => (300u16, a, None),
                    };
                    if best.is_none_or(|b| cand < b) {
                        best = Some(cand);
                    }
                }
                let Some((_, from, split)) = best else {
                    break;
                };
                let mv = match split {
                    Some(dmg) => MinionsMove::AttackSplit { from, to: e, dmg },
                    None => MinionsMove::Attack { from, to: e },
                };
                if !Minions::is_legal(s, &mv) {
                    break;
                }
                s.apply_in_place(&mv);
                actions.push(mv);
                fired = true;
            }
            // `#1620 M6.2` (`B8`): combat `ImpendingDoom` on damaged `SoulCatcher(1)` `TARGET_KILL`
            // target (respecting `out.spells.combat_dooms < spec.spells.combat_dooms`, hoisting
            // `ManaWell` if `Phi_no < 0 && can_use_well`).
            if spec.targets[e as usize] == TARGET_KILL
                && out.spells.combat_dooms < spec.spells.combat_dooms
                && try_cast_combat_doom(s, me, e, out, actions)
            {
                fired = true;
            }
        }
    }

    let (mut atk_buf, mut na) = ([0u8; NUM_CELLS], 0usize);
    for a in cells(side_bb(s, me)) {
        if s.piece_at(a)
            .is_some_and(|(_, u)| s.can_attack_piece(a, u))
        {
            atk_buf[na] = a;
            na += 1;
        }
    }
    let atk_cells = &atk_buf[..na];

    #[derive(Default)]
    struct AttackPassScratch {
        attackers: Vec<Attacker>,
        atk_stats: Vec<UnitStats>,
        atk_rings: Vec<Bb>,
        targets: Vec<Target>,
        reach_pool: Vec<Vec<(usize, u32)>>,
    }
    thread_local! {
        static ATTACK_PASS_SCRATCH: RefCell<AttackPassScratch> =
            RefCell::new(AttackPassScratch::default());
    }

    let plan: Vec<Option<Vec<usize>>> = ATTACK_PASS_SCRATCH.with(|cell| {
        let mut borrow_guard = cell.try_borrow_mut().ok();
        let mut fallback = AttackPassScratch::default();
        let sc: &mut AttackPassScratch = match borrow_guard.as_deref_mut() {
            Some(s) => s,
            None => &mut fallback,
        };
        sc.attackers.clear();
        sc.atk_stats.clear();
        sc.atk_rings.clear();
        for mut t in sc.targets.drain(..) {
            t.reach.clear();
            sc.reach_pool.push(t.reach);
        }
        let mut any_atk_ring: Bb = 0;
        for &c in atk_cells {
            let (_, u) = s.piece_at(c).expect("attacker alive");
            let st = s.effective_stats_at(c);
            let ring = attack_ring(c, st.range);
            any_atk_ring |= ring;
            sc.attackers.push(Attacker {
                cell: c,
                attacks: s.remaining_attack_capacity(c, u),
            });
            sc.atk_stats.push(st);
            sc.atk_rings.push(ring);
        }
        for &e in target_cells {
            let want_t = spec.targets[e as usize];
            let has_sc = s.spells_enabled && s.unit_dur_at(e).soul_catcher_count() > 0;
            let e_stats = s.effective_stats_at(e);
            let mut reach = sc.reach_pool.pop().unwrap_or_default();
            reach.clear();
            let need = if want_t == TARGET_UNSUMMON && !has_sc && !e_stats.persistent {
                if has(any_atk_ring, e) {
                    for (i, &a) in atk_cells.iter().enumerate() {
                        let st = &sc.atk_stats[i];
                        if matches!(st.attack, Attack::Unsummon(_))
                            && has(sc.atk_rings[i], e)
                            && s.taunt_allows(a, e)
                        {
                            reach.push((i, 1u32));
                        }
                    }
                }
                1
            } else {
                let need_hp = u32::from(e_stats.defense.saturating_sub(s.damage_on(e)));
                if has(any_atk_ring, e) {
                    for (i, &a) in atk_cells.iter().enumerate() {
                        if !has(sc.atk_rings[i], e) || !s.taunt_allows(a, e) {
                            continue;
                        }
                        let st = &sc.atk_stats[i];
                        let d = match st.attack {
                            Attack::Damage(0) => 0u32,
                            Attack::Damage(_) if st.flurry => 1u32,
                            Attack::Unsummon(k) if k > 1 => {
                                if want_t == TARGET_UNSUMMON && !e_stats.persistent {
                                    need_hp
                                } else {
                                    u32::from(e_stats.persistent)
                                }
                            }
                            Attack::Unsummon(_)
                                if want_t == TARGET_UNSUMMON && !e_stats.persistent =>
                            {
                                need_hp
                            }
                            _ => u32::from(kill_damage_against_cells(s, a, e)),
                        };
                        if d > 0 {
                            reach.push((i, d));
                        }
                    }
                }
                need_hp
            };
            // Preference order, honoured by the greedy tier: units with no
            // pending move first, since spending their attack costs nothing.
            reach.sort_unstable_by_key(|&(i, d)| (want[atk_cells[i] as usize] != NO_CELL, Reverse(d), i));
            sc.targets.push(Target {
                cell: e,
                need,
                reach,
            });
        }

        let mut plan = assign_greedy(&sc.targets, &sc.attackers);
        if plan.iter().any(|p| p.is_none()) {
            // Cheap certificate first. Most unrealized declarations are wildly
            // impossible — a kill declared with nothing in range — and the
            // deficiency bound settles those in O(targets x reach) without paying
            // for a search. Counting them separately keeps `solver_calls` an honest
            // measure of how often the expensive path actually runs.
            if assign_hall_violated(&sc.targets, &sc.attackers) {
                fid.certified_infeasible += 1;
            } else {
                fid.solver_calls += 1;
                match assign_solve(&sc.targets, &sc.attackers, SOLVER_BUDGET) {
                    Assignment::Found(full) => {
                        plan = full.into_iter().map(Some).collect();
                        fid.solver_rescued += 1;
                    }
                    // Proven impossible: greedy's partial result stands, and
                    // dropping the rest is correct rather than a fallback.
                    Assignment::Infeasible => fid.certified_infeasible += 1,
                    Assignment::Unknown => fid.unresolved += 1,
                }
            }
        }
        plan
    });

    let opp = 1 - me;
    let mut grouped = [(0u8, 0u8); NUM_CELLS];
    for (ti, slot) in plan.iter().enumerate() {
        let Some(chosen) = slot else { continue };
        let e = target_cells[ti];
        let want_t = spec.targets[e as usize];
        let reinf_before = s.reinforcements[opp as usize];
        let needs_mid_doom = want_t == TARGET_KILL
            && out.spells.combat_dooms < spec.spells.combat_dooms
            && s.unit_dur_at(e).soul_catcher_count() == 1
            && s.unit_dur_at(e).doom_count() == 0;
        // Aggregate per-attacker hit counts on stack, emitting discrete attackers before flurry
        // attackers (or non-lethal chippers before lethal finishers when `needs_mid_doom`).
        let mut ng = 0usize;
        for &ai in chosen {
            let ai_u8 = ai as u8;
            if let Some(entry) = grouped[..ng].iter_mut().find(|(x, _)| *x == ai_u8) {
                entry.1 += 1;
            } else {
                grouped[ng] = (ai_u8, 1);
                ng += 1;
            }
        }
        let rem_hp_init = s
            .effective_stats_at(e)
            .defense
            .saturating_sub(s.damage_on(e));
        // Stable zero-alloc insertion sort on tiny `grouped[..ng]` preserving exact tie order.
        let group_key = |ai: u8| -> (bool, bool) {
            let from = atk_cells[ai as usize];
            let st = s.effective_stats_at(from);
            let is_flurry = st.flurry && matches!(st.attack, Attack::Damage(_));
            if needs_mid_doom && s.damage_on(e) == 0 {
                let non_lethal_chip = if is_flurry {
                    rem_hp_init > 1
                } else {
                    let kd = u16::from(kill_damage_against_cells(s, from, e));
                    kd > 0 && kd < rem_hp_init
                };
                (!non_lethal_chip, is_flurry)
            } else {
                (false, is_flurry)
            }
        };
        for i in 1..ng {
            let item = grouped[i];
            let k = group_key(item.0);
            let mut j = i;
            while j > 0 && group_key(grouped[j - 1].0) > k {
                grouped[j] = grouped[j - 1];
                j -= 1;
            }
            grouped[j] = item;
        }
        for &(ai, count) in &grouped[..ng] {
            if s.piece_at(e).is_none() {
                break;
            }
            let from = atk_cells[ai as usize];
            let Some((_, u)) = s.piece_at(from) else {
                continue;
            };
            let st = s.effective_stats_at(from);
            if st.flurry && matches!(st.attack, Attack::Damage(_)) {
                let mut rem_count = count;
                // `B8`: split `chip(1) -> ImpendingDoom -> finish` when `SoulCatcher(1)` needs Doom!
                if want_t == TARGET_KILL
                    && out.spells.combat_dooms < spec.spells.combat_dooms
                    && s.unit_dur_at(e).soul_catcher_count() == 1
                    && s.unit_dur_at(e).doom_count() == 0
                    && s.damage_on(e) == 0
                {
                    let rem_dmg = s.remaining_attack_capacity(from, u);
                    let rem_hp = s
                        .effective_stats_at(e)
                        .defense
                        .saturating_sub(s.damage_on(e));
                    if rem_dmg > 0 && rem_count > 0 && rem_hp > 1 {
                        let chip_mv = MinionsMove::AttackSplit {
                            from,
                            to: e,
                            dmg: 1,
                        };
                        if Minions::is_legal(s, &chip_mv) {
                            s.apply_in_place(&chip_mv);
                            actions.push(chip_mv);
                            rem_count -= 1;
                            fired = true;
                            if try_cast_combat_doom(s, me, e, out, actions) {
                                fired = true;
                            }
                        }
                    }
                }
                if rem_count == 0 || s.piece_at(e).is_none() {
                    continue;
                }
                let rem_dmg = s.remaining_attack_capacity(from, u);
                if rem_dmg == 0 {
                    continue;
                }
                let rem_hp = s
                    .effective_stats_at(e)
                    .defense
                    .saturating_sub(s.damage_on(e));
                let f = (u16::from(rem_count.min(rem_dmg)).min(rem_hp)) as u8;
                if f == 0 {
                    continue;
                }
                let mv = if u16::from(f) == u16::from(rem_dmg).min(rem_hp) {
                    MinionsMove::Attack { from, to: e }
                } else {
                    MinionsMove::AttackSplit {
                        from,
                        to: e,
                        dmg: f,
                    }
                };
                s.apply_in_place(&mv);
                actions.push(mv);
                fired = true;
                if s.winner != 0
                    || (!start_post_reset && s.post_reset_same_turn)
                    || s.scores != start_scores
                {
                    out.targets[e as usize] = want_t;
                    fid.done_kills += 1;
                    return true;
                }
            } else {
                for _ in 0..count {
                    if s.piece_at(e).is_none() || !s.can_attack_piece(from, u) {
                        break;
                    }
                    let mv = MinionsMove::Attack { from, to: e };
                    s.apply_in_place(&mv);
                    actions.push(mv);
                    fired = true;
                    if s.winner != 0
                        || (!start_post_reset && s.post_reset_same_turn)
                        || s.scores != start_scores
                    {
                        out.targets[e as usize] = want_t;
                        fid.done_kills += 1;
                        return true;
                    }
                    if want_t == TARGET_KILL
                        && out.spells.combat_dooms < spec.spells.combat_dooms
                        && try_cast_combat_doom(s, me, e, out, actions)
                    {
                        fired = true;
                    }
                }
            }
        }
        if s.piece_at(e).is_none() {
            let bounced = s.reinforcements[opp as usize] > reinf_before;
            let actual = if bounced { TARGET_UNSUMMON } else { TARGET_KILL };
            out.targets[e as usize] = actual;
            if actual == want_t {
                fid.done_kills += 1;
            }
            fired = true;
        }
    }
    fired
}

/// Cast combat `ImpendingDoom` on damaged `SoulCatcher(1)` target `e` (hoisting `ManaWell` if
/// `Phi_no < 0 && can_use_well`), recording into `out.spells.combat_dooms` (`#1620 M6.2`, `B8`).
fn try_cast_combat_doom(
    s: &mut MinionsState,
    me: u8,
    e: u8,
    out: &mut TurnSpec,
    actions: &mut Vec<MinionsMove>,
) -> bool {
    if !s.spells_enabled
        || s.piece_at(e).is_none_or(|(sd, _)| sd == me)
        || s.unit_dur_at(e).soul_catcher_count() != 1
        || s.unit_dur_at(e).doom_count() != 0
        || s.damage_on(e) == 0
    {
        return false;
    }
    let doom_mv = MinionsMove::CastSpell {
        spell: SpellId::ImpendingDoom,
        target: e,
    };
    if !Minions::is_legal(s, &doom_mv) {
        if let Some(sp) = s.spells.as_deref() {
            let ev = PhiEval::compute(
                i32::from(sp.mana),
                i32::from(sp.cold.hand_size(me)),
                s.side_has_inf_mana(me),
                sp.cold.hands[me as usize][SpellId::ManaWell.index()],
                1,
                0,
                1 + i32::from(s.effective_stats_at(e).ward),
            );
            if ev.phi_no < 0 && ev.can_use_well {
                let mw = MinionsMove::CastSpell {
                    spell: SpellId::ManaWell,
                    target: NO_CELL,
                };
                if Minions::is_legal(s, &mw) {
                    s.apply_in_place(&mw);
                    actions.push(mw);
                    out.spells.use_mana_well = 1;
                }
            }
        }
    }
    if Minions::is_legal(s, &doom_mv) {
        let ward = s.effective_stats_at(e).ward;
        s.apply_in_place(&doom_mv);
        actions.push(doom_mv);
        out.spells.combat_dooms = out.spells.combat_dooms.saturating_add(1);
        out.spells.combat_doom_ward_mana =
            out.spells.combat_doom_ward_mana.saturating_add(ward);
        return true;
    }
    false
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::map::{idx, NEIGHBORS};
    use playground_core::Outcome;
    use rand::SeedableRng;

    fn offset_of(dx: i8, dy: i8) -> u8 {
        OFFSETS
            .iter()
            .position(|&o| o == (dx, dy))
            .expect("offset exists") as u8
    }

    /// The invariant the whole design rests on: whatever the declaration, every
    /// emitted action is legal in the state it is played from.
    fn assert_all_legal(state: &MinionsState, r: &Realized) {
        let mut s = state.clone();
        for mv in &r.actions {
            assert!(
                Minions::is_legal(&s, mv),
                "illegal action {mv} in\n{}",
                s.render()
            );
            s = Minions::apply(&s, mv);
        }
        assert_eq!(Minions::encode_state(&s), Minions::encode_state(&r.next));
    }

    /// The two necromancers only, and a ring of `n` empty cells (each
    /// adjacent to the next).
    pub(crate) fn bare_with_ring(n: usize) -> (MinionsState, Vec<u8>) {
        let mut s = Minions::initial_state();
        for i in 0..NUM_CELLS {
            if s.piece_at(i as u8)
                .is_some_and(|(_, u)| u != Unit::NECROMANCER)
            {
                s.cells[i] = 0;
            }
        }
        fn grow(s: &MinionsState, n: usize, ring: &mut Vec<u8>) -> bool {
            let last = *ring.last().unwrap();
            if ring.len() == n {
                return crate::map::dist(last, ring[0]) == 1;
            }
            for c in 0..NUM_CELLS as u8 {
                if s.cells[c as usize] == 0 && crate::map::dist(last, c) == 1 && !ring.contains(&c)
                {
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
            if s.cells[c as usize] == 0 && grow(&s, n, &mut ring) {
                return (s, ring);
            }
        }
        panic!("no empty ring of {n}")
    }

    /// A declared ring of moves (each unit to the next one's cell) is played
    /// as one cyclic move, whatever its length.
    #[test]
    fn declared_cycles_realize() {
        let units = [Unit::ZOMBIE, Unit::WARG, Unit::SERPENT, Unit::GHOST];
        for n in [2, 3, 4] {
            let (mut s, ring) = bare_with_ring(n);
            let mut spec = TurnSpec::empty();
            for i in 0..n {
                s.cells[ring[i] as usize] = encode_cell(0, units[i]);
                spec.moves[ring[i] as usize] = offset_index(ring[i], ring[(i + 1) % n]).unwrap();
            }
            let r = realize(&s, &spec);
            assert_all_legal(&s, &r);
            assert_eq!(
                (r.fidelity.declared_moves, r.fidelity.done_moves),
                (n as u32, n as u32)
            );
            assert!(
                r.actions.iter().any(|m| m.cycle_cells().len() == n),
                "{:?}",
                r.actions
            );
            for i in 0..n {
                assert_eq!(r.next.piece_at(ring[(i + 1) % n]), Some((0, units[i])));
            }
        }
    }

    #[test]
    fn offsets_are_the_37_hexes_within_distance_three() {
        assert_eq!(OFFSETS[0], (0, 0));
        let mut seen = std::collections::HashSet::new();
        for &(dx, dy) in &OFFSETS {
            let (dx, dy) = (dx as i32, dy as i32);
            let d = dx.abs().max(dy.abs()).max((dx + dy).abs());
            assert!(d <= 3, "({dx},{dy}) is distance {d}");
            assert!(seen.insert((dx, dy)), "duplicate offset ({dx},{dy})");
        }
        assert_eq!(seen.len(), N_OFFSETS);
    }

    #[test]
    fn move_dest_agrees_with_hex_distance() {
        for c in 0..NUM_CELLS as u8 {
            for &d in &MOVE_DEST[c as usize] {
                if d != NO_CELL {
                    assert!(dist(c, d) <= 3);
                }
            }
            assert_eq!(MOVE_DEST[c as usize][0], c, "offset 0 must be stay");
        }
    }

    #[test]
    fn wild_declarations_always_realize_to_a_legal_turn() {
        // The load-bearing property test: uniform garbage in, legal turn out.
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(20260824);
        let mut s = Minions::initial_state();
        for _ in 0..60 {
            if Minions::outcome(&s).is_terminal() {
                break;
            }
            let spec = TurnSpec::wild(&mut rng);
            let r = realize(&s, &spec);
            assert_all_legal(&s, &r);
            s = r.next;
        }
    }

    #[test]
    fn plausible_declarations_always_realize_to_a_legal_turn() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let mut s = Minions::initial_state();
        let mut turns = 0;
        while !Minions::outcome(&s).is_terminal() {
            let spec = TurnSpec::random_plausible(&s, &mut rng);
            let r = realize(&s, &spec);
            assert_all_legal(&s, &r);
            s = r.next;
            turns += 1;
            assert!(turns < 200, "random-spec self-play failed to terminate");
        }
        assert!(Minions::outcome(&s).is_terminal());
    }

    #[test]
    fn an_empty_declaration_just_passes_the_turn() {
        let s = Minions::initial_state();
        let r = realize(&s, &TurnSpec::empty());
        assert_all_legal(&s, &r);
        assert_eq!(r.next.side, 1, "the turn should have changed hands");
        assert_eq!(r.fidelity.done_moves, 0);
        assert_eq!(r.fidelity.done_kills, 0);
    }

    #[test]
    #[cfg_attr(feature = "board10", ignore = "7x7 positions or fixtures")]
    fn a_declared_move_is_executed() {
        let s = Minions::initial_state();
        let mut spec = TurnSpec::empty();
        // b2 holds an opening zombie; step it NE to b3.
        let from = idx(1, 2);
        spec.moves[from as usize] = offset_of(0, 1);
        let r = realize(&s, &spec);
        assert_all_legal(&s, &r);
        assert_eq!(r.next.piece_at(idx(1, 3)), Some((0, Unit::ZOMBIE)));
        assert_eq!(r.next.cells[from as usize], 0);
        assert_eq!(r.fidelity.done_moves, 1);
        assert_eq!(r.spec.moves[from as usize], offset_of(0, 1));
    }

    #[test]
    fn two_units_combine_to_make_a_declared_kill() {
        // A skeleton does 5, a serpent 3; a ghost has defense 4, so either alone
        // fails on damage or overkills — the pool has to be assembled.
        let mut s = Minions::initial_state();
        let target = idx(5, 5);
        let a = idx(5, 4);
        let b = idx(4, 5);
        s.cells[target as usize] = encode_cell(1, Unit::GHOST); // second player's
        s.cells[a as usize] = encode_cell(0, Unit::SERPENT); // 3 damage
        s.cells[b as usize] = encode_cell(0, Unit::SERPENT); // 3 damage
        let mut spec = TurnSpec::empty();
        spec.targets[target as usize] = TARGET_KILL;

        let r = realize(&s, &spec);
        assert_all_legal(&s, &r);
        assert_eq!(r.next.cells[target as usize], 0, "ghost should be dead");
        assert_eq!(r.fidelity.done_kills, 1);
    }

    #[test]
    fn the_complete_search_rescues_a_kill_greedy_would_miss() {
        // Two ghosts (defense 4). One skeleton (5) reaches both; a serpent (3)
        // and a zombie (1) reach only the second. Sending the skeleton to the
        // second ghost strands the first — greedy's most-constrained rule gets
        // this right, but the escalation must produce both kills regardless.
        let mut s = Minions::initial_state();
        s.cells = [0; NUM_CELLS];
        let g1 = idx(5, 5);
        let g2 = idx(5, 3);
        let skel = idx(5, 4); // adjacent to both
        s.cells[g1 as usize] = encode_cell(1, Unit::GHOST);
        s.cells[g2 as usize] = encode_cell(1, Unit::GHOST);
        s.cells[skel as usize] = encode_cell(0, Unit::SKELETON);
        // Serpent + zombie adjacent to g2 only.
        for (n, u) in NEIGHBORS[g2 as usize]
            .iter()
            .filter(|&&n| n != NO_CELL && n != skel && dist(n, g1) > 1)
            .take(2)
            .zip([Unit::SERPENT, Unit::ZOMBIE])
        {
            s.cells[*n as usize] = encode_cell(0, u);
        }
        let mut spec = TurnSpec::empty();
        spec.targets[g1 as usize] = TARGET_KILL;
        spec.targets[g2 as usize] = TARGET_KILL;

        let r = realize(&s, &spec);
        assert_eq!(r.fidelity.done_kills, 2, "both ghosts should die");
        assert_eq!(r.next.cells[g1 as usize], 0);
        assert_eq!(r.next.cells[g2 as usize], 0);
        assert_eq!(
            r.fidelity.unresolved, 0,
            "never guess when it can be settled"
        );
    }

    #[test]
    fn an_impossible_kill_is_certified_not_guessed() {
        // A ghost (defense 4) with only a serpent (3) in range: genuinely
        // unrealizable, and the realizer should *prove* that rather than fall
        // back blindly.
        let mut s = Minions::initial_state();
        s.cells = [0; NUM_CELLS];
        let ghost = idx(5, 5);
        s.cells[ghost as usize] = encode_cell(1, Unit::GHOST);
        s.cells[idx(5, 4) as usize] = encode_cell(0, Unit::SERPENT);
        let mut spec = TurnSpec::empty();
        spec.targets[ghost as usize] = TARGET_KILL;

        let r = realize(&s, &spec);
        assert_eq!(r.fidelity.done_kills, 0);
        assert_eq!(
            r.fidelity.certified_infeasible, 1,
            "should be proven, not guessed"
        );
        assert_eq!(r.fidelity.unresolved, 0);
    }

    #[test]
    fn an_unkillable_target_is_dropped_and_takes_no_wasted_damage() {
        // One serpent (3) against a ghost (defense 4) cannot finish the job, and
        // chip damage is wasted, so nothing should be spent at all.
        let mut s = Minions::initial_state();
        let target = idx(5, 5);
        let a = idx(5, 4);
        s.cells[target as usize] = encode_cell(1, Unit::GHOST);
        s.cells[a as usize] = encode_cell(0, Unit::SERPENT);
        let mut spec = TurnSpec::empty();
        spec.targets[target as usize] = TARGET_KILL;

        let r = realize(&s, &spec);
        assert_all_legal(&s, &r);
        assert_eq!(
            r.next.piece_at(target),
            Some((1, Unit::GHOST)),
            "still alive"
        );
        assert_eq!(r.fidelity.done_kills, 0);
        assert_eq!(r.fidelity.declared_kills, 1);
        assert!(
            !r.actions
                .iter()
                .any(|m| matches!(m, MinionsMove::Attack { .. } | MinionsMove::AttackSplit { .. })),
            "no attack should be spent on a kill that cannot complete"
        );
    }

    #[test]
    fn a_kill_unblocks_a_move_through_the_dead_unit_hex() {
        // This is the case a staged pipeline gets wrong: f4 is the only 2-step
        // route from f2 to f5-ish, and it is occupied by an enemy. Killing it
        // has to happen before the move can be realized, in the same turn.
        let mut s = Minions::initial_state();
        let blocker = idx(5, 3);
        let killer = idx(5, 2);
        let mover = idx(4, 2);
        s.cells[blocker as usize] = encode_cell(1, Unit::WARG); // defense 1
        s.cells[killer as usize] = encode_cell(0, Unit::SERPENT); // 3 damage, adjacent
        s.cells[mover as usize] = encode_cell(0, Unit::SERPENT); // speed 2

        let mut spec = TurnSpec::empty();
        spec.targets[blocker as usize] = TARGET_KILL;
        spec.moves[mover as usize] = offset_of(1, 1); // e2 -> f3, the freed hex

        let r = realize(&s, &spec);
        assert_all_legal(&s, &r);
        assert_eq!(r.fidelity.done_kills, 1);
        assert_eq!(
            r.next.piece_at(blocker),
            Some((0, Unit::SERPENT)),
            "mover took the hex"
        );
        assert!(
            r.fidelity.iterations >= 2,
            "should have needed a second pass"
        );
    }

    #[test]
    fn a_move_waits_for_a_friend_to_vacate() {
        // B wants A's hex; A is leaving. One extra iteration resolves it.
        let mut s = Minions::initial_state();
        // Pick a clear column: the follower steps into the hex the leader leaves.
        let a = idx(3, 3);
        let b = idx(3, 2);
        s.cells[a as usize] = encode_cell(0, Unit::SERPENT);
        s.cells[b as usize] = encode_cell(0, Unit::SERPENT);
        let mut spec = TurnSpec::empty();
        spec.moves[a as usize] = offset_of(0, 1); // d3 -> d4, vacating
        spec.moves[b as usize] = offset_of(0, 1); // d2 -> d3, into the vacated hex

        let r = realize(&s, &spec);
        assert_all_legal(&s, &r);
        assert_eq!(r.fidelity.done_moves, 2, "both moves should land");
        assert_eq!(r.next.piece_at(a), Some((0, Unit::SERPENT)));
    }

    #[test]
    fn a_lumbering_unit_that_moves_does_not_also_attack() {
        let mut s = Minions::initial_state();
        let z = idx(3, 3);
        let target = idx(3, 5);
        s.cells[z as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[target as usize] = encode_cell(1, Unit::WARG); // defense 1
        let mut spec = TurnSpec::empty();
        spec.moves[z as usize] = offset_of(0, 1); // move adjacent
        spec.targets[target as usize] = TARGET_KILL;

        let r = realize(&s, &spec);
        assert_all_legal(&s, &r);
        assert_eq!(r.fidelity.done_moves, 1);
        assert_eq!(r.fidelity.done_kills, 0, "a zombie cannot move and attack");
    }

    #[test]
    fn a_declared_spawn_buys_and_places() {
        let mut s = Minions::initial_state();
        s = Minions::apply(&s, &MinionsMove::EndPhase); // past the opening turn
        s.money[1] = 10;
        let at = *s
            .spawn_cells(1)
            .first()
            .expect("second player has spawn cells");
        let mut spec = TurnSpec::empty();
        spec.spawns[at as usize] = Unit::SKELETON.0;

        let r = realize(&s, &spec);
        assert_all_legal(&s, &r);
        assert_eq!(r.next.piece_at(at), Some((1, Unit::SKELETON)));
        assert_eq!(r.fidelity.done_spawns, 1);
    }

    #[test]
    fn killing_the_necromancer_ends_the_turn_immediately() {
        let mut s = Minions::initial_state();
        let target = crate::map::NECRO_START[1];
        let mut spec = TurnSpec::empty();
        // Two skeletons (5 each) beat defense 7.
        for (i, &n) in crate::map::NEIGHBORS[target as usize]
            .iter()
            .take(2)
            .enumerate()
        {
            let _ = i;
            s.cells[n as usize] = encode_cell(0, Unit::SKELETON);
        }
        spec.targets[target as usize] = TARGET_KILL;

        let r = realize(&s, &spec);
        assert_all_legal(&s, &r);
        assert_eq!(Minions::outcome(&r.next), Outcome::FirstWins);
        assert!(
            !matches!(r.actions.last(), Some(MinionsMove::EndPhase)),
            "no trailing EndPhase once the game is already won"
        );
    }

    #[test]
    fn spec_bytes_round_trip() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(3);
        let spec = TurnSpec::wild(&mut rng);
        assert_eq!(TurnSpec::from_bytes(&spec.to_bytes()).unwrap(), spec);
        assert!(TurnSpec::from_bytes(&[0u8; 5]).is_err());
    }
}

// ── Turn-level game ───────────────────────────────────────────────────────────

/// Minions viewed as a game whose action is a **whole turn**.
///
/// The [`Game`] impl on [`Minions`] exposes atomic plies, which is what the
/// engine and the UI want. This is the view the learning stack searches over:
/// one action is one [`TurnSpec`], and the ~10^15–10^25 legal turns are never
/// enumerated — hence [`SampledGame`](playground_core::SampledGame)'s deliberate
/// lack of a `legal_moves`.
///
/// Moves carried through the search are *realized* specs, so applying one
/// reproduces exactly the position the search scored.
pub struct MinionsTurns;

impl playground_core::SampledGame for MinionsTurns {
    type State = MinionsState;
    type Move = TurnSpec;

    const PLANES: usize = crate::game::PLANES * NUM_CELLS;

    fn initial_state() -> MinionsState {
        Minions::initial_state()
    }

    fn to_move(state: &MinionsState) -> u8 {
        state.side + 1
    }

    fn apply(state: &MinionsState, spec: &TurnSpec) -> MinionsState {
        realize(state, spec).next
    }

    fn terminal_value(state: &MinionsState) -> Option<f32> {
        use playground_core::Outcome;
        match Minions::outcome(state) {
            Outcome::InProgress => None,
            Outcome::Draw => Some(0.0),
            // Value is for the side to move, and `winner` is absolute.
            Outcome::FirstWins => Some(if state.side == 0 { 1.0 } else { -1.0 }),
            Outcome::SecondWins => Some(if state.side == 1 { 1.0 } else { -1.0 }),
        }
    }

    fn encode_planes(state: &MinionsState, out: &mut [f32]) {
        for (o, b) in out.iter_mut().zip(Minions::to_features(state)) {
            *o = b as f32;
        }
    }

    fn state_key(state: &MinionsState) -> u128 {
        state.key()
    }

    /// The KR-PUCT kernel's metric over whole-turn declarations — see
    /// [`distance`]. Only consulted when `SampledParams::kernel_sigma > 0`.
    fn move_distance(state: &MinionsState, a: &TurnSpec, b: &TurnSpec) -> f32 {
        distance(state, a, b)
    }
}

#[cfg(test)]
mod turn_game_tests {
    use super::*;
    use playground_core::{SampledGame, SampledModel, SampledParams};
    use rand::SeedableRng;

    /// `realize` commutes with the seat rotation, for both movers, and the
    /// realized spec reproduces its own position. The sampler realizes in the
    /// canonical frame and the search applies the rotated realized spec in the
    /// real one, so both have to hold exactly for the two to see one position.
    /// Before `realize` pinned the frame, 2.1% of side-1 candidates disagreed.
    #[test]
    fn realize_commutes_with_the_seat_rotation() {
        use playground_core::SampledGame;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(21);
        let key = MinionsTurns::state_key;
        let mut checked = [0usize; 2];
        let mut unfixed = 0usize;
        for _ in 0..60 {
            let mut st = crate::game::Minions::initial_state();
            for _ in 0..40 {
                if crate::game::Minions::outcome(&st).is_terminal() {
                    break;
                }
                let rot = st.rotated();
                for _ in 0..8 {
                    let spec = TurnSpec::random_playout(&st, &mut rng);
                    let r = realize(&st, &spec);
                    let q = realize(&rot, &spec.rotated());
                    assert_eq!(key(&q.next), key(&r.next.rotated()), "side {}", st.side);
                    assert_eq!(q.spec, r.spec.rotated());
                    let back: Vec<_> = q.actions.iter().map(|a| a.rotated()).collect();
                    assert_eq!(back, r.actions);
                    // The actions are the turn: legal in sequence, ending at `next`.
                    let mut s = st.clone();
                    for a in &r.actions {
                        assert!(crate::game::Minions::is_legal(&s, a), "illegal {a}");
                        s = crate::game::Minions::apply(&s, a);
                    }
                    assert_eq!(key(&s), key(&r.next));
                    unfixed += (key(&realize(&st, &r.spec).next) != key(&r.next)) as usize;
                    checked[st.side as usize] += 1;
                }
                let spec = TurnSpec::random_playout(&st, &mut rng);
                st = realize(&st, &spec).next;
            }
        }
        assert!(checked[0] > 1000 && checked[1] > 1000, "{checked:?}");
        assert_eq!(
            unfixed, 0,
            "realized specs that do not reproduce their position"
        );
    }

    /// Proposes plausible random declarations — the stand-in for the diffusion
    /// sampler, and enough to exercise the search end to end.
    struct RandomSampler(std::sync::Mutex<rand_chacha::ChaCha8Rng>);
    impl SampledModel<MinionsTurns> for RandomSampler {
        fn expand(
            &self,
            state: &MinionsState,
            k: usize,
        ) -> anyhow::Result<playground_core::sampled_mcts::Expansion<MinionsTurns>> {
            let mut rng = self.0.lock().unwrap();
            let cands = (0..k)
                .map(|_| {
                    let spec = TurnSpec::random_plausible(state, &mut *rng);
                    (realize(state, &spec).spec, 1.0, false)
                })
                .collect();
            Ok((0.0, cands))
        }
    }

    /// CPU cost of a whole search, with the random sampler standing in for
    /// the nets: selection, backup, dedupe and realize, and no GPU. Large
    /// candidate sets like production roots (~160-300 children).
    #[test]
    #[ignore = "timing measurement; run with --ignored --nocapture"]
    fn search_cpu_cost() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(3);
        let mut positions = Vec::new();
        let mut s = Minions::initial_state();
        for _ in 0..16 {
            if Minions::outcome(&s).is_terminal() {
                break;
            }
            positions.push(s.clone());
            s = realize(&s, &TurnSpec::random_playout(&s, &mut rng)).next;
        }
        let params = SampledParams {
            simulations: 800,
            k_candidates: 96,
            seed: 7,
            ..Default::default()
        };
        let run = || {
            let model = RandomSampler(std::sync::Mutex::new(
                rand_chacha::ChaCha8Rng::seed_from_u64(5),
            ));
            let t0 = std::time::Instant::now();
            for (i, p) in positions.iter().enumerate() {
                let r = playground_core::sampled_mcts::search::<MinionsTurns, _>(
                    &model,
                    p.clone(),
                    &params,
                    i as u32,
                )
                .unwrap();
                std::hint::black_box(r.chosen);
            }
            t0.elapsed().as_secs_f64() * 1e3 / positions.len() as f64
        };
        run();
        let mut t: Vec<f64> = (0..5).map(|_| run()).collect();
        t.sort_by(f64::total_cmp);
        println!(
            "search_cpu_cost: median {:.2} ms/search over {} positions",
            t[2],
            positions.len()
        );
    }

    #[test]
    fn realizing_a_realized_spec_reproduces_the_position() {
        // The search stores realized specs and re-applies them, so this has to
        // hold or the tree would score one position and play another.
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(11);
        let mut s = Minions::initial_state();
        for _ in 0..25 {
            if Minions::outcome(&s).is_terminal() {
                break;
            }
            let declared = TurnSpec::random_plausible(&s, &mut rng);
            let once = realize(&s, &declared);
            let twice = realize(&s, &once.spec);
            assert_eq!(
                Minions::encode_state(&once.next),
                Minions::encode_state(&twice.next),
                "replaying a realized spec must reproduce the position"
            );
            s = once.next;
        }
    }

    #[test]
    fn terminal_value_is_from_the_side_to_move() {
        let mut s = Minions::initial_state();
        s.winner = 1; // first player has won
        s.side = 0;
        assert_eq!(MinionsTurns::terminal_value(&s), Some(1.0));
        s.side = 1;
        assert_eq!(MinionsTurns::terminal_value(&s), Some(-1.0));
        s.winner = 3;
        assert_eq!(MinionsTurns::terminal_value(&s), Some(0.0));
        s.winner = 0;
        assert_eq!(MinionsTurns::terminal_value(&s), None);
    }

    /// The search backs a child's value up negating **only across a real change
    /// of side** (`sampled_mcts::backup`). An unconditional negation assumes
    /// strict alternation, which does not hold here.
    ///
    /// It does not always alternate here: `end_turn` flips the side, but a
    /// necromancer kill sets `winner` mid-turn and `realize` stops before
    /// `EndPhase`, so the winner is still "to move" in the terminal state.
    /// Graveyard wins and adjudication both happen *inside* `end_turn` and do
    /// flip. This test pins the invariant the backup relies on.
    #[test]
    fn terminal_child_value_is_negative_for_the_side_that_just_moved() {
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(20260831);
        let mut checked = 0;
        let mut violations = Vec::new();
        for game in 0..400u64 {
            let mut st = MinionsState::default();
            let mut guard = 0;
            while !Minions::outcome(&st).is_terminal() && guard < 60 {
                guard += 1;
                let mover = st.side;
                let spec = TurnSpec::random_playout(&st, &mut rng);
                let next = realize(&st, &spec).next;
                if Minions::encode_state(&next) == Minions::encode_state(&st) {
                    st = realize(&st, &TurnSpec::empty()).next;
                    continue;
                }
                if Minions::outcome(&next).is_terminal() {
                    let v = MinionsTurns::terminal_value(&next).expect("terminal has a value");
                    // Who actually won, absolutely.
                    let winner_side = match Minions::outcome(&next) {
                        playground_core::Outcome::FirstWins => Some(0u8),
                        playground_core::Outcome::SecondWins => Some(1u8),
                        _ => None,
                    };
                    if let Some(w) = winner_side {
                        checked += 1;
                        // The backup negates only across a real change of side
                        // (see `sampled_mcts::backup`). Apply the same rule here
                        // and the mover must receive +1 exactly when it won.
                        let flipped = next.side != mover;
                        let mover_gets = if flipped { -v } else { v };
                        let expected = if w == mover { 1.0 } else { -1.0 };
                        if (mover_gets - expected).abs() > 1e-6 {
                            violations.push((game, next.side, mover, w, v));
                        }
                    }
                }
                st = next;
            }
        }
        eprintln!(
            "checked {checked} terminal transitions, {} violations",
            violations.len()
        );
        for (g, cs, mv, w, v) in violations.iter().take(5) {
            eprintln!("  game {g}: child.side={cs} mover={mv} winner={w} terminal_value={v}");
        }
        assert!(checked > 0, "fixture produced no terminal transitions");
        assert!(
            violations.is_empty(),
            "{} of {checked} terminal transitions back up with the wrong sign",
            violations.len()
        );
    }

    #[test]
    fn state_key_separates_positions_and_matches_equal_ones() {
        let a = Minions::initial_state();
        let b = Minions::apply(&a, &MinionsMove::EndPhase);
        assert_ne!(MinionsTurns::state_key(&a), MinionsTurns::state_key(&b));
        assert_eq!(
            MinionsTurns::state_key(&a),
            MinionsTurns::state_key(&a.clone())
        );
    }

    #[test]
    fn planes_width_matches_the_feature_encoding() {
        let s = Minions::initial_state();
        let mut buf = vec![0f32; MinionsTurns::PLANES];
        MinionsTurns::encode_planes(&s, &mut buf);
        assert_eq!(buf.len(), Minions::to_features(&s).len());
        assert!(
            buf.iter().any(|&v| v != 0.0),
            "features should not be empty"
        );
    }

    #[test]
    fn a_search_over_sampled_turns_plays_a_legal_game() {
        // End to end: sampled search drives a whole game, and every turn it
        // plays is legal in the position it was played from.
        let model = RandomSampler(std::sync::Mutex::new(
            rand_chacha::ChaCha8Rng::seed_from_u64(5),
        ));
        let params = SampledParams {
            simulations: 24,
            k_candidates: 6,
            temp_moves: 2,
            seed: 5,
            ..Default::default()
        };
        let mut s = Minions::initial_state();
        let mut turns = 0u32;
        while !Minions::outcome(&s).is_terminal() {
            let r = playground_core::sampled_mcts::search::<MinionsTurns, _>(
                &model,
                s.clone(),
                &params,
                turns,
            )
            .unwrap();
            assert!(
                !r.candidates.is_empty(),
                "sampler should always propose something"
            );
            let spec = &r.candidates[r.chosen].0;

            let realized = realize(&s, spec);
            let mut check = s.clone();
            for mv in &realized.actions {
                assert!(
                    Minions::is_legal(&check, mv),
                    "search played an illegal action {mv}"
                );
                check = Minions::apply(&check, mv);
            }
            s = MinionsTurns::apply(&s, spec);
            turns += 1;
            assert!(turns < 100, "turn-level game should end inside the cap");
        }
        assert!(Minions::outcome(&s).is_terminal());
    }
}

#[cfg(test)]
mod coverage_tests {
    //! Does every legal turn have a preimage? These pin the answer.
    use super::*;
    use crate::map::{idx, NEIGHBORS};

    /// **Counterexample to completeness.** The necromancer's `Unsummon` deals 1
    /// damage to a *persistent* target, so it can land the finishing blow — a
    /// ghost (defense 4) dies to a serpent's 3 plus the necromancer's 1. That is
    /// a legal turn, so the resulting position must have a preimage.
    #[test]
    fn necromancer_can_finish_a_persistent_target() {
        let mut s = Minions::initial_state();
        let ghost = idx(5, 5);
        let necro = idx(5, 4);
        let serpent = idx(4, 5);
        // Clear the default setup so only these three matter.
        s.cells = [0; NUM_CELLS];
        s.cells[ghost as usize] = encode_cell(1, Unit::GHOST); // enemy, def 4, persistent
        s.cells[necro as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[serpent as usize] = encode_cell(0, Unit::SERPENT); // 3 damage
        assert_eq!(dist(necro, ghost), 1);
        assert_eq!(dist(serpent, ghost), 1);

        // The turn is legal when played by hand: 3 + 1 >= 4.
        let by_hand = Minions::apply(
            &s,
            &MinionsMove::Attack {
                from: serpent,
                to: ghost,
            },
        );
        let by_hand = Minions::apply(
            &by_hand,
            &MinionsMove::Attack {
                from: necro,
                to: ghost,
            },
        );
        assert_eq!(
            by_hand.cells[ghost as usize], 0,
            "the rules allow this kill"
        );

        let mut spec = TurnSpec::empty();
        spec.targets[ghost as usize] = TARGET_KILL;
        let r = realize(&s, &spec);
        assert_eq!(
            r.next.cells[ghost as usize], 0,
            "declaring the kill must reach the same position the rules allow"
        );
    }

    /// Spawn chaining is **illegal**: a unit spawned this turn is not a spawn
    /// source until next turn. So the open set is fixed for the whole phase, and
    /// a single ascending pass loses nothing.
    #[test]
    fn a_spawn_does_not_open_further_spawn_cells() {
        // `realize` always starts at the beginning of a turn and closes the
        // attack phase itself, so hand it a turn boundary — not a state already
        // sitting in the spawn phase.
        let mut s = Minions::initial_state();
        s = Minions::apply(&s, &MinionsMove::EndPhase); // opening turn has no spawn phase
        assert_eq!((s.side, s.phase), (1, crate::game::PHASE_ATTACK));
        s.money[1] = 20;

        // Find a spawn cell whose own neighbour is lower-indexed and not yet a
        // spawn cell — spawning on the first opens the second.
        let cells = s.spawn_cells(1);
        let mut found = None;
        for &c in &cells {
            for &n in &NEIGHBORS[c as usize] {
                if n != NO_CELL && n < c && s.cells[n as usize] == 0 && !cells.contains(&n) {
                    found = Some((c, n));
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }
        let (high, low) = found.expect("setup should offer a would-be chained spawn");

        let mut spec = TurnSpec::empty();
        spec.spawns[high as usize] = Unit::ZOMBIE.0;
        spec.spawns[low as usize] = Unit::ZOMBIE.0;
        let r = realize(&s, &spec);
        assert_eq!(r.next.piece_at(high), Some((1, Unit::ZOMBIE)));
        assert_eq!(
            r.next.piece_at(low),
            None,
            "{low} is only adjacent to the unit just spawned on {high}; chaining is illegal"
        );
        // And the rules agree: the freshly spawned unit is not a spawn source.
        let mid = Minions::apply(&s, &MinionsMove::EndPhase);
        let mid = Minions::apply(&mid, &MinionsMove::Buy(Unit::ZOMBIE));
        let mid = Minions::apply(
            &mid,
            &MinionsMove::Spawn {
                unit: Unit::ZOMBIE,
                at: high,
            },
        );
        assert!(!mid.spawn_cells(1).contains(&low));
    }
}

#[cfg(test)]
mod playout_tests {
    use super::*;
    use rand::SeedableRng;

    /// How often does forced exploration actually propose *buying*?
    ///
    /// Printed, not asserted: it answers whether the injected candidates cover
    /// the economic decision at all, which no aggregate over stored candidates
    /// can (those are already filtered to the visited top-K).
    #[test]
    fn playout_spawn_rate() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(11);
        for depth in [4usize, 12, 24] {
            let (mut with_spawn, mut total, mut spawns) = (0u32, 0u32, 0u32);
            for g in 0..40u64 {
                let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(g);
                let mut s = Minions::initial_state();
                for _ in 0..depth {
                    let spec = TurnSpec::random_plausible(&s, &mut r);
                    s = realize(&s, &spec).next;
                    if Minions::outcome(&s).is_terminal() {
                        break;
                    }
                }
                if Minions::outcome(&s).is_terminal() {
                    continue;
                }
                for _ in 0..8 {
                    let spec = TurnSpec::random_playout(&s, &mut rng);
                    let n = spec.spawns.iter().filter(|&&x| x != 0).count();
                    total += 1;
                    if n > 0 {
                        with_spawn += 1;
                        spawns += n as u32;
                    }
                }
            }
            eprintln!(
                "depth {depth:2}: {:.1}% of playouts spawn ({} of {}), {:.2} spawns each",
                100.0 * with_spawn as f64 / total.max(1) as f64,
                with_spawn,
                total,
                spawns as f64 / with_spawn.max(1) as f64
            );
        }
    }

    /// Cost comparison, printed not asserted — this is a hot-path generator and
    /// the number informs whether the coverage is worth its price.
    #[test]
    fn playout_generation_cost() {
        use std::time::Instant;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(3);
        let mut states = Vec::new();
        for g in 0..8u64 {
            let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(g);
            let mut s = Minions::initial_state();
            for _ in 0..12 {
                let spec = TurnSpec::random_plausible(&s, &mut r);
                s = realize(&s, &spec).next;
                if Minions::outcome(&s).is_terminal() {
                    break;
                }
            }
            states.push(s);
        }
        // Late-game states too: unit count drives both `legal_moves` size and
        // playout length, so an opening-position measurement understates it.
        let mut late = Vec::new();
        for g in 100..108u64 {
            let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(g);
            let mut s = Minions::initial_state();
            for _ in 0..30 {
                let spec = TurnSpec::random_plausible(&s, &mut r);
                s = realize(&s, &spec).next;
                if Minions::outcome(&s).is_terminal() {
                    break;
                }
            }
            if !Minions::outcome(&s).is_terminal() {
                late.push(s);
            }
        }
        let n = 2000;
        let t = Instant::now();
        for i in 0..n {
            std::hint::black_box(TurnSpec::random_plausible(
                &states[i % states.len()],
                &mut rng,
            ));
        }
        let plaus = t.elapsed().as_nanos() as f64 / n as f64;
        let t = Instant::now();
        for i in 0..n {
            std::hint::black_box(TurnSpec::random_playout(
                &states[i % states.len()],
                &mut rng,
            ));
        }
        let play = t.elapsed().as_nanos() as f64 / n as f64;
        eprintln!("mid-game:  random_plausible {plaus:.0} ns   random_playout {play:.0} ns   ratio {:.1}x",
                  play / plaus);
        if !late.is_empty() {
            let t = Instant::now();
            for i in 0..n {
                std::hint::black_box(TurnSpec::random_playout(&late[i % late.len()], &mut rng));
            }
            let lp = t.elapsed().as_nanos() as f64 / n as f64;
            let t = Instant::now();
            for i in 0..n {
                std::hint::black_box(TurnSpec::random_plausible(&late[i % late.len()], &mut rng));
            }
            let lpl = t.elapsed().as_nanos() as f64 / n as f64;
            eprintln!("late-game: random_plausible {lpl:.0} ns   random_playout {lp:.0} ns   ratio {:.1}x",
                      lp / lpl);
        }
    }

    /// The point of [`TurnSpec::random_playout`]: a declaration built by playing
    /// the turn is achievable, so the realizer keeps it.
    ///
    /// `random_plausible` declares kill/unsummon per enemy at random and the soak
    /// measures only ~3.8% of those surviving realization, which left injected
    /// candidates effectively move-only and combat uncovered. Playouts measure
    /// ~99.6%. This pins the gap so a regression cannot quietly reopen it.
    #[test]
    fn playout_declarations_survive_realization() {
        let (mut declared, mut done) = (0u64, 0u64);
        let (mut kills_declared, mut kills_done) = (0u64, 0u64);
        // Play whole games rather than sampling early positions: the armies only
        // make contact past the opening, and kills average ~0.14 a turn, so a
        // handful of turn-6 states legitimately sees none.
        for g in 0..12u64 {
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(g);
            let mut s = Minions::initial_state();
            while !Minions::outcome(&s).is_terminal() {
                let spec = TurnSpec::random_playout(&s, &mut rng);
                let r = realize(&s, &spec);
                let f = r.fidelity;
                declared += f.declared_moves as u64;
                done += f.done_moves as u64;
                kills_declared += f.declared_kills as u64;
                kills_done += f.done_kills as u64;
                s = r.next;
            }
        }
        assert!(declared > 0, "playouts must declare moves");
        let mv = done as f64 / declared as f64;
        assert!(
            mv > 0.95,
            "move fidelity {mv:.3} — playouts should be achievable"
        );
        // Combat is the whole reason this generator exists; if no kill was ever
        // declared across 40 games the test is not measuring what it claims.
        assert!(kills_declared > 0, "playouts must sometimes kill");
        let kl = kills_done as f64 / kills_declared as f64;
        assert!(
            kl > 0.9,
            "kill fidelity {kl:.3} — far below the ~0.996 measured"
        );
    }
}

/// Timing harness for the forced-exploration playout path (4-7% of self-play).
#[cfg(test)]
mod playout_bench {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn position(plies: usize) -> MinionsState {
        let mut st = MinionsState::default();
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        for _ in 0..plies {
            if Minions::outcome(&st).is_terminal() {
                break;
            }
            let spec = TurnSpec::random_playout(&st, &mut rng);
            st = realize(&st, &spec).next;
        }
        st
    }

    #[test]
    #[ignore = "timing measurement; run with --ignored --nocapture"]
    fn realize_cost() {
        for plies in [6usize, 12] {
            let st = position(plies);
            let mut rng = ChaCha8Rng::seed_from_u64(9);
            // Realistic specs: what the sampler actually feeds `realize`.
            let specs: Vec<TurnSpec> = (0..200)
                .map(|_| TurnSpec::random_playout(&st, &mut rng))
                .collect();
            let reps = 2000;
            let t0 = std::time::Instant::now();
            for r in 0..reps {
                std::hint::black_box(realize(&st, &specs[r % specs.len()]).actions.len());
            }
            let realize_us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;

            // Cost of the state clone that every applied action pays.
            let t1 = std::time::Instant::now();
            for _ in 0..reps * 20 {
                std::hint::black_box(st.clone());
            }
            let clone_ns = t1.elapsed().as_secs_f64() * 1e9 / (reps * 20) as f64;

            let t2 = std::time::Instant::now();
            for _ in 0..reps {
                std::hint::black_box(st.spawn_cells(st.side).len());
            }
            let spawn_ns = t2.elapsed().as_secs_f64() * 1e9 / reps as f64;

            println!(
                "plies {plies:2}: realize {realize_us:6.2} us   state clone {clone_ns:5.1} ns                    spawn_cells {spawn_ns:6.1} ns"
            );
        }
    }

    #[test]
    #[ignore = "timing measurement; run with --ignored --nocapture"]
    fn playout_cost_breakdown() {
        for plies in [6usize, 12, 18] {
            let st = position(plies);
            let mut rng = ChaCha8Rng::seed_from_u64(5);
            let reps = 2000;

            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                std::hint::black_box(TurnSpec::random_playout(&st, &mut rng));
            }
            let playout_us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;

            // How much of that is the per-action `legal_moves` enumeration?
            let t1 = std::time::Instant::now();
            let mut n = 0usize;
            for _ in 0..reps {
                n += Minions::legal_moves(&st).len();
            }
            let legal_us = t1.elapsed().as_secs_f64() * 1e6 / reps as f64;

            // And how much of *that* is the two inner target enumerations?
            let t2 = std::time::Instant::now();
            let mut m = 0usize;
            for _ in 0..reps {
                for i in 0..crate::map::NUM_CELLS as u8 {
                    let Some((s, _)) = st.piece_at(i) else {
                        continue;
                    };
                    if s != st.side {
                        continue;
                    }
                    m += st.move_targets(i).len() + st.attack_targets(i).len();
                }
            }
            let targets_us = t2.elapsed().as_secs_f64() * 1e6 / reps as f64;

            println!(
                "plies {plies:2}: playout {playout_us:6.1} us   one legal_moves {legal_us:5.2} us \
                 ({} moves)   its targets {targets_us:5.2} us   [{} {}]",
                n / reps,
                m / reps,
                if legal_us > 0.0 {
                    format!(
                        "{:.0}% of legal_moves is targets",
                        targets_us / legal_us * 100.0
                    )
                } else {
                    String::new()
                },
            );
        }
    }
}

#[cfg(test)]
mod canonical_tests {
    use super::*;
    use crate::game::{Minions, MinionsState};
    use playground_core::Game;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    /// Are the per-piece turn-state planes and the phase plane always constant
    /// at the positions the net actually sees?
    ///
    /// The net only ever evaluates *turn boundaries* — `MinionsTurns::apply` is
    /// a whole realized turn — and `end_turn` zeroes every `pstate`. If that
    /// holds, planes 12-15 (damage/moved/attacked/exhausted) and 17 (spawn
    /// phase) carry no information and can go.
    #[test]
    fn turn_boundary_states_have_no_piece_state() {
        let mut rng = ChaCha8Rng::seed_from_u64(21);
        let mut checked = 0;
        for game in 0..12u64 {
            let mut st = MinionsState::default();
            let mut rng2 = ChaCha8Rng::seed_from_u64(100 + game);
            while !Minions::outcome(&st).is_terminal() {
                assert!(
                    st.pstate.iter().all(|&p| p == 0),
                    "pstate not clear at a turn boundary: {:?}",
                    st.pstate
                        .iter()
                        .enumerate()
                        .filter(|(_, &p)| p != 0)
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    st.phase,
                    crate::game::PHASE_ATTACK,
                    "a turn boundary was not in the attack phase"
                );
                checked += 1;
                let spec = TurnSpec::random_playout(&st, &mut rng2);
                st = realize(&st, &spec).next;
            }
            let _ = &mut rng;
        }
        println!("checked {checked} turn-boundary states: pstate all zero, phase always ATTACK");
    }

    /// The energy encoding must be exactly the diffusion one minus plane 2.
    ///
    /// Splitting them created a second Rust/Python surface that can drift; the
    /// validation bundle only covers `write_planes`. Python derives its version
    /// by slicing (`energy_planes` slices `decl_planes`), so pinning the Rust
    /// side to the same relation is what keeps the two languages together.
    #[test]
    fn energy_planes_are_decl_planes_without_the_commit_flag() {
        let mut rng = ChaCha8Rng::seed_from_u64(31);
        let mut st = MinionsState::default();
        for _ in 0..8 {
            if Minions::outcome(&st).is_terminal() {
                break;
            }
            let spec = TurnSpec::random_playout(&st, &mut rng);
            let live = LiveMask::of(&st);
            let p = Partial::fully_committed(&spec, &live);

            let mut full = vec![0f32; DECL_PLANES * NUM_CELLS];
            p.write_planes(&mut full);
            let mut lean = vec![0f32; ENERGY_PLANES * NUM_CELLS];
            p.write_energy_planes(&mut lean);

            // Planes 0,1 carry over; plane 2 is dropped; 3.. shift down one.
            let mut want = Vec::with_capacity(ENERGY_PLANES * NUM_CELLS);
            want.extend_from_slice(&full[..2 * NUM_CELLS]);
            want.extend_from_slice(&full[3 * NUM_CELLS..]);
            assert_eq!(lean, want, "energy encoding is not decl-minus-plane-2");

            st = realize(&st, &spec).next;
        }
    }

    #[test]
    fn offsets_are_closed_under_negation() {
        for (i, &(dx, dy)) in OFFSETS.iter().enumerate() {
            let j = NEG_OFFSET[i] as usize;
            assert_eq!(
                (OFFSETS[j].0, OFFSETS[j].1),
                (-dx, -dy),
                "offset {i} = ({dx},{dy}) has no negation"
            );
            assert_eq!(
                NEG_OFFSET[j] as usize, i,
                "negation is not self-inverse at {i}"
            );
        }
    }

    #[test]
    /// The kernel's metric must behave like one: zero on the diagonal, symmetric,
    /// and bounded by the sum of its weights.
    #[test]
    fn distance_is_zero_symmetric_and_bounded() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let mut st = MinionsState::default();
        for _ in 0..8 {
            if Minions::outcome(&st).is_terminal() {
                break;
            }
            let a = realize(&st, &TurnSpec::random_playout(&st, &mut rng)).spec;
            let b = realize(&st, &TurnSpec::random_playout(&st, &mut rng)).spec;
            assert_eq!(
                distance(&st, &a, &a),
                0.0,
                "a turn is at distance 0 from itself"
            );
            let ab = distance(&st, &a, &b);
            assert!(
                (ab - distance(&st, &b, &a)).abs() < 1e-6,
                "distance must be symmetric"
            );
            assert!(
                (0.0..=W_MOVE + W_TARGET + W_SPAWN + 1e-6).contains(&ab),
                "distance {ab} out of range"
            );
            st = realize(&st, &a).next;
        }
    }

    /// The 180-degree automorphism is how both seats share one net, so the
    /// kernel must not see a different geometry after canonicalisation. If it
    /// did, two candidates would be "near" for yellow and "far" for blue and the
    /// search would disagree with itself between seats.
    #[test]
    fn distance_is_invariant_under_the_board_rotation() {
        let mut rng = ChaCha8Rng::seed_from_u64(12);
        let mut st = MinionsState::default();
        for _ in 0..8 {
            if Minions::outcome(&st).is_terminal() {
                break;
            }
            let a = realize(&st, &TurnSpec::random_playout(&st, &mut rng)).spec;
            let b = realize(&st, &TurnSpec::random_playout(&st, &mut rng)).spec;
            let plain = distance(&st, &a, &b);
            let rotated = distance(&st.rotated(), &a.rotated(), &b.rotated());
            assert!(
                (plain - rotated).abs() < 1e-5,
                "distance changed under rotation: {plain} vs {rotated}"
            );
            st = realize(&st, &a).next;
        }
    }

    /// `sigma <= 0` must reproduce a hard delta exactly, because that is the
    /// identity value that keeps the current flat PUCT search available as a
    /// mode rather than being replaced by the kernel one.
    #[test]
    fn zero_bandwidth_kernel_is_a_delta() {
        let mut rng = ChaCha8Rng::seed_from_u64(13);
        let st = MinionsState::default();
        let a = realize(&st, &TurnSpec::random_playout(&st, &mut rng)).spec;
        let b = realize(&st, &TurnSpec::random_playout(&st, &mut rng)).spec;
        assert_ne!(a, b, "the fixture needs two distinct turns");
        assert_eq!(kernel(&st, &a, &a, 0.0), 1.0);
        assert_eq!(kernel(&st, &a, &b, 0.0), 0.0);
        // And a positive bandwidth must actually share something between them.
        assert!(
            kernel(&st, &a, &b, 1.0) > 0.0,
            "a wide kernel must not be a delta"
        );
    }

    fn canonical_round_trips() {
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let mut st = MinionsState::default();
        for _ in 0..9 {
            if Minions::outcome(&st).is_terminal() {
                break;
            }
            // Both seats, so the side==1 branch is exercised.
            assert_eq!(st.rotated().rotated(), st, "rotation must be self-inverse");
            assert_eq!(
                st.canonical().canonical(),
                st.canonical(),
                "canonicalisation must be idempotent"
            );
            assert_eq!(
                st.canonical().side,
                0,
                "the mover is side 0 in the canonical frame"
            );
            let spec = TurnSpec::random_playout(&st, &mut rng);
            assert_eq!(
                spec.rotated().rotated(),
                spec,
                "rotation must be self-inverse"
            );
            st = realize(&st, &spec).next;
        }
    }

    /// The load-bearing claim: planning in the canonical frame and rotating the
    /// answer back is the same as planning on the real board.
    ///
    /// If this fails the net is being trained on one board and played on another.
    #[test]
    fn planning_canonically_matches_planning_directly() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let mut st = MinionsState::default();
        for step in 0..10 {
            if Minions::outcome(&st).is_terminal() {
                break;
            }
            let spec = TurnSpec::random_playout(&st, &mut rng);
            let direct = realize(&st, &spec);

            // The same declaration, made in the mover's canonical view.
            let canon = st.canonical();
            let canon_spec = if st.side == 1 { spec.rotated() } else { spec };
            let via = realize(&canon, &canon_spec);

            assert_eq!(
                direct.actions.len(),
                via.actions.len(),
                "step {step}: canonical realization played a different number of actions"
            );
            // The resulting positions must agree once mapped into a common frame.
            assert_eq!(
                Minions::encode_state(&direct.next.canonical()),
                Minions::encode_state(&via.next.canonical()),
                "step {step}: canonical and direct planning diverged"
            );
            st = direct.next;
        }
    }
}

#[cfg(test)]
mod arb_turn_tests {
    use playground_core::Game;

    use super::{
        offset_index, realize, realize_attack, Realized, TurnSpec, MOVE_EXILE, NO_NECRO_PICK,
        TARGET_KILL, TARGET_UNSUMMON, TURN_SPEC_BYTES, TURN_SPEC_FULL_BYTES,
    };
    use crate::bitboard::bit;
    use crate::game::{encode_cell, Minions, MinionsMove, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, NEIGHBORS, NO_CELL, NUM_CELLS};
    use crate::spells::{DurCast, OfferPool, SpellId, WAVE1_SPELL_MASK};
    use crate::units::{
        Attack,
        asym4_kw_vs_rg_roster, NecroSpec, Unit, UnitDef, UnitTable, CAT_SORCERER, CAT_WIGHT,
        CLASSIC_GHOST, CLASSIC_SERPENT, CLASSIC_SKELETON, CLASSIC_WARG, MAX_ROSTER_SLOTS,
        NECRO_ARCANE, NECRO_BASIC, NECRO_DEADLY, NECRO_FLURRY, NECRO_MOUNTED, NECRO_RANGED,
        NUM_BUYABLE, N_ADV_NECROS,
    };

    fn assert_all_legal(state: &MinionsState, r: &Realized) {
        let mut s = state.clone();
        for mv in &r.actions {
            assert!(
                Minions::is_legal(&s, mv),
                "illegal action {mv} in\n{}",
                s.render()
            );
            s = Minions::apply(&s, mv);
        }
        assert_eq!(Minions::encode_state(&s), Minions::encode_state(&r.next));
    }

    #[test]
    fn exilable_unsummon_relay_and_multi_unsummon_joint_assign() {
        // Custom roster: slot 0 = exilable `*` unsummoner (speed 2, range 1), slot 1 = Serpent (3 dmg),
        // slot 2 = Ghost (def 4, persistent), slot 3 = Warg (def 1, non-persistent).
        let mut slots = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        slots[0] = UnitDef::new_unsummon(5, 2, 2, 2, 1, false, false, false, false);
        slots[1] = CLASSIC_SERPENT;
        slots[2] = CLASSIC_GHOST;
        slots[3] = CLASSIC_WARG;
        let roster = UnitTable::intern(&slots);
        let avail = [roster.all_buyable_mask(); 2];
        let u_star = Unit::slot(0);
        let u_serp = Unit::slot(1);
        let u_ghost = Unit::slot(2);
        let u_warg = Unit::slot(3);

        // 1. Step E1: exilable `*` unit moves adjacent to enemy Warg, unsummons it, then exiles!
        let mut s1 = MinionsState::with_bid(0).with_roster(roster, avail);
        s1.cells.fill(0);
        s1.pstate.fill(0);
        s1.turn = 2;
        s1.side = 0;
        s1.phase = PHASE_ATTACK;

        let c_n0 = idx(0, 0);
        let c_n1 = idx(6, 6);
        let c_star = idx(2, 2);
        let c_warg = idx(4, 2); // dist 2 from c_star -> c_star must move to (3,2) to unsummon, then exile
        s1.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s1.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s1.cells[c_star as usize] = encode_cell(0, u_star);
        s1.cells[c_warg as usize] = encode_cell(1, u_warg);

        let mut spec1 = TurnSpec::empty();
        spec1.targets[c_warg as usize] = TARGET_UNSUMMON;
        spec1.moves[c_star as usize] = MOVE_EXILE;
        let r1 = realize(&s1, &spec1);
        assert_eq!(r1.fidelity.done_kills, 1);
        assert_eq!(r1.spec.targets[c_warg as usize], TARGET_UNSUMMON);
        assert_eq!(r1.spec.moves[c_star as usize], MOVE_EXILE);
        assert!(r1.actions.iter().any(|m| matches!(m, MinionsMove::Exile { .. })));
        let mut cur = s1.clone();
        for mv in &r1.actions {
            assert!(Minions::is_legal(&cur, mv), "illegal E1 unsummon relay move {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
        assert_eq!(cur.cells[c_warg as usize], 0);
        assert_eq!(cur.reinforcements[1][u_warg.reinforcement_slot().unwrap()], 1);

        // 2. Multi-`*` joint assign in `attack_pass`:
        //    - Star A at (3,3) is adjacent to BOTH enemy Ghost (3,4, def 4, persistent) AND enemy Warg (3,2, non-persistent).
        //    - Star B at (2,3) is adjacent ONLY to enemy Ghost (3,4) (and not Warg (3,2), wait dist((2,3),(3,2))=1 on hex! Use (2,4) which is adj to (3,4) only, dist((2,4),(3,2))=2).
        //    - Serpent at (4,4) (3 dmg) is adjacent ONLY to enemy Ghost (3,4).
        //    Jointly: Star A MUST unsummon Warg (3,2) while Star B (1 dmg) + Serpent (3 dmg) kill Ghost (3,4)!
        //    A naive greedy unsummon-first pass that picked Star A for Ghost or didn't solve jointly would fail
        //    if we instead reverse the asymmetry:
        //    - Star A at (3,3) reaches BOTH Warg1 (3,2) AND Warg2 (4,3) (both TARGET_UNSUMMON).
        //    - Star B at (2,2) reaches ONLY Warg1 (3,2).
        //    AND also test `*` competing between TARGET_UNSUMMON (Warg) and TARGET_KILL (Ghost):
        //    - Star A at (3,3) reaches Ghost (3,4, def 4) AND Warg (3,2).
        //    - Star B at (2,4) reaches ONLY Ghost (3,4).
        //    - Serpent at (4,4) reaches ONLY Ghost (3,4).
        //    Both Ghost (KILL) and Warg (UNSUMMON) MUST be realized!
        let mut s2 = MinionsState::with_bid(0).with_roster(roster, avail);
        s2.cells.fill(0);
        s2.pstate.fill(0);
        s2.turn = 2;
        s2.side = 0;
        s2.phase = PHASE_ATTACK;
        // Block movement with water on all empty hexes around (3,3)/(2,4)/(4,4) so positioning is fixed.
        let c_star_a = idx(3, 3);
        let c_star_b = idx(2, 4);
        let c_serp = idx(4, 4);
        let c_ghost = idx(3, 4);
        let c_warg2 = idx(3, 2);
        let occupied = bit(c_n0)
            | bit(c_n1)
            | bit(c_star_a)
            | bit(c_star_b)
            | bit(c_serp)
            | bit(c_ghost)
            | bit(c_warg2);
        for &anchor in &[c_star_a, c_star_b, c_serp] {
            for &nb in &NEIGHBORS[anchor as usize] {
                if nb != NO_CELL && (occupied & bit(nb)) == 0 {
                    s2.water |= bit(nb);
                }
            }
        }
        s2.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s2.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s2.cells[c_star_a as usize] = encode_cell(0, u_star);
        s2.cells[c_star_b as usize] = encode_cell(0, u_star);
        s2.cells[c_serp as usize] = encode_cell(0, u_serp);
        s2.cells[c_ghost as usize] = encode_cell(1, u_ghost);
        s2.cells[c_warg2 as usize] = encode_cell(1, u_warg);

        let mut spec2 = TurnSpec::empty();
        spec2.targets[c_ghost as usize] = TARGET_KILL;
        spec2.targets[c_warg2 as usize] = TARGET_UNSUMMON;
        let r2 = realize(&s2, &spec2);
        assert_eq!(r2.fidelity.done_kills, 2, "Ghost must be killed and Warg must be unsummoned");
        assert_eq!(r2.spec.targets[c_ghost as usize], TARGET_KILL);
        assert_eq!(r2.spec.targets[c_warg2 as usize], TARGET_UNSUMMON);
        assert_eq!(r2.next.cells[c_ghost as usize], 0);
        assert_eq!(r2.next.cells[c_warg2 as usize], 0);
        assert_eq!(r2.next.reinforcements[1][u_warg.reinforcement_slot().unwrap()], 1);

        // 3. `TurnSpec::from_play`: a `*` killing blow on a persistent enemy records `TARGET_KILL`, not `TARGET_UNSUMMON`.
        let mut iter = [
            MinionsMove::Attack {
                from: c_serp,
                to: c_ghost,
            },
            MinionsMove::Attack {
                from: c_star_b,
                to: c_ghost,
            },
            MinionsMove::Attack {
                from: c_star_a,
                to: c_warg2,
            },
            MinionsMove::EndPhase,
            MinionsMove::EndPhase,
        ]
        .into_iter();
        let recovered = TurnSpec::from_play(&s2, |_| iter.next());
        assert_eq!(recovered.targets[c_ghost as usize], TARGET_KILL);
        assert_eq!(recovered.targets[c_warg2 as usize], TARGET_UNSUMMON);
        assert_eq!(offset_index(c_star_a, c_star_a), Some(0));
    }

    #[test]
    fn realize_spawns_gate_buy_by_avail_but_allow_existing_reinforcements() {
        let (roster, avail) = asym4_kw_vs_rg_roster();
        let mut s = MinionsState::with_bid(0).with_roster(roster, avail);
        s.turn = 2;
        s.spawn_locked = false;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.money = [20, 20];
        // Side 0 cannot buy Serpent or Ghost, but already has 1 Serpent in reinforcements.
        s.reinforcements[0][Unit::SERPENT.reinforcement_slot().unwrap()] = 1;

        let open = s.spawn_cells(0);
        assert!(open.len() >= 2);
        let c_serp = open[0];
        let c_ghost = open[1];

        let mut spec = TurnSpec::empty();
        spec.spawns[c_serp as usize] = Unit::SERPENT.0; // legal via reinforcement
        spec.spawns[c_ghost as usize] = Unit::GHOST.0; // illegal: !can_buy and 0 in hand

        let r = realize(&s, &spec);
        let mut cur = s.clone();
        for mv in &r.actions {
            assert!(Minions::is_legal(&cur, mv), "illegal spawn-gate move {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
        assert_eq!(r.next.piece_at(c_serp), Some((0, Unit::SERPENT)));
        assert_eq!(r.next.cells[c_ghost as usize], 0);
        assert_eq!(r.fidelity.done_spawns, 1);
    }

    #[test]
    fn realize_flurry_split_multi_unsummon_and_blink_respawn() {
        // 1. Wight (5/3, flurry, lumb, r2) splits 5 damage across 2 enemies (Skeleton def=2, Wight def=3).
        let roster =
            UnitTable::from_slice(&[CAT_WIGHT, CAT_SORCERER, CLASSIC_SKELETON, CLASSIC_WARG]);
        let u_wight = Unit::slot(0);
        let u_sorc = Unit::slot(1);
        let u_skel = Unit::slot(2);
        let u_warg = Unit::slot(3);
        let mask = roster.all_buyable_mask();

        let mut s = MinionsState::with_bid(0).with_roster(roster, [mask, mask]);
        s.turn = 2;
        s.spawn_locked = false;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.cells.fill(0);
        s.pstate.fill(0);
        let c_n0 = idx(0, 0);
        let c_n1 = idx(6, 6);
        let c_w = idx(3, 3);
        let c_e1 = idx(3, 4); // Skel (def 2)
        let c_e2 = idx(4, 3); // Wight (def 3)
        s.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[c_w as usize] = encode_cell(0, u_wight);
        s.cells[c_e1 as usize] = encode_cell(1, u_skel);
        s.cells[c_e2 as usize] = encode_cell(1, u_wight);

        let mut spec = TurnSpec::empty();
        spec.targets[c_e1 as usize] = TARGET_KILL;
        spec.targets[c_e2 as usize] = TARGET_KILL;
        let r = realize(&s, &spec);
        assert_all_legal(&s, &r);
        assert_eq!(r.fidelity.done_kills, 2);
        assert_eq!(r.next.cells[c_e1 as usize], 0);
        assert_eq!(r.next.cells[c_e2 as usize], 0);

        // TurnSpec::from_play recovers both kills from the realized actions.
        let mut iter = r.actions.clone().into_iter();
        let rec = TurnSpec::from_play(&s, |_| iter.next());
        assert_eq!(rec.targets[c_e1 as usize], TARGET_KILL);
        assert_eq!(rec.targets[c_e2 as usize], TARGET_KILL);

        // 2. Sorcerer (`**`, blink, pers) kills a 2-HP persistent Skeleton (2x Attack),
        //    blinks back to reinforcements via MOVE_EXILE, and respawns same turn!
        let mut s2 = s.clone();
        s2.money = [0, 0]; // $0 so respawn MUST come from blink reinforcement!
        s2.cells[c_w as usize] = encode_cell(0, u_sorc);
        s2.cells[c_e1 as usize] = encode_cell(1, u_skel);
        s2.cells[c_e2 as usize] = 0;
        let spawn_cell = s2.spawn_cells(0)[0];
        let mut spec2 = TurnSpec::empty();
        spec2.targets[c_e1 as usize] = TARGET_KILL;
        spec2.moves[c_w as usize] = MOVE_EXILE;
        spec2.spawns[spawn_cell as usize] = u_sorc.0;
        let r2 = realize(&s2, &spec2);
        assert_all_legal(&s2, &r2);
        assert_eq!(r2.fidelity.done_kills, 1);
        assert_eq!(r2.fidelity.done_moves, 1);
        assert_eq!(r2.fidelity.done_spawns, 1);
        assert_eq!(r2.next.piece_at(c_e1), None);
        assert_eq!(r2.next.piece_at(c_w), None);
        assert_eq!(r2.next.piece_at(spawn_cell), Some((0, u_sorc)));

        // 3. Sorcerer (`**`) bounces 2 non-persistent Wargs in one turn.
        let mut s3 = s.clone();
        s3.cells[c_w as usize] = encode_cell(0, u_sorc);
        s3.cells[c_e1 as usize] = encode_cell(1, u_warg);
        s3.cells[c_e2 as usize] = encode_cell(1, u_warg);
        let mut spec3 = TurnSpec::empty();
        spec3.targets[c_e1 as usize] = TARGET_UNSUMMON;
        spec3.targets[c_e2 as usize] = TARGET_UNSUMMON;
        let r3 = realize(&s3, &spec3);
        assert_all_legal(&s3, &r3);
        assert_eq!(r3.fidelity.done_kills, 2);
        assert_eq!(
            r3.next.reinforcements[1][u_warg.reinforcement_slot().unwrap()],
            2
        );
    }

    #[test]
    fn realize_all_7_necro_variants_and_asymmetric_pairs() {
        let make = |necros: [NecroSpec; 2]| {
            let mut s = MinionsState::default().with_necros(necros);
            s.cells.fill(0);
            s.pstate.fill(0);
            s.reinforcements = [[0; NUM_BUYABLE]; 2];
            s.money = [10, 10];
            s.turn = 2;
            s.spawn_locked = false;
            s
        };

        // 1. Deadly kills Arcane (def=10) directly, cannot unsummon Zombie, and cannot solo-kill Deadly (def=15).
        let mut s_deadly = make([NECRO_DEADLY, NECRO_ARCANE]);
        let n0 = idx(2, 2);
        let n1 = idx(3, 2);
        s_deadly.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_deadly.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut sp = TurnSpec::empty();
        sp.targets[n1 as usize] = TARGET_KILL;
        let r = realize(&s_deadly, &sp);
        assert_all_legal(&s_deadly, &r);
        assert_eq!(r.next.winner, 1);

        let mut s_deadly_vs_deadly = s_deadly.clone();
        s_deadly_vs_deadly.necros[1] = NECRO_DEADLY;
        let r_no = realize(&s_deadly_vs_deadly, &sp);
        assert_all_legal(&s_deadly_vs_deadly, &r_no);
        assert_eq!(r_no.next.winner, 0, "10 dmg cannot solo-kill def=15 Deadly Necro");

        // 2. Ranged Necro unsummons distance-2 enemy on classic range-1 roster.
        let mut s_rng = make([NECRO_RANGED, NECRO_BASIC]);
        let z_d2 = idx(4, 2);
        s_rng.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_rng.cells[z_d2 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_rng.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut sp_rng = TurnSpec::empty();
        sp_rng.targets[z_d2 as usize] = TARGET_UNSUMMON;
        let r_rng = realize(&s_rng, &sp_rng);
        assert_all_legal(&s_rng, &r_rng);
        assert_eq!(r_rng.fidelity.done_kills, 1);
        assert_eq!(r_rng.next.reinforcements[1][0], 1);

        // 3. Flurry Necro (`***`, flying) crosses water and unsummons 3 Zombies in one turn.
        let mut s_fl = make([NECRO_FLURRY, NECRO_BASIC]);
        let w = idx(3, 2);
        let (z1, z2, z3) = (idx(4, 2), idx(3, 3), idx(3, 1));
        s_fl.water = bit(w);
        s_fl.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_fl.cells[z1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_fl.cells[z2 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_fl.cells[z3 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_fl.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut sp_fl = TurnSpec::empty();
        sp_fl.moves[n0 as usize] = offset_index(n0, w).unwrap();
        sp_fl.targets[z1 as usize] = TARGET_UNSUMMON;
        sp_fl.targets[z2 as usize] = TARGET_UNSUMMON;
        sp_fl.targets[z3 as usize] = TARGET_UNSUMMON;
        let r_fl = realize(&s_fl, &sp_fl);
        assert_all_legal(&s_fl, &r_fl);
        assert_eq!(r_fl.fidelity.done_moves, 1);
        assert_eq!(r_fl.fidelity.done_kills, 3);
        assert_eq!(r_fl.next.reinforcements[1][0], 3);

        // 4. Mounted Necro (`spd=2, lumbering`) moves 2 hexes and spawns adjacent, cannot attack after moving.
        let mut s_mt = make([NECRO_MOUNTED, NECRO_BASIC]);
        let dest = idx(4, 2);
        let spawn_at = idx(4, 1);
        let enemy_adj = idx(5, 2);
        s_mt.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_mt.cells[enemy_adj as usize] = encode_cell(1, Unit::ZOMBIE);
        s_mt.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        s_mt.reinforcements[0][0] = 1;
        let mut sp_mt = TurnSpec::empty();
        sp_mt.moves[n0 as usize] = offset_index(n0, dest).unwrap();
        sp_mt.targets[enemy_adj as usize] = TARGET_UNSUMMON;
        sp_mt.spawns[spawn_at as usize] = Unit::ZOMBIE.0;
        let r_mt = realize(&s_mt, &sp_mt);
        assert_all_legal(&s_mt, &r_mt);
        assert_eq!(r_mt.fidelity.done_moves, 1);
        assert_eq!(r_mt.fidelity.done_kills, 0, "lumbering blocks move+attack");
        assert_eq!(r_mt.fidelity.done_spawns, 1, "lumbering allows move+spawn");
        assert_eq!(r_mt.next.piece_at(spawn_at), Some((0, Unit::ZOMBIE)));
    }

    #[test]
    fn turn_spec_necro_pick_equality_and_wire_roundtrip() {
        let empty = TurnSpec::empty();
        assert_eq!(empty.necro_pick, NO_NECRO_PICK);
        assert_eq!(empty.to_bytes().len(), 3 * NUM_CELLS);
        assert_eq!(TurnSpec::from_bytes(&empty.to_bytes()).unwrap(), empty);

        let picks: Vec<TurnSpec> = (0..N_ADV_NECROS as u8).map(TurnSpec::pick_necro).collect();
        for i in 0..picks.len() {
            assert_ne!(picks[i], empty);
            assert_eq!(picks[i].rotated(), picks[i]);
            let b = picks[i].to_bytes();
            assert_eq!(b.len(), TURN_SPEC_BYTES);
            assert_eq!(TurnSpec::from_bytes(&b).unwrap(), picks[i]);
            for j in (i + 1)..picks.len() {
                assert_ne!(picks[i], picks[j], "pick_necro({i}) and ({j}) must not compare equal");
            }
        }
        let mut bad = picks[0].to_bytes();
        bad[3 * NUM_CELLS] = N_ADV_NECROS as u8;
        assert!(TurnSpec::from_bytes(&bad).is_err());
    }

    #[test]
    fn realize_spell_turn_spec_canonical_order_and_wire_roundtrip() {
        let mut s = MinionsState::with_bid(0).with_spells_empty_hands(
            WAVE1_SPELL_MASK,
            true,
            0x7777,
        );
        s.cells.fill(0);
        s.pstate.fill(0);
        s.turn = 2;
        s.spawn_locked = false;
        s.side = 0;
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);
        let my_m = idx(2, 2);
        let en_m = idx(4, 4);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[my_m as usize] = encode_cell(0, Unit::SKELETON); // base def 2
        s.cells[en_m as usize] = encode_cell(1, Unit::SERPENT); // base atk 3
        {
            let c = s.spells.as_deref_mut().unwrap().cold_mut();
            c.hands[0][SpellId::Shield.index()] = 1;
            c.hands[0][SpellId::Protection.index()] = 1;
            c.hands[0][SpellId::Weaken.index()] = 1;
            c.hands[0][SpellId::Nerf.index()] = 1;
            c.offered = Some(OfferPool::from_pair(SpellId::Drain, SpellId::Shackle));
        }

        // Insert durations in suboptimal order (Shield before Protection, Weaken before Nerf):
        // `realize` MUST execute Protection -> Shield (def 10) and Nerf -> Weaken (atk 0)!
        let mut spec = TurnSpec::empty();
        assert!(spec.spells.push_dur(DurCast::new(SpellId::Shield, my_m)));
        assert!(spec.spells.push_dur(DurCast::new(SpellId::Protection, my_m)));
        assert!(spec.spells.push_dur(DurCast::new(SpellId::Weaken, en_m)));
        assert!(spec.spells.push_dur(DurCast::new(SpellId::Nerf, en_m)));
        spec.spells.pick_offer = 2; // keep Shackle, pass Drain
        spec.spells.canonicalize();

        // Wire roundtrip & rotation involution for SpellTurnSpec inside TurnSpec.
        let raw = spec.to_bytes();
        assert_eq!(raw.len(), TURN_SPEC_FULL_BYTES);
        assert_eq!(TurnSpec::from_bytes(&raw).unwrap(), spec);
        assert_eq!(spec.rotated().rotated(), spec);

        let r = realize(&s, &spec);
        assert_all_legal(&s, &r);
        assert_eq!(r.next.side, 1);
        // On side 1's turn, side 0's optimal durations are live:
        assert_eq!(r.next.effective_stats_at(my_m).defense, 10);
        assert_eq!(r.next.effective_stats_at(en_m).attack, Attack::Damage(0));
        assert_eq!(
            r.next.spells.as_deref().unwrap().cold.hands[0][SpellId::Shackle.index()],
            1
        );
        assert_eq!(
            r.next.spells.as_deref().unwrap().cold.passed[0][SpellId::Drain.index()],
            1
        );
    }

    #[test]
    fn turn_spec_spell_necro_pick_wire_and_b3_realize_edge_cases() {
        // B1: TurnSpec::pick_necro(6) (`NECRO_MANA`) and `(7)` (`NECRO_TERRAIN`) emit
        // `TURN_SPEC_FULL_BYTES` and round-trip cleanly via `to_bytes` / `from_bytes`.
        for slot in [6u8, 7u8] {
            let sp = TurnSpec::pick_necro(slot);
            let raw = sp.to_bytes();
            assert_eq!(raw.len(), TURN_SPEC_FULL_BYTES);
            assert_eq!(TurnSpec::from_bytes(&raw).unwrap(), sp);
            assert_eq!(sp.rotated(), sp);
        }

        // B3a: `realize_attack` on Turn-0 (`spawn_locked == true`, `spells_enabled == true`)
        // must NOT push `PickSpell` or `EndPhase` — leaves side 0 open for `EndDurations`/`CardSettlement`.
        let t0 = MinionsState::with_bid(0).with_spells_wave1(0x1111);
        assert!(t0.spawn_locked && t0.spells_enabled);
        let r_atk = realize_attack(&t0, &TurnSpec::empty());
        assert_all_legal(&t0, &r_atk);
        assert_eq!(r_atk.next.side, 0, "Turn-0 realize_attack must not flip side");
        assert_eq!(r_atk.next.phase, PHASE_ATTACK);
        assert!(r_atk.next.spawn_locked);
        assert!(r_atk
            .actions
            .iter()
            .all(|mv| !matches!(mv, MinionsMove::PickSpell { .. } | MinionsMove::EndPhase)));

        // B3b: `realize` on a `PickNecro(6)` (`NECRO_MANA`) spec applies `PickNecro(6)` legally.
        let s_pick = MinionsState::with_bid(0)
            .with_points_to_win(2)
            .with_adv_necro_sel(true)
            .with_spells_wave1(0x2222)
            .with_necro_pick_pending([true, false]);
        let r_pick = realize(&s_pick, &TurnSpec::pick_necro(6));
        assert_all_legal(&s_pick, &r_pick);
        assert_eq!(r_pick.actions, vec![MinionsMove::PickNecro(6)]);
        assert_eq!(r_pick.spec.necro_pick, 6);
        assert!(!r_pick.next.necro_pick_pending[0]);
        assert!(r_pick.next.side_has_inf_mana(0));

        // B3c: Multi-point mid-turn Necro-kill board reset stops cleanly without emitting
        // an illegal `PickSpell`/`EndPhase` while `necro_pick_pending[0] == true`.
        let mut s_mp = MinionsState::with_bid(0)
            .with_points_to_win(2)
            .with_adv_necro_sel(true)
            .with_spells_wave1(0x3333);
        s_mp.turn = 2;
        s_mp.spawn_locked = false;
        s_mp.water = 0;
        s_mp.cells.fill(0);
        s_mp.pstate.fill(0);
        let n0 = idx(0, 0);
        let en = idx(3, 3);
        s_mp.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_mp.cells[en as usize] = encode_cell(1, Unit::NECROMANCER); // def 10
        let mut placed = 0usize;
        for &nb in &NEIGHBORS[en as usize] {
            if nb != NO_CELL && nb != n0 && placed < 4 {
                s_mp.cells[nb as usize] = encode_cell(0, Unit::SERPENT); // atk 3 * 4 = 12 >= 10
                placed += 1;
            }
        }
        assert_eq!(placed, 4);
        let mut spec_kill = TurnSpec::empty();
        spec_kill.targets[en as usize] = TARGET_KILL;
        let r_mp = realize(&s_mp, &spec_kill);
        assert_all_legal(&s_mp, &r_mp);
        assert_eq!(r_mp.next.winner, 0);
        assert_eq!(r_mp.next.scores, [1, 0]);
        assert!(r_mp.next.post_reset_same_turn);
        assert!(r_mp.next.necro_pick_pending[0]);
        assert!(r_mp
            .actions
            .iter()
            .all(|mv| !matches!(mv, MinionsMove::PickSpell { .. } | MinionsMove::EndPhase)));
    }
}

#[cfg(test)]
mod pcb_turn_tests {
    use playground_core::{Game, Outcome};

    use super::{
        attack_part_combat_only, offset_index, realize, realize_pcb_turn, TurnSpec, TARGET_KILL,
    };
    use crate::bitboard::{bit, has};
    use crate::game::{encode_cell, Minions, MinionsMove, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, NEIGHBORS, NO_CELL, NUM_CELLS};
    use crate::pcb::{CAT3_REPO, CAT3_RETREAT};
    use crate::spells::{
        DurCast, OfferPool, SpellId, SpellState, TERRAIN_OP_NATIVE, TERRAIN_OP_NORMALIZE,
        TERRAIN_OP_SPELL, TERRAIN_OP_TERRAFORM, WAVE2_SPELL_MASK, WAVE3_SPELL_MASK,
    };
    use crate::units::{TerrainKind, Unit, UnitDef, UnitTable, NUM_BUYABLE};

    fn assert_legal_seq(base: &MinionsState, acts: &[MinionsMove]) -> MinionsState {
        let mut s = base.clone();
        for mv in acts {
            assert!(
                Minions::is_legal(&s, mv),
                "illegal move {mv} in:\n{}",
                s.render()
            );
            s = Minions::apply(&s, mv);
        }
        s
    }

    #[test]
    fn attack_part_combat_only_keeps_phase_attack() {
        let mut s = MinionsState::default();
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.spells_enabled = true;
        s.spells = Some(Box::new(SpellState::empty_hands(
            WAVE2_SPELL_MASK,
            false,
            0x1234,
        )));

        let n0 = idx(1, 1);
        let sk = idx(3, 3);
        let ez = idx(3, 4);
        let en = idx(6, 6);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[sk as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[ez as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[en as usize] = encode_cell(1, Unit::NECROMANCER);

        let mut spec = TurnSpec::empty();
        spec.targets[ez as usize] = TARGET_KILL;
        spec.moves[sk as usize] = 0;

        let (s_cs, acts) = attack_part_combat_only(&s, &spec).expect("combat part ok");
        let replayed = assert_legal_seq(&s, &acts);
        assert_eq!(replayed.phase, PHASE_ATTACK);
        assert_eq!(s_cs.phase, PHASE_ATTACK);
        assert!(replayed.piece_at(ez).is_none());
        assert!(acts.iter().all(|m| !matches!(m, MinionsMove::EndPhase)));
    }

    #[test]
    fn realize_pcb_turn_end_to_end_both_sides() {
        // Side 0 kills enemy Zombie with Skeleton at (3,3), then in PCB Retreats Skeleton (3,3)->(3,2),
        // spawns fresh Warg at (2,1) adj to Necro, casts Shield on Warg at (2,1), picks offer card 1, ends turn!
        let mut s = MinionsState::default();
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.money = [10, 0];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.spells_enabled = true;
        let mut sp = SpellState::empty_hands(WAVE2_SPELL_MASK, true, 0x5555);
        {
            let c = sp.cold_mut();
            c.deck_counts[SpellId::Retreat.index()] -= 1;
            c.hands[0][SpellId::Retreat.index()] += 1;
            c.deck_counts[SpellId::Shield.index()] -= 1;
            c.hands[0][SpellId::Shield.index()] += 1;
            c.deck_counts[SpellId::Reposition.index()] -= 1;
            c.deck_counts[SpellId::Drain.index()] -= 1;
            c.offered = Some(OfferPool::from_pair(SpellId::Reposition, SpellId::Drain));
        }
        s.spells = Some(Box::new(sp));

        let n0 = idx(1, 1);
        let sk = idx(3, 3);
        let sk_dst = idx(3, 2);
        let warg_dst = idx(2, 1);
        let ez = idx(3, 4);
        let en = idx(6, 6);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[sk as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[ez as usize] = encode_cell(1, Unit::ZOMBIE);
        s.cells[en as usize] = encode_cell(1, Unit::NECROMANCER);

        let mut spec = TurnSpec::empty();
        spec.targets[ez as usize] = TARGET_KILL;
        spec.moves[sk as usize] = 0;
        spec.moves[n0 as usize] = offset_index(n0, n0).unwrap();
        spec.spawns[sk_dst as usize] = Unit::SKELETON.0;
        spec.spawns[warg_dst as usize] = Unit::WARG.0;
        spec.spells.pcb_mode = 1;
        spec.spells.pcb_cards[CAT3_RETREAT] = 1;
        spec.spells.set_pcb_money_spent(s.buyable_stats(Unit::WARG).cost);
        assert!(spec.spells.push_dur(DurCast::new(SpellId::Shield, warg_dst)));
        spec.spells.pick_offer = 2; // pick Drain
        spec.spells.canonicalize();

        // Side 0 via `realize` (routes to `realize_pcb_turn` automatically!).
        let r0 = realize(&s, &spec);
        let end0 = assert_legal_seq(&s, &r0.actions);
        assert_eq!(end0.side, 1, "turn must hand over to side 1");
        assert_eq!(end0.piece_at(sk_dst), Some((0, Unit::SKELETON)));
        assert_eq!(end0.piece_at(warg_dst), Some((0, Unit::WARG)));
        assert!(end0.piece_at(ez).is_none());
        assert_eq!(
            end0.effective_stats_at(warg_dst).defense,
            end0.buyable_stats(Unit::WARG).defense * 2,
            "Shield duration must double Warg's defense"
        );
        assert_eq!(
            end0.spells.as_deref().unwrap().cold.hands[0][SpellId::Drain.index()],
            1,
            "picked Drain offer card must be in side 0's hand"
        );

        // Side 1 (180°-rotated state & spec) via `realize` — exact rotation commutativity!
        let s1 = s.rotated();
        let spec1 = spec.rotated();
        assert_eq!(s1.side, 1);
        let r1 = realize(&s1, &spec1);
        let end1 = assert_legal_seq(&s1, &r1.actions);
        assert_eq!(end1.side, 0);
        assert_eq!(
            Minions::encode_state(&end1.rotated()),
            Minions::encode_state(&end0),
            "side-1 rotated pcb realize must match side-0 canonical exactly"
        );
    }

    #[test]
    fn realize_pcb_turn_mid_turn_necro_kill_and_board_reset_bypass() {
        // Case 1: Single-point game win via enemy Necro kill in combat -> immediate stop, no PCB/EndPhase!
        let mut s_win = MinionsState::default();
        s_win.cells = [0; NUM_CELLS];
        s_win.pstate = [0; NUM_CELLS];
        s_win.side = 0;
        s_win.phase = PHASE_ATTACK;
        s_win.spawn_locked = false;
        s_win.points_to_win = 1;
        s_win.spells_enabled = true;
        s_win.spells = Some(Box::new(SpellState::empty_hands(
            WAVE2_SPELL_MASK,
            true,
            0x7777,
        )));

        let n0 = idx(0, 0);
        let en = idx(3, 3);
        s_win.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_win.cells[en as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut nbs = Vec::new();
        for &nb in &NEIGHBORS[en as usize] {
            if nb != NO_CELL && nb != n0 && nbs.len() < 2 {
                s_win.cells[nb as usize] = encode_cell(0, Unit::SKELETON); // 5 + 5 >= 7
                nbs.push(nb);
            }
        }
        let mut spec = TurnSpec::empty();
        spec.targets[en as usize] = TARGET_KILL;
        spec.spells.pcb_mode = 1;
        spec.spells.pcb_cards[CAT3_REPO] = 1; // intentionally stale/unneeded if Necro dies!

        let acts_win = realize_pcb_turn(&s_win, &spec).expect("necro kill bypass ok");
        let end_win = assert_legal_seq(&s_win, &acts_win);
        assert_eq!(Minions::outcome(&end_win), Outcome::FirstWins);
        assert!(acts_win.iter().all(|m| !matches!(m, MinionsMove::EndPhase)));

        // Case 2: Multi-point board reset (`points_to_win = 2`, `adv_necro_sel = true`) -> stops cleanly!
        let mut s_rst = MinionsState::with_bid(0)
            .with_points_to_win(2)
            .with_adv_necro_sel(true)
            .with_spells_wave2(0x8888);
        s_rst.turn = 2;
        s_rst.spawn_locked = false;
        s_rst.water = 0;
        s_rst.cells.fill(0);
        s_rst.pstate.fill(0);
        s_rst.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_rst.cells[en as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut placed = 0usize;
        for &nb in &NEIGHBORS[en as usize] {
            if nb != NO_CELL && nb != n0 && placed < 4 {
                s_rst.cells[nb as usize] = encode_cell(0, Unit::SERPENT);
                placed += 1;
            }
        }
        assert_eq!(placed, 4);
        let r_rst = realize(&s_rst, &spec);
        let end_rst = assert_legal_seq(&s_rst, &r_rst.actions);
        assert_eq!(end_rst.winner, 0);
        assert_eq!(end_rst.scores, [1, 0]);
        assert!(end_rst.post_reset_same_turn);
        assert!(end_rst.necro_pick_pending[0]);
        assert!(r_rst
            .actions
            .iter()
            .all(|m| !matches!(m, MinionsMove::EndPhase | MinionsMove::PickSpell { .. })));
    }

    /// `#1621 M1.2` + `TurnSpec::from_play`:
    /// - `realize` / `attack_part_combat_only` honor `passable_bb_for_stats` (blocking flying on
    ///   `Blockade` and ground on `Flood`)!
    /// - `TurnSpec::from_play` records `Normalize` (cs), `SpawnTerrain` (end), `CastSpell3`
    ///   (`Terraform`, end), and `Blockade` (durs) accurately and round-trips legally!
    #[test]
    fn w3_turn_passable_bb_and_from_play_roundtrip() {
        let mut s = MinionsState::with_bid(0);
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.water = 0;
        s.graveyards = 0;
        s.cells.fill(0);
        s.pstate.fill(0);
        s.money = [0, 0];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.spells_enabled = true;
        let mut sp = SpellState::new(WAVE3_SPELL_MASK, false, 0x7777);
        sp.mana = 2;
        {
            let c = sp.cold_mut();
            c.hands = [[0; 46]; 2];
            c.hands[0][SpellId::Normalize.index()] = 1;
            c.hands[0][SpellId::Terraform.index()] = 1;
            c.hands[0][SpellId::Blockade.index()] = 1;
            c.offered = None;
        }

        let mut defs = [UnitDef::EMPTY; 24];
        defs[0] = UnitDef::new(2, 2, 2, 2, 1, 1, false, true, false, false)
            .with_terrain(TerrainKind::Firestorm);
        s.roster = UnitTable::intern(&defs);

        let c_fly = idx(1, 2);
        let c_blk = idx(2, 2);
        let c_n0 = idx(1, 4);
        let c_flood = idx(2, 4);
        let c_n1 = idx(5, 5);
        let c_fire = idx(1, 1);
        let c_tf = idx(2, 5);
        let c_end_blk = idx(1, 5);

        s.cells[c_fly as usize] = encode_cell(0, Unit::slot(0));
        s.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        sp.blockades[1] |= bit(c_blk);
        sp.terrains[TerrainKind::Flood.index()] = c_flood;
        s.spells = Some(Box::new(sp));

        // 1. Flying unit MUST NOT step onto `Blockade` via `realize`!
        let mut bad_spec = TurnSpec::empty();
        bad_spec.moves[c_fly as usize] = offset_index(c_fly, c_blk).unwrap();
        let r_bad = realize(&s, &bad_spec);
        let end_bad = assert_legal_replay_turn(&s, &r_bad.actions);
        assert_eq!(end_bad.piece_at(c_fly), Some((0, Unit::slot(0))));
        assert_eq!(end_bad.piece_at(c_blk), None);

        // 2. `TurnSpec::from_play` records pre-combat `Normalize`, then `Move`, then post-combat
        // `Blockade` + `SpawnTerrain` + `Terraform` cleanly!
        let play_moves = vec![
            MinionsMove::CastSpell {
                spell: SpellId::Normalize,
                target: c_flood,
            },
            MinionsMove::Move {
                from: c_n0,
                to: c_flood,
            },
            MinionsMove::EndPhase,
            MinionsMove::CastSpell {
                spell: SpellId::Blockade,
                target: c_end_blk,
            },
            MinionsMove::SpawnTerrain {
                unit: c_fly,
                terrain: TerrainKind::Firestorm as u8,
                dst: c_fire,
            },
            MinionsMove::CastSpell3 {
                spell: SpellId::Terraform,
                target: c_flood,
                target2: c_tf,
                arg: TerrainKind::Earthquake as u8,
            },
            MinionsMove::EndPhase,
        ];
        let _ = assert_legal_seq(&s, &play_moves);

        let mut iter = play_moves.into_iter();
        let rec = TurnSpec::from_play(&s, |_| iter.next());
        assert_eq!(rec.spells.cs_terrain_ops_slice().len(), 1);
        assert_eq!(rec.spells.cs_terrain_ops_slice()[0].op, TERRAIN_OP_NORMALIZE);
        assert_eq!(rec.spells.cs_terrain_ops_slice()[0].dst, c_flood);
        assert_eq!(rec.spells.end_terrain_ops_slice().len(), 2);
        assert_eq!(rec.spells.end_terrain_ops_slice()[0].op, TERRAIN_OP_NATIVE);
        assert_eq!(
            rec.spells.end_terrain_ops_slice()[1].op,
            TERRAIN_OP_TERRAFORM
        );
        assert_eq!(rec.spells.durs_slice().len(), 1);
        assert_eq!(
            rec.spells.durs_slice()[0],
            DurCast::new(SpellId::Blockade, c_end_blk)
        );

        // Round-trip recovered `TurnSpec` through `realize`!
        let r_rt = realize(&s, &rec);
        let end_rt = assert_legal_seq(&s, &r_rt.actions);
        assert_eq!(end_rt.terrain_at(c_fire), Some(TerrainKind::Firestorm));
        assert_eq!(end_rt.terrain_at(c_tf), Some(TerrainKind::Earthquake));
        assert!(has(end_rt.all_blockades(), c_end_blk));
    }

    fn assert_legal_replay_turn(base: &MinionsState, acts: &[MinionsMove]) -> MinionsState {
        assert_legal_seq(base, acts)
    }

    /// `X4` (Opus `B1`) regression: in a `points_to_win = 2` game where enemy mid-board
    /// `reinforcements` differ from `START_REINFORCEMENTS`, killing the enemy Necromancer triggers
    /// `reset_board` — `TurnSpec::from_play` MUST record `TARGET_KILL` (NOT `TARGET_UNSUMMON`)
    /// so replaying via `realize` reproduces the Necromancer kill and score!
    #[test]
    fn x4_from_play_multipoint_necro_kill_reset_records_target_kill() {
        let mut s = MinionsState::with_bid(0)
            .with_points_to_win(2)
            .with_adv_necro_sel(true)
            .with_spells_wave2(0x8888);
        s.turn = 2;
        s.spawn_locked = false;
        s.water = 0;
        s.cells.fill(0);
        s.pstate.fill(0);
        // Make enemy reinforcements differ from START_REINFORCEMENTS so `reset_board` changes them!
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        let n0 = idx(0, 0);
        let en = idx(3, 3);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[en as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut attackers = Vec::new();
        for &nb in &NEIGHBORS[en as usize] {
            if nb != NO_CELL && nb != n0 && attackers.len() < 2 {
                s.cells[nb as usize] = encode_cell(0, Unit::SKELETON); // 5 + 5 >= 7
                attackers.push(nb);
            }
        }
        assert_eq!(attackers.len(), 2);
        let play = vec![
            MinionsMove::Attack {
                from: attackers[0],
                to: en,
            },
            MinionsMove::Attack {
                from: attackers[1],
                to: en,
            },
        ];
        let _ = assert_legal_seq(&s, &play);

        let mut iter = play.into_iter();
        let rec = TurnSpec::from_play(&s, |_| iter.next());
        assert_eq!(
            rec.targets[en as usize], TARGET_KILL,
            "Necromancer kill triggering reset_board must record TARGET_KILL, not TARGET_UNSUMMON"
        );
        let r = realize(&s, &rec);
        let end = assert_legal_seq(&s, &r.actions);
        assert_eq!(end.scores, [1, 0]);
        assert!(end.post_reset_same_turn);
    }

    /// `X5` (Opus `B2` + Carbon) regression: `TurnSpec::from_play` terrain op bucketing for:
    /// (a) `EndPhase -> Normalize(h) -> Spawn(Zombie, h) -> EndPhase` (`Normalize` promoted to cs!),
    /// (b) `Shield(u) -> Normalize(h) -> Move(u -> h)` (`is_duration` must NOT force `Normalize` to end!),
    /// (c) `PHASE_ATTACK` relocation vacating `h_old` with no combat moves followed by `Spawn(Zombie, h_old)`.
    #[test]
    fn x5_from_play_spawn_phase_normalize_and_pre_combat_dur_bucketing() {
        let base_fn = |hand: &[(SpellId, u8)]| -> MinionsState {
            let mut s = MinionsState::with_bid(0);
            s.turn = 2;
            s.side = 0;
            s.phase = PHASE_ATTACK;
            s.spawn_locked = false;
            s.water = 0;
            s.graveyards = 0;
            s.cells.fill(0);
            s.pstate.fill(0);
            s.money = [5, 0];
            s.reinforcements = [[0; NUM_BUYABLE]; 2];
            s.reinforcements[0][0] = 2;
            s.spells_enabled = true;
            let mut sp = SpellState::new(WAVE3_SPELL_MASK, false, 0x5555);
            sp.mana = 3;
            {
                let c = sp.cold_mut();
                c.hands = [[0; 46]; 2];
                for &(id, cnt) in hand {
                    c.hands[0][id.index()] = cnt;
                }
                c.offered = None;
            }
            s.spells = Some(Box::new(sp));
            s
        };

        let n0 = idx(2, 2);
        let h_flood = idx(3, 2);
        let h_new = idx(2, 3);
        let n1 = idx(6, 6);

        // (a) `EndPhase -> Normalize(h_flood) -> Spawn(Zombie, h_flood) -> EndPhase`
        let mut s_a = base_fn(&[(SpellId::Normalize, 1)]);
        s_a.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_a.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s_a.spells.as_deref_mut().unwrap().terrains[TerrainKind::Flood.index()] = h_flood;
        let play_a = vec![
            MinionsMove::EndPhase,
            MinionsMove::CastSpell {
                spell: SpellId::Normalize,
                target: h_flood,
            },
            MinionsMove::Spawn {
                unit: Unit::ZOMBIE,
                at: h_flood,
            },
            MinionsMove::EndPhase,
        ];
        let _ = assert_legal_seq(&s_a, &play_a);
        let mut it_a = play_a.into_iter();
        let rec_a = TurnSpec::from_play(&s_a, |_| it_a.next());
        assert_eq!(rec_a.spells.cs_terrain_ops_slice().len(), 1);
        assert_eq!(rec_a.spells.cs_terrain_ops_slice()[0].op, TERRAIN_OP_NORMALIZE);
        assert!(rec_a.spells.end_terrain_ops_slice().is_empty());
        let r_a = realize(&s_a, &rec_a);
        let end_a = assert_legal_seq(&s_a, &r_a.actions);
        assert_eq!(end_a.piece_at(h_flood), Some((0, Unit::ZOMBIE)));

        // (b) `Shield(u) -> Normalize(h_flood) -> Move(u -> h_flood) -> EndPhase -> EndPhase`
        let mut s_b = base_fn(&[(SpellId::Shield, 1), (SpellId::Normalize, 1)]);
        let u0 = idx(3, 3);
        s_b.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_b.cells[u0 as usize] = encode_cell(0, Unit::ZOMBIE);
        s_b.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s_b.spells.as_deref_mut().unwrap().terrains[TerrainKind::Flood.index()] = h_flood;
        let play_b = vec![
            MinionsMove::CastSpell {
                spell: SpellId::Shield,
                target: u0,
            },
            MinionsMove::CastSpell {
                spell: SpellId::Normalize,
                target: h_flood,
            },
            MinionsMove::Move {
                from: u0,
                to: h_flood,
            },
            MinionsMove::EndPhase,
            MinionsMove::EndPhase,
        ];
        let _ = assert_legal_seq(&s_b, &play_b);
        let mut it_b = play_b.into_iter();
        let rec_b = TurnSpec::from_play(&s_b, |_| it_b.next());
        assert_eq!(rec_b.spells.cs_terrain_ops_slice().len(), 1);
        assert_eq!(rec_b.spells.cs_terrain_ops_slice()[0].op, TERRAIN_OP_NORMALIZE);
        let r_b = realize(&s_b, &rec_b);
        let end_b = assert_legal_seq(&s_b, &r_b.actions);
        assert_eq!(end_b.piece_at(h_flood), Some((0, Unit::ZOMBIE)));

        // (c) `PHASE_ATTACK` relocation `Flood(n0 -> h_new)` vacating `h_flood` -> `EndPhase` -> `Spawn(Zombie, h_flood)`!
        let mut s_c = base_fn(&[(SpellId::Flood, 1)]);
        s_c.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_c.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s_c.spells.as_deref_mut().unwrap().terrains[TerrainKind::Flood.index()] = h_flood;
        let play_c = vec![
            MinionsMove::CastSpell2 {
                spell: SpellId::Flood,
                target: n0,
                target2: h_new,
            },
            MinionsMove::EndPhase,
            MinionsMove::Spawn {
                unit: Unit::ZOMBIE,
                at: h_flood,
            },
            MinionsMove::EndPhase,
        ];
        let _ = assert_legal_seq(&s_c, &play_c);
        let mut it_c = play_c.into_iter();
        let rec_c = TurnSpec::from_play(&s_c, |_| it_c.next());
        assert_eq!(rec_c.spells.cs_terrain_ops_slice().len(), 1);
        assert_eq!(rec_c.spells.cs_terrain_ops_slice()[0].op, TERRAIN_OP_SPELL);
        let r_c = realize(&s_c, &rec_c);
        let end_c = assert_legal_seq(&s_c, &r_c.actions);
        assert_eq!(end_c.piece_at(h_flood), Some((0, Unit::ZOMBIE)));
        assert_eq!(end_c.terrain_at(h_new), Some(TerrainKind::Flood));
    }
}

#[cfg(test)]
mod w456_combat_turn_tests {
    use std::fs::read_to_string;
    use std::path::Path;
    use std::time::Instant;

    use super::{
        attack_part_combat_only, attack_pass, chip_enemy_preferring, chip_enemy_preferring_ex,
        combat_mask_with_cspell_relocators, finish_pcb_from_combat_state, offset_index, realize,
        realize_combat_with_cspell, realize_pcb_combat_cspell_fallback, realize_pcb_turn,
        try_pcb_combat_pareto_recovery, wants_combat_spells, Fidelity, TurnSpec, NO_MOVE,
        TARGET_KILL, TARGET_UNSUMMON,
    };
    use crate::bitboard::{bit, cells, has, Bb};
    use crate::direct_spell_dp::MAX_UNITS;
    use crate::game::{
        encode_cell, Minions, MinionsMove, MinionsState, ATTACKED, MOVED, PHASE_ATTACK,
    };
    use crate::map::{dist, idx, NO_CELL, NUM_CELLS};
    use crate::pcb::{PcbCtx, CAT3_RETREAT};
    use crate::sat::{clear_sat_lru_caches, has_cached_pure_sat, sat_solver_builds};
    use crate::spells::{
        DurCast, EnemyDisp, SpellId, TerrainOp, FULL_46_SPELL_MASK, MAX_CS_TERRAIN_OPS,
        TERRAIN_OP_NATIVE, TERRAIN_OP_NORMALIZE, TERRAIN_OP_SPELL, TERRAIN_OP_TERRAFORM,
    };
    use crate::steps::{
        combat_core_masks, Stage, StepState, CS_DONE_CHOICE, END_DUR_DONE_CHOICE, PCB_DONE_CHOICE,
        SETTLE_PICK_OFFER_CHOICE, SETTLE_SKIP_OR_RANDOM_CHOICE,
    };
    use crate::terrain_solve::{terrain_op_to_move, verify_actions_legal};
    use crate::units::{RosterRef, TerrainKind, Unit, UnitDef, UnitTable, NUM_TERRAINS};
    use playground_core::Game;

    fn assert_legal_seq(base: &MinionsState, acts: &[MinionsMove]) -> MinionsState {
        let mut cur = base.clone();
        for (i, mv) in acts.iter().enumerate() {
            assert!(
                Minions::is_legal(&cur, mv),
                "step {i} illegal move {mv:?} in phase {}",
                cur.phase
            );
            cur = Minions::apply(&cur, mv);
        }
        cur
    }

    fn w456_roster() -> RosterRef {
        let grunt = UnitDef::new(1, 1, 1, 3, 1, 1, false, false, false, false);
        let flier = UnitDef::new(2, 1, 1, 4, 2, 1, false, true, false, false);
        let flurry = UnitDef::new(3, 1, 3, 3, 1, 1, false, false, false, false)
            .with_keywords(true, false);
        UnitTable::from_slice(&[grunt, flier, flurry])
    }

    fn base_turn(roster: RosterRef, hand: &[(SpellId, u8)], mana: i8) -> MinionsState {
        let mask = roster.all_buyable_mask();
        let mut s = MinionsState::with_bid(0)
            .with_roster(roster, [mask, mask])
            .with_spells_empty_hands(FULL_46_SPELL_MASK, false, 123);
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

    /// `#1620 M6.3, M7.3`: Hook (b) `choose_doom_chips` emits real `Attack` in `PHASE_ATTACK`
    /// BEFORE `EndPhase` for undamaged `ImpendingDoom` targets in `spec.spells.durs`, and
    /// `TurnSpec::from_play` classifies surviving vs combat-killed `ImpendingDoom` + `SoulCatcher`!
    #[test]
    fn w5_hook_b_choose_doom_chips_and_from_play_classification() {
        let roster = w456_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3
        let mut s = base_turn(roster, &[(SpellId::ImpendingDoom, 1)], 2);
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);
        let c_a = idx(3, 3);
        let c_e = idx(3, 4);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[c_a as usize] = encode_cell(0, u_grunt);
        s.cells[c_e as usize] = encode_cell(1, u_grunt); // undamaged!

        let mut spec = TurnSpec::empty();
        assert!(spec
            .spells
            .push_dur(DurCast::new(SpellId::ImpendingDoom, c_e)));
        let r = realize(&s, &spec);
        let _end = assert_legal_seq(&s, &r.actions);
        let atk_pos = r
            .actions
            .iter()
            .position(|m| matches!(m, MinionsMove::Attack { from, to } if *from == c_a && *to == c_e))
            .expect("Hook (b) must emit real Attack chip");
        let first_end_phase = r
            .actions
            .iter()
            .position(|m| matches!(m, MinionsMove::EndPhase))
            .expect("must have EndPhase");
        let doom_pos = r
            .actions
            .iter()
            .position(|m| {
                matches!(
                    m,
                    MinionsMove::CastSpell {
                        spell: SpellId::ImpendingDoom,
                        target
                    } if *target == c_e
                )
            })
            .expect("must cast ImpendingDoom");
        assert!(
            atk_pos < first_end_phase,
            "Hook (b) Attack chip MUST run BEFORE EndPhase"
        );
        assert!(doom_pos > first_end_phase);

        // `TurnSpec::from_play`: surviving ImpendingDoom -> `durs`, combat-killed -> `combat_dooms`,
        // SoulCatcher lethal kill -> `TARGET_UNSUMMON`.
        let mut it = r.actions.clone().into_iter();
        let rec = TurnSpec::from_play(&s, |_| it.next());
        assert_eq!(rec.spells.combat_dooms, 0);
        assert!(rec
            .spells
            .durs_slice()
            .contains(&DurCast::new(SpellId::ImpendingDoom, c_e)));

        // SoulCatcher(1) killed by normal attack -> `TARGET_UNSUMMON` in `from_play`!
        let mut s_sc = base_turn(roster, &[], 0);
        s_sc.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_sc.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s_sc.cells[c_a as usize] = encode_cell(0, u_grunt);
        s_sc.cells[c_e as usize] = encode_cell(1, u_grunt);
        s_sc.set_damage_on(c_e, 2); // 1 HP left
        {
            let est = s_sc.stats_for(1, u_grunt);
            let sp = s_sc.spells.as_deref_mut().unwrap();
            sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::SoulCatcher);
            sp.has_any_dur = true;
        }
        let play_sc = vec![
            MinionsMove::Attack { from: c_a, to: c_e },
            MinionsMove::EndPhase,
            MinionsMove::EndPhase,
        ];
        let _ = assert_legal_seq(&s_sc, &play_sc);
        let mut it_sc = play_sc.into_iter();
        let rec_sc = TurnSpec::from_play(&s_sc, |_| it_sc.next());
        assert_eq!(rec_sc.targets[c_e as usize], TARGET_UNSUMMON);
    }

    /// `#1618 M3.1, M3.2`: Hoist `CastSpell(ManaWell)` BEFORE mid-turn spells, emit
    /// `[Hook (f2) CastSpell(WingClip, h1)] -> [Keep->Chip Attack] -> [CastSpell2(Stumble, h1, h2)]`
    /// in `PHASE_ATTACK` BEFORE `EndPhase`, and skip already-emitted `WingClip` at EOT!
    #[test]
    fn w6_hook_f2_wing_clip_pre_displacement_and_mana_well_hoist() {
        let roster = w456_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3
        let u_flier = Unit::slot(1); // flying, def 4 (can enter Firestorm!)
        let mut s = base_turn(
            roster,
            &[
                (SpellId::ManaWell, 1),
                (SpellId::WingClip, 1),
                (SpellId::Stumble, 1),
            ],
            0, // mana=0 with Ward 2 on enemy -> REQUIRES ManaWell hoist!
        );
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);
        let c_a = idx(3, 3);
        let h1 = idx(3, 4); // plain hex
        let h2 = idx(4, 4); // Firestorm terrain (dist(h1, h2) == 1)
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[c_a as usize] = encode_cell(0, u_grunt);
        s.cells[h1 as usize] = encode_cell(1, u_flier);
        {
            let est = s.stats_for(1, u_flier);
            let sp = s.spells.as_deref_mut().unwrap();
            sp.terrains[TerrainKind::Firestorm.index()] = h2;
            sp.unit_durs[h1 as usize].apply_spell(&est, SpellId::Shield);
            sp.unit_durs[h1 as usize].apply_spell(&est, SpellId::Shield); // Ward 2!
            sp.has_any_dur = true;
        }

        let mut spec = TurnSpec::empty();
        spec.spells.use_mana_well = 1;
        assert!(spec.spells.push_disp(EnemyDisp::new(h1, h2)));
        spec.spells.cat2a_cards[0] = 1; // Stumble
        assert!(spec
            .spells
            .push_dur(DurCast::new(SpellId::WingClip, h2)));

        let r = realize(&s, &spec);
        let end = assert_legal_seq(&s, &r.actions);

        let mw_pos = r
            .actions
            .iter()
            .position(|m| matches!(m, MinionsMove::CastSpell { spell: SpellId::ManaWell, .. }))
            .expect("ManaWell must be hoisted");
        let wc_positions: Vec<usize> = r
            .actions
            .iter()
            .enumerate()
            .filter_map(|(i, m)| {
                matches!(m, MinionsMove::CastSpell { spell: SpellId::WingClip, .. }).then_some(i)
            })
            .collect();
        assert_eq!(
            wc_positions.len(),
            1,
            "Hook (f2) WingClip must be emitted ONCE (skipped at EOT)"
        );
        let wc_pos = wc_positions[0];
        let atk_pos = r
            .actions
            .iter()
            .position(|m| matches!(m, MinionsMove::Attack { from, to } if *from == c_a && *to == h1))
            .expect("Keep->Chip Attack must be emitted");
        let disp_pos = r
            .actions
            .iter()
            .position(|m| {
                matches!(
                    m,
                    MinionsMove::CastSpell2 {
                        spell: SpellId::Stumble,
                        target,
                        target2
                    } if *target == h1 && *target2 == h2
                )
            })
            .expect("Stumble displacement must be emitted");
        let first_end_phase = r
            .actions
            .iter()
            .position(|m| matches!(m, MinionsMove::EndPhase))
            .expect("must close PHASE_ATTACK");

        assert!(mw_pos < wc_pos, "ManaWell hoist must precede Hook (f2) WingClip");
        assert!(wc_pos < disp_pos, "Hook (f2) WingClip on plain h1 must precede displacement to terrain h2");
        assert!(atk_pos < disp_pos, "Keep->Chip must precede Stumble");
        assert!(disp_pos < first_end_phase, "Displacement must execute in PHASE_ATTACK before EndPhase");
        assert_eq!(end.piece_at(h2), Some((1, u_flier)));
        assert!(!end.effective_stats_at(h2).flying, "enemy flier must have WingClip applied");
    }

    #[test]
    fn w456_regression_b7_b8_b9_b10() {
        let roster = w456_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3, spd 1
        let u_flurry = Unit::slot(2); // flurry 3, def 3, spd 1
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);

        // B7a: `attack_part_combat_only` with `pcb_mode == 1` + combat spell `Fester` must NOT
        // move non-combat PCB walkers during `CombatMoves`!
        {
            let mut s = base_turn(roster, &[(SpellId::Fester, 1)], 1);
            let c_e = idx(3, 3);
            let c_pcb = idx(0, 3); // dist 3 > speed(1)+range(1) from c_e -> strictly non-combat PCB!
            let c_pcb_dst = idx(0, 4);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_e as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(c_e, 2); // 1 HP left -> Fester kills it
            s.cells[c_pcb as usize] = encode_cell(0, u_grunt);
            let mut spec = TurnSpec::empty();
            spec.spells.pcb_mode = 1;
            spec.spells.combat_cards[SpellId::Fester.index()] = 1;
            spec.targets[c_e as usize] = TARGET_KILL;
            spec.moves[c_pcb as usize] = offset_index(c_pcb, c_pcb_dst).unwrap();
            let (s_cs, acts) = attack_part_combat_only(&s, &spec)
                .expect("B7a: attack_part_combat_only must succeed");
            let _ = assert_legal_seq(&s, &acts);
            assert_eq!(
                s_cs.piece_at(c_pcb),
                Some((0, u_grunt)),
                "B7a: non-combat PCB walker must NOT move during CombatMoves"
            );
            assert!(s_cs.piece_at(c_e).is_none());
        }

        // B7c: Surviving `Fate::Stay` choke displacement in `realize` runs follow-up
        // `combat_fixpoint_step` so the blocked mover steps onto `h1`!
        {
            let mut s = base_turn(roster, &[(SpellId::Stumble, 1)], 1);
            let c_mover = idx(2, 3);
            let c_chip = idx(3, 2);
            let c_stay = idx(3, 3);
            let c_dst = idx(4, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_mover as usize] = encode_cell(0, u_grunt);
            s.cells[c_chip as usize] = encode_cell(0, u_grunt);
            s.cells[c_stay as usize] = encode_cell(1, u_grunt);
            let mut spec = TurnSpec::empty();
            spec.moves[c_mover as usize] = offset_index(c_mover, c_stay).unwrap();
            spec.spells.push_disp(EnemyDisp::new(c_stay, c_dst));
            spec.spells.cat2a_cards[0] = 1;
            let r = realize(&s, &spec);
            let end = assert_legal_seq(&s, &r.actions);
            assert_eq!(
                end.piece_at(c_stay),
                Some((0, u_grunt)),
                "B7c: follow-up fixpoint must move blocked unit onto vacated Stay hex"
            );
            assert_eq!(end.piece_at(c_dst), Some((1, u_grunt)));
        }

        // B8: `attack_pass` splits `chip(1) -> ImpendingDoom -> finish` on undamaged `SoulCatcher(1)`!
        {
            let mut s = base_turn(roster, &[(SpellId::ImpendingDoom, 1)], 2);
            let c_f = idx(3, 2);
            let c_e = idx(3, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_f as usize] = encode_cell(0, u_flurry); // flurry 3
            s.cells[c_e as usize] = encode_cell(1, u_grunt); // def 3, SC(1)
            {
                let est = s.stats_for(1, u_grunt);
                let sp = s.spells.as_deref_mut().unwrap();
                sp.unit_durs[c_e as usize].apply_spell(&est, SpellId::SoulCatcher);
                sp.has_any_dur = true;
            }
            let reinf_before = s.reinforcements[1];
            let mut spec = TurnSpec::empty();
            spec.targets[c_e as usize] = TARGET_KILL;
            spec.spells.combat_dooms = 1;
            let mut out = TurnSpec::empty();
            let mut fid = Fidelity::default();
            let mut acts = Vec::new();
            let want = [NO_CELL; NUM_CELLS];
            let fired = attack_pass(
                &mut s,
                &spec,
                &mut out,
                &mut acts,
                &mut fid,
                &want,
                0,
                false,
                [0, 0],
            );
            assert!(fired);
            assert_eq!(s.reinforcements[1], reinf_before, "B8: SC(1) must be KILLED, not bounced");
            assert_eq!(out.targets[c_e as usize], TARGET_KILL);
            assert_eq!(out.spells.combat_dooms, 1);
            assert!(acts.iter().any(|m| matches!(
                m,
                MinionsMove::CastSpell {
                    spell: SpellId::ImpendingDoom,
                    target
                } if *target == c_e
            )));
        }

        // B9: `Repeat -> Stumble` bounce accounting (2 copies in hand, `cat2a_cards == 0`) AND
        // `Trap` priority over `ForceBack` on non-lethal vs 1-HP targets!
        {
            let mut s = base_turn(
                roster,
                &[(SpellId::Stumble, 2), (SpellId::Repeat, 1)],
                2,
            );
            let h1 = idx(3, 3);
            let h2 = idx(4, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[h1 as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(h1, 1);
            let mut spec = TurnSpec::empty();
            spec.spells.push_disp(EnemyDisp::new(h1, h2));
            spec.spells.repeat_spent = 1;
            spec.spells.push_repeat_bounced(SpellId::Stumble);
            let r = realize(&s, &spec);
            let _ = assert_legal_seq(&s, &r.actions);
            assert_eq!(r.spec.spells.repeat_spent, 1, "B9: Repeat bounce must record repeat_spent");
            assert_eq!(
                r.spec.spells.cat2a_cards[0], 0,
                "B9: bounced Stumble must NOT increment cat2a_cards"
            );

            // B9 Trap priority: e_A (rem_hp = 2, Trap legal) & e_B (rem_hp = 1, Trap illegal).
            let mut s2 = base_turn(
                roster,
                &[(SpellId::ForceBack, 1), (SpellId::Trap, 1)],
                2,
            );
            let e_a = idx(3, 3);
            let dst_a = idx(4, 3);
            let e_b = idx(3, 5);
            let dst_b = idx(4, 5);
            s2.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s2.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s2.cells[e_a as usize] = encode_cell(1, u_grunt);
            s2.set_damage_on(e_a, 1); // rem_hp = 2 -> Trap legal!
            s2.cells[e_b as usize] = encode_cell(1, u_grunt);
            s2.set_damage_on(e_b, 2); // rem_hp = 1 -> Trap illegal, ForceBack legal!
            let mut spec2 = TurnSpec::empty();
            spec2.spells.push_disp(EnemyDisp::new(e_a, dst_a));
            spec2.spells.push_disp(EnemyDisp::new(e_b, dst_b));
            spec2.spells.cat2a_cards[2] = 1; // ForceBack
            spec2.spells.cat2a_cards[4] = 1; // Trap
            let r2 = realize(&s2, &spec2);
            let end2 = assert_legal_seq(&s2, &r2.actions);
            assert_eq!(end2.piece_at(dst_a), Some((1, u_grunt)), "B9: e_a must displace via Trap");
            assert_eq!(end2.piece_at(dst_b), Some((1, u_grunt)), "B9: e_b must displace via ForceBack");
        }

        // B10: `TurnSpec::from_play` filters dead-enemy `disps` AND marks pre-disp terrain `must_be_cs`!
        {
            let mut s = base_turn(
                roster,
                &[(SpellId::Stumble, 1), (SpellId::Normalize, 1)],
                2,
            );
            let c_a = idx(5, 3);
            let h1 = idx(3, 3);
            let h2 = idx(4, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_a as usize] = encode_cell(0, u_flurry); // flurry 3 adj to h2
            s.cells[h1 as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(h1, 1); // 2 HP left
            s.spells.as_deref_mut().unwrap().terrains[TerrainKind::Firestorm.index()] = h2;
            let seq = vec![
                MinionsMove::CastSpell {
                    spell: SpellId::Normalize,
                    target: h2,
                },
                MinionsMove::CastSpell2 {
                    spell: SpellId::Stumble,
                    target: h1,
                    target2: h2,
                },
                MinionsMove::Attack { from: c_a, to: h2 },
                MinionsMove::EndPhase,
                MinionsMove::EndPhase,
            ];
            let _ = assert_legal_seq(&s, &seq);
            let mut it = seq.into_iter();
            let rec = TurnSpec::from_play(&s, |_| it.next());
            assert_eq!(rec.targets[h1 as usize], TARGET_KILL);
            assert!(
                rec.spells.disps_slice().is_empty(),
                "B10: killed enemy's Stumble must be filtered out of spec.spells.disps"
            );
            assert_eq!(
                rec.spells.cs_terrain_ops_slice().len(),
                1,
                "B10: pre-displacement Normalize must be bucketed into cs_terrain_ops"
            );
        }
    }

    #[test]
    fn w456_regression_n2_n3() {
        let roster = w456_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3, spd 1
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);

        // N2: `realize_combat_with_cspell` with `pcb_mode == 1` + `cs_terrain_op` relocation +
        // `ManaWell` hoist must preserve relocator-anchor unit moves (not wipe them to `k: 0`)!
        {
            let mut s = base_turn(
                roster,
                &[(SpellId::ManaWell, 1), (SpellId::Firestorm, 1), (SpellId::Fester, 1)],
                1,
            );
            s.water = 0;
            s.graveyards = 0;
            let c_rel = idx(0, 3); // relocator far from c_e, moves to anchor c_anc = (1,3)
            let c_anc = idx(1, 3);
            let c_t_dst = idx(1, 4); // adj to c_anc!
            let c_e = idx(5, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_rel as usize] = encode_cell(0, u_grunt);
            s.cells[c_e as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(c_e, 2); // 1 HP left -> Fester kills
            let mut spec = TurnSpec::empty();
            spec.spells.pcb_mode = 1;
            spec.spells.use_mana_well = 1;
            spec.spells.combat_cards[SpellId::Fester.index()] = 1;
            spec.targets[c_e as usize] = TARGET_KILL;
            spec.moves[c_rel as usize] = offset_index(c_rel, c_anc).unwrap();
            assert!(spec.spells.push_cs_terrain_op(TerrainOp::new(
                TerrainKind::Firestorm,
                TERRAIN_OP_SPELL,
                c_t_dst,
                c_anc,
            )));
            let (s_cs, acts) = realize_combat_with_cspell(&s, &spec)
                .expect("N2: realize_combat_with_cspell must succeed");
            let _ = assert_legal_seq(&s, &acts);
            assert_eq!(
                s_cs.piece_at(c_anc),
                Some((0, u_grunt)),
                "N2: relocator anchor unit must reach c_anc (not be pinned to k:0)"
            );
            assert_eq!(s_cs.terrain_at(c_t_dst), Some(TerrainKind::Firestorm));
            assert!(s_cs.piece_at(c_e).is_none());
        }

        // N3a & N3c: Non-combat `Repeat -> Stumble` and `WildCard` used exclusively by `disps`
        // must NOT trigger `wants_combat_spells` or steal `Repeat`/`WildCard` in combat!
        {
            let mut s = base_turn(
                roster,
                &[
                    (SpellId::Fester, 1),
                    (SpellId::Stumble, 1),
                    (SpellId::Repeat, 1),
                ],
                2,
            );
            let c_a = idx(2, 3);
            let c_e1 = idx(3, 3); // 1 HP left -> c_a kills without spells!
            let h1 = idx(3, 5);
            let h2 = idx(4, 5);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_a as usize] = encode_cell(0, u_grunt);
            s.cells[c_e1 as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(c_e1, 2);
            s.cells[h1 as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(h1, 1);

            let mut spec = TurnSpec::empty();
            spec.targets[c_e1 as usize] = TARGET_KILL;
            spec.spells.push_disp(EnemyDisp::new(h1, h2));
            spec.spells.repeat_spent = 1;
            spec.spells.push_repeat_bounced(SpellId::Stumble);
            assert!(
                !wants_combat_spells(&spec.spells),
                "N3a: post-combat Repeat->Stumble must not trigger wants_combat_spells"
            );
            let r = realize(&s, &spec);
            let end = assert_legal_seq(&s, &r.actions);
            assert!(end.piece_at(c_e1).is_none());
            assert_eq!(end.piece_at(h2), Some((1, u_grunt)));
            assert!(
                !r.actions.iter().any(|m| matches!(
                    m,
                    MinionsMove::CastSpell {
                        spell: SpellId::Fester,
                        ..
                    }
                )),
                "N3a: Fester must NOT be cast when Repeat belongs to Stumble"
            );

            // N3c: WildCard exclusively accounted for by `disps` (`n_disps == 1`) must not trigger combat SAT.
            let mut sp_wc = TurnSpec::empty();
            sp_wc.spells.push_disp(EnemyDisp::new(h1, h2));
            sp_wc.spells.cat2a_cards[3] = 1; // WildCard
            assert!(
                !wants_combat_spells(&sp_wc.spells),
                "N3c: WildCard belonging to disp must not trigger wants_combat_spells"
            );
        }

        // N3b: `Repeat -> ManaWell` hoisted in `realize_combat_with_cspell` + `[Dismember: 1]`
        // combat spell must pick `[Dismember: 1]` (not a wrong card due to un-decremented repeat_spent)!
        {
            let mut s = base_turn(
                roster,
                &[
                    (SpellId::ManaWell, 1),
                    (SpellId::Repeat, 1),
                    (SpellId::Dismember, 1),
                    (SpellId::Fester, 1),
                ],
                1,
            );
            let c_e = idx(3, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_e as usize] = encode_cell(1, u_grunt); // def 3
            s.set_damage_on(c_e, 2); // 1 HP left: both Fester and Dismember kill
            let mut spec = TurnSpec::empty();
            spec.targets[c_e as usize] = TARGET_KILL;
            spec.spells.use_mana_well = 1;
            spec.spells.repeat_spent = 1;
            spec.spells.push_repeat_bounced(SpellId::ManaWell);
            spec.spells.combat_cards[SpellId::Dismember.index()] = 1;
            let (s_after, acts) = realize_combat_with_cspell(&s, &spec)
                .expect("N3b: realize_combat_with_cspell must succeed");
            let _ = assert_legal_seq(&s, &acts);
            assert!(s_after.piece_at(c_e).is_none());
            assert!(
                acts.iter().any(|m| matches!(
                    m,
                    MinionsMove::CastSpell {
                        spell: SpellId::Dismember,
                        ..
                    }
                )),
                "N3b: must cast declared Dismember (not Fester) after Repeat->ManaWell hoist"
            );
        }

        // N3d: `chip_enemy_preferring` probe guard prevents killing a `TARGET_STAY` enemy when
        // `crit_stacks[target] > 0` doubles chip damage to lethal!
        {
            let mut s = base_turn(roster, &[(SpellId::Stumble, 1)], 1);
            let c_a = idx(2, 3);
            let c_e = idx(3, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_a as usize] = encode_cell(0, u_grunt); // atk 1
            s.cells[c_e as usize] = encode_cell(1, u_grunt); // def 3
            // Set 1 stack of CriticalHit + def reduced to 2 via Attack=1*2=2 -> lethal!
            // Actually u_grunt has def 3; with crit_stacks = 2, 1 * 4 = 4 >= 3 (lethal!).
            s.spells.as_deref_mut().unwrap().crit_stacks[c_e as usize] = 2;
            let mut acts = Vec::new();
            chip_enemy_preferring(&mut s, c_e, bit(c_a), &mut acts);
            assert_eq!(
                s.piece_at(c_e),
                Some((1, u_grunt)),
                "N3d: chip_enemy_preferring must NOT kill a TARGET_STAY enemy via crit_stacks!"
            );
        }
    }

    #[test]
    fn attack_part_combat_only_skips_cold_pure_sat_on_combat_spell_board() {
        clear_sat_lru_caches();
        let roster = w456_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3, spd 1
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);

        // 1. On a `has_combat_spells` board where pure-unit DP escalates (`nf > MAX_UNITS`) and
        //    combat spells are needed (`2x Fester` + 1 atk = 3 dmg), `attack_part_combat_only`
        //    MUST NOT build a cold `PURE_SAT_CACHE` (`TurnSat::new`) solver before
        //    `spell_sat_complete`!
        let mut s = base_turn(roster, &[(SpellId::Fester, 2)], 2);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        // Place `MAX_UNITS + 1` friends so `ParsedQuery::exceeded_unit_cap` forces `try_solve_direct`
        // to return `EscalateToSat`, testing the cold-SAT gate directly!
        let f_atk = idx(3, 3);
        let e_tgt = idx(3, 4);
        s.cells[f_atk as usize] = encode_cell(0, u_grunt);
        s.cells[e_tgt as usize] = encode_cell(1, u_grunt); // def 3: 2x Fester (2) + atk 1 = 3 kills!
        // Add `MAX_UNITS - 1` stationary friends away from `e_tgt` so `nf = MAX_UNITS + 1` -> direct DP escalates!
        let need_extra = MAX_UNITS - 1;
        let mut extra = 0usize;
        for c in 0..NUM_CELLS as u8 {
            if s.cells[c as usize] == 0 && dist(c, e_tgt) >= 2 && extra < need_extra {
                s.cells[c as usize] = encode_cell(0, u_grunt);
                extra += 1;
            }
        }
        assert_eq!(extra, need_extra);
        let mut spec = TurnSpec::empty();
        for c in 0..NUM_CELLS {
            if let Some((0, _)) = s.piece_at(c as u8) {
                spec.moves[c] = 0;
            }
        }
        spec.targets[e_tgt as usize] = TARGET_KILL;

        let builds_before = sat_solver_builds();
        let (s_cs, acts) = attack_part_combat_only(&s, &spec)
            .expect("Fix 2E: attack_part_combat_only must realize via spell SAT");
        let _ = assert_legal_seq(&s, &acts);
        assert!(s_cs.piece_at(e_tgt).is_none());
        assert!(
            !has_cached_pure_sat(&s),
            "Fix 2E: must NOT build cold TurnSat::new on has_combat_spells board!"
        );
        assert_eq!(
            sat_solver_builds() - builds_before,
            1,
            "Fix 2E: expected exactly 1 TurnSat build (spell SAT only, 0 pure SAT builds)"
        );

        // 2. On a 0-spell `spells_enabled` board where fast realization falls short,
        //    `attack_part_combat_only` routes through `try_solve_direct` with 0 CaDiCaL builds!
        clear_sat_lru_caches();
        let mut s0 = base_turn(roster, &[], 0);
        let f1 = idx(3, 3);
        let e1 = idx(3, 4);
        s0.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s0.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s0.cells[f1 as usize] = encode_cell(0, u_grunt); // atk 1
        s0.cells[e1 as usize] = encode_cell(1, u_grunt); // def 3: impossible without spells
        let mut sp0 = TurnSpec::empty();
        sp0.moves[n0 as usize] = 0;
        sp0.moves[f1 as usize] = 0;
        sp0.targets[e1 as usize] = TARGET_KILL;
        let b0 = sat_solver_builds();
        assert!(
            attack_part_combat_only(&s0, &sp0).is_err(),
            "0-spell impossible kill must fail"
        );
        assert_eq!(
            sat_solver_builds(),
            b0,
            "Fix 2E: 0-spell refute in realize_combat_with_pure_sat must use try_solve_direct (0 CaDiCaL builds)"
        );
    }

    #[test]
    fn w33_t2_combat_terrain_reloc_schedule_fallback_regression() {
        let roster = w456_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3, spd 1
        let u_flier = Unit::slot(1); // atk 1, def 4, spd 2, flying
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);

        // Case 1 (Stage 2a — post-combat `Stage::CombatSpells` relocation after combat spell `Fester`
        // kills an enemy on `c_dst`, WITH a non-combat `NO_MOVE` PCB unit on board):
        // - `realize_combat_with_cspell` MUST still return `Err("combat terrain relocation schedule failed")`
        //   (proving `steps.rs` calls to `realize_combat_with_cspell` are 100% unchanged!).
        // - `realize_pcb_turn` MUST succeed via `realize_pcb_combat_cspell_fallback`, replay 100%
        //   legally, place `Firestorm` at `c_dst`, preserve declared kill, AND leave the `NO_MOVE`
        //   PCB unit completely untouched on its hex!
        {
            let mut s = base_turn(
                roster,
                &[(SpellId::Fester, 1), (SpellId::Firestorm, 1)],
                4,
            );
            s.water = 0;
            s.graveyards = 0;
            let c_anc = idx(2, 3);
            let c_dst = idx(3, 3); // enemy stands here (1 HP left, killed by Fester)
            let c_pcb = idx(0, 4); // non-combat `NO_MOVE` PCB unit: MUST NOT MOVE!
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_anc as usize] = encode_cell(0, u_grunt);
            s.cells[c_pcb as usize] = encode_cell(0, u_grunt);
            s.cells[c_dst as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(c_dst, 2); // 1 HP left -> Fester kills it (c_anc is exhausted!)
            s.pstate[c_anc as usize] |= ATTACKED | MOVED;
            let mut spec = TurnSpec::empty();
            spec.spells.pcb_mode = 1;
            spec.spells.combat_cards[SpellId::Fester.index()] = 1;
            spec.targets[c_dst as usize] = TARGET_KILL;
            spec.moves[n0 as usize] = 0;
            spec.moves[c_anc as usize] = 0;
            // `spec.moves[c_pcb]` is `NO_MOVE` -> must stay untouched!
            spec.spawns[c_anc as usize] = u_grunt.0;
            spec.spawns[c_pcb as usize] = u_grunt.0;
            assert!(spec.spells.push_cs_terrain_op(TerrainOp::new(
                TerrainKind::Firestorm,
                TERRAIN_OP_SPELL,
                c_dst,
                c_anc,
            )));
            assert!(
                realize_combat_with_cspell(&s, &spec).is_err(),
                "Case 1 precondition: realize_combat_with_cspell stays unchanged and returns Err"
            );
            let (s_cs, c_acts) = realize_pcb_combat_cspell_fallback(&s, &spec)
                .expect("Case 1: realize_pcb_combat_cspell_fallback must succeed via Stage 2a");
            let _ = assert_legal_seq(&s, &c_acts);
            assert_eq!(s_cs.terrain_at(c_dst), Some(TerrainKind::Firestorm));
            assert!(s_cs.piece_at(c_dst).is_none(), "declared enemy kill must be preserved");
            assert_eq!(s_cs.piece_at(c_pcb), Some((0, u_grunt)), "NO_MOVE PCB unit must stay put");
            assert_eq!(s_cs.pstate[c_pcb as usize] & (MOVED | ATTACKED), 0, "NO_MOVE PCB unit must stay unmoved");

            let full_acts = realize_pcb_turn(&s, &spec)
                .expect("Case 1: full realize_pcb_turn must succeed end-to-end");
            let end_full = assert_legal_seq(&s, &full_acts);
            assert_eq!(end_full.terrain_at(c_dst), Some(TerrainKind::Firestorm));
            assert!(end_full.piece_at(c_dst).is_none());
            assert_eq!(end_full.piece_at(c_pcb), Some((0, u_grunt)));
        }

        // Case 2 (Stage 1 + Stage 2b — mixed `(pre_op, post_op)` with 2 relocations):
        // - Pre-combat `Whirlwind` clears `idx(3, 3)` so flier moves `idx(2, 3) -> idx(4, 3)` and kills `idx(5, 3)`.
        // - Combat spell `Fester` kills enemy on `idx(1, 5)` (which is `c_fs_dst`, adj to `c_anc2 = idx(1, 4)`).
        // - Post-combat `Firestorm` places on `idx(1, 5)` after `Fester` vacates it.
        // - Non-combat `NO_MOVE` PCB unit at `idx(0, 5)` stays untouched!
        {
            let mut s = base_turn(
                roster,
                &[
                    (SpellId::Whirlwind, 1),
                    (SpellId::Firestorm, 1),
                    (SpellId::Fester, 1),
                ],
                6,
            );
            s.water = 0;
            s.graveyards = 0;
            let c_anc1 = idx(0, 2);
            let c_ww_old = idx(3, 3);
            let c_ww_new = idx(0, 3); // adj to c_anc1
            let c_flier_from = idx(2, 3);
            let c_flier_to = idx(4, 3);
            let c_e1 = idx(5, 3);
            let c_anc2 = idx(1, 4);
            let c_fs_dst = idx(1, 5); // enemy e2 stands here, killed ONLY by Fester!
            let c_pcb = idx(0, 8); // far non-combat NO_MOVE PCB unit!
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_anc1 as usize] = encode_cell(0, u_grunt);
            s.cells[c_flier_from as usize] = encode_cell(0, u_flier);
            s.cells[c_anc2 as usize] = encode_cell(0, u_grunt);
            s.cells[c_pcb as usize] = encode_cell(0, u_grunt);
            s.cells[c_e1 as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(c_e1, 2); // 1 HP -> flier kills from c_flier_to
            s.cells[c_fs_dst as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(c_fs_dst, 2); // 1 HP -> Fester kills (c_anc2 exhausted!)
            s.pstate[c_anc2 as usize] |= ATTACKED | MOVED;
            if let Some(sp) = s.spells.as_deref_mut() {
                sp.terrains[TerrainKind::Whirlwind.index()] = c_ww_old;
                sp.refresh_has_any_dur();
            }
            let mut spec = TurnSpec::empty();
            spec.spells.pcb_mode = 1;
            spec.spells.combat_cards[SpellId::Fester.index()] = 1;
            spec.targets[c_e1 as usize] = TARGET_KILL;
            spec.targets[c_fs_dst as usize] = TARGET_KILL;
            spec.moves[n0 as usize] = 0;
            spec.moves[c_flier_from as usize] = offset_index(c_flier_from, c_flier_to).unwrap();
            spec.moves[c_anc1 as usize] = 0;
            spec.moves[c_anc2 as usize] = 0;
            spec.spawns[c_anc1 as usize] = u_grunt.0;
            spec.spawns[c_flier_to as usize] = u_flier.0;
            spec.spawns[c_anc2 as usize] = u_grunt.0;
            spec.spawns[c_pcb as usize] = u_grunt.0;
            assert!(spec.spells.push_cs_terrain_op(TerrainOp::new(
                TerrainKind::Whirlwind,
                TERRAIN_OP_SPELL,
                c_ww_new,
                c_anc1,
            )));
            assert!(spec.spells.push_cs_terrain_op(TerrainOp::new(
                TerrainKind::Firestorm,
                TERRAIN_OP_SPELL,
                c_fs_dst,
                c_anc2,
            )));
            assert!(
                realize_combat_with_cspell(&s, &spec).is_err(),
                "Case 2 precondition: realize_combat_with_cspell stays unchanged and returns Err"
            );
            let full_acts = realize_pcb_turn(&s, &spec)
                .expect("Case 2: realize_pcb_turn mixed (pre, post) fallback must succeed");
            let end_full = assert_legal_seq(&s, &full_acts);
            assert_eq!(end_full.terrain_at(c_ww_new), Some(TerrainKind::Whirlwind));
            assert_eq!(end_full.terrain_at(c_fs_dst), Some(TerrainKind::Firestorm));
            assert!(end_full.piece_at(c_e1).is_none());
            assert!(end_full.piece_at(c_fs_dst).is_none());
            assert_eq!(end_full.piece_at(c_flier_to), Some((0, u_flier)));
            assert_eq!(end_full.piece_at(c_pcb), Some((0, u_grunt)));
        }

        // Case 3 (Strict pin guard): when a non-combat `NO_MOVE` PCB unit sits directly on a
        // combat mover's declared destination, `realize_pcb_combat_cspell_fallback` MUST REFUSE
        // to move the `NO_MOVE` PCB unit (preserving exact `PcbCtx` invariants!) and finish
        // quickly within the bounded `<= 16` solve cap!
        {
            let mut s = base_turn(
                roster,
                &[
                    (SpellId::Whirlwind, 1),
                    (SpellId::Firestorm, 1),
                    (SpellId::Flood, 1),
                ],
                6,
            );
            s.water = 0;
            s.graveyards = 0;
            let c_anc = idx(1, 3);
            let c_flier_from = idx(2, 3);
            let c_flier_to = idx(4, 3);
            let c_e = idx(5, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_anc as usize] = encode_cell(0, u_grunt);
            s.cells[c_flier_from as usize] = encode_cell(0, u_flier);
            s.cells[c_flier_to as usize] = encode_cell(0, u_grunt); // NO_MOVE PCB blocker!
            s.cells[c_e as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(c_e, 2);
            if let Some(sp) = s.spells.as_deref_mut() {
                sp.terrains[TerrainKind::Whirlwind.index()] = idx(3, 3);
                sp.refresh_has_any_dur();
            }
            let mut spec = TurnSpec::empty();
            spec.spells.pcb_mode = 1;
            spec.targets[c_e as usize] = TARGET_KILL;
            spec.moves[c_flier_from as usize] = offset_index(c_flier_from, c_flier_to).unwrap();
            spec.moves[c_anc as usize] = 0;
            assert!(spec.spells.push_cs_terrain_op(TerrainOp::new(
                TerrainKind::Whirlwind,
                TERRAIN_OP_SPELL,
                idx(1, 4),
                c_anc,
            )));
            assert!(spec.spells.push_cs_terrain_op(TerrainOp::new(
                TerrainKind::Firestorm,
                TERRAIN_OP_SPELL,
                idx(1, 2),
                c_anc,
            )));
            assert!(spec.spells.push_cs_terrain_op(TerrainOp::new(
                TerrainKind::Flood,
                TERRAIN_OP_SPELL,
                idx(0, 3),
                c_anc,
            )));
            let t0 = Instant::now();
            let res = realize_pcb_combat_cspell_fallback(&s, &spec);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!("[w33_t2_pcb_cspell_fallback_bounded_fail] 3-reloc impossible fail in {ms:.2}ms");
            assert!(
                res.is_err(),
                "Case 3: fallback must NEVER move a pcb_mode==1 NO_MOVE unit to satisfy combat"
            );
            assert!(
                ms < 500.0,
                "Case 3: bounded fallback must fail quickly (< 500ms), took {ms:.2}ms"
            );
        }
    }

    fn decode_hex_state(hex: &str) -> MinionsState {
        let mut bytes = Vec::with_capacity(hex.len() / 2);
        let raw = hex.as_bytes();
        let mut i = 0usize;
        while i + 1 < raw.len() {
            let hi = (raw[i] as char).to_digit(16).expect("hex hi") as u8;
            let lo = (raw[i + 1] as char).to_digit(16).expect("hex lo") as u8;
            bytes.push((hi << 4) | lo);
            i += 2;
        }
        Minions::decode_state(&bytes).expect("decode_state")
    }

    /// Wave-34 Track 3 regression for ALL residual H2H `/plan` aborts (`#1339` Bug 1A & 1B):
    /// 1. Exact Pair 20 Turn 2 (`openings40.jsonl` `turns=0` deterministic crash): `NO_MOVE`
    ///    Zombie at `21` anchors `Flood` (`op.anchor = 21`) during `Stage::CombatSpells`, then
    ///    vacates in `Stage::PostCombatBoard` while non-combat `terrain` Necro walks `22 -> 21`.
    /// 2. Exact Pair 29 Turn 3 (`openings40.jsonl` `turns=1` & `turns=4` crashes, canonicalized
    ///    from side 1):
    ///    - Bug 1A: `NO_MOVE` friend anchors `SpawnTerrain`, non-combat Necro walks onto anchor in PCB.
    ///    - Bug 1B: stationary non-combat Necro (`spec.moves[necro] == 0`) anchors `SpawnTerrain`
    ///      (`op.anchor == necro`) -> must NOT flip `necro_in_combat = true`!
    /// 3. Condition (c) non-Necro guard + `midturnInst` genuine relocator preservation.
    #[test]
    fn w34_t3_pair20_pair29_cspell_relocator_pcb_regression() {
        // ── Case 1: Exact Pair 20 Turn 2 (`openings40.jsonl` pair=20, side=0, terrain necro at 22,
        //    NO_MOVE Zombies at 21, 32, Flood in hand[0], combat_core_masks == 0). ──
        const PAIR20_T0_HEX: &str = concat!(
            "00000002000000000000000000000200000000000002010000000000000000000202000000000000",
            "0002000000000000000000000000000000001c00000000000000261b0000000000001c001c001c00",
            "00000000001c000000000000000000001c0000000000000000000000000000000000000000000000",
            "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
            "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
            "08000500010000000000000000000200020002000200020002000000020016000000000a00040200",
            "0200040004020005000000a084000440801020000210520000000034000000010000000000000000",
            "000000000000000000000000000000000000000000000000000000000000000000021a0200021a02",
            "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
            "00000000000000000000000000000000000502010104024c00000000000000000001010301030140",
            "00030102010402400000000000000000000000000000000000000000000000000000000000000000",
            "000104010103004c4400000000000000000000000000000000000000000000000000000000000000",
            "000000000000000000000000000000000000000000000000000000000000000000000a0101000079",
            "f002000a0f01010000590002008004080201ffffffffff3f0000e41dba845e9f4d3c000000000101",
            "12080a020a02020202020902020202020202010201020a0102020201020a02020202010202010202",
            "02020202010202020000000000000000000000000000000001000000000100000000000000000000",
            "00000000000000000000000000000000000000000000000000000000000000000000000000000001",
            "00000000000001000000000000000000000000000000000000000000000000000000000000000000",
            "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
            "00000000000000000000000000000000000000000001000000000000000000000000000000000000",
            "00000000000000000000000000000000000000000000000000000000000000000000010000000000",
            "ff170c0d0000"
        );
        let p20 = decode_hex_state(PAIR20_T0_HEX);
        assert_eq!(p20.side, 0);
        let p20_necro = 22u8;
        let p20_z = 21u8;
        assert!(p20
            .piece_at(p20_necro)
            .is_some_and(|(sd, u)| sd == 0 && p20.stats_for(sd, u).necromancer));
        assert_eq!(p20.piece_at(p20_z), Some((0, Unit::ZOMBIE)));
        let (terr_op20, terr_kind20, terr_dst20) = (0..NUM_CELLS as u8)
            .find_map(|c| {
                if dist(p20_z, c) != 1 || c == p20_necro || !p20.is_empty_plain(c) {
                    return None;
                }
                for kind in [
                    TerrainKind::Earthquake,
                    TerrainKind::Firestorm,
                    TerrainKind::Flood,
                    TerrainKind::Whirlwind,
                ] {
                    for op_tag in [TERRAIN_OP_SPELL, TERRAIN_OP_TERRAFORM, TERRAIN_OP_NATIVE] {
                        let op = TerrainOp::new(kind, op_tag, c, p20_z);
                        if let Ok(mv) = terrain_op_to_move(op) {
                            if Minions::is_legal(&p20, &mv) {
                                return Some((op, kind, c));
                            }
                        }
                    }
                }
                None
            })
            .expect("valid legal terrain op adjacent to Zombie 21");
        let z_vacate = (0..NUM_CELLS as u8)
            .find(|&c| {
                dist(p20_z, c) == 1
                    && c != p20_necro
                    && c != terr_dst20
                    && p20.is_empty_plain(c)
            })
            .expect("valid PCB vacate hex for Zombie 21");
        let mut spec20 = TurnSpec::empty();
        spec20.spells.pcb_mode = 1;
        spec20.moves[p20_necro as usize] = offset_index(p20_necro, p20_z).unwrap();
        // Record final non-Necro friendly board in `spec20.spawns`: Zombie 21 moves to `z_vacate`,
        // all other non-Necro friends remain in place.
        for f in cells(p20.side_bb(0)) {
            if f == p20_necro {
                continue;
            }
            let (_, u) = p20.piece_at(f).unwrap();
            let dst = if f == p20_z { z_vacate } else { f };
            spec20.spawns[dst as usize] = u.0;
        }
        assert!(spec20.spells.push_cs_terrain_op(terr_op20));
        let (cm_core20, ccd_core20, _, _) = combat_core_masks(&p20, &spec20);
        let (cm_rel20, ccd_rel20) = combat_mask_with_cspell_relocators(&p20, &spec20);
        assert_eq!(cm_core20, 0);
        assert_eq!(
            (cm_rel20, ccd_rel20),
            (cm_core20, ccd_core20),
            "Pair 20 Bug 1A: non-combat Necro PCB walk 22->21 must NOT be promoted into combat_mask"
        );
        let acts20 = realize_pcb_turn(&p20, &spec20)
            .expect("Pair 20 Turn 2 realize_pcb_turn must succeed with 0 aborts");
        let end20 = assert_legal_seq(&p20, &acts20);
        assert_eq!(end20.terrain_at(terr_dst20), Some(terr_kind20));
        assert!(end20
            .piece_at(p20_z)
            .is_some_and(|(sd, u)| sd == 0 && end20.stats_for(sd, u).necromancer));

        // ── Case 2: Exact Pair 29 Turn 3 (`openings40.jsonl` pair=29, side=1 terrain necro). ──
        const PAIR29_T1_HEX: &str = concat!(
            "00020002000000000000000000000000000000000000020202000000000000000201000000000000",
            "00000200000000000000000200000000001c0000020000000000001b1c1c000000001c1c1c000000",
            "0000000000001c001c00000000000000000000000000000000000000000000000000000000000000",
            "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
            "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
            "0500080000000000000000000000fafffafffafffafffaffffff0100030023000000000a01080000",
            "0400002008010a00000000000001046e420401040020400000000034000000010000000000000000",
            "000000000000000000000000000000000000000000000000000000000000000000ca008100c20880",
            "00000000000000000001010103050340000000000000000000000000000000000000070201040160",
            "00000101020402600200000000000000000000000000000000000000000000000001050201040240",
            "00000000000000000000000000000000000000000000000000000000000000000002010102040340",
            "84000000000000000000000000000000000000000000000000000000000000000000000000000000",
            "000000000000000000040402010502480500000000000000000000000000000000030f010100007d",
            "010200000a0101000079f002001080080201ffffffffff3f00006b759d48f912adcd000000000201",
            "222b0a010902020202020902020202020202010201020a0201010202020902020202020201020202",
            "02020202020102020001000000000000000000000000000000000000000000010000000000000000",
            "00000000000000000000000000000000000000000000010000000000000000000100000000000000",
            "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
            "00000000000000010000000000000000000000000000000000000000000000000000000000000000",
            "00000100000000000100000000000000000000000000000000000000000000000000010000000000",
            "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
            "ffff4d3a0000"
        );
        let p29_raw = decode_hex_state(PAIR29_T1_HEX);
        assert_eq!(p29_raw.side, 1);
        let p29 = p29_raw.rotated();
        assert_eq!(p29.side, 0);
        let p29_necro = cells(p29.side_bb(0))
            .find(|&c| {
                p29.piece_at(c)
                    .is_some_and(|(sd, u)| p29.stats_for(sd, u).necromancer)
            })
            .expect("Pair 29 terrain necro");
        // Subcase 2A (`turns=1` Bug 1A): `NO_MOVE` friend `p29_adj_friend` anchors a terrain
        // spell (`Earthquake` in hand on Pair 29 Turn 3), then vacates in PCB while non-combat
        // `terrain` Necro walks `p29_necro -> p29_adj_friend`.
        let (p29_adj_friend, p29_terr_op, p29_terr_kind, p29_terr_dst, p29_vacate) =
            cells(p29.side_bb(0))
                .find_map(|f| {
                    if f == p29_necro || dist(p29_necro, f) != 1 {
                        return None;
                    }
                    let (op, kind, dst) = (0..NUM_CELLS as u8).find_map(|c| {
                        if dist(f, c) != 1 || c == p29_necro || !p29.is_empty_plain(c) {
                            return None;
                        }
                        for kind in [
                            TerrainKind::Earthquake,
                            TerrainKind::Firestorm,
                            TerrainKind::Flood,
                            TerrainKind::Whirlwind,
                        ] {
                            for op_tag in [TERRAIN_OP_SPELL, TERRAIN_OP_TERRAFORM, TERRAIN_OP_NATIVE]
                            {
                                let op = TerrainOp::new(kind, op_tag, c, f);
                                if let Ok(mv) = terrain_op_to_move(op) {
                                    if Minions::is_legal(&p29, &mv) {
                                        return Some((op, kind, c));
                                    }
                                }
                            }
                        }
                        None
                    })?;
                    let vac = (0..NUM_CELLS as u8).find(|&c| {
                        dist(f, c) == 1
                            && c != p29_necro
                            && c != dst
                            && p29.is_empty_plain(c)
                            && Minions::is_legal(&p29, &MinionsMove::Move { from: f, to: c })
                    })?;
                    Some((f, op, kind, dst, vac))
                })
                .expect("Pair 29 legal terrain op adj to friend with valid vacate hex");
        let mut spec29a = TurnSpec::empty();
        spec29a.spells.pcb_mode = 1;
        spec29a.moves[p29_necro as usize] = offset_index(p29_necro, p29_adj_friend).unwrap();
        for f in cells(p29.side_bb(0)) {
            if f == p29_necro {
                continue;
            }
            let (_, u) = p29.piece_at(f).unwrap();
            let dst = if f == p29_adj_friend { p29_vacate } else { f };
            spec29a.spawns[dst as usize] = u.0;
        }
        assert!(spec29a.spells.push_cs_terrain_op(p29_terr_op));
        let (cm_core29a, ccd_core29a, _, _) = combat_core_masks(&p29, &spec29a);
        let (cm_rel29a, ccd_rel29a) = combat_mask_with_cspell_relocators(&p29, &spec29a);
        assert_eq!(
            (cm_rel29a, ccd_rel29a),
            (cm_core29a, ccd_core29a),
            "Pair 29 Bug 1A: non-combat Necro PCB walk must NOT be promoted into combat_mask"
        );
        let acts29a = realize_pcb_turn(&p29, &spec29a)
            .expect("Pair 29 Bug 1A realize_pcb_turn must succeed with 0 aborts");
        let end29a = assert_legal_seq(&p29, &acts29a);
        assert_eq!(end29a.terrain_at(p29_terr_dst), Some(p29_terr_kind));

        // Subcase 2B (`turns=4` Bug 1B): stationary non-combat `terrain` Necro (`moves[necro] == 0`)
        // anchors native `SpawnTerrain(Firestorm)` (`op.anchor == p29_necro`).
        // Clear preexisting terrains on a clone of `p29` so an adjacent plain hex is open for
        // `SpawnTerrain` (as on Turn 4 after terrains move/normalize).
        // Must NOT promote `p29_necro` into `committed_combat_dests`, so `PcbCtx::new` keeps
        // `necro_in_combat == false` matching `steps.rs:4300`!
        let mut p29b = p29.clone();
        if let Some(sp) = p29b.spells.as_deref_mut() {
            sp.terrains = [NO_CELL; NUM_TERRAINS];
        }
        let p29_necro_terr_dst = (0..NUM_CELLS as u8)
            .find(|&c| {
                dist(p29_necro, c) == 1
                    && p29b.is_empty_plain(c)
                    && terrain_op_to_move(TerrainOp::new(
                        TerrainKind::Firestorm,
                        TERRAIN_OP_NATIVE,
                        c,
                        p29_necro,
                    ))
                    .is_ok_and(|mv| Minions::is_legal(&p29b, &mv))
            })
            .expect("Pair 29 Firestorm dst adj to necro");
        let mut spec29b = TurnSpec::empty();
        spec29b.spells.pcb_mode = 1;
        spec29b.moves[p29_necro as usize] = 0;
        for f in cells(p29b.side_bb(0)) {
            if f == p29_necro {
                continue;
            }
            let (_, u) = p29b.piece_at(f).unwrap();
            spec29b.spawns[f as usize] = u.0;
        }
        assert!(spec29b.spells.push_cs_terrain_op(TerrainOp::new(
            TerrainKind::Firestorm,
            TERRAIN_OP_NATIVE,
            p29_necro_terr_dst,
            p29_necro,
        )));
        let (cm_core29b, ccd_core29b, _, _) = combat_core_masks(&p29b, &spec29b);
        let (cm_rel29b, ccd_rel29b) = combat_mask_with_cspell_relocators(&p29b, &spec29b);
        assert_eq!(
            (cm_rel29b, ccd_rel29b),
            (cm_core29b, ccd_core29b),
            "Pair 29 Bug 1B: stationary non-combat Necro (k=0) must NOT be promoted into committed_combat_dests"
        );
        let ctx_search = PcbCtx::new(&p29b, &p29b, ccd_core29b & p29b.side_bb(0));
        let ctx_realize = PcbCtx::new(&p29b, &p29b, ccd_rel29b & p29b.side_bb(0));
        assert!(!ctx_search.necro_in_combat);
        assert_eq!(
            ctx_realize.necro_in_combat, ctx_search.necro_in_combat,
            "Pair 29 Bug 1B: realize PcbCtx::necro_in_combat must match search (false)"
        );
        let acts29b = realize_pcb_turn(&p29b, &spec29b)
            .expect("Pair 29 Bug 1B realize_pcb_turn must succeed with 0 aborts");
        let end29b = assert_legal_seq(&p29b, &acts29b);
        assert_eq!(
            end29b.terrain_at(p29_necro_terr_dst),
            Some(TerrainKind::Firestorm)
        );

        // ── Case 3: Condition (c) non-Necro guard + genuine `midturnInst` relocator preserved. ──
        let roster = w456_roster();
        let u_grunt = Unit::slot(0);
        let u_flier = Unit::slot(1);
        let mut s3 = base_turn(roster, &[(SpellId::Flood, 1)], 4);
        s3.water = 0;
        s3.graveyards = 0;
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        let f_mover = idx(2, 2);
        let f_no_move = idx(3, 2);
        let empty_anchor = idx(2, 3);
        s3.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s3.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s3.cells[f_mover as usize] = encode_cell(0, u_flier);
        s3.cells[f_no_move as usize] = encode_cell(0, u_grunt);
        // 3a: non-Necro `f_mover` moving onto `NO_MOVE` friend `f_no_move` (`op.anchor = f_no_move`) -> skipped!
        let mut spec3a = TurnSpec::empty();
        spec3a.spells.pcb_mode = 1;
        spec3a.moves[f_mover as usize] = offset_index(f_mover, f_no_move).unwrap();
        assert_eq!(spec3a.moves[f_no_move as usize], NO_MOVE);
        assert!(spec3a.spells.push_cs_terrain_op(TerrainOp::new(
            TerrainKind::Flood,
            TERRAIN_OP_SPELL,
            idx(4, 2),
            f_no_move,
        )));
        let (cm3a, ccd3a) = combat_mask_with_cspell_relocators(&s3, &spec3a);
        assert_eq!(
            (cm3a, ccd3a),
            (0, 0),
            "Condition (c): non-Necro move onto NO_MOVE PCB friend anchor must NOT be promoted"
        );
        // 3b: genuine `midturnInst` non-Necro relocator moving onto empty `empty_anchor` -> promoted!
        let mut spec3b = TurnSpec::empty();
        spec3b.spells.pcb_mode = 1;
        spec3b.moves[f_mover as usize] = offset_index(f_mover, empty_anchor).unwrap();
        assert!(spec3b.spells.push_cs_terrain_op(TerrainOp::new(
            TerrainKind::Flood,
            TERRAIN_OP_SPELL,
            idx(2, 4),
            empty_anchor,
        )));
        let (cm3b, ccd3b) = combat_mask_with_cspell_relocators(&s3, &spec3b);
        assert_eq!(cm3b, bit(f_mover));
        assert_eq!(ccd3b, bit(empty_anchor));
    }

    /// Opus `#1357` / Carbon `#1362` real-game verification over `/tmp/perf_integrated/w32/openings40.jsonl`
    /// and `/home/matir/playground/data/models/minions/board10_spells/data/gens18/games/w09.jsonl`:
    /// verifies `combat_mask_with_cspell_relocators` (`necro_in_combat` & `committed_combat_dests`)
    /// agrees 100% with `combat_core_masks` (`steps.rs`) AND `realize_pcb_turn` completes with `0`
    /// aborts and exact `Minions::is_legal` replay across hundreds of real spell-era positions.
    #[test]
    #[ignore]
    fn w34_t3_openings40_and_gens18_realize_pcb_parity() {
        let paths = [
            "/tmp/perf_integrated/w32/openings40.jsonl",
            "/home/matir/playground/data/models/minions/board10_spells/data/gens18/games/w09.jsonl",
        ];
        let mut hex_positions: Vec<String> = Vec::new();
        for p in paths {
            if !Path::new(p).exists() {
                continue;
            }
            let content = read_to_string(p).expect("read jsonl");
            for line in content.lines() {
                let mut rest = line;
                while let Some(pos_idx) = rest.find("\"pos\":\"") {
                    rest = &rest[pos_idx + 7..];
                    if let Some(end_idx) = rest.find('"') {
                        let hex = &rest[..end_idx];
                        if hex.len() >= 1600 && hex.len() % 2 == 0 {
                            hex_positions.push(hex.to_string());
                        }
                        rest = &rest[end_idx + 1..];
                    } else {
                        break;
                    }
                }
                if hex_positions.len() >= 300 {
                    break;
                }
            }
        }
        assert!(
            !hex_positions.is_empty(),
            "expected openings40.jsonl / gens18 positions"
        );
        let mut checked_1a = 0usize;
        let mut checked_1b = 0usize;
        let mut aborts = 0usize;
        let mut mask_diffs = 0usize;
        for hex in hex_positions.iter().take(300) {
            let mut bytes = Vec::with_capacity(hex.len() / 2);
            let b = hex.as_bytes();
            let mut ok_hex = true;
            for i in (0..b.len()).step_by(2) {
                let Ok(val) = u8::from_str_radix(&hex[i..i + 2], 16) else {
                    ok_hex = false;
                    break;
                };
                bytes.push(val);
            }
            if !ok_hex {
                continue;
            }
            let Ok(raw) = Minions::decode_state(&bytes) else {
                continue;
            };
            if !raw.spells_enabled || raw.phase != PHASE_ATTACK || raw.winner != 0 {
                continue;
            }
            let s = if raw.side == 1 { raw.rotated() } else { raw };
            let Some(necro) = cells(s.side_bb(0)).find(|&c| {
                s.piece_at(c)
                    .is_some_and(|(sd, u)| s.stats_for(sd, u).necromancer)
            }) else {
                continue;
            };
            // Test Bug 1A pattern: non-combat Necro walks onto adjacent NO_MOVE friend that anchors a legal terrain op.
            for anchor in cells(s.side_bb(0)) {
                if anchor == necro || dist(necro, anchor) != 1 {
                    continue;
                }
                let Some((op, kind, dst)) = (0..NUM_CELLS as u8).find_map(|c| {
                    if dist(anchor, c) != 1 || c == necro || !s.is_empty_plain(c) {
                        return None;
                    }
                    for kind in [
                        TerrainKind::Earthquake,
                        TerrainKind::Firestorm,
                        TerrainKind::Flood,
                        TerrainKind::Whirlwind,
                    ] {
                        for tag in [TERRAIN_OP_SPELL, TERRAIN_OP_TERRAFORM, TERRAIN_OP_NATIVE] {
                            let op = TerrainOp::new(kind, tag, c, anchor);
                            if terrain_op_to_move(op).is_ok_and(|mv| Minions::is_legal(&s, &mv)) {
                                return Some((op, kind, c));
                            }
                        }
                    }
                    None
                }) else {
                    continue;
                };
                let Some(vacate) = (0..NUM_CELLS as u8).find(|&c| {
                    dist(anchor, c) == 1
                        && c != necro
                        && c != dst
                        && s.is_empty_plain(c)
                        && Minions::is_legal(&s, &MinionsMove::Move { from: anchor, to: c })
                }) else {
                    continue;
                };
                let mut spec = TurnSpec::empty();
                spec.spells.pcb_mode = 1;
                if let Some(k) = offset_index(necro, anchor) {
                    spec.moves[necro as usize] = k;
                } else {
                    continue;
                }
                for f in cells(s.side_bb(0)) {
                    if f == necro {
                        continue;
                    }
                    let (_, u) = s.piece_at(f).unwrap();
                    let target_c = if f == anchor { vacate } else { f };
                    spec.spawns[target_c as usize] = u.0;
                }
                let (cm_base, ccd_base) = combat_mask_with_cspell_relocators(&s, &spec);
                assert!(spec.spells.push_cs_terrain_op(op));
                let (cm_rel, ccd_rel) = combat_mask_with_cspell_relocators(&s, &spec);
                let ctx_s = PcbCtx::new(&s, &s, ccd_base & s.side_bb(0));
                let ctx_r = PcbCtx::new(&s, &s, ccd_rel & s.side_bb(0));
                if (cm_rel, ccd_rel) != (cm_base, ccd_base)
                    || ctx_r.necro_in_combat != ctx_s.necro_in_combat
                {
                    mask_diffs += 1;
                }
                match realize_pcb_turn(&s, &spec) {
                    Ok(acts) => {
                        let end = assert_legal_seq(&s, &acts);
                        assert_eq!(end.terrain_at(dst), Some(kind));
                    }
                    Err(_) => aborts += 1,
                }
                checked_1a += 1;
                break;
            }
            // Test Bug 1B pattern: stationary non-combat Necro (`k = 0`) anchors a legal terrain op.
            if let Some((op, kind, dst)) = (0..NUM_CELLS as u8).find_map(|c| {
                if dist(necro, c) != 1 || !s.is_empty_plain(c) {
                    return None;
                }
                for kind in [
                    TerrainKind::Firestorm,
                    TerrainKind::Earthquake,
                    TerrainKind::Flood,
                    TerrainKind::Whirlwind,
                ] {
                    for tag in [TERRAIN_OP_NATIVE, TERRAIN_OP_SPELL, TERRAIN_OP_TERRAFORM] {
                        let op = TerrainOp::new(kind, tag, c, necro);
                        if terrain_op_to_move(op).is_ok_and(|mv| Minions::is_legal(&s, &mv)) {
                            return Some((op, kind, c));
                        }
                    }
                }
                None
            }) {
                let mut spec = TurnSpec::empty();
                spec.spells.pcb_mode = 1;
                spec.moves[necro as usize] = 0;
                for f in cells(s.side_bb(0)) {
                    if f == necro {
                        continue;
                    }
                    let (_, u) = s.piece_at(f).unwrap();
                    spec.spawns[f as usize] = u.0;
                }
                let (cm_base, ccd_base) = combat_mask_with_cspell_relocators(&s, &spec);
                assert!(spec.spells.push_cs_terrain_op(op));
                let (cm_rel, ccd_rel) = combat_mask_with_cspell_relocators(&s, &spec);
                let ctx_s = PcbCtx::new(&s, &s, ccd_base & s.side_bb(0));
                let ctx_r = PcbCtx::new(&s, &s, ccd_rel & s.side_bb(0));
                if (cm_rel, ccd_rel) != (cm_base, ccd_base)
                    || ctx_r.necro_in_combat != ctx_s.necro_in_combat
                {
                    mask_diffs += 1;
                }
                match realize_pcb_turn(&s, &spec) {
                    Ok(acts) => {
                        let end = assert_legal_seq(&s, &acts);
                        assert_eq!(end.terrain_at(dst), Some(kind));
                    }
                    Err(_) => aborts += 1,
                }
                checked_1b += 1;
            }
        }
        eprintln!(
            "[w34_t3_openings40_gens18_parity] checked_1a={checked_1a} checked_1b={checked_1b} mask_diffs={mask_diffs} aborts={aborts}"
        );
        assert!(checked_1a >= 10 && checked_1b >= 10);
        assert_eq!(mask_diffs, 0);
        assert_eq!(aborts, 0);
    }

    const H2H1_L38_HEX: &str = concat!(
        "00000202020202020000000202020200020202000200020200020202020202000202020202000300",
        "0000020202020301001b0203001c030300001c1c1c031c27001c1c1c1c1c1c1c1c1c001c1c1c1c1c",
        "1c001c1c1c1c1c1c1c00002b1c1c1c001c1c001c0000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "090008000000000000000000000013000a001800120021000f0000002e0000040000002000121000",
        "04020040080010020000000287080100011102000402860400000034000000010000000000000000",
        "00000100000000000000000000000000000000000000000000000000000000000006a00000061001",
        "00040501010302420400000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00010702010400400001010201040350100000000000000000030302010502442000020101030260",
        "04000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000a0101000079",
        "f00200000a01010000790002018002080201ffffffffff3f0000a007223e723eaa80000000001717",
        "1d120400010000010100030001010101000001020001020000000200010301000100000200000001",
        "01010001010000010000020000000000010000000000000000000000000000000000000000000000",
        "00000000000000000100000000000100000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000402060102010101060200000101010001000000",
        "04000101000201000001000100000000010001000000000000000000000000000001000001010000",
        "01010000010000020101000000030000010002000001000000010101010200000100010100000000",
        "00000000000000010000000104000000000000040100000100000201010100000000000002010000",
        "ff40252f0000"
    );

    const H2H2_L15_HEX: &str = concat!(
        "0000000000000000000000020000000000020000000000000000020000000000000202000006001c",
        "00000202201b1d0000000000000501061d1c000002000000001c1c1c000000000000001c00000000",
        "00000000000000001c00000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "0a000700000000010000000000000600fbff0a0005000e00060000000c00bb000000000008020082",
        "10801004000401000000004942005210821084a00420240900000034000000010000000000000000",
        "0000000000000000000000000000000000000000000000000000000000000000003e0000003e0000",
        "000502010104024c00030102010402400001010301030140000104010103004c4400000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000a0101000079",
        "080200000a0101000079f002004080080201ffffffffff3f0000f81b776bb5a6ed90000000000606",
        "02030901090101020202080102020201020201010101070200010202010901010102020202020202",
        "01020202000202010000000000000000010100000000000000000000000000010000000000000000",
        "00000000000000000000000000000100000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000001000001000000010000000000000000010001",
        "02000100000001010000000000000000000000000000000000000000000000000000000000000001",
        "00000000000001000100000000000101010000000000000000000000000000000000000000000000",
        "00000000000000000100010000000000000000000000000000000000000001000000020000010127",
        "010100000000000000153b404d0000"
    );

    const H2H2_L32_HEX: &str = concat!(
        "00020000000000003100000000000000001b001c0000020000310000000002020200310000000000",
        "000202310000000000000002000000000000000000020200003131311c00000002191900311c0000",
        "000000190100311c001c0000000019001c0000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "0a00070000000000000000000000080001000d0002000d0001000000100011010000000201084002",
        "0000200400080201000000180000001871c008200000800000000034000000010000000000000000",
        "00000000000000000000000100000000000000000000000000000000000000000002042003028044",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000010401020503408200000000000000",
        "00000000000000000000000000000000000000000000000000030102010503444000000000000000",
        "00000000000000000001020301060344000000000000000000000000000000000001010202030242",
        "000503010103014000000000000000000002060101030140100002010204026004000f020100007b",
        "000200000a01010000790802002040080201ffffffffff3f0000e7b7cac49843c5b5000000000808",
        "1f140802060101020102090201020200010202010201070101010202020602020101010202010202",
        "02010201010101010000010100000000010001000000000000000000000000000000000000000000",
        "00000000000000000000000000000100000000000000000000000001000000000000000000000000",
        "00000000000000000001000000000000000000000100020001000100000000000001000000010000",
        "01000001000000010000010000000000000000000000000000000000000000000000000000000000",
        "01000000000000010100000000010000000001000000000000010000000101000000010000000000",
        "00000000000000000000000101000000000000020000000000000000000000000001010000010000",
        "4aff18ff0000"
    );

    const H2H2_L48_HEX: &str = concat!(
        "00000000000000000000000000000200000000000000000202000000000000000102002e00000000",
        "00001400313100000000001400001b2e001c1c0002000000001c1c0000000214081c1c1c00000000",
        "000008001c0000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "06000600000000000000000000000200fdff0300fbff0000f9ff00000c009c000000000041080002",
        "10800404000108000000004080010ac4800121000008000000000034000000010000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000b2064a01b2064a",
        "01000000000000000000000000000000000204010205034000000303010501600000000000000000",
        "00010c01010502580000000000000000000404010104024802040603010805400400000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00020103010503400000000000000000000401010103024010000000000000000000000000000000",
        "00050a010208054002000000000000000001010201040350000000000000000000000a0101000079",
        "080200030f010100007d0102004010080201ffffffffff3f0000cd01b93a554a4d47000000000606",
        "1b1f0801080202020202050102020001010201020202090102020202020802020201020201010201",
        "02010201010102020100010000000000020100000000000000000000000000000000000000000000",
        "00000000000000000000000000000101010000000000000000000000000000000000000000000000",
        "00000000000000000001000000000000000000000000000000000000010000000000010001000000",
        "01000000000000000000000000000000000000010000000000000000000000000000010000000200",
        "00000000000000000000000000010000000000000100000000000001000000000000000000000000",
        "01000000000100000000000000010000000000000000000000000000000100000000010100000000",
        "1affffff0000"
    );

    fn replay_step_path(base: &MinionsState, path: &[(u8, u8)]) -> TurnSpec {
        let mut st = StepState::begin(base, 0);
        let start_ply = st.base.state.ply;
        for (i, &(a, b)) in path.iter().enumerate() {
            if st.is_terminal() || st.base.state.ply != start_ply {
                break;
            }
            assert!(!st.is_invalid(), "replay_step_path hit invalid state at step {i}");
            if st.stage.is_joint_stage() {
                // Pre-W43 captured paths may transition straight into PCB / S3_OFFER while Wave 43
                // playable offers leave CombatSpells / PCB / EndDurations / S0..S2 open. Close any
                // intermediate stage cleanly whenever `(a, b)` is not an option in the current stage.
                if st.stage == Stage::CombatSpells && !st.spell_options().contains(&(a, b)) {
                    let opts = st.spell_options();
                    if opts.contains(&(CS_DONE_CHOICE, 0)) {
                        st = st.spell_child(CS_DONE_CHOICE, 0);
                    }
                }
                if i + 1 == path.len() && a == SETTLE_PICK_OFFER_CHOICE {
                    while !st.is_terminal()
                        && st.base.state.ply == start_ply
                        && st.stage == Stage::PostCombatBoard
                    {
                        let opts = st.spell_options();
                        if opts.contains(&(PCB_DONE_CHOICE, 0)) {
                            st = st.spell_child(PCB_DONE_CHOICE, 0);
                        } else {
                            break;
                        }
                    }
                    while !st.is_terminal()
                        && st.base.state.ply == start_ply
                        && st.stage == Stage::EndDurations
                    {
                        let opts = st.spell_options();
                        if opts.contains(&(END_DUR_DONE_CHOICE, 0)) {
                            st = st.spell_child(END_DUR_DONE_CHOICE, 0);
                        } else {
                            break;
                        }
                    }
                    while !st.is_terminal()
                        && st.base.state.ply == start_ply
                        && st.stage == Stage::CardSettlement
                    {
                        let opts = st.spell_options();
                        if opts.contains(&(a, b)) {
                            break;
                        }
                        if opts.contains(&(SETTLE_SKIP_OR_RANDOM_CHOICE, 0)) {
                            st = st.spell_child(SETTLE_SKIP_OR_RANDOM_CHOICE, 0);
                        } else {
                            break;
                        }
                    }
                }
                if !st.is_terminal() && st.base.state.ply == start_ply {
                    let opts = st.spell_options();
                    if i + 1 == path.len()
                        && a == SETTLE_PICK_OFFER_CHOICE
                        && !opts.contains(&(a, b))
                    {
                        // Offer already narrowed during combat/PCB; close any remaining skip/done.
                        if let Some(&(ch, cell)) = opts.first() {
                            st = st.spell_child(ch, cell);
                        }
                    } else {
                        st = st.spell_child(a, b);
                    }
                }
            } else {
                assert_eq!(b, 0xFF);
                st = st.child(a);
            }
        }
        assert!(
            !st.is_invalid() && (st.is_terminal() || st.base.state.ply != start_ply),
            "replay_step_path did not complete turn: stage={:?} invalid={} opts={:?}",
            st.stage,
            st.is_invalid(),
            if st.stage.is_joint_stage() { st.spell_options() } else { Vec::new() }
        );
        *st.done()
    }

    /// Wave-35 Track 2 Bug 1 regression (`#1402` / `#1407` / Opus `#1409` guardrail):
    /// 1. Real `h2h_2 L32` (`@84` Mounted Necro) and `h2h_2 L15` (`@26` Zombie) `error_state_hex`:
    ///    `disp_tier3_search` pulls an enemy next to a stationary `NO_MOVE` unit and sets
    ///    `ATTACKED` (keeping `MOVED == 0`), followed by a post-combat `Stage::CombatSpells`
    ///    terrain relocation. `realize_combat_with_cspell` returns `Err`, Stage 2a succeeds and
    ///    passes `verify_pcb_combat_fallback`, and `realize_pcb_turn` succeeds with 0 aborts and
    ///    passes end-to-end `verify_actions_legal`.
    /// 2. Opus `#1409`/`#1410` `ATTACKED` / `Retreat` / walk compatibility guardrail: verifies
    ///    `finish_pcb_from_combat_state` strictly rejects a `PcbRealization` that conflicts with
    ///    `s_cs`'s `ATTACKED` bit (both walking an `ATTACKED` `NO_MOVE` unit without Cat-3 AND
    ///    demanding `Retreat` on an un-`ATTACKED` unit).
    /// 3. Stage 2b split cap raised to `MAX_CS_TERRAIN_OPS = 4`: 1 pre-combat + 3 post-combat
    ///    relocations succeed end-to-end.
    #[test]
    fn w35_t2_bug1_disp_no_move_attacked_regression() {
        let s_l32 = decode_hex_state(H2H2_L32_HEX);
        let s_l15 = decode_hex_state(H2H2_L15_HEX);
        assert_eq!(s_l32.side, 0);
        assert_eq!(s_l15.side, 0);
        assert!(s_l32
            .piece_at(84)
            .is_some_and(|(sd, u)| sd == 0 && s_l32.stats_for(sd, u).necromancer));
        assert_eq!(s_l15.piece_at(26), Some((0, Unit::ZOMBIE)));

        const L32_BUG1_PATH: &[(u8, u8)] = &[
            (0, 255), (0, 255), (1, 255), (2, 255), (0, 255), (0, 255), (0, 255), (0, 255),
            (0, 255), (0, 255), (2, 255), (0, 255), (0, 255), (0, 255), (0, 255), (0, 255),
            (13, 255), (24, 255), (37, 255), (37, 255), (19, 255), (2, 65), (21, 62), (25, 23),
            (21, 81), (24, 42), (1, 21), (1, 73), (24, 92), (24, 75), (1, 32), (1, 51), (1, 50),
            (1, 11), (1, 22), (1, 12), (1, 30), (1, 71), (24, 64), (24, 63), (3, 31),
        ];
        const L15_BUG1_PATH: &[(u8, u8)] = &[
            (0, 255), (1, 255), (0, 255), (0, 255), (2, 255), (1, 255), (1, 255), (0, 255),
            (0, 255), (0, 255), (0, 255), (12, 255), (27, 255), (19, 255), (37, 255), (25, 255),
            (37, 255), (4, 37), (1, 51), (5, 62), (5, 27), (1, 20), (1, 54), (1, 15), (4, 61),
            (1, 42), (1, 26), (1, 16), (4, 65), (1, 24), (5, 47), (26, 48), (3, 2),
        ];

        // 1a. Real `h2h_2 L32` `@84` Mounted Necro: disp sets ATTACKED on stationary NO_MOVE @84.
        let spec_l32 = replay_step_path(&s_l32, L32_BUG1_PATH);
        assert!(!spec_l32.spells.cs_terrain_ops_slice().is_empty());
        assert!(
            realize_combat_with_cspell(&s_l32, &spec_l32).is_err(),
            "L32 Bug 1 precondition: realize_combat_with_cspell must stay unchanged and return Err"
        );
        let (cm_l32, _) = combat_mask_with_cspell_relocators(&s_l32, &spec_l32);
        let (cap_s_cs, cap_acts) = realize_pcb_combat_cspell_fallback(&s_l32, &spec_l32)
            .expect("L32 Bug 1: Stage 2a fallback must succeed");
        assert!(cap_acts.iter().any(|mv| {
            matches!(mv, MinionsMove::CastSpell2 { spell, .. } if spell.is_cat2a_disp())
        }));
        assert!(!has(cm_l32, 84), "L32 @84 Necro must be NO_MOVE");
        assert_eq!(cap_s_cs.piece_at(84), s_l32.piece_at(84));
        assert_eq!(cap_s_cs.pstate[84] & MOVED, 0, "NO_MOVE @84 must NEVER move");
        assert_ne!(
            cap_s_cs.pstate[84] & ATTACKED,
            0,
            "L32 Bug 1 precondition: disp_tier3 sets ATTACKED on stationary NO_MOVE @84 Necro"
        );
        let full_l32 = realize_pcb_turn(&s_l32, &spec_l32)
            .expect("L32 Bug 1: realize_pcb_turn must succeed with 0 aborts");
        assert!(verify_actions_legal(&s_l32, &full_l32));
        let _ = assert_legal_seq(&s_l32, &full_l32);

        // 1b. Real `h2h_2 L15` `@26` Zombie: disp sets ATTACKED on stationary NO_MOVE @26.
        // Note: `H2H2_L15_HEX` carries `offered=(Lethargy, ImpendingDoom)`, which under Wave 43
        // lets combat win directly without `disp_tier3`; verify BOTH the live Wave-43 turn AND
        // the exact Bug-1 `disp_tier3` fallback precondition (with `offered` cleared).
        let spec_l15 = replay_step_path(&s_l15, L15_BUG1_PATH);
        let full_l15_w43 = realize_pcb_turn(&s_l15, &spec_l15)
            .expect("L15 Wave-43: realize_pcb_turn must succeed with 0 aborts");
        assert!(verify_actions_legal(&s_l15, &full_l15_w43));
        let _ = assert_legal_seq(&s_l15, &full_l15_w43);

        let mut s_l15_no_offer = s_l15.clone();
        if let Some(sp) = s_l15_no_offer.spells.as_deref_mut() {
            sp.cold_mut().offered = None;
        }
        let mut spec_l15_no_offer = spec_l15;
        spec_l15_no_offer.spells.pick_offer = 0;
        assert!(!spec_l15_no_offer.spells.cs_terrain_ops_slice().is_empty());
        assert!(
            realize_combat_with_cspell(&s_l15_no_offer, &spec_l15_no_offer).is_err(),
            "L15 Bug 1 precondition: realize_combat_with_cspell must stay unchanged and return Err"
        );
        let (cm_l15, _) = combat_mask_with_cspell_relocators(&s_l15_no_offer, &spec_l15_no_offer);
        let (s_cs_l15, acts_l15) =
            realize_pcb_combat_cspell_fallback(&s_l15_no_offer, &spec_l15_no_offer)
                .expect("L15 Bug 1: Stage 2a fallback must succeed");
        assert!(acts_l15.iter().any(|mv| {
            matches!(mv, MinionsMove::CastSpell2 { spell, .. } if spell.is_cat2a_disp())
        }));
        assert!(!has(cm_l15, 26), "L15 @26 Zombie must be NO_MOVE");
        assert_eq!(s_cs_l15.piece_at(26), s_l15_no_offer.piece_at(26));
        assert_eq!(s_cs_l15.pstate[26] & MOVED, 0, "NO_MOVE @26 must NEVER move");
        assert_ne!(
            s_cs_l15.pstate[26] & ATTACKED,
            0,
            "L15 Bug 1 precondition: disp_tier3 sets ATTACKED on stationary NO_MOVE @26 Zombie"
        );
        let full_l15 = realize_pcb_turn(&s_l15_no_offer, &spec_l15_no_offer)
            .expect("L15 Bug 1: realize_pcb_turn must succeed with 0 aborts");
        assert!(verify_actions_legal(&s_l15_no_offer, &full_l15));
        let _ = assert_legal_seq(&s_l15_no_offer, &full_l15);

        // Opus #1409/#1410 guardrail: verify `finish_pcb_from_combat_state` strictly rejects a PCB
        // plan incompatible with `s_cs`'s `ATTACKED` bit (both walking an `ATTACKED` `NO_MOVE`
        // Necro without Cat-3 AND demanding `Retreat` on an un-`ATTACKED` unit).
        let cap_spec = spec_l32;
        let (_, cap_ccd) = combat_mask_with_cspell_relocators(&s_l32, &cap_spec);
        if let Some(adj_empty) = (0..NUM_CELLS as u8).find(|&c| {
            dist(84, c) == 1
                && cap_s_cs.is_empty_plain(c)
                && cap_spec.spawns[c as usize] == 0
        }) {
            let mut bad_walk_spec = cap_spec;
            bad_walk_spec.moves[84] = offset_index(84, adj_empty).unwrap();
            bad_walk_spec.spells.pcb_cards = [0; 7];
            assert!(
                finish_pcb_from_combat_state(
                    &s_l32,
                    &bad_walk_spec,
                    cap_ccd,
                    cap_s_cs.clone(),
                    cap_acts.clone(),
                )
                .is_err(),
                "Opus guardrail: ATTACKED NO_MOVE Necro @84 must NOT walk in PCB without Cat-3"
            );
        }
        {
            let roster = w456_roster();
            let u_grunt = Unit::slot(0);
            let mut s_ret = base_turn(roster, &[(SpellId::Retreat, 1)], 4);
            s_ret.water = 0;
            s_ret.graveyards = 0;
            let n0 = idx(0, 0);
            let n1 = idx(9, 9);
            let c_from = idx(2, 3);
            let c_to = idx(2, 4);
            s_ret.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_ret.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_ret.cells[c_from as usize] = encode_cell(0, u_grunt);
            let mut spec_ret = TurnSpec::empty();
            spec_ret.spells.pcb_mode = 1;
            spec_ret.moves[n0 as usize] = 0;
            spec_ret.spawns[c_to as usize] = u_grunt.0;
            spec_ret.spells.pcb_cards[CAT3_RETREAT] = 1;
            // Without ATTACKED, Retreat is illegal -> `finish_pcb_from_combat_state` must reject!
            assert!(
                finish_pcb_from_combat_state(&s_ret, &spec_ret, 0, s_ret.clone(), Vec::new())
                    .is_err(),
                "Opus guardrail: Retreat PcbRealization must fail when unit is NOT ATTACKED"
            );
            // With ATTACKED set on c_from, Retreat is legal and matches target PcbRealization!
            let mut s_ret_atk = s_ret.clone();
            s_ret_atk.pstate[c_from as usize] |= ATTACKED;
            let ret_acts = finish_pcb_from_combat_state(
                &s_ret_atk,
                &spec_ret,
                0,
                s_ret_atk.clone(),
                Vec::new(),
            )
            .expect("Opus guardrail: Retreat PcbRealization must succeed when unit IS ATTACKED");
            assert!(verify_actions_legal(&s_ret_atk, &ret_acts));
            assert!(ret_acts.iter().any(|mv| matches!(
                mv,
                MinionsMove::CastSpell2 {
                    spell: SpellId::Retreat,
                    ..
                }
            )));
        }

        // Stage 2b split cap = `MAX_CS_TERRAIN_OPS` (4): 1 pre-combat `Whirlwind` + 3 post-combat
        // terrain spells (`Firestorm`, `Flood`, `Earthquake`) after `Fester` kills enemy on `c_fs`.
        {
            let roster = w456_roster();
            let u_grunt = Unit::slot(0);
            let u_flier = Unit::slot(1);
            let mut s4 = base_turn(
                roster,
                &[
                    (SpellId::Whirlwind, 1),
                    (SpellId::Firestorm, 1),
                    (SpellId::Flood, 1),
                    (SpellId::Earthquake, 1),
                    (SpellId::Fester, 1),
                ],
                12,
            );
            s4.water = 0;
            s4.graveyards = 0;
            let n0 = idx(0, 0);
            let n1 = idx(9, 9);
            let c_anc1 = idx(0, 2);
            let c_ww_old = idx(3, 3);
            let c_ww_new = idx(0, 3);
            let c_flier_from = idx(2, 3);
            let c_flier_to = idx(4, 3);
            let c_e1 = idx(5, 3);
            let c_anc2 = idx(1, 5);
            let c_fs_dst = idx(1, 6);
            let c_fl_dst = idx(2, 5);
            let c_eq_dst = idx(0, 5);
            s4.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s4.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s4.cells[c_anc1 as usize] = encode_cell(0, u_grunt);
            s4.cells[c_flier_from as usize] = encode_cell(0, u_flier);
            s4.cells[c_anc2 as usize] = encode_cell(0, u_grunt);
            s4.cells[c_e1 as usize] = encode_cell(1, u_grunt);
            s4.set_damage_on(c_e1, 2);
            s4.cells[c_fs_dst as usize] = encode_cell(1, u_grunt);
            s4.set_damage_on(c_fs_dst, 2);
            s4.pstate[c_anc2 as usize] |= ATTACKED | MOVED;
            if let Some(sp) = s4.spells.as_deref_mut() {
                sp.terrains[TerrainKind::Whirlwind.index()] = c_ww_old;
                sp.refresh_has_any_dur();
            }
            let mut spec4 = TurnSpec::empty();
            spec4.spells.pcb_mode = 1;
            spec4.spells.combat_cards[SpellId::Fester.index()] = 1;
            spec4.targets[c_e1 as usize] = TARGET_KILL;
            spec4.targets[c_fs_dst as usize] = TARGET_KILL;
            spec4.moves[n0 as usize] = 0;
            spec4.moves[c_flier_from as usize] = offset_index(c_flier_from, c_flier_to).unwrap();
            spec4.moves[c_anc1 as usize] = 0;
            spec4.moves[c_anc2 as usize] = 0;
            spec4.spawns[c_anc1 as usize] = u_grunt.0;
            spec4.spawns[c_flier_to as usize] = u_flier.0;
            spec4.spawns[c_anc2 as usize] = u_grunt.0;
            assert!(spec4.spells.push_cs_terrain_op(TerrainOp::new(
                TerrainKind::Whirlwind,
                TERRAIN_OP_SPELL,
                c_ww_new,
                c_anc1,
            )));
            assert!(spec4.spells.push_cs_terrain_op(TerrainOp::new(
                TerrainKind::Firestorm,
                TERRAIN_OP_SPELL,
                c_fs_dst,
                c_anc2,
            )));
            assert!(spec4.spells.push_cs_terrain_op(TerrainOp::new(
                TerrainKind::Flood,
                TERRAIN_OP_SPELL,
                c_fl_dst,
                c_anc2,
            )));
            assert!(spec4.spells.push_cs_terrain_op(TerrainOp::new(
                TerrainKind::Earthquake,
                TERRAIN_OP_SPELL,
                c_eq_dst,
                c_anc2,
            )));
            assert_eq!(spec4.spells.cs_terrain_ops_slice().len(), MAX_CS_TERRAIN_OPS);
            assert!(realize_combat_with_cspell(&s4, &spec4).is_err());
            let acts4 = realize_pcb_turn(&s4, &spec4)
                .expect("Stage 2b with 4 relocations must succeed");
            assert!(verify_actions_legal(&s4, &acts4));
            let end4 = assert_legal_seq(&s4, &acts4);
            assert_eq!(end4.terrain_at(c_ww_new), Some(TerrainKind::Whirlwind));
            assert_eq!(end4.terrain_at(c_fs_dst), Some(TerrainKind::Firestorm));
            assert_eq!(end4.terrain_at(c_fl_dst), Some(TerrainKind::Flood));
            assert_eq!(end4.terrain_at(c_eq_dst), Some(TerrainKind::Earthquake));
        }

        eprintln!(
            "[w35_t2_bug1] L32 @84 + L15 @26 + Opus Retreat/walk guard + 4-reloc Stage 2b PASS"
        );
    }

    /// Wave-35 Track 2 Bug 4 regression (`#1402` / `#1407`):
    /// Real `h2h_2 L48`, `h2h_1 L38`, and `h2h_2 L15` `error_state_hex`: when
    /// `realize_combat_with_cspell` succeeds with a divergent `disp_tier3` witness (so
    /// `finish_pcb_from_combat_state` fails on that witness), `realize_pcb_turn` recovers via
    /// Stage 2a combat-first on unmodified `base` and passes end-to-end `verify_actions_legal`
    /// with 0 aborts.
    #[test]
    fn w35_t2_bug4_divergent_disp_combat_first_recovery_regression() {
        const L48_BUG4_PATH: &[(u8, u8)] = &[
            (0, 255), (0, 255), (0, 255), (0, 255), (0, 255), (1, 255), (1, 255), (0, 255),
            (0, 255), (1, 255), (0, 255), (0, 255), (0, 255), (37, 255), (19, 255), (13, 255),
            (37, 255), (2, 53), (17, 71), (1, 14), (32, 32), (7, 73), (1, 43), (1, 60), (1, 80),
            (19, 51), (1, 4), (1, 24), (24, 42), (3, 31),
        ];
        const L38_BUG4_PATH: &[(u8, u8)] = &[
            (0, 255), (0, 255), (0, 255), (0, 255), (1, 255), (0, 255), (0, 255), (0, 255),
            (0, 255), (1, 255), (0, 255), (1, 255), (0, 255), (0, 255), (0, 255), (0, 255),
            (0, 255), (0, 255), (0, 255), (0, 255), (0, 255), (0, 255), (2, 255), (0, 255),
            (0, 255), (0, 255), (0, 255), (0, 255), (0, 255), (0, 255), (0, 255), (0, 255),
            (0, 255), (0, 255), (0, 255), (0, 255), (12, 255), (24, 255), (37, 255), (0, 255),
            (37, 255), (37, 255), (4, 66), (15, 27), (15, 46), (1, 21), (1, 30), (2, 11), (1, 26),
            (2, 28), (1, 50), (1, 2), (1, 5), (1, 22), (1, 29), (1, 45), (1, 12), (1, 55), (2, 36),
            (1, 34), (1, 23), (1, 37), (1, 33), (1, 17), (2, 51), (1, 18), (1, 35), (1, 20),
            (1, 43), (1, 6), (1, 25), (1, 3), (1, 44), (0, 0), (14, 44), (3, 29),
        ];

        const L15_BUG4_PATH: &[(u8, u8)] = &[
            (0, 255), (0, 255), (0, 255), (0, 255), (1, 255), (0, 255), (0, 255), (0, 255),
            (0, 255), (1, 255), (0, 255), (37, 255), (1, 255), (18, 255), (24, 255), (12, 255),
            (37, 255), (4, 18), (4, 43), (5, 55), (3, 31), (1, 61), (5, 12), (1, 42), (5, 64),
            (1, 7), (1, 2), (4, 23), (0, 0), (0, 0), (3, 3),
        ];

        for (name, hex, path) in [
            ("h2h_2_L48", H2H2_L48_HEX, L48_BUG4_PATH),
            ("h2h_1_L38", H2H1_L38_HEX, L38_BUG4_PATH),
            ("h2h_2_L15", H2H2_L15_HEX, L15_BUG4_PATH),
        ] {
            let s = decode_hex_state(hex);
            assert_eq!(s.side, 0, "{name} expected side 0");
            let spec = replay_step_path(&s, path);
            let acts = realize_pcb_turn(&s, &spec)
                .unwrap_or_else(|e| panic!("{name} Bug 4 recovery failed: {e}"));
            assert!(verify_actions_legal(&s, &acts), "{name} Bug 4 replay illegal");
            let end_s = assert_legal_seq(&s, &acts);
            // Verify pre-W43 Bug-4 divergence precondition (`h2h_2_L15` carries a playable Wave-43
            // combat offer `(Lethargy, ImpendingDoom)` that solves directly; clear `offered` there
            // to also verify the exact Bug-4 divergent-witness recovery path!).
            let (s_pre, spec_pre) = if name == "h2h_2_L15" {
                let mut s0 = s.clone();
                if let Some(sp) = s0.spells.as_deref_mut() {
                    sp.cold_mut().offered = None;
                }
                let mut sp0 = spec;
                sp0.spells.pick_offer = 0;
                (s0, sp0)
            } else {
                (s.clone(), spec)
            };
            let (_, ccd) = combat_mask_with_cspell_relocators(&s_pre, &spec_pre);
            let (s_div, acts_div) = realize_combat_with_cspell(&s_pre, &spec_pre)
                .unwrap_or_else(|e| panic!("{name} precondition: realize_combat_with_cspell err: {e}"));
            assert!(
                finish_pcb_from_combat_state(&s_pre, &spec_pre, ccd, s_div, acts_div).is_err(),
                "{name} precondition: divergent realize_combat_with_cspell witness must fail finish_pcb_from_combat_state"
            );
            let acts_pre = realize_pcb_turn(&s_pre, &spec_pre)
                .unwrap_or_else(|e| panic!("{name} Bug 4 recovery (pre-W43) failed: {e}"));
            assert!(verify_actions_legal(&s_pre, &acts_pre));
            for &op in spec.spells.cs_terrain_ops_slice() {
                if let Some(tk) = op.terrain_kind() {
                    if op.op == TERRAIN_OP_NORMALIZE {
                        assert_ne!(
                            end_s.terrain_at(op.dst),
                            Some(tk),
                            "{name}: Normalize op must clear terrain"
                        );
                    }
                }
            }
        }
        eprintln!("[w35_t2_bug4] h2h_2_L48 + h2h_1_L38 + h2h_2_L15 Stage 2a combat-first recovery PASS");
    }

    const W39_PAIR20_HEX: &str = concat!(
        "00002d2d2d00000000002e0000002d00002d00131c002d000000000000001c1c250000000b00000b",
        "2d0000000000000000001c00002d0000000000001c2d1b2d2d00000b0b0b000000000000010b1300",
        "1c001c00002d1c000000001c1c0000131c0000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "0700090000000000000000000000ddffc8ffd5ffcaffd8ffceff00002c00a9030000000040014090",
        "00009020002800000000006100040002a05900040002600800000034000000010000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000082040e0082040e",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "00020101020402400000000000000000000000000000000000070101010300400000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000101010102014600030b0101040240000103020105034002000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000a0101000079",
        "080200000a01010000790003004001080201ffffffffff3f0000ac255c0039d6d260000000001616",
        "220b0101040000010101020100000100010201010000050000000101010101010000010100010102",
        "01010000000200010200000000000000010000000000000000000000000001000000000000000000",
        "00000000000000000000000000000000000100000000000000010000000000000000000000000000",
        "00000000000000000000000000000000000000000701060101010101040102000101000000000101",
        "03010000010000030000000000010000000000010000000000000000000001000000020000000001",
        "00000000010001010000000001020100010200000100010001000102000002000000000000000000",
        "01000000000001000101000101000102000100040001010001000001000000000100020000010000",
        "ffff19590000",
    );

    /// Wave-39 Track 1 regression (`H2H-A` `pair=20, turn=44` `error_state_hex` —
    /// `pcb turn realization failed: no operational witness matches target PcbRealization`):
    /// 1. Bug A (combat witness `ATTACKED` drift): on a warm `SPELL_SAT_CACHE` thread,
    ///    `realize_combat_with_cspell` can emit an alternate 0-spell combat witness whose
    ///    `ATTACKED` mask differs from `steps.rs::finish_combat_for_pcb`'s
    ///    `enumerate_combat_pareto` witness (`@77` attacked instead of `@87`), causing
    ///    `finish_pcb_from_combat_state` to reject `Retreat` on `@87 -> @88`.
    ///    `try_pcb_combat_pareto_recovery` rescues it cleanly via `enumerate_combat_pareto`.
    /// 2. Bug B (Keep -> Chip selection mismatch before `CombatSpells` displacement):
    ///    `chip_enemy_preferring_ex` now matches `steps.rs::find_best_keep_chipper_with_deal`'s
    ///    exact `(tier, deg, deal, from)` priority and `used_chippers` exclusion so `@86`
    ///    (`deal = 3`) is selected over `@76` (`deal = 7`) before `Stumble(85 -> 95)` and
    ///    receives `ATTACKED` for `Retreat(86 -> 76)`.
    /// 3. Both specs verify exact final board, money, spent spells, rotated (`side == 1`) parity,
    ///    plus a deterministic `StepState -> realize_pcb_turn` parity sweep on `W39_PAIR20_HEX`.
    #[test]
    fn w39_t1_pair20_abort_regression() {
        let s = decode_hex_state(W39_PAIR20_HEX);
        assert_eq!(s.side, 0);
        assert_eq!(s.turn, 44);
        assert_eq!(s.money, [7, 9]);

        // 1. Bug A: combat witness `ATTACKED` drift (`@87` Retreat requires `@87` attacked,
        //    whereas the divergent witness attacks `@86` from `@77`).
        let mut spec_a = TurnSpec::empty();
        spec_a.moves[36] = 19;
        spec_a.moves[67] = 13;
        spec_a.moves[68] = 24;
        spec_a.moves[76] = 25;
        spec_a.moves[77] = 13;
        spec_a.moves[78] = 24;
        spec_a.moves[95] = 19;
        spec_a.targets[86] = TARGET_KILL;
        spec_a.targets[96] = TARGET_UNSUMMON;
        for &(c, u) in &[
            (19usize, 18u8),
            (29, 10),
            (37, 10),
            (58, 10),
            (68, 10),
            (76, 10),
            (77, 1),
            (78, 10),
            (87, 17),
            (88, 18),
            (96, 18),
        ] {
            spec_a.spawns[c] = u;
        }
        spec_a.spells.pcb_mode = 1;
        spec_a.spells.pcb_cards[CAT3_RETREAT] = 1;
        spec_a.spells.set_pcb_money_spent(7);
        spec_a.spells.set_pcb_exiled_mask(64);
        spec_a.spells.pick_offer = 1;

        let (cm_a, ccd_a) = combat_mask_with_cspell_relocators(&s, &spec_a);
        // Replay exact divergent warm-cache combat trace (`Attack { from: 77, to: 86 }`) and prove
        // `finish_pcb_from_combat_state` rejects it with the exact H2H-A error, while
        // `try_pcb_combat_pareto_recovery` rescues it cleanly!
        let mut cyc = [0u8; 16];
        cyc[0] = 68;
        cyc[1] = 77;
        let div_acts = vec![
            MinionsMove::Move { from: 78, to: 87 },
            MinionsMove::Cycle { cells: cyc, len: 2 },
            MinionsMove::Attack { from: 77, to: 86 },
            MinionsMove::Move { from: 67, to: 58 },
            MinionsMove::Move { from: 76, to: 86 },
            MinionsMove::Attack { from: 86, to: 96 },
            MinionsMove::Move { from: 36, to: 37 },
            MinionsMove::Move { from: 95, to: 96 },
        ];
        let s_div = assert_legal_seq(&s, &div_acts);
        assert_eq!(s_div.pstate[87] & ATTACKED, 0, "divergent witness leaves @87 unattacked");
        assert_eq!(
            finish_pcb_from_combat_state(&s, &spec_a, ccd_a, s_div, div_acts),
            Err("no operational witness matches target PcbRealization"),
            "Bug A precondition: divergent combat witness must fail with exact H2H-A error"
        );
        let rec_a = try_pcb_combat_pareto_recovery(&s, &spec_a, cm_a, ccd_a)
            .expect("Bug A: try_pcb_combat_pareto_recovery must rescue divergent witness");
        assert!(verify_actions_legal(&s, &rec_a));

        // 2. Bug B: Keep -> Chip selection priority before `Stumble(85 -> 95)` + `Retreat(86 -> 76)`.
        let mut spec_b = TurnSpec::empty();
        spec_b.moves[36] = 13;
        spec_b.moves[67] = 0;
        spec_b.moves[68] = 37;
        spec_b.moves[76] = 19;
        spec_b.moves[77] = 18;
        spec_b.moves[78] = 37;
        spec_b.moves[95] = 13;
        spec_b.targets[86] = TARGET_UNSUMMON;
        spec_b.targets[96] = TARGET_KILL;
        for &(c, u) in &[
            (27usize, 10u8),
            (29, 18),
            (39, 10),
            (59, 10),
            (67, 10),
            (76, 18),
            (78, 7),
            (86, 10),
        ] {
            spec_b.spawns[c] = u;
        }
        spec_b.spells.pcb_mode = 1;
        spec_b.spells.pcb_cards[CAT3_RETREAT] = 1;
        spec_b.spells.set_pcb_money_spent(7);
        spec_b.spells.set_pcb_exiled_mask(64);
        spec_b.spells.pick_offer = 1;
        assert!(spec_b.spells.push_disp(EnemyDisp::new(85, 95)));
        spec_b.spells.cat2a_cards[0] = 1; // Stumble

        // Verify both specs end-to-end (including side-1 rotated parity) and exact board/economy.
        for (label, spec, expect_stumble) in [
            ("BugA", &spec_a, false),
            ("BugB", &spec_b, true),
        ] {
            let acts = realize_pcb_turn(&s, spec)
                .unwrap_or_else(|e| panic!("{label}: realize_pcb_turn failed: {e}"));
            assert!(verify_actions_legal(&s, &acts), "{label}: illegal moves");
            let end_s = assert_legal_seq(&s, &acts);
            assert_eq!(end_s.side, 1, "{label}: turn must finish on side 1");
            let bought_gold: u16 = acts
                .iter()
                .map(|mv| match *mv {
                    MinionsMove::Buy(u) => u16::from(s.buyable_stats(u).cost),
                    _ => 0,
                })
                .sum();
            assert_eq!(bought_gold, 7, "{label}: expected 7 gold spent on buys");
            let end_hand0 = end_s.spells.as_deref().unwrap().cold.hands[0];
            assert_eq!(
                end_hand0[SpellId::Retreat.index()],
                0,
                "{label}: Retreat must be spent"
            );
            if expect_stumble {
                assert_eq!(
                    end_hand0[SpellId::Stumble.index()],
                    0,
                    "{label}: Stumble must be spent"
                );
                assert!(
                    acts.contains(&MinionsMove::Attack { from: 86, to: 85 }),
                    "{label}: chip_enemy_preferring_ex must pick @86 (deal=3) over @76 (deal=7)"
                );
                assert!(
                    acts.contains(&MinionsMove::CastSpell2 {
                        spell: SpellId::Retreat,
                        target: 86,
                        target2: 76,
                    }),
                    "{label}: @86 must Retreat to @76"
                );
            }
            for c in 0..NUM_CELLS as u8 {
                if let Some((0, u)) = end_s.piece_at(c) {
                    if !end_s.stats_for(0, u).necromancer {
                        assert_eq!(
                            spec.spawns[c as usize], u.0,
                            "{label}: final friendly piece mismatch at cell {c}"
                        );
                    }
                } else {
                    assert_eq!(
                        spec.spawns[c as usize], 0,
                        "{label}: missing expected friendly piece at cell {c}"
                    );
                }
            }
            // Side-1 rotated parity.
            let s_rot = s.rotated();
            let spec_rot = spec.rotated();
            let acts_rot = realize_pcb_turn(&s_rot, &spec_rot)
                .unwrap_or_else(|e| panic!("{label} rotated: realize_pcb_turn failed: {e}"));
            assert!(verify_actions_legal(&s_rot, &acts_rot));
            let _ = assert_legal_seq(&s_rot, &acts_rot);
        }

        // 3. Direct `used_chippers` exclusion check on `chip_enemy_preferring_ex` with flurry unit.
        {
            let u_flurry = UnitDef::new(3, 1, 3, 5, 1, 1, false, false, false, false)
                .with_keywords(true, false);
            let u_alt = UnitDef::new(2, 1, 2, 5, 1, 1, false, false, false, false);
            let u_tank = UnitDef::new(2, 1, 1, 10, 1, 1, false, false, false, false);
            let roster = UnitTable::from_slice(&[u_flurry, u_alt, u_tank]);
            let mut st = base_turn(roster, &[(SpellId::Stumble, 2)], 2);
            let n0 = idx(0, 0);
            let n1 = idx(9, 9);
            let c_f1 = idx(4, 4);
            let c_f2 = idx(5, 3);
            let c_e1 = idx(4, 5);
            let c_e2 = idx(5, 4);
            st.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            st.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            st.cells[c_f1 as usize] = encode_cell(0, Unit::slot(0)); // flurry (deal=1)
            st.cells[c_f2 as usize] = encode_cell(0, Unit::slot(1)); // deal=2
            st.cells[c_e1 as usize] = encode_cell(1, Unit::slot(2));
            st.cells[c_e2 as usize] = encode_cell(1, Unit::slot(2));
            let mut used: Bb = 0;
            let mut acts = Vec::new();
            chip_enemy_preferring_ex(&mut st, c_e1, bit(c_f1) | bit(c_f2), &mut used, &mut acts);
            assert!(has(used, c_f1), "first chip should pick flurry unit (deal=1)");
            chip_enemy_preferring_ex(&mut st, c_e2, bit(c_f1) | bit(c_f2), &mut used, &mut acts);
            assert!(
                has(used, c_f2),
                "second chip must exclude used flurry chipper and pick @c_f2"
            );
        }

        // 4. Deterministic fast `StepState -> realize_pcb_turn` parity sweep on `W39_PAIR20_HEX`.
        let mut rng: u64 = 0x517c_c1b7_2722_0a95;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut completed = 0usize;
        for trial in 0..1000usize {
            let det = if trial % 2 == 0 {
                s.clone()
            } else {
                s.determinize_for_mover(next_u64())
            };
            let mut st = StepState::begin(&det, next_u64());
            let start_ply = st.base.state.ply;
            let mut ok = true;
            for _ in 0..120 {
                if st.is_invalid() {
                    ok = false;
                    break;
                }
                if st.is_terminal() || st.base.state.ply != start_ply {
                    break;
                }
                if st.stage.is_joint_stage() {
                    let leg = st.spell_options();
                    if leg.is_empty() {
                        ok = false;
                        break;
                    }
                    let pick = match st.stage {
                        Stage::CombatSpells | Stage::PostCombatBoard
                            if leg.len() > 1 && (next_u64() % 100) < 80 =>
                        {
                            let non_done: Vec<(u8, u8)> =
                                leg.iter().copied().filter(|&(a, _)| a != 0).collect();
                            if !non_done.is_empty() {
                                non_done[(next_u64() as usize) % non_done.len()]
                            } else {
                                leg[(next_u64() as usize) % leg.len()]
                            }
                        }
                        _ => leg[(next_u64() as usize) % leg.len()],
                    };
                    st = st.spell_child(pick.0, pick.1);
                } else {
                    let leg = st.options();
                    if leg.is_empty() {
                        ok = false;
                        break;
                    }
                    let a = if st.stage == Stage::Fates && leg.len() > 1 && (next_u64() % 100) < 75 {
                        let non_zero: Vec<u8> = leg.iter().copied().filter(|&x| x != 0).collect();
                        if !non_zero.is_empty() {
                            non_zero[(next_u64() as usize) % non_zero.len()]
                        } else {
                            leg[(next_u64() as usize) % leg.len()]
                        }
                    } else {
                        leg[(next_u64() as usize) % leg.len()]
                    };
                    st = st.child(a);
                }
            }
            if !ok || st.is_invalid() || !(st.is_terminal() || st.base.state.ply != start_ply) {
                continue;
            }
            completed += 1;
            let spec = *st.done();
            let acts_det = realize_pcb_turn(&det, &spec).unwrap_or_else(|e| {
                panic!(
                    "PAIR20 sweep trial={trial} DET failed: {e} | offered={:?} mana={:?} pick={} mw={} ccards={:?} c2a={:?} disps={:?} cs_ops={:?} pcb_cards={:?} gold={} exiled={} durs={:?}",
                    det.spells.as_deref().and_then(|sp| sp.cold.offered),
                    det.spells.as_deref().map(|sp| sp.mana),
                    spec.spells.pick_offer,
                    spec.spells.use_mana_well,
                    spec.spells.combat_cards,
                    spec.spells.cat2a_cards,
                    spec.spells.disps_slice(),
                    spec.spells.cs_terrain_ops_slice(),
                    spec.spells.pcb_cards,
                    spec.spells.pcb_money_spent(),
                    spec.spells.pcb_exiled_mask(),
                    spec.spells.durs_slice(),
                )
            });
            assert!(verify_actions_legal(&det, &acts_det));
            let acts_real = realize_pcb_turn(&s, &spec)
                .unwrap_or_else(|e| panic!("PAIR20 sweep trial={trial} REAL failed: {e}"));
            assert!(verify_actions_legal(&s, &acts_real));
        }
        assert!(completed >= 15, "expected >= 15 completed PAIR20 turns, got {completed}");
        eprintln!(
            "[w39_t1_pair20] Bug A + Bug B + used_chippers + {completed} PAIR20 sweep turns PASS"
        );
    }
}
