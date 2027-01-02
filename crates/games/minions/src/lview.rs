//! The tier-2 head's view of a lattice node (2026-10-06, the user's design).
//!
//! Instead of the steps view's *projected* board (which overwrote an
//! undecided friend when a decided mover claimed its cell, and carried a
//! `next` marker the order-free lattice does not have), a node is the
//! turn's original position plus the decisions so far, side by side:
//!
//! | planes  | what                                                        |
//! |---------|-------------------------------------------------------------|
//! | 0..12   | original units (mover 0..6, opponent 6..12, by `Unit`)      |
//! | 12      | graveyards                                                  |
//! | 13..16  | decided enemy fates: stay, killed, unsummoned (on the enemy) |
//! | 16      | decided friends (on their origin)                           |
//! | 17..23  | final friendly units (by `Unit`), at their final cell: a     |
//! |         | decided move's destination (stays included) or a spawn       |
//! | 23      | the final unit there is a spawn                             |
//! | 24      | (`lview_v2`) decided `spawn == 0` (no spawn on that cell)   |
//!
//! Scalars (the first 13 of the steps layout's 16 in V1; all 16 in `lview_v2`):
//! money of both sides and reinforcements projected through the decisions (kill
//! rebates, unsummoned units' reinforcements, decided spawns' costs), and the
//! turns left. In `lview_v2`, the 4 dead `persistent` reinforcement slots and
//! `sc[13..16]` carry tactical/stage features:
//! - `sc[3]`: `(my_nw - opp_nw) / 20.0`
//! - `sc[6]`: mover's Necromancer empty adjacent escape hexes `/ 6.0`
//! - `sc[8]`: opponent's Necromancer empty adjacent escape hexes `/ 6.0`
//! - `sc[11]`: `(my_gy - opp_gy) / 4.0`
//! - `sc[13]`: `(stage == Stage::Moves) as f32`
//! - `sc[14]`: `(stage == Stage::Spawns) as f32`
//! - `sc[15]`: undecided spawn cells `/ 10.0` in `Stage::Spawns`, else `0.0`
//!
//! Outputs are per cell in separate ranges per kind of variable: fates
//! (`TARGET_*`), moves (offsets), spawns (0 = nothing, else the unit code).
//! [`net_slot`] maps a variable's choice to its slot.

use crate::bitboard::{bit, cells, dilate, has, Bb, FULL};
use crate::game::{byte_mask, cell_side, cell_unit, MinionsState, EXHAUSTED, MAX_TURNS};
use crate::map::{NO_CELL, NUM_CELLS};
use crate::pcb::{PcbCtx, CAT3_RAISE, NUM_CAT3};
use crate::post_cat3::{
    PostCat3State, PORTAL_DONE_CHOICE, POST_MOVE_EXILE_DST, SPAWN_RAISE_ZOMBIE_CHOICE,
};
use crate::spells::{
    encode_rdur_cell_with_terrain, init_offer_alive, multiset_total, offer_slot_bit, EnemyDisp,
    SpellId, SpellTurnSpec, UnitDur, NUM_SPELLS, OFFER_MASK_NONE, RDUR_CHANNELS, RSPELL_CHANNELS,
    RSPELL_WORLD_CHANNELS, TERRAIN_OP_NORMALIZE, TERRAIN_OP_SPELL, TERRAIN_OP_TERRAFORM,
};
use crate::steps::{
    project_end_terrains_and_blockades, write_mp_scalars, SpellEvalCtx, Stage, StepState,
    CS_DISP_BASE_CHOICE, MAX_ACTIVE, N_SCALARS, PCB_DONE_CHOICE, PCB_NECRO_BASE_CHOICE,
};
use crate::turn::{
    move_dest_opt, TurnSpec, MOVE_EXILE, NO_MOVE, N_OFFSETS, TARGET_KILL, TARGET_STAY,
    TARGET_UNSUMMON,
};
use crate::units::{
    RosterRef, TerrainKind, Unit, BUYABLE, D_UNIT, D_UNIT_SPELLS, D_UNIT_SPELLS_W3,
    LEGACY_NUM_BUYABLE, LEGACY_NUM_UNITS, MAX_ROSTER_SLOTS, NUM_BUYABLE, NUM_TERRAINS, NUM_UNITS,
    N_ADV_NECROS,
};

pub const LV_UNITS: usize = 0;
pub const LV_GRAVE: usize = 12;
pub const LV_FATE: usize = 13;
pub const LV_DECIDED: usize = 16;
pub const LV_FINAL: usize = 17;
pub const LV_SPAWNED: usize = 23;
pub const LV_SPAWN_SKIP: usize = 24;
pub const LV_WATER: usize = 25;
pub const LV_PLANES: usize = 24;
pub const LV_SCALARS: usize = 13;
pub const LV_PLANES_V2: usize = 26;
pub const LV_SCALARS_V2: usize = 16;

#[inline]
fn legacy_unit_plane(cell: u8) -> usize {
    let side = usize::from(cell_side(cell));
    let u = cell_unit(cell).index();
    debug_assert!(u < LEGACY_NUM_UNITS);
    LV_UNITS + side * LEGACY_NUM_UNITS + u
}

#[inline]
fn cell_cost(base: &MinionsState, cell: u8) -> i32 {
    base.stats_for(cell_side(cell), cell_unit(cell)).cost as i32
}

#[inline]
fn cell_rebate(base: &MinionsState, cell: u8) -> u16 {
    base.stats_for(cell_side(cell), cell_unit(cell)).rebate
}

/// If `c` holds a non-exhausted friendly `blink` unit in `base`, return its
/// reinforcement slot so decided `MOVE_EXILE` adds `+1` to `reinf[0][slot]`
/// (exact parity with `MinionsState::exile_cell_in_place`).
#[inline]
fn blink_exile_slot(base: &MinionsState, c: u8) -> Option<usize> {
    let cell = base.cells[c as usize];
    if cell == 0 || cell > NUM_UNITS as u8 || (base.pstate[c as usize] & EXHAUSTED != 0) {
        return None;
    }
    let u = cell_unit(cell);
    if base.stats_for(0, u).blink {
        u.reinforcement_slot()
    } else {
        None
    }
}

pub const FATE_SLOTS: usize = 3;
pub const MOVE_SLOTS: usize = N_OFFSETS;
pub const SPAWN_SLOTS: usize = 6;
pub const FATE_OFF: usize = 0;
pub const MOVE_OFF: usize = FATE_SLOTS;
pub const SPAWN_OFF: usize = FATE_SLOTS + MOVE_SLOTS;
/// Legacy 46-slot output layout (`0..3` fates, `3..40` moves, `40..46` spawns).
pub const NET_SLOTS_V46: usize = FATE_SLOTS + MOVE_SLOTS + SPAWN_SLOTS;
/// Appended output slot for [`MOVE_EXILE`] (46).
pub const EXILE_SLOT: usize = NET_SLOTS_V46;
/// Output slots per cell (47 = legacy 46 + [`EXILE_SLOT`]).
pub const NET_SLOTS: usize = NET_SLOTS_V46 + 1;

/// Arbitrary-roster (`arb24`) spawn choice count: `0=skip, 1=Zombie, 2..26=slots 0..23`.
pub const SPAWN_SLOTS_ARB: usize = 2 + MAX_ROSTER_SLOTS;
/// Arbitrary-roster (`arb24`) exile output slot (`3 + 37 + 26 = 66`).
pub const EXILE_SLOT_ARB: usize = FATE_SLOTS + MOVE_SLOTS + SPAWN_SLOTS_ARB;
/// Legacy arbitrary-roster (`arb24`) output slots per cell (`67 = 3 fates + 37 moves + 26 spawns + 1 exile`).
pub const NET_SLOTS_ARB_K67: usize = EXILE_SLOT_ARB + 1;
/// Base output slot for `Stage::PickNecro` advanced Necromancer choices (`slots 67..73`).
pub const PICK_NECRO_OFF: usize = NET_SLOTS_ARB_K67;
/// Number of `Stage::PickNecro` output slots (`6` advanced Necromancers).
pub const PICK_NECRO_SLOTS: usize = N_ADV_NECROS;
/// Extended arbitrary-roster (`arb24` + `adv_necro_sel`) output slots per cell (`73 = 67 + 6`).
pub const NET_SLOTS_ARB_K73: usize = PICK_NECRO_OFF + PICK_NECRO_SLOTS;
/// Spell Era `Stage::EndDurations` `Done` global output slot (`75`, after 8 PickNecro slots `67..75`).
pub const END_DUR_DONE_SLOT: usize = 75;
/// Spell Era Wave-1 Cat 4a spatial duration slots (`76..86`, `SpellId 27..37`).
pub const END_DUR_CAT4A_BASE: usize = 76;
/// Spell Era Wave-1 Cat 4b global `drain` slot (`86`, `SpellId::Drain = 37`).
pub const END_DUR_DRAIN_SLOT: usize = 86;
/// Spell Era Cat 4c reserved spatial duration slots (`87..93`).
pub const END_DUR_CAT4C_BASE: usize = 87;
/// Spell Era `Stage::CardSettlement` global slots (`93..98`).
pub const SETTLE_USE_MANA_WELL_SLOT: usize = 93;
pub const SETTLE_SKIP_MANA_WELL_SLOT: usize = 94;
pub const SETTLE_DISCARD_SPELL_SLOT: usize = 95;
pub const SETTLE_PICK_OFFER_SLOT: usize = 96;
pub const SETTLE_ALT_CARD_SLOT: usize = 97;
/// Spell Era Wave-1/Wave-2 arbitrary-roster output slots per cell (`k98`).
pub const NET_SLOTS_ARB_K98: usize = 98;
/// Spell Era Full-46 arbitrary-roster output slots per cell (`k104`).
pub const NET_SLOTS_ARB_K104: usize = 104;
/// Alias matching Python `LV_SLOTS_SPELLS_K104`.
pub const LV_SLOTS_SPELLS_K104: usize = NET_SLOTS_ARB_K104;
/// PostMoves 1-Cat-3a (`Reposition`/`Retreat`) board-wide move output slot (`104`).
pub const POST_MOVE_REPO1_SLOT: usize = 104;
/// PostMoves 2+-Cat-3a (`Reposition` chain) board-wide move output slot (`105`).
pub const POST_MOVE_REPO2_SLOT: usize = 105;
/// PostPortal (`Portal` swap `src <-> dst`) board-wide output slot (`106`).
pub const POST_PORTAL_SWAP_SLOT: usize = 106;
/// Spawns free `$0` `RaiseZombie` output slot (`107`).
pub const SPAWN_RAISE_ZOMBIE_SLOT: usize = 107;
/// Full-46 + PostMoves/PostPortal/RaiseZombie arbitrary-roster output slots (`k108`).
pub const NET_SLOTS_ARB_K108: usize = 108;
/// Current maximum arbitrary-roster (`arb24`) output slots per cell (`k104` default compat).
pub const NET_SLOTS_ARB: usize = NET_SLOTS_ARB_K104;
/// Full-46 Spell Era unit stat width (`d_unit = 20`: `to_stat_vec_20`).
pub const D_UNIT_SPELLS_FULL: usize = D_UNIT_SPELLS_W3;
/// Padded unit stat width for folded T0/T2 export under Full-46 `d_unit > 16` (`24`).
pub const D_UNIT_PAD_FULL: usize = 24;
/// Legacy arbitrary-roster global scalar vector width (`s18`).
pub const N_GLOBAL_SCALARS_S18: usize = 18;
/// Legacy arbitrary-roster global scalar vector width (`s22` with 4 Necro economy scalars).
pub const N_GLOBAL_SCALARS_S22: usize = 22;
/// Extended arbitrary-roster global scalar vector width (`s36` = `s22` + `used_me[6]` + `used_opp[6]` + `pending[2]`).
pub const N_GLOBAL_SCALARS_S36: usize = 36;
/// Spell Era arbitrary-roster global scalar vector width (`s50` = `s36` + 14 spell scalars).
pub const N_GLOBAL_SCALARS_S50: usize = 50;
/// Current arbitrary-roster global scalar vector width (`rscal` / `nscal`, `s50`).
pub const N_GLOBAL_SCALARS: usize = N_GLOBAL_SCALARS_S50;
/// Static per-slot input width for `RosterT0Net` (`[stat_vec(15), can_buy_me, can_buy_opp]`).
pub const ROSTER_STATIC_DIM: usize = D_UNIT + 2;
/// Static per-slot input width for Spell Era `RosterT0Net` (`[stat_vec(16), can_buy_me, can_buy_opp]`).
pub const ROSTER_STATIC_DIM_SPELLS: usize = D_UNIT_SPELLS + 2;
/// Static per-slot input width for Full-46 Spell Era `RosterT0Net` (`[stat_vec(20), can_buy_me, can_buy_opp]`).
pub const ROSTER_STATIC_DIM_SPELLS_FULL: usize = D_UNIT_SPELLS_FULL + 2;
/// Arbitrary-roster (`arb24`) turn-start board planes (`2 * D_UNIT + 2 = 32`).
pub const ARB_BOARD_PLANES: usize = 2 * D_UNIT + 2;
/// Arbitrary-roster (`arb24`) T2 node board planes (`3 * D_UNIT + 8 = 53`).
pub const T2_ARB_PLANES: usize = 3 * D_UNIT + 8;
/// Arbitrary-roster (`arb24`) T2 plane index for enemy fates (`32..35`).
pub const LV_FATE_ARB: usize = ARB_BOARD_PLANES;
/// Arbitrary-roster (`arb24`) T2 plane index for decided movers (`35`).
pub const LV_DECIDED_ARB: usize = LV_FATE_ARB + 3;
/// Arbitrary-roster (`arb24`) T2 plane index for final friendly unit stats (`36..51`).
pub const LV_FINAL_ARB: usize = LV_DECIDED_ARB + 1;
/// Arbitrary-roster (`arb24`) T2 plane index for spawned flag (`51`).
pub const LV_SPAWNED_ARB: usize = LV_FINAL_ARB + D_UNIT;
/// Arbitrary-roster (`arb24`) T2 plane index for spawn-skip flag (`52`).
pub const LV_SPAWN_SKIP_ARB: usize = LV_SPAWNED_ARB + 1;
/// Cached `RosterT0Net` global matchup context dimension (`t0_ctx`).
pub const T0_CTX_DIM: usize = 32;
/// Cached `RosterT0Net` per-slot contextual embedding dimension (`t0_slot`).
pub const T0_SLOT_DIM: usize = 32;

/// `arb24` per-cell decision flag bitmask (`nflags`, 6-bit `0..=63` legacy / 8-bit `0..=255` Full-46).
pub const NFLAG_STAY: u8 = 1 << 0;
pub const NFLAG_KILL: u8 = 1 << 1;
pub const NFLAG_UNSUMMON: u8 = 1 << 2;
pub const NFLAG_DECIDED: u8 = 1 << 3;
pub const NFLAG_SPAWNED: u8 = 1 << 4;
pub const NFLAG_SPAWN_SKIP: u8 = 1 << 5;
pub const NFLAG_ENEMY_DISPLACED_FROM: u8 = 1 << 6;
pub const NFLAG_ENEMY_DISPLACED_TO: u8 = 1 << 7;

/// The output slot of `choice` for a variable decided at stage `stage` under a
/// specific output-slot layout (`46` legacy, `47` classic+exile, `67`/`73`/`98`/`104` `arb24`).
#[inline]
pub fn net_slot_for(lv_slots: usize, stage: Stage, choice: u8) -> u8 {
    if stage == Stage::Moves && choice == MOVE_EXILE {
        return if lv_slots >= NET_SLOTS_ARB_K67 {
            EXILE_SLOT_ARB as u8
        } else {
            EXILE_SLOT as u8
        };
    }
    if stage == Stage::PostMoves {
        return if choice == POST_MOVE_EXILE_DST {
            EXILE_SLOT_ARB as u8
        } else if lv_slots >= NET_SLOTS_ARB_K108 {
            POST_MOVE_REPO1_SLOT as u8
        } else {
            MOVE_OFF as u8
        };
    }
    if stage == Stage::PostPortal {
        return if choice == PORTAL_DONE_CHOICE {
            END_DUR_DONE_SLOT as u8
        } else if lv_slots >= NET_SLOTS_ARB_K108 {
            POST_PORTAL_SWAP_SLOT as u8
        } else {
            END_DUR_DONE_SLOT as u8
        };
    }
    if stage == Stage::Spawns && choice == SPAWN_RAISE_ZOMBIE_CHOICE {
        return if lv_slots >= NET_SLOTS_ARB_K108 {
            SPAWN_RAISE_ZOMBIE_SLOT as u8
        } else {
            (SPAWN_OFF + 1) as u8
        };
    }
    if stage == Stage::PostCombatBoard {
        return if choice == PCB_DONE_CHOICE {
            END_DUR_DONE_SLOT as u8
        } else if (1..NUM_UNITS as u8).contains(&choice) {
            (SPAWN_OFF + choice as usize) as u8
        } else if choice >= PCB_NECRO_BASE_CHOICE {
            (MOVE_OFF + (choice - PCB_NECRO_BASE_CHOICE) as usize) as u8
        } else {
            END_DUR_DONE_SLOT as u8
        };
    }
    if stage == Stage::CombatSpells {
        return match choice {
            0 => END_DUR_DONE_SLOT as u8,
            1 => 98,
            2..=5 => 97 + choice,
            6 => 103,
            7..=42 => (MOVE_OFF + (choice - 6) as usize) as u8,
            _ => END_DUR_DONE_SLOT as u8,
        };
    }
    let off = match stage {
        Stage::Fates => FATE_OFF,
        Stage::Moves => MOVE_OFF,
        Stage::Spawns | Stage::Terminal => SPAWN_OFF,
        Stage::PickNecro => PICK_NECRO_OFF,
        Stage::EndDurations => END_DUR_DONE_SLOT,
        Stage::CardSettlement => SETTLE_USE_MANA_WELL_SLOT,
        Stage::PostCombatBoard | Stage::CombatSpells | Stage::PostMoves | Stage::PostPortal => {
            unreachable!()
        }
    };
    (off + choice as usize) as u8
}

/// The output slot of `choice` for a variable decided at stage `stage` (classic 47-slot layout).
#[inline]
pub fn net_slot(stage: Stage, choice: u8) -> u8 {
    net_slot_for(NET_SLOTS, stage, choice)
}

/// Pack a Stage-2 `k_pack_v2` 31-bit descriptor:
/// `((local_r as i32) << 21) | ((slot as i32) << 14) | ((src as i32) << 7) | (dst as i32)`.
///
/// Requires `local_r < 1024`, `slot < 128`, `src <= NUM_CELLS` (`NUM_CELLS` = virtual global
/// cell), and `dst < NUM_CELLS` (`0` for global choices).
#[inline]
pub const fn pack_k_pack_v2(local_r: usize, slot: u8, src: u8, dst: u8) -> i32 {
    debug_assert!(local_r < 1024);
    debug_assert!(slot < 128);
    debug_assert!((src as usize) <= NUM_CELLS && src < 128);
    debug_assert!((dst as usize) < NUM_CELLS && dst < 128);
    ((local_r as i32) << 21) | ((slot as i32) << 14) | ((src as i32) << 7) | (dst as i32)
}

/// Single-source-of-truth `(slot, src, dst)` mapping for `k_pack_v2` and `MLTK` v2
/// across all lattice stages.
///
/// Virtual global cell index is `NUM_CELLS as u8` (`100` at `N=10`, `49` at `N=7`).
/// For `CardSettlement` card-id choices (`cell = spell_id < NUM_CELLS`), `src = cell`
/// preserves `spell_id` while `slot_lut[slot]` marks the slot as global (`y_src = g_y`).
#[inline]
pub fn kid_slot_src_dst(lv_slots: usize, node: &StepState, cell: u8, choice: u8) -> (u8, u8, u8) {
    let g_cell = NUM_CELLS as u8;
    match node.stage {
        Stage::PostMoves => {
            let raw_slot = node.post_move_option_slot(cell, choice);
            let slot = if lv_slots >= NET_SLOTS_ARB_K108 || (raw_slot as usize) < lv_slots {
                raw_slot
            } else {
                MOVE_OFF as u8
            };
            let dst = if choice == POST_MOVE_EXILE_DST {
                cell
            } else {
                choice
            };
            (slot, cell, dst)
        }
        Stage::PostPortal => {
            if choice == PORTAL_DONE_CHOICE {
                (END_DUR_DONE_SLOT as u8, g_cell, 0)
            } else {
                let slot = net_slot_for(lv_slots, Stage::PostPortal, choice);
                (slot, cell, choice)
            }
        }
        Stage::Moves => {
            let slot = net_slot_for(lv_slots, Stage::Moves, choice);
            let dst = move_dest_opt(cell as usize, choice).map_or(cell, |d| d as u8);
            (slot, cell, dst)
        }
        Stage::CombatSpells => {
            let slot = net_slot_for(lv_slots, Stage::CombatSpells, choice);
            if choice > CS_DISP_BASE_CHOICE
                && ((choice - CS_DISP_BASE_CHOICE) as usize) < N_OFFSETS
            {
                let k = choice - CS_DISP_BASE_CHOICE;
                let dst = move_dest_opt(cell as usize, k).map_or(cell, |d| d as u8);
                (slot, cell, dst)
            } else if (cell as usize) < NUM_CELLS {
                (slot, cell, cell)
            } else {
                (slot, g_cell, 0)
            }
        }
        Stage::PostCombatBoard => {
            let slot = net_slot_for(lv_slots, Stage::PostCombatBoard, choice);
            if choice >= PCB_NECRO_BASE_CHOICE
                && ((choice - PCB_NECRO_BASE_CHOICE) as usize) < N_OFFSETS
            {
                let k = choice - PCB_NECRO_BASE_CHOICE;
                let dst = move_dest_opt(cell as usize, k).map_or(cell, |d| d as u8);
                (slot, cell, dst)
            } else if (cell as usize) < NUM_CELLS {
                (slot, cell, cell)
            } else {
                (slot, g_cell, 0)
            }
        }
        Stage::Spawns => {
            let slot = net_slot_for(lv_slots, Stage::Spawns, choice);
            (slot, cell, cell)
        }
        Stage::Fates
        | Stage::PickNecro
        | Stage::EndDurations
        | Stage::CardSettlement
        | Stage::Terminal => {
            let slot = net_slot_for(lv_slots, node.stage, choice);
            if (cell as usize) < NUM_CELLS {
                (slot, cell, cell)
            } else {
                (slot, g_cell, 0)
            }
        }
    }
}

/// The decisions of a (partial) turn: which enemies are fated, which
/// friends' moves and which spawn cells are decided; choices from `spec`.
struct Decided<'a> {
    spec: &'a TurnSpec,
    fated: Bb,
    movers: Bb,
    spawns: Bb,
}

fn decided_of(s: &StepState) -> Decided<'_> {
    let all = |v: &[u8]| v.iter().fold(0, |b, &c| b | bit(c));
    let (fated, movers, spawns) = match s.stage {
        Stage::Fates => (all(&s.enemies[..s.idx]), 0, 0),
        Stage::Moves => (all(&s.enemies), all(&s.friends[..s.idx]), 0),
        Stage::Spawns => (
            all(&s.enemies),
            all(&s.friends),
            all(&s.spawn_cells[..s.idx]),
        ),
        Stage::PostCombatBoard
        | Stage::PostMoves
        | Stage::PostPortal
        | Stage::EndDurations
        | Stage::CardSettlement => (
            s.base.side_bb(1),
            s.base.side_bb(0),
            all(&s.spawn_cells),
        ),
        Stage::Terminal => {
            if s.spec.spells.pcb_mode >= 1 {
                (s.base.side_bb(1), s.base.side_bb(0), all(&s.spawn_cells))
            } else {
                (all(&s.enemies), all(&s.friends), all(&s.spawn_cells))
            }
        }
        Stage::CombatSpells => (all(&s.enemies), all(&s.friends), all(&s.spawn_cells)),
        Stage::PickNecro => (0, 0, 0),
    };
    Decided {
        spec: &s.spec,
        fated,
        movers,
        spawns,
    }
}

/// Precomputed turn-start (`base`) features shared across sibling nodes of the
/// same turn (e.g. multiple `ExpandReq`s in `lattice_ort::prepare_batch`).
pub(crate) struct BasePrecomp {
    base_act: [u16; MAX_ACTIVE],
    base_len: u8,
    board_nw: [i32; 2],
    my_bb: Bb,
    opp_bb: Bb,
    my_necro: Option<u8>,
    opp_necro: Option<u8>,
    /// True if either side has >1 necromancer (impossible in real games; triggers
    /// exact full-scan fallback for synthetic multi-necromancer test boards).
    multi_necro: bool,
}

/// Precompute turn-start plane indices and (when `v2`) board-only tactical
/// aggregates for `base` in one bitboard pass.
pub(crate) fn precompute_base(base: &MinionsState, v2: bool) -> BasePrecomp {
    let mut base_act = [0u16; MAX_ACTIVE];
    let mut len = 0usize;
    let mut board_nw = [0i32; 2];
    let mut my_bb: Bb = 0;
    let mut opp_bb: Bb = 0;
    let mut my_necro: Option<u8> = None;
    let mut opp_necro: Option<u8> = None;
    let mut multi_necro = false;

    let occ = byte_mask(&base.cells, 1, 2 * NUM_UNITS as u8);
    let gy = base.graveyards;
    let water = base.water;
    for c in cells(occ | gy | water) {
        let cell = base.cells[c as usize];
        if cell != 0 {
            if len < MAX_ACTIVE {
                base_act[len] = (legacy_unit_plane(cell) * NUM_CELLS + c as usize) as u16;
                len += 1;
            }
            if v2 {
                if cell <= NUM_UNITS as u8 {
                    board_nw[0] += cell_cost(base, cell);
                    my_bb |= bit(c);
                    if cell == 1 {
                        if my_necro.is_some() {
                            multi_necro = true;
                        }
                        my_necro = Some(c);
                    }
                } else {
                    board_nw[1] += cell_cost(base, cell);
                    opp_bb |= bit(c);
                    if cell == 1 + NUM_UNITS as u8 {
                        if opp_necro.is_some() {
                            multi_necro = true;
                        }
                        opp_necro = Some(c);
                    }
                }
            }
        }
        if has(gy, c) && len < MAX_ACTIVE {
            base_act[len] = (LV_GRAVE * NUM_CELLS + c as usize) as u16;
            len += 1;
        }
        if has(water, c) && len < MAX_ACTIVE {
            base_act[len] = (LV_WATER * NUM_CELLS + c as usize) as u16;
            len += 1;
        }
    }

    BasePrecomp {
        base_act,
        base_len: len as u8,
        board_nw,
        my_bb,
        opp_bb,
        my_necro,
        opp_necro,
        multi_necro,
    }
}

/// [`node_features_ver`] reusing a precomputed [`BasePrecomp`] for `s.base`.
pub(crate) fn node_features_with_base(
    s: &StepState,
    pre: &BasePrecomp,
    v2: bool,
    act: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) {
    if v2 {
        node_features_with_base_impl::<true>(s, pre, act, sc);
    } else {
        node_features_with_base_impl::<false>(s, pre, act, sc);
    }
}

fn node_features_with_base_impl<const V2: bool>(
    s: &StepState,
    pre: &BasePrecomp,
    act: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) {
    let d = decided_of(s);
    act.clear();
    if act.capacity() < MAX_ACTIVE {
        act.reserve(MAX_ACTIVE);
    }
    act.extend_from_slice(&pre.base_act[..pre.base_len as usize]);
    decided_planes_impl::<V2>(&s.base, &d, d.fated, d.movers, d.spawns, act);
    act.truncate(MAX_ACTIVE);
    if let (Stage::Spawns, Some(p)) = (s.stage, s.post()) {
        post_only_scalars::<V2>(s, p, sc);
    } else {
        scalars_with_board::<V2>(
            &s.base,
            &d,
            Some((
                pre.board_nw,
                pre.my_bb,
                pre.opp_bb,
                pre.my_necro,
                pre.opp_necro,
                pre.multi_necro,
            )),
            sc,
        );
        if V2 {
            stage_scalars(s, sc);
        }
    }
}

fn encode_impl<const V2: bool>(
    base: &MinionsState,
    d: &Decided,
    act: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) {
    act.clear();
    if act.capacity() < MAX_ACTIVE {
        act.reserve(MAX_ACTIVE);
    }
    let mut board_nw = [0i32; 2];
    let mut my_bb: Bb = 0;
    let mut opp_bb: Bb = 0;
    let mut my_necro: Option<u8> = None;
    let mut opp_necro: Option<u8> = None;
    let mut multi_necro = false;

    let occ = byte_mask(&base.cells, 1, 2 * NUM_UNITS as u8);
    let gy = base.graveyards;
    let water = base.water;
    for c in cells(occ | gy | water) {
        let cell = base.cells[c as usize];
        if cell != 0 {
            act.push((legacy_unit_plane(cell) * NUM_CELLS + c as usize) as u16);
            if V2 {
                if cell <= NUM_UNITS as u8 {
                    board_nw[0] += cell_cost(base, cell);
                    my_bb |= bit(c);
                    if cell == 1 {
                        if my_necro.is_some() {
                            multi_necro = true;
                        }
                        my_necro = Some(c);
                    }
                } else {
                    board_nw[1] += cell_cost(base, cell);
                    opp_bb |= bit(c);
                    if cell == 1 + NUM_UNITS as u8 {
                        if opp_necro.is_some() {
                            multi_necro = true;
                        }
                        opp_necro = Some(c);
                    }
                }
            }
        }
        if has(gy, c) {
            act.push((LV_GRAVE * NUM_CELLS + c as usize) as u16);
        }
        if has(water, c) {
            act.push((LV_WATER * NUM_CELLS + c as usize) as u16);
        }
    }
    decided_planes_impl::<V2>(base, d, d.fated, d.movers, d.spawns, act);
    act.truncate(MAX_ACTIVE);
    scalars_with_board::<V2>(
        base,
        d,
        V2.then_some((board_nw, my_bb, opp_bb, my_necro, opp_necro, multi_necro)),
        sc,
    );
}

/// Emit turn-start base planes only (used when `Stage::Spawns` reads scalars
/// directly from `s.post`, avoiding base tactical-scalar accumulation).
fn base_planes_only(base: &MinionsState, act: &mut Vec<u16>) {
    act.clear();
    if act.capacity() < MAX_ACTIVE {
        act.reserve(MAX_ACTIVE);
    }
    let occ = byte_mask(&base.cells, 1, 2 * NUM_UNITS as u8);
    let gy = base.graveyards;
    let water = base.water;
    for c in cells(occ | gy | water) {
        let cell = base.cells[c as usize];
        if cell != 0 {
            act.push((legacy_unit_plane(cell) * NUM_CELLS + c as usize) as u16);
        }
        if has(gy, c) {
            act.push((LV_GRAVE * NUM_CELLS + c as usize) as u16);
        }
        if has(water, c) {
            act.push((LV_WATER * NUM_CELLS + c as usize) as u16);
        }
    }
}

/// The plane features of the decided cells among `fated`, `movers` and
/// `spawns` (subsets of `d`'s), in [`encode_impl`]'s order.
fn decided_planes_impl<const V2: bool>(
    base: &MinionsState,
    d: &Decided,
    fated: Bb,
    movers: Bb,
    spawns: Bb,
    act: &mut Vec<u16>,
) {
    let mut push = |p: usize, c: u8| act.push((p * NUM_CELLS + c as usize) as u16);
    for e in cells(fated) {
        let plane = match d.spec.targets[e as usize] {
            TARGET_STAY => 0,
            TARGET_KILL => 1,
            TARGET_UNSUMMON => 2,
            _ => continue,
        };
        push(LV_FATE + plane, e);
    }
    for f in cells(movers) {
        push(LV_DECIDED, f);
        let k = d.spec.moves[f as usize];
        if k == MOVE_EXILE {
            // Exiled unit has LV_DECIDED on its origin and no LV_FINAL plane.
            continue;
        }
        // a decided mover that stays (NO_MOVE) ends on its own cell (2026-11-04: indexed MOVE_DEST with 255 and
        // panicked two workers in a 32-in-flight run)
        let dest = if k == NO_MOVE {
            f
        } else {
            move_dest_opt(f as usize, k).map_or(NO_CELL, |x| x as u8)
        };
        let cell = base.cells[f as usize];
        if cell != 0 && (dest as usize) < NUM_CELLS {
            let u = cell_unit(cell).index();
            if u < LEGACY_NUM_UNITS {
                push(LV_FINAL + u, dest);
            }
        }
    }
    for c in cells(spawns) {
        let code = d.spec.spawns[c as usize];
        if code == 0 {
            if V2 {
                push(LV_SPAWN_SKIP, c);
            }
            continue;
        }
        if (code as usize) >= LEGACY_NUM_UNITS {
            continue;
        }
        push(LV_FINAL + code as usize, c);
        push(LV_SPAWNED, c);
    }
}

type BoardSummary = ([i32; 2], Bb, Bb, Option<u8>, Option<u8>, bool);

/// [`encode_impl`]'s scalars: money and reinforcements after the decided fates'
/// rebates and unsummons and the decided spawns, and the turns left (plus
/// `lview_v2` projected net-worth diff, Necromancer escape counts, and
/// graveyard diff when `v2` is true).
#[cfg(test)]
fn scalars_ver(base: &MinionsState, d: &Decided, v2: bool, sc: &mut [f32; N_SCALARS]) {
    if v2 {
        scalars_with_board::<true>(base, d, None, sc);
    } else {
        scalars_with_board::<false>(base, d, None, sc);
    }
}

fn scalars_with_board<const V2: bool>(
    base: &MinionsState,
    d: &Decided,
    board: Option<BoardSummary>,
    sc: &mut [f32; N_SCALARS],
) {
    let mut money = base.money;
    let mut reinf = base.reinforcements;
    for e in cells(d.fated) {
        let t = d.spec.targets[e as usize];
        let cell = base.cells[e as usize];
        if cell != 0 {
            let side = usize::from(cell_side(cell));
            if t == TARGET_KILL {
                money[side] = money[side].saturating_add(cell_rebate(base, cell));
            } else if t == TARGET_UNSUMMON {
                let u_idx = cell_unit(cell).index();
                if u_idx > 0 {
                    reinf[side][u_idx - 1] = reinf[side][u_idx - 1].saturating_add(1);
                }
            }
        }
    }
    for f in cells(d.movers) {
        if d.spec.moves[f as usize] == MOVE_EXILE {
            if let Some(slot) = blink_exile_slot(base, f) {
                reinf[0][slot] = reinf[0][slot].saturating_add(1);
            }
        }
    }
    for c in cells(d.spawns) {
        let code = d.spec.spawns[c as usize];
        if code == 0 || (code as usize) >= NUM_UNITS {
            continue;
        }
        // A spawn takes a reinforcement, or buys one first.
        let slot = code as usize - 1;
        if reinf[0][slot] > 0 {
            reinf[0][slot] -= 1;
        } else {
            money[0] = money[0].saturating_sub(base.buyable_stats(Unit(code)).cost);
        }
    }
    sc.fill(0.0);
    sc[0] = f32::from(money[0]) / 10.0;
    sc[1] = f32::from(money[1]) / 10.0;
    for (side, r) in reinf.iter().enumerate() {
        for (slot, &n) in r[..LEGACY_NUM_BUYABLE].iter().enumerate() {
            sc[2 + side * 5 + slot] = f32::from(n);
        }
    }
    sc[12] = f32::from(base.turns_left().min(MAX_TURNS)) / f32::from(MAX_TURNS);
    write_mp_scalars(base, sc);
    if V2 {
        match board {
            Some((board_nw, base_my_bb, base_opp_bb, base_my_necro, base_opp_necro, false)) => {
                v2_board_scalars_from_summary(
                    base,
                    d,
                    &money,
                    &reinf,
                    board_nw,
                    base_my_bb,
                    base_opp_bb,
                    base_my_necro,
                    base_opp_necro,
                    sc,
                );
            }
            _ => v2_board_scalars(base, d, &money, &reinf, sc),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn v2_board_scalars_from_summary(
    base: &MinionsState,
    d: &Decided,
    money: &[u16; 2],
    reinf: &[[u8; NUM_BUYABLE]; 2],
    board_nw: [i32; 2],
    base_my_bb: Bb,
    base_opp_bb: Bb,
    base_my_necro: Option<u8>,
    base_opp_necro: Option<u8>,
    sc: &mut [f32; N_SCALARS],
) {
    let mut nw = [
        i32::from(money[0]) + board_nw[0],
        i32::from(money[1]) + board_nw[1],
    ];
    for side in 0..2 {
        for (slot, &n) in reinf[side].iter().enumerate() {
            if n > 0 {
                nw[side] += i32::from(n) * base.buyable_stats(BUYABLE[slot]).cost as i32;
            }
        }
    }

    let moved_my = base_my_bb & d.movers;
    let mut my_bb = base_my_bb & !moved_my;
    let mut my_necro = base_my_necro;
    for c in cells(moved_my) {
        let k = d.spec.moves[c as usize];
        if k == MOVE_EXILE {
            nw[0] -= cell_cost(base, base.cells[c as usize]);
            if base_my_necro == Some(c) {
                my_necro = None;
            }
            continue;
        }
        let dest = if k == NO_MOVE {
            c
        } else {
            move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8)
        };
        if (dest as usize) < NUM_CELLS {
            my_bb |= bit(dest);
            if base_my_necro == Some(c) {
                my_necro = Some(dest);
            }
        } else if base_my_necro == Some(c) {
            my_necro = None;
        }
    }

    let mut opp_bb = base_opp_bb;
    let mut opp_necro = base_opp_necro;
    for c in cells(base_opp_bb & d.fated) {
        if matches!(
            d.spec.targets[c as usize],
            TARGET_KILL | TARGET_UNSUMMON
        ) {
            nw[1] -= cell_cost(base, base.cells[c as usize]);
            opp_bb &= !bit(c);
            if base_opp_necro == Some(c) {
                opp_necro = None;
            }
        }
    }

    for c in cells(d.spawns) {
        let code = d.spec.spawns[c as usize];
        if code != 0 && (code as usize) < NUM_UNITS {
            nw[0] += base.buyable_stats(Unit(code)).cost as i32;
            my_bb |= bit(c);
        }
    }

    let my_esc = necro_escape_count(
        my_necro,
        base.necros[0].def.is_flying(),
        my_bb,
        opp_bb,
        base.water,
    );
    let opp_esc = necro_escape_count(
        opp_necro,
        base.necros[1].def.is_flying(),
        my_bb,
        opp_bb,
        base.water,
    );
    let my_gy = (my_bb & base.graveyards).count_ones() as i32;
    let opp_gy = (opp_bb & base.graveyards).count_ones() as i32;

    sc[3] = (nw[0] - nw[1]) as f32 / 20.0;
    sc[6] = my_esc as f32 / 6.0;
    sc[8] = opp_esc as f32 / 6.0;
    sc[11] = (my_gy - opp_gy) as f32 / 4.0;
}

fn v2_board_scalars(
    base: &MinionsState,
    d: &Decided,
    money: &[u16; 2],
    reinf: &[[u8; NUM_BUYABLE]; 2],
    sc: &mut [f32; N_SCALARS],
) {
    let mut nw = [i32::from(money[0]), i32::from(money[1])];
    for side in 0..2 {
        for (slot, &n) in reinf[side].iter().enumerate() {
            if n > 0 {
                nw[side] += i32::from(n) * base.buyable_stats(BUYABLE[slot]).cost as i32;
            }
        }
    }
    let mut my_bb: Bb = 0;
    let mut opp_bb: Bb = 0;
    let mut my_necro: Option<u8> = None;
    let mut opp_necro: Option<u8> = None;
    for c in cells(byte_mask(&base.cells, 1, 2 * NUM_UNITS as u8)) {
        let cell = base.cells[c as usize];
        if cell <= NUM_UNITS as u8 {
            if has(d.movers, c) {
                let k = d.spec.moves[c as usize];
                if k == MOVE_EXILE {
                    continue;
                }
                nw[0] += cell_cost(base, cell);
                let dest = if k == NO_MOVE {
                    c
                } else {
                    move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8)
                };
                if (dest as usize) < NUM_CELLS {
                    my_bb |= bit(dest);
                    if cell == 1 {
                        my_necro = Some(dest);
                    }
                }
            } else {
                nw[0] += cell_cost(base, cell);
                my_bb |= bit(c);
                if cell == 1 {
                    my_necro = Some(c);
                }
            }
        } else {
            let removed = has(d.fated, c)
                && matches!(
                    d.spec.targets[c as usize],
                    TARGET_KILL | TARGET_UNSUMMON
                );
            if !removed {
                nw[1] += cell_cost(base, cell);
                opp_bb |= bit(c);
                if cell == 1 + NUM_UNITS as u8 {
                    opp_necro = Some(c);
                }
            }
        }
    }
    for c in cells(d.spawns) {
        let code = d.spec.spawns[c as usize];
        if code != 0 && (code as usize) < NUM_UNITS {
            nw[0] += base.buyable_stats(Unit(code)).cost as i32;
            my_bb |= bit(c);
        }
    }
    let my_esc = necro_escape_count(
        my_necro,
        base.necros[0].def.is_flying(),
        my_bb,
        opp_bb,
        base.water,
    );
    let opp_esc = necro_escape_count(
        opp_necro,
        base.necros[1].def.is_flying(),
        my_bb,
        opp_bb,
        base.water,
    );
    let my_gy = (my_bb & base.graveyards).count_ones() as i32;
    let opp_gy = (opp_bb & base.graveyards).count_ones() as i32;

    sc[3] = (nw[0] - nw[1]) as f32 / 20.0;
    sc[6] = my_esc as f32 / 6.0;
    sc[8] = opp_esc as f32 / 6.0;
    sc[11] = (my_gy - opp_gy) as f32 / 4.0;
}

/// A lattice node's features (a turn start included: nothing decided).
pub fn node_features(s: &StepState, act: &mut Vec<u16>, sc: &mut [f32; N_SCALARS]) {
    node_features_ver(s, false, act, sc);
}

/// A lattice node's `lview_v2` features.
pub fn node_features_v2(s: &StepState, act: &mut Vec<u16>, sc: &mut [f32; N_SCALARS]) {
    node_features_ver(s, true, act, sc);
}

/// A lattice node's features in V1 (`v2 = false`) or `lview_v2` (`v2 = true`).
pub fn node_features_ver(s: &StepState, v2: bool, act: &mut Vec<u16>, sc: &mut [f32; N_SCALARS]) {
    if v2 {
        node_features_impl::<true>(s, act, sc);
    } else {
        node_features_impl::<false>(s, act, sc);
    }
}

fn node_features_impl<const V2: bool>(
    s: &StepState,
    act: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) {
    let d = decided_of(s);
    if let (Stage::Spawns, Some(p)) = (s.stage, s.post()) {
        base_planes_only(&s.base, act);
        decided_planes_impl::<V2>(&s.base, &d, d.fated, d.movers, d.spawns, act);
        act.truncate(MAX_ACTIVE);
        post_only_scalars::<V2>(s, p, sc);
    } else {
        encode_impl::<V2>(&s.base, &d, act, sc);
        if V2 {
            stage_scalars(s, sc);
        }
    }
}

/// [`node_features`]' scalars alone.
pub fn node_scalars(s: &StepState, sc: &mut [f32; N_SCALARS]) {
    node_scalars_ver(s, false, sc);
}

/// [`node_features_v2`]' scalars alone.
pub fn node_scalars_v2(s: &StepState, sc: &mut [f32; N_SCALARS]) {
    node_scalars_ver(s, true, sc);
}

/// [`node_features_ver`]' scalars alone.
pub fn node_scalars_ver(s: &StepState, v2: bool, sc: &mut [f32; N_SCALARS]) {
    if v2 {
        node_scalars_impl::<true>(s, sc);
    } else {
        node_scalars_impl::<false>(s, sc);
    }
}

fn node_scalars_impl<const V2: bool>(s: &StepState, sc: &mut [f32; N_SCALARS]) {
    if let (Stage::Spawns, Some(p)) = (s.stage, s.post()) {
        post_only_scalars::<V2>(s, p, sc);
    } else {
        scalars_with_board::<V2>(&s.base, &decided_of(s), None, sc);
        if V2 {
            stage_scalars(s, sc);
        }
    }
}

/// The plane features `child` has beyond `parent` (`child` = `parent` plus
/// decisions, same turn start): false when that does not hold (a decided
/// cell went away), and the caller recomputes from scratch. Untruncated
/// (the caller checks the `MAX_ACTIVE` bound).
pub fn step_added_planes(parent: &StepState, child: &StepState, out: &mut Vec<u16>) -> bool {
    step_added_planes_ver(parent, child, false, out)
}

/// [`step_added_planes`] in `lview_v2`.
pub fn step_added_planes_v2(parent: &StepState, child: &StepState, out: &mut Vec<u16>) -> bool {
    step_added_planes_ver(parent, child, true, out)
}

/// [`step_added_planes`] in V1 or `lview_v2`.
pub fn step_added_planes_ver(
    parent: &StepState,
    child: &StepState,
    v2: bool,
    out: &mut Vec<u16>,
) -> bool {
    out.clear();
    let (p, c) = (decided_of(parent), decided_of(child));
    if p.fated & !c.fated != 0 || p.movers & !c.movers != 0 || p.spawns & !c.spawns != 0 {
        return false;
    }
    if v2 {
        decided_planes_impl::<true>(
            &child.base,
            &c,
            c.fated & !p.fated,
            c.movers & !p.movers,
            c.spawns & !p.spawns,
            out,
        );
    } else {
        decided_planes_impl::<false>(
            &child.base,
            &c,
            c.fated & !p.fated,
            c.movers & !p.movers,
            c.spawns & !p.spawns,
            out,
        );
    }
    true
}

/// [`step_added_planes`] and the child's [`node_scalars`] in one pass.
pub fn step_delta_parts(
    parent: &StepState,
    child: &StepState,
    out: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) -> bool {
    step_delta_parts_ver(parent, child, false, out, sc)
}

/// [`step_delta_parts`] in `lview_v2`.
pub fn step_delta_parts_v2(
    parent: &StepState,
    child: &StepState,
    out: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) -> bool {
    step_delta_parts_ver(parent, child, true, out, sc)
}

/// [`step_delta_parts`] in V1 or `lview_v2`.
pub fn step_delta_parts_ver(
    parent: &StepState,
    child: &StepState,
    v2: bool,
    out: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) -> bool {
    if v2 {
        step_delta_parts_impl::<true>(parent, child, out, sc)
    } else {
        step_delta_parts_impl::<false>(parent, child, out, sc)
    }
}

fn step_delta_parts_impl<const V2: bool>(
    parent: &StepState,
    child: &StepState,
    out: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) -> bool {
    out.clear();
    let (p, c) = (decided_of(parent), decided_of(child));
    if p.fated & !c.fated != 0 || p.movers & !c.movers != 0 || p.spawns & !c.spawns != 0 {
        return false;
    }
    decided_planes_impl::<V2>(
        &child.base,
        &c,
        c.fated & !p.fated,
        c.movers & !p.movers,
        c.spawns & !p.spawns,
        out,
    );
    if let (Stage::Spawns, Some(post)) = (child.stage, child.post()) {
        post_only_scalars::<V2>(child, post, sc);
    } else {
        scalars_with_board::<V2>(&child.base, &c, None, sc);
        if V2 {
            stage_scalars(child, sc);
        }
    }
    true
}

#[inline]
fn stage_scalars(s: &StepState, sc: &mut [f32; N_SCALARS]) {
    sc[13] = (s.stage == Stage::Moves) as u8 as f32;
    sc[14] = (s.stage == Stage::Spawns) as u8 as f32;
    sc[15] = if s.stage == Stage::Spawns {
        s.spawn_cells.len().saturating_sub(s.idx) as f32 / 10.0
    } else {
        0.0
    };
}

/// Complete `sc[0..N_SCALARS]` for a `Stage::Spawns` node with realized `post`
/// state in a single occupied-cell bitboard pass (skipping redundant projection
/// from `s.base`).
fn post_only_scalars<const V2: bool>(
    s: &StepState,
    p: &MinionsState,
    sc: &mut [f32; N_SCALARS],
) {
    sc[0] = f32::from(p.money[0]) / 10.0;
    sc[1] = f32::from(p.money[1]) / 10.0;
    for (side, r) in p.reinforcements.iter().enumerate() {
        for (slot, &n) in r[..LEGACY_NUM_BUYABLE].iter().enumerate() {
            if V2 && p.buyable_stats(BUYABLE[slot]).persistent {
                continue;
            }
            sc[2 + side * 5 + slot] = f32::from(n);
        }
    }
    sc[12] = f32::from(s.base.turns_left().min(MAX_TURNS)) / f32::from(MAX_TURNS);
    write_mp_scalars(&s.base, sc);
    if V2 {
        let mut nw = [i32::from(p.money[0]), i32::from(p.money[1])];
        for side in 0..2 {
            for (slot, &n) in p.reinforcements[side].iter().enumerate() {
                if n > 0 {
                    nw[side] += i32::from(n) * p.buyable_stats(BUYABLE[slot]).cost as i32;
                }
            }
        }
        let mut my_bb: Bb = 0;
        let mut opp_bb: Bb = 0;
        let mut my_necro: Option<u8> = None;
        let mut opp_necro: Option<u8> = None;
        for c in cells(byte_mask(&p.cells, 1, 2 * NUM_UNITS as u8)) {
            let cell = p.cells[c as usize];
            if cell <= NUM_UNITS as u8 {
                nw[0] += cell_cost(p, cell);
                my_bb |= bit(c);
                if cell == 1 && my_necro.is_none() {
                    my_necro = Some(c);
                }
            } else {
                nw[1] += cell_cost(p, cell);
                opp_bb |= bit(c);
                if cell == 1 + NUM_UNITS as u8 && opp_necro.is_none() {
                    opp_necro = Some(c);
                }
            }
        }
        let my_esc = necro_escape_count(
            my_necro,
            p.necros[0].def.is_flying(),
            my_bb,
            opp_bb,
            p.water,
        );
        let opp_esc = necro_escape_count(
            opp_necro,
            p.necros[1].def.is_flying(),
            my_bb,
            opp_bb,
            p.water,
        );
        let gy_diff =
            (my_bb & p.graveyards).count_ones() as i32 - (opp_bb & p.graveyards).count_ones() as i32;
        sc[3] = (nw[0] - nw[1]) as f32 / 20.0;
        sc[6] = my_esc as f32 / 6.0;
        sc[8] = opp_esc as f32 / 6.0;
        sc[11] = gy_diff as f32 / 4.0;
        sc[13] = 0.0;
        sc[14] = 1.0;
        sc[15] = s.spawn_cells.len().saturating_sub(s.idx) as f32 / 10.0;
    } else {
        sc[13] = 0.0;
        sc[14] = 0.0;
        sc[15] = 0.0;
    }
}

/// The features of a complete declaration `spec` of the turn starting at
/// `start` (every variable decided): what the energy is read from.
pub fn decl_features(
    start: &StepState,
    spec: &TurnSpec,
    act: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) {
    decl_features_ver(start, spec, false, act, sc);
}

/// [`decl_features`] in `lview_v2`.
pub fn decl_features_v2(
    start: &StepState,
    spec: &TurnSpec,
    act: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) {
    decl_features_ver(start, spec, true, act, sc);
}

/// [`decl_features`] in V1 or `lview_v2`.
pub fn decl_features_ver(
    start: &StepState,
    spec: &TurnSpec,
    v2: bool,
    act: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) {
    let all = |v: &[u8]| v.iter().fold(0, |b, &c| b | bit(c));
    let (fated, movers) = if start.is_lazy_turn() || spec.spells.pcb_mode >= 1 {
        (start.base.side_bb(1), start.base.side_bb(0))
    } else {
        (all(&start.enemies), all(&start.friends))
    };
    let d = Decided {
        spec,
        fated,
        movers,
        spawns: byte_mask(&spec.spawns, 1, u8::MAX),
    };
    if v2 {
        encode_impl::<true>(&start.base, &d, act, sc);
    } else {
        encode_impl::<false>(&start.base, &d, act, sc);
    }
}

/// The turn starting at `start` with every variable decided as in `spec`
/// (a complete declaration): its [`node_features`] are [`decl_features`],
/// so an expansion request on it (no kids) reads the declaration's energy.
pub fn decl_state(start: &StepState, spec: &TurnSpec) -> StepState {
    let mut s = start.clone();
    s.ensure_turn_lists();
    s.spec = *spec;
    s.spawn_cells = cells(byte_mask(&spec.spawns, 1, u8::MAX)).collect();
    s.stage = Stage::Terminal;
    s.idx = 0;
    s.set_post(None);
    s
}

/// Sparse features as a record's bytes (`MAX_ACTIVE` u16 indices, then the
/// scalars as f32): the active count.
pub fn push_features(act: &[u16], sc: &[f32; N_SCALARS], out: &mut Vec<u8>) -> u8 {
    const REC_BYTES: usize = MAX_ACTIVE * 2 + N_SCALARS * 4;
    let mut buf = [0u8; REC_BYTES];
    let n = act.len().min(MAX_ACTIVE);
    for (i, &x) in act[..n].iter().enumerate() {
        buf[i * 2..i * 2 + 2].copy_from_slice(&x.to_le_bytes());
    }
    let sc_off = MAX_ACTIVE * 2;
    for (i, &x) in sc.iter().enumerate() {
        buf[sc_off + i * 4..sc_off + i * 4 + 4].copy_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(&buf);
    n as u8
}

// ── Arbitrary-roster (`arb24`) compact turn & node input builders ────────────

/// Compact mover-relative turn-start inputs for `arb24` (`tier1.onnx` / `MSTA` / `MLA2` / `MLAE`).
#[derive(Clone, Debug, PartialEq)]
pub struct ArbTurnInputs {
    /// `0` empty, `1..=26` mover unit `u = code - 1`, `27..=52` opp unit `u = code - 27`.
    pub rboard: [u8; NUM_CELLS],
    /// `b0 = graveyard`, `b1 = water` (`0..=3`).
    pub rterr: [u8; NUM_CELLS],
    /// Mover-relative `[me, opp]` reinforcement counts for variable roster slots `0..23`.
    pub rreinf: [[u8; 2]; MAX_ROSTER_SLOTS],
    /// 50 mover-relative global scalars (`rscal[9..12] == 0.0` & `rscal[46..48] == 0.0` at turn start).
    pub rscal: [f32; N_GLOBAL_SCALARS],
    /// Mover-observable-ONLY spell counts `[my_hand, pub_spent, my_passed, offer_mask]` (`[4, 46]`).
    pub rspell: [[u8; NUM_SPELLS]; RSPELL_CHANNELS],
    /// Dual-hand world spell counts `[my_hand, opp_hand, pub_spent, my_passed, offer_mask]` (`[5, 46]`).
    /// Strictly for determinized worlds in `Tier1` (`tier1_world_head`) and completed self-play training targets.
    pub rspell_world: [[u8; NUM_SPELLS]; RSPELL_WORLD_CHANNELS],
    /// Turn-start active board durations `[def_shift, def_add.min(255), atk_red, flags]` (`[CELLS, 4]`).
    pub rdur: [[u8; RDUR_CHANNELS]; NUM_CELLS],
}

/// Compact mover-relative lattice-node inputs for `arb24` (`tier2.onnx` / `MLA2` / `MLAE`).
#[derive(Clone, Debug, PartialEq)]
pub struct ArbNodeInputs {
    /// `0` empty, `1..=26` final friendly unit `u = code - 1` at move dest or spawn cell.
    pub nfinal: [u8; NUM_CELLS],
    /// 6-bit mask: `NFLAG_STAY | NFLAG_KILL | NFLAG_UNSUMMON | NFLAG_DECIDED | NFLAG_SPAWNED | NFLAG_SPAWN_SKIP`.
    pub nflags: [u8; NUM_CELLS],
    /// Mover-relative `[me, opp]` projected reinforcement counts for variable roster slots `0..23`.
    pub nreinf: [[u8; 2]; MAX_ROSTER_SLOTS],
    /// 50 mover-relative projected global + stage + MP + Necro + spell scalars.
    pub nscal: [f32; N_GLOBAL_SCALARS],
    /// Projected mover-observable-ONLY spell counts (`[4, 46]`).
    pub nspell: [[u8; NUM_SPELLS]; RSPELL_CHANNELS],
    /// Newly cast EOT durations this turn (`[CELLS, 4]`, closed-form canonical; all-zero before `EndDurations`).
    pub ndur: [[u8; RDUR_CHANNELS]; NUM_CELLS],
}

/// Precomputed turn-start board summary & [`ArbTurnInputs`] shared across sibling
/// nodes of the same turn in `lattice_ort::prepare_batch_arb`.
pub(crate) struct ArbBasePrecomp {
    pub(crate) turn: ArbTurnInputs,
    board_nw: [i32; 2],
    my_bb: Bb,
    opp_bb: Bb,
    my_necro: Option<u8>,
    opp_necro: Option<u8>,
    multi_necro: bool,
}

/// Build `rtbl: [[f32; D_UNIT]; 24]` raw unit stat vectors for a [`RosterRef`].
pub fn roster_tbl_of(roster: RosterRef) -> [[f32; D_UNIT]; MAX_ROSTER_SLOTS] {
    let mut out = [[0.0f32; D_UNIT]; MAX_ROSTER_SLOTS];
    for (s, row) in out.iter_mut().enumerate() {
        *row = roster.slot_def(s as u8).to_stat_vec();
    }
    out
}

/// Build `roster_static: [[f32; ROSTER_STATIC_DIM]; 24]` for `RosterT0Net` (`t0.onnx`) in
/// mover-relative perspective (`avail_me = base.avail[0]`, `avail_opp = base.avail[1]`).
pub fn roster_static_of(
    roster: RosterRef,
    avail_me: u32,
    avail_opp: u32,
) -> [[f32; ROSTER_STATIC_DIM]; MAX_ROSTER_SLOTS] {
    let mut out = [[0.0f32; ROSTER_STATIC_DIM]; MAX_ROSTER_SLOTS];
    for (s, row) in out.iter_mut().enumerate() {
        let def = roster.slot_def(s as u8);
        let sv = def.to_stat_vec();
        row[..D_UNIT].copy_from_slice(&sv);
        if def.is_occupied() {
            let bit_i = 2 + s;
            row[D_UNIT] = f32::from(u8::from(((avail_me >> bit_i) & 1) != 0));
            row[D_UNIT + 1] = f32::from(u8::from(((avail_opp >> bit_i) & 1) != 0));
        }
    }
    out
}

/// Build `rtbl: [[f32; D_UNIT_SPELLS]; 24]` raw 16-dim unit stat vectors (incl. `ward`).
pub fn roster_tbl_of_16(roster: RosterRef) -> [[f32; D_UNIT_SPELLS]; MAX_ROSTER_SLOTS] {
    let mut out = [[0.0f32; D_UNIT_SPELLS]; MAX_ROSTER_SLOTS];
    for (s, row) in out.iter_mut().enumerate() {
        *row = roster.slot_def(s as u8).to_stat_vec_16();
    }
    out
}

/// Build `roster_static: [[f32; ROSTER_STATIC_DIM_SPELLS]; 24]` for Spell Era `RosterT0Net` (`d_unit=16`).
pub fn roster_static_of_16(
    roster: RosterRef,
    avail_me: u32,
    avail_opp: u32,
) -> [[f32; ROSTER_STATIC_DIM_SPELLS]; MAX_ROSTER_SLOTS] {
    let mut out = [[0.0f32; ROSTER_STATIC_DIM_SPELLS]; MAX_ROSTER_SLOTS];
    for (s, row) in out.iter_mut().enumerate() {
        let def = roster.slot_def(s as u8);
        let sv = def.to_stat_vec_16();
        row[..D_UNIT_SPELLS].copy_from_slice(&sv);
        if def.is_occupied() {
            let bit_i = 2 + s;
            row[D_UNIT_SPELLS] = f32::from(u8::from(((avail_me >> bit_i) & 1) != 0));
            row[D_UNIT_SPELLS + 1] = f32::from(u8::from(((avail_opp >> bit_i) & 1) != 0));
        }
    }
    out
}

/// Build `rtbl: [[f32; D_UNIT_SPELLS_FULL]; 24]` raw 20-dim unit stat vectors (incl. `ward` + 4 terrain bits).
pub fn roster_tbl_of_20(roster: RosterRef) -> [[f32; D_UNIT_SPELLS_FULL]; MAX_ROSTER_SLOTS] {
    let mut out = [[0.0f32; D_UNIT_SPELLS_FULL]; MAX_ROSTER_SLOTS];
    for (s, row) in out.iter_mut().enumerate() {
        *row = roster.slot_def(s as u8).to_stat_vec_20();
    }
    out
}

/// Build `roster_static: [[f32; ROSTER_STATIC_DIM_SPELLS_FULL]; 24]` for Full-46 `RosterT0Net` (`d_unit=20`).
pub fn roster_static_of_20(
    roster: RosterRef,
    avail_me: u32,
    avail_opp: u32,
) -> [[f32; ROSTER_STATIC_DIM_SPELLS_FULL]; MAX_ROSTER_SLOTS] {
    let mut out = [[0.0f32; ROSTER_STATIC_DIM_SPELLS_FULL]; MAX_ROSTER_SLOTS];
    for (s, row) in out.iter_mut().enumerate() {
        let def = roster.slot_def(s as u8);
        let sv = def.to_stat_vec_20();
        row[..D_UNIT_SPELLS_FULL].copy_from_slice(&sv);
        if def.is_occupied() {
            let bit_i = 2 + s;
            row[D_UNIT_SPELLS_FULL] = f32::from(u8::from(((avail_me >> bit_i) & 1) != 0));
            row[D_UNIT_SPELLS_FULL + 1] = f32::from(u8::from(((avail_opp >> bit_i) & 1) != 0));
        }
    }
    out
}

/// Build `rnecro: [[f32; D_UNIT]; 2]` (`[necro_me, necro_opp]`) in mover-relative perspective
/// (exact parity with `python/minions_lattice_learner.py` `rnecro: [B, 2, d_unit]`).
#[inline]
pub fn necro_vecs_of(base: &MinionsState) -> [[f32; D_UNIT]; 2] {
    [base.necros[0].stat_vec(), base.necros[1].stat_vec()]
}

/// Build `rnecro: [[f32; D_UNIT_SPELLS]; 2]` for Spell Era `d_unit=16`.
#[inline]
pub fn necro_vecs_of_16(base: &MinionsState) -> [[f32; D_UNIT_SPELLS]; 2] {
    [base.necros[0].stat_vec_16(), base.necros[1].stat_vec_16()]
}

/// Build `rnecro: [[f32; D_UNIT_SPELLS_FULL]; 2]` for Full-46 Spell Era `d_unit=20`.
#[inline]
pub fn necro_vecs_of_20(base: &MinionsState) -> [[f32; D_UNIT_SPELLS_FULL]; 2] {
    [base.necros[0].stat_vec_20(), base.necros[1].stat_vec_20()]
}

#[inline]
fn write_arb_mp_scalars(base: &MinionsState, sc: &mut [f32; N_GLOBAL_SCALARS]) {
    let pts_left_me = base.points_to_win.saturating_sub(base.scores[0]);
    let pts_left_opp = base.points_to_win.saturating_sub(base.scores[1]);
    sc[12] = u8::from(base.spawn_locked) as f32;
    sc[13] = f32::from(pts_left_me) / 3.0;
    sc[14] = f32::from(pts_left_opp) / 3.0;
    sc[15] = (f32::from(pts_left_opp) - f32::from(pts_left_me)) / 3.0;
    sc[16] = u8::from(pts_left_me > 1) as f32;
    sc[17] = u8::from(pts_left_opp > 1) as f32;
    write_arb_necro_scalars(base, sc);
}

#[inline]
fn write_arb_necro_scalars(base: &MinionsState, sc: &mut [f32; N_GLOBAL_SCALARS]) {
    sc[18] = f32::from(base.base_income(0)) / 3.0;
    sc[19] = f32::from(base.base_income(1)) / 3.0;
    sc[20] = f32::from(base.extra_zombies(0));
    sc[21] = f32::from(base.extra_zombies(1));
    for k in 0..N_ADV_NECROS {
        sc[22 + k] = f32::from((base.necros_used[0] >> k) & 1);
        sc[28 + k] = f32::from((base.necros_used[1] >> k) & 1);
    }
    sc[34] = f32::from(u8::from(base.necro_pick_pending[0]));
    sc[35] = f32::from(u8::from(base.necro_pick_pending[1]));
    // Spell Era extra scalars `sc[36..50]` (zero-leak: reads ONLY `observable_spell_view()`!).
    sc[36] = f32::from((base.necros_used[0] >> 6) & 1);
    sc[37] = f32::from((base.necros_used[0] >> 7) & 1);
    sc[38] = f32::from((base.necros_used[1] >> 6) & 1);
    sc[39] = f32::from((base.necros_used[1] >> 7) & 1);
    if let Some(obs) = base.observable_spell_view() {
        sc[40] = f32::from(obs.mana) / 5.0;
        sc[41] = f32::from(u8::from(obs.inf_mana));
        sc[42] = f32::from(obs.mana_drains[0]) / 2.0;
        sc[43] = f32::from(obs.mana_drains[1]) / 2.0;
        sc[44] = f32::from(obs.opp_hand_size) / 10.0;
        sc[45] = f32::from(obs.my_hand_size()) / 10.0;
    } else {
        sc[40..46].fill(0.0);
    }
    sc[46] = 0.0;
    sc[47] = 0.0;
    sc[48] = f32::from(u8::from(base.necros[0].def.is_inf_mana()));
    sc[49] = f32::from(u8::from(base.necros[1].def.is_inf_mana()));
}

#[inline]
fn terrain_kind_at_cells(terrains: &[u8; NUM_TERRAINS], cell: u8) -> Option<TerrainKind> {
    for (ti, &tc) in terrains.iter().enumerate() {
        if tc == cell {
            return TerrainKind::from_u8(ti as u8);
        }
    }
    None
}

/// Encode turn-start `(rspell, rdur)` strictly from `base.observable_spell_view()` (zero leak).
fn encode_root_spell_tensors(
    base: &MinionsState,
) -> (
    [[u8; NUM_SPELLS]; RSPELL_CHANNELS],
    [[u8; RDUR_CHANNELS]; NUM_CELLS],
) {
    let Some(obs) = base.observable_spell_view() else {
        return ([[0; NUM_SPELLS]; RSPELL_CHANNELS], [[0; RDUR_CHANNELS]; NUM_CELLS]);
    };
    let rspell = obs.encode_rspell();
    let mut rdur = [[0u8; RDUR_CHANNELS]; NUM_CELLS];
    let all_blk = obs.blockades[0] | obs.blockades[1];
    for c in 0..NUM_CELLS {
        let dur = obs.unit_durs[c];
        let terr = terrain_kind_at_cells(&obs.terrains, c as u8);
        let blk = has(all_blk, c as u8);
        if !dur.is_empty() || terr.is_some() || blk {
            let base_st = base.piece_at(c as u8).map(|(sd, u)| base.stats_for(sd, u));
            rdur[c] = encode_rdur_cell_with_terrain(base_st.as_ref(), &dur, terr, blk);
        }
    }
    (rspell, rdur)
}

/// Project mover-observable spell scalars (`sc[40..48]`), `nspell`, and closed-form canonical `ndur`
/// through `sp_spec` for a lattice node (`PostCombatBoard`/`EndDurations`/`CardSettlement`) or
/// complete declaration (`MLAE`).
#[allow(clippy::too_many_arguments)]
fn project_node_spells(
    base: &MinionsState,
    board_for_durs: &MinionsState,
    sp_spec: &SpellTurnSpec,
    stage: Stage,
    include_settlement: bool,
    apply_offer_pick: bool,
    offer_alive: u32,
    extra_phi_drop: u8,
    sc: &mut [f32; N_GLOBAL_SCALARS],
    nspell: &mut [[u8; NUM_SPELLS]; RSPELL_CHANNELS],
    ndur: &mut [[u8; RDUR_CHANNELS]; NUM_CELLS],
) {
    debug_assert_eq!(base.side, 0, "project_node_spells expects canonical mover side 0");
    sc[46] = f32::from(u8::from(
        stage == Stage::EndDurations || stage == Stage::CombatSpells,
    ));
    sc[47] = f32::from(u8::from(stage == Stage::CardSettlement));
    let Some(obs) = base.observable_spell_view() else {
        return;
    };
    *nspell = obs.encode_rspell();
    let resolved_offer_idx: Option<usize> = obs.offered.and_then(|pool| {
        if offer_alive.count_ones() == 1 {
            let idx = offer_alive.trailing_zeros() as usize;
            (idx < pool.len()).then_some(idx)
        } else if apply_offer_pick && sp_spec.pick_offer >= 1 {
            let idx = (sp_spec.pick_offer - 1) as usize;
            (idx < pool.len()).then_some(idx)
        } else {
            None
        }
    });
    let resolved_offer: Option<(SpellId, usize)> = obs.offered.and_then(|pool| {
        resolved_offer_idx.and_then(|idx| pool.get(idx).map(|sp| (sp, idx)))
    });
    let (board_terrains, board_blk) = project_end_terrains_and_blockades(board_for_durs, sp_spec);
    let mut dirty: Bb = board_blk;
    for &tc in &board_terrains {
        if (tc as usize) < NUM_CELLS {
            dirty |= bit(tc);
        }
    }
    if sp_spec.is_empty() && !stage.is_joint_stage() && resolved_offer.is_none() {
        for c in cells(dirty) {
            let terr = terrain_kind_at_cells(&board_terrains, c);
            let blk = has(board_blk, c);
            ndur[c as usize] = encode_rdur_cell_with_terrain(None, &UnitDur::EMPTY, terr, blk);
        }
        return;
    }
    let extra_offer_card = resolved_offer.map(|(kept, _)| kept);
    let has_offer = obs.offered.is_some();
    let Some(ctx) = SpellEvalCtx::from_base_and_board_with_combat_delta_offer(
        base,
        board_for_durs,
        sp_spec,
        include_settlement,
        extra_phi_drop,
        0,
        0,
        0,
        [0; 5],
        extra_offer_card,
        has_offer,
    ) else {
        return;
    };
    let my_hand = ctx.rem_hand;
    let mut pub_spent = obs.pub_spent;
    let mut my_passed = obs.my_passed;
    let mut offer_mask = nspell[3];
    for i in 0..8 {
        let c = sp_spec.combat_cards[i];
        if c > 0 {
            pub_spent[i] = pub_spent[i].saturating_add(c);
        }
    }
    if sp_spec.combat_dooms > 0 {
        let idx = SpellId::ImpendingDoom.index();
        pub_spent[idx] = pub_spent[idx].saturating_add(sp_spec.combat_dooms);
    }
    for i in 0..5 {
        let c = sp_spec.cat2a_cards[i];
        if c > 0 {
            pub_spent[8 + i] = pub_spent[8 + i].saturating_add(c);
        }
    }
    for &op in sp_spec
        .cs_terrain_ops_slice()
        .iter()
        .chain(sp_spec.end_terrain_ops_slice().iter())
    {
        match op.op {
            TERRAIN_OP_NORMALIZE => {
                let idx = SpellId::Normalize.index();
                pub_spent[idx] = pub_spent[idx].saturating_add(1);
            }
            TERRAIN_OP_TERRAFORM => {
                let idx = SpellId::Terraform.index();
                pub_spent[idx] = pub_spent[idx].saturating_add(1);
            }
            TERRAIN_OP_SPELL => {
                if let Some(k) = op.terrain_kind() {
                    let idx = SpellId::from_terrain_kind(k).index();
                    pub_spent[idx] = pub_spent[idx].saturating_add(1);
                }
            }
            _ => {}
        }
    }
    for i in 0..NUM_CAT3 {
        let c = sp_spec.pcb_cards[i];
        if c > 0 {
            pub_spent[20 + i] = pub_spent[20 + i].saturating_add(c);
        }
    }
    let mut extra_drains = 0u16;
    for dc in sp_spec.durs_slice() {
        if let Some(sp) = dc.spell_id() {
            pub_spent[sp.index()] = pub_spent[sp.index()].saturating_add(1);
            if sp == SpellId::Drain {
                extra_drains += 1;
            }
        }
    }
    if sp_spec.repeat_spent > 0 {
        let idx = SpellId::Repeat.index();
        pub_spent[idx] = pub_spent[idx].saturating_add(sp_spec.repeat_spent);
    }
    if include_settlement {
        if sp_spec.use_mana_well != 0 && !ctx.mw_bounced {
            let mw = SpellId::ManaWell.index();
            pub_spent[mw] = pub_spent[mw].saturating_add(1);
        }
        for &d_id in sp_spec.discards_slice() {
            if (d_id as usize) < NUM_SPELLS {
                pub_spent[d_id as usize] = pub_spent[d_id as usize].saturating_add(1);
            }
        }
    }
    // Wave 43 phantom-copy fix: `ctx.rem_hand` ALREADY added `+1` to `kept` before subtracting
    // spent spells when `resolved_offer` is `Some((kept, passed))`; only update `my_passed` and
    // clear `offer_mask` here (never re-add `kept` to `my_hand`!).
    if let (Some(pool), Some((_, kept_idx))) = (obs.offered, resolved_offer) {
        for (j, &sp) in pool.as_slice().iter().enumerate() {
            if j != kept_idx {
                my_passed[sp.index()] = my_passed[sp.index()].saturating_add(1);
            }
        }
        offer_mask = [0; NUM_SPELLS];
    }
    *nspell = [my_hand, pub_spent, my_passed, offer_mask];

    let turn_local_inf =
        obs.inf_mana || (include_settlement && (sp_spec.use_mana_well != 0 || ctx.mw_bounced));
    sc[40] = ctx.cur_mana as f32 / 5.0;
    sc[41] = f32::from(u8::from(turn_local_inf));
    sc[42] = f32::from(obs.mana_drains[0]) / 2.0;
    sc[43] = f32::from(obs.mana_drains[1].saturating_add(extra_drains.min(255) as u8)) / 2.0;
    sc[44] = f32::from(obs.opp_hand_size) / 10.0;
    sc[45] = f32::from(multiset_total(&my_hand)) / 10.0;

    let durs = sp_spec.durs_slice();
    for dc in durs {
        let c = dc.target;
        if c != NO_CELL && (c as usize) < NUM_CELLS {
            dirty |= bit(c);
        }
    }
    for c in cells(dirty) {
        let terr = terrain_kind_at_cells(&board_terrains, c);
        let blk = has(board_blk, c);
        if let Some((sd, u)) = board_for_durs.piece_at(c) {
            let base_st = board_for_durs.stats_for(sd, u);
            let new_dur = if !durs.is_empty() {
                UnitDur::eval_canonical_multiset(&base_st, UnitDur::EMPTY, durs, c)
            } else {
                UnitDur::EMPTY
            };
            if !new_dur.is_empty() || terr.is_some() || blk {
                ndur[c as usize] =
                    encode_rdur_cell_with_terrain(Some(&base_st), &new_dur, terr, blk);
            }
        } else if terr.is_some() || blk {
            ndur[c as usize] = encode_rdur_cell_with_terrain(None, &UnitDur::EMPTY, terr, blk);
        }
    }
}

#[inline]
fn necro_escape_count(
    necro_cell: Option<u8>,
    flying: bool,
    my_bb: Bb,
    opp_bb: Bb,
    water: Bb,
) -> u32 {
    let empty = if flying {
        FULL & !(my_bb | opp_bb)
    } else {
        FULL & !(my_bb | opp_bb | water)
    };
    necro_cell.map_or(0, |c| (dilate(bit(c)) & empty).count_ones())
}

#[inline]
fn pack_slot_reinf(reinf: &[[u8; NUM_BUYABLE]; 2]) -> [[u8; 2]; MAX_ROSTER_SLOTS] {
    let mut out = [[0u8; 2]; MAX_ROSTER_SLOTS];
    for (s, pair) in out.iter_mut().enumerate() {
        pair[0] = reinf[0][1 + s];
        pair[1] = reinf[1][1 + s];
    }
    out
}

#[inline]
fn arb_stage_scalars(s: &StepState, sc: &mut [f32; N_GLOBAL_SCALARS]) {
    sc[9] = f32::from(u8::from(
        s.stage == Stage::Moves || s.stage == Stage::CombatSpells || s.stage == Stage::PostMoves,
    ));
    sc[10] = f32::from(u8::from(
        s.stage == Stage::Spawns
            || s.stage == Stage::PostCombatBoard
            || s.stage == Stage::PostPortal,
    ));
    sc[11] = if s.stage == Stage::Spawns {
        s.spawn_cells.len().saturating_sub(s.idx) as f32 / 10.0
    } else {
        0.0
    };
}

/// Precompute turn-start [`ArbTurnInputs`] and board summary in one bitboard pass.
pub(crate) fn precompute_arb_base(base: &MinionsState) -> ArbBasePrecomp {
    let rboard = base.cells;
    let mut rterr = [0u8; NUM_CELLS];
    let mut board_nw = [0i32; 2];
    let mut my_bb: Bb = 0;
    let mut opp_bb: Bb = 0;
    let mut my_necro: Option<u8> = None;
    let mut opp_necro: Option<u8> = None;
    let mut multi_necro = false;

    let occ = byte_mask(&base.cells, 1, 2 * NUM_UNITS as u8);
    let gy = base.graveyards;
    let water = base.water;
    for c in cells(occ | gy | water) {
        let ci = c as usize;
        let cell = base.cells[ci];
        if cell != 0 {
            if cell <= NUM_UNITS as u8 {
                board_nw[0] += cell_cost(base, cell);
                my_bb |= bit(c);
                if cell == 1 {
                    if my_necro.is_some() {
                        multi_necro = true;
                    }
                    my_necro = Some(c);
                }
            } else {
                board_nw[1] += cell_cost(base, cell);
                opp_bb |= bit(c);
                if cell == 1 + NUM_UNITS as u8 {
                    if opp_necro.is_some() {
                        multi_necro = true;
                    }
                    opp_necro = Some(c);
                }
            }
        }
        let t = u8::from(has(gy, c)) | (u8::from(has(water, c)) << 1);
        rterr[ci] = t;
    }

    let rreinf = pack_slot_reinf(&base.reinforcements);
    let mut nw = [
        i32::from(base.money[0]) + board_nw[0],
        i32::from(base.money[1]) + board_nw[1],
    ];
    for side in 0..2 {
        for (slot, &n) in base.reinforcements[side].iter().enumerate() {
            if n > 0 {
                nw[side] += i32::from(n) * base.buyable_stats(BUYABLE[slot]).cost as i32;
            }
        }
    }
    let my_esc = necro_escape_count(
        my_necro,
        base.necros[0].def.is_flying(),
        my_bb,
        opp_bb,
        water,
    );
    let opp_esc = necro_escape_count(
        opp_necro,
        base.necros[1].def.is_flying(),
        my_bb,
        opp_bb,
        water,
    );
    let my_gy = (my_bb & gy).count_ones() as i32;
    let opp_gy = (opp_bb & gy).count_ones() as i32;

    let mut rscal = [0.0f32; N_GLOBAL_SCALARS];
    rscal[0] = f32::from(base.money[0]) / 10.0;
    rscal[1] = f32::from(base.money[1]) / 10.0;
    rscal[2] = f32::from(base.reinforcements[0][0]);
    rscal[3] = f32::from(base.reinforcements[1][0]);
    rscal[4] = f32::from(base.turns_left().min(MAX_TURNS)) / f32::from(MAX_TURNS);
    rscal[5] = (nw[0] - nw[1]) as f32 / 20.0;
    rscal[6] = my_esc as f32 / 6.0;
    rscal[7] = opp_esc as f32 / 6.0;
    rscal[8] = (my_gy - opp_gy) as f32 / 4.0;
    write_arb_mp_scalars(base, &mut rscal);

    let (rspell, rdur) = encode_root_spell_tensors(base);
    let rspell_world = base
        .spells
        .as_deref()
        .map_or([[0; NUM_SPELLS]; RSPELL_WORLD_CHANNELS], |sp| {
            sp.encode_world_rspell(base.side)
        });

    ArbBasePrecomp {
        turn: ArbTurnInputs {
            rboard,
            rterr,
            rreinf,
            rscal,
            rspell,
            rspell_world,
            rdur,
        },
        board_nw,
        my_bb,
        opp_bb,
        my_necro,
        opp_necro,
        multi_necro,
    }
}

/// Build mover-relative [`ArbTurnInputs`] for a turn-start [`MinionsState`].
pub fn arb_turn_inputs(base: &MinionsState) -> ArbTurnInputs {
    precompute_arb_base(base).turn
}

/// Compose `disps` into the surviving net enemy displacement map `orig_of[c_final] = c_orig`,
/// setting `NFLAG_ENEMY_DISPLACED_FROM`, `NFLAG_ENEMY_DISPLACED_TO`, and `nfinal[c_final]` ONLY
/// on net endpoints (`c_final != c_orig`) (`#1618 M7`). Also updates `opp_bb` / `opp_necro` when provided.
#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_net_enemy_disps(
    base: &MinionsState,
    disps: &[EnemyDisp],
    fated: Bb,
    targets: &[u8; NUM_CELLS],
    nfinal: &mut [u8; NUM_CELLS],
    nflags: &mut [u8; NUM_CELLS],
    opp_bb_opt: Option<&mut Bb>,
    opp_necro_opt: Option<&mut Option<u8>>,
) {
    if disps.is_empty() {
        return;
    }
    let mut cur_orig = [NO_CELL; NUM_CELLS];
    for e in cells(base.side_bb(1)) {
        let removed = has(fated, e)
            && matches!(targets[e as usize], TARGET_KILL | TARGET_UNSUMMON);
        if !removed {
            cur_orig[e as usize] = e;
        }
    }
    for &disp in disps {
        let src = disp.src as usize;
        let dst = disp.dst as usize;
        if src < NUM_CELLS && dst < NUM_CELLS && cur_orig[src] != NO_CELL {
            let orig = cur_orig[src];
            cur_orig[src] = NO_CELL;
            cur_orig[dst] = orig;
        }
    }
    let mut clear_bb: Bb = 0;
    let mut set_bb: Bb = 0;
    let orig_opp_necro = opp_necro_opt.as_deref().copied().flatten();
    let mut new_opp_necro = orig_opp_necro;
    for c_final in 0..NUM_CELLS {
        let orig = cur_orig[c_final];
        if orig == NO_CELL {
            continue;
        }
        let c_orig = orig as usize;
        if c_final != c_orig {
            nflags[c_orig] |= NFLAG_ENEMY_DISPLACED_FROM;
            nflags[c_final] |= NFLAG_ENEMY_DISPLACED_TO;
            let cell = base.cells[c_orig];
            if cell != 0 {
                nfinal[c_final] = 1 + cell_unit(cell).0;
            }
            clear_bb |= bit(orig);
            set_bb |= bit(c_final as u8);
            if orig_opp_necro == Some(orig) {
                new_opp_necro = Some(c_final as u8);
            }
        }
    }
    if let Some(opp_bb) = opp_bb_opt {
        *opp_bb = (*opp_bb & !clear_bb) | set_bb;
    }
    if let Some(opp_necro) = opp_necro_opt {
        *opp_necro = new_opp_necro;
    }
}

/// Project a `pcb_mode == 2` (`PostMoves -> Spawns -> PostPortal`) declaration from `(base, d)`:
/// replays `spec.moves`, `spec.spells.cat3_moves` (incl. `POST_MOVE_EXILE_DST`), `spec.spawns`
/// (treating `spec.spells.raise_zombies_slice()` as free `$0`), `spec.spells.portals_slice()`,
/// and `spec.spells.disps_slice()` into `nfinal`, `nflags`, `money`, `reinf`, and board summaries.
fn project_pcb2_board_state(
    base: &MinionsState,
    d: &Decided,
    nfinal: &mut [u8; NUM_CELLS],
    nflags: &mut [u8; NUM_CELLS],
    money: &mut [u16; 2],
    reinf: &mut [[u8; NUM_BUYABLE]; 2],
) -> ([i32; 2], Bb, Bb, Option<u8>, Option<u8>) {
    nfinal.fill(0);
    nflags.fill(0);
    let mut nw = [0i32; 2];
    let mut opp_bb: Bb = 0;
    let mut opp_necro: Option<u8> = None;

    for e in cells(d.fated) {
        let cell = base.cells[e as usize];
        match d.spec.targets[e as usize] {
            TARGET_STAY => {
                nflags[e as usize] |= NFLAG_STAY;
            }
            TARGET_KILL => {
                nflags[e as usize] |= NFLAG_KILL;
                if cell != 0 {
                    let side = usize::from(cell_side(cell));
                    money[side] = money[side].saturating_add(cell_rebate(base, cell));
                }
            }
            TARGET_UNSUMMON => {
                nflags[e as usize] |= NFLAG_UNSUMMON;
                if cell != 0 {
                    let side = usize::from(cell_side(cell));
                    let u_idx = cell_unit(cell).index();
                    if u_idx > 0 {
                        reinf[side][u_idx - 1] = reinf[side][u_idx - 1].saturating_add(1);
                    }
                }
            }
            _ => {}
        }
    }
    for c in cells(base.side_bb(1)) {
        let removed = has(d.fated, c)
            && matches!(
                d.spec.targets[c as usize],
                TARGET_KILL | TARGET_UNSUMMON
            );
        if !removed {
            let cell = base.cells[c as usize];
            nw[1] += cell_cost(base, cell);
            opp_bb |= bit(c);
            if cell == 1 + NUM_UNITS as u8 && opp_necro.is_none() {
                opp_necro = Some(c);
            }
        }
    }

    // 1. Apply `spec.moves` from `base` origins -> `s_cs_cells` (+ exhaustion mask for blink exile).
    let mut s_cs_cells = [0u8; NUM_CELLS];
    let mut s_cs_exh: Bb = 0;
    for f in cells(base.side_bb(0)) {
        let cell = base.cells[f as usize];
        if has(d.movers, f) {
            nflags[f as usize] |= NFLAG_DECIDED;
            let k = d.spec.moves[f as usize];
            if k == MOVE_EXILE {
                if let Some(slot) = blink_exile_slot(base, f) {
                    reinf[0][slot] = reinf[0][slot].saturating_add(1);
                }
                continue;
            }
            let dest = if k == NO_MOVE {
                f
            } else {
                move_dest_opt(f as usize, k).map_or(NO_CELL, |x| x as u8)
            };
            if (dest as usize) < NUM_CELLS {
                s_cs_cells[dest as usize] = cell;
                if (base.pstate[f as usize] & EXHAUSTED) != 0 || (k != 0 && k != NO_MOVE) {
                    s_cs_exh |= bit(dest);
                }
            }
        } else {
            s_cs_cells[f as usize] = cell;
            if (base.pstate[f as usize] & EXHAUSTED) != 0 {
                s_cs_exh |= bit(f);
            }
        }
    }

    // 2. Apply `spec.spells.cat3_moves_slice()` simultaneously from `s_cs_cells` -> `post_cells`.
    let mut post_cells = s_cs_cells;
    for m in d.spec.spells.cat3_moves_slice() {
        if (m.src as usize) < NUM_CELLS && s_cs_cells[m.src as usize] != 0 {
            post_cells[m.src as usize] = 0;
        }
    }
    for m in d.spec.spells.cat3_moves_slice() {
        if (m.src as usize) >= NUM_CELLS {
            continue;
        }
        let cell = s_cs_cells[m.src as usize];
        if cell == 0 {
            continue;
        }
        if m.dst == POST_MOVE_EXILE_DST {
            if !has(s_cs_exh, m.src) {
                let u = cell_unit(cell);
                if base.stats_for(0, u).blink && u.index() > 0 && u.index() <= NUM_BUYABLE {
                    reinf[0][u.index() - 1] = reinf[0][u.index() - 1].saturating_add(1);
                }
            }
        } else if (m.dst as usize) < NUM_CELLS {
            post_cells[m.dst as usize] = cell;
        }
    }

    // 3. Apply `d.spawns` (`spec.spawns`), keeping `raise_zombies_slice()` strictly free ($0).
    let mut rz_bb: Bb = 0;
    for &c in d.spec.spells.raise_zombies_slice() {
        if (c as usize) < NUM_CELLS {
            rz_bb |= bit(c);
        }
    }
    for c in cells(d.spawns) {
        let code = d.spec.spawns[c as usize];
        if code == 0 {
            nflags[c as usize] |= NFLAG_SPAWN_SKIP;
            continue;
        }
        if (code as usize) >= NUM_UNITS {
            continue;
        }
        post_cells[c as usize] = 1 + code;
        nflags[c as usize] |= NFLAG_SPAWNED;
        if !has(rz_bb, c) {
            let slot = code as usize - 1;
            let cost = base.buyable_stats(Unit(code)).cost;
            if reinf[0][slot] > 0 {
                reinf[0][slot] -= 1;
            } else {
                money[0] = money[0].saturating_sub(cost);
            }
        }
    }

    // 4. Apply `spec.spells.portals_slice()` swaps in order.
    for p in d.spec.spells.portals_slice() {
        if (p.src as usize) < NUM_CELLS && (p.dst as usize) < NUM_CELLS {
            post_cells.swap(p.src as usize, p.dst as usize);
        }
    }

    // 5. Populate `nfinal`, `my_bb`, `my_necro`, `nw[0]` and apply net enemy displacements.
    let mut my_bb: Bb = 0;
    let mut my_necro: Option<u8> = None;
    for c in 0..NUM_CELLS {
        let cell = post_cells[c];
        if cell != 0 {
            nfinal[c] = cell;
            my_bb |= bit(c as u8);
            nw[0] += cell_cost(base, cell);
            if cell == 1 && my_necro.is_none() {
                my_necro = Some(c as u8);
            }
        }
    }
    apply_net_enemy_disps(
        base,
        d.spec.spells.disps_slice(),
        d.fated,
        &d.spec.targets,
        nfinal,
        nflags,
        Some(&mut opp_bb),
        Some(&mut opp_necro),
    );
    (nw, my_bb, opp_bb, my_necro, opp_necro)
}

/// Live `Stage::PostMoves` (`pcb_mode == 2`) `nfinal`/`nflags`/`nreinf`/`sc` builder:
/// reflects `s_cs` (`p`) updated by already-committed `p3.moves`, and marks ONLY decided
/// friendly units (combat/immovable on `s_cs` + `p3.moves`) with `NFLAG_DECIDED`.
fn arb_post_moves_decided_and_scalars(
    s: &StepState,
    p: &MinionsState,
    p3: &PostCat3State,
    nfinal: &mut [u8; NUM_CELLS],
    nflags: &mut [u8; NUM_CELLS],
    nreinf: &mut [[u8; 2]; MAX_ROSTER_SLOTS],
    sc: &mut [f32; N_GLOBAL_SCALARS],
) {
    nfinal.fill(0);
    nflags.fill(0);
    let fated = s.base.side_bb(1);
    for e in cells(fated) {
        let bit_flag = match s.spec.targets[e as usize] {
            TARGET_STAY => NFLAG_STAY,
            TARGET_KILL => NFLAG_KILL,
            TARGET_UNSUMMON => NFLAG_UNSUMMON,
            _ => continue,
        };
        nflags[e as usize] |= bit_flag;
    }
    for c in cells(p.side_bb(0) & !p3.mover_origs_bb) {
        nfinal[c as usize] = p.cells[c as usize];
        nflags[c as usize] |= NFLAG_DECIDED;
    }
    for m in &p3.moves {
        if (m.orig as usize) >= NUM_CELLS {
            continue;
        }
        nflags[m.orig as usize] |= NFLAG_DECIDED;
        if m.dst != POST_MOVE_EXILE_DST && (m.dst as usize) < NUM_CELLS {
            nfinal[m.dst as usize] = p.cells[m.orig as usize];
        }
    }
    // Expose undecided PostMoves movers at their `s_cs` cells in `nfinal` (if unoccupied by a
    // committed destination) while keeping `NFLAG_DECIDED` unset so `tier2.onnx` gathering
    // `y[src]` sees which unit stands at `src` even when it moved during combat (`src != orig_base`).
    for &u in &s.friends[s.idx.min(s.friends.len())..] {
        if (u as usize) < NUM_CELLS && nfinal[u as usize] == 0 {
            nfinal[u as usize] = p.cells[u as usize];
        }
    }
    apply_net_enemy_disps(
        &s.base,
        s.spec.spells.disps_slice(),
        fated,
        &s.spec.targets,
        nfinal,
        nflags,
        None,
        None,
    );

    let money = p.money;
    let mut reinf = p.reinforcements;
    let mut nw = [0i32; 2];
    let mut my_bb: Bb = 0;
    let mut opp_bb: Bb = 0;
    let mut my_necro: Option<u8> = None;
    let mut opp_necro: Option<u8> = None;
    for c in cells(byte_mask(&p.cells, 1, 2 * NUM_UNITS as u8)) {
        let cell = p.cells[c as usize];
        if cell <= NUM_UNITS as u8 {
            nw[0] += cell_cost(p, cell);
            my_bb |= bit(c);
            if cell == 1 && my_necro.is_none() {
                my_necro = Some(c);
            }
        } else {
            nw[1] += cell_cost(p, cell);
            opp_bb |= bit(c);
            if cell == 1 + NUM_UNITS as u8 && opp_necro.is_none() {
                opp_necro = Some(c);
            }
        }
    }
    let mut next_necro = my_necro;
    for m in &p3.moves {
        if (m.orig as usize) < NUM_CELLS {
            let cell = p.cells[m.orig as usize];
            if cell != 0 && cell <= NUM_UNITS as u8 {
                my_bb &= !bit(m.orig);
            }
        }
    }
    for m in &p3.moves {
        if (m.orig as usize) >= NUM_CELLS {
            continue;
        }
        let cell = p.cells[m.orig as usize];
        if cell == 0 || cell > NUM_UNITS as u8 {
            continue;
        }
        if m.dst == POST_MOVE_EXILE_DST {
            nw[0] -= cell_cost(p, cell);
            if let Some(slot) = blink_exile_slot(p, m.orig) {
                reinf[0][slot] = reinf[0][slot].saturating_add(1);
            }
            if my_necro == Some(m.orig) {
                next_necro = None;
            }
        } else if (m.dst as usize) < NUM_CELLS {
            my_bb |= bit(m.dst);
            if my_necro == Some(m.orig) {
                next_necro = Some(m.dst);
            }
        }
    }
    my_necro = next_necro;
    nw[0] += i32::from(money[0]);
    nw[1] += i32::from(money[1]);
    for side in 0..2 {
        for (slot, &n) in reinf[side].iter().enumerate() {
            if n > 0 {
                nw[side] += i32::from(n) * p.buyable_stats(BUYABLE[slot]).cost as i32;
            }
        }
    }
    *nreinf = pack_slot_reinf(&reinf);
    sc.fill(0.0);
    sc[0] = f32::from(money[0]) / 10.0;
    sc[1] = f32::from(money[1]) / 10.0;
    sc[2] = f32::from(reinf[0][0]);
    sc[3] = f32::from(reinf[1][0]);
    sc[4] = f32::from(s.base.turns_left().min(MAX_TURNS)) / f32::from(MAX_TURNS);
    write_arb_mp_scalars(&s.base, sc);
    let my_esc = necro_escape_count(my_necro, p.necros[0].def.is_flying(), my_bb, opp_bb, p.water);
    let opp_esc = necro_escape_count(opp_necro, p.necros[1].def.is_flying(), my_bb, opp_bb, p.water);
    let gy_diff =
        (my_bb & p.graveyards).count_ones() as i32 - (opp_bb & p.graveyards).count_ones() as i32;
    sc[5] = (nw[0] - nw[1]) as f32 / 20.0;
    sc[6] = my_esc as f32 / 6.0;
    sc[7] = opp_esc as f32 / 6.0;
    sc[8] = gy_diff as f32 / 4.0;
    arb_stage_scalars(s, sc);
}

/// Live post-`PostMoves` (`Stage::Spawns | PostPortal | EndDurations | CardSettlement` under
/// `pcb_mode == 2`) `nfinal` & `nflags` builder reading final friendly placements directly from
/// live `p = s.post()` (which already reflects combat moves, `cat3_moves`, spawns, and portals).
fn arb_post_cat3_live_decided_arrays(
    s: &StepState,
    p: &MinionsState,
    d: &Decided,
    nfinal: &mut [u8; NUM_CELLS],
    nflags: &mut [u8; NUM_CELLS],
) {
    nfinal.fill(0);
    nflags.fill(0);
    let fated = s.base.side_bb(1);
    for e in cells(fated) {
        let bit_flag = match s.spec.targets[e as usize] {
            TARGET_STAY => NFLAG_STAY,
            TARGET_KILL => NFLAG_KILL,
            TARGET_UNSUMMON => NFLAG_UNSUMMON,
            _ => continue,
        };
        nflags[e as usize] |= bit_flag;
    }
    for f in cells(s.base.side_bb(0)) {
        nflags[f as usize] |= NFLAG_DECIDED;
    }
    for c in cells(p.side_bb(0)) {
        nfinal[c as usize] = p.cells[c as usize];
    }
    for c in cells(d.spawns | byte_mask(&s.spec.spawns, 1, u8::MAX)) {
        let code = s.spec.spawns[c as usize];
        if code == 0 {
            nflags[c as usize] |= NFLAG_SPAWN_SKIP;
        } else if (code as usize) < NUM_UNITS {
            nflags[c as usize] |= NFLAG_SPAWNED;
        }
    }
    apply_net_enemy_disps(
        &s.base,
        s.spec.spells.disps_slice(),
        fated,
        &s.spec.targets,
        nfinal,
        nflags,
        None,
        None,
    );
}

fn arb_decided_arrays(
    base: &MinionsState,
    d: &Decided,
    nfinal: &mut [u8; NUM_CELLS],
    nflags: &mut [u8; NUM_CELLS],
) {
    if d.spec.spells.pcb_mode == 2 {
        let mut money = base.money;
        let mut reinf = base.reinforcements;
        let _ = project_pcb2_board_state(base, d, nfinal, nflags, &mut money, &mut reinf);
        return;
    }
    nfinal.fill(0);
    nflags.fill(0);
    for e in cells(d.fated) {
        let bit_flag = match d.spec.targets[e as usize] {
            TARGET_STAY => NFLAG_STAY,
            TARGET_KILL => NFLAG_KILL,
            TARGET_UNSUMMON => NFLAG_UNSUMMON,
            _ => continue,
        };
        nflags[e as usize] |= bit_flag;
    }
    if d.spec.spells.pcb_mode == 1 {
        for f in cells(base.side_bb(0)) {
            let k = d.spec.moves[f as usize];
            if k == NO_MOVE {
                continue;
            }
            nflags[f as usize] |= NFLAG_DECIDED;
            if k == MOVE_EXILE {
                continue;
            }
            if let Some((sd, u)) = base.piece_at(f) {
                if base.stats_for(sd, u).necromancer {
                    let dest = move_dest_opt(f as usize, k).map_or(NO_CELL, |x| x as u8);
                    if (dest as usize) < NUM_CELLS {
                        nfinal[dest as usize] = 1 + u.0;
                    }
                }
            }
        }
        for c in 0..NUM_CELLS {
            let code = d.spec.spawns[c];
            if code != 0 && (code as usize) < NUM_UNITS {
                nfinal[c] = 1 + code;
            }
        }
        apply_net_enemy_disps(
            base,
            d.spec.spells.disps_slice(),
            d.fated,
            &d.spec.targets,
            nfinal,
            nflags,
            None,
            None,
        );
        return;
    }
    for f in cells(d.movers) {
        nflags[f as usize] |= NFLAG_DECIDED;
        let k = d.spec.moves[f as usize];
        if k == MOVE_EXILE {
            continue;
        }
        let dest = if k == NO_MOVE {
            f
        } else {
            move_dest_opt(f as usize, k).map_or(NO_CELL, |x| x as u8)
        };
        let cell = base.cells[f as usize];
        if cell != 0 && (dest as usize) < NUM_CELLS {
            nfinal[dest as usize] = 1 + cell_unit(cell).0;
        }
    }
    for c in cells(d.spawns) {
        let code = d.spec.spawns[c as usize];
        if code == 0 {
            nflags[c as usize] |= NFLAG_SPAWN_SKIP;
            continue;
        }
        if (code as usize) >= NUM_UNITS {
            continue;
        }
        nfinal[c as usize] = 1 + code;
        nflags[c as usize] |= NFLAG_SPAWNED;
    }
    apply_net_enemy_disps(
        base,
        d.spec.spells.disps_slice(),
        d.fated,
        &d.spec.targets,
        nfinal,
        nflags,
        None,
        None,
    );
}

/// Single-pass fused computation of `nfinal`, `nflags`, `nreinf`, and `sc` for `arb24`.
/// Scans each of `d.fated`, `d.movers`, and `d.spawns` at most once (eliminating
/// duplicate bitboard scans and `move_dest_opt` calls) while staying bit-exact with
/// separate [`arb_decided_arrays`] + `arb_scalars_with_board`.
fn arb_decided_and_scalars_with_board(
    base: &MinionsState,
    d: &Decided,
    board: Option<BoardSummary>,
    nfinal: &mut [u8; NUM_CELLS],
    nflags: &mut [u8; NUM_CELLS],
    nreinf: &mut [[u8; 2]; MAX_ROSTER_SLOTS],
    sc: &mut [f32; N_GLOBAL_SCALARS],
) {
    if d.spec.spells.pcb_mode == 2 {
        let mut money = base.money;
        let mut reinf = base.reinforcements;
        let (mut nw, my_bb, opp_bb, my_necro, opp_necro) =
            project_pcb2_board_state(base, d, nfinal, nflags, &mut money, &mut reinf);
        nw[0] += i32::from(money[0]);
        nw[1] += i32::from(money[1]);
        for side in 0..2 {
            for (slot, &n) in reinf[side].iter().enumerate() {
                if n > 0 {
                    nw[side] += i32::from(n) * base.buyable_stats(BUYABLE[slot]).cost as i32;
                }
            }
        }
        *nreinf = pack_slot_reinf(&reinf);
        sc.fill(0.0);
        sc[0] = f32::from(money[0]) / 10.0;
        sc[1] = f32::from(money[1]) / 10.0;
        sc[2] = f32::from(reinf[0][0]);
        sc[3] = f32::from(reinf[1][0]);
        sc[4] = f32::from(base.turns_left().min(MAX_TURNS)) / f32::from(MAX_TURNS);
        write_arb_mp_scalars(base, sc);
        let my_esc = necro_escape_count(
            my_necro,
            base.necros[0].def.is_flying(),
            my_bb,
            opp_bb,
            base.water,
        );
        let opp_esc = necro_escape_count(
            opp_necro,
            base.necros[1].def.is_flying(),
            my_bb,
            opp_bb,
            base.water,
        );
        let my_gy = (my_bb & base.graveyards).count_ones() as i32;
        let opp_gy = (opp_bb & base.graveyards).count_ones() as i32;
        sc[5] = (nw[0] - nw[1]) as f32 / 20.0;
        sc[6] = my_esc as f32 / 6.0;
        sc[7] = opp_esc as f32 / 6.0;
        sc[8] = (my_gy - opp_gy) as f32 / 4.0;
        return;
    }
    if d.spec.spells.pcb_mode == 1 {
        arb_decided_arrays(base, d, nfinal, nflags);
        let mut money = base.money;
        let mut reinf = base.reinforcements;
        money[0] = money[0].saturating_sub(d.spec.spells.pcb_money_spent());
        let mut opp_bb: Bb = 0;
        let mut opp_necro: Option<u8> = None;
        let mut opp_board_nw: i32 = 0;
        for c in cells(base.side_bb(1)) {
            let cell = base.cells[c as usize];
            let removed = has(d.fated, c)
                && match d.spec.targets[c as usize] {
                    TARGET_KILL => {
                        money[1] = money[1].saturating_add(cell_rebate(base, cell));
                        true
                    }
                    TARGET_UNSUMMON => {
                        let u_idx = cell_unit(cell).index();
                        if u_idx > 0 {
                            reinf[1][u_idx - 1] = reinf[1][u_idx - 1].saturating_add(1);
                        }
                        true
                    }
                    _ => false,
                };
            if !removed {
                opp_board_nw += cell_cost(base, cell);
                opp_bb |= bit(c);
                if cell == 1 + NUM_UNITS as u8 && opp_necro.is_none() {
                    opp_necro = Some(c);
                }
            }
        }
        if !d.spec.spells.disps_slice().is_empty() {
            // Re-apply net enemy displacement to `opp_bb` / `opp_necro` (`nfinal`/`nflags` already set by `arb_decided_arrays`).
            let mut dummy_final = *nfinal;
            let mut dummy_flags = *nflags;
            apply_net_enemy_disps(
                base,
                d.spec.spells.disps_slice(),
                d.fated,
                &d.spec.targets,
                &mut dummy_final,
                &mut dummy_flags,
                Some(&mut opp_bb),
                Some(&mut opp_necro),
            );
        }
        let exiled_mask = d.spec.spells.pcb_exiled_mask();
        let mut start_surviving = [0u8; NUM_BUYABLE];
        let mut minion_idx = 0usize;
        for bc in cells(base.side_bb(0)) {
            let Some((_, u)) = base.piece_at(bc) else {
                continue;
            };
            if base.stats_for(0, u).necromancer {
                continue;
            }
            let combat_exiled = d.spec.moves[bc as usize] == MOVE_EXILE;
            let pcb_exiled = minion_idx < 32 && ((exiled_mask >> minion_idx) & 1) != 0;
            if combat_exiled || pcb_exiled {
                if let Some(slot) = blink_exile_slot(base, bc) {
                    reinf[0][slot] = reinf[0][slot].saturating_add(1);
                }
            } else if let Some(slot) = u.reinforcement_slot() {
                start_surviving[slot] = start_surviving[slot].saturating_add(1);
            }
            minion_idx += 1;
        }
        let mut final_cnt = [0u8; NUM_BUYABLE];
        let mut my_bb: Bb = 0;
        let mut my_necro: Option<u8> = None;
        let mut my_board_nw: i32 = 0;
        for c in 0..NUM_CELLS {
            let nf = nfinal[c];
            if nf == 0 || (nflags[c] & NFLAG_ENEMY_DISPLACED_TO) != 0 {
                continue;
            }
            my_bb |= bit(c as u8);
            my_board_nw += cell_cost(base, nf);
            if nf == 1 {
                if my_necro.is_none() {
                    my_necro = Some(c as u8);
                }
            } else {
                let code = nf - 1;
                if (code as usize) > 0 && (code as usize) < NUM_UNITS {
                    final_cnt[code as usize - 1] = final_cnt[code as usize - 1].saturating_add(1);
                }
            }
        }
        for slot in 0..NUM_BUYABLE {
            let fresh = final_cnt[slot].saturating_sub(start_surviving[slot]);
            let paid = if slot == 0 {
                fresh.saturating_sub(d.spec.spells.pcb_cards[CAT3_RAISE])
            } else {
                fresh
            };
            reinf[0][slot] = reinf[0][slot].saturating_sub(paid);
        }
        *nreinf = pack_slot_reinf(&reinf);
        sc.fill(0.0);
        sc[0] = f32::from(money[0]) / 10.0;
        sc[1] = f32::from(money[1]) / 10.0;
        sc[2] = f32::from(reinf[0][0]);
        sc[3] = f32::from(reinf[1][0]);
        sc[4] = f32::from(base.turns_left().min(MAX_TURNS)) / f32::from(MAX_TURNS);
        write_arb_mp_scalars(base, sc);
        let mut nw = [
            i32::from(money[0]) + my_board_nw,
            i32::from(money[1]) + opp_board_nw,
        ];
        for side in 0..2 {
            for (slot, &n) in reinf[side].iter().enumerate() {
                if n > 0 {
                    nw[side] += i32::from(n) * base.buyable_stats(BUYABLE[slot]).cost as i32;
                }
            }
        }
        let my_esc = necro_escape_count(
            my_necro,
            base.necros[0].def.is_flying(),
            my_bb,
            opp_bb,
            base.water,
        );
        let opp_esc = necro_escape_count(
            opp_necro,
            base.necros[1].def.is_flying(),
            my_bb,
            opp_bb,
            base.water,
        );
        let gy_diff = (my_bb & base.graveyards).count_ones() as i32
            - (opp_bb & base.graveyards).count_ones() as i32;
        sc[5] = (nw[0] - nw[1]) as f32 / 20.0;
        sc[6] = my_esc as f32 / 6.0;
        sc[7] = opp_esc as f32 / 6.0;
        sc[8] = gy_diff as f32 / 4.0;
        return;
    }
    nfinal.fill(0);
    nflags.fill(0);
    let mut money = base.money;
    let mut reinf = base.reinforcements;

    let (mut nw, my_bb, opp_bb, my_necro, opp_necro) = match board {
        Some((board_nw, base_my_bb, base_opp_bb, base_my_necro, base_opp_necro, false)) => {
            let mut nw = board_nw;
            let mut opp_bb = base_opp_bb;
            let mut opp_necro = base_opp_necro;
            for e in cells(d.fated) {
                let t = d.spec.targets[e as usize];
                let cell = base.cells[e as usize];
                match t {
                    TARGET_STAY => {
                        nflags[e as usize] |= NFLAG_STAY;
                    }
                    TARGET_KILL => {
                        nflags[e as usize] |= NFLAG_KILL;
                        if cell != 0 {
                            let side = usize::from(cell_side(cell));
                            money[side] = money[side].saturating_add(cell_rebate(base, cell));
                            if has(base_opp_bb, e) {
                                nw[1] -= cell_cost(base, cell);
                                opp_bb &= !bit(e);
                                if base_opp_necro == Some(e) {
                                    opp_necro = None;
                                }
                            }
                        }
                    }
                    TARGET_UNSUMMON => {
                        nflags[e as usize] |= NFLAG_UNSUMMON;
                        if cell != 0 {
                            let side = usize::from(cell_side(cell));
                            let u_idx = cell_unit(cell).index();
                            if u_idx > 0 {
                                reinf[side][u_idx - 1] =
                                    reinf[side][u_idx - 1].saturating_add(1);
                            }
                            if has(base_opp_bb, e) {
                                nw[1] -= cell_cost(base, cell);
                                opp_bb &= !bit(e);
                                if base_opp_necro == Some(e) {
                                    opp_necro = None;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            let moved_my = base_my_bb & d.movers;
            let mut my_bb = base_my_bb & !moved_my;
            let mut my_necro = base_my_necro;
            for f in cells(d.movers) {
                nflags[f as usize] |= NFLAG_DECIDED;
                let k = d.spec.moves[f as usize];
                let is_my = has(base_my_bb, f);
                if k == MOVE_EXILE {
                    if is_my {
                        nw[0] -= cell_cost(base, base.cells[f as usize]);
                        if let Some(slot) = blink_exile_slot(base, f) {
                            reinf[0][slot] = reinf[0][slot].saturating_add(1);
                        }
                        if base_my_necro == Some(f) {
                            my_necro = None;
                        }
                    }
                    continue;
                }
                let dest = if k == NO_MOVE {
                    f
                } else {
                    move_dest_opt(f as usize, k).map_or(NO_CELL, |x| x as u8)
                };
                if (dest as usize) < NUM_CELLS {
                    let cell = base.cells[f as usize];
                    if cell != 0 {
                        nfinal[dest as usize] = 1 + cell_unit(cell).0;
                    }
                    if is_my {
                        my_bb |= bit(dest);
                        if base_my_necro == Some(f) {
                            my_necro = Some(dest);
                        }
                    }
                } else if is_my && base_my_necro == Some(f) {
                    my_necro = None;
                }
            }

            for c in cells(d.spawns) {
                let code = d.spec.spawns[c as usize];
                if code == 0 {
                    nflags[c as usize] |= NFLAG_SPAWN_SKIP;
                    continue;
                }
                if (code as usize) >= NUM_UNITS {
                    continue;
                }
                nfinal[c as usize] = 1 + code;
                nflags[c as usize] |= NFLAG_SPAWNED;
                let slot = code as usize - 1;
                let cost = base.buyable_stats(Unit(code)).cost;
                if reinf[0][slot] > 0 {
                    reinf[0][slot] -= 1;
                } else {
                    money[0] = money[0].saturating_sub(cost);
                }
                nw[0] += cost as i32;
                my_bb |= bit(c);
            }

            apply_net_enemy_disps(
                base,
                d.spec.spells.disps_slice(),
                d.fated,
                &d.spec.targets,
                nfinal,
                nflags,
                Some(&mut opp_bb),
                Some(&mut opp_necro),
            );

            (nw, my_bb, opp_bb, my_necro, opp_necro)
        }
        _ => {
            for e in cells(d.fated) {
                let t = d.spec.targets[e as usize];
                let cell = base.cells[e as usize];
                match t {
                    TARGET_STAY => {
                        nflags[e as usize] |= NFLAG_STAY;
                    }
                    TARGET_KILL => {
                        nflags[e as usize] |= NFLAG_KILL;
                        if cell != 0 {
                            let side = usize::from(cell_side(cell));
                            money[side] = money[side].saturating_add(cell_rebate(base, cell));
                        }
                    }
                    TARGET_UNSUMMON => {
                        nflags[e as usize] |= NFLAG_UNSUMMON;
                        if cell != 0 {
                            let side = usize::from(cell_side(cell));
                            let u_idx = cell_unit(cell).index();
                            if u_idx > 0 {
                                reinf[side][u_idx - 1] =
                                    reinf[side][u_idx - 1].saturating_add(1);
                            }
                        }
                    }
                    _ => {}
                }
            }

            let mut nw = [0i32; 2];
            let mut my_bb: Bb = 0;
            let mut opp_bb: Bb = 0;
            let mut my_necro: Option<u8> = None;
            let mut opp_necro: Option<u8> = None;
            let mut handled_movers: Bb = 0;
            for c in cells(byte_mask(&base.cells, 1, 2 * NUM_UNITS as u8)) {
                let cell = base.cells[c as usize];
                if cell <= NUM_UNITS as u8 {
                    if has(d.movers, c) {
                        handled_movers |= bit(c);
                        nflags[c as usize] |= NFLAG_DECIDED;
                        let k = d.spec.moves[c as usize];
                        if k == MOVE_EXILE {
                            if let Some(slot) = blink_exile_slot(base, c) {
                                reinf[0][slot] = reinf[0][slot].saturating_add(1);
                            }
                            continue;
                        }
                        nw[0] += cell_cost(base, cell);
                        let dest = if k == NO_MOVE {
                            c
                        } else {
                            move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8)
                        };
                        if (dest as usize) < NUM_CELLS {
                            nfinal[dest as usize] = 1 + cell_unit(cell).0;
                            my_bb |= bit(dest);
                            if cell == 1 {
                                my_necro = Some(dest);
                            }
                        }
                    } else {
                        nw[0] += cell_cost(base, cell);
                        my_bb |= bit(c);
                        if cell == 1 {
                            my_necro = Some(c);
                        }
                    }
                } else {
                    let removed = has(d.fated, c)
                        && matches!(
                            d.spec.targets[c as usize],
                            TARGET_KILL | TARGET_UNSUMMON
                        );
                    if !removed {
                        nw[1] += cell_cost(base, cell);
                        opp_bb |= bit(c);
                        if cell == 1 + NUM_UNITS as u8 {
                            opp_necro = Some(c);
                        }
                    }
                }
            }
            for f in cells(d.movers & !handled_movers) {
                nflags[f as usize] |= NFLAG_DECIDED;
                let k = d.spec.moves[f as usize];
                if k == MOVE_EXILE {
                    continue;
                }
                let dest = if k == NO_MOVE {
                    f
                } else {
                    move_dest_opt(f as usize, k).map_or(NO_CELL, |x| x as u8)
                };
                let cell = base.cells[f as usize];
                if cell != 0 && (dest as usize) < NUM_CELLS {
                    nfinal[dest as usize] = 1 + cell_unit(cell).0;
                }
            }

            for c in cells(d.spawns) {
                let code = d.spec.spawns[c as usize];
                if code == 0 {
                    nflags[c as usize] |= NFLAG_SPAWN_SKIP;
                    continue;
                }
                if (code as usize) >= NUM_UNITS {
                    continue;
                }
                nfinal[c as usize] = 1 + code;
                nflags[c as usize] |= NFLAG_SPAWNED;
                let slot = code as usize - 1;
                let cost = base.buyable_stats(Unit(code)).cost;
                if reinf[0][slot] > 0 {
                    reinf[0][slot] -= 1;
                } else {
                    money[0] = money[0].saturating_sub(cost);
                }
                nw[0] += cost as i32;
                my_bb |= bit(c);
            }

            apply_net_enemy_disps(
                base,
                d.spec.spells.disps_slice(),
                d.fated,
                &d.spec.targets,
                nfinal,
                nflags,
                Some(&mut opp_bb),
                Some(&mut opp_necro),
            );

            (nw, my_bb, opp_bb, my_necro, opp_necro)
        }
    };

    nw[0] += i32::from(money[0]);
    nw[1] += i32::from(money[1]);
    for side in 0..2 {
        for (slot, &n) in reinf[side].iter().enumerate() {
            if n > 0 {
                nw[side] += i32::from(n) * base.buyable_stats(BUYABLE[slot]).cost as i32;
            }
        }
    }

    *nreinf = pack_slot_reinf(&reinf);
    sc.fill(0.0);
    sc[0] = f32::from(money[0]) / 10.0;
    sc[1] = f32::from(money[1]) / 10.0;
    sc[2] = f32::from(reinf[0][0]);
    sc[3] = f32::from(reinf[1][0]);
    sc[4] = f32::from(base.turns_left().min(MAX_TURNS)) / f32::from(MAX_TURNS);
    write_arb_mp_scalars(base, sc);

    let my_esc = necro_escape_count(
        my_necro,
        base.necros[0].def.is_flying(),
        my_bb,
        opp_bb,
        base.water,
    );
    let opp_esc = necro_escape_count(
        opp_necro,
        base.necros[1].def.is_flying(),
        my_bb,
        opp_bb,
        base.water,
    );
    let my_gy = (my_bb & base.graveyards).count_ones() as i32;
    let opp_gy = (opp_bb & base.graveyards).count_ones() as i32;
    sc[5] = (nw[0] - nw[1]) as f32 / 20.0;
    sc[6] = my_esc as f32 / 6.0;
    sc[7] = opp_esc as f32 / 6.0;
    sc[8] = (my_gy - opp_gy) as f32 / 4.0;
}

#[cfg(test)]
fn arb_scalars_with_board(
    base: &MinionsState,
    d: &Decided,
    board: Option<BoardSummary>,
    nreinf: &mut [[u8; 2]; MAX_ROSTER_SLOTS],
    sc: &mut [f32; N_GLOBAL_SCALARS],
) {
    let mut money = base.money;
    let mut reinf = base.reinforcements;
    for e in cells(d.fated) {
        let t = d.spec.targets[e as usize];
        let cell = base.cells[e as usize];
        if cell != 0 {
            let side = usize::from(cell_side(cell));
            if t == TARGET_KILL {
                money[side] = money[side].saturating_add(cell_rebate(base, cell));
            } else if t == TARGET_UNSUMMON {
                let u_idx = cell_unit(cell).index();
                if u_idx > 0 {
                    reinf[side][u_idx - 1] = reinf[side][u_idx - 1].saturating_add(1);
                }
            }
        }
    }
    for f in cells(d.movers) {
        if d.spec.moves[f as usize] == MOVE_EXILE {
            if let Some(slot) = blink_exile_slot(base, f) {
                reinf[0][slot] = reinf[0][slot].saturating_add(1);
            }
        }
    }
    for c in cells(d.spawns) {
        let code = d.spec.spawns[c as usize];
        if code == 0 || (code as usize) >= NUM_UNITS {
            continue;
        }
        let slot = code as usize - 1;
        if reinf[0][slot] > 0 {
            reinf[0][slot] -= 1;
        } else {
            money[0] = money[0].saturating_sub(base.buyable_stats(Unit(code)).cost);
        }
    }
    *nreinf = pack_slot_reinf(&reinf);
    sc.fill(0.0);
    sc[0] = f32::from(money[0]) / 10.0;
    sc[1] = f32::from(money[1]) / 10.0;
    sc[2] = f32::from(reinf[0][0]);
    sc[3] = f32::from(reinf[1][0]);
    sc[4] = f32::from(base.turns_left().min(MAX_TURNS)) / f32::from(MAX_TURNS);
    write_arb_mp_scalars(base, sc);

    let (nw, my_bb, opp_bb, my_necro, opp_necro) = match board {
        Some((board_nw, base_my_bb, base_opp_bb, base_my_necro, base_opp_necro, false)) => {
            let mut nw = [
                i32::from(money[0]) + board_nw[0],
                i32::from(money[1]) + board_nw[1],
            ];
            for side in 0..2 {
                for (slot, &n) in reinf[side].iter().enumerate() {
                    if n > 0 {
                        nw[side] += i32::from(n) * base.buyable_stats(BUYABLE[slot]).cost as i32;
                    }
                }
            }
            let moved_my = base_my_bb & d.movers;
            let mut my_bb = base_my_bb & !moved_my;
            let mut my_necro = base_my_necro;
            for c in cells(moved_my) {
                let k = d.spec.moves[c as usize];
                if k == MOVE_EXILE {
                    nw[0] -= cell_cost(base, base.cells[c as usize]);
                    if base_my_necro == Some(c) {
                        my_necro = None;
                    }
                    continue;
                }
                let dest = if k == NO_MOVE {
                    c
                } else {
                    move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8)
                };
                if (dest as usize) < NUM_CELLS {
                    my_bb |= bit(dest);
                    if base_my_necro == Some(c) {
                        my_necro = Some(dest);
                    }
                } else if base_my_necro == Some(c) {
                    my_necro = None;
                }
            }
            let mut opp_bb = base_opp_bb;
            let mut opp_necro = base_opp_necro;
            for c in cells(base_opp_bb & d.fated) {
                if matches!(
                    d.spec.targets[c as usize],
                    TARGET_KILL | TARGET_UNSUMMON
                ) {
                    nw[1] -= cell_cost(base, base.cells[c as usize]);
                    opp_bb &= !bit(c);
                    if base_opp_necro == Some(c) {
                        opp_necro = None;
                    }
                }
            }
            for c in cells(d.spawns) {
                let code = d.spec.spawns[c as usize];
                if code != 0 && (code as usize) < NUM_UNITS {
                    nw[0] += base.buyable_stats(Unit(code)).cost as i32;
                    my_bb |= bit(c);
                }
            }
            (nw, my_bb, opp_bb, my_necro, opp_necro)
        }
        _ => {
            let mut nw = [i32::from(money[0]), i32::from(money[1])];
            for side in 0..2 {
                for (slot, &n) in reinf[side].iter().enumerate() {
                    if n > 0 {
                        nw[side] += i32::from(n) * base.buyable_stats(BUYABLE[slot]).cost as i32;
                    }
                }
            }
            let mut my_bb: Bb = 0;
            let mut opp_bb: Bb = 0;
            let mut my_necro: Option<u8> = None;
            let mut opp_necro: Option<u8> = None;
            for c in cells(byte_mask(&base.cells, 1, 2 * NUM_UNITS as u8)) {
                let cell = base.cells[c as usize];
                if cell <= NUM_UNITS as u8 {
                    if has(d.movers, c) {
                        let k = d.spec.moves[c as usize];
                        if k == MOVE_EXILE {
                            continue;
                        }
                        nw[0] += cell_cost(base, cell);
                        let dest = if k == NO_MOVE {
                            c
                        } else {
                            move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8)
                        };
                        if (dest as usize) < NUM_CELLS {
                            my_bb |= bit(dest);
                            if cell == 1 {
                                my_necro = Some(dest);
                            }
                        }
                    } else {
                        nw[0] += cell_cost(base, cell);
                        my_bb |= bit(c);
                        if cell == 1 {
                            my_necro = Some(c);
                        }
                    }
                } else {
                    let removed = has(d.fated, c)
                        && matches!(
                            d.spec.targets[c as usize],
                            TARGET_KILL | TARGET_UNSUMMON
                        );
                    if !removed {
                        nw[1] += cell_cost(base, cell);
                        opp_bb |= bit(c);
                        if cell == 1 + NUM_UNITS as u8 {
                            opp_necro = Some(c);
                        }
                    }
                }
            }
            for c in cells(d.spawns) {
                let code = d.spec.spawns[c as usize];
                if code != 0 && (code as usize) < NUM_UNITS {
                    nw[0] += base.buyable_stats(Unit(code)).cost as i32;
                    my_bb |= bit(c);
                }
            }
            (nw, my_bb, opp_bb, my_necro, opp_necro)
        }
    };

    let my_esc = necro_escape_count(
        my_necro,
        base.necros[0].def.is_flying(),
        my_bb,
        opp_bb,
        base.water,
    );
    let opp_esc = necro_escape_count(
        opp_necro,
        base.necros[1].def.is_flying(),
        my_bb,
        opp_bb,
        base.water,
    );
    let my_gy = (my_bb & base.graveyards).count_ones() as i32;
    let opp_gy = (opp_bb & base.graveyards).count_ones() as i32;
    sc[5] = (nw[0] - nw[1]) as f32 / 20.0;
    sc[6] = my_esc as f32 / 6.0;
    sc[7] = opp_esc as f32 / 6.0;
    sc[8] = (my_gy - opp_gy) as f32 / 4.0;
}

fn arb_post_only_scalars(
    s: &StepState,
    p: &MinionsState,
    nreinf: &mut [[u8; 2]; MAX_ROSTER_SLOTS],
    sc: &mut [f32; N_GLOBAL_SCALARS],
) {
    *nreinf = pack_slot_reinf(&p.reinforcements);
    sc.fill(0.0);
    sc[0] = f32::from(p.money[0]) / 10.0;
    sc[1] = f32::from(p.money[1]) / 10.0;
    sc[2] = f32::from(p.reinforcements[0][0]);
    sc[3] = f32::from(p.reinforcements[1][0]);
    sc[4] = f32::from(s.base.turns_left().min(MAX_TURNS)) / f32::from(MAX_TURNS);
    write_arb_mp_scalars(&s.base, sc);

    let mut nw = [i32::from(p.money[0]), i32::from(p.money[1])];
    for side in 0..2 {
        for (slot, &n) in p.reinforcements[side].iter().enumerate() {
            if n > 0 {
                nw[side] += i32::from(n) * p.buyable_stats(BUYABLE[slot]).cost as i32;
            }
        }
    }
    let mut my_bb: Bb = 0;
    let mut opp_bb: Bb = 0;
    let mut my_necro: Option<u8> = None;
    let mut opp_necro: Option<u8> = None;
    for c in cells(byte_mask(&p.cells, 1, 2 * NUM_UNITS as u8)) {
        let cell = p.cells[c as usize];
        if cell <= NUM_UNITS as u8 {
            nw[0] += cell_cost(p, cell);
            my_bb |= bit(c);
            if cell == 1 && my_necro.is_none() {
                my_necro = Some(c);
            }
        } else {
            nw[1] += cell_cost(p, cell);
            opp_bb |= bit(c);
            if cell == 1 + NUM_UNITS as u8 && opp_necro.is_none() {
                opp_necro = Some(c);
            }
        }
    }
    let my_esc = necro_escape_count(
        my_necro,
        p.necros[0].def.is_flying(),
        my_bb,
        opp_bb,
        p.water,
    );
    let opp_esc = necro_escape_count(
        opp_necro,
        p.necros[1].def.is_flying(),
        my_bb,
        opp_bb,
        p.water,
    );
    let gy_diff =
        (my_bb & p.graveyards).count_ones() as i32 - (opp_bb & p.graveyards).count_ones() as i32;
    sc[5] = (nw[0] - nw[1]) as f32 / 20.0;
    sc[6] = my_esc as f32 / 6.0;
    sc[7] = opp_esc as f32 / 6.0;
    sc[8] = gy_diff as f32 / 4.0;
    sc[9] = f32::from(u8::from(s.stage == Stage::CombatSpells));
    sc[10] = f32::from(u8::from(s.stage == Stage::Spawns));
    sc[11] = if s.stage == Stage::Spawns {
        s.spawn_cells.len().saturating_sub(s.idx) as f32 / 10.0
    } else {
        0.0
    };
}

/// Scalar & reinforcement projection during `Stage::PostCombatBoard` (`#1575 §3`):
/// uses `PcbCtx::pcb_lower_bound_resources` for O(1) lower-bound `money[0]`/`reinf[0]` and
/// sets `sc[9] = 0.0`, `sc[10] = 1.0`, `sc[11] = unmatched_existing / 10.0`.
fn arb_pcb_scalars(
    s: &StepState,
    p: &MinionsState,
    ctx: &PcbCtx,
    nreinf: &mut [[u8; 2]; MAX_ROSTER_SLOTS],
    sc: &mut [f32; N_GLOBAL_SCALARS],
) {
    let (min_gold, min_reinf, unmatched) =
        ctx.pcb_lower_bound_resources(s.pcb_necro_move(), &s.spec.spawns);
    let reinf = [min_reinf, p.reinforcements[1]];
    let money = [p.money[0].saturating_sub(min_gold), p.money[1]];
    *nreinf = pack_slot_reinf(&reinf);
    sc.fill(0.0);
    sc[0] = f32::from(money[0]) / 10.0;
    sc[1] = f32::from(money[1]) / 10.0;
    sc[2] = f32::from(reinf[0][0]);
    sc[3] = f32::from(reinf[1][0]);
    sc[4] = f32::from(s.base.turns_left().min(MAX_TURNS)) / f32::from(MAX_TURNS);
    write_arb_mp_scalars(&s.base, sc);

    let mut nw = [i32::from(money[0]), i32::from(money[1])];
    for side in 0..2 {
        for (slot, &n) in reinf[side].iter().enumerate() {
            if n > 0 {
                nw[side] += i32::from(n) * p.buyable_stats(BUYABLE[slot]).cost as i32;
            }
        }
    }
    let mut my_bb: Bb = 0;
    let mut opp_bb: Bb = 0;
    let mut my_necro: Option<u8> = None;
    let mut opp_necro: Option<u8> = None;
    let mut w_cnt = [0u8; NUM_UNITS];
    for c in cells(byte_mask(&p.cells, 1, 2 * NUM_UNITS as u8)) {
        let cell = p.cells[c as usize];
        if cell <= NUM_UNITS as u8 {
            nw[0] += cell_cost(p, cell);
            my_bb |= bit(c);
            if cell == 1 {
                if my_necro.is_none() {
                    my_necro = Some(c);
                }
            } else {
                w_cnt[(cell - 1) as usize] = w_cnt[(cell - 1) as usize].saturating_add(1);
            }
        } else {
            nw[1] += cell_cost(p, cell);
            opp_bb |= bit(c);
            if cell == 1 + NUM_UNITS as u8 && opp_necro.is_none() {
                opp_necro = Some(c);
            }
        }
    }
    // Fold committed Necromancer move and committed `nfinal` spawn/reposition cells into
    // `my_necro`, `my_bb`, and net-worth conservation (`X3b`).
    if ctx.necro_orig != NO_CELL {
        let nk = s.pcb_necro_move();
        if nk != NO_MOVE {
            if let Some(dst) = move_dest_opt(ctx.necro_orig as usize, nk) {
                my_bb &= !bit(ctx.necro_orig);
                my_bb |= bit(dst as u8);
                my_necro = Some(dst as u8);
            }
        }
    }
    let mut s_cnt = [0u8; NUM_UNITS];
    for c in 0..NUM_CELLS {
        let code = s.spec.spawns[c];
        if code > 0 && (code as usize) < NUM_UNITS {
            s_cnt[code as usize] = s_cnt[code as usize].saturating_add(1);
            my_bb |= bit(c as u8);
        }
    }
    for &u in &BUYABLE {
        let need = s_cnt[u.index()].saturating_sub(w_cnt[u.index()]);
        if need > 0 {
            nw[0] += i32::from(need) * p.buyable_stats(u).cost as i32;
        }
    }
    let my_esc = necro_escape_count(
        my_necro,
        p.necros[0].def.is_flying(),
        my_bb,
        opp_bb,
        p.water,
    );
    let opp_esc = necro_escape_count(
        opp_necro,
        p.necros[1].def.is_flying(),
        my_bb,
        opp_bb,
        p.water,
    );
    let gy_diff =
        (my_bb & p.graveyards).count_ones() as i32 - (opp_bb & p.graveyards).count_ones() as i32;
    sc[5] = (nw[0] - nw[1]) as f32 / 20.0;
    sc[6] = my_esc as f32 / 6.0;
    sc[7] = opp_esc as f32 / 6.0;
    sc[8] = gy_diff as f32 / 4.0;
    sc[9] = 0.0;
    sc[10] = 1.0;
    sc[11] = f32::from(unmatched) / 10.0;
}

/// Build mover-relative [`ArbNodeInputs`] reusing a precomputed [`ArbBasePrecomp`].
pub(crate) fn arb_node_inputs_with_base(s: &StepState, pre: &ArbBasePrecomp) -> ArbNodeInputs {
    let d = decided_of(s);
    let mut nfinal = [0u8; NUM_CELLS];
    let mut nflags = [0u8; NUM_CELLS];
    let mut nreinf = [[0u8; 2]; MAX_ROSTER_SLOTS];
    let mut nscal = [0.0f32; N_GLOBAL_SCALARS];
    let mut nspell = pre.turn.rspell;
    let mut ndur = [[0u8; RDUR_CHANNELS]; NUM_CELLS];
    if let (
        Stage::Spawns
        | Stage::PostMoves
        | Stage::PostPortal
        | Stage::PostCombatBoard
        | Stage::CombatSpells
        | Stage::EndDurations
        | Stage::CardSettlement,
        Some(p),
    ) = (s.stage, s.post())
    {
        if s.stage == Stage::PostMoves {
            if let Some(p3) = s.post_cat3() {
                arb_post_moves_decided_and_scalars(
                    s,
                    p,
                    p3,
                    &mut nfinal,
                    &mut nflags,
                    &mut nreinf,
                    &mut nscal,
                );
            } else {
                arb_decided_arrays(&s.base, &d, &mut nfinal, &mut nflags);
                arb_post_only_scalars(s, p, &mut nreinf, &mut nscal);
            }
        } else if s.spec.spells.pcb_mode == 2
            && matches!(
                s.stage,
                Stage::Spawns | Stage::PostPortal | Stage::EndDurations | Stage::CardSettlement
            )
        {
            arb_post_cat3_live_decided_arrays(s, p, &d, &mut nfinal, &mut nflags);
            arb_post_only_scalars(s, p, &mut nreinf, &mut nscal);
        } else {
            arb_decided_arrays(&s.base, &d, &mut nfinal, &mut nflags);
            if s.stage == Stage::PostCombatBoard {
                if let Some(ctx) = s.pcb_ctx() {
                    arb_pcb_scalars(s, p, ctx, &mut nreinf, &mut nscal);
                } else {
                    arb_post_only_scalars(s, p, &mut nreinf, &mut nscal);
                }
            } else {
                arb_post_only_scalars(s, p, &mut nreinf, &mut nscal);
            }
        }
        if s.base.spells_enabled {
            project_node_spells(
                &s.base,
                p,
                &s.spec.spells,
                s.stage,
                s.stage == Stage::CardSettlement,
                false,
                s.offer_alive,
                s.pcb_extra_phi_drop(),
                &mut nscal,
                &mut nspell,
                &mut ndur,
            );
        }
    } else {
        arb_decided_and_scalars_with_board(
            &s.base,
            &d,
            Some((
                pre.board_nw,
                pre.my_bb,
                pre.opp_bb,
                pre.my_necro,
                pre.opp_necro,
                pre.multi_necro,
            )),
            &mut nfinal,
            &mut nflags,
            &mut nreinf,
            &mut nscal,
        );
        arb_stage_scalars(s, &mut nscal);
        if s.stage == Stage::Terminal && s.base.spells_enabled {
            project_terminal_decl_spells(
                &s.base,
                &nfinal,
                &nflags,
                &s.spec.spells,
                &mut nscal,
                &mut nspell,
                &mut ndur,
            );
        }
    }
    ArbNodeInputs {
        nfinal,
        nflags,
        nreinf,
        nscal,
        nspell,
        ndur,
    }
}

/// Build mover-relative [`ArbNodeInputs`] for a lattice node [`StepState`].
pub fn arb_node_inputs(s: &StepState) -> ArbNodeInputs {
    let d = decided_of(s);
    let mut nfinal = [0u8; NUM_CELLS];
    let mut nflags = [0u8; NUM_CELLS];
    let mut nreinf = [[0u8; 2]; MAX_ROSTER_SLOTS];
    let mut nscal = [0.0f32; N_GLOBAL_SCALARS];
    let mut nspell = s
        .base
        .observable_spell_view()
        .map_or([[0u8; NUM_SPELLS]; RSPELL_CHANNELS], |o| o.encode_rspell());
    let mut ndur = [[0u8; RDUR_CHANNELS]; NUM_CELLS];
    if let (
        Stage::Spawns
        | Stage::PostMoves
        | Stage::PostPortal
        | Stage::PostCombatBoard
        | Stage::CombatSpells
        | Stage::EndDurations
        | Stage::CardSettlement,
        Some(p),
    ) = (s.stage, s.post())
    {
        if s.stage == Stage::PostMoves {
            if let Some(p3) = s.post_cat3() {
                arb_post_moves_decided_and_scalars(
                    s,
                    p,
                    p3,
                    &mut nfinal,
                    &mut nflags,
                    &mut nreinf,
                    &mut nscal,
                );
            } else {
                arb_decided_arrays(&s.base, &d, &mut nfinal, &mut nflags);
                arb_post_only_scalars(s, p, &mut nreinf, &mut nscal);
            }
        } else if s.spec.spells.pcb_mode == 2
            && matches!(
                s.stage,
                Stage::Spawns | Stage::PostPortal | Stage::EndDurations | Stage::CardSettlement
            )
        {
            arb_post_cat3_live_decided_arrays(s, p, &d, &mut nfinal, &mut nflags);
            arb_post_only_scalars(s, p, &mut nreinf, &mut nscal);
        } else {
            arb_decided_arrays(&s.base, &d, &mut nfinal, &mut nflags);
            if s.stage == Stage::PostCombatBoard {
                if let Some(ctx) = s.pcb_ctx() {
                    arb_pcb_scalars(s, p, ctx, &mut nreinf, &mut nscal);
                } else {
                    arb_post_only_scalars(s, p, &mut nreinf, &mut nscal);
                }
            } else {
                arb_post_only_scalars(s, p, &mut nreinf, &mut nscal);
            }
        }
        if s.base.spells_enabled {
            project_node_spells(
                &s.base,
                p,
                &s.spec.spells,
                s.stage,
                s.stage == Stage::CardSettlement,
                false,
                s.offer_alive,
                s.pcb_extra_phi_drop(),
                &mut nscal,
                &mut nspell,
                &mut ndur,
            );
        }
    } else {
        arb_decided_and_scalars_with_board(
            &s.base,
            &d,
            None,
            &mut nfinal,
            &mut nflags,
            &mut nreinf,
            &mut nscal,
        );
        arb_stage_scalars(s, &mut nscal);
        if s.stage == Stage::Terminal && s.base.spells_enabled {
            project_terminal_decl_spells(
                &s.base,
                &nfinal,
                &nflags,
                &s.spec.spells,
                &mut nscal,
                &mut nspell,
                &mut ndur,
            );
        }
    }
    ArbNodeInputs {
        nfinal,
        nflags,
        nreinf,
        nscal,
        nspell,
        ndur,
    }
}

/// Shared terminal-declaration spell projection for `arb_decl_inputs` (`MLAE` v2) and
/// `decl_state` (`Stage::Terminal`, `post = None`) runtime `tier2_energy.onnx` queries.
#[allow(clippy::too_many_arguments)]
fn project_terminal_decl_spells(
    base: &MinionsState,
    nfinal: &[u8; NUM_CELLS],
    nflags: &[u8; NUM_CELLS],
    spells: &SpellTurnSpec,
    nscal: &mut [f32; N_GLOBAL_SCALARS],
    nspell: &mut [[u8; NUM_SPELLS]; RSPELL_CHANNELS],
    ndur: &mut [[u8; RDUR_CHANNELS]; NUM_CELLS],
) {
    // Build lightweight post-move/spawn board projection for closed-form canonical `ndur`
    // (spells target surviving enemy minions or final friendly minions/spawns).
    let mut proj = base.clone();
    // 1. Replay `cs_terrain_ops` onto `proj.spells.terrains` before `project_node_spells` projects `end_terrain_ops`.
    if let Some(sp) = proj.spells.as_mut() {
        for &op in spells.cs_terrain_ops_slice() {
            if op.op == TERRAIN_OP_NORMALIZE {
                if let Some(k) = op.terrain_kind() {
                    sp.terrains[k.index()] = NO_CELL;
                }
            } else if let Some(k) = op.terrain_kind() {
                sp.terrains[k.index()] = op.dst;
            }
        }
    }
    // 2. Clear killed/unsummoned enemies and friendly origins, then replay `disps` in place
    //    so enemy `unit_durs` (e.g. Shield +1 Ward) follow the enemy to `c_final` (`#1618 M7.3`).
    for c in 0..NUM_CELLS {
        if (nflags[c] & (NFLAG_KILL | NFLAG_UNSUMMON)) != 0 {
            proj.cells[c] = 0;
        } else if proj.cells[c] != 0 && proj.cells[c] <= NUM_UNITS as u8 {
            proj.cells[c] = 0;
        }
    }
    for &disp in spells.disps_slice() {
        proj.displace_enemy_in_place(disp.src as usize, disp.dst as usize);
    }
    // 3. Write friendly `nfinal` entries (skipping displaced enemies moved in step 2).
    for c in 0..NUM_CELLS {
        let nf = nfinal[c];
        if nf != 0 && (nflags[c] & NFLAG_ENEMY_DISPLACED_TO) == 0 {
            proj.cells[c] = nf;
        }
    }
    let term_offer_alive = match (
        base.spells.as_deref().and_then(|sp| sp.cold.offered),
        spells.pick_offer,
    ) {
        (None, _) => OFFER_MASK_NONE,
        (Some(pool), p) if p >= 1 && (p as usize) <= pool.len() => {
            offer_slot_bit(pool.canon_idx(p - 1))
        }
        (Some(pool), _) => init_offer_alive(Some(pool)),
    };
    project_node_spells(
        base,
        &proj,
        spells,
        Stage::Terminal,
        true,
        true,
        term_offer_alive,
        0,
        nscal,
        nspell,
        ndur,
    );
}

/// Build mover-relative [`ArbNodeInputs`] for a complete declaration `spec` from `start` (`MLAE` child).
pub fn arb_decl_inputs(start: &StepState, spec: &TurnSpec) -> ArbNodeInputs {
    let all = |v: &[u8]| v.iter().fold(0, |b, &c| b | bit(c));
    let (fated, movers) = if start.is_lazy_turn() || spec.spells.pcb_mode >= 1 {
        (start.base.side_bb(1), start.base.side_bb(0))
    } else {
        (all(&start.enemies), all(&start.friends))
    };
    let d = Decided {
        spec,
        fated,
        movers,
        spawns: byte_mask(&spec.spawns, 1, u8::MAX),
    };
    let mut nfinal = [0u8; NUM_CELLS];
    let mut nflags = [0u8; NUM_CELLS];
    let mut nreinf = [[0u8; 2]; MAX_ROSTER_SLOTS];
    let mut nscal = [0.0f32; N_GLOBAL_SCALARS];
    let mut nspell = start
        .base
        .observable_spell_view()
        .map_or([[0u8; NUM_SPELLS]; RSPELL_CHANNELS], |o| o.encode_rspell());
    let mut ndur = [[0u8; RDUR_CHANNELS]; NUM_CELLS];
    arb_decided_and_scalars_with_board(
        &start.base,
        &d,
        None,
        &mut nfinal,
        &mut nflags,
        &mut nreinf,
        &mut nscal,
    );
    if start.base.spells_enabled {
        project_terminal_decl_spells(
            &start.base,
            &nfinal,
            &nflags,
            &spec.spells,
            &mut nscal,
            &mut nspell,
            &mut ndur,
        );
    }
    ArbNodeInputs {
        nfinal,
        nflags,
        nreinf,
        nscal,
        nspell,
        ndur,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::sync::Arc;
    use std::time::Instant;

    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use playground_core::Game;

    use crate::game::{net_worth, Minions, MinionsMove, EXHAUSTED, PHASE_ATTACK};
    use crate::map::{
        generate_random_map, idx, DEFAULT_GRAVEYARD_BB, GRAVEYARD_XY, N, NECRO_START, NEIGHBORS,
        NO_CELL,
    };
    use crate::steps::attack_part;
    use crate::units::{
        Unit, UnitDef, UnitTable, CAT_CERBERUS, CAT_HAUNT, CAT_HORROR, CAT_SORCERER, CAT_VOID,
        CAT_WIGHT, CLASSIC_GHOST, CLASSIC_SERPENT, CLASSIC_SKELETON, CLASSIC_WARG, DEF_NECROMANCER,
        DEF_ZOMBIE, LEGACY_NUM_BUYABLE, NECRO_ARCANE, NECRO_BASIC, NECRO_CATALOG, NECRO_DEADLY,
        NECRO_FLURRY, NECRO_MOUNTED, NECRO_RANGED, NECRO_ZOMBIE, NUM_UNITS,
    };

    fn put_piece(s: &mut MinionsState, cell: u8, side: u8, u: Unit) {
        s.cells[cell as usize] = 1 + u.0 + NUM_UNITS as u8 * side;
    }

    fn v1_ref(s: &StepState) -> (Vec<u16>, [f32; N_SCALARS]) {
        let d = decided_of(s);
        let mut act = Vec::new();
        let mut push = |p: usize, c: u8| act.push((p * NUM_CELLS + c as usize) as u16);
        for c in 0..NUM_CELLS as u8 {
            if let Some((side, u)) = s.base.piece_at(c) {
                push(LV_UNITS + side as usize * 6 + u.index(), c);
            }
            if has(s.base.graveyards, c) {
                push(LV_GRAVE, c);
            }
            if has(s.base.water, c) {
                push(LV_WATER, c);
            }
        }
        for e in cells(d.fated) {
            let p = match d.spec.targets[e as usize] {
                TARGET_STAY => 0,
                TARGET_KILL => 1,
                TARGET_UNSUMMON => 2,
                _ => continue,
            };
            push(LV_FATE + p, e);
        }
        for f in cells(d.movers) {
            push(LV_DECIDED, f);
            let k = d.spec.moves[f as usize];
            if k == MOVE_EXILE {
                continue;
            }
            let dest = if k == NO_MOVE {
                f
            } else {
                move_dest_opt(f as usize, k).map_or(NO_CELL, |x| x as u8)
            };
            if let (Some((_, u)), true) = (s.base.piece_at(f), (dest as usize) < NUM_CELLS) {
                push(LV_FINAL + u.index(), dest);
            }
        }
        for c in cells(d.spawns) {
            let code = d.spec.spawns[c as usize];
            let Some(u) = (code != 0).then(|| Unit::from_index(code)).flatten() else {
                continue;
            };
            push(LV_FINAL + u.index(), c);
            push(LV_SPAWNED, c);
        }
        act.truncate(MAX_ACTIVE);
        let mut money = s.base.money;
        let mut reinf = s.base.reinforcements;
        for e in cells(d.fated) {
            let t = d.spec.targets[e as usize];
            if let Some((side, u)) = s.base.piece_at(e) {
                if t == TARGET_KILL {
                    money[side as usize] = money[side as usize].saturating_add(s.base.stats_for(side, u).rebate);
                } else if t == TARGET_UNSUMMON {
                    if let Some(slot) = u.reinforcement_slot() {
                        reinf[side as usize][slot] = reinf[side as usize][slot].saturating_add(1);
                    }
                }
            }
        }
        for f in cells(d.movers) {
            if d.spec.moves[f as usize] == MOVE_EXILE {
                if let Some(slot) = blink_exile_slot(&s.base, f) {
                    reinf[0][slot] = reinf[0][slot].saturating_add(1);
                }
            }
        }
        for c in cells(d.spawns) {
            let code = d.spec.spawns[c as usize];
            let Some(u) = (code != 0).then(|| Unit::from_index(code)).flatten() else {
                continue;
            };
            if let Some(slot) = u.reinforcement_slot() {
                if reinf[0][slot] > 0 {
                    reinf[0][slot] -= 1;
                } else {
                    money[0] = money[0].saturating_sub(s.base.buyable_stats(u).cost);
                }
            }
        }
        let mut sc = [0f32; N_SCALARS];
        sc[0] = f32::from(money[0]) / 10.0;
        sc[1] = f32::from(money[1]) / 10.0;
        for (side, r) in reinf.iter().enumerate() {
            for (slot, &n) in r[..LEGACY_NUM_BUYABLE].iter().enumerate() {
                sc[2 + side * 5 + slot] = f32::from(n);
            }
        }
        sc[12] = f32::from(s.base.turns_left().min(MAX_TURNS)) / f32::from(MAX_TURNS);
        write_mp_scalars(&s.base, &mut sc);
        if let (Stage::Spawns, Some(p)) = (s.stage, s.post()) {
            sc[0] = f32::from(p.money[0]) / 10.0;
            sc[1] = f32::from(p.money[1]) / 10.0;
            for (side, r) in p.reinforcements.iter().enumerate() {
                for (slot, &n) in r[..LEGACY_NUM_BUYABLE].iter().enumerate() {
                    sc[2 + side * 5 + slot] = f32::from(n);
                }
            }
        }
        (act, sc)
    }

    /// At a turn start the lattice view's position channels are the steps
    /// view's (what the trunk reads), and nothing is decided.
    #[test]
    fn turn_start_matches_steps_position_channels() {
        for bid in [0, 2] {
            let s = StepState::begin(&MinionsState::with_bid(bid), 3);
            let (mut a, mut sa) = (Vec::new(), [0f32; N_SCALARS]);
            node_features(&s, &mut a, &mut sa);
            let (mut b, mut sb) = (Vec::new(), [0f32; N_SCALARS]);
            s.view().features(&mut b, &mut sb);
            let pos = |v: &[u16]| {
                let mut x: Vec<u16> = v
                    .iter()
                    .copied()
                    .filter(|&i| (i as usize) < 13 * NUM_CELLS)
                    .collect();
                x.sort();
                x
            };
            assert_eq!(pos(&a), pos(&b));
            assert!(a.iter().all(|&i| (i as usize) < 13 * NUM_CELLS));
            assert_eq!(&sa[..LV_SCALARS], &sb[..LV_SCALARS]);
        }
    }

    #[test]
    fn v1_stays_bit_identical_and_zero_on_all_8_dead_channels() {
        let mut s = StepState::begin(&MinionsState::with_bid(6), 42);
        let mut rng = 0x1234_5678_9abc_def0u64;
        for _ in 0..80 {
            if s.is_terminal() {
                break;
            }
            let (want_a, want_s) = v1_ref(&s);
            let (mut got_a, mut got_s) = (Vec::new(), [0f32; N_SCALARS]);
            node_features(&s, &mut got_a, &mut got_s);
            assert_eq!(got_a, want_a);
            assert_eq!(got_s.map(f32::to_bits), want_s.map(f32::to_bits));
            assert!(
                got_a.iter().all(|&x| (x as usize) < LV_SPAWN_SKIP * NUM_CELLS),
                "V1 must never emit plane 24"
            );
            for k in [3, 6, 8, 11, 13, 14, 15] {
                assert_eq!(got_s[k].to_bits(), 0f32.to_bits(), "V1 sc[{k}] must be 0");
            }
            let opts = s.options();
            if opts.is_empty() {
                break;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let pick = opts[(rng as usize) % opts.len()];
            s = s.child(pick);
        }
    }

    #[test]
    fn v2_distinguishes_spawn_zero_and_populates_tactical_scalars() {
        // Turn 1 (second mover, has a spawn phase and money = 6) so Stage::Spawns has open hexes + buys.
        let mut real = MinionsState::with_bid(6);
        real.turn = 1;
        real.spawn_locked = false;
        real.side = 0;
        real.money = [8, 2];
        // Clear default zombies around Necro 0 except 2, put 1 friendly Zombie on a graveyard and 1 enemy Skeleton
        // adjacent to our Necro + 2 enemy Zombies on graveyards.
        real.cells.fill(0);
        let my_necro = NECRO_START[0];
        let opp_necro = NECRO_START[1];
        put_piece(&mut real, my_necro, 0, Unit::NECROMANCER);
        put_piece(&mut real, opp_necro, 1, Unit::NECROMANCER);

        let my_nbs: Vec<u8> = NEIGHBORS[my_necro as usize]
            .iter()
            .copied()
            .filter(|&c| c != NO_CELL)
            .collect();
        let opp_nbs: Vec<u8> = NEIGHBORS[opp_necro as usize]
            .iter()
            .copied()
            .filter(|&c| c != NO_CELL)
            .collect();
        // Put 1 friendly Skeleton adjacent to our Necro, and 1 enemy Zombie adjacent to our Necro (so 4 of 6 nbs empty!).
        put_piece(&mut real, my_nbs[0], 0, Unit::SKELETON);
        let adj_enemy = my_nbs[1];
        put_piece(&mut real, adj_enemy, 1, Unit::SKELETON);
        // Surround opp_necro with 5 enemy Zombies (1 empty escape hex!).
        for &c in opp_nbs.iter().take(5) {
            put_piece(&mut real, c, 1, Unit::ZOMBIE);
        }
        // Put a friendly Warg on graveyard 0, and an enemy Warg on graveyard 1 & 2 (choosing ones that don't collide).
        let gys: Vec<u8> = GRAVEYARD_XY.iter().map(|&(x, y)| idx(x, y)).collect();
        let mut placed_my_gy = 0i32;
        let mut placed_opp_gy = 0i32;
        for &g in &gys {
            if real.cells[g as usize] != 0 {
                continue;
            }
            if placed_my_gy == 0 {
                put_piece(&mut real, g, 0, Unit::WARG);
                placed_my_gy += 1;
            } else if placed_opp_gy < 2 {
                put_piece(&mut real, g, 1, Unit::WARG);
                placed_opp_gy += 1;
            }
        }
        real.prime_nw_hist();

        let mut s = StepState::begin(&real, 7);
        assert_eq!(s.stage, Stage::Fates);
        let (mut act2, mut sc2) = (Vec::new(), [0f32; N_SCALARS]);
        node_features_v2(&s, &mut act2, &mut sc2);
        // Turn start: PosNet planes 0..12 untouched (no plane >= 13).
        assert!(act2.iter().all(|&x| (x as usize) < 13 * NUM_CELLS));
        let want_nw = (net_worth(&real, 0) as i32 - net_worth(&real, 1) as i32) as f32 / 20.0;
        let want_gy = (real.graveyards_held(0) as i32 - real.graveyards_held(1) as i32) as f32 / 4.0;
        assert!((sc2[3] - want_nw).abs() < 1e-6);
        assert!((sc2[6] - 4.0 / 6.0).abs() < 1e-6);
        assert!((sc2[8] - 1.0 / 6.0).abs() < 1e-6);
        assert!((sc2[11] - want_gy).abs() < 1e-6);
        assert_eq!([sc2[13], sc2[14], sc2[15]], [0.0, 0.0, 0.0]);

        // Advance through Fates (kill the adjacent enemy Skeleton if offered, else stay) into Moves, then Spawns.
        while s.stage == Stage::Fates {
            let opts = s.options();
            let pick = if opts.contains(&TARGET_KILL) {
                TARGET_KILL
            } else {
                opts[0]
            };
            let prev_nw = sc2[3];
            let enemy_cell = s.enemies[s.idx];
            s = s.child(pick);
            node_features_v2(&s, &mut act2, &mut sc2);
            if pick == TARGET_KILL && enemy_cell == adj_enemy {
                // Enemy Skeleton (cost 4, rebate 2) killed: opp_nw drops by 2 -> nw_diff rises by +2 / 20 = +0.1,
                // and our Necro gains +1 free escape hex (5 / 6)!
                assert!((sc2[3] - (prev_nw + 2.0 / 20.0)).abs() < 1e-6);
                assert!((sc2[6] - 5.0 / 6.0).abs() < 1e-6);
            }
        }
        assert_eq!(s.stage, Stage::Moves);
        node_features_v2(&s, &mut act2, &mut sc2);
        assert_eq!([sc2[13], sc2[14], sc2[15]], [1.0, 0.0, 0.0]);

        while s.stage == Stage::Moves {
            let opts = s.options();
            s = s.child(opts[0]);
        }
        assert_eq!(s.stage, Stage::Spawns);
        assert!(s.spawn_cells.len() >= 2);
        let rem0 = s.spawn_cells.len();

        let (mut p_a1, mut p_s1) = (Vec::new(), [0f32; N_SCALARS]);
        let (mut p_a2, mut p_s2) = (Vec::new(), [0f32; N_SCALARS]);
        node_features(&s, &mut p_a1, &mut p_s1);
        node_features_v2(&s, &mut p_a2, &mut p_s2);
        assert_eq!(p_s2[13], 0.0);
        assert_eq!(p_s2[14], 1.0);
        assert!((p_s2[15] - rem0 as f32 / 10.0).abs() < 1e-6);

        // Commit choice == 0 (skip spawn) on the first spawn cell!
        let skipped_cell = s.spawn_cells[s.idx];
        let c0 = s.child(0);
        assert_eq!(c0.stage, Stage::Spawns);

        let (mut c_a1, mut c_s1) = (Vec::new(), [0f32; N_SCALARS]);
        let (mut c_a2, mut c_s2) = (Vec::new(), [0f32; N_SCALARS]);
        node_features(&c0, &mut c_a1, &mut c_s1);
        node_features_v2(&c0, &mut c_a2, &mut c_s2);

        // V1 collided identically on spawn=0; V2 separates them cleanly via plane 24 AND sc[15]!
        assert_eq!(p_a1, c_a1);
        assert_eq!(p_s1.map(f32::to_bits), c_s1.map(f32::to_bits));
        assert_ne!(p_a2, c_a2);
        let skip_feat = (LV_SPAWN_SKIP * NUM_CELLS + skipped_cell as usize) as u16;
        assert!(!p_a2.contains(&skip_feat));
        assert!(c_a2.contains(&skip_feat));
        assert!((c_s2[15] - (rem0 - 1) as f32 / 10.0).abs() < 1e-6);

        // Also verify projected scalars from (base, decided) match post_scalars from s.post bit-for-bit,
        // and buying a unit leaves nw_diff (sc[3]) invariant while reducing Necro escape if adjacent!
        let mut raw_sc = [0f32; N_SCALARS];
        scalars_ver(&c0.base, &decided_of(&c0), true, &mut raw_sc);
        for k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] {
            assert_eq!(raw_sc[k].to_bits(), c_s2[k].to_bits(), "mismatch on sc[{k}]");
        }
        let mut b_state = c0.clone();
        let buy_opts = b_state.options();
        if let Some(&buy) = buy_opts.iter().find(|&&u| u != 0) {
            let bought = b_state.child(buy);
            if bought.stage == Stage::Spawns {
                let (mut ba, mut bsc) = (Vec::new(), [0f32; N_SCALARS]);
                node_features_v2(&bought, &mut ba, &mut bsc);
                assert!((bsc[3] - c_s2[3]).abs() < 1e-6, "buying a unit is nw-neutral");
                let mut raw_b = [0f32; N_SCALARS];
                scalars_ver(&bought.base, &decided_of(&bought), true, &mut raw_b);
                for k in 0..13 {
                    assert_eq!(raw_b[k].to_bits(), bsc[k].to_bits(), "post vs base mismatch sc[{k}]");
                }
            }
        }
    }

    #[test]
    fn v2_step_delta_parts_and_decl_features_match_bit_for_bit() {
        for seed in [11u64, 29, 53] {
            let mut real = MinionsState::with_bid(5);
            real.turn = 1;
            real.spawn_locked = false;
            let mut start = StepState::begin(&real, seed);
            let mut s = start.clone();
            let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for _ in 0..120 {
                if s.is_terminal() {
                    break;
                }
                let mut opts = s.options();
                if opts.is_empty() {
                    break;
                }
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                // Exercise both spawn=0 and unit purchases in Stage::Spawns.
                opts.sort_unstable();
                let pick = opts[(rng as usize) % opts.len()];
                let child = s.child(pick);

                if child.flipped == s.flipped && !child.is_terminal() && child.base.turn == s.base.turn {
                    let (mut pa, mut ps) = (Vec::new(), [0f32; N_SCALARS]);
                    let (mut ca, mut cs) = (Vec::new(), [0f32; N_SCALARS]);
                    node_features_v2(&s, &mut pa, &mut ps);
                    node_features_v2(&child, &mut ca, &mut cs);

                    let (mut add, mut ds) = (Vec::new(), [0f32; N_SCALARS]);
                    assert!(step_delta_parts_v2(&s, &child, &mut add, &mut ds));
                    let mut add_only = Vec::new();
                    assert!(step_added_planes_v2(&s, &child, &mut add_only));
                    assert_eq!(add, add_only);
                    assert_eq!(ds.map(f32::to_bits), cs.map(f32::to_bits));

                    if pa.len() + add.len() <= MAX_ACTIVE {
                        let mut merged = pa;
                        merged.extend_from_slice(&add);
                        merged.sort_unstable();
                        let mut want = ca;
                        want.sort_unstable();
                        assert_eq!(merged, want);
                    }
                } else {
                    // Turn completed: verify decl_features_v2 matches node_features_v2(&decl_state) bit-for-bit!
                    let spec = child.done();
                    let ds = decl_state(&start, spec);
                    let (mut da, mut dsc) = (Vec::new(), [0f32; N_SCALARS]);
                    let (mut na, mut nsc) = (Vec::new(), [0f32; N_SCALARS]);
                    decl_features_v2(&start, spec, &mut da, &mut dsc);
                    node_features_v2(&ds, &mut na, &mut nsc);
                    assert_eq!(da, na);
                    assert_eq!(dsc.map(f32::to_bits), nsc.map(f32::to_bits));
                    start = child.clone();
                }
                s = child;
            }
        }
    }

    /// Verbatim `7518e7e` reference implementation of `lview` encoding for
    /// bit-exact parity tests and before-vs-after CPU microbenchmarks.
    pub(super) fn ref_encode_ver(
        base: &MinionsState,
        d: &Decided,
        v2: bool,
        act: &mut Vec<u16>,
        sc: &mut [f32; N_SCALARS],
    ) {
        act.clear();
        let mut push = |p: usize, c: u8| act.push((p * NUM_CELLS + c as usize) as u16);
        for c in 0..NUM_CELLS as u8 {
            if let Some((side, u)) = base.piece_at(c) {
                push(LV_UNITS + side as usize * 6 + u.index(), c);
            }
            if has(base.graveyards, c) {
                push(LV_GRAVE, c);
            }
            if has(base.water, c) {
                push(LV_WATER, c);
            }
        }
        for e in cells(d.fated) {
            let plane = match d.spec.targets[e as usize] {
                TARGET_STAY => 0,
                TARGET_KILL => 1,
                TARGET_UNSUMMON => 2,
                _ => continue,
            };
            push(LV_FATE + plane, e);
        }
        for f in cells(d.movers) {
            push(LV_DECIDED, f);
            let k = d.spec.moves[f as usize];
            if k == MOVE_EXILE {
                continue;
            }
            let dest = if k == NO_MOVE {
                f
            } else {
                move_dest_opt(f as usize, k).map_or(NO_CELL, |x| x as u8)
            };
            if let (Some((_, u)), true) = (base.piece_at(f), (dest as usize) < NUM_CELLS) {
                push(LV_FINAL + u.index(), dest);
            }
        }
        for c in cells(d.spawns) {
            let code = d.spec.spawns[c as usize];
            if code == 0 {
                if v2 {
                    push(LV_SPAWN_SKIP, c);
                }
                continue;
            }
            let Some(u) = Unit::from_index(code) else {
                continue;
            };
            push(LV_FINAL + u.index(), c);
            push(LV_SPAWNED, c);
        }
        act.truncate(MAX_ACTIVE);
        ref_scalars_ver(base, d, v2, sc);
    }

    pub(super) fn ref_scalars_ver(base: &MinionsState, d: &Decided, v2: bool, sc: &mut [f32; N_SCALARS]) {
        let mut money = base.money;
        let mut reinf = base.reinforcements;
        for e in cells(d.fated) {
            let t = d.spec.targets[e as usize];
            if let Some((side, u)) = base.piece_at(e) {
                if t == TARGET_KILL {
                    money[side as usize] = money[side as usize].saturating_add(base.stats_for(side, u).rebate);
                } else if t == TARGET_UNSUMMON {
                    if let Some(slot) = u.reinforcement_slot() {
                        reinf[side as usize][slot] = reinf[side as usize][slot].saturating_add(1);
                    }
                }
            }
        }
        for f in cells(d.movers) {
            if d.spec.moves[f as usize] == MOVE_EXILE {
                if let Some(slot) = blink_exile_slot(base, f) {
                    reinf[0][slot] = reinf[0][slot].saturating_add(1);
                }
            }
        }
        for c in cells(d.spawns) {
            let code = d.spec.spawns[c as usize];
            let Some(u) = (code != 0).then(|| Unit::from_index(code)).flatten() else {
                continue;
            };
            if let Some(slot) = u.reinforcement_slot() {
                if reinf[0][slot] > 0 {
                    reinf[0][slot] -= 1;
                } else {
                    money[0] = money[0].saturating_sub(base.buyable_stats(u).cost);
                }
            }
        }
        sc.fill(0.0);
        sc[0] = f32::from(money[0]) / 10.0;
        sc[1] = f32::from(money[1]) / 10.0;
        for (side, r) in reinf.iter().enumerate() {
            for (slot, &n) in r[..LEGACY_NUM_BUYABLE].iter().enumerate() {
                sc[2 + side * 5 + slot] = f32::from(n);
            }
        }
        sc[12] = f32::from(base.turns_left().min(MAX_TURNS)) / f32::from(MAX_TURNS);
        write_mp_scalars(base, sc);
        if v2 {
            let mut nw = [i32::from(money[0]), i32::from(money[1])];
            for side in 0..2 {
                for (slot, &n) in reinf[side].iter().enumerate() {
                    nw[side] += i32::from(n) * i32::from(base.buyable_stats(BUYABLE[slot]).cost);
                }
            }
            let mut my_bb: Bb = 0;
            let mut opp_bb: Bb = 0;
            let mut my_necro: Option<u8> = None;
            let mut opp_necro: Option<u8> = None;
            for c in 0..NUM_CELLS as u8 {
                let Some((side, u)) = base.piece_at(c) else {
                    continue;
                };
                if side == 0 {
                    if has(d.movers, c) {
                        let k = d.spec.moves[c as usize];
                        if k == MOVE_EXILE {
                            continue;
                        }
                        nw[0] += i32::from(base.stats_for(0, u).cost);
                        let dest = if k == NO_MOVE {
                            c
                        } else {
                            move_dest_opt(c as usize, k).map_or(NO_CELL, |x| x as u8)
                        };
                        if (dest as usize) < NUM_CELLS {
                            my_bb |= bit(dest);
                            if u == Unit::NECROMANCER {
                                my_necro = Some(dest);
                            }
                        }
                    } else {
                        nw[0] += i32::from(base.stats_for(0, u).cost);
                        my_bb |= bit(c);
                        if u == Unit::NECROMANCER {
                            my_necro = Some(c);
                        }
                    }
                } else {
                    let removed = has(d.fated, c)
                        && matches!(
                            d.spec.targets[c as usize],
                            TARGET_KILL | TARGET_UNSUMMON
                        );
                    if !removed {
                        nw[1] += i32::from(base.stats_for(1, u).cost);
                        opp_bb |= bit(c);
                        if u == Unit::NECROMANCER {
                            opp_necro = Some(c);
                        }
                    }
                }
            }
            for c in cells(d.spawns) {
                let code = d.spec.spawns[c as usize];
                if let Some(u) = (code != 0).then(|| Unit::from_index(code)).flatten() {
                    nw[0] += i32::from(base.stats_for(0, u).cost);
                    my_bb |= bit(c);
                }
            }
            let empty = FULL & !(my_bb | opp_bb | base.water);
            let my_esc = my_necro.map_or(0, |c| (dilate(bit(c)) & empty).count_ones());
            let opp_esc = opp_necro.map_or(0, |c| (dilate(bit(c)) & empty).count_ones());
            let my_gy = (my_bb & base.graveyards).count_ones() as i32;
            let opp_gy = (opp_bb & base.graveyards).count_ones() as i32;
            sc[3] = (nw[0] - nw[1]) as f32 / 20.0;
            sc[6] = my_esc as f32 / 6.0;
            sc[8] = opp_esc as f32 / 6.0;
            sc[11] = (my_gy - opp_gy) as f32 / 4.0;
        }
    }

    fn ref_post_scalars(s: &StepState, v2: bool, sc: &mut [f32; N_SCALARS]) {
        if let (Stage::Spawns, Some(p)) = (s.stage, s.post()) {
            sc[0] = f32::from(p.money[0]) / 10.0;
            sc[1] = f32::from(p.money[1]) / 10.0;
            for (side, r) in p.reinforcements.iter().enumerate() {
                for (slot, &n) in r[..LEGACY_NUM_BUYABLE].iter().enumerate() {
                    if v2 && p.buyable_stats(BUYABLE[slot]).persistent {
                        continue;
                    }
                    sc[2 + side * 5 + slot] = f32::from(n);
                }
            }
            if v2 {
                let my_bb = p.side_bb(0);
                let opp_bb = p.side_bb(1);
                let empty = FULL & !(my_bb | opp_bb | p.water);
                let necro_esc = |side: u8, bb: Bb| -> u32 {
                    for c in cells(bb) {
                        if p.piece_at(c) == Some((side, Unit::NECROMANCER)) {
                            return (dilate(bit(c)) & empty).count_ones();
                        }
                    }
                    0
                };
                let nw_diff = net_worth(p, 0) as i32 - net_worth(p, 1) as i32;
                let gy_diff = (my_bb & p.graveyards).count_ones() as i32
                    - (opp_bb & p.graveyards).count_ones() as i32;
                sc[3] = nw_diff as f32 / 20.0;
                sc[6] = necro_esc(0, my_bb) as f32 / 6.0;
                sc[8] = necro_esc(1, opp_bb) as f32 / 6.0;
                sc[11] = gy_diff as f32 / 4.0;
            }
        }
        if v2 {
            sc[13] = (s.stage == Stage::Moves) as u8 as f32;
            sc[14] = (s.stage == Stage::Spawns) as u8 as f32;
            sc[15] = if s.stage == Stage::Spawns {
                s.spawn_cells.len().saturating_sub(s.idx) as f32 / 10.0
            } else {
                0.0
            };
        }
        write_mp_scalars(&s.base, sc);
    }

    fn ref_node_features_ver(
        s: &StepState,
        v2: bool,
        act: &mut Vec<u16>,
        sc: &mut [f32; N_SCALARS],
    ) {
        ref_encode_ver(&s.base, &decided_of(s), v2, act, sc);
        ref_post_scalars(s, v2, sc);
    }

    fn ref_decl_features_ver(
        start: &StepState,
        spec: &TurnSpec,
        v2: bool,
        act: &mut Vec<u16>,
        sc: &mut [f32; N_SCALARS],
    ) {
        let all = |v: &[u8]| v.iter().fold(0, |b, &c| b | bit(c));
        let mut spawns: Bb = 0;
        for c in 0..NUM_CELLS as u8 {
            if spec.spawns[c as usize] != 0 {
                spawns |= bit(c);
            }
        }
        let d = Decided {
            spec,
            fated: all(&start.enemies),
            movers: all(&start.friends),
            spawns,
        };
        ref_encode_ver(&start.base, &d, v2, act, sc);
    }

    fn ref_push_features(act: &[u16], sc: &[f32; N_SCALARS], out: &mut Vec<u8>) -> u8 {
        for i in 0..MAX_ACTIVE {
            out.extend_from_slice(&act.get(i).copied().unwrap_or(0).to_le_bytes());
        }
        for x in sc {
            out.extend_from_slice(&x.to_le_bytes());
        }
        act.len().min(MAX_ACTIVE) as u8
    }

    fn collect_sample_states() -> (Vec<StepState>, Vec<(StepState, StepState)>, Vec<(StepState, TurnSpec)>) {
        let mut states = Vec::new();
        let mut pairs = Vec::new();
        let mut decls = Vec::new();
        for (si, &seed) in [3u64, 17, 41, 89, 137].iter().enumerate() {
            let mut real = MinionsState::with_bid((si as i16) * 2 - 2);
            real.turn = if si == 0 { 0 } else { 1 };
            real.spawn_locked = real.turn == 0;
            real.money = [6 + si as u16, 4 + si as u16];
            let mut start = StepState::begin(&real, seed);
            let mut s = start.clone();
            let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for _ in 0..140 {
                states.push(s.clone());
                if s.is_terminal() {
                    break;
                }
                let mut opts = s.options();
                if opts.is_empty() {
                    break;
                }
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                opts.sort_unstable();
                let pick = opts[(rng as usize) % opts.len()];
                let child = s.child(pick);
                if child.flipped == s.flipped && !child.is_terminal() && child.base.turn == s.base.turn {
                    pairs.push((s.clone(), child.clone()));
                } else {
                    decls.push((start.clone(), *child.done()));
                    start = child.clone();
                }
                s = child;
            }
        }
        (states, pairs, decls)
    }

    #[test]
    fn bit_exact_parity_v1_and_v2_all_paths() {
        let (mut states, pairs, decls) = collect_sample_states();

        // Synthetic edge case: multi-necromancer board + necro moving onto another mover's origin.
        let mut edge = MinionsState::with_bid(4);
        edge.turn = 2;
        edge.spawn_locked = false;
        edge.money = [u16::MAX - 1, u16::MAX - 1];
        edge.reinforcements = [[u8::MAX - 1; BUYABLE.len()]; 2];
        let n0 = NECRO_START[0];
        let nb0 = NEIGHBORS[n0 as usize]
            .iter()
            .copied()
            .find(|&c| c != NO_CELL && edge.cells[c as usize] != 0)
            .unwrap_or(0);
        put_piece(&mut edge, nb0, 0, Unit::NECROMANCER);
        let mut edge_st = StepState::begin(&edge, 999);
        while edge_st.stage == Stage::Fates {
            let opts = edge_st.options();
            edge_st = edge_st.child(opts[0]);
        }
        if edge_st.stage == Stage::Moves {
            let opts = edge_st.options();
            if !opts.is_empty() {
                edge_st = edge_st.child(opts[opts.len() / 2]);
            }
        }
        states.push(edge_st);

        let (mut want_a, mut want_s) = (Vec::new(), [0f32; N_SCALARS]);
        let (mut got_a, mut got_s) = (Vec::new(), [0f32; N_SCALARS]);
        let (mut pre_a, mut pre_s) = (Vec::new(), [0f32; N_SCALARS]);
        let mut sc_only = [0f32; N_SCALARS];
        let (mut buf_want, mut buf_got) = (Vec::new(), Vec::new());

        for v2 in [false, true] {
            for s in &states {
                ref_node_features_ver(s, v2, &mut want_a, &mut want_s);
                node_features_ver(s, v2, &mut got_a, &mut got_s);
                assert_eq!(got_a, want_a, "node_features act mismatch v2={v2}");
                assert_eq!(
                    got_s.map(f32::to_bits),
                    want_s.map(f32::to_bits),
                    "node_features sc mismatch v2={v2} stage={:?}",
                    s.stage
                );

                let pre = precompute_base(&s.base, v2);
                node_features_with_base(s, &pre, v2, &mut pre_a, &mut pre_s);
                assert_eq!(pre_a, want_a, "node_features_with_base act mismatch v2={v2}");
                assert_eq!(
                    pre_s.map(f32::to_bits),
                    want_s.map(f32::to_bits),
                    "node_features_with_base sc mismatch v2={v2} stage={:?}",
                    s.stage
                );

                node_scalars_ver(s, v2, &mut sc_only);
                assert_eq!(
                    sc_only.map(f32::to_bits),
                    want_s.map(f32::to_bits),
                    "node_scalars_ver mismatch v2={v2} stage={:?}",
                    s.stage
                );

                buf_want.clear();
                buf_got.clear();
                let nw = ref_push_features(&want_a, &want_s, &mut buf_want);
                let ng = push_features(&got_a, &got_s, &mut buf_got);
                assert_eq!(ng, nw);
                assert_eq!(buf_got, buf_want);
            }

            for (p, c) in &pairs {
                ref_node_features_ver(c, v2, &mut want_a, &mut want_s);
                let mut add = Vec::new();
                let mut ds = [0f32; N_SCALARS];
                assert!(step_delta_parts_ver(p, c, v2, &mut add, &mut ds));
                assert_eq!(
                    ds.map(f32::to_bits),
                    want_s.map(f32::to_bits),
                    "step_delta_parts_ver sc mismatch v2={v2} stage={:?}",
                    c.stage
                );
            }

            for (start, spec) in &decls {
                ref_decl_features_ver(start, spec, v2, &mut want_a, &mut want_s);
                decl_features_ver(start, spec, v2, &mut got_a, &mut got_s);
                assert_eq!(got_a, want_a, "decl_features act mismatch v2={v2}");
                assert_eq!(
                    got_s.map(f32::to_bits),
                    want_s.map(f32::to_bits),
                    "decl_features sc mismatch v2={v2}"
                );
                let ds = decl_state(start, spec);
                node_features_ver(&ds, v2, &mut pre_a, &mut pre_s);
                assert_eq!(pre_a, want_a, "decl_state act mismatch v2={v2}");
                assert_eq!(
                    pre_s.map(f32::to_bits),
                    want_s.map(f32::to_bits),
                    "decl_state sc mismatch v2={v2}"
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn lview_cpu_microbench() {
        let (states, _, decls) = collect_sample_states();
        let spawn_states: Vec<&StepState> = states
            .iter()
            .filter(|s| s.stage == Stage::Spawns && s.post().is_some())
            .collect();
        assert!(!states.is_empty() && !spawn_states.is_empty() && !decls.is_empty());

        let rounds = 400usize;
        let mut act = Vec::with_capacity(MAX_ACTIVE);
        let mut sc = [0f32; N_SCALARS];
        let mut sink = 0u64;

        for v2 in [false, true] {
            let t0 = Instant::now();
            for _ in 0..rounds {
                for s in &states {
                    ref_node_features_ver(s, v2, &mut act, &mut sc);
                    sink = sink.wrapping_add(act.len() as u64 + sc[3].to_bits() as u64);
                }
            }
            let d_ref = t0.elapsed();

            let t1 = Instant::now();
            for _ in 0..rounds {
                for s in &states {
                    node_features_ver(s, v2, &mut act, &mut sc);
                    sink = sink.wrapping_add(act.len() as u64 + sc[3].to_bits() as u64);
                }
            }
            let d_opt = t1.elapsed();

            let precomps: Vec<BasePrecomp> =
                states.iter().map(|s| precompute_base(&s.base, v2)).collect();
            let t2 = Instant::now();
            for _ in 0..rounds {
                for (s, pre) in states.iter().zip(&precomps) {
                    node_features_with_base(s, pre, v2, &mut act, &mut sc);
                    sink = sink.wrapping_add(act.len() as u64 + sc[3].to_bits() as u64);
                }
            }
            let d_pre = t2.elapsed();

            let n = (rounds * states.len()) as f64;
            let ns_ref = d_ref.as_nanos() as f64 / n;
            let ns_opt = d_opt.as_nanos() as f64 / n;
            let ns_pre = d_pre.as_nanos() as f64 / n;
            eprintln!(
                "lview v2={v2} all ({} states): ref {ns_ref:.1} ns -> opt {ns_opt:.1} ns ({:.2}x) | shared-base {ns_pre:.1} ns ({:.2}x)",
                states.len(),
                ns_ref / ns_opt,
                ns_ref / ns_pre,
            );
        }

        // Stage::Spawns v2 specifically (39% of live tier-2 nodes).
        let sp_rounds = 1200usize;
        let t0 = Instant::now();
        for _ in 0..sp_rounds {
            for s in &spawn_states {
                ref_node_features_ver(s, true, &mut act, &mut sc);
                sink = sink.wrapping_add(act.len() as u64 + sc[3].to_bits() as u64);
            }
        }
        let d_sp_ref = t0.elapsed();
        let t1 = Instant::now();
        for _ in 0..sp_rounds {
            for s in &spawn_states {
                node_features_ver(s, true, &mut act, &mut sc);
                sink = sink.wrapping_add(act.len() as u64 + sc[3].to_bits() as u64);
            }
        }
        let d_sp_opt = t1.elapsed();
        let n_sp = (sp_rounds * spawn_states.len()) as f64;
        eprintln!(
            "lview v2 Stage::Spawns ({} states): ref {:.1} ns -> opt {:.1} ns ({:.2}x)",
            spawn_states.len(),
            d_sp_ref.as_nanos() as f64 / n_sp,
            d_sp_opt.as_nanos() as f64 / n_sp,
            d_sp_ref.as_secs_f64() / d_sp_opt.as_secs_f64(),
        );

        // decl_features_v2
        let d_rounds = 4000usize;
        let t0 = Instant::now();
        for _ in 0..d_rounds {
            for (st, spec) in &decls {
                ref_decl_features_ver(st, spec, true, &mut act, &mut sc);
                sink = sink.wrapping_add(act.len() as u64 + sc[3].to_bits() as u64);
            }
        }
        let d_df_ref = t0.elapsed();
        let t1 = Instant::now();
        for _ in 0..d_rounds {
            for (st, spec) in &decls {
                decl_features_ver(st, spec, true, &mut act, &mut sc);
                sink = sink.wrapping_add(act.len() as u64 + sc[3].to_bits() as u64);
            }
        }
        let d_df_opt = t1.elapsed();
        let n_df = (d_rounds * decls.len()) as f64;
        eprintln!(
            "lview decl_features_v2 ({} decls): ref {:.1} ns -> opt {:.1} ns ({:.2}x)",
            decls.len(),
            d_df_ref.as_nanos() as f64 / n_df,
            d_df_opt.as_nanos() as f64 / n_df,
            d_df_ref.as_secs_f64() / d_df_opt.as_secs_f64(),
        );
        black_box(sink);
    }

    #[test]
    fn random_map_lview_and_steps_view_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(314159);
        for trial in 0..4u64 {
            let mut gy = DEFAULT_GRAVEYARD_BB;
            while gy == DEFAULT_GRAVEYARD_BB {
                gy = generate_random_map(&mut rng, false).0;
            }
            let mut real = MinionsState::with_map_and_bid(6, gy, 0);
            real.turn = 1;
            real.spawn_locked = false;
            real.side = 0;
            real.money = [7, 4];
            // Occupy 2 graveyards for side 0 and 1 for side 1 on the RANDOM map.
            let g_cells: Vec<u8> = cells(gy).collect();
            put_piece(&mut real, g_cells[0], 0, Unit::WARG);
            put_piece(&mut real, g_cells[1], 0, Unit::SERPENT);
            put_piece(&mut real, g_cells[2], 1, Unit::WARG);
            real.prime_nw_hist();

            let mut s = StepState::begin(&real, 100 + trial);
            let pre = precompute_base(&s.base, true);

            // Turn start: Steps View::features plane 12 must match lview plane 12 and random `gy`.
            let (mut va, mut vs) = (Vec::new(), [0f32; N_SCALARS]);
            s.view().features(&mut va, &mut vs);
            let view_gys: Bb = va
                .iter()
                .filter_map(|&idx| {
                    let p = idx as usize / NUM_CELLS;
                    let c = (idx as usize % NUM_CELLS) as u8;
                    (p == LV_GRAVE).then_some(bit(c))
                })
                .fold(0, |a, b| a | b);
            assert_eq!(view_gys, s.base.graveyards);
            assert_ne!(view_gys, DEFAULT_GRAVEYARD_BB);

            let want_sc11 = (real.graveyards_held(0) as i32 - real.graveyards_held(1) as i32) as f32 / 4.0;
            let (mut a2, mut sc2) = (Vec::new(), [0f32; N_SCALARS]);
            node_features_v2(&s, &mut a2, &mut sc2);
            assert!((sc2[11] - want_sc11).abs() < 1e-6);

            // Walk through Fates -> Moves -> Spawns checking bit-exact parity vs ref oracles.
            let mut step_rng = 0x9E37_79B9_7F4A_7C15u64 ^ trial;
            let start = s.clone();
            for _ in 0..80 {
                if s.is_terminal() || s.base.turn != start.base.turn {
                    break;
                }
                let (mut ga, mut gs) = (Vec::new(), [0f32; N_SCALARS]);
                let (mut pa, mut ps) = (Vec::new(), [0f32; N_SCALARS]);
                let (mut ra, mut rs) = (Vec::new(), [0f32; N_SCALARS]);
                node_features_v2(&s, &mut ga, &mut gs);
                node_features_with_base(&s, &pre, true, &mut pa, &mut ps);
                ref_node_features_ver(&s, true, &mut ra, &mut rs);
                assert_eq!(ga, ra, "trial {trial}: node_features_v2 planes mismatch");
                assert_eq!(
                    gs.map(f32::to_bits),
                    rs.map(f32::to_bits),
                    "trial {trial}: node_features_v2 scalars mismatch"
                );
                assert_eq!(pa, ra, "trial {trial}: precompute_base planes mismatch");
                assert_eq!(
                    ps.map(f32::to_bits),
                    rs.map(f32::to_bits),
                    "trial {trial}: precompute_base scalars mismatch"
                );

                // Also verify V1 parity on random map.
                let (mut g1a, mut g1s) = (Vec::new(), [0f32; N_SCALARS]);
                let (w1a, w1s) = v1_ref(&s);
                node_features(&s, &mut g1a, &mut g1s);
                assert_eq!(g1a, w1a);
                assert_eq!(g1s.map(f32::to_bits), w1s.map(f32::to_bits));

                let mut opts = s.options();
                if opts.is_empty() {
                    break;
                }
                opts.sort_unstable();
                step_rng ^= step_rng << 13;
                step_rng ^= step_rng >> 7;
                step_rng ^= step_rng << 17;
                let pick = opts[(step_rng as usize) % opts.len()];
                s = s.child(pick);
            }
        }
    }

    #[test]
    fn water_plane_25_and_necro_escape_scalars_parity() {
        let mut real = MinionsState::with_bid(6);
        real.cells.fill(0);
        real.pstate.fill(0);
        real.turn = 1;
        real.spawn_locked = false;
        real.side = 0;
        real.money = [6, 4];
        let my_necro = NECRO_START[0];
        let opp_necro = NECRO_START[1];
        put_piece(&mut real, my_necro, 0, Unit::NECROMANCER);
        put_piece(&mut real, opp_necro, 1, Unit::NECROMANCER);

        let my_nbs: Vec<u8> = NEIGHBORS[my_necro as usize]
            .iter()
            .copied()
            .filter(|&c| c != NO_CELL)
            .collect();
        let opp_nbs: Vec<u8> = NEIGHBORS[opp_necro as usize]
            .iter()
            .copied()
            .filter(|&c| c != NO_CELL)
            .collect();
        // Place 2 water tiles adjacent to our Necro and 3 water tiles adjacent to opp Necro,
        // plus a friendly Skeleton standing on one of the water tiles!
        let mut water = bit(my_nbs[0]) | bit(my_nbs[1]) | bit(opp_nbs[0]) | bit(opp_nbs[1]) | bit(opp_nbs[2]);
        real.graveyards &= !water;
        real.water = water;
        put_piece(&mut real, my_nbs[0], 0, Unit::SKELETON);
        real.prime_nw_hist();

        let expected_my_esc = (my_nbs.len() - 2) as f32 / 6.0;
        let expected_opp_esc = (opp_nbs.len() - 3) as f32 / 6.0;

        let s0 = StepState::begin(&real, 13);
        let pre = precompute_base(&s0.base, true);
        let (mut ga, mut gs) = (Vec::new(), [0f32; N_SCALARS]);
        let (mut pa, mut ps) = (Vec::new(), [0f32; N_SCALARS]);
        let (mut ra, mut rs) = (Vec::new(), [0f32; N_SCALARS]);
        node_features_v2(&s0, &mut ga, &mut gs);
        node_features_with_base(&s0, &pre, true, &mut pa, &mut ps);
        ref_node_features_ver(&s0, true, &mut ra, &mut rs);
        assert_eq!(ga, ra);
        assert_eq!(pa, ra);
        assert_eq!(gs.map(f32::to_bits), rs.map(f32::to_bits));
        assert_eq!(ps.map(f32::to_bits), rs.map(f32::to_bits));
        assert!((gs[6] - expected_my_esc).abs() < 1e-6, "my necro escape must exclude water");
        assert!((gs[8] - expected_opp_esc).abs() < 1e-6, "opp necro escape must exclude water");

        // Verify LV_WATER = 25 indices match exact water bitboard.
        let water_from_act: Bb = ga
            .iter()
            .filter_map(|&f| {
                let p = f as usize / NUM_CELLS;
                let c = (f as usize % NUM_CELLS) as u8;
                (p == LV_WATER).then_some(bit(c))
            })
            .fold(0, |a, b| a | b);
        assert_eq!(water_from_act, water);

        // Advance into Stage::Spawns and verify post_only_scalars also excludes water from sc[6]/sc[8]!
        let mut s = s0.clone();
        while s.stage != Stage::Spawns {
            let opts = s.options();
            s = s.child(opts[0]);
        }
        node_features_v2(&s, &mut ga, &mut gs);
        node_features_with_base(&s, &pre, true, &mut pa, &mut ps);
        ref_node_features_ver(&s, true, &mut ra, &mut rs);
        assert_eq!(ga, ra);
        assert_eq!(pa, ra);
        assert_eq!(gs.map(f32::to_bits), rs.map(f32::to_bits));
        assert_eq!(ps.map(f32::to_bits), rs.map(f32::to_bits));
        assert!((gs[6] - expected_my_esc).abs() < 1e-6, "Stage::Spawns sc[6] must exclude water");
        assert!((gs[8] - expected_opp_esc).abs() < 1e-6, "Stage::Spawns sc[8] must exclude water");

        // Verify zero water-plane indices when water == 0, and MAX_ACTIVE headroom on random water maps.
        let mut rng = ChaCha8Rng::seed_from_u64(0x2026_1203);
        let mut no_w = real.clone();
        no_w.water = 0;
        let s_now = StepState::begin(&no_w, 3);
        node_features_v2(&s_now, &mut ga, &mut gs);
        assert!(ga.iter().all(|&f| (f as usize) / NUM_CELLS != LV_WATER));

        for trial in 0..8u64 {
            let (gy, w) = generate_random_map(&mut rng, true);
            water = w;
            assert_ne!(water, 0);
            let mut st_map = MinionsState::with_map_and_bid(6, gy, water);
            st_map.turn = 1;
            st_map.spawn_locked = false;
            let mut st = StepState::begin(&st_map, 100 + trial);
            let pre_m = precompute_base(&st.base, true);
            for _ in 0..40 {
                if st.is_terminal() || st.base.turn != 1 {
                    break;
                }
                node_features_v2(&st, &mut ga, &mut gs);
                node_features_with_base(&st, &pre_m, true, &mut pa, &mut ps);
                ref_node_features_ver(&st, true, &mut ra, &mut rs);
                assert!(ga.len() <= MAX_ACTIVE);
                assert_eq!(ga, ra);
                assert_eq!(pa, ra);
                assert_eq!(gs.map(f32::to_bits), rs.map(f32::to_bits));
                assert_eq!(ps.map(f32::to_bits), rs.map(f32::to_bits));
                let opts = st.options();
                if opts.is_empty() {
                    break;
                }
                st = st.child(opts[0]);
            }
        }
    }

    #[test]
    fn mp_scalars_match_across_view_lview_and_post_only_scalars() {
        let cases: &[(u8, [u8; 2], bool)] = &[
            (1, [0, 0], true),
            (1, [0, 0], false),
            (2, [0, 0], true),
            (2, [0, 1], false),
            (2, [1, 0], true),
            (3, [1, 2], false),
            (3, [2, 0], true),
        ];
        for &(ptw, scores, spawn_locked) in cases {
            let mut ms = MinionsState::with_bid(6).with_points_to_win(ptw);
            ms.turn = if spawn_locked { 0 } else { 2 };
            ms.spawn_locked = spawn_locked;
            ms.scores = scores;
            let st0 = StepState::begin(&ms, 77);

            let me = ptw.saturating_sub(scores[0]);
            let opp = ptw.saturating_sub(scores[1]);
            let want_mp: [f32; 6] = [
                u8::from(spawn_locked) as f32,
                f32::from(me) / 3.0,
                f32::from(opp) / 3.0,
                (f32::from(opp) - f32::from(me)) / 3.0,
                u8::from(me > 1) as f32,
                u8::from(opp > 1) as f32,
            ];

            let bits6 = |sc: &[f32; N_SCALARS]| -> [u32; 6] {
                [
                    sc[16].to_bits(),
                    sc[17].to_bits(),
                    sc[18].to_bits(),
                    sc[19].to_bits(),
                    sc[20].to_bits(),
                    sc[21].to_bits(),
                ]
            };

            // 1. Direct write_mp_scalars helper
            let mut sc_direct = [999.0f32; N_SCALARS];
            write_mp_scalars(&st0.base, &mut sc_direct);
            assert_eq!(bits6(&sc_direct), want_mp.map(f32::to_bits));

            // 2. View::features, node_features (V1), node_features_v2, node_features_with_base, node_scalars_v2
            let mut act = Vec::new();
            let mut sc_view = [999.0f32; N_SCALARS];
            st0.view().features(&mut act, &mut sc_view);
            assert_eq!(bits6(&sc_view), want_mp.map(f32::to_bits));

            let mut sc_v1 = [999.0f32; N_SCALARS];
            node_features(&st0, &mut act, &mut sc_v1);
            assert_eq!(bits6(&sc_v1), want_mp.map(f32::to_bits));

            let mut sc_v2 = [999.0f32; N_SCALARS];
            node_features_v2(&st0, &mut act, &mut sc_v2);
            assert_eq!(bits6(&sc_v2), want_mp.map(f32::to_bits));

            let pre = precompute_base(&st0.base, true);
            let mut sc_pre = [999.0f32; N_SCALARS];
            node_features_with_base(&st0, &pre, true, &mut act, &mut sc_pre);
            assert_eq!(bits6(&sc_pre), want_mp.map(f32::to_bits));

            // 3. Advance to Stage::Spawns (when not spawn_locked) and verify post_only_scalars
            //    overwrites pre-filled poison scratch in sc[16..22] and matches View::features + ref.
            if !spawn_locked {
                let mut sp = st0.clone();
                while sp.stage != Stage::Spawns {
                    let opts = sp.options();
                    sp = sp.child(opts[0]);
                }
                assert!(sp.post().is_some());

                let mut sc_sp_v1 = [999.0f32; N_SCALARS];
                let mut sc_sp_v2 = [999.0f32; N_SCALARS];
                let mut sc_sp_pre = [999.0f32; N_SCALARS];
                let mut sc_sp_only = [999.0f32; N_SCALARS];
                let mut sc_sp_view = [999.0f32; N_SCALARS];
                let mut sc_sp_ref = [999.0f32; N_SCALARS];

                node_features(&sp, &mut act, &mut sc_sp_v1);
                node_features_v2(&sp, &mut act, &mut sc_sp_v2);
                node_features_with_base(&sp, &pre, true, &mut act, &mut sc_sp_pre);
                node_scalars_v2(&sp, &mut sc_sp_only);
                sp.view().features(&mut act, &mut sc_sp_view);
                ref_node_features_ver(&sp, true, &mut act, &mut sc_sp_ref);

                for (name, got) in [
                    ("sp_v1", sc_sp_v1),
                    ("sp_v2", sc_sp_v2),
                    ("sp_pre", sc_sp_pre),
                    ("sp_only", sc_sp_only),
                    ("sp_view", sc_sp_view),
                    ("sp_ref", sc_sp_ref),
                ] {
                    assert_eq!(
                        bits6(&got),
                        want_mp.map(f32::to_bits),
                        "{name} mismatch for ptw={ptw} scores={scores:?}"
                    );
                }
                assert_eq!(sc_sp_v2.map(f32::to_bits), sc_sp_ref.map(f32::to_bits));
                assert_eq!(sc_sp_pre.map(f32::to_bits), sc_sp_ref.map(f32::to_bits));
                assert_eq!(sc_sp_only.map(f32::to_bits), sc_sp_ref.map(f32::to_bits));
            }
        }
    }

    #[test]
    fn arb_net_slot_for_layouts() {
        for lv in [NET_SLOTS_V46, NET_SLOTS, NET_SLOTS_ARB_K67, NET_SLOTS_ARB_K73] {
            for f in 0..FATE_SLOTS as u8 {
                assert_eq!(net_slot_for(lv, Stage::Fates, f), f);
            }
            for m in 0..MOVE_SLOTS as u8 {
                assert_eq!(net_slot_for(lv, Stage::Moves, m), MOVE_OFF as u8 + m);
            }
            for sp in 0..SPAWN_SLOTS as u8 {
                assert_eq!(net_slot_for(lv, Stage::Spawns, sp), SPAWN_OFF as u8 + sp);
            }
        }
        assert_eq!(net_slot_for(NET_SLOTS, Stage::Moves, MOVE_EXILE), EXILE_SLOT as u8);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K67, Stage::Moves, MOVE_EXILE), EXILE_SLOT_ARB as u8);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K73, Stage::Moves, MOVE_EXILE), EXILE_SLOT_ARB as u8);
        for k in 0..N_ADV_NECROS as u8 {
            assert_eq!(
                net_slot_for(NET_SLOTS_ARB_K73, Stage::PickNecro, k),
                (PICK_NECRO_OFF + k as usize) as u8
            );
        }
        // High-slot spawns: ch = 2..=25 -> slot 42..=65.
        for s in 0..MAX_ROSTER_SLOTS as u8 {
            assert_eq!(
                net_slot_for(NET_SLOTS_ARB, Stage::Spawns, 2 + s),
                (SPAWN_OFF + 2 + s as usize) as u8
            );
        }
        assert_eq!(NET_SLOTS_V46, 46);
        assert_eq!(NET_SLOTS, 47);
        assert_eq!(NET_SLOTS_ARB_K67, 67);
        assert_eq!(NET_SLOTS_ARB_K73, 73);
        assert_eq!(NET_SLOTS_ARB_K98, 98);
        assert_eq!(NET_SLOTS_ARB_K104, 104);
        assert_eq!(NET_SLOTS_ARB, 104);
        assert_eq!(EXILE_SLOT_ARB, 66);
    }

    #[test]
    fn arb_turn_and_node_inputs_parity_and_high_slots() {
        // 1. Canonical-classic parity against lview_v2 scalars + exile + flags + decl_inputs.
        let mut s = MinionsState::with_bid(3).with_points_to_win(3);
        s.scores = [1, 2];
        s.spawn_locked = true;
        s.turn = 8;
        s.money = [7, 5];
        s.reinforcements[0][0] = 2; // Zombie
        s.reinforcements[1][0] = 1;
        s.reinforcements[0][1] = 3; // Skeleton (slot 0)
        s.reinforcements[1][4] = 2; // Ghost (slot 3)
        s.water = bit(idx(2, 2)) | bit(idx(3, 3));
        s.cells.fill(0);
        let c_n0 = idx(0, 0);
        let c_k0 = idx(1, 0);
        let c_e0 = idx(2, 0);
        let c_n1 = idx((N - 1) as u8, (N - 1) as u8);
        put_piece(&mut s, c_n0, 0, Unit::NECROMANCER);
        put_piece(&mut s, c_k0, 0, Unit::SKELETON);
        put_piece(&mut s, c_e0, 1, Unit::ZOMBIE);
        put_piece(&mut s, c_n1, 1, Unit::NECROMANCER);

        let root = StepState::begin(&s, 42);
        let pre = precompute_arb_base(&root.base);
        let turn = arb_turn_inputs(&root.base);
        assert_eq!(turn, pre.turn);
        assert_eq!(turn.rboard[c_n0 as usize], 1);
        assert_eq!(turn.rboard[c_k0 as usize], 3);
        assert_eq!(turn.rboard[c_e0 as usize], NUM_UNITS as u8 + 2);
        assert_eq!(turn.rterr[idx(2, 2) as usize] & 2, 2);
        assert_eq!(turn.rreinf[0], [3, 0]);
        assert_eq!(turn.rreinf[3], [0, 2]);
        assert_eq!(turn.rscal[9], 0.0);
        assert_eq!(turn.rscal[10], 0.0);
        assert_eq!(turn.rscal[11], 0.0);
        assert_eq!(turn.rscal[12], 1.0); // spawn_locked
        assert!((turn.rscal[13] - 2.0 / 3.0).abs() < 1e-6); // pts_left_me = 2
        assert!((turn.rscal[14] - 1.0 / 3.0).abs() < 1e-6); // pts_left_opp = 1
        assert!((turn.rscal[15] - (-1.0 / 3.0)).abs() < 1e-6);
        assert_eq!(turn.rscal[16], 1.0);
        assert_eq!(turn.rscal[17], 0.0);
        assert_eq!(turn.rscal[18], 1.0);
        assert_eq!(turn.rscal[19], 1.0);
        assert_eq!(turn.rscal[20], 0.0);
        assert_eq!(turn.rscal[21], 0.0);

        // Step through Fates -> Moves -> exile -> Spawns -> Terminal and check scalar parity.
        let mut st = root.clone();
        // Exact `LEGACY_TO_ARB_SCALAR_IDX` from #1239 (`minions_lattice_learner.py:248`).
        let legacy_to_arb: [usize; N_GLOBAL_SCALARS_S18] = [
            0, 1, 2, 7, 12, 3, 6, 8, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
        ];
        for _ in 0..8 {
            let ni = arb_node_inputs(&st);
            let ni_pre = arb_node_inputs_with_base(&st, &pre);
            assert_eq!(ni.nfinal, ni_pre.nfinal);
            assert_eq!(ni.nflags, ni_pre.nflags);
            assert_eq!(ni.nreinf, ni_pre.nreinf);
            assert_eq!(ni.nscal.map(f32::to_bits), ni_pre.nscal.map(f32::to_bits));

            let mut act = Vec::new();
            let mut sc_v2 = [0.0f32; N_SCALARS];
            node_features_ver(&st, true, &mut act, &mut sc_v2);
            for (ai, &li) in legacy_to_arb.iter().enumerate() {
                assert!(
                    (sc_v2[li] - ni.nscal[ai]).abs() < 1e-6,
                    "stage {:?} scalar mismatch legacy[{li}]={} vs arb[{ai}]={}",
                    st.stage,
                    sc_v2[li],
                    ni.nscal[ai]
                );
            }
            let ch = st.children();
            let pick = if st.stage == Stage::Moves && ch.contains(&MOVE_EXILE) {
                MOVE_EXILE
            } else {
                ch[0]
            };
            let next = st.child(pick);
            if next.stage == Stage::Terminal || next.base.turn != root.base.turn {
                break;
            }
            st = next;
        }
        let decl_ni = arb_decl_inputs(&root, &st.spec);
        let term_ni = arb_node_inputs(&decl_state(&root, &st.spec));
        let term_pre = arb_node_inputs_with_base(&decl_state(&root, &st.spec), &pre);
        assert_eq!(decl_ni, term_ni);
        assert_eq!(decl_ni, term_pre);

        // 2. High-slot custom roster (slots 15 and 23) + asymmetric availability.
        let mut defs = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        defs[15] = UnitDef::new(5, 3, 2, 3, 2, 1, false, false, false, false);
        defs[23] = UnitDef::new(8, 4, 4, 5, 1, 2, false, false, false, false);
        let roster = UnitTable::intern(&defs);
        let avail_me = (1u32 << (2 + 15)) | (1u32 << (2 + 23));
        let avail_opp = 1u32 << (2 + 23);
        let mut hs = MinionsState::with_bid(0).with_roster(roster, [avail_me, avail_opp]);
        hs.cells.fill(0);
        let u15 = Unit::slot(15);
        let u23 = Unit::slot(23);
        put_piece(&mut hs, idx(0, 0), 0, Unit::NECROMANCER);
        put_piece(&mut hs, idx(1, 0), 0, u15);
        put_piece(&mut hs, idx(2, 0), 0, u23);
        put_piece(&mut hs, idx(3, 0), 1, u23);
        put_piece(&mut hs, idx((N - 1) as u8, (N - 1) as u8), 1, Unit::NECROMANCER);
        hs.reinforcements[0][1 + 15] = 2;
        hs.reinforcements[1][1 + 23] = 4;

        let ti = arb_turn_inputs(&hs);
        assert_eq!(ti.rboard[idx(1, 0) as usize], 1 + u15.0);
        assert_eq!(ti.rboard[idx(2, 0) as usize], 1 + u23.0);
        assert_eq!(ti.rboard[idx(3, 0) as usize], NUM_UNITS as u8 + 1 + u23.0);
        assert_eq!(ti.rreinf[15], [2, 0]);
        assert_eq!(ti.rreinf[23], [0, 4]);

        let tbl = roster_tbl_of(roster);
        assert_eq!(tbl[15], defs[15].to_stat_vec());
        assert_eq!(tbl[23], defs[23].to_stat_vec());
        assert_eq!(tbl[0], [0.0f32; D_UNIT]);

        let rstat = roster_static_of(roster, avail_me, avail_opp);
        assert_eq!(&rstat[15][..D_UNIT], &defs[15].to_stat_vec());
        assert_eq!(rstat[15][D_UNIT], 1.0);
        assert_eq!(rstat[15][D_UNIT + 1], 0.0);
        assert_eq!(rstat[23][D_UNIT], 1.0);
        assert_eq!(rstat[23][D_UNIT + 1], 1.0);
        assert_eq!(rstat[0][D_UNIT], 0.0);
        assert_eq!(rstat[0][D_UNIT + 1], 0.0);
    }

    #[test]
    fn arb_d_unit_15_constants_and_keyword_stat_vecs() {
        // Exact M8 parity with `python/minions_lattice_learner.py` (`1028533`).
        assert_eq!(D_UNIT, 15);
        assert_eq!(ROSTER_STATIC_DIM, 17);
        assert_eq!(ARB_BOARD_PLANES, 32);
        assert_eq!(T2_ARB_PLANES, 53);
        assert_eq!(LV_FATE_ARB, 32);
        assert_eq!(LV_DECIDED_ARB, 35);
        assert_eq!(LV_FINAL_ARB, 36);
        assert_eq!(LV_SPAWNED_ARB, 51);
        assert_eq!(LV_SPAWN_SKIP_ARB, 52);

        // Legacy units keep stat[0..13] identical and stat[13..15] == [0.0, 0.0].
        for def in [
            DEF_NECROMANCER,
            DEF_ZOMBIE,
            CLASSIC_SKELETON,
            CLASSIC_SERPENT,
            CLASSIC_WARG,
            CLASSIC_GHOST,
        ] {
            let sv = def.to_stat_vec();
            assert_eq!(sv[13], 0.0);
            assert_eq!(sv[14], 0.0);
        }
        assert_eq!(UnitDef::EMPTY.to_stat_vec(), [0.0f32; D_UNIT]);

        let mut defs = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        defs[0] = CAT_WIGHT; // flurry, lumb
        defs[1] = CAT_SORCERER; // **, flurry, blink, pers
        defs[2] = CAT_HORROR; // flurry, blink
        defs[3] = CAT_HAUNT; // blink, lumb
        defs[4] = CAT_VOID; // *, blink
        defs[5] = CAT_CERBERUS; // flurry, pers
        let roster = UnitTable::intern(&defs);
        let avail_me = (1u32 << 2) | (1u32 << 3) | (1u32 << 6);
        let avail_opp = (1u32 << 3) | (1u32 << 4);
        let tbl = roster_tbl_of(roster);
        let rstat = roster_static_of(roster, avail_me, avail_opp);

        // Wight: dmg=5 -> 0.5, unsummon=0.0, flurry=1.0, blink=0.0.
        assert!((tbl[0][2] - 0.5).abs() < 1e-6);
        assert_eq!(tbl[0][3], 0.0);
        assert_eq!(tbl[0][13], 1.0);
        assert_eq!(tbl[0][14], 0.0);

        // Sorcerer: ** -> atk=0.0, unsummon=2.0, pers=1.0, flurry=1.0, blink=1.0.
        assert_eq!(tbl[1][2], 0.0);
        assert_eq!(tbl[1][3], 2.0);
        assert_eq!(tbl[1][11], 1.0);
        assert_eq!(tbl[1][13], 1.0);
        assert_eq!(tbl[1][14], 1.0);

        // Horror: dmg=10 -> 1.0, flurry=1.0, blink=1.0.
        assert!((tbl[2][2] - 1.0).abs() < 1e-6);
        assert_eq!(tbl[2][3], 0.0);
        assert_eq!(tbl[2][13], 1.0);
        assert_eq!(tbl[2][14], 1.0);

        // Haunt: flurry=0.0, blink=1.0.
        assert_eq!(tbl[3][13], 0.0);
        assert_eq!(tbl[3][14], 1.0);

        // Void: * -> atk=0.0, unsummon=1.0, flurry=0.0, blink=1.0.
        assert_eq!(tbl[4][2], 0.0);
        assert_eq!(tbl[4][3], 1.0);
        assert_eq!(tbl[4][13], 0.0);
        assert_eq!(tbl[4][14], 1.0);

        // Cerberus: flurry=1.0, blink=0.0, pers=1.0.
        assert_eq!(tbl[5][11], 1.0);
        assert_eq!(tbl[5][13], 1.0);
        assert_eq!(tbl[5][14], 0.0);

        // can_buy_me / can_buy_opp sit at indices 15 and 16 (and 0 on empty slots).
        assert_eq!(rstat[0][15], 1.0);
        assert_eq!(rstat[0][16], 0.0);
        assert_eq!(rstat[1][15], 1.0);
        assert_eq!(rstat[1][16], 1.0);
        assert_eq!(rstat[2][15], 0.0);
        assert_eq!(rstat[2][16], 1.0);
        assert_eq!(rstat[4][15], 1.0);
        assert_eq!(rstat[4][16], 0.0);
        assert_eq!(rstat[6], [0.0f32; ROSTER_STATIC_DIM]);
    }

    #[test]
    fn blink_exile_and_same_turn_respawn_parity() {
        // Roster: slot 0 = Sorcerer (cost 5, blink + flurry + pers + **),
        //         slot 1 = Haunt (cost 5, blink + lumb),
        //         slot 2 = Skeleton (cost 4, non-blink).
        let mut defs = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        defs[0] = CAT_SORCERER;
        defs[1] = CAT_HAUNT;
        defs[2] = CLASSIC_SKELETON;
        let roster = UnitTable::intern(&defs);
        let avail = (1u32 << 1) | (1u32 << 2) | (1u32 << 3) | (1u32 << 4);
        let u_sorc = Unit::slot(0);
        let u_haunt = Unit::slot(1);
        let u_skel = Unit::slot(2);

        let mut base = MinionsState::with_bid(0).with_roster(roster, [avail, avail]);
        base.cells.fill(0);
        base.pstate.fill(0);
        base.turn = 4;
        base.side = 0;
        base.phase = PHASE_ATTACK;
        base.spawn_locked = false;
        // Money = 2 (< Sorcerer cost 5!), reinf = 0: same-turn respawn MUST use blinked reinforcement!
        base.money = [2, 6];
        base.reinforcements = [[0; NUM_BUYABLE]; 2];
        base.graveyards = bit(idx(1, 0));
        base.water = 0;

        let c_n0 = idx(0, 0);
        let c_sorc = idx(1, 0);
        let c_haunt_exh = idx(0, 1);
        let c_skel = idx(2, 0);
        let c_enemy_z = idx(3, 0); // adjacent to Skeleton (atk 5 vs def 1) -> TARGET_KILL
        let c_respawn = idx(1, 1); // adjacent to c_n0 (Necromancer spawner)
        let c_n1 = idx((N - 1) as u8, (N - 1) as u8);
        put_piece(&mut base, c_n0, 0, Unit::NECROMANCER);
        put_piece(&mut base, c_sorc, 0, u_sorc);
        put_piece(&mut base, c_haunt_exh, 0, u_haunt);
        put_piece(&mut base, c_skel, 0, u_skel);
        put_piece(&mut base, c_enemy_z, 1, Unit::ZOMBIE);
        put_piece(&mut base, c_n1, 1, Unit::NECROMANCER);
        // Mark the Haunt EXHAUSTED so exiling it must NOT grant a reinforcement.
        base.pstate[c_haunt_exh as usize] = EXHAUSTED;
        base.prime_nw_hist();

        let pre_arb = precompute_arb_base(&base);
        let pre_v2 = precompute_base(&base, true);
        let nw_start_diff = (net_worth(&base, 0) as i32 - net_worth(&base, 1) as i32) as f32 / 20.0;

        // Build a complete declaration:
        // - Enemy Zombie (cost 2, rebate 0) -> TARGET_KILL (opp NW -= 2)
        // - Sorcerer (non-exhausted blink) -> MOVE_EXILE -> reinf[0][slot 0] += 1, NW invariant!
        // - Haunt (EXHAUSTED blink) -> MOVE_EXILE -> reinf unchanged, NW -= 5!
        // - Skeleton (non-blink) -> kills enemy Zombie then MOVE_EXILE -> reinf unchanged, NW -= 4!
        // - Necromancer -> NO_MOVE
        // - Spawn Sorcerer at c_respawn -> consumes blinked reinf (reinf -> 0, money stays 2, NW invariant)!
        let mut spec_exile_only = TurnSpec::default();
        spec_exile_only.targets[c_n1 as usize] = TARGET_STAY;
        spec_exile_only.targets[c_enemy_z as usize] = TARGET_KILL;
        spec_exile_only.moves[c_n0 as usize] = NO_MOVE;
        spec_exile_only.moves[c_sorc as usize] = MOVE_EXILE;
        spec_exile_only.moves[c_haunt_exh as usize] = MOVE_EXILE;
        spec_exile_only.moves[c_skel as usize] = MOVE_EXILE;

        let mut spec_respawn = spec_exile_only;
        spec_respawn.spawns[c_respawn as usize] = u_sorc.0;

        // Ground-truth post-attack state via steps::attack_part (realized via turn.rs) AND Minions::apply!
        let post_attack = attack_part(&base, &spec_exile_only).expect("attack_part must realize");
        let after_exiles = {
            let s0 = Minions::apply(
                &base,
                &MinionsMove::Attack {
                    from: c_skel,
                    to: c_enemy_z,
                },
            );
            let s1 = Minions::apply(&s0, &MinionsMove::Exile { at: c_sorc });
            let s2 = Minions::apply(&s1, &MinionsMove::Exile { at: c_haunt_exh });
            let s3 = Minions::apply(&s2, &MinionsMove::Exile { at: c_skel });
            Minions::apply(&s3, &MinionsMove::EndPhase)
        };
        assert_eq!(post_attack.reinforcements, after_exiles.reinforcements);
        assert_eq!(post_attack.money, after_exiles.money);
        assert_eq!(post_attack.reinforcements[0][1 + 0], 1, "non-exhausted blink grants +1 reinf");
        assert_eq!(post_attack.reinforcements[0][1 + 1], 0, "exhausted blink grants 0 reinf");
        assert_eq!(post_attack.reinforcements[0][1 + 2], 0, "non-blink grants 0 reinf");

        // Same-turn respawn via Minions::apply: uses blinked reinf, money stays 2!
        let post_respawn = Minions::apply(
            &after_exiles,
            &MinionsMove::Spawn {
                at: c_respawn,
                unit: u_sorc,
            },
        );
        assert_eq!(post_respawn.money[0], 2, "respawning blinked unit must spend 0 money");
        assert_eq!(post_respawn.reinforcements[0][1 + 0], 0);
        assert_eq!(post_respawn.piece_at(c_respawn), Some((0, u_sorc)));

        // 1. Check Decided encoding right after exiles (Stage::Spawns idx=0) vs post_attack!
        let mut st_sp0 = StepState::begin(&base, 7);
        st_sp0.ensure_turn_lists();
        st_sp0.spec = spec_exile_only;
        st_sp0.stage = Stage::Spawns;
        st_sp0.spawn_cells = vec![c_respawn].into();
        st_sp0.idx = 0;
        st_sp0.set_post(Some(Arc::new(post_attack.clone())));

        let ni_sp0_post = arb_node_inputs(&st_sp0);
        let ni_sp0_pre = arb_node_inputs_with_base(&st_sp0, &pre_arb);
        assert_eq!(ni_sp0_post, ni_sp0_pre);
        assert_eq!(ni_sp0_post.nreinf[0], [1, 0]);
        assert_eq!(ni_sp0_post.nreinf[1], [0, 0]);
        assert_eq!(ni_sp0_post.nreinf[2], [0, 0]);

        // Compare against Decided-only encoding (s.post = None) for BOTH arb24 AND legacy lview_v2!
        let mut st_sp0_nopost = st_sp0.clone();
        st_sp0_nopost.set_post(None);
        let ni_sp0_dec = arb_node_inputs(&st_sp0_nopost);
        let ni_sp0_dec_pre = arb_node_inputs_with_base(&st_sp0_nopost, &pre_arb);
        assert_eq!(ni_sp0_dec, ni_sp0_post);
        assert_eq!(ni_sp0_dec_pre, ni_sp0_post);
        // Our NW dropped by 5 (exhausted Haunt) + 4 (Skeleton) = 9 (Sorcerer blink is NW-neutral!),
        // opp NW dropped by 2 (killed Zombie, rebate 0) -> net nw_diff changes by (-9 - (-2)) / 20 = -7 / 20!
        let expected_nw_diff = nw_start_diff - 7.0 / 20.0;
        assert!((ni_sp0_dec.nscal[5] - expected_nw_diff).abs() < 1e-6);

        let (mut act_post, mut sc_post) = (Vec::new(), [0.0f32; N_SCALARS]);
        let (mut act_dec, mut sc_dec) = (Vec::new(), [0.0f32; N_SCALARS]);
        let (mut act_dec_pre, mut sc_dec_pre) = (Vec::new(), [0.0f32; N_SCALARS]);
        node_features_v2(&st_sp0, &mut act_post, &mut sc_post);
        node_features_v2(&st_sp0_nopost, &mut act_dec, &mut sc_dec);
        node_features_with_base(&st_sp0_nopost, &pre_v2, true, &mut act_dec_pre, &mut sc_dec_pre);
        assert_eq!(act_dec, act_post);
        assert_eq!(sc_dec.map(f32::to_bits), sc_post.map(f32::to_bits));
        assert_eq!(sc_dec_pre.map(f32::to_bits), sc_post.map(f32::to_bits));
        // Also check StepState::view() in Stage::Spawns matches post_attack board & reinforcements!
        let sp0_view = st_sp0.view();
        assert_eq!(sp0_view.board.reinforcements, post_attack.reinforcements);
        assert_eq!(sp0_view.board.money, post_attack.money);

        // 2. Check Decided encoding AFTER same-turn respawn (Stage::Spawns idx=1 / Terminal / arb_decl_inputs)!
        let mut st_sp1 = st_sp0.clone();
        st_sp1.spec = spec_respawn;
        st_sp1.spawn_cells = vec![c_respawn, idx(0, 2)].into();
        st_sp1.idx = 1;
        st_sp1.set_post(Some(Arc::new(post_respawn.clone())));

        let ni_sp1_post = arb_node_inputs(&st_sp1);
        let mut st_sp1_nopost = st_sp1.clone();
        st_sp1_nopost.set_post(None);
        let ni_sp1_dec = arb_node_inputs(&st_sp1_nopost);
        let ni_sp1_dec_pre = arb_node_inputs_with_base(&st_sp1_nopost, &pre_arb);
        assert_eq!(ni_sp1_dec, ni_sp1_post);
        assert_eq!(ni_sp1_dec_pre, ni_sp1_post);
        assert_eq!(ni_sp1_dec.nreinf[0], [0, 0]);
        assert!((ni_sp1_dec.nscal[0] - 0.2).abs() < 1e-6, "money[0] must stay 2 (0.2)");
        assert!(
            (ni_sp1_dec.nscal[5] - expected_nw_diff).abs() < 1e-6,
            "same-turn respawn of blinked unit is NW-neutral"
        );

        // Complete declaration `arb_decl_inputs` (MLAE) & `decl_state` must match `post_respawn`!
        let start = StepState::begin(&base, 7);
        let decl_ni = arb_decl_inputs(&start, &spec_respawn);
        let term_ni = arb_node_inputs(&decl_state(&start, &spec_respawn));
        let term_pre = arb_node_inputs_with_base(&decl_state(&start, &spec_respawn), &pre_arb);
        assert_eq!(decl_ni, term_ni);
        assert_eq!(decl_ni, term_pre);
        assert_eq!(decl_ni.nreinf, ni_sp1_post.nreinf);
        assert_eq!(decl_ni.nscal[0].to_bits(), ni_sp1_post.nscal[0].to_bits());
        assert_eq!(decl_ni.nscal[5].to_bits(), ni_sp1_post.nscal[5].to_bits());
        assert_eq!(decl_ni.nscal[6].to_bits(), ni_sp1_post.nscal[6].to_bits());
        assert_eq!(decl_ni.nscal[8].to_bits(), ni_sp1_post.nscal[8].to_bits());

        // Legacy scalars_with_board / node_features_v2 parity after same-turn respawn!
        node_features_v2(&st_sp1, &mut act_post, &mut sc_post);
        node_features_v2(&st_sp1_nopost, &mut act_dec, &mut sc_dec);
        node_features_with_base(&st_sp1_nopost, &pre_v2, true, &mut act_dec_pre, &mut sc_dec_pre);
        assert_eq!(sc_dec.map(f32::to_bits), sc_post.map(f32::to_bits));
        assert_eq!(sc_dec_pre.map(f32::to_bits), sc_post.map(f32::to_bits));
        let (mut act_ref, mut sc_ref) = (Vec::new(), [0.0f32; N_SCALARS]);
        ref_node_features_ver(&st_sp1_nopost, true, &mut act_ref, &mut sc_ref);
        assert_eq!(sc_ref.map(f32::to_bits), sc_post.map(f32::to_bits));
        let mut sc_v1_got = [0.0f32; N_SCALARS];
        let mut act_v1_got = Vec::new();
        node_features(&st_sp1_nopost, &mut act_v1_got, &mut sc_v1_got);
        let (act_v1_ref, sc_v1_ref) = v1_ref(&st_sp1_nopost);
        assert_eq!(act_v1_got, act_v1_ref);
        assert_eq!(sc_v1_got.map(f32::to_bits), sc_v1_ref.map(f32::to_bits));
    }

    #[test]
    fn fused_arb_decided_and_scalars_bit_exact() {
        let check_decided = |base: &MinionsState, d: &Decided| {
            let pre = precompute_arb_base(base);
            let board_summary: Option<BoardSummary> = Some((
                pre.board_nw,
                pre.my_bb,
                pre.opp_bb,
                pre.my_necro,
                pre.opp_necro,
                pre.multi_necro,
            ));
            for board in [board_summary, None] {
                let mut ref_nfinal = [0u8; NUM_CELLS];
                let mut ref_nflags = [0u8; NUM_CELLS];
                let mut ref_nreinf = [[0u8; 2]; MAX_ROSTER_SLOTS];
                let mut ref_sc = [0.0f32; N_GLOBAL_SCALARS];
                arb_decided_arrays(base, d, &mut ref_nfinal, &mut ref_nflags);
                arb_scalars_with_board(base, d, board, &mut ref_nreinf, &mut ref_sc);

                let mut got_nfinal = [0u8; NUM_CELLS];
                let mut got_nflags = [0u8; NUM_CELLS];
                let mut got_nreinf = [[0u8; 2]; MAX_ROSTER_SLOTS];
                let mut got_sc = [0.0f32; N_GLOBAL_SCALARS];
                arb_decided_and_scalars_with_board(
                    base,
                    d,
                    board,
                    &mut got_nfinal,
                    &mut got_nflags,
                    &mut got_nreinf,
                    &mut got_sc,
                );

                assert_eq!(got_nfinal, ref_nfinal, "nfinal mismatch (board={})", board.is_some());
                assert_eq!(got_nflags, ref_nflags, "nflags mismatch (board={})", board.is_some());
                assert_eq!(got_nreinf, ref_nreinf, "nreinf mismatch (board={})", board.is_some());
                assert_eq!(
                    got_sc.map(f32::to_bits),
                    ref_sc.map(f32::to_bits),
                    "nscal bits mismatch (board={})",
                    board.is_some()
                );
            }
        };

        // 1. Edge-case synthetic position exercising stay/kill/unsummon, stay/move/exile/off-board,
        //    spawn skip + spawn from reinforcements + spawn from money + graveyard + water.
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.turn = 6;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.money = [15, 7];
        s.reinforcements[0][1] = 1;
        s.graveyards = bit(idx(0, 0)) | bit(idx(1, 0)) | bit(idx(3, 3));
        s.water = bit(idx(2, 2));
        put_piece(&mut s, idx(0, 0), 0, Unit::NECROMANCER);
        put_piece(&mut s, idx(1, 0), 0, Unit::SKELETON);
        put_piece(&mut s, idx(2, 0), 0, Unit::ZOMBIE);
        put_piece(&mut s, idx(0, 1), 0, Unit::SKELETON);
        put_piece(&mut s, idx(3, 3), 1, Unit::NECROMANCER);
        put_piece(&mut s, idx(3, 2), 1, Unit::SKELETON);
        put_piece(&mut s, idx(2, 3), 1, Unit::ZOMBIE);

        let mut spec = TurnSpec::default();
        spec.targets[idx(3, 3) as usize] = TARGET_STAY;
        spec.targets[idx(3, 2) as usize] = TARGET_KILL;
        spec.targets[idx(2, 3) as usize] = TARGET_UNSUMMON;
        spec.moves[idx(0, 0) as usize] = 1; // move Necromancer
        spec.moves[idx(1, 0) as usize] = MOVE_EXILE;
        spec.moves[idx(2, 0) as usize] = NO_MOVE;
        spec.moves[idx(0, 1) as usize] = 36; // synthetic offset (may be off-board)
        spec.spawns[idx(4, 0) as usize] = 0; // skip
        spec.spawns[idx(4, 1) as usize] = Unit::SKELETON.0; // from reinforcements
        spec.spawns[idx(4, 2) as usize] = Unit::ZOMBIE.0; // from money
        let d = Decided {
            spec: &spec,
            fated: bit(idx(3, 3)) | bit(idx(3, 2)) | bit(idx(2, 3)),
            movers: bit(idx(0, 0)) | bit(idx(1, 0)) | bit(idx(2, 0)) | bit(idx(0, 1)),
            spawns: bit(idx(4, 0)) | bit(idx(4, 1)) | bit(idx(4, 2)),
        };
        check_decided(&s, &d);

        // 2. Exiled Necromancer + killed opponent Necromancer + multi-necro fallback path.
        let mut spec2 = spec;
        spec2.moves[idx(0, 0) as usize] = MOVE_EXILE;
        spec2.targets[idx(3, 3) as usize] = TARGET_KILL;
        let d2 = Decided {
            spec: &spec2,
            ..d
        };
        check_decided(&s, &d2);

        let mut s_multi = s.clone();
        put_piece(&mut s_multi, idx(1, 1), 0, Unit::NECROMANCER);
        check_decided(&s_multi, &d);
        check_decided(&s_multi, &d2);

        // 3. Multi-turn random StepState walk checking arb_node_inputs_with_base vs arb_node_inputs.
        for seed in 1u64..=5 {
            let mut st = StepState::begin(&MinionsState::with_bid(0), seed);
            let mut steps = 0usize;
            while !st.is_terminal() && steps < 40 {
                let pre = precompute_arb_base(&st.base);
                let with_b = arb_node_inputs_with_base(&st, &pre);
                let plain = arb_node_inputs(&st);
                assert_eq!(with_b.nfinal, plain.nfinal);
                assert_eq!(with_b.nflags, plain.nflags);
                assert_eq!(with_b.nreinf, plain.nreinf);
                assert_eq!(
                    with_b.nscal.map(f32::to_bits),
                    plain.nscal.map(f32::to_bits)
                );
                let d_cur = decided_of(&st);
                check_decided(&st.base, &d_cur);
                let ch = st.children();
                if ch.is_empty() {
                    break;
                }
                let pick = ch[(steps + seed as usize) % ch.len()];
                st.apply(pick);
                steps += 1;
            }
        }
    }

    #[test]
    fn necro_variants_s22_scalars_vecs_rotation_and_flying_escape() {
        // 1. All 7 Necros: sc[18..22] and necro_vecs_of match Python contract exactly.
        assert_eq!(N_GLOBAL_SCALARS_S18, 18);
        assert_eq!(N_GLOBAL_SCALARS_S22, 22);
        assert_eq!(N_GLOBAL_SCALARS_S36, 36);
        assert_eq!(N_GLOBAL_SCALARS_S50, 50);
        assert_eq!(N_GLOBAL_SCALARS, 50);
        for cat in &NECRO_CATALOG {
            let mut st = MinionsState::with_bid(3);
            st.necros = [cat.spec, NECRO_BASIC];
            let ss = StepState::begin(&st, 17);
            let turn = arb_turn_inputs(&st);
            let node = arb_node_inputs(&ss);
            let pre = precompute_arb_base(&ss.base);
            let node_pre = arb_node_inputs_with_base(&ss, &pre);
            let want_sc18 = [
                f32::from(st.base_income(0)) / 3.0,
                f32::from(st.base_income(1)) / 3.0,
                f32::from(st.extra_zombies(0)),
                f32::from(st.extra_zombies(1)),
            ];
            assert_eq!(&turn.rscal[18..22], &want_sc18, "necro {} rscal[18..22]", cat.name);
            assert_eq!(&node.nscal[18..22], &want_sc18, "necro {} nscal[18..22]", cat.name);
            assert_eq!(
                node.nscal.map(f32::to_bits),
                node_pre.nscal.map(f32::to_bits),
                "precompute parity for {}",
                cat.name
            );
            let vecs = necro_vecs_of(&st);
            assert_eq!(vecs[0], cat.spec.stat_vec());
            assert_eq!(vecs[1], NECRO_BASIC.stat_vec());
            if cat.spec == NECRO_BASIC {
                assert_eq!(&turn.rscal[18..22], &[1.0, 1.0, 0.0, 0.0]);
            }
        }

        // 2. Asymmetric P0 != P1 Necros and perspective swap under rotated().
        let mut asym = MinionsState::with_bid(4);
        asym.necros = [NECRO_ARCANE, NECRO_ZOMBIE];
        let asym_rot = asym.rotated();
        let t0 = arb_turn_inputs(&asym);
        let t1 = arb_turn_inputs(&asym_rot);
        assert!((t0.rscal[18] - 3.0 / 3.0).abs() < 1e-6);
        assert!((t0.rscal[19] - 2.0 / 3.0).abs() < 1e-6);
        assert_eq!(t0.rscal[20], 0.0);
        assert_eq!(t0.rscal[21], 1.0);
        assert_eq!(t1.rscal[18].to_bits(), t0.rscal[19].to_bits());
        assert_eq!(t1.rscal[19].to_bits(), t0.rscal[18].to_bits());
        assert_eq!(t1.rscal[20].to_bits(), t0.rscal[21].to_bits());
        assert_eq!(t1.rscal[21].to_bits(), t0.rscal[20].to_bits());
        let v0 = necro_vecs_of(&asym);
        let v1 = necro_vecs_of(&asym_rot);
        assert_eq!(v0[0], v1[1]);
        assert_eq!(v0[1], v1[0]);
        assert_ne!(NECRO_DEADLY.stat_vec(), NECRO_RANGED.stat_vec());
        assert_ne!(NECRO_MOUNTED.stat_vec(), NECRO_FLURRY.stat_vec());

        // 3. Stage::Spawns post-only scalar path preserves sc[18..22].
        let mut sp_base = MinionsState::with_bid(3);
        sp_base.turn = 2;
        sp_base.spawn_locked = false;
        sp_base.money = [10, 5];
        sp_base.necros = [NECRO_ZOMBIE, NECRO_ARCANE];
        let mut sp = StepState::begin(&sp_base, 77);
        while sp.stage != Stage::Spawns && !sp.is_terminal() {
            let opts = sp.options();
            if opts.is_empty() {
                break;
            }
            sp = sp.child(opts[0]);
        }
        assert_eq!(sp.stage, Stage::Spawns);
        let sp_node = arb_node_inputs(&sp);
        let sp_pre = precompute_arb_base(&sp.base);
        let sp_node_pre = arb_node_inputs_with_base(&sp, &sp_pre);
        assert_eq!(sp_node.nscal.map(f32::to_bits), sp_node_pre.nscal.map(f32::to_bits));
        assert!((sp_node.nscal[18] - 2.0 / 3.0).abs() < 1e-6);
        assert!((sp_node.nscal[19] - 3.0 / 3.0).abs() < 1e-6);
        assert_eq!(sp_node.nscal[20], 1.0);
        assert_eq!(sp_node.nscal[21], 0.0);

        // 4. Flying-aware Necro escape (sc[6]/sc[7]): NECRO_FLURRY flies over water, NECRO_BASIC does not.
        let mut w_basic = MinionsState::with_bid(3);
        w_basic.cells.fill(0);
        w_basic.pstate.fill(0);
        let c_my = NECRO_START[0];
        let c_opp = NECRO_START[1];
        put_piece(&mut w_basic, c_my, 0, Unit::NECROMANCER);
        put_piece(&mut w_basic, c_opp, 1, Unit::NECROMANCER);
        let mut my_water: Bb = 0;
        let mut my_nbs = 0usize;
        for &nb in &NEIGHBORS[c_my as usize] {
            if nb != NO_CELL {
                my_water |= bit(nb);
                my_nbs += 1;
            }
        }
        w_basic.water = my_water;
        w_basic.necros = [NECRO_BASIC, NECRO_BASIC];
        let mut w_flurry = w_basic.clone();
        w_flurry.necros = [NECRO_FLURRY, NECRO_BASIC];

        let tb = arb_turn_inputs(&w_basic);
        let tf = arb_turn_inputs(&w_flurry);
        assert_eq!(tb.rscal[6], 0.0, "non-flying Necro surrounded by water has 0 escape hexes");
        assert!(
            (tf.rscal[6] - my_nbs as f32 / 6.0).abs() < 1e-6,
            "flying Flurry Necro escapes across water ({} hexes), got {}",
            my_nbs,
            tf.rscal[6]
        );
        assert_eq!(tb.rscal[7].to_bits(), tf.rscal[7].to_bits());
    }
}

#[cfg(test)]
mod exile_tests {
    use std::sync::Arc;

    use super::tests::{ref_encode_ver, ref_scalars_ver};
    use super::{
        arb_decl_inputs, arb_node_inputs, arb_node_inputs_with_base, arb_turn_inputs, decided_of,
        decl_state, necro_vecs_of_16, necro_vecs_of_20, net_slot, net_slot_for, node_features_ver,
        precompute_arb_base, precompute_base, roster_static_of_20, roster_tbl_of_16,
        roster_tbl_of_20, v2_board_scalars, v2_board_scalars_from_summary, EXILE_SLOT, LV_DECIDED,
        LV_FINAL, LV_PLANES_V2, NET_SLOTS, NET_SLOTS_ARB_K104, NET_SLOTS_ARB_K67,
        NET_SLOTS_ARB_K73, NET_SLOTS_ARB_K98, NET_SLOTS_V46, NFLAG_ENEMY_DISPLACED_FROM,
        NFLAG_ENEMY_DISPLACED_TO, ROSTER_STATIC_DIM_SPELLS_FULL,
    };
    use crate::bitboard::bit;
    use crate::game::{encode_cell, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, N, NO_CELL, NUM_CELLS};
    use crate::spells::{
        encode_rdur_cell_with_terrain, DurCast, EnemyDisp, OfferPool, SpellId, SpellState,
        TerrainOp, UnitDur, FULL_46_SPELL_MASK, NUM_SPELLS, TERRAIN_OP_NORMALIZE, TERRAIN_OP_SPELL,
        WAVE2_SPELL_MASK,
    };
    use crate::post_cat3::SPAWN_RAISE_ZOMBIE_CHOICE;
    use crate::steps::{
        use_post_cat3_pipeline, Stage, StepState, END_DUR_DONE_CHOICE, N_SCALARS, PCB_DONE_CHOICE,
        PCB_NECRO_BASE_CHOICE, SETTLE_ALT_CARD_CHOICE, SETTLE_SKIP_OR_RANDOM_CHOICE,
        SPELL_PHASE_S1_WELL,
    };
    use crate::turn::{TurnSpec, MOVE_EXILE, MOVE_OFF, TARGET_STAY};
    use crate::units::{
        TerrainKind, Unit, MAX_ROSTER_SLOTS, NECRO_BASIC, NECRO_MANA, NUM_BUYABLE, NUM_UNITS,
        N_ADV_NECROS,
    };

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = 1 + u.0 + NUM_UNITS as u8 * side;
    }

    #[test]
    fn exile_scalars_parity_and_planes_unchanged() {
        assert_eq!(LV_PLANES_V2, 26);
        assert_eq!(NET_SLOTS_V46, 46);
        assert_eq!(EXILE_SLOT, 46);
        assert_eq!(NET_SLOTS, 47);
        assert_eq!(net_slot(Stage::Moves, MOVE_EXILE), EXILE_SLOT as u8);

        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.turn = 4;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.money = [6, 6];

        let c_n0 = idx(0, 0);
        // Place two Skeletons adjacent to Necromancer and on graveyards (plus a Zombie) so the first
        // Skeleton encountered in the shuffled move order is never the final move variable (stays Stage::Moves).
        let c_k0 = idx(1, 0);
        let c_k1 = idx(0, 1);
        let c_z0 = idx(2, 0);
        let c_n1 = idx((N - 1) as u8, (N - 1) as u8);
        s.graveyards = bit(c_k0) | bit(c_k1);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_k0, 0, Unit::SKELETON);
        put(&mut s, c_k1, 0, Unit::SKELETON);
        put(&mut s, c_z0, 0, Unit::ZOMBIE);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);

        let mut st = StepState::begin(&s, 1);
        while st.stage == Stage::Fates {
            let v = st.children()[0];
            st.apply(v);
        }
        assert_eq!(st.stage, Stage::Moves);

        let pre = precompute_base(&st.base, true);
        let mut sc_before = [0.0f32; N_SCALARS];
        let d_before = decided_of(&st);
        v2_board_scalars(
            &st.base,
            &d_before,
            &st.base.money,
            &st.base.reinforcements,
            &mut sc_before,
        );

        // Commit the first Skeleton (cost 4) to MOVE_EXILE.
        let mut st_ex = st.clone();
        let mut exiled_cell = c_k0;
        while st_ex.stage == Stage::Moves {
            let cur_f = st_ex.friends[st_ex.idx];
            if cur_f == c_k0 || cur_f == c_k1 {
                exiled_cell = cur_f;
                st_ex = st_ex.child(MOVE_EXILE);
                break;
            }
            st_ex = st_ex.child(0);
        }
        assert_eq!(st_ex.stage, Stage::Moves);
        assert_eq!(st_ex.spec.moves[exiled_cell as usize], MOVE_EXILE);

        let d_ex = decided_of(&st_ex);
        let mut sc_direct = [0.0f32; N_SCALARS];
        let mut sc_sum = [0.0f32; N_SCALARS];
        let mut sc_ref = [0.0f32; N_SCALARS];
        ref_scalars_ver(&st_ex.base, &d_ex, true, &mut sc_ref);
        sc_direct.copy_from_slice(&sc_ref);
        sc_sum.copy_from_slice(&sc_ref);
        v2_board_scalars(
            &st_ex.base,
            &d_ex,
            &st_ex.base.money,
            &st_ex.base.reinforcements,
            &mut sc_direct,
        );
        v2_board_scalars_from_summary(
            &st_ex.base,
            &d_ex,
            &st_ex.base.money,
            &st_ex.base.reinforcements,
            pre.board_nw,
            pre.my_bb,
            pre.opp_bb,
            pre.my_necro,
            pre.opp_necro,
            &mut sc_sum,
        );

        // Exact bit-for-bit parity across all three scalar paths (no double-subtraction!).
        assert_eq!(sc_sum.map(f32::to_bits), sc_direct.map(f32::to_bits));
        assert_eq!(sc_ref.map(f32::to_bits), sc_direct.map(f32::to_bits));

        // Exiling Skeleton (cost 4) subtracts 4/20 from sc[3] (NOT 8/20!),
        // opens 1 Necromancer escape hex (+1/6 on sc[6]), and vacates 1 graveyard (-1/4 on sc[11]).
        let diff_nw = sc_before[3] - sc_direct[3];
        assert!(
            (diff_nw - 4.0 / 20.0).abs() < 1e-6,
            "expected single cost subtraction 4/20, got {diff_nw}"
        );
        let diff_esc = sc_direct[6] - sc_before[6];
        assert!(
            (diff_esc - 1.0 / 6.0).abs() < 1e-6,
            "expected Necromancer escape increase +1/6, got {diff_esc}"
        );
        let diff_gy = sc_before[11] - sc_direct[11];
        assert!(
            (diff_gy - 1.0 / 4.0).abs() < 1e-6,
            "expected graveyard control drop 1/4, got {diff_gy}"
        );

        // Sparse planes: LV_DECIDED is set at c_k0, LV_FINAL is NOT set at c_k0.
        let mut act_fast = Vec::new();
        let mut sc_node = [0.0f32; N_SCALARS];
        node_features_ver(&st_ex, true, &mut act_fast, &mut sc_node);
        let mut act_ref = Vec::new();
        let mut sc_node_ref = [0.0f32; N_SCALARS];
        ref_encode_ver(&st_ex.base, &d_ex, true, &mut act_ref, &mut sc_node_ref);
        act_fast.sort_unstable();
        act_ref.sort_unstable();
        assert_eq!(act_fast, act_ref);
        let decided_idx = (LV_DECIDED * NUM_CELLS + exiled_cell as usize) as u16;
        let final_idx = (LV_FINAL * NUM_CELLS + exiled_cell as usize) as u16;
        assert!(act_fast.contains(&decided_idx), "LV_DECIDED must be set for exiled unit");
        assert!(!act_fast.contains(&final_idx), "LV_FINAL must NOT be set for exiled unit");
    }

    #[test]
    fn s36_k73_scalars_rotation_and_pick_necro_node() {
        let st = MinionsState::with_bid(3)
            .with_points_to_win(3)
            .with_adv_necro_sel(true)
            .with_necro_pick_pending([true, false])
            .with_necros_used([0b01_0101, 0b10_1000]);
        let ss = StepState::begin(&st, 99);
        assert_eq!(ss.stage, Stage::PickNecro);

        let turn = arb_turn_inputs(&st);
        let node = arb_node_inputs(&ss);
        let pre = precompute_arb_base(&ss.base);
        let node_pre = arb_node_inputs_with_base(&ss, &pre);
        assert_eq!(node.nscal.map(f32::to_bits), node_pre.nscal.map(f32::to_bits));
        assert_eq!(node.nfinal, [0u8; NUM_CELLS]);
        assert_eq!(node.nflags, [0u8; NUM_CELLS]);
        assert_eq!(&node.nscal[9..12], &[0.0, 0.0, 0.0]);
        assert_eq!(&turn.rscal[22..28], &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        assert_eq!(&turn.rscal[28..34], &[0.0, 0.0, 0.0, 1.0, 0.0, 1.0]);
        assert_eq!(&turn.rscal[34..36], &[1.0, 0.0]);
        assert_eq!(&node.nscal[22..36], &turn.rscal[22..36]);

        // Rotation swaps used_me <-> used_opp and pending_me <-> pending_opp.
        let rot_turn = arb_turn_inputs(&st.rotated());
        assert_eq!(&rot_turn.rscal[22..28], &turn.rscal[28..34]);
        assert_eq!(&rot_turn.rscal[28..34], &turn.rscal[22..28]);
        assert_eq!(rot_turn.rscal[34], turn.rscal[35]);
        assert_eq!(rot_turn.rscal[35], turn.rscal[34]);

        // Dual-width slot mapping: exile stays 66 on BOTH k67 and k73; PickNecro maps 67..73.
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K67, Stage::Moves, MOVE_EXILE), 66);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K73, Stage::Moves, MOVE_EXILE), 66);
        for k in 0..N_ADV_NECROS as u8 {
            assert_eq!(net_slot_for(NET_SLOTS_ARB_K73, Stage::PickNecro, k), 67 + k);
        }
    }

    #[test]
    fn spells_s50_k98_zero_leak_and_slot_mapping() {
        let mut s1 = MinionsState::with_bid(0)
            .with_necros([NECRO_MANA, NECRO_BASIC])
            .with_spells_wave1(0xABCD_1234);
        let sp = s1.spells.as_deref_mut().expect("spell state");
        sp.mana = -1;
        sp.mana_drains = [1, 2];
        let c = sp.cold_mut();
        c.hands[0] = [0; NUM_SPELLS];
        c.hands[0][SpellId::Shield as usize] = 2;
        c.hands[0][SpellId::Weaken as usize] = 1;
        c.hands[1] = [0; NUM_SPELLS];
        c.hands[1][SpellId::FreezeRay as usize] = 2;
        c.hands[1][SpellId::ManaWell as usize] = 1;
        c.passed[1] = [0; NUM_SPELLS];
        c.passed[1][SpellId::Drain as usize] = 2;
        c.pub_passed_cnt[1] = 2;
        c.offered = Some(OfferPool::from_pair(SpellId::Shield, SpellId::Drain));

        // Perturb ONLY opponent hidden state (`hands[1]` identities with same size, `passed[1]`,
        // `deck_counts`, `deck_seed`): ArbTurnInputs and ArbNodeInputs MUST be bit-identical!
        let mut s2 = s1.clone();
        {
            let c2 = s2.spells.as_deref_mut().unwrap().cold_mut();
            c2.hands[1] = [0; NUM_SPELLS];
            c2.hands[1][SpellId::Protection as usize] = 2;
            c2.hands[1][SpellId::WingClip as usize] = 1;
            c2.passed[1] = [0; NUM_SPELLS];
            c2.passed[1][SpellId::Shackle as usize] = 2;
            c2.deck_counts = [0; NUM_SPELLS];
            c2.deck_counts[SpellId::Lumbering as usize] = 7;
            c2.deck_seed = 0xDEAD_BEEF_CAFE_BABE;
        }
        let t1 = arb_turn_inputs(&s1);
        let t2 = arb_turn_inputs(&s2);
        // Mover-observable fields of ArbTurnInputs must be bit-identical; only `rspell_world[1]`
        // (determinized opponent hand channel for 5-ch `tier1_world_head`) reflects `hands[opp]`.
        assert_eq!(t1.rboard, t2.rboard, "ArbTurnInputs.rboard leaked opponent hidden spell state!");
        assert_eq!(t1.rterr, t2.rterr, "ArbTurnInputs.rterr leaked opponent hidden spell state!");
        assert_eq!(t1.rreinf, t2.rreinf, "ArbTurnInputs.rreinf leaked opponent hidden spell state!");
        assert_eq!(t1.rscal, t2.rscal, "ArbTurnInputs.rscal leaked opponent hidden spell state!");
        assert_eq!(t1.rspell, t2.rspell, "ArbTurnInputs.rspell leaked opponent hidden spell state!");
        assert_eq!(t1.rdur, t2.rdur, "ArbTurnInputs.rdur leaked opponent hidden spell state!");
        assert_eq!(t1.rspell_world[0], t2.rspell_world[0]);
        assert_eq!(t1.rspell_world[2], t2.rspell_world[2]);
        assert_eq!(t1.rspell_world[3], t2.rspell_world[3]);
        assert_eq!(t1.rspell_world[4], t2.rspell_world[4]);
        assert_ne!(
            t1.rspell_world[1], t2.rspell_world[1],
            "ArbTurnInputs.rspell_world[1] must encode opp_hand for determinized Tier1 worlds"
        );

        let st1 = StepState::begin(&s1, 0);
        let st2 = StepState::begin(&s2, 0);
        let n1 = arb_node_inputs(&st1);
        let n2 = arb_node_inputs(&st2);
        assert_eq!(n1, n2, "ArbNodeInputs leaked opponent hidden spell state!");

        // Verify s50 scalar positions 36..50 and zero stage leakage at turn start.
        assert_eq!(t1.rscal[36], 1.0); // NECRO_MANA used bit 6 on side 0
        assert_eq!(t1.rscal[40], -1.0 / 5.0);
        assert_eq!(t1.rscal[41], 0.0);
        assert_eq!(t1.rscal[42], 0.5);
        assert_eq!(t1.rscal[43], 1.0);
        assert_eq!(t1.rscal[44], 0.3);
        assert_eq!(t1.rscal[45], 0.3);
        assert_eq!(t1.rscal[46], 0.0);
        assert_eq!(t1.rscal[47], 0.0);
        assert_eq!(t1.rscal[48], 1.0);
        assert_eq!(t1.rscal[49], 0.0);

        // Verify k98 slot layout matches minions_lattice_learner.py exactly.
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K98, Stage::PickNecro, 6), 73);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K98, Stage::EndDurations, 0), 75);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K98, Stage::EndDurations, 1), 76);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K98, Stage::EndDurations, 10), 85);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K98, Stage::EndDurations, 11), 86);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K98, Stage::CardSettlement, 0), 93);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K98, Stage::CardSettlement, 1), 94);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K98, Stage::CardSettlement, 2), 95);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K98, Stage::CardSettlement, 3), 96);
    }

    #[test]
    fn decl_state_matches_arb_decl_inputs_with_spells_and_zero_leak_on_spell_stages() {
        // Carbon B1 + Helper N3 regression test: runtime `decl_state` (`Stage::Terminal`, `post=None`)
        // MUST match `arb_decl_inputs` (`MLAE` v2) bit-for-bit across `nscal`, `nspell`, and `ndur`,
        // and `EndDurations` / `CardSettlement` / `arb_decl_inputs` must have zero hidden-info leak.
        let mut s1 = MinionsState::with_map_and_bid(0, 0, 0)
            .with_necros([NECRO_BASIC, NECRO_BASIC])
            .with_spells_wave1(0x55AA_1234);
        s1.cells = [0; NUM_CELLS];
        s1.pstate = [0; NUM_CELLS];
        s1.water = 0;
        s1.side = 0;
        s1.phase = PHASE_ATTACK;
        s1.spawn_locked = true;
        let f_z = idx(0, 1);
        let e_g = idx(4, 3);
        put(&mut s1, idx(0, 0), 0, Unit::NECROMANCER);
        put(&mut s1, f_z, 0, Unit::ZOMBIE);
        put(&mut s1, idx(4, 4), 1, Unit::NECROMANCER);
        put(&mut s1, e_g, 1, Unit::GHOST);
        {
            let sp = s1.spells.as_deref_mut().unwrap();
            sp.mana = -1;
            let c = sp.cold_mut();
            c.hands[0] = [0; NUM_SPELLS];
            c.hands[0][SpellId::Shield as usize] = 1;
            c.hands[0][SpellId::Weaken as usize] = 1;
            c.hands[0][SpellId::ManaWell as usize] = 1;
            c.hands[0][SpellId::Lumbering as usize] = 1;
            c.hands[1] = [0; NUM_SPELLS];
            c.hands[1][SpellId::FreezeRay as usize] = 2;
            c.passed[1] = [0; NUM_SPELLS];
            c.passed[1][SpellId::Drain as usize] = 1;
            c.offered = Some(OfferPool::from_pair(SpellId::Shield, SpellId::Weaken));
        }

        let mut spec = TurnSpec::empty();
        assert!(spec.spells.push_dur(DurCast::new(SpellId::Shield, f_z)));
        assert!(spec.spells.push_dur(DurCast::new(SpellId::Weaken, e_g)));
        spec.spells.use_mana_well = 1;
        assert!(spec.spells.push_discard(SpellId::Lumbering));
        spec.spells.pick_offer = 1;

        let start = StepState::begin(&s1, 7);
        let pre = precompute_arb_base(&start.base);
        let d_st = decl_state(&start, &spec);
        let got_pre = arb_node_inputs_with_base(&d_st, &pre);
        let got_direct = arb_node_inputs(&d_st);
        let expected = arb_decl_inputs(&start, &spec);
        assert_eq!(got_pre, expected, "decl_state + precompute must equal arb_decl_inputs");
        assert_eq!(got_direct, expected, "decl_state direct must equal arb_decl_inputs");
        // Verify durations, offer clearing, and mana_well actually populated `ndur`, `nspell`, `nscal`.
        assert_ne!(got_pre.ndur[f_z as usize], [0; 4]);
        assert_eq!(got_pre.nspell[3], [0u8; NUM_SPELLS], "offer_mask cleared after pick_offer");
        assert_eq!(got_pre.nscal[41], 1.0, "mana_well sets turn-local inf_mana");

        // Zero-leak on EndDurations, CardSettlement, and arb_decl_inputs.
        let mut s2 = s1.clone();
        {
            let c2 = s2.spells.as_deref_mut().unwrap().cold_mut();
            c2.hands[1] = [0; NUM_SPELLS];
            c2.hands[1][SpellId::Shackle as usize] = 2;
            c2.passed[1] = [0; NUM_SPELLS];
            c2.passed[1][SpellId::WingClip as usize] = 1;
            c2.deck_counts = [0; NUM_SPELLS];
            c2.deck_counts[SpellId::Protection as usize] = 5;
            c2.deck_seed = 0x1122_3344_5566_7788;
        }
        let start2 = StepState::begin(&s2, 7);
        assert_eq!(arb_decl_inputs(&start, &spec), arb_decl_inputs(&start2, &spec));
        for (stage, phase) in [
            (Stage::EndDurations, 0),
            (Stage::CardSettlement, SPELL_PHASE_S1_WELL),
        ] {
            let mut n1 = start.clone();
            n1.stage = stage;
            n1.spell_phase = phase;
            n1.set_post(Some(Arc::new(s1.clone())));
            let mut n2 = start2.clone();
            n2.stage = stage;
            n2.spell_phase = phase;
            n2.set_post(Some(Arc::new(s2.clone())));
            assert_eq!(arb_node_inputs(&n1), arb_node_inputs(&n2));
        }
    }

    #[test]
    fn full46_k104_slots_d20_dur21_and_pcb_decl_bit_exact_parity() {
        // 1. Exhaustive k104 slot layout checks for PostCombatBoard, CombatSpells, EndDurations, CardSettlement.
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::PostCombatBoard, 0), 75);
        for t in 1..=25u8 {
            assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::PostCombatBoard, t), 40 + t);
        }
        for k in 0..37u8 {
            assert_eq!(
                net_slot_for(NET_SLOTS_ARB_K104, Stage::PostCombatBoard, 32 + k),
                3 + k
            );
        }
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::CombatSpells, 0), 75);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::CombatSpells, 1), 98);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::CombatSpells, 2), 99);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::CombatSpells, 5), 102);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::CombatSpells, 6), 103);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::CombatSpells, 7), 4);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::CombatSpells, 42), 39);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::EndDurations, 0), 75);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::EndDurations, 17), 92);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::EndDurations, 23), 98);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::EndDurations, 28), 103);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::CardSettlement, 1), 94);
        assert_eq!(net_slot_for(NET_SLOTS_ARB_K104, Stage::CardSettlement, 4), 97);

        // 2. d20 stat tables match d16 on the first 16 elements and carry exact dims.
        let s_base = MinionsState::with_map_and_bid(0, 0, 0);
        let t16 = roster_tbl_of_16(s_base.roster);
        let t20 = roster_tbl_of_20(s_base.roster);
        for i in 0..MAX_ROSTER_SLOTS {
            assert_eq!(&t20[i][..16], &t16[i][..16]);
        }
        let n16 = necro_vecs_of_16(&s_base);
        let n20 = necro_vecs_of_20(&s_base);
        assert_eq!(&n20[0][..16], &n16[0][..16]);
        assert_eq!(&n20[1][..16], &n16[1][..16]);
        let rs20 = roster_static_of_20(s_base.roster, s_base.avail[0], s_base.avail[1]);
        assert_eq!(rs20.len(), MAX_ROSTER_SLOTS);
        assert_eq!(rs20[0].len(), ROSTER_STATIC_DIM_SPELLS_FULL);

        // 3. dur21 encodes terrain + blockade into byte 0 while matching dur10 when absent.
        let mut s_t = MinionsState::with_map_and_bid(0, 0, 0);
        s_t.cells = [0; NUM_CELLS];
        s_t.pstate = [0; NUM_CELLS];
        s_t.water = 0;
        s_t.side = 0;
        s_t.phase = PHASE_ATTACK;
        s_t.spawn_locked = false;
        s_t.money = [3, 0];
        s_t.reinforcements = [[0; NUM_BUYABLE]; 2];
        put(&mut s_t, idx(0, 0), 0, Unit::NECROMANCER);
        put(&mut s_t, idx(1, 0), 0, Unit::SKELETON);
        put(&mut s_t, idx(4, 4), 1, Unit::NECROMANCER);
        put(&mut s_t, idx(4, 3), 1, Unit::GHOST);
        let mut sp = SpellState::empty_hands(WAVE2_SPELL_MASK, false, 0xCAFE);
        sp.mana = 1;
        sp.terrains[TerrainKind::Firestorm as usize] = idx(2, 2);
        sp.blockades[0] |= bit(idx(2, 2)) | bit(idx(3, 3));
        {
            let c = sp.cold_mut();
            c.hands[0][SpellId::RaiseZombie as usize] = 1;
            c.hands[0][SpellId::Retreat as usize] = 1;
            c.hands[0][SpellId::Shield as usize] = 1;
            c.hands[0][SpellId::ManaWell as usize] = 1;
            c.hands[1][SpellId::Drain as usize] = 2;
        }
        s_t.spells_enabled = true;
        s_t.spells = Some(Box::new(sp));

        let ti = arb_turn_inputs(&s_t);
        assert_eq!(
            ti.rdur[idx(2, 2) as usize],
            encode_rdur_cell_with_terrain(None, &UnitDur::EMPTY, Some(TerrainKind::Firestorm), true),
            "Firestorm + blockade must pack tb_code = 1 + 5 = 6 into rdur byte 0"
        );
        assert_eq!(
            ti.rdur[idx(3, 3) as usize],
            encode_rdur_cell_with_terrain(None, &UnitDur::EMPTY, None, true),
            "Blockade-only cell must pack tb_code = 5 into rdur byte 0"
        );
        assert_eq!(ti.rdur[idx(0, 0) as usize], [0; 4]);

        // 4. Bit-exact `decl_state == arb_decl_inputs` parity under the active Wave 2+ pipeline
        //    (`PostMoves -> Spawns -> EndDurations -> CardSettlement` with `pcb_mode == 2`, or
        //    legacy `PostCombatBoard` with `pcb_mode == 1` when `MINIONS_LEGACY_PCB=1`), plus
        //    zero-leak on post-combat stages and `C2` `ndur` terrain/blockade parity.
        let mut start = StepState::begin(&s_t, 55);
        while start.stage == Stage::Fates {
            let c = start.undecided()[0];
            let w = *start.witness();
            start = start.lattice_child_at(Some(c), 0, w);
        }
        let pre = precompute_arb_base(&start.base);

        // Zero-leak on post-combat stage: mutating opponent hidden hand/passed/deck must not change arb_node_inputs.
        let mut s_t2 = s_t.clone();
        {
            let c2 = s_t2.spells.as_deref_mut().unwrap().cold_mut();
            c2.hands[1] = [0; NUM_SPELLS];
            c2.hands[1][SpellId::Weaken as usize] = 2;
            c2.deck_seed = 0xDEAD_BEEF_1234_5678;
        }
        let mut start2 = StepState::begin(&s_t2, 55);
        while start2.stage == Stage::Fates {
            let c = start2.undecided()[0];
            let w = *start2.witness();
            start2 = start2.lattice_child_at(Some(c), 0, w);
        }
        assert_eq!(arb_node_inputs(&start), arb_node_inputs(&start2));

        // C2: non-joint empty-spec stage (`Stage::Terminal` / `Stage::Spawns`) still populates `ndur`
        // terrain/blockade bytes consistently.
        let st_term_empty = decl_state(&StepState::begin(&s_t, 55), &TurnSpec::empty());
        assert_eq!(st_term_empty.stage, Stage::Terminal);
        let ni_term_empty = arb_node_inputs(&st_term_empty);
        assert_eq!(
            ni_term_empty.ndur[idx(2, 2) as usize],
            encode_rdur_cell_with_terrain(None, &UnitDur::EMPTY, Some(TerrainKind::Firestorm), true),
            "C2: non-joint empty-spec Terminal ndur must encode active terrains/blockades consistently"
        );
        assert_eq!(
            ni_term_empty,
            arb_decl_inputs(&StepState::begin(&s_t, 55), &TurnSpec::empty()),
            "C2: decl_state == arb_decl_inputs parity with terrains/blockades on empty spec"
        );

        let (expected_pcb_mode, sink_buy, sink_raise) = if use_post_cat3_pipeline() {
            assert_eq!(start.stage, Stage::PostMoves);
            let mut st_sp = start.clone();
            while st_sp.stage == Stage::PostMoves {
                let c = st_sp.undecided()[0];
                let w = *st_sp.witness();
                st_sp = st_sp.lattice_child_at(Some(c), c, w);
            }
            assert_eq!(st_sp.stage, Stage::Spawns);
            let finish_spawn_turn = |mut st: StepState, spawn_choice: u8| -> StepState {
                let target_cell = idx(0, 1);
                let mut placed = false;
                while st.stage == Stage::Spawns {
                    let c = st.undecided()[0];
                    let w = *st.witness();
                    let ch = if c == target_cell && !placed {
                        placed = true;
                        spawn_choice
                    } else {
                        0
                    };
                    st = st.lattice_child_at(Some(c), ch, w);
                }
                assert!(placed, "must visit spawn hex (0,1)");
                while st.stage == Stage::PostPortal {
                    let opts = st.spell_options();
                    let &(ch, cell) = opts.first().expect("post_portal opt");
                    st = st.spell_child(ch, cell);
                }
                if st.stage == Stage::EndDurations {
                    let sh_ch = 1u8; // Shield
                    st = st.spell_child(sh_ch, idx(1, 0));
                    if st.stage == Stage::EndDurations {
                        st = st.spell_child(END_DUR_DONE_CHOICE, 0);
                    }
                }
                while st.stage == Stage::CardSettlement {
                    let opts = st.spell_options();
                    let &(ch, cell) = opts.first().expect("settlement opt");
                    st = st.spell_child(ch, cell);
                }
                st
            };
            // Verify net-worth conservation on placing bought Zombie in Stage::Spawns.
            let mut st_at_01 = st_sp.clone();
            while st_at_01.stage == Stage::Spawns && st_at_01.undecided()[0] != idx(0, 1) {
                let c = st_at_01.undecided()[0];
                let w = *st_at_01.witness();
                st_at_01 = st_at_01.lattice_child_at(Some(c), 0, w);
            }
            let ni_before_spawn = arb_node_inputs(&st_at_01);
            let w_01 = *st_at_01.witness();
            let st_after_spawn = st_at_01.lattice_child_at(Some(idx(0, 1)), Unit::ZOMBIE.0, w_01);
            let ni_after_spawn = arb_node_inputs(&st_after_spawn);
            assert!(
                ni_after_spawn.nscal[5] >= ni_before_spawn.nscal[5] - 1e-6,
                "X3b: placing a spawn in Stage::Spawns must conserve net worth sc[5]: before={} after={}",
                ni_before_spawn.nscal[5],
                ni_after_spawn.nscal[5]
            );
            let s_buy = finish_spawn_turn(st_sp.clone(), Unit::ZOMBIE.0);
            let s_raise = finish_spawn_turn(st_sp, SPAWN_RAISE_ZOMBIE_CHOICE);
            (2u8, s_buy, s_raise)
        } else {
            assert_eq!(start.stage, Stage::PostCombatBoard);
            let ni_before_spawn = arb_node_inputs(
                &start
                    .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
                    .spell_child(Unit::SKELETON.0, idx(1, 0)),
            );
            let st_spawn = start
                .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
                .spell_child(Unit::SKELETON.0, idx(1, 0))
                .spell_child(Unit::ZOMBIE.0, idx(0, 1));
            let ni_after_spawn = arb_node_inputs(&st_spawn);
            assert!(
                ni_after_spawn.nscal[5] >= ni_before_spawn.nscal[5] - 1e-6,
                "X3b: placing a spawn in PostCombatBoard must conserve (or credit free RaiseZombie) net worth sc[5]: before={} after={}",
                ni_before_spawn.nscal[5],
                ni_after_spawn.nscal[5]
            );
            let st_ed = st_spawn.spell_child(PCB_DONE_CHOICE, 0);
            let sh_ch = 1u8; // Shield
            let mut st_s0 = st_ed.spell_child(sh_ch, idx(1, 0));
            if st_s0.stage == Stage::EndDurations {
                st_s0 = st_s0.spell_child(END_DUR_DONE_CHOICE, 0);
            }
            assert_eq!(st_s0.stage, Stage::CardSettlement);
            let s_buy = st_s0.spell_child(SETTLE_SKIP_OR_RANDOM_CHOICE, 0);
            let s_raise = st_s0.spell_child(SETTLE_ALT_CARD_CHOICE, SpellId::RaiseZombie as u8);
            (1u8, s_buy, s_raise)
        };

        for (label, sink) in [("buy_spawn", &sink_buy), ("raise_zombie", &sink_raise)] {
            assert!(!sink.invalid, "{label}: settled sink must be valid");
            let spec = sink.done();
            assert_eq!(spec.spells.pcb_mode, expected_pcb_mode);
            let d_st = decl_state(&start, spec);
            let got_pre = arb_node_inputs_with_base(&d_st, &pre);
            let got_dir = arb_node_inputs(&d_st);
            let expected = arb_decl_inputs(&start, spec);
            assert_eq!(got_pre, expected, "{label}: decl_state + pre must equal arb_decl_inputs");
            assert_eq!(got_dir, expected, "{label}: decl_state direct must equal arb_decl_inputs");
            // Zero-leak on arb_decl_inputs.
            assert_eq!(expected, arb_decl_inputs(&start2, spec), "{label}: zero leak");
        }
    }

    #[test]
    fn full46_net_displacement_multi_step_and_decl_state_parity_all_waves() {
        // Multi-step enemy displacement c0 -> c1 -> c2 (plus friendly unit moving onto intermediate c1!),
        // CS terrain op + End terrain op + Blockade + Cat 4c + Repeat->ManaWell, testing BOTH
        // pcb_mode == 0 and pcb_mode == 1 for 100% bit-exact `decl_state == arb_decl_inputs` parity (#1618 M7).
        let mut s = MinionsState::with_map_and_bid(0, 0, 0)
            .with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = true;
        s.money = [4, 0];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        let f_nc = idx(0, 0);
        let f_sk = idx(1, 0);
        let c0 = idx(2, 0);
        let c1 = idx(3, 0);
        let c2 = idx(3, 1);
        let e_nc = idx(4, 4);
        s.cells[f_nc as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[f_sk as usize] = encode_cell(0, Unit::WARG);
        s.cells[c0 as usize] = encode_cell(1, Unit::GHOST);
        s.cells[e_nc as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 606);
        sp.mana = 4;
        sp.terrains[TerrainKind::Earthquake.index()] = idx(2, 1);
        {
            let mut ud = UnitDur::EMPTY;
            ud.apply_spell(&s.stats_for(1, Unit::GHOST), SpellId::Shield);
            sp.unit_durs[c0 as usize] = ud;
            sp.refresh_has_any_dur();
        }
        {
            let c = sp.cold_mut();
            c.hands[0][SpellId::Stumble.index()] = 2;
            c.hands[0][SpellId::Normalize.index()] = 1;
            c.hands[0][SpellId::Firestorm.index()] = 1;
            c.hands[0][SpellId::Blockade.index()] = 1;
            c.hands[0][SpellId::SoulCatcher.index()] = 1;
            c.hands[0][SpellId::ManaWell.index()] = 1;
            c.hands[0][SpellId::Repeat.index()] = 1;
        }
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));

        let start = StepState::begin(&s, 707);
        let pre = precompute_arb_base(&start.base);

        // Build full TurnSpec exercising Waves 1-6 together in BOTH pcb_mode=0 and pcb_mode=1.
        for pcb_mode in [0u8, 1u8] {
            let mut spec = TurnSpec::empty();
            spec.targets[c0 as usize] = TARGET_STAY;
            spec.targets[e_nc as usize] = TARGET_STAY;
            spec.moves[f_nc as usize] = 0;
            // Friendly Skeleton moves onto vacated c0 (in pcb_mode=0) or spawns[c1] = Skeleton (in pcb_mode=1)!
            spec.moves[f_sk as usize] = if pcb_mode == 0 {
                MOVE_OFF[f_sk as usize][c0 as usize]
            } else {
                0
            };
            if pcb_mode == 1 {
                spec.spawns[c1 as usize] = Unit::WARG.0;
            }
            spec.spells.pcb_mode = pcb_mode;
            let _ = spec.spells.push_disp(EnemyDisp::new(c0, c1));
            let _ = spec.spells.push_disp(EnemyDisp::new(c1, c2));
            spec.spells.cat2a_cards[0] = 2; // 2x Stumble
            let _ = spec.spells.push_cs_terrain_op(TerrainOp::new(
                TerrainKind::Earthquake,
                TERRAIN_OP_NORMALIZE,
                idx(2, 1),
                NO_CELL,
            ));
            let _ = spec.spells.push_end_terrain_op(TerrainOp::new(
                TerrainKind::Firestorm,
                TERRAIN_OP_SPELL,
                idx(2, 2),
                f_nc,
            ));
            let _ = spec.spells.push_dur(DurCast::new(SpellId::Blockade, idx(2, 2)));
            let _ = spec.spells.push_dur(DurCast::new(SpellId::SoulCatcher, c2));
            spec.spells.use_mana_well = 1;
            spec.spells.repeat_spent = 1;
            spec.spells.repeat_bounced_plus1 = [SpellId::ManaWell as u8 + 1, 0];

            let d_st = decl_state(&start, &spec);
            let got_pre = arb_node_inputs_with_base(&d_st, &pre);
            let got_dir = arb_node_inputs(&d_st);
            let expected = arb_decl_inputs(&start, &spec);

            // Bit-exact parity across all 3 paths!
            assert_eq!(got_pre, expected, "pcb_mode={pcb_mode}: decl_state+pre != arb_decl_inputs");
            assert_eq!(got_dir, expected, "pcb_mode={pcb_mode}: decl_state direct != arb_decl_inputs");

            // Net displacement flags: ONLY c0 (FROM) and c2 (TO), NEVER intermediate c1!
            assert_ne!(
                expected.nflags[c0 as usize] & NFLAG_ENEMY_DISPLACED_FROM,
                0,
                "c0 must carry NFLAG_ENEMY_DISPLACED_FROM"
            );
            assert_eq!(
                expected.nflags[c1 as usize] & (NFLAG_ENEMY_DISPLACED_FROM | NFLAG_ENEMY_DISPLACED_TO),
                0,
                "intermediate hex c1 must NOT carry displacement flags!"
            );
            assert_ne!(
                expected.nflags[c2 as usize] & NFLAG_ENEMY_DISPLACED_TO,
                0,
                "c2 must carry NFLAG_ENEMY_DISPLACED_TO"
            );
            assert_eq!(
                expected.nfinal[c2 as usize],
                1 + Unit::GHOST.0,
                "c2 must carry displaced enemy unit code"
            );
            if pcb_mode == 0 {
                assert_eq!(expected.nfinal[c0 as usize], 1 + Unit::WARG.0);
            } else {
                assert_eq!(expected.nfinal[c1 as usize], 1 + Unit::WARG.0);
            }
            // Projected end terrain + Blockade on (2,2) must appear in ndur!
            assert_eq!(
                expected.ndur[idx(2, 2) as usize],
                encode_rdur_cell_with_terrain(
                    None,
                    &UnitDur::EMPTY,
                    Some(TerrainKind::Firestorm),
                    true
                ),
                "projected end Firestorm + Blockade must populate ndur[(2,2)]"
            );
            // Repeat->ManaWell keeps ManaWell in my_hand (channel 0) and does NOT add it to pub_spent (channel 1)!
            assert_eq!(expected.nspell[0][SpellId::ManaWell.index()], 1);
            assert_eq!(expected.nspell[1][SpellId::ManaWell.index()], 0);
            assert_eq!(expected.nspell[1][SpellId::Repeat.index()], 1);
        }
    }

    #[test]
    fn w6_net_displacement_daisy_chain_and_swap_opp_bb_parity() {
        // Carbon FINAL JUDGE B3 regression test:
        // 1) Multi-enemy daisy-chain `[b -> c, a -> b]` with `a < b < c`,
        // 2) 2-enemy swap `[a -> x, b -> a, x -> b]` with `a < b < x`,
        // 3) Relocated `Shield` (`+1` Ward) on displaced enemy + `EndDurations` enemy cast on `c_final`,
        // 4) `opp_necro` daisy-chain `[nb -> nc, na -> nb]` with `na < nb < nc` (ensuring `opp_necro`
        //    is not overwritten in-place by later ascending `c_final` iterations).
        // Verifies bit-exact `decl_state == arb_decl_inputs == arb_post_only_scalars` parity on
        // `sc[6..=8]`, `sc[40]`, `nflags`, `nfinal`, and `ndur` in BOTH `pcb_mode = 0` and `pcb_mode = 1`.
        let f_nc = idx(1, 1);
        let a = idx(2, 0);
        let b = idx(2, 1);
        let c = idx(2, 2);
        let e_nc = idx(3, 1);
        assert!(a < b && b < c);

        // ── 1. Multi-enemy daisy-chain `[b -> c, a -> b]` with relocated Shield + EndDurations ──
        {
            let mut s = MinionsState::with_map_and_bid(0, 0, 0)
                .with_necros([NECRO_BASIC, NECRO_BASIC]);
            s.cells = [0; NUM_CELLS];
            s.pstate = [0; NUM_CELLS];
            s.water = 0;
            s.graveyards = bit(b);
            s.side = 0;
            s.phase = PHASE_ATTACK;
            s.spawn_locked = true;
            s.money = [4, 0];
            s.reinforcements = [[0; NUM_BUYABLE]; 2];
            s.cells[f_nc as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[a as usize] = encode_cell(1, Unit::ZOMBIE);
            s.cells[b as usize] = encode_cell(1, Unit::SKELETON);
            s.cells[e_nc as usize] = encode_cell(1, Unit::NECROMANCER);

            let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 711);
            sp.mana = 5;
            {
                let mut ud = UnitDur::EMPTY;
                ud.apply_spell(&s.stats_for(1, Unit::ZOMBIE), SpellId::Shield);
                sp.unit_durs[a as usize] = ud;
                sp.refresh_has_any_dur();
            }
            {
                let cold = sp.cold_mut();
                cold.hands[0][SpellId::Stumble.index()] = 2;
                cold.hands[0][SpellId::Shackle.index()] = 1;
            }
            s.spells_enabled = true;
            s.spells = Some(Box::new(sp));

            let start = StepState::begin(&s, 811);
            let pre = precompute_arb_base(&start.base);

            for pcb_mode in [0u8, 1u8] {
                let mut spec = TurnSpec::empty();
                spec.targets[a as usize] = TARGET_STAY;
                spec.targets[b as usize] = TARGET_STAY;
                spec.targets[e_nc as usize] = TARGET_STAY;
                spec.moves[f_nc as usize] = 0;
                spec.spells.pcb_mode = pcb_mode;
                assert!(spec.spells.push_disp(EnemyDisp::new(b, c)));
                assert!(spec.spells.push_disp(EnemyDisp::new(a, b)));
                spec.spells.cat2a_cards[0] = 2; // 2x Stumble
                assert!(spec.spells.push_dur(DurCast::new(SpellId::Shackle, b)));

                let d_st = decl_state(&start, &spec);
                let got_pre = arb_node_inputs_with_base(&d_st, &pre);
                let got_dir = arb_node_inputs(&d_st);
                let expected = arb_decl_inputs(&start, &spec);
                assert_eq!(
                    got_pre, expected,
                    "daisy pcb_mode={pcb_mode}: decl_state+pre != arb_decl_inputs"
                );
                assert_eq!(
                    got_dir, expected,
                    "daisy pcb_mode={pcb_mode}: decl_state direct != arb_decl_inputs"
                );

                // Ground-truth post-displacement board parity via `arb_post_only_scalars`.
                let mut post = s.clone();
                for &disp in spec.spells.disps_slice() {
                    post.displace_enemy_in_place(disp.src as usize, disp.dst as usize);
                }
                let mut st_post = start.clone();
                st_post.ensure_turn_lists();
                st_post.spec = spec;
                st_post.stage = Stage::CardSettlement;
                st_post.set_post(Some(Arc::new(post)));
                let post_ni = arb_node_inputs(&st_post);

                // Exact sc[6..=8] (opp_bb retains b AND c, clears a) and sc[40] (relocated Shield Ward).
                assert_eq!(expected.nscal[6].to_bits(), post_ni.nscal[6].to_bits());
                assert_eq!(expected.nscal[7].to_bits(), post_ni.nscal[7].to_bits());
                assert_eq!(expected.nscal[8].to_bits(), post_ni.nscal[8].to_bits());
                assert_eq!(expected.nscal[40].to_bits(), post_ni.nscal[40].to_bits());
                assert_eq!(expected.nscal[6].to_bits(), (5.0f32 / 6.0).to_bits());
                assert_eq!(expected.nscal[7].to_bits(), (4.0f32 / 6.0).to_bits());
                assert_eq!(expected.nscal[8].to_bits(), (-1.0f32 / 4.0).to_bits());
                // Mana: 5 base - 1 Ward (disp a->b) - 1 Ward (Shackle on relocated Shield at b) = 3.
                assert_eq!(expected.nscal[40].to_bits(), (3.0f32 / 5.0).to_bits());
                assert_eq!(expected.ndur, post_ni.ndur);
                assert_ne!(expected.ndur[b as usize], [0; 4]);

                // Net flags and nfinal on daisy-chain endpoints.
                let disp_mask = NFLAG_ENEMY_DISPLACED_FROM | NFLAG_ENEMY_DISPLACED_TO;
                assert_eq!(expected.nflags[a as usize] & disp_mask, NFLAG_ENEMY_DISPLACED_FROM);
                assert_eq!(expected.nflags[b as usize] & disp_mask, disp_mask);
                assert_eq!(expected.nflags[c as usize] & disp_mask, NFLAG_ENEMY_DISPLACED_TO);
                assert_eq!(expected.nfinal[b as usize], 1 + Unit::ZOMBIE.0);
                assert_eq!(expected.nfinal[c as usize], 1 + Unit::SKELETON.0);
            }
        }

        // ── 2. 2-enemy swap `[a -> x, b -> a, x -> b]` with relocated Shield + EndDurations ──
        {
            let x = c;
            let mut s = MinionsState::with_map_and_bid(0, 0, 0)
                .with_necros([NECRO_BASIC, NECRO_BASIC]);
            s.cells = [0; NUM_CELLS];
            s.pstate = [0; NUM_CELLS];
            s.water = 0;
            s.graveyards = bit(a) | bit(b);
            s.side = 0;
            s.phase = PHASE_ATTACK;
            s.spawn_locked = true;
            s.money = [4, 0];
            s.reinforcements = [[0; NUM_BUYABLE]; 2];
            s.cells[f_nc as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[a as usize] = encode_cell(1, Unit::ZOMBIE);
            s.cells[b as usize] = encode_cell(1, Unit::SKELETON);
            s.cells[e_nc as usize] = encode_cell(1, Unit::NECROMANCER);

            let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 712);
            sp.mana = 5;
            {
                let mut ud = UnitDur::EMPTY;
                ud.apply_spell(&s.stats_for(1, Unit::ZOMBIE), SpellId::Shield);
                sp.unit_durs[a as usize] = ud;
                sp.refresh_has_any_dur();
            }
            {
                let cold = sp.cold_mut();
                cold.hands[0][SpellId::Stumble.index()] = 3;
                cold.hands[0][SpellId::Shackle.index()] = 1;
            }
            s.spells_enabled = true;
            s.spells = Some(Box::new(sp));

            let start = StepState::begin(&s, 812);
            let pre = precompute_arb_base(&start.base);

            for pcb_mode in [0u8, 1u8] {
                let mut spec = TurnSpec::empty();
                spec.targets[a as usize] = TARGET_STAY;
                spec.targets[b as usize] = TARGET_STAY;
                spec.targets[e_nc as usize] = TARGET_STAY;
                spec.moves[f_nc as usize] = 0;
                spec.spells.pcb_mode = pcb_mode;
                assert!(spec.spells.push_disp(EnemyDisp::new(a, x)));
                assert!(spec.spells.push_disp(EnemyDisp::new(b, a)));
                assert!(spec.spells.push_disp(EnemyDisp::new(x, b)));
                spec.spells.cat2a_cards[0] = 3; // 3x Stumble
                assert!(spec.spells.push_dur(DurCast::new(SpellId::Shackle, b)));

                let d_st = decl_state(&start, &spec);
                let got_pre = arb_node_inputs_with_base(&d_st, &pre);
                let got_dir = arb_node_inputs(&d_st);
                let expected = arb_decl_inputs(&start, &spec);
                assert_eq!(
                    got_pre, expected,
                    "swap pcb_mode={pcb_mode}: decl_state+pre != arb_decl_inputs"
                );
                assert_eq!(
                    got_dir, expected,
                    "swap pcb_mode={pcb_mode}: decl_state direct != arb_decl_inputs"
                );

                let mut post = s.clone();
                for &disp in spec.spells.disps_slice() {
                    post.displace_enemy_in_place(disp.src as usize, disp.dst as usize);
                }
                let mut st_post = start.clone();
                st_post.ensure_turn_lists();
                st_post.spec = spec;
                st_post.stage = Stage::CardSettlement;
                st_post.set_post(Some(Arc::new(post)));
                let post_ni = arb_node_inputs(&st_post);

                assert_eq!(expected.nscal[6].to_bits(), post_ni.nscal[6].to_bits());
                assert_eq!(expected.nscal[7].to_bits(), post_ni.nscal[7].to_bits());
                assert_eq!(expected.nscal[8].to_bits(), post_ni.nscal[8].to_bits());
                assert_eq!(expected.nscal[40].to_bits(), post_ni.nscal[40].to_bits());
                assert_eq!(expected.nscal[6].to_bits(), (4.0f32 / 6.0).to_bits());
                assert_eq!(expected.nscal[7].to_bits(), (5.0f32 / 6.0).to_bits());
                assert_eq!(expected.nscal[8].to_bits(), (-2.0f32 / 4.0).to_bits());
                // Mana: 5 base - 2 Ward (2 disps of Shielded Zombie: a->x, x->b) - 1 Ward (Shackle at b) = 2.
                assert_eq!(expected.nscal[40].to_bits(), (2.0f32 / 5.0).to_bits());
                assert_eq!(expected.ndur, post_ni.ndur);
                assert_ne!(expected.ndur[b as usize], [0; 4]);

                // Both a and b carry FROM|TO; intermediate x carries neither; nfinal holds swapped units.
                let disp_mask = NFLAG_ENEMY_DISPLACED_FROM | NFLAG_ENEMY_DISPLACED_TO;
                assert_eq!(expected.nflags[a as usize] & disp_mask, disp_mask);
                assert_eq!(expected.nflags[b as usize] & disp_mask, disp_mask);
                assert_eq!(expected.nflags[x as usize] & disp_mask, 0);
                assert_eq!(expected.nfinal[a as usize], 1 + Unit::SKELETON.0);
                assert_eq!(expected.nfinal[b as usize], 1 + Unit::ZOMBIE.0);
                assert_eq!(expected.nfinal[x as usize], 0);
            }
        }

        // ── 3. `opp_necro` daisy-chain `[nb -> nc, na -> nb]` with `na < nb < nc` ──
        {
            let fn0 = idx(0, 0);
            let na = idx(1, 0);
            let nb = idx(2, 0);
            let nc = idx(2, 1);
            assert!(na < nb && nb < nc);

            let mut s = MinionsState::with_map_and_bid(0, 0, 0)
                .with_necros([NECRO_BASIC, NECRO_BASIC]);
            s.cells = [0; NUM_CELLS];
            s.pstate = [0; NUM_CELLS];
            s.water = 0;
            s.graveyards = 0;
            s.side = 0;
            s.phase = PHASE_ATTACK;
            s.spawn_locked = true;
            s.money = [4, 0];
            s.reinforcements = [[0; NUM_BUYABLE]; 2];
            s.cells[fn0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[na as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[nb as usize] = encode_cell(1, Unit::ZOMBIE);

            let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 713);
            sp.mana = 3;
            sp.cold_mut().hands[0][SpellId::Stumble.index()] = 2;
            s.spells_enabled = true;
            s.spells = Some(Box::new(sp));

            let start = StepState::begin(&s, 813);
            let pre = precompute_arb_base(&start.base);

            for pcb_mode in [0u8, 1u8] {
                let mut spec = TurnSpec::empty();
                spec.targets[na as usize] = TARGET_STAY;
                spec.targets[nb as usize] = TARGET_STAY;
                spec.moves[fn0 as usize] = 0;
                spec.spells.pcb_mode = pcb_mode;
                assert!(spec.spells.push_disp(EnemyDisp::new(nb, nc)));
                assert!(spec.spells.push_disp(EnemyDisp::new(na, nb)));
                spec.spells.cat2a_cards[0] = 2;

                let d_st = decl_state(&start, &spec);
                let got_pre = arb_node_inputs_with_base(&d_st, &pre);
                let got_dir = arb_node_inputs(&d_st);
                let expected = arb_decl_inputs(&start, &spec);
                assert_eq!(
                    got_pre, expected,
                    "opp_necro daisy pcb_mode={pcb_mode}: decl_state+pre != arb_decl_inputs"
                );
                assert_eq!(
                    got_dir, expected,
                    "opp_necro daisy pcb_mode={pcb_mode}: decl_state direct != arb_decl_inputs"
                );

                let mut post = s.clone();
                for &disp in spec.spells.disps_slice() {
                    post.displace_enemy_in_place(disp.src as usize, disp.dst as usize);
                }
                let mut st_post = start.clone();
                st_post.ensure_turn_lists();
                st_post.spec = spec;
                st_post.stage = Stage::CardSettlement;
                st_post.set_post(Some(Arc::new(post)));
                let post_ni = arb_node_inputs(&st_post);

                assert_eq!(expected.nscal[6].to_bits(), post_ni.nscal[6].to_bits());
                assert_eq!(expected.nscal[7].to_bits(), post_ni.nscal[7].to_bits());
                assert_eq!(expected.nscal[6].to_bits(), (2.0f32 / 6.0).to_bits());
                // opp_necro ends at rim hex `nb=(2,0)` (4 neighbors, 1 occupied by Zombie at nc) => 3/6.
                assert_eq!(expected.nscal[7].to_bits(), (3.0f32 / 6.0).to_bits());
            }
        }
    }
}

#[cfg(test)]
mod stage2_kpack_v2_tests {
    use super::{
        arb_decl_inputs, arb_node_inputs, arb_node_inputs_with_base, decl_state, kid_slot_src_dst,
        net_slot_for, pack_k_pack_v2, precompute_arb_base, END_DUR_DONE_SLOT, END_DUR_DRAIN_SLOT,
        EXILE_SLOT_ARB, MOVE_OFF, NET_SLOTS_ARB_K104, NET_SLOTS_ARB_K108, NFLAG_DECIDED,
        NFLAG_SPAWNED, PICK_NECRO_OFF, POST_MOVE_REPO1_SLOT, POST_MOVE_REPO2_SLOT,
        POST_PORTAL_SWAP_SLOT, SETTLE_ALT_CARD_SLOT, SETTLE_DISCARD_SPELL_SLOT,
        SETTLE_PICK_OFFER_SLOT, SETTLE_SKIP_MANA_WELL_SLOT, SETTLE_USE_MANA_WELL_SLOT, SPAWN_OFF,
        SPAWN_RAISE_ZOMBIE_SLOT,
    };
    use crate::game::{encode_cell, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, NO_CELL, NUM_CELLS};
    use crate::post_cat3::{PORTAL_DONE_CHOICE, POST_MOVE_EXILE_DST, SPAWN_RAISE_ZOMBIE_CHOICE};
    use crate::spells::{encode_rdur_cell_with_terrain, SpellId, SpellState, UnitDur, FULL_46_SPELL_MASK};
    use crate::steps::{
        Stage, StepState, CS_DISP_BASE_CHOICE, CS_DONE_CHOICE, CS_DOOM_CHOICE,
        CS_NORMALIZE_CHOICE, CS_RELOCATE_BASE_CHOICE, END_DUR_DONE_CHOICE, END_DUR_DRAIN_CHOICE,
        PCB_DONE_CHOICE, PCB_NECRO_BASE_CHOICE, SETTLE_ALT_CARD_CHOICE, SETTLE_DISCARD_CHOICE,
        SETTLE_PICK_OFFER_CHOICE, SETTLE_SKIP_OR_RANDOM_CHOICE, SETTLE_USE_WELL_CHOICE,
    };
    use crate::turn::{move_dest_opt, MOVE_EXILE, TARGET_KILL, TARGET_STAY};
    use crate::units::{Unit, NECRO_BASIC, NUM_BUYABLE};

    #[test]
    fn kid_slot_src_dst_all_stages_and_pack_roundtrip() {
        let g_cell = NUM_CELLS as u8;
        let mut s = MinionsState::with_map_and_bid(0, 0, 0)
            .with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.graveyards = 0;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.money = [10, 10];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        let c_orig = idx(3, 3) as u8;
        let c_enemy = idx(3, 5) as u8;
        let c_far = idx(0, 0) as u8;
        s.cells[c_orig as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[c_enemy as usize] = encode_cell(1, Unit::NECROMANCER);

        let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 123);
        sp.mana = 5;
        sp.cold_mut().hands[0][SpellId::Reposition.index()] = 2;
        sp.cold_mut().hands[0][SpellId::Portal.index()] = 1;
        sp.cold_mut().hands[0][SpellId::RaiseZombie.index()] = 1;
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));

        let mut node = StepState::begin(&s, 77);

        // 1. Fates
        node.stage = Stage::Fates;
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_enemy, TARGET_STAY),
            (0, c_enemy, c_enemy)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_enemy, TARGET_KILL),
            (1, c_enemy, c_enemy)
        );

        // 2. Moves: stay (offset 0), step k=1, exile
        node.stage = Stage::Moves;
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, 0),
            (MOVE_OFF as u8, c_orig, c_orig)
        );
        let d1 = move_dest_opt(c_orig as usize, 1).unwrap() as u8;
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, 1),
            ((MOVE_OFF + 1) as u8, c_orig, d1)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, MOVE_EXILE),
            (EXILE_SLOT_ARB as u8, c_orig, c_orig)
        );

        // 3. Spawns: skip (0), Zombie (1), roster slot 0 (2), RaiseZombie (26 -> slot 107)
        node.stage = Stage::Spawns;
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, 0),
            (SPAWN_OFF as u8, c_orig, c_orig)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, 1),
            ((SPAWN_OFF + 1) as u8, c_orig, c_orig)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, SPAWN_RAISE_ZOMBIE_CHOICE),
            (SPAWN_RAISE_ZOMBIE_SLOT as u8, c_orig, c_orig)
        );
        // k104 fallback maps RaiseZombie back to Zombie slot (41)
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K104, &node, c_orig, SPAWN_RAISE_ZOMBIE_CHOICE),
            ((SPAWN_OFF + 1) as u8, c_orig, c_orig)
        );

        // 4. CombatSpells: Done, Normalize, Relocate, Doom (choice 6 -> slot 103, NOT disp!), Disp (choice 7 -> k=1, slot 4)
        node.stage = Stage::CombatSpells;
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, 0, CS_DONE_CHOICE),
            (END_DUR_DONE_SLOT as u8, 0, 0)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, NO_CELL, CS_DONE_CHOICE),
            (END_DUR_DONE_SLOT as u8, g_cell, 0)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, CS_NORMALIZE_CHOICE),
            (98, c_orig, c_orig)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, CS_RELOCATE_BASE_CHOICE),
            (99, c_orig, c_orig)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_enemy, CS_DOOM_CHOICE),
            (103, c_enemy, c_enemy)
        );
        let disp_dst = move_dest_opt(c_enemy as usize, 1).unwrap() as u8;
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_enemy, CS_DISP_BASE_CHOICE + 1),
            ((MOVE_OFF + 1) as u8, c_enemy, disp_dst)
        );

        // 5. PostCombatBoard: Done, spawn, necro move
        node.stage = Stage::PostCombatBoard;
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, 0, PCB_DONE_CHOICE),
            (END_DUR_DONE_SLOT as u8, 0, 0)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, 1),
            ((SPAWN_OFF + 1) as u8, c_orig, c_orig)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, PCB_NECRO_BASE_CHOICE + 1),
            ((MOVE_OFF + 1) as u8, c_orig, d1)
        );

        // 6. PostMoves (both fallback without post_cat3 and real Wave-6 PostCat3State)
        node.stage = Stage::PostMoves;
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, POST_MOVE_EXILE_DST),
            (EXILE_SLOT_ARB as u8, c_orig, c_orig)
        );
        // Cell 37 (== MOVE_EXILE) must be treated as hex cell 37 in PostMoves, NEVER as exile!
        if (MOVE_EXILE as usize) < NUM_CELLS {
            let (sl37, src37, dst37) =
                kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, MOVE_EXILE);
            assert_eq!(src37, c_orig);
            assert_eq!(dst37, MOVE_EXILE);
            assert_ne!(sl37, EXILE_SLOT_ARB as u8);
        }
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, d1),
            ((MOVE_OFF + 1) as u8, c_orig, d1)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, c_far),
            (POST_MOVE_REPO1_SLOT as u8, c_orig, c_far)
        );
        // k104 fallback clamps 104 -> MOVE_OFF (3)
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K104, &node, c_orig, c_far),
            (MOVE_OFF as u8, c_orig, c_far)
        );

        // 7. PostPortal: Done -> (75, g_cell, 0); swap (c1, c2) -> (106, c1, c2)
        node.stage = Stage::PostPortal;
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, 0, PORTAL_DONE_CHOICE),
            (END_DUR_DONE_SLOT as u8, g_cell, 0)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, c_far),
            (POST_PORTAL_SWAP_SLOT as u8, c_orig, c_far)
        );

        // 8. EndDurations & CardSettlement & PickNecro
        node.stage = Stage::EndDurations;
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, 0, END_DUR_DONE_CHOICE),
            (END_DUR_DONE_SLOT as u8, 0, 0)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, 0, END_DUR_DRAIN_CHOICE),
            (END_DUR_DRAIN_SLOT as u8, 0, 0)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, c_orig, 1),
            (76, c_orig, c_orig)
        );

        node.stage = Stage::CardSettlement;
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, 0, SETTLE_USE_WELL_CHOICE),
            (SETTLE_USE_MANA_WELL_SLOT as u8, 0, 0)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, 0, SETTLE_SKIP_OR_RANDOM_CHOICE),
            (SETTLE_SKIP_MANA_WELL_SLOT as u8, 0, 0)
        );
        let spell_id = SpellId::Reposition.index() as u8;
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, spell_id, SETTLE_DISCARD_CHOICE),
            (SETTLE_DISCARD_SPELL_SLOT as u8, spell_id, spell_id)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, spell_id, SETTLE_PICK_OFFER_CHOICE),
            (SETTLE_PICK_OFFER_SLOT as u8, spell_id, spell_id)
        );
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, spell_id, SETTLE_ALT_CARD_CHOICE),
            (SETTLE_ALT_CARD_SLOT as u8, spell_id, spell_id)
        );

        node.stage = Stage::PickNecro;
        assert_eq!(
            kid_slot_src_dst(NET_SLOTS_ARB_K108, &node, 0, 2),
            ((PICK_NECRO_OFF + 2) as u8, 0, 2_u8.min(0))
        );

        // 9. Verify real Wave-6 PostMoves 2-card Reposition chain -> slot 105 (on non-Necro Zombie)!
        let mut s_w6 = MinionsState::with_bid(0).with_spells_wave6(42);
        s_w6.cells.fill(0);
        s_w6.pstate.fill(0);
        s_w6.water = 0;
        let my_n = idx(0, 0) as u8;
        let my_z = idx(2, 2) as u8;
        let opp_n = idx(5, 5) as u8;
        s_w6.cells[my_n as usize] = encode_cell(0, Unit::NECROMANCER);
        s_w6.cells[my_z as usize] = encode_cell(0, Unit::ZOMBIE);
        s_w6.cells[opp_n as usize] = encode_cell(1, Unit::NECROMANCER);
        if let Some(sp6) = s_w6.spells.as_deref_mut() {
            sp6.mana = 6;
            sp6.cold_mut().hands[0] = [0; 46];
            sp6.cold_mut().hands[0][SpellId::Reposition.index()] = 2;
        }
        let mut st6 = StepState::begin(&s_w6, 99);
        // Step through Fates (STAY) -> Moves (stay = 0) -> CombatSpells (DONE) -> PostMoves
        let mut guard = 0usize;
        while st6.stage != Stage::PostMoves && st6.stage != Stage::Terminal && guard < 32 {
            guard += 1;
            let next = match st6.stage {
                Stage::Fates => st6.child(TARGET_STAY),
                Stage::Moves => st6.child(0),
                Stage::CombatSpells => st6.spell_child(CS_DONE_CHOICE, 0),
                _ => break,
            };
            st6 = next;
        }
        assert_eq!(st6.stage, Stage::PostMoves, "must reach Stage::PostMoves");
        // Advance until current PostMoves variable is `my_z` (non-Necro Zombie)
        if st6.friends[st6.idx] != my_z {
            let cur = st6.friends[st6.idx];
            st6 = st6.child(cur);
        }
        assert_eq!(st6.stage, Stage::PostMoves);
        assert_eq!(st6.friends[st6.idx], my_z);
        let opts = st6.options();
        let mut saw_repo1 = false;
        let mut saw_repo2 = false;
        for &dst in &opts {
            let (sl, src, d) = kid_slot_src_dst(NET_SLOTS_ARB_K108, &st6, my_z, dst);
            assert_eq!(src, my_z);
            if dst == POST_MOVE_EXILE_DST {
                assert_eq!(d, my_z);
                assert_eq!(sl, EXILE_SLOT_ARB as u8);
            } else {
                assert_eq!(d, dst);
                if sl == POST_MOVE_REPO1_SLOT as u8 {
                    saw_repo1 = true;
                } else if sl == POST_MOVE_REPO2_SLOT as u8 {
                    saw_repo2 = true;
                }
            }
        }
        assert!(saw_repo1, "expected 1-Reposition option -> slot 104");
        assert!(saw_repo2, "expected 2-Reposition chain option -> slot 105");

        // 10. pack_k_pack_v2 exact 31-bit round-trip across boundary values
        let cases = [
            (0usize, 0u8, 0u8, 0u8),
            (1, POST_MOVE_REPO1_SLOT as u8, c_orig, c_far),
            (17, POST_MOVE_REPO2_SLOT as u8, c_orig, c_far),
            (511, POST_PORTAL_SWAP_SLOT as u8, c_orig, c_far),
            (1023, END_DUR_DONE_SLOT as u8, g_cell, 0),
            (1023, SPAWN_RAISE_ZOMBIE_SLOT as u8, (NUM_CELLS - 1) as u8, (NUM_CELLS - 1) as u8),
        ];
        for (row, slot, src, dst) in cases {
            let pk = pack_k_pack_v2(row, slot, src, dst);
            assert!(pk >= 0, "k_pack_v2 must be non-negative i32");
            assert_eq!((pk >> 21) as usize, row);
            assert_eq!(((pk >> 14) & 0x7F) as u8, slot);
            assert_eq!(((pk >> 7) & 0x7F) as u8, src);
            assert_eq!((pk & 0x7F) as u8, dst);
        }
        assert_eq!(
            net_slot_for(NET_SLOTS_ARB_K108, Stage::Spawns, SPAWN_RAISE_ZOMBIE_CHOICE),
            SPAWN_RAISE_ZOMBIE_SLOT as u8
        );
    }

    #[test]
    fn c2_pcb_mode_2_postmoves_spawns_portal_raise_zombie_and_end_dur_parity() {
        // Build a Wave-6 board exercising every C2 scenario under `pcb_mode == 2`:
        // 1. Friendly Skeleton moves in combat to kill an adjacent enemy Ghost (combat_dst != orig).
        // 2. Friendly Zombie moves via `Reposition` (`cat3_moves`) in `Stage::PostMoves`.
        // 3. Free `$0` `RaiseZombie` spawn in `Stage::Spawns` (`money[0]` and `reinf[0][0]` unchanged).
        // 4. `Portal` swaps two friendly non-Necro units in `Stage::PostPortal`.
        // 5. `Shield` in `Stage::EndDurations` targets the post-portal swapped unit (`ndur` populated).
        // Verify live `arb_node_inputs` at every stage AND bit-exact `decl_state == arb_decl_inputs`!
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.graveyards = 0;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.money = [5, 2];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.reinforcements[0][0] = 1; // 1 Zombie in reinf — free RaiseZombie must NOT consume it!
        let c_necro = idx(0, 0) as u8;
        let c_sk_orig = idx(2, 2) as u8;
        let c_enemy_gh = idx(3, 2) as u8; // 1 HP Ghost killed by Skeleton (atk=2)
        let c_z_orig = idx(0, 2) as u8;
        let c_opp_n = idx(6, 6) as u8;
        s.cells[c_necro as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[c_sk_orig as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[c_z_orig as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[c_enemy_gh as usize] = encode_cell(1, Unit::GHOST);
        s.cells[c_opp_n as usize] = encode_cell(1, Unit::NECROMANCER);

        let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 0xC200);
        sp.mana = 6;
        {
            let c = sp.cold_mut();
            c.hands[0][SpellId::Reposition.index()] = 1;
            c.hands[0][SpellId::RaiseZombie.index()] = 1;
            c.hands[0][SpellId::Portal.index()] = 1;
            c.hands[0][SpellId::Shield.index()] = 1;
        }
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));

        let root = StepState::begin(&s, 202);
        let pre = precompute_arb_base(&root.base);
        let mut st = root.clone();

        // 1. Fates: KILL enemy Ghost at c_enemy_gh, STAY opp Necro
        while st.stage == Stage::Fates {
            let cur = st.undecided()[0];
            let ch = if cur == c_enemy_gh {
                TARGET_KILL
            } else {
                TARGET_STAY
            };
            st = st.child(ch);
        }
        // 2. Moves: move Skeleton onto c_enemy_gh (or adjacent combat hex), others stay if asked
        while st.stage == Stage::Moves {
            let cur = st.undecided()[0];
            let opts = st.options();
            let ch = if cur == c_sk_orig {
                opts.iter()
                    .copied()
                    .find(|&k| {
                        k != 0
                            && k != MOVE_EXILE
                            && move_dest_opt(cur as usize, k)
                                .is_some_and(|d| d as u8 != cur)
                    })
                    .unwrap_or(opts[0])
            } else {
                opts.iter().copied().find(|&k| k == 0).unwrap_or(opts[0])
            };
            st = st.child(ch);
        }
        if st.stage == Stage::CombatSpells {
            st = st.spell_child(CS_DONE_CHOICE, 0);
        }
        assert_eq!(st.stage, Stage::PostMoves, "must reach Stage::PostMoves");
        assert_eq!(st.spec.spells.pcb_mode, 2);

        // Locate where the combat-moved Skeleton landed on s_cs
        let s_cs = st.post().expect("s_cs present in PostMoves");
        let sk_scs = (0..NUM_CELLS)
            .find(|&c| s_cs.cells[c] == encode_cell(0, Unit::SKELETON))
            .expect("Skeleton present on s_cs") as u8;
        let p3_init = st.post_cat3().expect("post_cat3 present");
        let ni_pm0 = arb_node_inputs(&st);
        // At PostMoves idx==0, undecided movers MUST NOT have NFLAG_DECIDED, AND must still
        // appear at their `s_cs` cell in `nfinal` (critical for combat-moved Skeleton at `sk_scs`!).
        for &mv in &st.friends {
            assert_eq!(
                ni_pm0.nflags[mv as usize] & NFLAG_DECIDED,
                0,
                "undecided PostMoves mover {mv} must not have NFLAG_DECIDED at idx==0"
            );
            assert_eq!(
                ni_pm0.nfinal[mv as usize], s_cs.cells[mv as usize],
                "undecided PostMoves mover {mv} must expose its s_cs unit in nfinal"
            );
        }
        assert_eq!(
            ni_pm0.nfinal[sk_scs as usize],
            encode_cell(0, Unit::SKELETON),
            "combat-moved Skeleton at sk_scs must be visible in nfinal during PostMoves"
        );
        // Any non-mover friendly unit on s_cs (e.g. combat-moved Skeleton if immovable in PostMoves)
        // must appear in nfinal with NFLAG_DECIDED.
        if (p3_init.mover_origs_bb & (1u128 << sk_scs)) == 0 {
            assert_eq!(ni_pm0.nfinal[sk_scs as usize], encode_cell(0, Unit::SKELETON));
            assert_ne!(ni_pm0.nflags[sk_scs as usize] & NFLAG_DECIDED, 0);
        }

        // 3. PostMoves: Reposition Zombie `c_z_orig` to a far hex (cat3_moves!), others stay.
        let mut z_dst = c_z_orig;
        while st.stage == Stage::PostMoves {
            let cur = st.friends[st.idx];
            let opts = st.options();
            let pick = if cur == c_z_orig {
                let far = opts
                    .iter()
                    .copied()
                    .find(|&d| {
                        d != POST_MOVE_EXILE_DST
                            && d != cur
                            && st.post_move_option_slot(cur, d) == POST_MOVE_REPO1_SLOT as u8
                    })
                    .expect("expected 1-Reposition move for Zombie");
                z_dst = far;
                far
            } else {
                cur
            };
            st = st.child(pick);
            if st.stage == Stage::PostMoves && cur == c_z_orig {
                let ni_mid = arb_node_inputs(&st);
                assert_ne!(
                    ni_mid.nflags[c_z_orig as usize] & NFLAG_DECIDED,
                    0,
                    "committed PostMoves mover must be marked NFLAG_DECIDED"
                );
                assert_eq!(
                    ni_mid.nfinal[z_dst as usize],
                    encode_cell(0, Unit::ZOMBIE),
                    "committed PostMoves Reposition destination must appear in nfinal"
                );
            }
        }
        assert_ne!(z_dst, c_z_orig);
        assert_eq!(st.stage, Stage::Spawns, "must reach Stage::Spawns");

        // At Stage::Spawns, BOTH combat-moved Skeleton AND Reposition-moved Zombie MUST be in nfinal!
        let ni_sp0 = arb_node_inputs(&st);
        assert_eq!(
            ni_sp0.nfinal[sk_scs as usize],
            encode_cell(0, Unit::SKELETON),
            "Stage::Spawns must NOT drop combat-moved Skeleton from nfinal"
        );
        assert_eq!(
            ni_sp0.nfinal[z_dst as usize],
            encode_cell(0, Unit::ZOMBIE),
            "Stage::Spawns must show Reposition-moved Zombie at z_dst in nfinal"
        );

        // 4. Spawns: cast free `$0` RaiseZombie on first eligible spawn cell, skip the rest.
        let mut rz_cell = NO_CELL;
        while st.stage == Stage::Spawns {
            let cur = st.undecided()[0];
            let opts = st.options();
            let ch = if rz_cell == NO_CELL && opts.contains(&SPAWN_RAISE_ZOMBIE_CHOICE) {
                rz_cell = cur;
                SPAWN_RAISE_ZOMBIE_CHOICE
            } else {
                0
            };
            st = st.child(ch);
        }
        assert_ne!(rz_cell, NO_CELL, "must cast free RaiseZombie in Stage::Spawns");
        assert_eq!(st.stage, Stage::PostPortal, "must reach Stage::PostPortal");

        // 5. PostPortal: swap Skeleton (`sk_scs`) and Repositioned Zombie (`z_dst`), then DONE.
        let p_opts = st.spell_options();
        let (p_ch, p_cell) = p_opts
            .iter()
            .copied()
            .find(|&(ch, cell)| {
                ch != PORTAL_DONE_CHOICE
                    && ((cell == sk_scs && ch == z_dst) || (cell == z_dst && ch == sk_scs))
            })
            .expect("expected Portal swap between Skeleton and Repositioned Zombie");
        st = st.spell_child(p_ch, p_cell);
        if st.stage == Stage::PostPortal {
            st = st.spell_child(PORTAL_DONE_CHOICE, 0);
        }
        assert_eq!(st.stage, Stage::EndDurations, "must reach Stage::EndDurations");

        // After Portal swap, Skeleton is now at `z_dst` and Zombie is at `sk_scs`!
        let ni_ed0 = arb_node_inputs(&st);
        assert_eq!(ni_ed0.nfinal[z_dst as usize], encode_cell(0, Unit::SKELETON));
        assert_eq!(ni_ed0.nfinal[sk_scs as usize], encode_cell(0, Unit::ZOMBIE));
        assert_eq!(ni_ed0.nfinal[rz_cell as usize], encode_cell(0, Unit::ZOMBIE));
        assert_ne!(ni_ed0.nflags[rz_cell as usize] & NFLAG_SPAWNED, 0);
        // Free RaiseZombie must NOT charge $2 from money[0] (=5) or consume reinf[0][0] (=1)!
        assert!((ni_ed0.nscal[0] - 0.5).abs() < 1e-6, "money[0] must remain 5 (got {})", ni_ed0.nscal[0]);
        assert!((ni_ed0.nscal[2] - 1.0).abs() < 1e-6, "reinf[0][0] must remain 1 (got {})", ni_ed0.nscal[2]);

        // 6. EndDurations: cast Shield (choice=1) on the post-portal Skeleton at `z_dst`, then DONE!
        let sh_ch = 1u8; // Shield
        st = st.spell_child(sh_ch, z_dst);
        if st.stage == Stage::EndDurations {
            st = st.spell_child(END_DUR_DONE_CHOICE, 0);
        }
        while st.stage == Stage::CardSettlement {
            let opts = st.spell_options();
            let &(ch, cell) = opts.first().expect("settlement opt");
            st = st.spell_child(ch, cell);
        }
        assert!(!st.invalid && st.flipped, "must settle to valid next-turn sink");
        let spec = st.done();
        assert_eq!(spec.spells.pcb_mode, 2);
        assert!(!spec.spells.cat3_moves_slice().is_empty());
        assert!(!spec.spells.portals_slice().is_empty());
        assert_eq!(spec.spells.raise_zombies_slice(), &[rz_cell]);

        // 7. Terminal declaration parity: `decl_state + pre == decl_state direct == arb_decl_inputs`,
        //    with exact post-portal `nfinal`, free `$0` RaiseZombie `nscal[0]`/`nscal[2]`, and Shield `ndur`!
        let d_st = decl_state(&root, spec);
        let got_pre = arb_node_inputs_with_base(&d_st, &pre);
        let got_dir = arb_node_inputs(&d_st);
        let expected = arb_decl_inputs(&root, spec);
        assert_eq!(got_pre, expected, "pcb_mode=2: decl_state+pre != arb_decl_inputs");
        assert_eq!(got_dir, expected, "pcb_mode=2: decl_state direct != arb_decl_inputs");
        assert_eq!(expected.nfinal[z_dst as usize], encode_cell(0, Unit::SKELETON));
        assert_eq!(expected.nfinal[sk_scs as usize], encode_cell(0, Unit::ZOMBIE));
        assert_eq!(expected.nfinal[rz_cell as usize], encode_cell(0, Unit::ZOMBIE));
        assert!(
            (expected.nscal[0] - 0.5).abs() < 1e-6,
            "decl_state must NOT charge $2 for free RaiseZombie (sc[0]={})",
            expected.nscal[0]
        );
        assert!(
            (expected.nscal[2] - 1.0).abs() < 1e-6,
            "decl_state must NOT consume Zombie reinf for free RaiseZombie (sc[2]={})",
            expected.nscal[2]
        );
        let mut sh_dur = UnitDur::EMPTY;
        let sk_stats = s.stats_for(0, Unit::SKELETON);
        sh_dur.apply_spell(&sk_stats, SpellId::Shield);
        assert_eq!(
            expected.ndur[z_dst as usize],
            encode_rdur_cell_with_terrain(Some(&sk_stats), &sh_dur, None, false),
            "Shield on post-portal swapped Skeleton at z_dst must populate ndur[z_dst]"
        );
    }
}
