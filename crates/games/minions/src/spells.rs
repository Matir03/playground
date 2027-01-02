//! Core Spell Era data structures, 46-spell taxonomy, EOT duration arithmetic,
//! hot/cold copy-on-write [`SpellState`], zero-leak [`ObservableSpellView`],
//! PIMC posterior determinizer, and [`SpellTurnSpec`] with exact `Phi` legality
//! and canonical optimal realization order.
//!
//! Strict alignment with:
//! - `proofs/MinionsRealize/MinionsRealize/SpellPipelineComplete.lean` (46-ID order)
//! - `minions-python/minions/rules/{spells.py, game.py, units.py}`
//! - Wave 1 (`s50/k98/d16`, 12/46 spells: Cat 4a `27..=36`, Cat 4b `37`, Cat 4d `44`).

use std::fmt::{Display, Formatter, Result as FmtResult};
use std::hash::{Hash, Hasher};
use std::mem::{align_of, replace, size_of, swap};
use std::ptr::{addr_of_mut, copy_nonoverlapping, write as ptr_write};
use std::slice::Iter;
use std::sync::Arc;

use anyhow::{bail, Result};

use crate::bitboard::{bit, Bb};
use crate::game::MinionsMove;
use crate::map::{rot, rot_bb, NO_CELL, NUM_CELLS};
use crate::units::{Attack, TerrainKind, UnitStats, NUM_TERRAINS};

/// Total number of canonical Minions spells in the taxonomy (`0..46`).
pub const NUM_SPELLS: usize = 46;

/// Active spell bitmask for Wave 1 (12 spells):
/// Cat 4a (`27..=36`), Cat 4b (`37` = `drain`), and Cat 4d (`44` = `mana_well`).
/// Deck size: `10 (shield) + 11 * 2 = 32` cards.
pub const WAVE1_SPELL_MASK: u64 = (((1u64 << 11) - 1) << 27) | (1u64 << 44);

/// Category 3 spell bitmask (7 spells, bits `20..=26`):
/// Cat 3a (`Reposition=20`, `Portal=21`, `Retreat=22`) and
/// Cat 3b (`Spawn=23`, `LesserSpawn=24`, `Farspawn=25`, `RaiseZombie=26`).
/// Deck size: `10 (reposition) + 6 * 2 = 22` cards.
pub const CAT3_SPELL_MASK: u64 = ((1u64 << 7) - 1) << 20;

/// Active spell bitmask for Wave 2 (19 spells = 12 Wave 1 + 7 Cat 3).
/// Deck size: `32 + 22 = 54` cards.
pub const WAVE2_SPELL_MASK: u64 = WAVE1_SPELL_MASK | CAT3_SPELL_MASK;

/// Category 2b terrain spell bitmask (6 spells, bits `14..=19`):
/// `Normalize=14`, `Firestorm=15`, `Earthquake=16`, `Flood=17`, `Whirlwind=18`, `Terraform=19`.
/// Deck size: `6 * 2 = 12` cards.
pub const CAT2B_SPELL_MASK: u64 = ((1u64 << 6) - 1) << 14;

/// `Blockade` spell bitmask (1 spell, bit `43`, `2` cards).
pub const BLOCKADE_SPELL_MASK: u64 = 1u64 << 43;

/// Active spell bitmask for Wave 3 (26 spells = 19 Wave 2 + 6 Cat 2b + Blockade).
/// Deck size: `54 + 14 = 68` cards.
pub const WAVE3_SPELL_MASK: u64 = WAVE2_SPELL_MASK | CAT2B_SPELL_MASK | BLOCKADE_SPELL_MASK;

/// Category 1 offensive combat spell bitmask (8 spells, bits `0..=7`):
/// Cat 1a (`Fester=0`, `Dismember=1`, `Unsummon=2`),
/// Cat 1b (`CriticalHit=3`), and
/// Cat 1c (`Cleave=4`, `Sunder=5`, `IntoTheVoid=6`, `UnholyMight=7`).
/// Deck size: `10 + 2 + 10 + 5 * 2 = 32` cards.
pub const CAT1_SPELL_MASK: u64 = (1u64 << 8) - 1;

/// Wave-4 newly added spell bitmask (9 spells = 8 Cat 1 + `Repeat=45`, `34` cards).
pub const WAVE4_ADDED_MASK: u64 = CAT1_SPELL_MASK | (1u64 << (SpellId::Repeat as u8));

/// Active spell bitmask for Wave 4 (35 spells = 26 Wave 3 + 8 Cat 1 + `Repeat`).
/// Deck size: `68 + 34 = 102` cards.
pub const WAVE4_SPELL_MASK: u64 = WAVE3_SPELL_MASK | WAVE4_ADDED_MASK;

/// Wave-5 newly added spell bitmask (6 spells, `12` cards):
/// `ImpendingDoom=13`, `Taunt=38`, `Sticky=39`, `Absorb=40`, `Undying=41`, `SoulCatcher=42`.
pub const WAVE5_ONLY_SPELL_MASK: u64 = (1u64 << 13) | (((1u64 << 5) - 1) << 38);

/// Active spell bitmask for Wave 5 (41 spells = 35 Wave 4 + 6 Wave 5).
/// Deck size: `102 + 12 = 114` cards.
pub const WAVE5_SPELL_MASK: u64 = WAVE4_SPELL_MASK | WAVE5_ONLY_SPELL_MASK;

/// Category 2a mid-turn enemy displacement spell bitmask (5 spells, bits `8..=12`):
/// `Stumble=8`, `DoubleStumble=9`, `ForceBack=10`, `WildCard=11`, `Trap=12`.
/// Deck size: `10 (stumble) + 4 * 2 = 18` cards.
pub const CAT2A_SPELL_MASK: u64 = ((1u64 << 5) - 1) << 8;

/// Active spell bitmask covering all 46 taxonomy spells (`132` cards total).
pub const FULL_46_SPELL_MASK: u64 = (1u64 << NUM_SPELLS) - 1;

/// Active spell bitmask for Wave 6 (Full 46 spells = 41 Wave 5 + 5 Cat 2a, `132` cards total).
pub const WAVE6_SPELL_MASK: u64 = FULL_46_SPELL_MASK;

/// Highest supported Spell Era wave (`6` = Full 46 taxonomy spells / `132` cards).
pub const MAX_SPELLS_WAVE: u8 = 6;

/// Active spell bitmask for Spell Era `wave` (`0` = off / `0`, `1..=6` = `WAVE1..=WAVE6`),
/// or `None` if `wave > MAX_SPELLS_WAVE`.
#[inline]
pub const fn try_spell_mask_for_wave(wave: u8) -> Option<u64> {
    match wave {
        0 => Some(0),
        1 => Some(WAVE1_SPELL_MASK),
        2 => Some(WAVE2_SPELL_MASK),
        3 => Some(WAVE3_SPELL_MASK),
        4 => Some(WAVE4_SPELL_MASK),
        5 => Some(WAVE5_SPELL_MASK),
        6 => Some(WAVE6_SPELL_MASK),
        _ => None,
    }
}

/// Active spell bitmask for Spell Era `wave` (`0` = off / `0`, `1..=6` = `WAVE1..=WAVE6`).
///
/// # Panics
/// Panics if `wave > MAX_SPELLS_WAVE`.
#[inline]
pub const fn spell_mask_for_wave(wave: u8) -> u64 {
    match try_spell_mask_for_wave(wave) {
        Some(mask) => mask,
        None => panic!("unsupported spells wave (expected 0..=6)"),
    }
}

const _: () = assert!(
    (WAVE5_SPELL_MASK | CAT2A_SPELL_MASK) == FULL_46_SPELL_MASK
        && (WAVE5_SPELL_MASK & CAT2A_SPELL_MASK) == 0
        && FULL_46_SPELL_MASK == (1u64 << NUM_SPELLS) - 1
);

/// Sentinel `target2` value for `MinionsMove::CastSpell2 { spell: WildCard, .. }` choosing
/// the `+1` direct damage mode (preserved untouched by `MinionsMove::rotated()`).
pub const WILD_CARD_MODE_DAMAGE: u8 = 0xFE;

/// Sentinel `target2` value for `MinionsMove::CastSpell2 { spell: WildCard, .. }` choosing
/// the `*` unsummon mode (preserved untouched by `MinionsMove::rotated()`).
pub const WILD_CARD_MODE_UNSUMMON: u8 = 0xFD;

/// Maximum duration casts tracked in one [`SpellTurnSpec`].
pub const MAX_DUR_CASTS: usize = 16;

/// Maximum voluntary non-cantrip discards tracked in one [`SpellTurnSpec`].
pub const MAX_VOLUNTARY_DISCARDS: usize = 8;

/// Maximum concurrent turn-local single-use spawn grants (`LesserSpawn` / `Farspawn`).
pub const MAX_SPAWN_GRANTS: usize = 16;

/// Maximum pre-PCB `CombatSpells` terrain ops in one [`SpellTurnSpec`].
pub const MAX_CS_TERRAIN_OPS: usize = 4;

/// Maximum post-PCB `EndDurations` terrain ops in one [`SpellTurnSpec`] (up to 2 normalizes + 4 places).
pub const MAX_END_TERRAIN_OPS: usize = 6;

/// Maximum mid-turn Cat 2a enemy displacements tracked in one [`SpellTurnSpec`].
pub const MAX_ENEMY_DISPS: usize = 8;

/// Maximum Cat-3a (`Reposition`/`Retreat`) non-combat move overrides in one [`SpellTurnSpec`].
pub const MAX_CAT3_MOVES: usize = 12;

/// Maximum `Portal` swaps in one [`SpellTurnSpec`].
pub const MAX_PORTALS: usize = 2;

/// Maximum free `RaiseZombie` spawns in one [`SpellTurnSpec`].
pub const MAX_RAISE_ZOMBIES: usize = 2;

/// Legacy Wave-1 fixed byte width of [`SpellTurnSpec`] (`45B`, `repr(C)`, align 1).
pub const SPELL_TURN_SPEC_BYTES_W1: usize = MAX_DUR_CASTS * 2 + 1 + 1 + MAX_VOLUNTARY_DISCARDS + 3;

/// Legacy Wave-2 fixed byte width of [`SpellTurnSpec`] (`59B`, `repr(C)`, align 1):
/// 45B Wave-1 prefix + `pcb_mode` (1B) + `pcb_cards` (7B) + `pcb_money_spent` (2B) + `pcb_exiled_mask` (4B).
pub const SPELL_TURN_SPEC_BYTES_W2: usize = SPELL_TURN_SPEC_BYTES_W1 + 1 + 7 + 2 + 4;

/// Legacy Wave-3 fixed byte width of [`SpellTurnSpec`] (`101B`, `repr(C)`, align 1):
/// 59B Wave-2 prefix + `cs_terrain_ops` (16B) + `n_cs_terrain` (1B) + `end_terrain_ops` (24B) + `n_end_terrain` (1B).
pub const SPELL_TURN_SPEC_BYTES_W3: usize =
    SPELL_TURN_SPEC_BYTES_W2 + MAX_CS_TERRAIN_OPS * 4 + 1 + MAX_END_TERRAIN_OPS * 4 + 1;

/// Legacy Wave-4 fixed byte width of [`SpellTurnSpec`] (`113B`, `repr(C)`, align 1):
/// 101B Wave-3 prefix + `combat_cards` (8B) + `repeat_spent` (1B)
/// + `repeat_bounced_plus1` (2B) + `combat_ward_mana` (1B).
pub const SPELL_TURN_SPEC_BYTES_W4: usize = SPELL_TURN_SPEC_BYTES_W3 + 8 + 1 + 2 + 1;

/// Legacy Wave-5 fixed byte width of [`SpellTurnSpec`] (`115B`, `repr(C)`, align 1):
/// 113B Wave-4 prefix + `combat_dooms` (1B) + `combat_doom_ward_mana` (1B).
pub const SPELL_TURN_SPEC_BYTES_W5: usize = SPELL_TURN_SPEC_BYTES_W4 + 2;

/// Legacy Wave-6 fixed byte width of [`SpellTurnSpec`] (`137B`, `repr(C)`, align 1):
/// 115B Wave-5 prefix + `disps` (`[EnemyDisp; 8]`, 16B) + `n_disps` (1B) + `cat2a_cards` (`[u8; 5]`, 5B).
pub const SPELL_TURN_SPEC_BYTES_W6: usize = SPELL_TURN_SPEC_BYTES_W5 + MAX_ENEMY_DISPS * 2 + 1 + 5;

/// Current fixed byte width of [`SpellTurnSpec`] (`170B`, `repr(C)`, align 1):
/// 137B Wave-6 prefix + `cat3_moves` (`[EnemyDisp; 12]`, 24B) + `n_cat3_moves` (1B)
/// + `portals` (`[EnemyDisp; 2]`, 4B) + `n_portals` (1B)
/// + `raise_zombies` (`[u8; 2]`, 2B) + `n_raise_zombies` (1B).
pub const SPELL_TURN_SPEC_BYTES: usize =
    SPELL_TURN_SPEC_BYTES_W6 + MAX_CAT3_MOVES * 2 + 1 + MAX_PORTALS * 2 + 1 + MAX_RAISE_ZOMBIES + 1;

/// Number of channels in `rspell` / `nspell` (`[my_hand, pub_spent, my_passed, offer_mask]`).
pub const RSPELL_CHANNELS: usize = 4;

/// Number of channels in dual-hand world `rspell_world` for `tier1_world_head` (`V_world`):
/// `[my_hand, opp_hand, pub_spent, my_passed, offer_mask]`.
/// Strictly populated from determinized worlds inside `Tier1` (zero real hidden-hand leakage).
pub const RSPELL_WORLD_CHANNELS: usize = 5;

/// Number of channels per cell in `rdur` / `ndur`.
pub const RDUR_CHANNELS: usize = 4;

/// Canonical T2 spell taxonomy category (`SpellPipelineComplete.lean:143-148`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SpellCat {
    Cat1a = 0,
    Cat1b = 1,
    Cat1c = 2,
    Cat2a = 3,
    Cat2b = 4,
    Cat3a = 5,
    Cat3b = 6,
    Cat4a = 7,
    Cat4b = 8,
    Cat4c = 9,
    Cat4d = 10,
}

/// Target kind for Wave-1 / taxonomy spell metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SpellTargetKind {
    FriendlyMinion = 0,
    EnemyMinion = 1,
    Global = 2,
    Other = 3,
}

/// Canonical 46-spell enum in exact `SpellPipelineComplete.lean:64-136` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum SpellId {
    // Category 1a: Damaged-Enemy Finishers (0..3)
    Fester = 0,
    Dismember = 1,
    Unsummon = 2,
    // Category 1b: Attack Multiplier (3)
    CriticalHit = 3,
    // Category 1c: Post-Attack Additional Attacks (4..8)
    Cleave = 4,
    Sunder = 5,
    IntoTheVoid = 6,
    UnholyMight = 7,
    // Category 2a: Surviving-Enemy Displacement & Doom (8..14)
    Stumble = 8,
    DoubleStumble = 9,
    ForceBack = 10,
    WildCard = 11,
    Trap = 12,
    ImpendingDoom = 13,
    // Category 2b: Terrain (14..20)
    Normalize = 14,
    Firestorm = 15,
    Earthquake = 16,
    Flood = 17,
    Whirlwind = 18,
    Terraform = 19,
    // Category 3a: Friendly Positioning (20..23)
    Reposition = 20,
    Portal = 21,
    Retreat = 22,
    // Category 3b: Spawn Enablers & Free Spawn (23..27)
    Spawn = 23,
    LesserSpawn = 24,
    Farspawn = 25,
    RaiseZombie = 26,
    // Category 4a: EOT Durations — Stat / Keyword Modifiers (27..37) [Wave 1]
    Shield = 27,
    Protection = 28,
    Persistent = 29,
    Weaken = 30,
    Nerf = 31,
    RayOfEnfeeblement = 32,
    FreezeRay = 33,
    Lumbering = 34,
    Shackle = 35,
    WingClip = 36,
    // Category 4b: EOT Durations — Opponent Economy (37) [Wave 1]
    Drain = 37,
    // Category 4c: EOT Durations — Stateful Next-Turn Triggers, Auras & Blockade (38..44)
    Taunt = 38,
    Sticky = 39,
    Absorb = 40,
    Undying = 41,
    SoulCatcher = 42,
    Blockade = 43,
    // Category 4d: Economy & Meta (44..46) [44 = Wave 1]
    ManaWell = 44,
    Repeat = 45,
}

/// Static metadata entry for one canonical spell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpellMeta {
    pub id: SpellId,
    pub name: &'static str,
    pub cost: u8,
    pub cantrip: bool,
    pub duration: bool,
    pub banner: bool,
    pub copies: u8,
    pub cat: SpellCat,
    pub target_kind: SpellTargetKind,
}

const fn meta(
    id: SpellId,
    name: &'static str,
    cost: u8,
    cantrip: bool,
    duration: bool,
    banner: bool,
    copies: u8,
    cat: SpellCat,
    target_kind: SpellTargetKind,
) -> SpellMeta {
    SpellMeta {
        id,
        name,
        cost,
        cantrip,
        duration,
        banner,
        copies,
        cat,
        target_kind,
    }
}

/// Static metadata table for all 46 canonical spells, indexed by `SpellId as usize`.
pub const SPELL_META: [SpellMeta; NUM_SPELLS] = [
    meta(SpellId::Fester, "fester", 0, false, false, false, 10, SpellCat::Cat1a, SpellTargetKind::EnemyMinion),
    meta(SpellId::Dismember, "dismember", 1, false, false, false, 2, SpellCat::Cat1a, SpellTargetKind::EnemyMinion),
    meta(SpellId::Unsummon, "unsummon", 0, false, false, false, 10, SpellCat::Cat1a, SpellTargetKind::EnemyMinion),
    meta(SpellId::CriticalHit, "critical_hit", 1, false, false, false, 2, SpellCat::Cat1b, SpellTargetKind::EnemyMinion),
    meta(SpellId::Cleave, "cleave", 0, false, false, false, 2, SpellCat::Cat1c, SpellTargetKind::Other),
    meta(SpellId::Sunder, "sunder", 1, false, false, false, 2, SpellCat::Cat1c, SpellTargetKind::Other),
    meta(SpellId::IntoTheVoid, "into_the_void", 1, false, false, false, 2, SpellCat::Cat1c, SpellTargetKind::Other),
    meta(SpellId::UnholyMight, "unholy_might", 0, false, false, false, 2, SpellCat::Cat1c, SpellTargetKind::EnemyMinion),
    meta(SpellId::Stumble, "stumble", 0, false, false, false, 10, SpellCat::Cat2a, SpellTargetKind::Other),
    meta(SpellId::DoubleStumble, "double_stumble", 1, false, false, false, 2, SpellCat::Cat2a, SpellTargetKind::Other),
    meta(SpellId::ForceBack, "force_back", 0, true, false, false, 2, SpellCat::Cat2a, SpellTargetKind::Other),
    meta(SpellId::WildCard, "wild_card", 1, false, false, false, 2, SpellCat::Cat2a, SpellTargetKind::Other),
    meta(SpellId::Trap, "trap", 1, false, false, false, 2, SpellCat::Cat2a, SpellTargetKind::Other),
    meta(SpellId::ImpendingDoom, "impending_doom", 1, false, true, true, 2, SpellCat::Cat2a, SpellTargetKind::EnemyMinion),
    meta(SpellId::Normalize, "normalize", 0, true, false, false, 2, SpellCat::Cat2b, SpellTargetKind::Other),
    meta(SpellId::Firestorm, "firestorm", 0, false, false, false, 2, SpellCat::Cat2b, SpellTargetKind::Other),
    meta(SpellId::Earthquake, "earthquake", 0, false, false, false, 2, SpellCat::Cat2b, SpellTargetKind::Other),
    meta(SpellId::Flood, "flood", 0, false, false, false, 2, SpellCat::Cat2b, SpellTargetKind::Other),
    meta(SpellId::Whirlwind, "whirlwind", 0, false, false, false, 2, SpellCat::Cat2b, SpellTargetKind::Other),
    meta(SpellId::Terraform, "terraform", 1, false, false, false, 2, SpellCat::Cat2b, SpellTargetKind::Other),
    meta(SpellId::Reposition, "reposition", 0, false, false, false, 10, SpellCat::Cat3a, SpellTargetKind::Other),
    meta(SpellId::Portal, "portal", 0, false, false, false, 2, SpellCat::Cat3a, SpellTargetKind::Other),
    meta(SpellId::Retreat, "retreat", 0, true, false, false, 2, SpellCat::Cat3a, SpellTargetKind::Other),
    meta(SpellId::Spawn, "spawn", 0, false, false, false, 2, SpellCat::Cat3b, SpellTargetKind::FriendlyMinion),
    meta(SpellId::LesserSpawn, "lesser_spawn", 0, true, false, true, 2, SpellCat::Cat3b, SpellTargetKind::FriendlyMinion),
    meta(SpellId::Farspawn, "farspawn", 0, false, false, true, 2, SpellCat::Cat3b, SpellTargetKind::Other),
    meta(SpellId::RaiseZombie, "raise_zombie", 0, false, false, false, 2, SpellCat::Cat3b, SpellTargetKind::Other),
    // Wave 1 Cat 4a (27..=36)
    meta(SpellId::Shield, "shield", 0, false, true, false, 10, SpellCat::Cat4a, SpellTargetKind::FriendlyMinion),
    meta(SpellId::Protection, "protection", 0, true, true, false, 2, SpellCat::Cat4a, SpellTargetKind::FriendlyMinion),
    meta(SpellId::Persistent, "persistent", 0, false, true, false, 2, SpellCat::Cat4a, SpellTargetKind::FriendlyMinion),
    meta(SpellId::Weaken, "weaken", 0, true, true, false, 2, SpellCat::Cat4a, SpellTargetKind::EnemyMinion),
    meta(SpellId::Nerf, "nerf", 0, true, true, false, 2, SpellCat::Cat4a, SpellTargetKind::EnemyMinion),
    meta(SpellId::RayOfEnfeeblement, "ray_of_enfeeblement", 0, false, true, false, 2, SpellCat::Cat4a, SpellTargetKind::EnemyMinion),
    meta(SpellId::FreezeRay, "freeze_ray", 1, false, true, false, 2, SpellCat::Cat4a, SpellTargetKind::EnemyMinion),
    meta(SpellId::Lumbering, "lumbering", 0, false, true, false, 2, SpellCat::Cat4a, SpellTargetKind::EnemyMinion),
    meta(SpellId::Shackle, "shackle", 0, false, true, false, 2, SpellCat::Cat4a, SpellTargetKind::EnemyMinion),
    meta(SpellId::WingClip, "wing_clip", 0, true, true, false, 2, SpellCat::Cat4a, SpellTargetKind::EnemyMinion),
    // Wave 1 Cat 4b (37)
    meta(SpellId::Drain, "drain", 0, true, true, false, 2, SpellCat::Cat4b, SpellTargetKind::Global),
    // Cat 4c (38..=43)
    meta(SpellId::Taunt, "taunt", 0, false, true, true, 2, SpellCat::Cat4c, SpellTargetKind::FriendlyMinion),
    meta(SpellId::Sticky, "sticky", 0, false, true, true, 2, SpellCat::Cat4c, SpellTargetKind::FriendlyMinion),
    meta(SpellId::Absorb, "absorb", 0, false, true, true, 2, SpellCat::Cat4c, SpellTargetKind::FriendlyMinion),
    meta(SpellId::Undying, "undying", 1, false, true, true, 2, SpellCat::Cat4c, SpellTargetKind::FriendlyMinion),
    meta(SpellId::SoulCatcher, "soul_catcher", 0, true, true, true, 2, SpellCat::Cat4c, SpellTargetKind::FriendlyMinion),
    meta(SpellId::Blockade, "blockade", 0, false, true, false, 2, SpellCat::Cat4c, SpellTargetKind::Other),
    // Cat 4d (44..=45) [44 = Wave 1]
    meta(SpellId::ManaWell, "mana_well", 0, false, false, false, 2, SpellCat::Cat4d, SpellTargetKind::Global),
    meta(SpellId::Repeat, "repeat", 1, false, false, false, 2, SpellCat::Cat4d, SpellTargetKind::Global),
];

/// All 12 Wave-1 spells in canonical ID order.
pub const WAVE1_SPELLS: [SpellId; 12] = [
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
    SpellId::Drain,
    SpellId::ManaWell,
];

/// All 19 Wave-2 spells (7 Cat 3 + 12 Wave 1) in canonical ID order.
pub const WAVE2_SPELLS: [SpellId; 19] = [
    SpellId::Reposition,
    SpellId::Portal,
    SpellId::Retreat,
    SpellId::Spawn,
    SpellId::LesserSpawn,
    SpellId::Farspawn,
    SpellId::RaiseZombie,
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
    SpellId::Drain,
    SpellId::ManaWell,
];

/// All 26 Wave-3 spells (6 Cat 2b + 7 Cat 3 + 12 Wave 1 + Blockade) in canonical ID order.
pub const WAVE3_SPELLS: [SpellId; 26] = [
    SpellId::Normalize,
    SpellId::Firestorm,
    SpellId::Earthquake,
    SpellId::Flood,
    SpellId::Whirlwind,
    SpellId::Terraform,
    SpellId::Reposition,
    SpellId::Portal,
    SpellId::Retreat,
    SpellId::Spawn,
    SpellId::LesserSpawn,
    SpellId::Farspawn,
    SpellId::RaiseZombie,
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
    SpellId::Drain,
    SpellId::Blockade,
    SpellId::ManaWell,
];

/// All 35 Wave-4 spells (8 Cat 1 + 26 Wave 3 + `Repeat`) in canonical ID order.
pub const WAVE4_SPELLS: [SpellId; 35] = [
    SpellId::Fester,
    SpellId::Dismember,
    SpellId::Unsummon,
    SpellId::CriticalHit,
    SpellId::Cleave,
    SpellId::Sunder,
    SpellId::IntoTheVoid,
    SpellId::UnholyMight,
    SpellId::Normalize,
    SpellId::Firestorm,
    SpellId::Earthquake,
    SpellId::Flood,
    SpellId::Whirlwind,
    SpellId::Terraform,
    SpellId::Reposition,
    SpellId::Portal,
    SpellId::Retreat,
    SpellId::Spawn,
    SpellId::LesserSpawn,
    SpellId::Farspawn,
    SpellId::RaiseZombie,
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
    SpellId::Drain,
    SpellId::Blockade,
    SpellId::ManaWell,
    SpellId::Repeat,
];

/// All 41 Wave-5 spells (35 Wave 4 + `ImpendingDoom`, `Taunt`, `Sticky`, `Absorb`,
/// `Undying`, `SoulCatcher`) in canonical ID order.
pub const WAVE5_SPELLS: [SpellId; 41] = [
    SpellId::Fester,
    SpellId::Dismember,
    SpellId::Unsummon,
    SpellId::CriticalHit,
    SpellId::Cleave,
    SpellId::Sunder,
    SpellId::IntoTheVoid,
    SpellId::UnholyMight,
    SpellId::ImpendingDoom,
    SpellId::Normalize,
    SpellId::Firestorm,
    SpellId::Earthquake,
    SpellId::Flood,
    SpellId::Whirlwind,
    SpellId::Terraform,
    SpellId::Reposition,
    SpellId::Portal,
    SpellId::Retreat,
    SpellId::Spawn,
    SpellId::LesserSpawn,
    SpellId::Farspawn,
    SpellId::RaiseZombie,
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
    SpellId::Drain,
    SpellId::Taunt,
    SpellId::Sticky,
    SpellId::Absorb,
    SpellId::Undying,
    SpellId::SoulCatcher,
    SpellId::Blockade,
    SpellId::ManaWell,
    SpellId::Repeat,
];

impl SpellId {
    /// All 46 spells in canonical index order.
    pub const ALL: [SpellId; NUM_SPELLS] = {
        let mut arr = [SpellId::Fester; NUM_SPELLS];
        let mut i = 0;
        while i < NUM_SPELLS {
            arr[i] = SPELL_META[i].id;
            i += 1;
        }
        arr
    };

    #[inline]
    pub const fn from_u8(v: u8) -> Option<SpellId> {
        if (v as usize) < NUM_SPELLS {
            Some(SPELL_META[v as usize].id)
        } else {
            None
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn bit(self) -> u64 {
        1u64 << (self as u8)
    }

    #[inline]
    pub const fn meta(self) -> &'static SpellMeta {
        &SPELL_META[self as usize]
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        SPELL_META[self as usize].name
    }

    #[inline]
    pub const fn mana_cost(self) -> u8 {
        SPELL_META[self as usize].cost
    }

    #[inline]
    pub const fn is_cantrip(self) -> bool {
        SPELL_META[self as usize].cantrip
    }

    #[inline]
    pub const fn is_duration(self) -> bool {
        SPELL_META[self as usize].duration
    }

    #[inline]
    pub const fn is_banner(self) -> bool {
        SPELL_META[self as usize].banner
    }

    #[inline]
    pub const fn deck_copies(self) -> u8 {
        SPELL_META[self as usize].copies
    }

    #[inline]
    pub const fn cat(self) -> SpellCat {
        SPELL_META[self as usize].cat
    }

    #[inline]
    pub const fn target_kind(self) -> SpellTargetKind {
        SPELL_META[self as usize].target_kind
    }

    #[inline]
    pub const fn is_friendly_target(self) -> bool {
        matches!(self.target_kind(), SpellTargetKind::FriendlyMinion)
    }

    #[inline]
    pub const fn is_enemy_target(self) -> bool {
        matches!(self.target_kind(), SpellTargetKind::EnemyMinion)
    }

    #[inline]
    pub const fn is_global(self) -> bool {
        matches!(self.target_kind(), SpellTargetKind::Global)
    }

    #[inline]
    pub const fn is_wave1(self) -> bool {
        (WAVE1_SPELL_MASK & self.bit()) != 0
    }

    #[inline]
    pub const fn is_cat3(self) -> bool {
        (CAT3_SPELL_MASK & self.bit()) != 0
    }

    #[inline]
    pub const fn is_wave2(self) -> bool {
        (WAVE2_SPELL_MASK & self.bit()) != 0
    }

    #[inline]
    pub const fn is_cat2b(self) -> bool {
        (CAT2B_SPELL_MASK & self.bit()) != 0
    }

    #[inline]
    pub const fn is_wave3(self) -> bool {
        (WAVE3_SPELL_MASK & self.bit()) != 0
    }

    #[inline]
    pub const fn is_cat1(self) -> bool {
        (CAT1_SPELL_MASK & self.bit()) != 0
    }

    #[inline]
    pub const fn is_cat1a(self) -> bool {
        matches!(
            self,
            SpellId::Fester | SpellId::Dismember | SpellId::Unsummon
        )
    }

    #[inline]
    pub const fn is_cat1c(self) -> bool {
        matches!(
            self,
            SpellId::Cleave | SpellId::Sunder | SpellId::IntoTheVoid | SpellId::UnholyMight
        )
    }

    #[inline]
    pub const fn is_wave4(self) -> bool {
        (WAVE4_SPELL_MASK & self.bit()) != 0
    }

    #[inline]
    pub const fn is_wave5_only(self) -> bool {
        (WAVE5_ONLY_SPELL_MASK & self.bit()) != 0
    }

    #[inline]
    pub const fn is_wave5(self) -> bool {
        (WAVE5_SPELL_MASK & self.bit()) != 0
    }

    #[inline]
    pub const fn is_cat2a_disp(self) -> bool {
        (CAT2A_SPELL_MASK & self.bit()) != 0
    }

    #[inline]
    pub const fn is_wave6(self) -> bool {
        (WAVE6_SPELL_MASK & self.bit()) != 0
    }

    /// Matching singleton [`TerrainKind`] for the 4 single-terrain placement spells
    /// (`Firestorm`, `Earthquake`, `Flood`, `Whirlwind`), or `None` for all other spells.
    #[inline]
    pub const fn terrain_kind(self) -> Option<TerrainKind> {
        match self {
            SpellId::Firestorm => Some(TerrainKind::Firestorm),
            SpellId::Earthquake => Some(TerrainKind::Earthquake),
            SpellId::Flood => Some(TerrainKind::Flood),
            SpellId::Whirlwind => Some(TerrainKind::Whirlwind),
            _ => None,
        }
    }

    /// Single-terrain placement [`SpellId`] corresponding to `kind`.
    #[inline]
    pub const fn from_terrain_kind(kind: TerrainKind) -> SpellId {
        match kind {
            TerrainKind::Firestorm => SpellId::Firestorm,
            TerrainKind::Earthquake => SpellId::Earthquake,
            TerrainKind::Flood => SpellId::Flood,
            TerrainKind::Whirlwind => SpellId::Whirlwind,
        }
    }

    /// Canonical lookup from snake_case spell id (exact `minions-python` names).
    pub fn from_name(name: &str) -> Option<SpellId> {
        let lower = name.trim().to_ascii_lowercase();
        SPELL_META
            .iter()
            .find(|m| m.name == lower)
            .map(|m| m.id)
    }

    /// Optimal canonical realization priority within `Stage::EndDurations` (`W5`):
    /// - Friendly: `Protection* -> Shield* -> Persistent`
    /// - Enemy: `Nerf* -> RayOfEnfeeblement* -> Weaken* -> FreezeRay* -> Lumbering -> Shackle -> WingClip`
    /// - Global: `Drain`
    /// - Wave 5 banners: `Taunt -> Sticky -> Absorb -> Undying -> SoulCatcher -> ImpendingDoom`
    #[inline]
    pub const fn realization_rank(self) -> u8 {
        match self {
            SpellId::Protection => 0,
            SpellId::Shield => 1,
            SpellId::Persistent => 2,
            SpellId::Nerf => 3,
            SpellId::RayOfEnfeeblement => 4,
            SpellId::Weaken => 5,
            SpellId::FreezeRay => 6,
            SpellId::Lumbering => 7,
            SpellId::Shackle => 8,
            SpellId::WingClip => 9,
            SpellId::Drain => 10,
            SpellId::Taunt => 11,
            SpellId::Sticky => 12,
            SpellId::Absorb => 13,
            SpellId::Undying => 14,
            SpellId::SoulCatcher => 15,
            SpellId::ImpendingDoom => 16,
            _ => 17 + (self as u8),
        }
    }
}

impl Display for SpellId {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(self.name())
    }
}

// ── SplitMix64 helper for weighted-multiset deck sampling ────────────────────

/// Advance SplitMix64 state and return the next uniformly distributed `u64`.
#[inline]
pub fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Full multiset deck counts `D_full(active_mask)`.
pub const fn full_deck_counts(active_mask: u64) -> [u8; NUM_SPELLS] {
    let mut counts = [0u8; NUM_SPELLS];
    let mut i = 0;
    while i < NUM_SPELLS {
        if (active_mask & (1u64 << i)) != 0 {
            counts[i] = SPELL_META[i].copies;
        }
        i += 1;
    }
    counts
}

/// Sum of counts across a 46-entry multiset.
#[inline]
pub fn multiset_total(counts: &[u8; NUM_SPELLS]) -> u16 {
    let mut s = 0u16;
    for &c in counts {
        s += u16::from(c);
    }
    s
}

/// Draw one spell uniformly by copy count from `counts` (decrementing `counts[id]`),
/// advancing `seed` via SplitMix64. Returns `None` if `counts` is all-zero.
pub fn draw_weighted_from_counts(counts: &mut [u8; NUM_SPELLS], seed: &mut u64) -> Option<SpellId> {
    let total = multiset_total(counts);
    if total == 0 {
        return None;
    }
    let mut pick = (splitmix64_next(seed) % u64::from(total)) as u16;
    for (i, c) in counts.iter_mut().enumerate() {
        let cv = u16::from(*c);
        if pick < cv {
            *c -= 1;
            return SpellId::from_u8(i as u8);
        }
        pick -= cv;
    }
    None
}

// ── Per-Unit EOT Durations (`UnitDur`, 8B) ───────────────────────────────────

/// Friendly duration flag: unit gains `persistent` until caster's next turn start.
pub const DUR_PERSISTENT: u8 = 1 << 0;
/// Enemy duration flag: unit gains `lumbering` until caster's next turn start.
pub const DUR_LUMBERING: u8 = 1 << 1;
/// Enemy duration flag: unit's `speed` and `range` are clamped to `<= 1`.
pub const DUR_SHACKLE: u8 = 1 << 2;
/// Enemy duration flag: unit loses `flying`.
pub const DUR_WING_CLIP: u8 = 1 << 3;
/// Enemy duration flag: `atk_val` holds the unclamped running numeric attack.
pub const DUR_ATK_MOD: u8 = 1 << 4;
/// Enemy duration flag: symbolic (`*`/`**`/`***`) attack frozen to `0` by `FreezeRay`.
pub const DUR_FROZEN_SYM: u8 = 1 << 5;
/// Enemy duration bit shift for `ImpendingDoom` stack count (`0..=3`) inside `UnitDur::flags[6..=7]`.
pub const DUR_DOOM_SHIFT: u8 = 6;
/// Enemy duration mask for `ImpendingDoom` stack count (`0..=3`) inside `UnitDur::flags[6..=7]`.
pub const DUR_DOOM_MASK: u8 = 0xC0;

/// Bitmask of all friendly-caster duration flags (cleared on unit owner's turn start).
pub const DUR_FRIENDLY_FLAGS: u8 = DUR_PERSISTENT;
/// Bitmask of all enemy-caster duration flags (cleared on opponent's turn start, incl. `ImpendingDoom`).
pub const DUR_ENEMY_FLAGS: u8 =
    DUR_LUMBERING | DUR_SHACKLE | DUR_WING_CLIP | DUR_ATK_MOD | DUR_FROZEN_SYM | DUR_DOOM_MASK;

/// Low-nibble mask for `Shield` shift (`0..=15`) inside `UnitDur::def_shift[0..=3]`.
pub const DEF_SHIFT_MASK: u8 = 0x0F;
/// Bit shift for extra duplicate friendly banners (`0..=2` for `{Taunt, Sticky, Undying}`)
/// inside `UnitDur::def_shift[4..=5]`.
pub const FRIENDLY_DUP_SHIFT: u8 = 4;
/// Bitmask for extra duplicate friendly banners inside `UnitDur::def_shift[4..=5]`.
pub const FRIENDLY_DUP_MASK: u8 = 0x30;

/// Friendly Wave-5 banner mask: `Absorb` stacks (`0..=3`) in `UnitDur::banners[0..=1]`.
pub const BANNER_ABSORB_MASK: u8 = 0x03;
/// Friendly Wave-5 banner shift: `SoulCatcher` stacks (`0..=3`) in `UnitDur::banners[2..=3]`.
pub const BANNER_SOUL_CATCHER_SHIFT: u8 = 2;
/// Friendly Wave-5 banner mask: `SoulCatcher` stacks (`0..=3`) in `UnitDur::banners[2..=3]`.
pub const BANNER_SOUL_CATCHER_MASK: u8 = 0x0C;
/// Friendly Wave-5 banner bit: `Taunt` in `UnitDur::banners[4]`.
pub const BANNER_TAUNT: u8 = 1 << 4;
/// Friendly Wave-5 banner bit: `Sticky` in `UnitDur::banners[5]`.
pub const BANNER_STICKY: u8 = 1 << 5;
/// Friendly Wave-5 banner bit: `Undying` in `UnitDur::banners[6]`.
pub const BANNER_UNDYING: u8 = 1 << 6;

/// Compact 8-byte per-cell active EOT duration record.
///
/// Friendly buffs (`def_shift`, `ward_bonus`, `def_add`, `DUR_PERSISTENT`, `banners`) and
/// enemy debuffs (`atk_val`, `DUR_LUMBERING | DUR_SHACKLE | DUR_WING_CLIP | DUR_ATK_MOD | DUR_FROZEN_SYM | DUR_DOOM_MASK`)
/// are strictly disjoint, matching `game.py:9595-9599` expiration without heap allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct UnitDur {
    /// Low nibble `b0..=b3`: friendly `Shield` stacks (`0..=15`);
    /// bits `b4..=b5`: extra duplicate counter (`0..=2`) for friendly `{Taunt, Sticky, Undying}`.
    pub def_shift: u8,
    /// Friendly bonus Ward (`+1` per `Shield`).
    pub ward_bonus: u8,
    /// Friendly additive defense (`Protection`: `+= 3`; `Shield`: `<<= 1`).
    pub def_add: u16,
    /// Enemy unclamped running numeric attack when `DUR_ATK_MOD` is set.
    pub atk_val: i16,
    /// Duration flag bitmask (`b0` friendly, `b1..=b5` enemy flags, `b6..=b7` enemy `doom_cnt` `0..=3`).
    pub flags: u8,
    /// Friendly Wave-5 banners: `b0..=b1` `absorb_cnt`, `b2..=b3` `soul_catcher_cnt`,
    /// `b4` `taunt`, `b5` `sticky`, `b6` `undying`.
    pub banners: u8,
}

const _: () = assert!(size_of::<UnitDur>() == 8);

impl UnitDur {
    pub const EMPTY: UnitDur = UnitDur {
        def_shift: 0,
        ward_bonus: 0,
        def_add: 0,
        atk_val: 0,
        flags: 0,
        banners: 0,
    };

    #[inline]
    pub const fn is_empty(self) -> bool {
        u64::from_le_bytes(self.to_bytes()) == 0
    }

    /// Friendly `Shield` stack count (`0..=15`), masking out duplicate-banner bits `b4..=b5`.
    #[inline]
    pub const fn def_shift_val(self) -> u8 {
        self.def_shift & DEF_SHIFT_MASK
    }

    /// Extra duplicate banner count (`0..=2`) for friendly `{Taunt, Sticky, Undying}`.
    #[inline]
    pub const fn extra_friendly_banner_dups(self) -> u8 {
        (self.def_shift & FRIENDLY_DUP_MASK) >> FRIENDLY_DUP_SHIFT
    }

    #[inline]
    pub const fn has_taunt(self) -> bool {
        (self.banners & BANNER_TAUNT) != 0
    }

    #[inline]
    pub const fn has_sticky(self) -> bool {
        (self.banners & BANNER_STICKY) != 0
    }

    #[inline]
    pub const fn has_undying(self) -> bool {
        (self.banners & BANNER_UNDYING) != 0
    }

    #[inline]
    pub const fn absorb_count(self) -> u8 {
        self.banners & BANNER_ABSORB_MASK
    }

    #[inline]
    pub const fn soul_catcher_count(self) -> u8 {
        (self.banners & BANNER_SOUL_CATCHER_MASK) >> BANNER_SOUL_CATCHER_SHIFT
    }

    #[inline]
    pub const fn doom_count(self) -> u8 {
        (self.flags & DUR_DOOM_MASK) >> DUR_DOOM_SHIFT
    }

    /// True if any friendly Wave-5 banner (`Taunt`/`Sticky`/`Absorb`/`Undying`/`SoulCatcher`) is active.
    #[inline]
    pub const fn has_friendly_w5_banners(self) -> bool {
        self.banners != 0
    }

    /// Pop 1 `Absorb` stack; returns `true` if a stack was consumed.
    #[inline]
    pub fn pop_absorb(&mut self) -> bool {
        let cnt = self.absorb_count();
        if cnt == 0 {
            return false;
        }
        self.banners = (self.banners & !BANNER_ABSORB_MASK) | (cnt - 1);
        true
    }

    /// Pop 1 `SoulCatcher` stack; returns `true` if a stack was consumed.
    #[inline]
    pub fn pop_soul_catcher(&mut self) -> bool {
        let cnt = self.soul_catcher_count();
        if cnt == 0 {
            return false;
        }
        self.banners =
            (self.banners & !BANNER_SOUL_CATCHER_MASK) | ((cnt - 1) << BANNER_SOUL_CATCHER_SHIFT);
        true
    }

    /// Pop 1 `ImpendingDoom` stack (used by EOT doom resolution); returns `true` if consumed.
    #[inline]
    pub fn pop_one_doom(&mut self) -> bool {
        let cnt = self.doom_count();
        if cnt == 0 {
            return false;
        }
        self.flags = (self.flags & !DUR_DOOM_MASK) | ((cnt - 1) << DUR_DOOM_SHIFT);
        true
    }

    /// Clear ALL `ImpendingDoom` stacks (used by leave-play doom hook); returns `true` if any cleared.
    #[inline]
    pub fn clear_all_doom(&mut self) -> bool {
        if self.doom_count() == 0 {
            return false;
        }
        self.flags &= !DUR_DOOM_MASK;
        true
    }

    /// Exact number of persistent spell banners stored inside this `UnitDur` across all 6
    /// Wave-5 banner spells (`Taunt`, `Sticky`, `Absorb`, `Undying`, `SoulCatcher`, `ImpendingDoom`),
    /// including duplicate stacks (`game.py:7871-7878`).
    #[inline]
    pub const fn banner_count(self) -> u8 {
        self.absorb_count()
            + self.soul_catcher_count()
            + self.doom_count()
            + (self.has_taunt() as u8)
            + (self.has_sticky() as u8)
            + (self.has_undying() as u8)
            + self.extra_friendly_banner_dups()
    }

    /// Canonical Wave-5 state key for `is_canonical_noop_cast` (`#1620 M4`): includes full
    /// `doom_count` and `banner_count` so 3-banner cap blocking (`3x ImpendingDoom` or 3 friendly
    /// banners blocking opponent Doom) is never pruned as a no-op.
    #[inline]
    pub const fn effective_wave5_key(self) -> (u8, u8, u8, bool, bool, bool, u8) {
        (
            self.absorb_count(),
            self.soul_catcher_count(),
            self.doom_count(),
            self.has_taunt(),
            self.has_sticky(),
            self.has_undying(),
            self.banner_count(),
        )
    }

    /// Expire ALL friendly-caster `duration=True` effects (called at start of unit owner's turn
    /// AND on `Undying` revival: strips `Shield`/`Protection`/`Persistent`/`Taunt`/`Sticky`/
    /// `Absorb`/`Undying`/`SoulCatcher` + duplicate counter, while KEEPING enemy debuffs
    /// including `ImpendingDoom`).
    #[inline]
    pub fn clear_friendly(&mut self) {
        self.def_shift = 0;
        self.ward_bonus = 0;
        self.def_add = 0;
        self.flags &= !DUR_FRIENDLY_FLAGS;
        self.banners = 0;
    }

    /// Expire enemy-caster durations including `ImpendingDoom` (called at start of opponent's turn).
    #[inline]
    pub fn clear_enemy(&mut self) {
        self.atk_val = 0;
        self.flags &= !DUR_ENEMY_FLAGS;
    }

    /// Serialize to 8 little-endian bytes for V8 wire format.
    #[inline]
    pub const fn to_bytes(self) -> [u8; 8] {
        let da = self.def_add.to_le_bytes();
        let av = self.atk_val.to_le_bytes();
        [
            self.def_shift,
            self.ward_bonus,
            da[0],
            da[1],
            av[0],
            av[1],
            self.flags,
            self.banners,
        ]
    }

    /// Deserialize from 8 little-endian bytes.
    #[inline]
    pub const fn from_bytes(b: [u8; 8]) -> Self {
        Self {
            def_shift: b[0],
            ward_bonus: b[1],
            def_add: u16::from_le_bytes([b[2], b[3]]),
            atk_val: i16::from_le_bytes([b[4], b[5]]),
            flags: b[6],
            banners: b[7],
        }
    }

    /// Apply one duration spell (Cat 4a + Wave 5 Cat 4c/`ImpendingDoom`) in exact
    /// `minions-python/minions/rules/units.py:1346-1389` operational order.
    pub fn apply_spell(&mut self, base: &UnitStats, spell: SpellId) {
        match spell {
            SpellId::Shield => {
                // `#1620 M2.2`: mask write to low nibble so `FRIENDLY_DUP_MASK` is never clobbered.
                let s = (self.def_shift & DEF_SHIFT_MASK).saturating_add(1).min(15);
                self.def_shift = (self.def_shift & !DEF_SHIFT_MASK) | s;
                self.def_add = self.def_add.saturating_mul(2);
                self.ward_bonus = self.ward_bonus.saturating_add(1);
            }
            SpellId::Protection => {
                self.def_add = self.def_add.saturating_add(3);
            }
            SpellId::Persistent => {
                self.flags |= DUR_PERSISTENT;
            }
            SpellId::Weaken => {
                if let Attack::Damage(d) = base.attack {
                    if (self.flags & DUR_ATK_MOD) == 0 {
                        self.atk_val = i16::from(d);
                        self.flags |= DUR_ATK_MOD;
                    }
                    self.atk_val = self.atk_val.saturating_sub(1);
                }
            }
            SpellId::Nerf => {
                if let Attack::Damage(d) = base.attack {
                    if (self.flags & DUR_ATK_MOD) == 0 {
                        self.atk_val = i16::from(d);
                        self.flags |= DUR_ATK_MOD;
                    }
                    self.atk_val = self.atk_val.saturating_sub(2).max(1);
                }
            }
            SpellId::RayOfEnfeeblement => {
                if matches!(base.attack, Attack::Damage(_)) {
                    self.atk_val = 1;
                    self.flags |= DUR_ATK_MOD;
                }
            }
            SpellId::FreezeRay => match base.attack {
                Attack::Damage(_) => {
                    self.atk_val = 0;
                    self.flags |= DUR_ATK_MOD;
                }
                Attack::Unsummon(_) => {
                    self.flags |= DUR_FROZEN_SYM;
                }
            },
            SpellId::Lumbering => {
                self.flags |= DUR_LUMBERING;
            }
            SpellId::Shackle => {
                self.flags |= DUR_SHACKLE;
            }
            SpellId::WingClip => {
                self.flags |= DUR_WING_CLIP;
            }
            SpellId::Taunt => {
                if (self.banners & BANNER_TAUNT) != 0 {
                    let d = self.extra_friendly_banner_dups().saturating_add(1).min(2);
                    self.def_shift =
                        (self.def_shift & !FRIENDLY_DUP_MASK) | (d << FRIENDLY_DUP_SHIFT);
                } else {
                    self.banners |= BANNER_TAUNT;
                }
            }
            SpellId::Sticky => {
                if (self.banners & BANNER_STICKY) != 0 {
                    let d = self.extra_friendly_banner_dups().saturating_add(1).min(2);
                    self.def_shift =
                        (self.def_shift & !FRIENDLY_DUP_MASK) | (d << FRIENDLY_DUP_SHIFT);
                } else {
                    self.banners |= BANNER_STICKY;
                }
            }
            SpellId::Undying => {
                if (self.banners & BANNER_UNDYING) != 0 {
                    let d = self.extra_friendly_banner_dups().saturating_add(1).min(2);
                    self.def_shift =
                        (self.def_shift & !FRIENDLY_DUP_MASK) | (d << FRIENDLY_DUP_SHIFT);
                } else {
                    self.banners |= BANNER_UNDYING;
                }
            }
            SpellId::Absorb => {
                let cnt = self.absorb_count().saturating_add(1).min(3);
                self.banners = (self.banners & !BANNER_ABSORB_MASK) | cnt;
            }
            SpellId::SoulCatcher => {
                let cnt = self.soul_catcher_count().saturating_add(1).min(3);
                self.banners = (self.banners & !BANNER_SOUL_CATCHER_MASK)
                    | (cnt << BANNER_SOUL_CATCHER_SHIFT);
            }
            SpellId::ImpendingDoom => {
                let cnt = self.doom_count().saturating_add(1).min(3);
                self.flags = (self.flags & !DUR_DOOM_MASK) | (cnt << DUR_DOOM_SHIFT);
            }
            _ => {}
        }
    }

    /// Evaluate effective [`UnitStats`] from `base` and active duration `self`.
    #[inline]
    pub fn apply_to(self, mut base: UnitStats) -> UnitStats {
        if self.is_empty() {
            return base;
        }
        let shifted = u32::from(base.defense)
            .checked_shl(u32::from(self.def_shift_val()))
            .unwrap_or(u32::MAX);
        base.defense = shifted
            .saturating_add(u32::from(self.def_add))
            .clamp(1, u32::from(u16::MAX)) as u16;
        base.ward = base.ward.saturating_add(self.ward_bonus);
        base.attack = match base.attack {
            Attack::Damage(_) if (self.flags & DUR_ATK_MOD) != 0 => {
                Attack::Damage(self.atk_val.clamp(0, i16::from(u8::MAX)) as u8)
            }
            Attack::Unsummon(_) if (self.flags & DUR_FROZEN_SYM) != 0 => Attack::Damage(0),
            other => other,
        };
        if (self.flags & DUR_PERSISTENT) != 0 {
            base.persistent = true;
        }
        if (self.flags & DUR_LUMBERING) != 0 {
            base.lumbering = true;
        }
        if (self.flags & DUR_SHACKLE) != 0 {
            base.speed = base.speed.min(1);
            base.range = base.range.min(1);
        }
        if (self.flags & DUR_WING_CLIP) != 0 {
            base.flying = false;
        }
        base
    }

    /// Closed-form canonical optimal evaluation (`W5`) of a multiset of duration casts
    /// targeting `cell` on top of `existing` durations:
    /// - Friendly: `Protection* -> Shield* -> Persistent` + Wave 5 friendly banners
    /// - Enemy: `Nerf* -> RayOfEnfeeblement* -> Weaken* -> FreezeRay* -> Lumbering -> Shackle -> WingClip`
    ///   + Wave 5 `ImpendingDoom*`
    pub fn eval_canonical_multiset(
        base: &UnitStats,
        existing: UnitDur,
        casts: &[DurCast],
        cell: u8,
    ) -> UnitDur {
        let mut n_prot = 0u16;
        let mut n_shield = 0u16;
        let mut has_pers = false;
        let mut n_nerf = 0u16;
        let mut n_ray = 0u16;
        let mut n_weaken = 0u16;
        let mut n_freeze = 0u16;
        let mut has_lumb = false;
        let mut has_shackle = false;
        let mut has_wing_clip = false;
        let mut n_taunt = 0u16;
        let mut n_sticky = 0u16;
        let mut n_absorb = 0u16;
        let mut n_undying = 0u16;
        let mut n_soul_catcher = 0u16;
        let mut n_doom = 0u16;

        for dc in casts {
            if dc.target != cell {
                continue;
            }
            let Some(sp) = SpellId::from_u8(dc.spell) else {
                continue;
            };
            match sp {
                SpellId::Protection => n_prot += 1,
                SpellId::Shield => n_shield += 1,
                SpellId::Persistent => has_pers = true,
                SpellId::Nerf => n_nerf += 1,
                SpellId::RayOfEnfeeblement => n_ray += 1,
                SpellId::Weaken => n_weaken += 1,
                SpellId::FreezeRay => n_freeze += 1,
                SpellId::Lumbering => has_lumb = true,
                SpellId::Shackle => has_shackle = true,
                SpellId::WingClip => has_wing_clip = true,
                SpellId::Taunt => n_taunt += 1,
                SpellId::Sticky => n_sticky += 1,
                SpellId::Absorb => n_absorb += 1,
                SpellId::Undying => n_undying += 1,
                SpellId::SoulCatcher => n_soul_catcher += 1,
                SpellId::ImpendingDoom => n_doom += 1,
                _ => {}
            }
        }

        let mut out = existing;
        // Friendly canonical order: Protection* -> Shield* -> Persistent -> Wave 5 banners.
        for _ in 0..n_prot {
            out.apply_spell(base, SpellId::Protection);
        }
        for _ in 0..n_shield {
            out.apply_spell(base, SpellId::Shield);
        }
        if has_pers {
            out.apply_spell(base, SpellId::Persistent);
        }
        for _ in 0..n_taunt {
            out.apply_spell(base, SpellId::Taunt);
        }
        for _ in 0..n_sticky {
            out.apply_spell(base, SpellId::Sticky);
        }
        for _ in 0..n_absorb {
            out.apply_spell(base, SpellId::Absorb);
        }
        for _ in 0..n_undying {
            out.apply_spell(base, SpellId::Undying);
        }
        for _ in 0..n_soul_catcher {
            out.apply_spell(base, SpellId::SoulCatcher);
        }

        // Enemy canonical order: Nerf* -> Ray* -> Weaken* -> FreezeRay* -> keywords -> ImpendingDoom*.
        for _ in 0..n_nerf {
            out.apply_spell(base, SpellId::Nerf);
        }
        for _ in 0..n_ray {
            out.apply_spell(base, SpellId::RayOfEnfeeblement);
        }
        for _ in 0..n_weaken {
            out.apply_spell(base, SpellId::Weaken);
        }
        for _ in 0..n_freeze {
            out.apply_spell(base, SpellId::FreezeRay);
        }
        if has_lumb {
            out.apply_spell(base, SpellId::Lumbering);
        }
        if has_shackle {
            out.apply_spell(base, SpellId::Shackle);
        }
        if has_wing_clip {
            out.apply_spell(base, SpellId::WingClip);
        }
        for _ in 0..n_doom {
            out.apply_spell(base, SpellId::ImpendingDoom);
        }
        out
    }
}

/// Non-overflowing 4-byte neural encoding of a cell's active duration (`dur21` `#1621 M5.3`),
/// bit-exact with `python/minions_lattice_learner.py::_make_dur_b2_lut`:
/// - `[0]`: `def_shift_val()` (`0..=15`; high nibble reserved for terrain/blockade via `encode_rdur_cell_with_terrain`)
/// - `[1]`: `def_add.min(255) as u8`
/// - `[2]`:
///   - `bit 7 == 0` (no friendly Wave-5 banners): `(atk_red.min(31)) | (doom_cnt.min(3) << 5)`
///   - `bit 7 == 1` (friendly Wave-5 banners present):
///     `taunt | (sticky << 1) | (undying << 2) | (soul_catcher_cnt.min(3) << 3) | (absorb_cnt.min(3) << 5) | 0x80`
/// - `[3]`: `ward_and_dur_flags` (`doom_cnt` bits `6..=7` of `dur.flags` are masked out):
///   - bit 0: `persistent`
///   - bit 1: `lumbering`
///   - bit 2: `shackle`
///   - bit 3: `wing_clip`
///   - bit 4: `zero_atk` (effective attack is `Attack::Damage(0)`)
///   - bit 5: `has_shield` (`dur.def_shift_val() > 0`)
///   - bits 6..=7: `dur.ward_bonus.min(3) << 6`
///
/// Always `[0, 0, 0, 0]` when `dur.is_empty()`.
#[inline]
pub fn encode_rdur_cell(base: &UnitStats, dur: &UnitDur) -> [u8; RDUR_CHANNELS] {
    if dur.is_empty() {
        return [0; RDUR_CHANNELS];
    }
    let eff = dur.apply_to(*base);
    let atk_red = match (base.attack, eff.attack) {
        (Attack::Damage(b), Attack::Damage(e)) => b.saturating_sub(e),
        _ => 0,
    };
    let def_shift = dur.def_shift_val();
    let mut flags = (dur.flags & (DUR_PERSISTENT | DUR_LUMBERING | DUR_SHACKLE | DUR_WING_CLIP))
        | ((dur.ward_bonus.min(3)) << 6);
    if matches!(eff.attack, Attack::Damage(0)) {
        flags |= 1 << 4;
    }
    if def_shift > 0 {
        flags |= 1 << 5;
    }
    let byte2 = if dur.has_friendly_w5_banners() {
        (dur.has_taunt() as u8)
            | ((dur.has_sticky() as u8) << 1)
            | ((dur.has_undying() as u8) << 2)
            | (dur.soul_catcher_count().min(3) << 3)
            | (dur.absorb_count().min(3) << 5)
            | 0x80
    } else {
        (atk_red.min(31)) | (dur.doom_count().min(3) << 5)
    };
    [def_shift, dur.def_add.min(255) as u8, byte2, flags]
}

/// Pack `(terrain, blockaded)` into a 4-bit code `0..=9` for the high nibble of `rdur[c][0]`
/// (`#1621 M5.3` `dur21`): `tb_code = terrain_0_to_4 + 5 * u8::from(blockaded)`.
#[inline]
pub const fn pack_terrain_blockade_nibble(terrain: Option<TerrainKind>, blockaded: bool) -> u8 {
    let t = match terrain {
        None => 0u8,
        Some(kind) => (kind as u8) + 1,
    };
    t + 5 * (blockaded as u8)
}

/// Wave-3+ `dur21` cell encoder (`#1621 M5.3`): packs `(def_shift & 0x0F) | (tb_code << 4)`
/// into Byte 0 where `tb_code = terrain_0_to_4 + 5 * u8::from(blockaded)` (`0..=9`).
/// Bit-identical to [`encode_rdur_cell`] when `terrain.is_none() && !blockaded`, and supports
/// empty cells (`base == None`) carrying a terrain and/or blockade.
#[inline]
pub fn encode_rdur_cell_with_terrain(
    base: Option<&UnitStats>,
    dur: &UnitDur,
    terrain: Option<TerrainKind>,
    blockaded: bool,
) -> [u8; RDUR_CHANNELS] {
    let mut out = match base {
        Some(b) => encode_rdur_cell(b, dur),
        None => [0; RDUR_CHANNELS],
    };
    let tb_code = pack_terrain_blockade_nibble(terrain, blockaded);
    out[0] = (out[0] & 0x0F) | (tb_code << 4);
    out
}

// ── Split Hot / Cold SpellState (`Opus N14`) ─────────────────────────────────

/// Maximum number of cards in an active spell offer row (`B + 1 + k <= 24`).
pub const MAX_OFFER: usize = 24;

/// Fixed-capacity offer row (`len in 0..=MAX_OFFER`, replacing hardcoded 2-card tuples).
///
/// Unused tail slots `cards[len..]` are kept canonicalized to `SpellId::Fester`, and
/// `PartialEq`/`Eq`/`Hash` compare strictly over `as_slice()`.
#[derive(Clone, Copy, Debug)]
pub struct OfferPool {
    pub cards: [SpellId; MAX_OFFER],
    pub len: u8,
}

impl OfferPool {
    /// Empty offer pool (`len = 0`).
    pub const EMPTY: Self = Self {
        cards: [SpellId::Fester; MAX_OFFER],
        len: 0,
    };

    /// Construct an empty offer pool.
    #[inline]
    pub const fn new() -> Self {
        Self::EMPTY
    }

    /// Construct a 2-card offer pool `(a, b)` (legacy 1-of-2 offer compatibility).
    #[inline]
    pub const fn from_pair(a: SpellId, b: SpellId) -> Self {
        let mut cards = [SpellId::Fester; MAX_OFFER];
        cards[0] = a;
        cards[1] = b;
        Self { cards, len: 2 }
    }

    /// Construct an offer pool from up to `MAX_OFFER` cards.
    #[inline]
    pub fn from_slice(slice: &[SpellId]) -> Self {
        let mut out = Self::EMPTY;
        let n = slice.len().min(MAX_OFFER);
        out.cards[..n].copy_from_slice(&slice[..n]);
        out.len = n as u8;
        out
    }

    /// Number of active cards in the offer row (`<= MAX_OFFER`).
    #[inline]
    pub const fn len(&self) -> usize {
        let n = self.len as usize;
        if n > MAX_OFFER {
            MAX_OFFER
        } else {
            n
        }
    }

    /// True iff `len == 0`.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Active slice `&cards[..len]`.
    #[inline]
    pub fn as_slice(&self) -> &[SpellId] {
        &self.cards[..self.len()]
    }

    /// Return the card at slot `idx`, or `None` if `idx >= len`.
    #[inline]
    pub const fn get(&self, idx: usize) -> Option<SpellId> {
        if idx < self.len() {
            Some(self.cards[idx])
        } else {
            None
        }
    }

    /// Append one card to the offer row; returns `false` if already at `MAX_OFFER`.
    #[inline]
    pub fn push(&mut self, card: SpellId) -> bool {
        let n = self.len();
        if n >= MAX_OFFER {
            return false;
        }
        self.cards[n] = card;
        self.len = (n + 1) as u8;
        true
    }

    /// True iff `card` appears in at least one active offer slot.
    #[inline]
    pub const fn contains(&self, card: SpellId) -> bool {
        let n = self.len();
        let mut i = 0;
        while i < n {
            if (self.cards[i] as u8) == (card as u8) {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Canonical representative slot index for `idx`: smallest `j <= idx` with `cards[j] == cards[idx]`.
    #[inline]
    pub const fn canon_idx(&self, idx: u8) -> u8 {
        let n = self.len();
        let ix = idx as usize;
        if ix >= n {
            return idx;
        }
        let target = self.cards[ix] as u8;
        let mut j = 0;
        while j < ix {
            if (self.cards[j] as u8) == target {
                return j as u8;
            }
            j += 1;
        }
        idx
    }

    /// Bitmask of canonical first-occurrence slots (`bit i` set iff `i < len` and no `j < i`
    /// holds `cards[j] == cards[i]`). Matches `OfferRow.initOfferMaskN` in Lean 4.
    #[inline]
    pub const fn canon_mask(&self) -> u32 {
        let n = self.len();
        let mut mask = 0u32;
        let mut i = 0;
        while i < n {
            let target = self.cards[i] as u8;
            let mut dup = false;
            let mut j = 0;
            while j < i {
                if (self.cards[j] as u8) == target {
                    dup = true;
                    break;
                }
                j += 1;
            }
            if !dup {
                mask |= 1u32 << i;
            }
            i += 1;
        }
        mask
    }

    /// Full bitmask `(1 << len) - 1` of all active slots (`0` when empty).
    #[inline]
    pub const fn full_mask(&self) -> u32 {
        let n = self.len();
        if n == 0 {
            0
        } else {
            (1u32 << n) - 1
        }
    }

    /// True iff all active slots hold the same card (or `len <= 1`).
    #[inline]
    pub const fn all_same(&self) -> bool {
        self.canon_mask().count_ones() <= 1
    }

    /// True iff at least two distinct spell IDs appear in the offer row.
    #[inline]
    pub const fn has_distinct(&self) -> bool {
        self.canon_mask().count_ones() >= 2
    }

    /// Return the first canonical slot index holding `card` that is alive in `alive_mask`.
    #[inline]
    pub const fn first_alive_slot_for(&self, card: SpellId, alive_mask: u32) -> Option<u8> {
        let n = self.len();
        let mut i = 0;
        while i < n {
            if ((alive_mask >> i) & 1) != 0 && (self.cards[i] as u8) == (card as u8) {
                return Some(i as u8);
            }
            i += 1;
        }
        None
    }
}

impl Default for OfferPool {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl PartialEq for OfferPool {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for OfferPool {}

impl Hash for OfferPool {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

/// Spell deck sharing mode (`SharedDeck` legacy single-board default vs `PerTeamDeck` generaling).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DeckMode {
    /// Legacy `--generaling off` mode: one shared deck for both players (bit-identical to `aab0502`).
    #[default]
    SharedDeck,
    /// Generaling / multi-board mode: independent per-team decks with zero cross-team deck coupling.
    PerTeamDeck,
}

/// Zero-`unsafe`, zero-allocation inline small vector for up to 4 elements, spilling to `Vec<T>`
/// only when `len > 4`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum SmallVec4<T> {
    #[default]
    Empty,
    One([T; 1]),
    Two([T; 2]),
    Three([T; 3]),
    Four([T; 4]),
    Heap(Vec<T>),
}

impl<T> SmallVec4<T> {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self::Empty
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Empty => &[],
            Self::One(a) => a,
            Self::Two(a) => a,
            Self::Three(a) => a,
            Self::Four(a) => a,
            Self::Heap(v) => v,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    pub(crate) fn first(&self) -> Option<&T> {
        self.as_slice().first()
    }

    #[inline]
    pub(crate) fn iter(&self) -> Iter<'_, T> {
        self.as_slice().iter()
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        *self = Self::Empty;
    }

    pub(crate) fn push(&mut self, val: T) {
        match replace(self, Self::Empty) {
            Self::Empty => *self = Self::One([val]),
            Self::One([a]) => *self = Self::Two([a, val]),
            Self::Two([a, b]) => *self = Self::Three([a, b, val]),
            Self::Three([a, b, c]) => *self = Self::Four([a, b, c, val]),
            Self::Four([a, b, c, d]) => *self = Self::Heap(vec![a, b, c, d, val]),
            Self::Heap(mut v) => {
                v.push(val);
                *self = Self::Heap(v);
            }
        }
    }
}

const ZERO_SPELL_COUNTS: [u8; NUM_SPELLS] = [0; NUM_SPELLS];

/// Side-1 independent deck and public spent multiset used ONLY under [`DeckMode::PerTeamDeck`].
/// Always `None` under [`DeckMode::SharedDeck`] so legacy `--generaling off` pays zero overhead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerTeamSide1Deck {
    pub deck_counts: [u8; NUM_SPELLS],
    pub pub_spent: [u8; NUM_SPELLS],
}

/// Cold spell state held behind `Arc<SpellColdState>` for copy-on-write sharing
/// across `MinionsState::clone()` during `Fates`/`Moves`/`Spawns` search (`Opus N14`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpellColdState {
    /// Active wave bitmask (`WAVE1_SPELL_MASK` in Wave 1, `FULL_46_SPELL_MASK` when full).
    pub active_mask: u64,
    /// `true`: offer-row draw mode; `false`: 1-card direct draw (for `spell-diff` parity).
    pub offer_mode: bool,
    /// Shared legacy deck vs independent per-team decks (defaults to `SharedDeck`).
    pub deck_mode: DeckMode,
    /// SplitMix64 RNG state for weighted-multiset deck draws and EOT random debt settlement.
    pub deck_seed: u64,
    /// Remaining unseen deck multiset (shared in `SharedDeck`; strictly side 0's deck in `PerTeamDeck`).
    pub deck_counts: [u8; NUM_SPELLS],
    /// Private hands per side (`[side 0, side 1]`).
    pub hands: [[u8; NUM_SPELLS]; 2],
    /// Publicly cast or discarded spells since last reshuffle (shared in `SharedDeck`; side 0 in `PerTeamDeck`).
    pub pub_spent: [u8; NUM_SPELLS],
    /// Private cards each side passed in offers since last reshuffle.
    pub passed: [[u8; NUM_SPELLS]; 2],
    /// Public count of cards each side passed since last reshuffle.
    pub pub_passed_cnt: [u8; 2],
    /// Active mover's current offer row (`None` in direct-draw mode or after `PickSpell`).
    pub offered: Option<OfferPool>,
    /// Under `DeckMode::PerTeamDeck`, side 1's independent deck & public spent multiset.
    /// Always `None` under `DeckMode::SharedDeck`.
    pub per_team_side1: Option<Box<PerTeamSide1Deck>>,
}

impl SpellColdState {
    /// Swap per-side arrays (`hands`, `passed`, `pub_passed_cnt`, and in `PerTeamDeck`
    /// `deck_counts`/`pub_spent` <-> `per_team_side1`) for a 180-degree seat rotation.
    pub fn rotated(&self) -> Self {
        let mut out = self.clone();
        out.hands.swap(0, 1);
        out.passed.swap(0, 1);
        out.pub_passed_cnt.swap(0, 1);
        if let Some(ref mut s1) = out.per_team_side1 {
            swap(&mut out.deck_counts, &mut s1.deck_counts);
            swap(&mut out.pub_spent, &mut s1.pub_spent);
        }
        out
    }

    /// Ensure `per_team_side1` is populated (initializing from `D_full - hands[1] - passed[1]`
    /// if unset) and return a mutable reference to it.
    pub fn ensure_per_team_side1(&mut self) -> &mut PerTeamSide1Deck {
        if self.per_team_side1.is_none() {
            let mut deck1 = full_deck_counts(self.active_mask);
            for i in 0..NUM_SPELLS {
                let used = u16::from(self.hands[1][i]) + u16::from(self.passed[1][i]);
                deck1[i] = deck1[i].saturating_sub(used.min(u16::from(u8::MAX)) as u8);
            }
            self.per_team_side1 = Some(Box::new(PerTeamSide1Deck {
                deck_counts: deck1,
                pub_spent: [0; NUM_SPELLS],
            }));
        }
        self.per_team_side1.as_deref_mut().expect("per_team_side1")
    }

    /// Read `pub_spent` for `side` (shared `pub_spent` in `SharedDeck`; per-team in `PerTeamDeck`).
    #[inline]
    pub fn pub_spent_for(&self, side: u8) -> &[u8; NUM_SPELLS] {
        if self.deck_mode == DeckMode::PerTeamDeck && side == 1 {
            self.per_team_side1
                .as_deref()
                .map_or(&ZERO_SPELL_COUNTS, |s1| &s1.pub_spent)
        } else {
            &self.pub_spent
        }
    }

    /// Read remaining unseen `deck_counts` for `side`.
    #[inline]
    pub fn deck_counts_for(&self, side: u8) -> &[u8; NUM_SPELLS] {
        if self.deck_mode == DeckMode::PerTeamDeck && side == 1 {
            self.per_team_side1
                .as_deref()
                .map_or(&ZERO_SPELL_COUNTS, |s1| &s1.deck_counts)
        } else {
            &self.deck_counts
        }
    }

    /// Record a publicly cast or discarded spell for `side`.
    #[inline]
    pub fn record_spent(&mut self, side: u8, spell: SpellId) {
        let idx = spell.index();
        if self.deck_mode == DeckMode::PerTeamDeck && side == 1 {
            let s1 = self.ensure_per_team_side1();
            s1.pub_spent[idx] = s1.pub_spent[idx].saturating_add(1);
        } else {
            self.pub_spent[idx] = self.pub_spent[idx].saturating_add(1);
        }
    }

    /// Reshuffle `side`'s spent and passed cards back into `side`'s deck without mixing teams.
    /// In `SharedDeck`, reshuffles `pub_spent + passed[0] + passed[1]` into shared `deck_counts`.
    pub fn reshuffle_side(&mut self, side: u8) {
        if self.deck_mode == DeckMode::SharedDeck {
            for i in 0..NUM_SPELLS {
                let add = u16::from(self.pub_spent[i])
                    + u16::from(self.passed[0][i])
                    + u16::from(self.passed[1][i]);
                self.deck_counts[i] = self.deck_counts[i].saturating_add(add as u8);
                self.pub_spent[i] = 0;
                self.passed[0][i] = 0;
                self.passed[1][i] = 0;
            }
            self.pub_passed_cnt = [0, 0];
            return;
        }
        if side == 0 {
            for i in 0..NUM_SPELLS {
                let add = u16::from(self.pub_spent[i]) + u16::from(self.passed[0][i]);
                self.deck_counts[i] = self.deck_counts[i].saturating_add(add as u8);
                self.pub_spent[i] = 0;
                self.passed[0][i] = 0;
            }
            self.pub_passed_cnt[0] = 0;
        } else {
            self.ensure_per_team_side1();
            let s1 = self.per_team_side1.as_deref_mut().expect("per_team_side1");
            for i in 0..NUM_SPELLS {
                let add = u16::from(s1.pub_spent[i]) + u16::from(self.passed[1][i]);
                s1.deck_counts[i] = s1.deck_counts[i].saturating_add(add as u8);
                s1.pub_spent[i] = 0;
                self.passed[1][i] = 0;
            }
            self.pub_passed_cnt[1] = 0;
        }
    }

    /// Reshuffle spent/passed cards back into `deck_counts` (shared in `SharedDeck`; side 0 in `PerTeamDeck`).
    pub fn reshuffle(&mut self) {
        self.reshuffle_side(0);
    }

    /// Draw a single card for `side` from `side`'s deck, reshuffling `side` first if empty.
    pub fn draw_one_for(&mut self, side: u8) -> Option<SpellId> {
        if self.deck_mode == DeckMode::SharedDeck || side == 0 {
            if multiset_total(&self.deck_counts) == 0 {
                self.reshuffle_side(0);
            }
            draw_weighted_from_counts(&mut self.deck_counts, &mut self.deck_seed)
        } else {
            self.ensure_per_team_side1();
            if multiset_total(&self.per_team_side1.as_deref().unwrap().deck_counts) == 0 {
                self.reshuffle_side(1);
            }
            let s1 = self.per_team_side1.as_deref_mut().expect("per_team_side1");
            draw_weighted_from_counts(&mut s1.deck_counts, &mut self.deck_seed)
        }
    }

    /// Draw a single card from `deck_counts` (side 0 in `PerTeamDeck`), reshuffling first if empty.
    pub fn draw_one(&mut self) -> Option<SpellId> {
        self.draw_one_for(0)
    }

    /// Draw a 1-of-2 offer for `side` (`a` then `b`, reshuffling `side` between draws if needed).
    pub fn draw_offer_for(&mut self, side: u8) -> Option<OfferPool> {
        let a = self.draw_one_for(side)?;
        let Some(b) = self.draw_one_for(side) else {
            if self.deck_mode == DeckMode::PerTeamDeck && side == 1 {
                let s1 = self.ensure_per_team_side1();
                s1.deck_counts[a.index()] = s1.deck_counts[a.index()].saturating_add(1);
            } else {
                self.deck_counts[a.index()] = self.deck_counts[a.index()].saturating_add(1);
            }
            return None;
        };
        Some(OfferPool::from_pair(a, b))
    }

    /// Draw a 1-of-2 offer (`a` then `b`) for side 0 (or shared deck in `SharedDeck`).
    pub fn draw_offer(&mut self) -> Option<OfferPool> {
        self.draw_offer_for(0)
    }

    /// Draw up to `n.min(MAX_OFFER)` cards for `side` into an [`OfferPool`], reshuffling if needed.
    pub fn draw_offer_n_for(&mut self, side: u8, n: usize) -> Option<OfferPool> {
        let cap = n.min(MAX_OFFER);
        let mut pool = OfferPool::new();
        for _ in 0..cap {
            let Some(c) = self.draw_one_for(side) else {
                break;
            };
            pool.push(c);
        }
        if pool.is_empty() {
            None
        } else {
            Some(pool)
        }
    }

    /// Draw up to `n.min(MAX_OFFER)` cards into an [`OfferPool`] for side 0 / shared deck.
    pub fn draw_offer_n(&mut self, n: usize) -> Option<OfferPool> {
        self.draw_offer_n_for(0, n)
    }

    /// Total cards held in `side`'s hand.
    #[inline]
    pub fn hand_size(&self, side: u8) -> u16 {
        multiset_total(&self.hands[side as usize])
    }

    /// Verify exact deck conservation law:
    /// - In `DeckMode::SharedDeck`: `deck_counts + hands[0] + hands[1] + offered + pub_spent + passed[0] + passed[1] == D_full(active_mask)`.
    /// - In `DeckMode::PerTeamDeck`: when `per_team_side1` is present, BOTH team 0 and team 1
    ///   conserve `D_full(active_mask)` independently (with `offered` belonging to either mover 0
    ///   or mover 1); when `per_team_side1` is absent, both sides stay `<= D_full(active_mask)`.
    pub fn check_conservation(&self) -> bool {
        let full = full_deck_counts(self.active_mask);
        if self.deck_mode == DeckMode::PerTeamDeck {
            let mut sum0 = [0u16; NUM_SPELLS];
            let mut sum1 = [0u16; NUM_SPELLS];
            let s1_deck = self.per_team_side1.as_deref().map(|s1| &s1.deck_counts);
            let s1_spent = self.per_team_side1.as_deref().map(|s1| &s1.pub_spent);
            for i in 0..NUM_SPELLS {
                sum0[i] = u16::from(self.deck_counts[i])
                    + u16::from(self.hands[0][i])
                    + u16::from(self.pub_spent[i])
                    + u16::from(self.passed[0][i]);
                sum1[i] = u16::from(s1_deck.map_or(0, |d| d[i]))
                    + u16::from(self.hands[1][i])
                    + u16::from(s1_spent.map_or(0, |p| p[i]))
                    + u16::from(self.passed[1][i]);
            }
            let mut off = [0u16; NUM_SPELLS];
            if let Some(pool) = self.offered {
                for &c in pool.as_slice() {
                    off[c.index()] += 1;
                }
            }
            if self.per_team_side1.is_some() {
                let s0_off_ok = (0..NUM_SPELLS).all(|i| {
                    sum0[i] + off[i] == u16::from(full[i]) && sum1[i] == u16::from(full[i])
                });
                let s1_off_ok = (0..NUM_SPELLS).all(|i| {
                    sum0[i] == u16::from(full[i]) && sum1[i] + off[i] == u16::from(full[i])
                });
                return s0_off_ok || s1_off_ok;
            }
            let s0_le = (0..NUM_SPELLS).all(|i| {
                sum0[i] + off[i] <= u16::from(full[i]) && sum1[i] <= u16::from(full[i])
            });
            let s1_le = (0..NUM_SPELLS).all(|i| {
                sum0[i] <= u16::from(full[i]) && sum1[i] + off[i] <= u16::from(full[i])
            });
            return s0_le || s1_le;
        }
        let mut sum = [0u16; NUM_SPELLS];
        for i in 0..NUM_SPELLS {
            sum[i] = u16::from(self.deck_counts[i])
                + u16::from(self.hands[0][i])
                + u16::from(self.hands[1][i])
                + u16::from(self.pub_spent[i])
                + u16::from(self.passed[0][i])
                + u16::from(self.passed[1][i]);
        }
        if let Some(pool) = self.offered {
            for &c in pool.as_slice() {
                sum[c.index()] += 1;
            }
        }
        for i in 0..NUM_SPELLS {
            if sum[i] != u16::from(full[i]) {
                return false;
            }
        }
        true
    }
}

/// Single-use turn-local spawn grant placed on a ready unit by `LesserSpawn` (`reach = 1`)
/// or `Farspawn` (`reach = 2`), with monotonic `order` (`1..=255`, matching `game.py:7317`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct SpawnGrant {
    pub cell: u8,
    pub reach: u8,
    pub order: u8,
}

/// Boxed per-state spell engine state (`None` on `MinionsState` when `!spells_enabled`).
///
/// Hot fields (`unit_durs`, `dmg_hi`, `mana`, `inf_mana`, `mana_drains`, `has_any_dur`,
/// and turn-local Cat-3 spawn grants) live inline; cold deck/hand fields live behind
/// `Arc<SpellColdState>`.
#[derive(Debug, Eq)]
pub struct SpellState {
    /// Per-cell active EOT durations (`8B` each).
    pub unit_durs: [UnitDur; NUM_CELLS],
    /// Exact `u16` enemy damage per cell (prevents 5-bit `pstate` overflow on stacked `Shield`).
    pub dmg_hi: [u16; NUM_CELLS],
    /// Active side's current mana (can be negative via `drain` or ward/sorcery debt).
    pub mana: i8,
    /// Active side's turn-local `mana_well` flag (`NECRO_MANA` is checked via `necros[side]`).
    pub inf_mana: bool,
    /// Pending `drain` counts to apply at each side's next turn start.
    pub mana_drains: [u8; 2],
    /// O(1) fast-path guard: `true` iff at least one `unit_durs[i]` is non-empty.
    pub has_any_dur: bool,
    /// Bitboard of active-side units granted `SpellId::Spawn` (`spawn = true`, non-banner) until EOT.
    pub turn_spawn_grant: Bb,
    /// Active turn-local single-use `LesserSpawn` (`reach=1`) / `Farspawn` (`reach=2`) banners.
    pub spawn_grants: [SpawnGrant; MAX_SPAWN_GRANTS],
    /// Number of active entries in `spawn_grants[..n_spawn_grants]`.
    pub n_spawn_grants: u8,
    /// Monotonic counter (`1..=255`) assigned to newly cast `LesserSpawn`/`Farspawn` grants.
    pub next_grant_order: u8,
    /// Persistent singleton terrain cell per [`TerrainKind`] (`[Firestorm, Earthquake, Flood, Whirlwind]`; `NO_CELL` when absent).
    pub terrains: [u8; NUM_TERRAINS],
    /// Active `Blockade` hex bitboards indexed by caster side (`[side 0, side 1]`; cleared at start of caster's next turn).
    pub blockades: [Bb; 2],
    /// Per-side flag set on the turn `PickNecro(7)` (`NECRO_TERRAIN`) was chosen (blocks native `SpawnTerrain` on that turn only).
    pub terrain_necro_just_picked: [bool; 2],
    /// Turn-local `Repeat` armed flag (`game.py:455`): next non-duration cast bounces back to hand.
    pub repeat_spell: bool,
    /// Turn-local `CriticalHit` stacks on enemy minions (`0..=255`; 1 stack consumed per strike -> `2x`).
    pub crit_stacks: [u8; NUM_CELLS],
    /// Turn-local most recent attack/Cat-1c target cell per friendly unit (`NO_CELL` = none or left play).
    pub last_attack_target: [u8; NUM_CELLS],
    /// Turn-local bitboard of enemy cells currently unattackable by the active side due to `ForceBack` until EOT.
    pub force_backed: Bb,
    /// Copy-on-write cold deck/hand state (`Arc::make_mut` on mutation).
    pub cold: Arc<SpellColdState>,
}

impl Clone for SpellState {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            unit_durs: self.unit_durs,
            dmg_hi: self.dmg_hi,
            mana: self.mana,
            inf_mana: self.inf_mana,
            mana_drains: self.mana_drains,
            has_any_dur: self.has_any_dur,
            turn_spawn_grant: self.turn_spawn_grant,
            spawn_grants: self.spawn_grants,
            n_spawn_grants: self.n_spawn_grants,
            next_grant_order: self.next_grant_order,
            terrains: self.terrains,
            blockades: self.blockades,
            terrain_necro_just_picked: self.terrain_necro_just_picked,
            repeat_spell: self.repeat_spell,
            crit_stacks: self.crit_stacks,
            last_attack_target: self.last_attack_target,
            force_backed: self.force_backed,
            cold: Arc::clone(&self.cold),
        }
    }

    #[inline]
    fn clone_from(&mut self, source: &Self) {
        self.unit_durs = source.unit_durs;
        self.dmg_hi = source.dmg_hi;
        self.mana = source.mana;
        self.inf_mana = source.inf_mana;
        self.mana_drains = source.mana_drains;
        self.has_any_dur = source.has_any_dur;
        self.turn_spawn_grant = source.turn_spawn_grant;
        let src_n = (source.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        let dst_n = (self.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        if src_n > 0 {
            self.spawn_grants[..src_n].copy_from_slice(&source.spawn_grants[..src_n]);
        }
        if dst_n > src_n {
            self.spawn_grants[src_n..dst_n].fill(SpawnGrant::default());
        }
        self.n_spawn_grants = source.n_spawn_grants;
        self.next_grant_order = source.next_grant_order;
        self.terrains = source.terrains;
        self.blockades = source.blockades;
        self.terrain_necro_just_picked = source.terrain_necro_just_picked;
        self.repeat_spell = source.repeat_spell;
        self.crit_stacks = source.crit_stacks;
        self.last_attack_target = source.last_attack_target;
        self.force_backed = source.force_backed;
        if !Arc::ptr_eq(&self.cold, &source.cold) {
            if let Some(dst_cold) = Arc::get_mut(&mut self.cold) {
                *dst_cold = (*source.cold).clone();
            } else {
                self.cold = Arc::clone(&source.cold);
            }
        }
    }
}

impl PartialEq for SpellState {
    fn eq(&self, other: &Self) -> bool {
        let n = (self.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        let m = (other.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        self.mana == other.mana
            && self.has_any_dur == other.has_any_dur
            && self.inf_mana == other.inf_mana
            && self.repeat_spell == other.repeat_spell
            && self.n_spawn_grants == other.n_spawn_grants
            && self.next_grant_order == other.next_grant_order
            && self.mana_drains == other.mana_drains
            && self.terrain_necro_just_picked == other.terrain_necro_just_picked
            && self.turn_spawn_grant == other.turn_spawn_grant
            && self.force_backed == other.force_backed
            && self.terrains == other.terrains
            && self.blockades == other.blockades
            && self.spawn_grants[..n] == other.spawn_grants[..m]
            && self.dmg_hi == other.dmg_hi
            && self.crit_stacks == other.crit_stacks
            && self.last_attack_target == other.last_attack_target
            && self.unit_durs == other.unit_durs
            && (Arc::ptr_eq(&self.cold, &other.cold) || *self.cold == *other.cold)
    }
}

impl SpellState {
    /// Encode the dual-hand world `rspell_world` tensor (`[5, 46]`):
    /// `[my_hand, opp_hand, pub_spent, my_passed, offer_mask]`.
    /// MUST ONLY be called on determinized world states inside `Tier1` (or completed self-play
    /// training targets), NEVER on real un-determinized hidden opponent hands during play.
    pub fn encode_world_rspell(&self, side: u8) -> [[u8; NUM_SPELLS]; RSPELL_WORLD_CHANNELS] {
        let me = (side & 1) as usize;
        let opp = 1 - me;
        let c = &self.cold;
        let mut offer_mask = [0u8; NUM_SPELLS];
        if let Some(pool) = c.offered {
            for &card in pool.as_slice() {
                offer_mask[card.index()] = offer_mask[card.index()].saturating_add(1);
            }
        }
        [
            c.hands[me],
            c.hands[opp],
            *c.pub_spent_for(side),
            c.passed[me],
            offer_mask,
        ]
    }

    /// Allocate a `Box<SpellState>` directly from `self` in one heap copy + `Arc::clone`,
    /// avoiding a 1.35 KiB stack intermediate copy on `MinionsState::clone()`.
    #[inline]
    pub(crate) fn clone_boxed(&self) -> Box<Self> {
        let mut uninit = Box::<Self>::new_uninit();
        let dst = uninit.as_mut_ptr();
        // SAFETY: `dst` is valid, aligned, and non-overlapping with `self`. We bitwise-copy
        // all fields once and immediately overwrite `cold` via `ptr_write` (which does not
        // drop the raw copied bytes) with a properly refcounted `Arc::clone(&self.cold)`.
        unsafe {
            copy_nonoverlapping(self as *const Self, dst, 1);
            ptr_write(addr_of_mut!((*dst).cold), Arc::clone(&self.cold));
            uninit.assume_init()
        }
    }
    /// Construct an initial Turn-0 `SpellState` (`W43` start tempo):
    /// - Initializes `deck_counts = full_deck_counts(active_mask)`
    /// - If `offer_mode == true`, keeps `hands = [[0; NUM_SPELLS]; 2]` and draws ONLY Yellow's
    ///   Turn-0 playable 1-of-2 `offered` pair (no blind starter draws on Turn 0 / Turn 1).
    /// - If `offer_mode == false` (direct-draw parity mode), deals 1 initial card into `hands[0]`.
    pub fn new(active_mask: u64, offer_mode: bool, seed: u64) -> Self {
        let mut cold = SpellColdState {
            active_mask,
            offer_mode,
            deck_mode: DeckMode::SharedDeck,
            deck_seed: seed,
            deck_counts: full_deck_counts(active_mask),
            hands: [[0; NUM_SPELLS]; 2],
            pub_spent: [0; NUM_SPELLS],
            passed: [[0; NUM_SPELLS]; 2],
            pub_passed_cnt: [0, 0],
            offered: None,
            per_team_side1: None,
        };
        if offer_mode {
            cold.offered = cold.draw_offer();
        } else if let Some(c0) = cold.draw_one() {
            cold.hands[0][c0.index()] += 1;
        }
        Self {
            unit_durs: [UnitDur::EMPTY; NUM_CELLS],
            dmg_hi: [0; NUM_CELLS],
            mana: 0,
            inf_mana: false,
            mana_drains: [0, 0],
            has_any_dur: false,
            turn_spawn_grant: 0,
            spawn_grants: [SpawnGrant::default(); MAX_SPAWN_GRANTS],
            n_spawn_grants: 0,
            next_grant_order: 0,
            terrains: [NO_CELL; NUM_TERRAINS],
            blockades: [0; 2],
            terrain_necro_just_picked: [false; 2],
            repeat_spell: false,
            crit_stacks: [0; NUM_CELLS],
            last_attack_target: [NO_CELL; NUM_CELLS],
            force_backed: 0,
            cold: Arc::new(cold),
        }
    }

    /// Construct an empty-hand `SpellState` (useful for deterministic unit tests and `spell-diff`
    /// replay injection where hands/draws are populated explicitly).
    pub fn empty_hands(active_mask: u64, offer_mode: bool, seed: u64) -> Self {
        let cold = SpellColdState {
            active_mask,
            offer_mode,
            deck_mode: DeckMode::SharedDeck,
            deck_seed: seed,
            deck_counts: full_deck_counts(active_mask),
            hands: [[0; NUM_SPELLS]; 2],
            pub_spent: [0; NUM_SPELLS],
            passed: [[0; NUM_SPELLS]; 2],
            pub_passed_cnt: [0, 0],
            offered: None,
            per_team_side1: None,
        };
        Self {
            unit_durs: [UnitDur::EMPTY; NUM_CELLS],
            dmg_hi: [0; NUM_CELLS],
            mana: 0,
            inf_mana: false,
            mana_drains: [0, 0],
            has_any_dur: false,
            turn_spawn_grant: 0,
            spawn_grants: [SpawnGrant::default(); MAX_SPAWN_GRANTS],
            n_spawn_grants: 0,
            next_grant_order: 0,
            terrains: [NO_CELL; NUM_TERRAINS],
            blockades: [0; 2],
            terrain_necro_just_picked: [false; 2],
            repeat_spell: false,
            crit_stacks: [0; NUM_CELLS],
            last_attack_target: [NO_CELL; NUM_CELLS],
            force_backed: 0,
            cold: Arc::new(cold),
        }
    }

    /// Union of both sides' active `Blockade` hex bitboards.
    #[inline]
    pub const fn all_blockades(&self) -> Bb {
        self.blockades[0] | self.blockades[1]
    }

    /// Bitboard of all currently placed singleton terrain hexes.
    #[inline]
    pub fn terrains_bb(&self) -> Bb {
        let mut bb: Bb = 0;
        for &c in &self.terrains {
            if (c as usize) < NUM_CELLS {
                bb |= bit(c);
            }
        }
        bb
    }

    /// Which singleton terrain occupies `cell`, if any.
    #[inline]
    pub const fn terrain_at(&self, cell: u8) -> Option<TerrainKind> {
        if (cell as usize) >= NUM_CELLS {
            return None;
        }
        let mut i = 0;
        while i < NUM_TERRAINS {
            if self.terrains[i] == cell {
                return Some(TerrainKind::ALL[i]);
            }
            i += 1;
        }
        None
    }

    /// O(1) check whether any persistent terrain or blockade is currently on the board.
    #[inline]
    pub const fn has_any_terrain_or_blockade(&self) -> bool {
        self.all_blockades() != 0
            || self.terrains[0] != NO_CELL
            || self.terrains[1] != NO_CELL
            || self.terrains[2] != NO_CELL
            || self.terrains[3] != NO_CELL
    }

    /// Clear all board-scoped terrains, blockades, and selection-turn terrain-necro flags
    /// (called on `reset_board`).
    #[inline]
    pub fn clear_board_terrains_and_blockades(&mut self) {
        self.terrains = [NO_CELL; NUM_TERRAINS];
        self.blockades = [0; 2];
        self.terrain_necro_just_picked = [false; 2];
    }

    #[inline]
    pub fn cold_mut(&mut self) -> &mut SpellColdState {
        Arc::make_mut(&mut self.cold)
    }

    /// Recompute `has_any_dur` from `unit_durs`.
    #[inline]
    pub fn refresh_has_any_dur(&mut self) {
        self.has_any_dur = self.unit_durs.iter().any(|d| !d.is_empty());
    }

    /// Zero all turn-local spawn grants (called on `end_turn`, `resign_board`, and `reset_board`).
    #[inline]
    pub fn clear_turn_local_grants(&mut self) {
        self.turn_spawn_grant = 0;
        self.spawn_grants = [SpawnGrant::default(); MAX_SPAWN_GRANTS];
        self.n_spawn_grants = 0;
        self.next_grant_order = 0;
    }

    /// Zero turn-local Wave-4/6 combat state (`crit_stacks`, `last_attack_target`, `force_backed`),
    /// optionally clearing `repeat_spell` (`clear_repeat = false` on mid-turn `same_turn` reset).
    #[inline]
    pub fn clear_turn_local_combat(&mut self, clear_repeat: bool) {
        if clear_repeat {
            self.repeat_spell = false;
        }
        self.crit_stacks = [0; NUM_CELLS];
        self.last_attack_target = [NO_CELL; NUM_CELLS];
        self.force_backed = 0;
    }

    /// Clear Wave-4/6 per-cell combat state when a unit leaves `cell`, sweeping any
    /// `last_attack_target` pointing to `cell` back to `NO_CELL` (`#1617 M1.3`) and
    /// clearing its `force_backed` bit (never called on `Undying` revive).
    #[inline]
    pub fn clear_cell_combat_state(&mut self, cell: u8) {
        let idx = cell as usize;
        self.crit_stacks[idx] = 0;
        self.last_attack_target[idx] = NO_CELL;
        self.force_backed &= !bit(cell);
        for x in &mut self.last_attack_target {
            *x = if *x == cell { NO_CELL } else { *x };
        }
    }

    /// Relocate Wave-4 per-cell combat state when a single friendly unit moves from `from` to `to`.
    /// Note: Wave-6 enemy displacement spells (e.g. `Stumble`/`ForceBack`) MUST ALSO remap
    /// `for x in &mut self.last_attack_target { if *x == from { *x = to; } }` (`#1617 M1.3`).
    #[inline]
    pub fn relocate_cell_combat_state(&mut self, from: u8, to: u8) {
        let f = from as usize;
        let t = to as usize;
        self.crit_stacks[t] = self.crit_stacks[f];
        self.crit_stacks[f] = 0;
        self.last_attack_target[t] = self.last_attack_target[f];
        self.last_attack_target[f] = NO_CELL;
    }

    /// Swap Wave-4 per-cell combat state for two friendly units swapped by `Portal`.
    #[inline]
    pub fn swap_cell_combat_state(&mut self, a: u8, b: u8) {
        let ai = a as usize;
        let bi = b as usize;
        self.crit_stacks.swap(ai, bi);
        self.last_attack_target.swap(ai, bi);
    }

    /// Active slice of single-use spawn grants (`spawn_grants[..n_spawn_grants]`).
    #[inline]
    pub fn spawn_grants_slice(&self) -> &[SpawnGrant] {
        &self.spawn_grants[..(self.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS)]
    }

    /// Push a turn-local single-use spawn grant (`reach = 1` for `LesserSpawn`, `2` for `Farspawn`).
    #[inline]
    pub fn push_spawn_grant(&mut self, cell: u8, reach: u8) -> bool {
        let n = self.n_spawn_grants as usize;
        if n >= MAX_SPAWN_GRANTS {
            return false;
        }
        self.next_grant_order = self.next_grant_order.saturating_add(1);
        self.spawn_grants[n] = SpawnGrant {
            cell,
            reach,
            order: self.next_grant_order,
        };
        self.n_spawn_grants += 1;
        true
    }

    /// Remove the active single-use spawn grant at index `idx`, preserving relative order.
    #[inline]
    pub fn remove_spawn_grant_at(&mut self, idx: usize) {
        let n = (self.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        if idx >= n {
            return;
        }
        for i in idx + 1..n {
            self.spawn_grants[i - 1] = self.spawn_grants[i];
        }
        self.spawn_grants[n - 1] = SpawnGrant::default();
        self.n_spawn_grants = (n - 1) as u8;
    }

    /// Remove all turn-local spawn grants anchored on `cell` (when the unit leaves the board).
    #[inline]
    pub fn clear_cell_spawn_grants(&mut self, cell: u8) {
        self.turn_spawn_grant &= !bit(cell);
        let n = (self.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        let mut w = 0usize;
        for r in 0..n {
            if self.spawn_grants[r].cell != cell {
                self.spawn_grants[w] = self.spawn_grants[r];
                w += 1;
            }
        }
        for slot in &mut self.spawn_grants[w..n] {
            *slot = SpawnGrant::default();
        }
        self.n_spawn_grants = w as u8;
    }

    /// Relocate turn-local spawn grants when a single unit moves from `from` to `to`.
    #[inline]
    pub fn relocate_cell_spawn_grants(&mut self, from: u8, to: u8) {
        let had = (self.turn_spawn_grant & bit(from)) != 0;
        self.turn_spawn_grant &= !bit(from);
        if had {
            self.turn_spawn_grant |= bit(to);
        } else {
            self.turn_spawn_grant &= !bit(to);
        }
        let n = (self.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        for g in &mut self.spawn_grants[..n] {
            if g.cell == from {
                g.cell = to;
            }
        }
    }

    /// Rotate board-indexed arrays (`unit_durs`, `dmg_hi`, `crit_stacks`, `last_attack_target`,
    /// `turn_spawn_grant`, `spawn_grants`) by 180 degrees via `rot(i)` / `rot_bb` and swap
    /// per-side arrays (`hands`, `passed`, `pub_passed_cnt`, `mana_drains`).
    pub fn rotated(&self) -> Self {
        let mut unit_durs = [UnitDur::EMPTY; NUM_CELLS];
        let mut dmg_hi = [0u16; NUM_CELLS];
        let mut crit_stacks = [0u8; NUM_CELLS];
        let mut last_attack_target = [NO_CELL; NUM_CELLS];
        for i in 0..NUM_CELLS {
            let j = rot(i);
            unit_durs[j] = self.unit_durs[i];
            dmg_hi[j] = self.dmg_hi[i];
            crit_stacks[j] = self.crit_stacks[i];
            let lat = self.last_attack_target[i];
            last_attack_target[j] = if lat != NO_CELL && (lat as usize) < NUM_CELLS {
                rot(lat as usize) as u8
            } else {
                NO_CELL
            };
        }
        let n = (self.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        let mut spawn_grants = [SpawnGrant::default(); MAX_SPAWN_GRANTS];
        for i in 0..n {
            let g = self.spawn_grants[i];
            spawn_grants[i] = SpawnGrant {
                cell: if (g.cell as usize) < NUM_CELLS {
                    rot(g.cell as usize) as u8
                } else {
                    g.cell
                },
                reach: g.reach,
                order: g.order,
            };
        }
        let cold = self.cold.rotated();
        let mut mana_drains = self.mana_drains;
        mana_drains.swap(0, 1);
        let mut terrains = [NO_CELL; NUM_TERRAINS];
        for (dst, &c) in terrains.iter_mut().zip(self.terrains.iter()) {
            *dst = if c != NO_CELL && (c as usize) < NUM_CELLS {
                rot(c as usize) as u8
            } else {
                c
            };
        }
        let blockades = [rot_bb(self.blockades[1]), rot_bb(self.blockades[0])];
        let terrain_necro_just_picked = [
            self.terrain_necro_just_picked[1],
            self.terrain_necro_just_picked[0],
        ];
        Self {
            unit_durs,
            dmg_hi,
            mana: self.mana,
            inf_mana: self.inf_mana,
            mana_drains,
            has_any_dur: self.has_any_dur,
            turn_spawn_grant: rot_bb(self.turn_spawn_grant),
            spawn_grants,
            n_spawn_grants: n as u8,
            next_grant_order: self.next_grant_order,
            terrains,
            blockades,
            terrain_necro_just_picked,
            repeat_spell: self.repeat_spell,
            crit_stacks,
            last_attack_target,
            force_backed: rot_bb(self.force_backed),
            cold: Arc::new(cold),
        }
    }

    /// Settle residual negative `self.mana` for `side` by uniform random discard over the
    /// entire `hands[side]` (cantrips included, matching `game.py:9870-9899`).
    /// If `hands[side]` becomes empty while `mana < 0`, clamps `mana` to `0` (`W5`).
    /// Uses a domain-separated local RNG stream derived from `(deck_seed, side)` without
    /// mutating `deck_seed`, so leaving mana debt can never shift subsequent deck/offer draws.
    /// Returns the list of discarded spells (in discard order).
    pub fn settle_mana_debt_random(&mut self, side: u8) -> Vec<SpellId> {
        const SALT_DEBT_DISCARD: u64 = 0x5E77_1E0D_EB75_A171;
        let mut discarded = Vec::new();
        if self.mana >= 0 {
            return discarded;
        }
        let s = side as usize;
        let cold = Arc::make_mut(&mut self.cold);
        let mut debt_rng = cold.deck_seed ^ SALT_DEBT_DISCARD ^ (u64::from(side) << 56);
        let _ = splitmix64_next(&mut debt_rng);
        while self.mana < 0 {
            let Some(sp) = draw_weighted_from_counts(&mut cold.hands[s], &mut debt_rng)
            else {
                self.mana = 0;
                break;
            };
            cold.record_spent(side, sp);
            self.mana = self.mana.saturating_add(1);
            discarded.push(sp);
        }
        discarded
    }

    /// Settle residual negative `self.mana` for `side` using an explicit replay discard sequence
    /// (for deterministic `spell-diff` parity against Python's `manaDebtDiscards`).
    pub fn settle_mana_debt_replay(&mut self, side: u8, replay_discards: &[SpellId]) -> Result<()> {
        let s = side as usize;
        let cold = Arc::make_mut(&mut self.cold);
        for &sp in replay_discards {
            if self.mana >= 0 {
                bail!("replay mana-debt discard {sp} provided with non-negative mana {}", self.mana);
            }
            if cold.hands[s][sp.index()] == 0 {
                bail!("replay mana-debt discard {sp} not in side {side}'s hand");
            }
            cold.hands[s][sp.index()] -= 1;
            cold.record_spent(side, sp);
            self.mana = self.mana.saturating_add(1);
        }
        if self.mana < 0 {
            if multiset_total(&cold.hands[s]) == 0 {
                self.mana = 0;
            } else {
                bail!(
                    "replay mana-debt discards incomplete: mana={} with {} cards still in hand",
                    self.mana,
                    multiset_total(&cold.hands[s])
                );
            }
        }
        Ok(())
    }

    /// Auto-collapse an all-identical offer (`[a, a, ...]`) for `side`:
    /// increments `hands[side][a]` by `1`, adds `(len - 1)` copies to `passed[side][a]` and
    /// `pub_passed_cnt[side]`, and clears `offered`.
    pub fn auto_collapse_identical_offer(&mut self, side: u8) -> bool {
        let Some(pool) = self.cold.offered else {
            return false;
        };
        if pool.is_empty() || !pool.all_same() {
            return false;
        }
        let a = pool.cards[0];
        let pass_n = (pool.len() - 1) as u8;
        let s = side as usize;
        let cold = Arc::make_mut(&mut self.cold);
        cold.hands[s][a.index()] = cold.hands[s][a.index()].saturating_add(1);
        if pass_n > 0 {
            cold.passed[s][a.index()] = cold.passed[s][a.index()].saturating_add(pass_n);
            cold.pub_passed_cnt[s] = cold.pub_passed_cnt[s].saturating_add(pass_n);
        }
        cold.offered = None;
        true
    }
}

// ── Zero-Leak Observable View & PIMC Posterior Determinizer (`W4`) ──────────

/// Mover-observable-ONLY projection of [`SpellState`].
///
/// Structurally excludes `hands[opp]`, `passed[opp]`, `deck_counts`, and `deck_seed`
/// so neural inputs, `obs_hash`, and caches can NEVER leak opponent private cards or deck order.
#[derive(Clone, Debug, Eq)]
pub struct ObservableSpellView {
    pub active_mask: u64,
    pub offer_mode: bool,
    pub deck_mode: DeckMode,
    pub my_hand: [u8; NUM_SPELLS],
    pub pub_spent: [u8; NUM_SPELLS],
    pub my_passed: [u8; NUM_SPELLS],
    pub pub_passed_cnt: [u8; 2], // [me, opp]
    pub opp_hand_size: u16,
    pub offered: Option<OfferPool>,
    pub mana: i8,
    pub inf_mana: bool,
    pub mana_drains: [u8; 2], // [me, opp]
    pub unit_durs: [UnitDur; NUM_CELLS],
    pub turn_spawn_grant: Bb,
    pub spawn_grants: [SpawnGrant; MAX_SPAWN_GRANTS],
    pub n_spawn_grants: u8,
    pub terrains: [u8; NUM_TERRAINS],
    pub blockades: [Bb; 2], // [me, opp]
    pub terrain_necro_just_picked: [bool; 2], // [me, opp]
    pub repeat_spell: bool,
    pub crit_stacks: [u8; NUM_CELLS],
    pub last_attack_target: [u8; NUM_CELLS],
    pub force_backed: Bb,
}

impl PartialEq for ObservableSpellView {
    fn eq(&self, other: &Self) -> bool {
        let n = (self.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        let m = (other.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        self.active_mask == other.active_mask
            && self.offer_mode == other.offer_mode
            && self.deck_mode == other.deck_mode
            && self.my_hand == other.my_hand
            && self.pub_spent == other.pub_spent
            && self.my_passed == other.my_passed
            && self.pub_passed_cnt == other.pub_passed_cnt
            && self.opp_hand_size == other.opp_hand_size
            && self.offered == other.offered
            && self.mana == other.mana
            && self.inf_mana == other.inf_mana
            && self.mana_drains == other.mana_drains
            && self.unit_durs == other.unit_durs
            && self.turn_spawn_grant == other.turn_spawn_grant
            && self.n_spawn_grants == other.n_spawn_grants
            && self.spawn_grants[..n] == other.spawn_grants[..m]
            && self.terrains == other.terrains
            && self.blockades == other.blockades
            && self.terrain_necro_just_picked == other.terrain_necro_just_picked
            && self.repeat_spell == other.repeat_spell
            && self.crit_stacks == other.crit_stacks
            && self.last_attack_target == other.last_attack_target
            && self.force_backed == other.force_backed
    }
}

impl ObservableSpellView {
    /// Extract the mover-observable view for `mover` (`0` or `1`) from `sp`.
    /// Note: `unit_durs` is copied in the caller's coordinate frame (canonical if `state` is canonical).
    pub fn from_spell_state(sp: &SpellState, mover: u8) -> Self {
        let me = mover as usize;
        let opp = 1 - me;
        let c = &sp.cold;
        let n = (sp.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        let mut spawn_grants = [SpawnGrant::default(); MAX_SPAWN_GRANTS];
        spawn_grants[..n].copy_from_slice(&sp.spawn_grants[..n]);
        Self {
            active_mask: c.active_mask,
            offer_mode: c.offer_mode,
            deck_mode: c.deck_mode,
            my_hand: c.hands[me],
            pub_spent: *c.pub_spent_for(mover),
            my_passed: c.passed[me],
            pub_passed_cnt: [c.pub_passed_cnt[me], c.pub_passed_cnt[opp]],
            opp_hand_size: c.hand_size(opp as u8),
            offered: c.offered,
            mana: sp.mana,
            inf_mana: sp.inf_mana,
            mana_drains: [sp.mana_drains[me], sp.mana_drains[opp]],
            unit_durs: sp.unit_durs,
            turn_spawn_grant: sp.turn_spawn_grant,
            spawn_grants,
            n_spawn_grants: n as u8,
            terrains: sp.terrains,
            blockades: [sp.blockades[me], sp.blockades[opp]],
            terrain_necro_just_picked: [
                sp.terrain_necro_just_picked[me],
                sp.terrain_necro_just_picked[opp],
            ],
            repeat_spell: sp.repeat_spell,
            crit_stacks: sp.crit_stacks,
            last_attack_target: sp.last_attack_target,
            force_backed: sp.force_backed,
        }
    }

    /// Encode the `rspell` / `nspell` tensor (`[4, 46]`):
    /// `[my_hand, pub_spent, my_passed, offer_mask]` (184 bytes, zero opponent private info).
    pub fn encode_rspell(&self) -> [[u8; NUM_SPELLS]; RSPELL_CHANNELS] {
        let mut offer_mask = [0u8; NUM_SPELLS];
        if let Some(pool) = self.offered {
            for &c in pool.as_slice() {
                offer_mask[c.index()] = offer_mask[c.index()].saturating_add(1);
            }
        }
        [self.my_hand, self.pub_spent, self.my_passed, offer_mask]
    }

    /// Total cards held by the mover.
    #[inline]
    pub fn my_hand_size(&self) -> u16 {
        multiset_total(&self.my_hand)
    }

    /// Mix mover-observable-ONLY spell fields into two 64-bit hash lanes `(a, b)`.
    /// NEVER reads `hands[opp]`, `passed[opp]`, `deck_counts`, or `deck_seed`.
    pub fn mix_into_hash(&self, a: &mut u64, b: &mut u64) {
        let mix = |a: &mut u64, b: &mut u64, w: u64| {
            *a = (*a ^ w).wrapping_mul(0x87C3_7B91_1142_53D5).rotate_left(31);
            *b = (*b ^ w.rotate_left(29))
                .wrapping_mul(0x4CF5_AD43_2745_937F)
                .rotate_left(27);
        };
        mix(a, b, self.active_mask);
        let (oa, ob) = match self.offered {
            Some(pool) if pool.len() >= 2 => (pool.cards[0] as u8, pool.cards[1] as u8),
            Some(pool) if pool.len() == 1 => (pool.cards[0] as u8, 0xFE),
            _ => (0xFF, 0xFF),
        };
        let hdr = u64::from_le_bytes([
            u8::from(self.offer_mode),
            self.mana as u8,
            u8::from(self.inf_mana),
            self.mana_drains[0],
            self.mana_drains[1],
            self.pub_passed_cnt[0],
            self.pub_passed_cnt[1],
            oa,
        ]);
        mix(a, b, hdr);
        let hdr2 = u64::from(ob) | (u64::from(self.opp_hand_size) << 8);
        mix(a, b, hdr2);
        // Preserve 100% bit-identical hashes for legacy `SharedDeck` with `len == 0` or `len == 2`;
        // mix extra offer slots / `PerTeamDeck` only when present.
        if let Some(pool) = self.offered {
            if pool.len() > 2 {
                mix(a, b, (pool.len() as u64) ^ 0x0FFE_0001_u64);
                for (i, &c) in pool.as_slice()[2..].iter().enumerate() {
                    mix(
                        a,
                        b,
                        u64::from(c as u8) | (((i + 2) as u64) << 8) | (0x0FFE_u64 << 48),
                    );
                }
            }
        }
        if self.deck_mode != DeckMode::SharedDeck {
            mix(a, b, 0xDEC0_0001_u64);
        }

        for arr in [&self.my_hand, &self.pub_spent, &self.my_passed] {
            let mut pad = [0u8; 48];
            pad[..NUM_SPELLS].copy_from_slice(arr);
            for chunk in pad.chunks_exact(8) {
                mix(a, b, u64::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
        for (i, d) in self.unit_durs.iter().enumerate() {
            if !d.is_empty() {
                mix(
                    a,
                    b,
                    u64::from_le_bytes(d.to_bytes()) ^ ((i as u64).wrapping_mul(0x9E37_79B9)),
                );
            }
        }
        if self.turn_spawn_grant != 0 {
            mix(a, b, (self.turn_spawn_grant as u64) ^ 0x51A0_0001_u64);
            mix(
                a,
                b,
                ((self.turn_spawn_grant >> 64) as u64) ^ 0x51A0_0002_u64,
            );
        }
        let n_grants = (self.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        if n_grants > 0 {
            mix(a, b, (n_grants as u64) ^ 0x51A0_0003_u64);
            for (idx, g) in self.spawn_grants[..n_grants].iter().enumerate() {
                let w = u64::from(g.cell)
                    | (u64::from(g.reach) << 8)
                    | (u64::from(g.order) << 16)
                    | ((idx as u64) << 24)
                    | (0x51A0_u64 << 48);
                mix(a, b, w);
            }
        }
        if self.terrains != [NO_CELL; NUM_TERRAINS] || self.terrain_necro_just_picked != [false; 2]
        {
            let w = u64::from_le_bytes([
                self.terrains[0],
                self.terrains[1],
                self.terrains[2],
                self.terrains[3],
                u8::from(self.terrain_necro_just_picked[0]),
                u8::from(self.terrain_necro_just_picked[1]),
                0x7E,
                0x31,
            ]);
            mix(a, b, w);
        }
        if self.blockades[0] != 0 || self.blockades[1] != 0 {
            mix(a, b, (self.blockades[0] as u64) ^ 0xB10C_0001_u64);
            mix(a, b, ((self.blockades[0] >> 64) as u64) ^ 0xB10C_0002_u64);
            mix(a, b, (self.blockades[1] as u64) ^ 0xB10C_0003_u64);
            mix(a, b, ((self.blockades[1] >> 64) as u64) ^ 0xB10C_0004_u64);
        }
        // `#1617 M1.4`: mix Wave-4 turn-local fields ONLY when non-default so
        // spell-less and Wave 1-3 hashes stay 100% bit-identical.
        if self.repeat_spell {
            mix(a, b, 0x5245_5045_4154_0001_u64);
        }
        for (i, &cs) in self.crit_stacks.iter().enumerate() {
            if cs != 0 {
                mix(
                    a,
                    b,
                    u64::from(cs) | ((i as u64) << 8) | (0x4352_4954_u64 << 32),
                );
            }
        }
        for (i, &lat) in self.last_attack_target.iter().enumerate() {
            if lat != NO_CELL {
                mix(
                    a,
                    b,
                    u64::from(lat) | ((i as u64) << 8) | (0x4C41_5447_u64 << 32),
                );
            }
        }
        // Wave 6: skip default `0` so Wave 1-5 hashes stay 100% bit-identical.
        if self.force_backed != 0 {
            mix(a, b, (self.force_backed as u64) ^ 0xF0BC_0001_u64);
            mix(a, b, ((self.force_backed >> 64) as u64) ^ 0xF0BC_0002_u64);
        }
    }
}

/// PIMC uniform-from-unseen posterior determinizer for `mover` (`W4`):
///
/// Computes the exact unseen multiset
/// `U = D_full(active_mask) - hands[mover] - offered - pub_spent - passed[mover]`,
/// samples `det_hands[opp]` (`opp_hand_size` cards) and `det_passed[opp]`
/// (`pub_passed_cnt[opp]` cards) without replacement from `U` using `seed`,
/// sets `det_deck_counts = remainder` and `det_deck_seed = fresh_seed`,
/// and preserves `mover`'s hand, `offered`, `pub_spent`, `passed[mover]`, `mana`,
/// `inf_mana`, `mana_drains`, `unit_durs`, and `dmg_hi` identically!
///
/// Note: This is a PIMC uniform-from-`U` approximation (not exact Bayesian posterior,
/// since opponent 1-of-2 picks are strategic). Within a determinized search tree,
/// `det_deck_seed` is fixed for that world (`K=1` self-play, `K=4` eval).
pub fn determinize_for_mover(sp: &SpellState, mover: u8, seed: u64) -> SpellState {
    if sp.cold.deck_mode == DeckMode::PerTeamDeck {
        let opp_spent = *sp.cold.pub_spent_for(1 - mover);
        return determinize_for_mover_per_team(sp, mover, &opp_spent, seed);
    }
    let me = mover as usize;
    let opp = 1 - me;
    let obs = ObservableSpellView::from_spell_state(sp, mover);
    let mut rng_state = seed ^ 0xD1B5_4A32_D192_ED03;

    // Build unseen pool U = D_full - my_hand - offered (all len cards) - pub_spent - my_passed.
    let mut unseen = full_deck_counts(obs.active_mask);
    for i in 0..NUM_SPELLS {
        let known = u16::from(obs.my_hand[i])
            + u16::from(obs.pub_spent[i])
            + u16::from(obs.my_passed[i]);
        unseen[i] = unseen[i].saturating_sub(known.min(u16::from(u8::MAX)) as u8);
    }
    if let Some(pool) = obs.offered {
        for &c in pool.as_slice() {
            unseen[c.index()] = unseen[c.index()].saturating_sub(1);
        }
    }

    let mut det_hands = [[0u8; NUM_SPELLS]; 2];
    det_hands[me] = obs.my_hand;
    for _ in 0..obs.opp_hand_size {
        if let Some(card) = draw_weighted_from_counts(&mut unseen, &mut rng_state) {
            det_hands[opp][card.index()] = det_hands[opp][card.index()].saturating_add(1);
        } else {
            break;
        }
    }

    let mut det_passed = [[0u8; NUM_SPELLS]; 2];
    det_passed[me] = obs.my_passed;
    let mut actual_opp_passed = 0u8;
    for _ in 0..obs.pub_passed_cnt[1] {
        if let Some(card) = draw_weighted_from_counts(&mut unseen, &mut rng_state) {
            det_passed[opp][card.index()] = det_passed[opp][card.index()].saturating_add(1);
            actual_opp_passed = actual_opp_passed.saturating_add(1);
        } else {
            break;
        }
    }

    let mut pub_passed_cnt = [0u8; 2];
    pub_passed_cnt[me] = obs.pub_passed_cnt[0];
    pub_passed_cnt[opp] = actual_opp_passed;

    let det_deck_seed = splitmix64_next(&mut rng_state);
    let cold = SpellColdState {
        active_mask: obs.active_mask,
        offer_mode: obs.offer_mode,
        deck_mode: obs.deck_mode,
        deck_seed: det_deck_seed,
        deck_counts: unseen,
        hands: det_hands,
        pub_spent: obs.pub_spent,
        passed: det_passed,
        pub_passed_cnt,
        offered: obs.offered,
        per_team_side1: None,
    };
    let n_grants = (sp.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
    let mut spawn_grants = [SpawnGrant::default(); MAX_SPAWN_GRANTS];
    spawn_grants[..n_grants].copy_from_slice(&sp.spawn_grants[..n_grants]);
    SpellState {
        unit_durs: sp.unit_durs,
        dmg_hi: sp.dmg_hi,
        mana: sp.mana,
        inf_mana: sp.inf_mana,
        mana_drains: sp.mana_drains,
        has_any_dur: sp.has_any_dur,
        turn_spawn_grant: sp.turn_spawn_grant,
        spawn_grants,
        n_spawn_grants: n_grants as u8,
        next_grant_order: sp.next_grant_order,
        terrains: sp.terrains,
        blockades: sp.blockades,
        terrain_necro_just_picked: sp.terrain_necro_just_picked,
        repeat_spell: sp.repeat_spell,
        crit_stacks: sp.crit_stacks,
        last_attack_target: sp.last_attack_target,
        force_backed: sp.force_backed,
        cold: Arc::new(cold),
    }
}

/// Per-team-deck PIMC determinizer (`DeckMode::PerTeamDeck`):
/// - Mover's own remaining deck subtracts `my_hand + offered (all len cards) + pub_spent + my_passed`.
/// - Opponent's unseen pool `U_opp = D_full(active_mask) - opp_pub_spent` is strictly independent
///   of Hero's hand, offer row, and passed cards (zero cross-team coupling!).
pub fn determinize_for_mover_per_team(
    sp: &SpellState,
    mover: u8,
    opp_pub_spent: &[u8; NUM_SPELLS],
    seed: u64,
) -> SpellState {
    let me = mover as usize;
    let opp = 1 - me;
    let obs = ObservableSpellView::from_spell_state(sp, mover);
    let mut rng_state = seed ^ 0xD1B5_4A32_D192_ED03;

    // Mover's remaining deck view (independent of opponent's deck).
    let mut deck_me = full_deck_counts(obs.active_mask);
    for i in 0..NUM_SPELLS {
        let known = u16::from(obs.my_hand[i])
            + u16::from(obs.pub_spent[i])
            + u16::from(obs.my_passed[i]);
        deck_me[i] = deck_me[i].saturating_sub(known.min(u16::from(u8::MAX)) as u8);
    }
    if let Some(pool) = obs.offered {
        for &c in pool.as_slice() {
            deck_me[c.index()] = deck_me[c.index()].saturating_sub(1);
        }
    }

    // Opponent's unseen pool U_opp = D_full - opp_pub_spent (zero coupling to mover's cards!).
    let mut unseen_opp = full_deck_counts(obs.active_mask);
    for i in 0..NUM_SPELLS {
        unseen_opp[i] = unseen_opp[i].saturating_sub(opp_pub_spent[i]);
    }

    let mut det_hands = [[0u8; NUM_SPELLS]; 2];
    det_hands[me] = obs.my_hand;
    for _ in 0..obs.opp_hand_size {
        if let Some(card) = draw_weighted_from_counts(&mut unseen_opp, &mut rng_state) {
            det_hands[opp][card.index()] = det_hands[opp][card.index()].saturating_add(1);
        } else {
            break;
        }
    }

    let mut det_passed = [[0u8; NUM_SPELLS]; 2];
    det_passed[me] = obs.my_passed;
    let mut actual_opp_passed = 0u8;
    for _ in 0..obs.pub_passed_cnt[1] {
        if let Some(card) = draw_weighted_from_counts(&mut unseen_opp, &mut rng_state) {
            det_passed[opp][card.index()] = det_passed[opp][card.index()].saturating_add(1);
            actual_opp_passed = actual_opp_passed.saturating_add(1);
        } else {
            break;
        }
    }

    let mut pub_passed_cnt = [0u8; 2];
    pub_passed_cnt[me] = obs.pub_passed_cnt[0];
    pub_passed_cnt[opp] = actual_opp_passed;

    let det_deck_seed = splitmix64_next(&mut rng_state);
    let (deck_s0, spent_s0, deck_s1, spent_s1) = if mover == 0 {
        (deck_me, obs.pub_spent, unseen_opp, *opp_pub_spent)
    } else {
        (unseen_opp, *opp_pub_spent, deck_me, obs.pub_spent)
    };
    let cold = SpellColdState {
        active_mask: obs.active_mask,
        offer_mode: obs.offer_mode,
        deck_mode: DeckMode::PerTeamDeck,
        deck_seed: det_deck_seed,
        deck_counts: deck_s0,
        hands: det_hands,
        pub_spent: spent_s0,
        passed: det_passed,
        pub_passed_cnt,
        offered: obs.offered,
        per_team_side1: Some(Box::new(PerTeamSide1Deck {
            deck_counts: deck_s1,
            pub_spent: spent_s1,
        })),
    };
    let n_grants = (sp.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
    let mut spawn_grants = [SpawnGrant::default(); MAX_SPAWN_GRANTS];
    spawn_grants[..n_grants].copy_from_slice(&sp.spawn_grants[..n_grants]);
    SpellState {
        unit_durs: sp.unit_durs,
        dmg_hi: sp.dmg_hi,
        mana: sp.mana,
        inf_mana: sp.inf_mana,
        mana_drains: sp.mana_drains,
        has_any_dur: sp.has_any_dur,
        turn_spawn_grant: sp.turn_spawn_grant,
        spawn_grants,
        n_spawn_grants: n_grants as u8,
        next_grant_order: sp.next_grant_order,
        terrains: sp.terrains,
        blockades: sp.blockades,
        terrain_necro_just_picked: sp.terrain_necro_just_picked,
        repeat_spell: sp.repeat_spell,
        crit_stacks: sp.crit_stacks,
        last_attack_target: sp.last_attack_target,
        force_backed: sp.force_backed,
        cold: Arc::new(cold),
    }
}

/// Sample `k` independent paired-CRN PIMC worlds `w_0..w_{k-1} ~ μ(· | o)` for `mover`,
/// reading strictly from [`ObservableSpellView::from_spell_state`] (zero hidden leakage).
/// Returns an empty `Vec` when `k <= 1`.
pub fn sample_spell_worlds_for_mover(
    sp: &SpellState,
    mover: u8,
    k: usize,
    seed: u64,
) -> Vec<Arc<SpellColdState>> {
    if k <= 1 {
        return Vec::new();
    }
    let mut rng = seed ^ 0xA24B_AED4_963E_E407;
    let mut out = Vec::with_capacity(k);
    for i in 0..k {
        let wi_seed = splitmix64_next(&mut rng)
            ^ ((i as u64).wrapping_add(1)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        out.push(determinize_for_mover(sp, mover, wi_seed).cold);
    }
    out
}

// ── SpellTurnSpec, O(1) Phi Legality, and Canonical Realization Order (`W5`) ─

/// One declared EOT duration cast `(spell_id, target_cell_or_NO_CELL)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct DurCast {
    pub spell: u8,
    pub target: u8,
}

const _: () = assert!(size_of::<DurCast>() == 2 && align_of::<DurCast>() == 1);

impl DurCast {
    #[inline]
    pub const fn new(spell: SpellId, target: u8) -> Self {
        Self {
            spell: spell as u8,
            target,
        }
    }

    #[inline]
    pub const fn spell_id(self) -> Option<SpellId> {
        SpellId::from_u8(self.spell)
    }
}

/// Operation tag for [`TerrainOp::op`]: `Normalize` spell removing a terrain.
pub const TERRAIN_OP_NORMALIZE: u8 = 0;
/// Operation tag for [`TerrainOp::op`]: native `SpawnTerrain` (0 cards, 0 mana).
pub const TERRAIN_OP_NATIVE: u8 = 1;
/// Operation tag for [`TerrainOp::op`]: matching single-terrain spell (`Firestorm`/`Earthquake`/`Flood`/`Whirlwind`).
pub const TERRAIN_OP_SPELL: u8 = 2;
/// Operation tag for [`TerrainOp::op`]: `Terraform` spell (`CastSpell3`).
pub const TERRAIN_OP_TERRAFORM: u8 = 3;

/// One declared terrain clear/placement operation in [`SpellTurnSpec`] (`4B`, `repr(C)`, align 1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct TerrainOp {
    /// `TerrainKind` (`0..=3`).
    pub kind: u8,
    /// `0 = Normalize`, `1 = NativeSpawnTerrain`, `2 = TerrainSpell`, `3 = Terraform`.
    pub op: u8,
    /// Destination hex `h_new` (or `h_old` for `Normalize`).
    pub dst: u8,
    /// Anchor unit cell (`NO_CELL` for `Normalize`).
    pub anchor: u8,
}

const _: () = assert!(size_of::<TerrainOp>() == 4 && align_of::<TerrainOp>() == 1);

impl TerrainOp {
    pub const EMPTY: TerrainOp = TerrainOp {
        kind: 0,
        op: 0,
        dst: 0,
        anchor: 0,
    };

    #[inline]
    pub const fn new(kind: TerrainKind, op: u8, dst: u8, anchor: u8) -> Self {
        Self {
            kind: kind as u8,
            op,
            dst,
            anchor,
        }
    }

    #[inline]
    pub const fn terrain_kind(self) -> Option<TerrainKind> {
        TerrainKind::from_u8(self.kind)
    }

    #[inline]
    pub fn rotated(self) -> Self {
        Self {
            kind: self.kind,
            op: self.op,
            dst: if self.dst != NO_CELL && (self.dst as usize) < NUM_CELLS {
                rot(self.dst as usize) as u8
            } else {
                self.dst
            },
            anchor: if self.anchor != NO_CELL && (self.anchor as usize) < NUM_CELLS {
                rot(self.anchor as usize) as u8
            } else {
                self.anchor
            },
        }
    }
}

/// Canonicalize `repeat_bounced_plus1: [u8; 2]` so non-zero entries are sorted ascending
/// first with trailing zeros (`[x, 0]` or `[min, max]`), never `[0, x]` (`#1617 M8.2`).
#[inline]
pub const fn canonicalize_repeat_bounced(arr: [u8; 2]) -> [u8; 2] {
    match arr {
        [0, 0] => [0, 0],
        [0, y] => [y, 0],
        [x, 0] => [x, 0],
        [x, y] if x <= y => [x, y],
        [x, y] => [y, x],
    }
}

/// Generalized `N`-card (`N <= MAX_OFFER = 24`) deferred offer viability masks (`SpellDeferredOffer.lean`).
pub const OFFER_MASK_NONE: u32 = 0;
pub const OFFER_MASK_A: u32 = 0b01;
pub const OFFER_MASK_B: u32 = 0b10;
pub const OFFER_MASK_BOTH: u32 = 0b11;

/// Single-slot bit mask for offer index `idx` (`0..MAX_OFFER`).
#[inline]
pub const fn offer_slot_bit(idx: u8) -> u32 {
    if (idx as usize) < MAX_OFFER {
        1u32 << idx
    } else {
        0
    }
}

/// Initial `u32` `offer_alive` mask for an active [`OfferPool`] (deduplicating identical cards
/// to their canonical first slot, matching Lean `OfferRow.initOfferMaskN`).
#[inline]
pub const fn init_offer_alive(offered: Option<OfferPool>) -> u32 {
    match offered {
        None => OFFER_MASK_NONE,
        Some(pool) => pool.canon_mask(),
    }
}

/// Choose a deterministic canonical `PickSpell` index (`0..len`) compatible with `(offered, offer_alive)`.
#[inline]
pub const fn compat_offer_pick_idx(offered: Option<OfferPool>, offer_alive: u32) -> Option<u8> {
    let Some(pool) = offered else {
        return None;
    };
    let m = offer_alive & pool.canon_mask();
    if m == 0 {
        None
    } else {
        Some(m.trailing_zeros() as u8)
    }
}

/// Frozen Wave-4 combat spell plan shared across `w4-combat-solver` and `w4-search` (`#1617 M10.1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CombatSpellPlan {
    /// Net-spent Cat 1 combat cards `[Fester..=UnholyMight]` (`SpellId 0..=7`).
    pub combat_cards: [u8; 8],
    /// Number of `SpellId::Repeat` cards spent during combat (`0..=2`).
    pub repeat_spent: u8,
    /// Canonically sorted bounced non-duration spells stored as `spell_id + 1` (`0` = unused).
    pub repeat_bounced_plus1: [u8; 2],
    /// Total raw enemy Ward mana paid across all Cat 1 combat casts (incl. bounced casts).
    pub combat_ward_mana: u8,
    /// Total raw printed mana cost paid in combat (incl. `Repeat`'s 1M each and bounced casts).
    pub sorcery_mana: u8,
    /// True iff the last combat bounce has `Delta_after_combat == 0` (requires post-combat headroom).
    pub needs_bounce_headroom: bool,
    /// Generalized `u32` offer viability mask for this combat plan (`bit i` = canonical slot `i`
    /// alive, `0..len <= 24`; `0` = no offer). `actions` NEVER contains `PickSpell` (`W43-G1`).
    pub offer_alive: u32,
    /// Bitboard of surviving friendly minions with `ATTACKED` set after this plan (`#1617 M6.3`,
    /// required for exact `Retreat` legality in `PostCombatBoard`).
    pub attacked_mask: Bb,
    /// Replay-verified atomic combat action trace from turn-start `base` (excluding `PickSpell`).
    pub actions: Arc<[MinionsMove]>,
}

impl CombatSpellPlan {
    /// Construct a 0-spell combat plan with the given surviving `attacked_mask` and trace.
    #[inline]
    pub fn empty(attacked_mask: Bb, actions: Arc<[MinionsMove]>) -> Self {
        Self {
            combat_cards: [0; 8],
            repeat_spent: 0,
            repeat_bounced_plus1: [0; 2],
            combat_ward_mana: 0,
            sorcery_mana: 0,
            needs_bounce_headroom: false,
            offer_alive: OFFER_MASK_BOTH,
            attacked_mask,
            actions,
        }
    }

    /// Total raw mana cost paid in combat without `ManaWell` (`sorcery_mana + combat_ward_mana`).
    #[inline]
    pub const fn total_mana_no_well(&self) -> u16 {
        (self.sorcery_mana as u16) + (self.combat_ward_mana as u16)
    }

    /// 9-tuple `[combat_cards[0..8], repeat_spent]` used by `S0_ALT_CARD` (`#1617 M9`).
    #[inline]
    pub const fn net_spent_all(&self) -> [u8; 9] {
        [
            self.combat_cards[0],
            self.combat_cards[1],
            self.combat_cards[2],
            self.combat_cards[3],
            self.combat_cards[4],
            self.combat_cards[5],
            self.combat_cards[6],
            self.combat_cards[7],
            self.repeat_spent,
        ]
    }

    /// Total net cards spent in combat (`sum(combat_cards) + repeat_spent`).
    #[inline]
    pub const fn total_net_cards(&self) -> u8 {
        self.combat_cards[0]
            + self.combat_cards[1]
            + self.combat_cards[2]
            + self.combat_cards[3]
            + self.combat_cards[4]
            + self.combat_cards[5]
            + self.combat_cards[6]
            + self.combat_cards[7]
            + self.repeat_spent
    }

    /// Deterministic canonical sort key (`#1617 M4.2`).
    #[inline]
    pub const fn canonical_sort_key(&self) -> ([u8; 8], u8, u16, [u8; 2]) {
        (
            self.combat_cards,
            self.repeat_spent,
            self.total_mana_no_well(),
            self.repeat_bounced_plus1,
        )
    }
}

/// One declared mid-turn Cat 2a enemy displacement `src -> dst` in [`SpellTurnSpec`] (`2B`, `repr(C)`, align 1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct EnemyDisp {
    pub src: u8,
    pub dst: u8,
}

const _: () = assert!(size_of::<EnemyDisp>() == 2 && align_of::<EnemyDisp>() == 1);

impl EnemyDisp {
    pub const EMPTY: EnemyDisp = EnemyDisp { src: 0, dst: 0 };

    #[inline]
    pub const fn new(src: u8, dst: u8) -> Self {
        Self { src, dst }
    }

    #[inline]
    pub fn rotated(self) -> Self {
        Self {
            src: if self.src != NO_CELL && (self.src as usize) < NUM_CELLS {
                rot(self.src as usize) as u8
            } else {
                self.src
            },
            dst: if self.dst != NO_CELL && (self.dst as usize) < NUM_CELLS {
                rot(self.dst as usize) as u8
            } else {
                self.dst
            },
        }
    }
}

/// Whole-turn spell declaration appended to [`crate::turn::TurnSpec`] (`repr(C)`, align 1,
/// 137 bytes, all-zero default for spell-less turns).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct SpellTurnSpec {
    /// Canonical sorted multiset of `(spell, target)` duration casts (`0..n_durs`).
    pub durs: [DurCast; MAX_DUR_CASTS],
    /// Number of active entries in `durs` (`0..=MAX_DUR_CASTS`).
    pub n_durs: u8,
    /// `1` if `ManaWell` is cast before durations in `CardSettlement`, else `0`.
    pub use_mana_well: u8,
    /// Sorted voluntary non-cantrip discards (`0..n_discards`, each a `SpellId as u8`).
    pub discards: [u8; MAX_VOLUNTARY_DISCARDS],
    /// Number of active entries in `discards` (`0..=MAX_VOLUNTARY_DISCARDS`).
    pub n_discards: u8,
    /// 1-of-2 offer selection: `0 = none/auto`, `1 = keep offered.0`, `2 = keep offered.1`.
    pub pick_offer: u8,
    /// `1` if player explicitly stops discarding to settle remaining mana debt randomly at EOT.
    pub settle_random: u8,
    /// Wave 2 (`M6`): `0` = legacy `Moves+Spawns`, `1` = unified `PostCombatBoard`.
    pub pcb_mode: u8,
    /// Wave 2 (`M6`): Cat-3 cards committed by PCB `[repo, portal, retreat, spawn, lesser, far, raise]`.
    pub pcb_cards: [u8; 7],
    /// Wave 2 (`M6`): little-endian `u16` gold spent during PCB (align-1 storage for `TurnSpec::as_bytes`).
    pub pcb_money_spent_le: [u8; 2],
    /// Wave 2 (`M6`): little-endian `u32` bitmask of `start`'s friendly minions exiled during PCB.
    pub pcb_exiled_mask_le: [u8; 4],
    /// Wave 3 (`#1605` §1.5): pre-PCB `CombatSpells` terrain ops (`0..n_cs_terrain`).
    pub cs_terrain_ops: [TerrainOp; MAX_CS_TERRAIN_OPS],
    /// Number of active entries in `cs_terrain_ops` (`0..=MAX_CS_TERRAIN_OPS`).
    pub n_cs_terrain: u8,
    /// Wave 3 (`#1605` §1.5): post-PCB `EndDurations` terrain ops (`0..n_end_terrain`).
    pub end_terrain_ops: [TerrainOp; MAX_END_TERRAIN_OPS],
    /// Number of active entries in `end_terrain_ops` (`0..=MAX_END_TERRAIN_OPS`).
    pub n_end_terrain: u8,
    /// Wave 4 (`#1617 M8`): net-spent Cat 1 combat cards `[Fester..=UnholyMight]` (`SpellId 0..=7`).
    pub combat_cards: [u8; 8],
    /// Wave 4 (`#1617 M8`): number of `SpellId::Repeat` cards spent this turn (`0..=2`).
    pub repeat_spent: u8,
    /// Wave 4 (`#1617 M8.2`): canonically sorted bounced non-duration spells stored as `spell_id + 1`
    /// (`0` = unused; non-zero entries ascending first with trailing zeros).
    pub repeat_bounced_plus1: [u8; 2],
    /// Wave 4 (`#1617 M8`): total raw enemy Ward mana paid across all Cat 1 combat casts.
    pub combat_ward_mana: u8,
    /// Wave 5 (`#1620 M6.2, M8`): combat-consumed `ImpendingDoom` casts resolved mid-combat
    /// (separate from `durs` so `EndDurations` never double-deducts).
    pub combat_dooms: u8,
    /// Wave 5 (`#1620 M6.2, M8`): total raw enemy Ward mana paid across combat `ImpendingDoom` casts.
    pub combat_doom_ward_mana: u8,
    /// Wave 6 (`#1618 M10`): declared mid-turn enemy displacements `src -> dst` (`0..n_disps`).
    pub disps: [EnemyDisp; MAX_ENEMY_DISPS],
    /// Number of active entries in `disps` (`0..=MAX_ENEMY_DISPS`).
    pub n_disps: u8,
    /// Wave 6 (`#1618 M10`): net-spent Cat 2a cards `[Stumble, DoubleStumble, ForceBack, WildCard, Trap]` (`SpellId 8..=12`).
    pub cat2a_cards: [u8; 5],
    /// Post-combat Cat-3a (`Reposition`/`Retreat`) non-combat move overrides `(from_on_s_cs, dst)` (`0..n_cat3_moves`).
    pub cat3_moves: [EnemyDisp; MAX_CAT3_MOVES],
    /// Number of active entries in `cat3_moves` (`0..=MAX_CAT3_MOVES`).
    pub n_cat3_moves: u8,
    /// Post-spawn `Portal` swaps `(c1, c2)` in cast order (`0..n_portals`).
    pub portals: [EnemyDisp; MAX_PORTALS],
    /// Number of active entries in `portals` (`0..=MAX_PORTALS`).
    pub n_portals: u8,
    /// Cells spawned via free `RaiseZombie` (`0..n_raise_zombies`).
    pub raise_zombies: [u8; MAX_RAISE_ZOMBIES],
    /// Number of active entries in `raise_zombies` (`0..=MAX_RAISE_ZOMBIES`).
    pub n_raise_zombies: u8,
}

const _: () = assert!(
    size_of::<SpellTurnSpec>() == 170
        && size_of::<SpellTurnSpec>() == SPELL_TURN_SPEC_BYTES
        && align_of::<SpellTurnSpec>() == 1
);

impl Default for SpellTurnSpec {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl SpellTurnSpec {
    pub const EMPTY: SpellTurnSpec = SpellTurnSpec {
        durs: [DurCast {
            spell: 0,
            target: 0,
        }; MAX_DUR_CASTS],
        n_durs: 0,
        use_mana_well: 0,
        discards: [0; MAX_VOLUNTARY_DISCARDS],
        n_discards: 0,
        pick_offer: 0,
        settle_random: 0,
        pcb_mode: 0,
        pcb_cards: [0; 7],
        pcb_money_spent_le: [0; 2],
        pcb_exiled_mask_le: [0; 4],
        cs_terrain_ops: [TerrainOp::EMPTY; MAX_CS_TERRAIN_OPS],
        n_cs_terrain: 0,
        end_terrain_ops: [TerrainOp::EMPTY; MAX_END_TERRAIN_OPS],
        n_end_terrain: 0,
        combat_cards: [0; 8],
        repeat_spent: 0,
        repeat_bounced_plus1: [0; 2],
        combat_ward_mana: 0,
        combat_dooms: 0,
        combat_doom_ward_mana: 0,
        disps: [EnemyDisp::EMPTY; MAX_ENEMY_DISPS],
        n_disps: 0,
        cat2a_cards: [0; 5],
        cat3_moves: [EnemyDisp::EMPTY; MAX_CAT3_MOVES],
        n_cat3_moves: 0,
        portals: [EnemyDisp::EMPTY; MAX_PORTALS],
        n_portals: 0,
        raise_zombies: [NO_CELL; MAX_RAISE_ZOMBIES],
        n_raise_zombies: 0,
    };

    #[inline]
    pub const fn pcb_money_spent(&self) -> u16 {
        u16::from_le_bytes(self.pcb_money_spent_le)
    }

    #[inline]
    pub fn set_pcb_money_spent(&mut self, v: u16) {
        self.pcb_money_spent_le = v.to_le_bytes();
    }

    #[inline]
    pub const fn pcb_exiled_mask(&self) -> u32 {
        u32::from_le_bytes(self.pcb_exiled_mask_le)
    }

    #[inline]
    pub fn set_pcb_exiled_mask(&mut self, v: u32) {
        self.pcb_exiled_mask_le = v.to_le_bytes();
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.n_durs == 0
            && self.use_mana_well == 0
            && self.n_discards == 0
            && self.pick_offer == 0
            && self.settle_random == 0
            && self.pcb_mode == 0
            && self.pcb_cards[0] == 0
            && self.pcb_cards[1] == 0
            && self.pcb_cards[2] == 0
            && self.pcb_cards[3] == 0
            && self.pcb_cards[4] == 0
            && self.pcb_cards[5] == 0
            && self.pcb_cards[6] == 0
            && self.pcb_money_spent_le[0] == 0
            && self.pcb_money_spent_le[1] == 0
            && self.pcb_exiled_mask_le[0] == 0
            && self.pcb_exiled_mask_le[1] == 0
            && self.pcb_exiled_mask_le[2] == 0
            && self.pcb_exiled_mask_le[3] == 0
            && self.n_cs_terrain == 0
            && self.n_end_terrain == 0
            && self.combat_cards[0] == 0
            && self.combat_cards[1] == 0
            && self.combat_cards[2] == 0
            && self.combat_cards[3] == 0
            && self.combat_cards[4] == 0
            && self.combat_cards[5] == 0
            && self.combat_cards[6] == 0
            && self.combat_cards[7] == 0
            && self.repeat_spent == 0
            && self.repeat_bounced_plus1[0] == 0
            && self.repeat_bounced_plus1[1] == 0
            && self.combat_ward_mana == 0
            && self.combat_dooms == 0
            && self.combat_doom_ward_mana == 0
            && self.n_disps == 0
            && self.cat2a_cards[0] == 0
            && self.cat2a_cards[1] == 0
            && self.cat2a_cards[2] == 0
            && self.cat2a_cards[3] == 0
            && self.cat2a_cards[4] == 0
            && self.n_cat3_moves == 0
            && self.n_portals == 0
            && self.n_raise_zombies == 0
    }

    /// True if any Wave-4 combat spell, `Repeat`, Wave-5 combat `ImpendingDoom`, or Wave-6 Cat 2a field is non-zero.
    #[inline]
    pub const fn has_combat_spells(&self) -> bool {
        self.combat_cards[0] != 0
            || self.combat_cards[1] != 0
            || self.combat_cards[2] != 0
            || self.combat_cards[3] != 0
            || self.combat_cards[4] != 0
            || self.combat_cards[5] != 0
            || self.combat_cards[6] != 0
            || self.combat_cards[7] != 0
            || self.repeat_spent != 0
            || self.repeat_bounced_plus1[0] != 0
            || self.repeat_bounced_plus1[1] != 0
            || self.combat_ward_mana != 0
            || self.combat_dooms != 0
            || self.combat_doom_ward_mana != 0
            || self.n_disps != 0
            || self.cat2a_cards[0] != 0
            || self.cat2a_cards[1] != 0
            || self.cat2a_cards[2] != 0
            || self.cat2a_cards[3] != 0
            || self.cat2a_cards[4] != 0
    }

    /// Total net-spent Cat 2a cards (`sum(cat2a_cards[0..5])`).
    #[inline]
    pub const fn cat2a_cards_total(&self) -> u8 {
        self.cat2a_cards[0]
            + self.cat2a_cards[1]
            + self.cat2a_cards[2]
            + self.cat2a_cards[3]
            + self.cat2a_cards[4]
    }

    /// Total net-spent Cat 1 combat cards (`sum(combat_cards[0..8])`).
    #[inline]
    pub const fn combat_cards_total(&self) -> u8 {
        self.combat_cards[0]
            + self.combat_cards[1]
            + self.combat_cards[2]
            + self.combat_cards[3]
            + self.combat_cards[4]
            + self.combat_cards[5]
            + self.combat_cards[6]
            + self.combat_cards[7]
    }

    /// Append a bounced non-duration `spell` into `repeat_bounced_plus1` in canonical
    /// non-zero-first ascending order (`#1617 M8.2`). Returns `false` if `spell.is_duration()`
    /// or both slots are already occupied.
    pub fn push_repeat_bounced(&mut self, spell: SpellId) -> bool {
        if spell.is_duration() {
            return false;
        }
        self.repeat_bounced_plus1 = canonicalize_repeat_bounced(self.repeat_bounced_plus1);
        let enc = (spell as u8) + 1;
        if self.repeat_bounced_plus1[0] == 0 {
            self.repeat_bounced_plus1[0] = enc;
            true
        } else if self.repeat_bounced_plus1[1] == 0 {
            self.repeat_bounced_plus1[1] = enc;
            self.repeat_bounced_plus1 = canonicalize_repeat_bounced(self.repeat_bounced_plus1);
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn durs_slice(&self) -> &[DurCast] {
        &self.durs[..(self.n_durs as usize).min(MAX_DUR_CASTS)]
    }

    #[inline]
    pub fn discards_slice(&self) -> &[u8] {
        &self.discards[..(self.n_discards as usize).min(MAX_VOLUNTARY_DISCARDS)]
    }

    #[inline]
    pub fn cs_terrain_ops_slice(&self) -> &[TerrainOp] {
        &self.cs_terrain_ops[..(self.n_cs_terrain as usize).min(MAX_CS_TERRAIN_OPS)]
    }

    #[inline]
    pub fn end_terrain_ops_slice(&self) -> &[TerrainOp] {
        &self.end_terrain_ops[..(self.n_end_terrain as usize).min(MAX_END_TERRAIN_OPS)]
    }

    #[inline]
    pub fn disps_slice(&self) -> &[EnemyDisp] {
        &self.disps[..(self.n_disps as usize).min(MAX_ENEMY_DISPS)]
    }

    /// Append a declared mid-turn enemy displacement `src -> dst` (capped at [`MAX_ENEMY_DISPS`]).
    pub fn push_disp(&mut self, disp: EnemyDisp) -> bool {
        let n = self.n_disps as usize;
        if n >= MAX_ENEMY_DISPS {
            return false;
        }
        self.disps[n] = disp;
        self.n_disps += 1;
        true
    }

    /// Append a pre-PCB `CombatSpells` terrain op (capped at [`MAX_CS_TERRAIN_OPS`]).
    pub fn push_cs_terrain_op(&mut self, op: TerrainOp) -> bool {
        let n = self.n_cs_terrain as usize;
        if n >= MAX_CS_TERRAIN_OPS {
            return false;
        }
        self.cs_terrain_ops[n] = op;
        self.n_cs_terrain += 1;
        true
    }

    /// Append a post-PCB `EndDurations` terrain op (capped at [`MAX_END_TERRAIN_OPS`]).
    pub fn push_end_terrain_op(&mut self, op: TerrainOp) -> bool {
        let n = self.n_end_terrain as usize;
        if n >= MAX_END_TERRAIN_OPS {
            return false;
        }
        self.end_terrain_ops[n] = op;
        self.n_end_terrain += 1;
        true
    }

    /// Append a duration cast (capped at [`MAX_DUR_CASTS`]) and maintain canonical sorted order.
    pub fn push_dur(&mut self, cast: DurCast) -> bool {
        let n = self.n_durs as usize;
        if n >= MAX_DUR_CASTS {
            return false;
        }
        self.durs[n] = cast;
        self.n_durs += 1;
        self.durs[..=n].sort();
        true
    }

    /// Append a voluntary discard (capped at [`MAX_VOLUNTARY_DISCARDS`]) in sorted order.
    pub fn push_discard(&mut self, spell: SpellId) -> bool {
        let n = self.n_discards as usize;
        if n >= MAX_VOLUNTARY_DISCARDS {
            return false;
        }
        self.discards[n] = spell as u8;
        self.n_discards += 1;
        self.discards[..=n].sort();
        true
    }

    /// Rotate target cells 180 degrees via `rot(i)` and re-canonicalize `durs` sort order.
    pub fn rotated(&self) -> Self {
        let mut out = *self;
        let n = (out.n_durs as usize).min(MAX_DUR_CASTS);
        for dc in &mut out.durs[..n] {
            if dc.target != NO_CELL && (dc.target as usize) < NUM_CELLS {
                dc.target = rot(dc.target as usize) as u8;
            }
        }
        out.durs[..n].sort();
        let n_cs = (out.n_cs_terrain as usize).min(MAX_CS_TERRAIN_OPS);
        for op in &mut out.cs_terrain_ops[..n_cs] {
            *op = op.rotated();
        }
        let n_end = (out.n_end_terrain as usize).min(MAX_END_TERRAIN_OPS);
        for op in &mut out.end_terrain_ops[..n_end] {
            *op = op.rotated();
        }
        let n_d = (out.n_disps as usize).min(MAX_ENEMY_DISPS);
        for d in &mut out.disps[..n_d] {
            *d = d.rotated();
        }
        let n_c3m = (out.n_cat3_moves as usize).min(MAX_CAT3_MOVES);
        for m in &mut out.cat3_moves[..n_c3m] {
            *m = m.rotated();
        }
        let n_p = (out.n_portals as usize).min(MAX_PORTALS);
        for p in &mut out.portals[..n_p] {
            *p = p.rotated();
            if p.src > p.dst {
                swap(&mut p.src, &mut p.dst);
            }
        }
        let n_rz = (out.n_raise_zombies as usize).min(MAX_RAISE_ZOMBIES);
        for c in &mut out.raise_zombies[..n_rz] {
            if (*c as usize) < NUM_CELLS {
                *c = rot(*c as usize) as u8;
            }
        }
        out
    }

    #[inline]
    pub fn cat3_moves_slice(&self) -> &[EnemyDisp] {
        &self.cat3_moves[..(self.n_cat3_moves as usize).min(MAX_CAT3_MOVES)]
    }

    #[inline]
    pub fn push_cat3_move(&mut self, src: u8, dst: u8) -> bool {
        let n = self.n_cat3_moves as usize;
        if n >= MAX_CAT3_MOVES {
            return false;
        }
        self.cat3_moves[n] = EnemyDisp { src, dst };
        self.n_cat3_moves = (n + 1) as u8;
        true
    }

    #[inline]
    pub fn portals_slice(&self) -> &[EnemyDisp] {
        &self.portals[..(self.n_portals as usize).min(MAX_PORTALS)]
    }

    #[inline]
    pub fn push_portal(&mut self, c1: u8, c2: u8) -> bool {
        let n = self.n_portals as usize;
        if n >= MAX_PORTALS {
            return false;
        }
        let (a, b) = if c1 <= c2 { (c1, c2) } else { (c2, c1) };
        self.portals[n] = EnemyDisp { src: a, dst: b };
        self.n_portals = (n + 1) as u8;
        true
    }

    #[inline]
    pub fn raise_zombies_slice(&self) -> &[u8] {
        &self.raise_zombies[..(self.n_raise_zombies as usize).min(MAX_RAISE_ZOMBIES)]
    }

    #[inline]
    pub fn push_raise_zombie(&mut self, cell: u8) -> bool {
        let n = self.n_raise_zombies as usize;
        if n >= MAX_RAISE_ZOMBIES {
            return false;
        }
        self.raise_zombies[n] = cell;
        self.n_raise_zombies = (n + 1) as u8;
        true
    }

    /// Return the declared `durs` ordered in canonical optimal realization order (`W5`):
    /// - Friendly: `Protection* -> Shield* -> Persistent`
    /// - Enemy: `Nerf* -> RayOfEnfeeblement* -> Weaken* -> FreezeRay* -> Lumbering -> Shackle -> WingClip`
    /// - Global: `Drain`
    /// Ties broken deterministically by `(target, spell)`.
    pub fn durs_in_realization_order(&self) -> Vec<DurCast> {
        let mut v: Vec<DurCast> = self.durs_slice().to_vec();
        v.sort_by_key(|dc| {
            let rank = dc
                .spell_id()
                .map_or(u8::MAX, SpellId::realization_rank);
            (rank, dc.target, dc.spell)
        });
        v
    }

    /// Zero out unused tail slots to ensure canonical byte equality (`as_bytes()`).
    pub fn canonicalize(&mut self) {
        let nd = (self.n_durs as usize).min(MAX_DUR_CASTS);
        self.n_durs = nd as u8;
        self.durs[..nd].sort();
        for dc in &mut self.durs[nd..] {
            *dc = DurCast {
                spell: 0,
                target: 0,
            };
        }
        let nc = (self.n_discards as usize).min(MAX_VOLUNTARY_DISCARDS);
        self.n_discards = nc as u8;
        self.discards[..nc].sort();
        for d in &mut self.discards[nc..] {
            *d = 0;
        }
        self.use_mana_well = u8::from(self.use_mana_well != 0);
        self.settle_random = u8::from(self.settle_random != 0);
        self.pcb_mode = self.pcb_mode.min(2);
        if (self.pick_offer as usize) > MAX_OFFER {
            self.pick_offer = 0;
        }
        let n_cs = (self.n_cs_terrain as usize).min(MAX_CS_TERRAIN_OPS);
        self.n_cs_terrain = n_cs as u8;
        for op in &mut self.cs_terrain_ops[n_cs..] {
            *op = TerrainOp::EMPTY;
        }
        let n_end = (self.n_end_terrain as usize).min(MAX_END_TERRAIN_OPS);
        self.n_end_terrain = n_end as u8;
        for op in &mut self.end_terrain_ops[n_end..] {
            *op = TerrainOp::EMPTY;
        }
        self.repeat_bounced_plus1 = canonicalize_repeat_bounced(self.repeat_bounced_plus1);
        let n_d = (self.n_disps as usize).min(MAX_ENEMY_DISPS);
        self.n_disps = n_d as u8;
        for d in &mut self.disps[n_d..] {
            *d = EnemyDisp::EMPTY;
        }
        let n_c3m = (self.n_cat3_moves as usize).min(MAX_CAT3_MOVES);
        self.n_cat3_moves = n_c3m as u8;
        for m in &mut self.cat3_moves[n_c3m..] {
            *m = EnemyDisp::EMPTY;
        }
        let n_p = (self.n_portals as usize).min(MAX_PORTALS);
        self.n_portals = n_p as u8;
        for p in &mut self.portals[n_p..] {
            *p = EnemyDisp::EMPTY;
        }
        let n_rz = (self.n_raise_zombies as usize).min(MAX_RAISE_ZOMBIES);
        self.n_raise_zombies = n_rz as u8;
        for c in &mut self.raise_zombies[n_rz..] {
            *c = NO_CELL;
        }
    }

    /// Serialize to fixed `SPELL_TURN_SPEC_BYTES` (137B) raw little-endian bytes.
    #[inline]
    pub fn to_bytes(&self) -> [u8; SPELL_TURN_SPEC_BYTES] {
        let mut out = [0u8; SPELL_TURN_SPEC_BYTES];
        let mut at = 0;
        for dc in &self.durs {
            out[at] = dc.spell;
            out[at + 1] = dc.target;
            at += 2;
        }
        out[at] = self.n_durs;
        at += 1;
        out[at] = self.use_mana_well;
        at += 1;
        out[at..at + MAX_VOLUNTARY_DISCARDS].copy_from_slice(&self.discards);
        at += MAX_VOLUNTARY_DISCARDS;
        out[at] = self.n_discards;
        out[at + 1] = self.pick_offer;
        out[at + 2] = self.settle_random;
        at += 3;
        debug_assert_eq!(at, SPELL_TURN_SPEC_BYTES_W1);
        out[at] = self.pcb_mode;
        at += 1;
        out[at..at + 7].copy_from_slice(&self.pcb_cards);
        at += 7;
        out[at..at + 2].copy_from_slice(&self.pcb_money_spent_le);
        at += 2;
        out[at..at + 4].copy_from_slice(&self.pcb_exiled_mask_le);
        at += 4;
        debug_assert_eq!(at, SPELL_TURN_SPEC_BYTES_W2);
        for op in &self.cs_terrain_ops {
            out[at] = op.kind;
            out[at + 1] = op.op;
            out[at + 2] = op.dst;
            out[at + 3] = op.anchor;
            at += 4;
        }
        out[at] = self.n_cs_terrain;
        at += 1;
        for op in &self.end_terrain_ops {
            out[at] = op.kind;
            out[at + 1] = op.op;
            out[at + 2] = op.dst;
            out[at + 3] = op.anchor;
            at += 4;
        }
        out[at] = self.n_end_terrain;
        at += 1;
        debug_assert_eq!(at, SPELL_TURN_SPEC_BYTES_W3);
        out[at..at + 8].copy_from_slice(&self.combat_cards);
        at += 8;
        out[at] = self.repeat_spent;
        at += 1;
        out[at..at + 2].copy_from_slice(&self.repeat_bounced_plus1);
        at += 2;
        out[at] = self.combat_ward_mana;
        at += 1;
        debug_assert_eq!(at, SPELL_TURN_SPEC_BYTES_W4);
        out[at] = self.combat_dooms;
        out[at + 1] = self.combat_doom_ward_mana;
        at += 2;
        debug_assert_eq!(at, SPELL_TURN_SPEC_BYTES_W5);
        for d in &self.disps {
            out[at] = d.src;
            out[at + 1] = d.dst;
            at += 2;
        }
        out[at] = self.n_disps;
        at += 1;
        out[at..at + 5].copy_from_slice(&self.cat2a_cards);
        at += 5;
        debug_assert_eq!(at, SPELL_TURN_SPEC_BYTES_W6);
        for m in &self.cat3_moves {
            out[at] = m.src;
            out[at + 1] = m.dst;
            at += 2;
        }
        out[at] = self.n_cat3_moves;
        at += 1;
        for p in &self.portals {
            out[at] = p.src;
            out[at + 1] = p.dst;
            at += 2;
        }
        out[at] = self.n_portals;
        at += 1;
        out[at..at + MAX_RAISE_ZOMBIES].copy_from_slice(&self.raise_zombies);
        at += MAX_RAISE_ZOMBIES;
        out[at] = self.n_raise_zombies;
        at += 1;
        debug_assert_eq!(at, SPELL_TURN_SPEC_BYTES);
        out
    }

    /// Deserialize from Wave-1..Wave-6 (`45/59/101/113/115/137B`) or current (`170B`) raw bytes.
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        if b.len() != SPELL_TURN_SPEC_BYTES_W1
            && b.len() != SPELL_TURN_SPEC_BYTES_W2
            && b.len() != SPELL_TURN_SPEC_BYTES_W3
            && b.len() != SPELL_TURN_SPEC_BYTES_W4
            && b.len() != SPELL_TURN_SPEC_BYTES_W5
            && b.len() != SPELL_TURN_SPEC_BYTES_W6
            && b.len() != SPELL_TURN_SPEC_BYTES
        {
            bail!(
                "spell turn spec: expected {SPELL_TURN_SPEC_BYTES_W1}/{SPELL_TURN_SPEC_BYTES_W2}/{SPELL_TURN_SPEC_BYTES_W3}/{SPELL_TURN_SPEC_BYTES_W4}/{SPELL_TURN_SPEC_BYTES_W5}/{SPELL_TURN_SPEC_BYTES_W6}/{SPELL_TURN_SPEC_BYTES} bytes, got {}",
                b.len()
            );
        }
        let mut s = Self::EMPTY;
        let mut at = 0;
        for dc in &mut s.durs {
            dc.spell = b[at];
            dc.target = b[at + 1];
            at += 2;
        }
        s.n_durs = b[at];
        at += 1;
        s.use_mana_well = b[at];
        at += 1;
        s.discards
            .copy_from_slice(&b[at..at + MAX_VOLUNTARY_DISCARDS]);
        at += MAX_VOLUNTARY_DISCARDS;
        s.n_discards = b[at];
        s.pick_offer = b[at + 1];
        s.settle_random = b[at + 2];
        at += 3;
        if b.len() >= SPELL_TURN_SPEC_BYTES_W2 {
            s.pcb_mode = b[at];
            at += 1;
            if s.pcb_mode > 2 {
                bail!("spell turn spec: invalid pcb_mode {}", s.pcb_mode);
            }
            s.pcb_cards.copy_from_slice(&b[at..at + 7]);
            at += 7;
            s.pcb_money_spent_le.copy_from_slice(&b[at..at + 2]);
            at += 2;
            s.pcb_exiled_mask_le.copy_from_slice(&b[at..at + 4]);
            at += 4;
        }
        if b.len() >= SPELL_TURN_SPEC_BYTES_W3 {
            for op in &mut s.cs_terrain_ops {
                op.kind = b[at];
                op.op = b[at + 1];
                op.dst = b[at + 2];
                op.anchor = b[at + 3];
                at += 4;
            }
            s.n_cs_terrain = b[at];
            at += 1;
            for op in &mut s.end_terrain_ops {
                op.kind = b[at];
                op.op = b[at + 1];
                op.dst = b[at + 2];
                op.anchor = b[at + 3];
                at += 4;
            }
            s.n_end_terrain = b[at];
            at += 1;
        }
        if b.len() >= SPELL_TURN_SPEC_BYTES_W4 {
            s.combat_cards.copy_from_slice(&b[at..at + 8]);
            at += 8;
            s.repeat_spent = b[at];
            at += 1;
            s.repeat_bounced_plus1.copy_from_slice(&b[at..at + 2]);
            at += 2;
            s.combat_ward_mana = b[at];
            at += 1;
        }
        if b.len() >= SPELL_TURN_SPEC_BYTES_W5 {
            s.combat_dooms = b[at];
            s.combat_doom_ward_mana = b[at + 1];
            at += 2;
        }
        if b.len() >= SPELL_TURN_SPEC_BYTES_W6 {
            for d in &mut s.disps {
                d.src = b[at];
                d.dst = b[at + 1];
                at += 2;
            }
            s.n_disps = b[at];
            at += 1;
            s.cat2a_cards.copy_from_slice(&b[at..at + 5]);
            at += 5;
        }
        if b.len() >= SPELL_TURN_SPEC_BYTES {
            for m in &mut s.cat3_moves {
                m.src = b[at];
                m.dst = b[at + 1];
                at += 2;
            }
            s.n_cat3_moves = b[at];
            at += 1;
            for p in &mut s.portals {
                p.src = b[at];
                p.dst = b[at + 1];
                at += 2;
            }
            s.n_portals = b[at];
            at += 1;
            s.raise_zombies
                .copy_from_slice(&b[at..at + MAX_RAISE_ZOMBIES]);
            at += MAX_RAISE_ZOMBIES;
            s.n_raise_zombies = b[at];
        }
        if (s.n_durs as usize) > MAX_DUR_CASTS {
            bail!("spell turn spec: n_durs {} > {MAX_DUR_CASTS}", s.n_durs);
        }
        if (s.n_discards as usize) > MAX_VOLUNTARY_DISCARDS {
            bail!(
                "spell turn spec: n_discards {} > {MAX_VOLUNTARY_DISCARDS}",
                s.n_discards
            );
        }
        if (s.pick_offer as usize) > MAX_OFFER {
            bail!("spell turn spec: invalid pick_offer {}", s.pick_offer);
        }
        if (s.n_cs_terrain as usize) > MAX_CS_TERRAIN_OPS {
            bail!(
                "spell turn spec: n_cs_terrain {} > {MAX_CS_TERRAIN_OPS}",
                s.n_cs_terrain
            );
        }
        if (s.n_end_terrain as usize) > MAX_END_TERRAIN_OPS {
            bail!(
                "spell turn spec: n_end_terrain {} > {MAX_END_TERRAIN_OPS}",
                s.n_end_terrain
            );
        }
        if (s.n_disps as usize) > MAX_ENEMY_DISPS {
            bail!(
                "spell turn spec: n_disps {} > {MAX_ENEMY_DISPS}",
                s.n_disps
            );
        }
        for dc in s.durs_slice() {
            if SpellId::from_u8(dc.spell).is_none() {
                bail!("spell turn spec: invalid dur spell id {}", dc.spell);
            }
            if dc.target != NO_CELL && (dc.target as usize) >= NUM_CELLS {
                bail!("spell turn spec: invalid dur target {}", dc.target);
            }
        }
        for &d in s.discards_slice() {
            if SpellId::from_u8(d).is_none() {
                bail!("spell turn spec: invalid discard spell id {d}");
            }
        }
        for op in s
            .cs_terrain_ops_slice()
            .iter()
            .chain(s.end_terrain_ops_slice().iter())
        {
            if TerrainKind::from_u8(op.kind).is_none() {
                bail!("spell turn spec: invalid terrain op kind {}", op.kind);
            }
            if op.op > TERRAIN_OP_TERRAFORM {
                bail!("spell turn spec: invalid terrain op tag {}", op.op);
            }
            if (op.dst as usize) >= NUM_CELLS {
                bail!("spell turn spec: invalid terrain op dst {}", op.dst);
            }
            if op.anchor != NO_CELL && (op.anchor as usize) >= NUM_CELLS {
                bail!("spell turn spec: invalid terrain op anchor {}", op.anchor);
            }
        }
        for &v in &s.repeat_bounced_plus1 {
            if v != 0 {
                let Some(sp) = SpellId::from_u8(v - 1) else {
                    bail!("spell turn spec: invalid repeat_bounced_plus1 entry {v}");
                };
                if sp.is_duration() {
                    bail!(
                        "spell turn spec: repeat_bounced_plus1 entry {sp} cannot be a duration spell"
                    );
                }
            }
        }
        for d in s.disps_slice() {
            if (d.src as usize) >= NUM_CELLS || (d.dst as usize) >= NUM_CELLS {
                bail!(
                    "spell turn spec: invalid enemy disp ({}, {})",
                    d.src,
                    d.dst
                );
            }
        }
        Ok(s)
    }
}

// ── Exact O(1) Deferred-ManaWell Potential `Phi` Helpers (`#1538` §2.2 + `W5` + `W4 M5.1`)

/// Summary of the exact O(1) `Phi` potential for a candidate turn spell multiset `S`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhiEval {
    /// Potential without casting `ManaWell`: `m_0 + H_0 - |S| + K(S) - C(S)`.
    pub phi_no: i32,
    /// Potential if `ManaWell` is cast before durations: `m_0 + H_0 - |S| - 1 + K(S)`.
    pub phi_well: i32,
    /// Resulting mana after casting `S` without `ManaWell`: `m_0 + K(S) - C(S)`.
    pub mana_no_well: i32,
    /// Resulting mana after casting `ManaWell` + `S`: `m_0 + K(S)` (or `-1` if `Repeat` bounced `ManaWell`).
    pub mana_with_well: i32,
    /// Whether `ManaWell` is available (`!base_inf_mana && rem_mana_well > 0`).
    pub can_use_well: bool,
    /// Whether `Repeat` headroom (`game.py:7965`) holds on the no-`ManaWell` path (`#1617 M5.1`).
    pub no_well_headroom_ok: bool,
    /// Whether `Repeat` headroom (`game.py:7965`) holds on the with-`ManaWell` path (`#1617 M5.1`).
    pub with_well_headroom_ok: bool,
}

impl PhiEval {
    /// Evaluate `Phi_no` and `Phi_well` in O(1) from base turn-start mana `m0`,
    /// base hand size `h0`, whether `base_inf_mana` is already active (`NECRO_MANA` or
    /// already cast `ManaWell`), remaining `ManaWell` copies in hand, and multiset
    /// aggregates `(count_s, cantrips_k, total_cost_c)` where `total_cost_c` is `0` if
    /// `base_inf_mana` else `sum(base_cost + ward(target))`.
    #[inline]
    pub const fn compute(
        m0: i32,
        h0: i32,
        base_inf_mana: bool,
        rem_mana_well: u8,
        count_s: i32,
        cantrips_k: i32,
        total_cost_c: i32,
    ) -> Self {
        let eff_cost = if base_inf_mana { 0 } else { total_cost_c };
        let mana_no_well = m0 + cantrips_k - eff_cost;
        let mana_with_well = m0 + cantrips_k;
        let rem_cards = h0 - count_s;
        let phi_no = mana_no_well + rem_cards;
        let phi_well = mana_with_well + rem_cards - 1;
        let can_use_well = !base_inf_mana && rem_mana_well > 0;
        Self {
            phi_no,
            phi_well,
            mana_no_well,
            mana_with_well,
            can_use_well,
            no_well_headroom_ok: true,
            with_well_headroom_ok: true,
        }
    }

    /// Wave-4 exact O(1) `Phi` + `Repeat` headroom evaluation (`#1608` §2.3 + `#1617 M5.1`):
    ///
    /// Computes separate `delta_after_no_well` and `delta_after_with_well` headroom checks so
    /// warded Cantrips (`Weaken(ward=1)`) under `ManaWell` vs no-`ManaWell` are never conflated,
    /// and models `Repeat -> ManaWell` (`mw_bounced`: `Repeat` pays `1M` before `inf_mana` activates,
    /// while `ManaWell` itself bounces back to hand).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub const fn compute_with_repeat(
        m0: i32,
        h0: i32,
        base_inf_mana: bool,
        rem_mana_well: u8,
        count_net_non_mw: i32,
        cantrips_k: i32,
        total_cost_c: i32,
        has_repeat: bool,
        mw_bounced: bool,
        delta_after_no_well: i32,
        delta_after_with_well: i32,
    ) -> Self {
        let eff_cost_no = if base_inf_mana { 0 } else { total_cost_c };
        let mana_no_well = m0 + cantrips_k - eff_cost_no;
        let rem_cards_no = h0 - count_net_non_mw;
        let phi_no = mana_no_well + rem_cards_no;

        let mw_repeat_cost = if mw_bounced && !base_inf_mana { 1 } else { 0 };
        let mana_with_well = m0 + cantrips_k - mw_repeat_cost;
        let rem_cards_well = h0 - count_net_non_mw - if mw_bounced { 0 } else { 1 };
        let phi_well = mana_with_well + rem_cards_well;

        let can_use_well = !base_inf_mana && rem_mana_well > 0;
        let no_well_headroom_ok = !mw_bounced && (!has_repeat || phi_no + delta_after_no_well >= 1);
        let with_well_headroom_ok =
            (!has_repeat && !mw_bounced) || phi_well + delta_after_with_well >= 1;
        Self {
            phi_no,
            phi_well,
            mana_no_well,
            mana_with_well,
            can_use_well,
            no_well_headroom_ok,
            with_well_headroom_ok,
        }
    }

    /// True if the no-`ManaWell` path is prefix-legal (`#1617 M5.1` + `M6.2`).
    #[inline]
    pub const fn no_well_ok(self, count_s: i32) -> bool {
        if count_s == 0 {
            true
        } else {
            self.phi_no >= 0 && self.no_well_headroom_ok
        }
    }

    /// True if the with-`ManaWell` path is available and prefix-legal (`#1617 M5.1` + `M6.2`).
    #[inline]
    pub const fn with_well_ok(self, count_s: i32) -> bool {
        if !self.can_use_well {
            return false;
        }
        if count_s == 0 {
            true
        } else {
            self.phi_well >= 0 && self.with_well_headroom_ok
        }
    }

    /// Exact legality predicate (`W5` / Opus `B5` / Wave-4 `M5.1`):
    /// - Empty `S` (`count_s == 0`, i.e., `Done`) is ALWAYS legal, even when `Phi_0 < 0`
    ///   (e.g., double-drained with empty hand; EOT debt settlement clamps to `0`).
    /// - Non-empty `S` is legal iff `no_well_ok(count_s) || with_well_ok(count_s)`.
    #[inline]
    pub const fn is_legal(self, count_s: i32) -> bool {
        self.no_well_ok(count_s) || self.with_well_ok(count_s)
    }

    /// True when `ManaWell` is strictly required to legally pay for `S`.
    #[inline]
    pub const fn mana_well_forced(self, count_s: i32) -> bool {
        count_s > 0 && !self.no_well_ok(count_s) && self.with_well_ok(count_s)
    }

    /// True when `CardSettlement` S1 should expose the binary `{UseManaWell, SkipManaWell}`
    /// choice (both paths are legal and `mana_no_well < 0` so `ManaWell` saves debt).
    #[inline]
    pub const fn mana_well_optional(self) -> bool {
        self.can_use_well
            && self.mana_no_well < 0
            && self.phi_no >= 0
            && self.no_well_headroom_ok
            && self.phi_well >= 0
            && self.with_well_headroom_ok
    }
}

/// Check if casting `spell` on `cell` is a no-op relative to canonical stats and Wave-5
/// banners/banner-cap on `cell` (`W5` + `#1620 M4`).
///
/// Note: `Nerf` on a `0`-attack numeric unit raises attack to `1`, and Wave-5 banner casts
/// that change `effective_wave5_key` (including `banner_count` up to 3 for 3-banner cap blocking)
/// are NOT no-ops!
#[inline]
pub fn is_canonical_noop_cast(
    base: &UnitStats,
    existing: UnitDur,
    durs_so_far: &[DurCast],
    spell: SpellId,
    cell: u8,
) -> bool {
    let dur_before = UnitDur::eval_canonical_multiset(base, existing, durs_so_far, cell);
    let mut extended = Vec::with_capacity(durs_so_far.len() + 1);
    extended.extend_from_slice(durs_so_far);
    extended.push(DurCast::new(spell, cell));
    let dur_after = UnitDur::eval_canonical_multiset(base, existing, &extended, cell);
    dur_before.apply_to(*base) == dur_after.apply_to(*base)
        && dur_before.effective_wave5_key() == dur_after.effective_wave5_key()
}

#[cfg(test)]
mod tests {
    use std::hint::black_box;
    use std::sync::Arc;
    use std::time::Instant;

    use super::{
        canonicalize_repeat_bounced, determinize_for_mover, encode_rdur_cell,
        encode_rdur_cell_with_terrain, full_deck_counts, is_canonical_noop_cast, multiset_total,
        pack_terrain_blockade_nibble, sample_spell_worlds_for_mover, spell_mask_for_wave,
        try_spell_mask_for_wave, CombatSpellPlan, DurCast, EnemyDisp, ObservableSpellView,
        PhiEval, SpawnGrant, SpellId, SpellState, SpellTurnSpec, TerrainOp, UnitDur,
        BLOCKADE_SPELL_MASK, CAT1_SPELL_MASK, CAT2A_SPELL_MASK, CAT2B_SPELL_MASK, CAT3_SPELL_MASK,
        FULL_46_SPELL_MASK, MAX_SPELLS_WAVE, NUM_SPELLS, SPELL_META, SPELL_TURN_SPEC_BYTES,
        SPELL_TURN_SPEC_BYTES_W1, SPELL_TURN_SPEC_BYTES_W2, SPELL_TURN_SPEC_BYTES_W3,
        SPELL_TURN_SPEC_BYTES_W4, SPELL_TURN_SPEC_BYTES_W5, TERRAIN_OP_NATIVE,
        TERRAIN_OP_NORMALIZE, TERRAIN_OP_SPELL, TERRAIN_OP_TERRAFORM, WAVE1_SPELLS,
        WAVE1_SPELL_MASK, WAVE2_SPELLS, WAVE2_SPELL_MASK, WAVE3_SPELLS, WAVE3_SPELL_MASK,
        WAVE4_ADDED_MASK, WAVE4_SPELLS, WAVE4_SPELL_MASK, WAVE5_ONLY_SPELL_MASK, WAVE5_SPELLS,
        WAVE5_SPELL_MASK, WAVE6_SPELL_MASK, WILD_CARD_MODE_DAMAGE, WILD_CARD_MODE_UNSUMMON,
    };
    use crate::bitboard::bit;
    use crate::map::{rot, rot_bb, NO_CELL};
    use crate::units::{Attack, TerrainKind, UnitDef};

    #[test]
    fn taxonomy_46_counts_and_wave1_mask() {
        assert_eq!(SPELL_META.len(), 46);
        for (i, m) in SPELL_META.iter().enumerate() {
            assert_eq!(m.id as usize, i);
            assert_eq!(SpellId::from_u8(i as u8), Some(m.id));
            assert_eq!(SpellId::from_name(m.name), Some(m.id));
        }
        assert_eq!(SpellId::from_u8(46), None);
        assert_eq!(SPELL_META.iter().filter(|m| m.cantrip).count(), 10);
        assert_eq!(SPELL_META.iter().filter(|m| m.cost == 1).count(), 12);
        assert_eq!(SPELL_META.iter().filter(|m| m.duration).count(), 18);
        assert_eq!(SPELL_META.iter().filter(|m| m.banner).count(), 8);
        assert_eq!(multiset_total(&full_deck_counts(FULL_46_SPELL_MASK)), 132);
        assert_eq!(WAVE1_SPELL_MASK.count_ones(), 12);
        assert_eq!(multiset_total(&full_deck_counts(WAVE1_SPELL_MASK)), 32);
        for sp in WAVE1_SPELLS {
            assert!(sp.is_wave1());
        }
    }

    #[test]
    fn unit_dur_order_and_canonical_eval() {
        let base = UnitDef::new(4, 2, 5, 5, 2, 2, false, true, false, false).to_unit_stats();
        // Protection then Shield: (5 + 3) * 2 = 16.
        let mut d_ps = UnitDur::EMPTY;
        d_ps.apply_spell(&base, SpellId::Protection);
        d_ps.apply_spell(&base, SpellId::Shield);
        let eff_ps = d_ps.apply_to(base);
        assert_eq!(eff_ps.defense, 16);
        assert_eq!(eff_ps.ward, 1);

        // Shield then Protection: 5 * 2 + 3 = 13.
        let mut d_sp = UnitDur::EMPTY;
        d_sp.apply_spell(&base, SpellId::Shield);
        d_sp.apply_spell(&base, SpellId::Protection);
        let eff_sp = d_sp.apply_to(base);
        assert_eq!(eff_sp.defense, 13);
        assert_eq!(eff_sp.ward, 1);

        // Canonical multiset always chooses Protection* -> Shield* = 16 regardless of input order.
        let casts = [DurCast::new(SpellId::Shield, 7), DurCast::new(SpellId::Protection, 7)];
        let d_can = UnitDur::eval_canonical_multiset(&base, UnitDur::EMPTY, &casts, 7);
        assert_eq!(d_can.apply_to(base).defense, 16);

        // Enemy attack stacking: base atk 3, Nerf + Weaken -> canonical Nerf(1) then Weaken(0) = 0.
        let base3 = UnitDef::new(4, 2, 3, 2, 1, 1, false, false, false, false).to_unit_stats();
        let casts_nw = [DurCast::new(SpellId::Weaken, 3), DurCast::new(SpellId::Nerf, 3)];
        let d_nw = UnitDur::eval_canonical_multiset(&base3, UnitDur::EMPTY, &casts_nw, 3);
        assert_eq!(d_nw.apply_to(base3).attack, Attack::Damage(0));

        // Operational order Weaken(2) then Nerf(max(1, 0) = 1) != canonical 0.
        let mut d_wn = UnitDur::EMPTY;
        d_wn.apply_spell(&base3, SpellId::Weaken);
        d_wn.apply_spell(&base3, SpellId::Nerf);
        assert_eq!(d_wn.apply_to(base3).attack, Attack::Damage(1));

        // Nerf on 0-atk numeric unit raises attack to 1 (NOT a no-op!).
        let mut base0 = base3;
        base0.attack = Attack::Damage(0);
        let mut d_n0 = UnitDur::EMPTY;
        d_n0.apply_spell(&base0, SpellId::Nerf);
        assert_eq!(d_n0.apply_to(base0).attack, Attack::Damage(1));
        assert!(!is_canonical_noop_cast(
            &base0,
            UnitDur::EMPTY,
            &[],
            SpellId::Nerf,
            3
        ));

        // FreezeRay zeroes symbolic `*` / `**` / `***` attacks.
        let sorc = UnitDef::new_unsummon_k(5, 2, 2, 3, 2, 1, false, false, true, false, true)
            .to_unit_stats();
        let mut d_fr = UnitDur::EMPTY;
        d_fr.apply_spell(&sorc, SpellId::FreezeRay);
        assert_eq!(d_fr.apply_to(sorc).attack, Attack::Damage(0));
        // Weaken/Nerf/Ray on symbolic are no-ops.
        assert!(is_canonical_noop_cast(
            &sorc,
            UnitDur::EMPTY,
            &[],
            SpellId::Weaken,
            4
        ));
        assert!(is_canonical_noop_cast(
            &sorc,
            UnitDur::EMPTY,
            &[],
            SpellId::Nerf,
            4
        ));
        assert!(is_canonical_noop_cast(
            &sorc,
            UnitDur::EMPTY,
            &[],
            SpellId::RayOfEnfeeblement,
            4
        ));

        // High-HP shield stacking does not overflow encode_rdur_cell.
        let mut d_hi = UnitDur::EMPTY;
        for _ in 0..8 {
            d_hi.apply_spell(&base, SpellId::Shield);
        }
        assert_eq!(d_hi.apply_to(base).defense, 5u16 << 8);
        let enc = encode_rdur_cell(&base, &d_hi);
        assert_eq!(enc[0], 8);
        assert_eq!(enc[1], 0);
        assert_eq!((enc[3] >> 5) & 1, 1, "has_shield bit 5");
        assert_eq!(enc[3] >> 6, 3, "ward_bonus clamped to 3 in bits 6..=7");
    }

    #[test]
    fn observable_view_zero_leak_and_determinizer_conservation() {
        let mut sp = SpellState::new(WAVE1_SPELL_MASK, true, 0x1234_5678_9ABC_DEF0);
        assert!(sp.cold.check_conservation());
        let obs1 = ObservableSpellView::from_spell_state(&sp, 0);
        let (mut a1, mut b1) = (1u64, 2u64);
        obs1.mix_into_hash(&mut a1, &mut b1);

        // Determinize for mover 0 with different seeds: mover-observable view & conservation must match.
        for seed in [11u64, 22, 33, 44, 55] {
            let det = determinize_for_mover(&sp, 0, seed);
            assert!(det.cold.check_conservation());
            let obs_det = ObservableSpellView::from_spell_state(&det, 0);
            assert_eq!(obs_det, obs1);
            let (mut a2, mut b2) = (1u64, 2u64);
            obs_det.mix_into_hash(&mut a2, &mut b2);
            assert_eq!((a1, b1), (a2, b2));
        }

        // Mutating hidden opponent fields (hands[1], passed[1], deck_counts, deck_seed) while
        // keeping opp_hand_size & pub_passed_cnt[1] fixed must NOT alter ObservableSpellView!
        let c = sp.cold_mut();
        c.deck_seed ^= 0xDEAD_BEEF_CAFE_BABE;
        // Move a card from deck to hands[1] and another from hands[1] to deck if any, or swap deck_seed.
        if let Some(d_idx) = c.deck_counts.iter().position(|&n| n > 0) {
            c.deck_counts[d_idx] -= 1;
            c.hands[1][d_idx] += 1;
            let obs_after_draw = ObservableSpellView::from_spell_state(&sp, 0);
            // Now swap opp's card identity to a different card in deck (keeping opp_hand_size == 1).
            let mut sp2 = sp.clone();
            let c2 = sp2.cold_mut();
            if let Some(other) = c2
                .deck_counts
                .iter()
                .enumerate()
                .position(|(idx, &n)| n > 0 && idx != d_idx)
            {
                c2.hands[1][d_idx] -= 1;
                c2.deck_counts[d_idx] += 1;
                c2.deck_counts[other] -= 1;
                c2.hands[1][other] += 1;
                c2.deck_seed = 0x9999;
                let obs2 = ObservableSpellView::from_spell_state(&sp2, 0);
                assert_eq!(obs_after_draw, obs2);
            }
        }
    }

    #[test]
    fn phi_edge_cases_and_spell_turn_spec_roundtrip() {
        // Phi_0 < 0 (double-drained, empty hand): empty S (Done) is still legal; non-empty is not.
        let p0 = PhiEval::compute(-2, 0, false, 0, 0, 0, 0);
        assert_eq!(p0.phi_no, -2);
        assert!(p0.is_legal(0));
        assert!(!p0.is_legal(1));

        // ManaWell forced when phi_no < 0 but phi_well >= 0.
        let pf = PhiEval::compute(0, 2, false, 1, 1, 0, 2);
        assert_eq!(pf.phi_no, -1);
        assert_eq!(pf.phi_well, 0);
        assert!(pf.is_legal(1));
        assert!(pf.mana_well_forced(1));
        assert!(!pf.mana_well_optional());

        // SpellTurnSpec wire roundtrip + canonical realization order.
        let mut spec = SpellTurnSpec::EMPTY;
        assert!(spec.push_dur(DurCast::new(SpellId::Shield, 10)));
        assert!(spec.push_dur(DurCast::new(SpellId::Protection, 10)));
        assert!(spec.push_dur(DurCast::new(SpellId::FreezeRay, 20)));
        assert!(spec.push_dur(DurCast::new(SpellId::Nerf, 20)));
        assert!(spec.push_discard(SpellId::Shackle));
        spec.use_mana_well = 1;
        spec.pick_offer = 2;
        spec.canonicalize();
        let raw = spec.to_bytes();
        let dec = SpellTurnSpec::from_bytes(&raw).expect("valid SpellTurnSpec");
        assert_eq!(dec, spec);

        let ord = spec.durs_in_realization_order();
        assert_eq!(ord[0], DurCast::new(SpellId::Protection, 10));
        assert_eq!(ord[1], DurCast::new(SpellId::Shield, 10));
        assert_eq!(ord[2], DurCast::new(SpellId::Nerf, 20));
        assert_eq!(ord[3], DurCast::new(SpellId::FreezeRay, 20));
    }

    #[test]
    fn wave2_masks_grants_and_spec_compat() {
        assert_eq!(CAT3_SPELL_MASK.count_ones(), 7);
        assert_eq!(WAVE2_SPELL_MASK.count_ones(), 19);
        assert_eq!(multiset_total(&full_deck_counts(CAT3_SPELL_MASK)), 22);
        assert_eq!(multiset_total(&full_deck_counts(WAVE2_SPELL_MASK)), 54);
        for sp in WAVE2_SPELLS {
            assert!(sp.is_wave2());
            assert_eq!(sp.is_cat3(), !sp.is_wave1());
        }
        assert_eq!(UnitDur::EMPTY.banner_count(), 0);

        // Turn-local grants: PartialEq ignores tail, rotation rotates cell & bitboard,
        // determinizer preserves grants, and ObservableSpellView hashes active grants.
        let mut sp = SpellState::new(WAVE2_SPELL_MASK, true, 0xABCD);
        let obs_empty = ObservableSpellView::from_spell_state(&sp, 0);
        let (mut ha0, mut hb0) = (11u64, 22u64);
        obs_empty.mix_into_hash(&mut ha0, &mut hb0);

        sp.turn_spawn_grant |= bit(5);
        assert!(sp.push_spawn_grant(7, 1));
        assert!(sp.push_spawn_grant(9, 2));
        let mut sp_tail = sp.clone();
        sp_tail.spawn_grants[15] = SpawnGrant {
            cell: 42,
            reach: 2,
            order: 99,
        };
        assert_eq!(sp, sp_tail, "PartialEq must ignore inactive grant tail");

        let obs_grants = ObservableSpellView::from_spell_state(&sp, 0);
        let (mut ha1, mut hb1) = (11u64, 22u64);
        obs_grants.mix_into_hash(&mut ha1, &mut hb1);
        assert_ne!((ha0, hb0), (ha1, hb1));

        let det = determinize_for_mover(&sp, 0, 0x5555);
        assert_eq!(det.turn_spawn_grant, sp.turn_spawn_grant);
        assert_eq!(det.n_spawn_grants, sp.n_spawn_grants);
        assert_eq!(det.next_grant_order, sp.next_grant_order);
        assert_eq!(det.spawn_grants_slice(), sp.spawn_grants_slice());

        let r = sp.rotated();
        assert_eq!(r.turn_spawn_grant, rot_bb(bit(5)));
        assert_eq!(r.n_spawn_grants, 2);
        assert_eq!(r.spawn_grants[0].cell, rot(7) as u8);
        assert_eq!(r.spawn_grants[0].reach, 1);
        assert_eq!(r.spawn_grants[1].cell, rot(9) as u8);
        assert_eq!(r.spawn_grants[1].reach, 2);

        // SpellTurnSpec 45B W1 + 59B W2 + 101B W3 + 113B W4 + 115B W5 + 137B W6 wire compatibility & is_empty().
        assert_eq!(SPELL_TURN_SPEC_BYTES_W1, 45);
        assert_eq!(SPELL_TURN_SPEC_BYTES_W2, 59);
        assert_eq!(SPELL_TURN_SPEC_BYTES_W3, 101);
        assert_eq!(SPELL_TURN_SPEC_BYTES_W4, 113);
        assert_eq!(SPELL_TURN_SPEC_BYTES_W5, 115);
        assert_eq!(SPELL_TURN_SPEC_BYTES, 137);
        let mut spec = SpellTurnSpec::EMPTY;
        assert!(spec.is_empty());
        spec.pcb_mode = 1;
        spec.pcb_cards = [1, 0, 1, 0, 1, 1, 0];
        spec.set_pcb_money_spent(7);
        spec.set_pcb_exiled_mask(0b10101);
        assert!(!spec.is_empty());
        let raw113 = spec.to_bytes();
        let dec113 = SpellTurnSpec::from_bytes(&raw113).expect("113B roundtrip");
        assert_eq!(dec113, spec);
        assert_eq!(dec113.pcb_money_spent(), 7);
        assert_eq!(dec113.pcb_exiled_mask(), 0b10101);
        let raw101 = &raw113[..SPELL_TURN_SPEC_BYTES_W3];
        let dec101 = SpellTurnSpec::from_bytes(raw101).expect("101B W3 compat");
        assert_eq!(dec101, spec);
        let raw59 = &raw113[..SPELL_TURN_SPEC_BYTES_W2];
        let dec59 = SpellTurnSpec::from_bytes(raw59).expect("59B W2 compat");
        assert_eq!(dec59, spec);

        // Legacy 45B W1 slice decodes cleanly with zeroed PCB/terrain fields.
        let mut w1 = SpellTurnSpec::EMPTY;
        w1.use_mana_well = 1;
        w1.push_dur(DurCast::new(SpellId::Shield, 3));
        let raw45 = &w1.to_bytes()[..SPELL_TURN_SPEC_BYTES_W1];
        let dec45 = SpellTurnSpec::from_bytes(raw45).expect("45B W1 compat");
        assert_eq!(dec45, w1);
        assert_eq!(dec45.pcb_mode, 0);
        assert_eq!(dec45.pcb_cards, [0; 7]);
        assert_eq!(dec45.pcb_money_spent(), 0);
        assert_eq!(dec45.pcb_exiled_mask(), 0);
        assert_eq!(dec45.n_cs_terrain, 0);
        assert_eq!(dec45.n_end_terrain, 0);
    }

    #[test]
    fn wave3_masks_terrains_blockades_dur21_and_101b_spec() {
        assert_eq!(CAT2B_SPELL_MASK.count_ones(), 6);
        assert_eq!(BLOCKADE_SPELL_MASK.count_ones(), 1);
        assert_eq!(WAVE3_SPELL_MASK.count_ones(), 26);
        assert_eq!(multiset_total(&full_deck_counts(CAT2B_SPELL_MASK)), 12);
        assert_eq!(multiset_total(&full_deck_counts(BLOCKADE_SPELL_MASK)), 2);
        assert_eq!(multiset_total(&full_deck_counts(WAVE3_SPELL_MASK)), 68);
        for sp in WAVE3_SPELLS {
            assert!(sp.is_wave3());
        }
        assert_eq!(SpellId::Firestorm.terrain_kind(), Some(TerrainKind::Firestorm));
        assert_eq!(SpellId::Earthquake.terrain_kind(), Some(TerrainKind::Earthquake));
        assert_eq!(SpellId::Flood.terrain_kind(), Some(TerrainKind::Flood));
        assert_eq!(SpellId::Whirlwind.terrain_kind(), Some(TerrainKind::Whirlwind));
        assert_eq!(SpellId::Normalize.terrain_kind(), None);
        assert_eq!(SpellId::Terraform.terrain_kind(), None);

        // dur21 Byte 0 packing (#1621 M5.3): tb_code = terrain_0_to_4 + 5 * blockaded (0..=9).
        assert_eq!(pack_terrain_blockade_nibble(None, false), 0);
        assert_eq!(pack_terrain_blockade_nibble(Some(TerrainKind::Firestorm), false), 1);
        assert_eq!(pack_terrain_blockade_nibble(Some(TerrainKind::Whirlwind), false), 4);
        assert_eq!(pack_terrain_blockade_nibble(None, true), 5);
        assert_eq!(pack_terrain_blockade_nibble(Some(TerrainKind::Firestorm), true), 6);
        assert_eq!(pack_terrain_blockade_nibble(Some(TerrainKind::Whirlwind), true), 9);

        let base = UnitDef::new(4, 2, 5, 5, 2, 2, false, true, false, false).to_unit_stats();
        let mut dur = UnitDur::EMPTY;
        dur.apply_spell(&base, SpellId::Shield);
        let plain = encode_rdur_cell(&base, &dur);
        let no_tb = encode_rdur_cell_with_terrain(Some(&base), &dur, None, false);
        assert_eq!(no_tb, plain, "bit-identical when no terrain/blockade");
        let on_fire = encode_rdur_cell_with_terrain(
            Some(&base),
            &dur,
            Some(TerrainKind::Firestorm),
            false,
        );
        assert_eq!(on_fire[0], 0x11, "Shield(1) + Firestorm(1<<4) = 0x11");
        assert_eq!(&on_fire[1..], &plain[1..]);
        let empty_both = encode_rdur_cell_with_terrain(
            None,
            &UnitDur::EMPTY,
            Some(TerrainKind::Flood),
            true,
        );
        assert_eq!(empty_both, [(3 + 5) << 4, 0, 0, 0]);

        // SpellState terrains, blockades, terrain_necro_just_picked: rotation, obs hash, determinizer.
        let mut sp = SpellState::new(WAVE3_SPELL_MASK, true, 0x3333);
        let obs0 = ObservableSpellView::from_spell_state(&sp, 0);
        let (mut ha0, mut hb0) = (7u64, 13u64);
        obs0.mix_into_hash(&mut ha0, &mut hb0);

        sp.terrains[TerrainKind::Firestorm.index()] = 12;
        sp.terrains[TerrainKind::Flood.index()] = 25;
        sp.blockades[0] = bit(12); // E1: same hex as Firestorm!
        sp.blockades[1] = bit(30);
        sp.terrain_necro_just_picked = [true, false];
        assert_eq!(sp.terrain_at(12), Some(TerrainKind::Firestorm));
        assert_eq!(sp.terrain_at(25), Some(TerrainKind::Flood));
        assert_eq!(sp.terrain_at(30), None);
        assert_eq!(sp.terrains_bb(), bit(12) | bit(25));
        assert_eq!(sp.all_blockades(), bit(12) | bit(30));

        let obs1 = ObservableSpellView::from_spell_state(&sp, 0);
        let (mut ha1, mut hb1) = (7u64, 13u64);
        obs1.mix_into_hash(&mut ha1, &mut hb1);
        assert_ne!((ha0, hb0), (ha1, hb1));

        let det = determinize_for_mover(&sp, 0, 0x9999);
        assert_eq!(det.terrains, sp.terrains);
        assert_eq!(det.blockades, sp.blockades);
        assert_eq!(det.terrain_necro_just_picked, sp.terrain_necro_just_picked);

        let r = sp.rotated();
        assert_eq!(r.terrains[TerrainKind::Firestorm.index()], rot(12) as u8);
        assert_eq!(r.terrains[TerrainKind::Flood.index()], rot(25) as u8);
        assert_eq!(r.terrains[TerrainKind::Earthquake.index()], NO_CELL);
        assert_eq!(r.blockades, [rot_bb(bit(30)), rot_bb(bit(12))]);
        assert_eq!(r.terrain_necro_just_picked, [false, true]);
        assert_eq!(r.rotated(), sp);

        // 101B SpellTurnSpec with cs_terrain_ops and end_terrain_ops roundtrips and rotates.
        let mut s3 = SpellTurnSpec::EMPTY;
        assert!(s3.is_empty());
        assert!(s3.push_cs_terrain_op(TerrainOp::new(
            TerrainKind::Firestorm,
            TERRAIN_OP_NORMALIZE,
            12,
            NO_CELL,
        )));
        assert!(s3.push_end_terrain_op(TerrainOp::new(
            TerrainKind::Flood,
            TERRAIN_OP_NATIVE,
            20,
            19,
        )));
        assert!(s3.push_end_terrain_op(TerrainOp::new(
            TerrainKind::Earthquake,
            TERRAIN_OP_SPELL,
            22,
            21,
        )));
        assert!(s3.push_end_terrain_op(TerrainOp::new(
            TerrainKind::Whirlwind,
            TERRAIN_OP_TERRAFORM,
            24,
            23,
        )));
        assert!(!s3.is_empty());
        s3.canonicalize();
        let raw = s3.to_bytes();
        assert_eq!(raw.len(), SPELL_TURN_SPEC_BYTES);
        assert_eq!(SpellTurnSpec::from_bytes(&raw).unwrap(), s3);
        assert_eq!(
            SpellTurnSpec::from_bytes(&raw[..SPELL_TURN_SPEC_BYTES_W3]).unwrap(),
            s3
        );
        let sr = s3.rotated();
        assert_eq!(sr.cs_terrain_ops[0].dst, rot(12) as u8);
        assert_eq!(sr.cs_terrain_ops[0].anchor, NO_CELL);
        assert_eq!(sr.end_terrain_ops[0].dst, rot(20) as u8);
        assert_eq!(sr.end_terrain_ops[0].anchor, rot(19) as u8);
        assert_eq!(sr.rotated(), s3);
    }

    #[test]
    fn wave4_masks_combat_state_113b_spec_and_repeat_phi() {
        assert_eq!(CAT1_SPELL_MASK.count_ones(), 8);
        assert_eq!(WAVE4_ADDED_MASK.count_ones(), 9);
        assert_eq!(WAVE4_SPELL_MASK.count_ones(), 35);
        assert_eq!(multiset_total(&full_deck_counts(CAT1_SPELL_MASK)), 32);
        assert_eq!(multiset_total(&full_deck_counts(WAVE4_ADDED_MASK)), 34);
        assert_eq!(multiset_total(&full_deck_counts(WAVE4_SPELL_MASK)), 102);
        for sp in WAVE4_SPELLS {
            assert!(sp.is_wave4());
        }
        assert!(SpellId::Fester.is_cat1() && SpellId::Fester.is_cat1a());
        assert!(SpellId::UnholyMight.is_cat1() && SpellId::UnholyMight.is_cat1c());
        assert!(!SpellId::Repeat.is_cat1() && SpellId::Repeat.is_wave4());

        // Turn-local Wave-4 state: rotation (both key & value for last_attack_target),
        // ObservableSpellView hashing (M1.4), determinizer preservation, and sweep on clear.
        let mut sp = SpellState::new(WAVE4_SPELL_MASK, true, 0x4444);
        let obs_default = ObservableSpellView::from_spell_state(&sp, 0);
        let (mut ha0, mut hb0) = (17u64, 29u64);
        obs_default.mix_into_hash(&mut ha0, &mut hb0);

        sp.repeat_spell = true;
        sp.crit_stacks[15] = 2;
        sp.last_attack_target[4] = 15;
        let obs_w4 = ObservableSpellView::from_spell_state(&sp, 0);
        let (mut ha1, mut hb1) = (17u64, 29u64);
        obs_w4.mix_into_hash(&mut ha1, &mut hb1);
        assert_ne!((ha0, hb0), (ha1, hb1));

        let det = determinize_for_mover(&sp, 0, 0x7777);
        assert_eq!(det.repeat_spell, true);
        assert_eq!(det.crit_stacks[15], 2);
        assert_eq!(det.last_attack_target[4], 15);

        let r = sp.rotated();
        assert!(r.repeat_spell);
        assert_eq!(r.crit_stacks[rot(15)], 2);
        assert_eq!(r.last_attack_target[rot(4)], rot(15) as u8);
        assert_eq!(r.rotated(), sp);

        // Sweeping dead target 15 clears crit_stacks[15] AND resets last_attack_target[4] to NO_CELL.
        sp.clear_cell_combat_state(15);
        assert_eq!(sp.crit_stacks[15], 0);
        assert_eq!(sp.last_attack_target[4], NO_CELL);

        // M8.2 repeat_bounced_plus1 canonicalization: NEVER `[0, x]`!
        assert_eq!(canonicalize_repeat_bounced([0, 0]), [0, 0]);
        assert_eq!(canonicalize_repeat_bounced([0, 5]), [5, 0]);
        assert_eq!(canonicalize_repeat_bounced([5, 0]), [5, 0]);
        assert_eq!(canonicalize_repeat_bounced([7, 3]), [3, 7]);

        // 113B SpellTurnSpec roundtrip, is_empty(), and M8.2 validation.
        let mut s4 = SpellTurnSpec::EMPTY;
        assert!(s4.is_empty());
        assert!(!s4.has_combat_spells());
        s4.combat_cards[SpellId::Fester.index()] = 2;
        s4.repeat_spent = 1;
        assert!(s4.push_repeat_bounced(SpellId::Dismember));
        assert!(!s4.push_repeat_bounced(SpellId::Shield)); // duration rejected
        s4.combat_ward_mana = 1;
        assert!(!s4.is_empty());
        assert!(s4.has_combat_spells());
        assert_eq!(s4.combat_cards_total(), 2);
        assert_eq!(
            s4.repeat_bounced_plus1,
            [(SpellId::Dismember as u8) + 1, 0]
        );
        let raw115 = s4.to_bytes();
        assert_eq!(raw115.len(), SPELL_TURN_SPEC_BYTES);
        assert_eq!(SpellTurnSpec::from_bytes(&raw115).unwrap(), s4);
        assert_eq!(
            SpellTurnSpec::from_bytes(&raw115[..SPELL_TURN_SPEC_BYTES_W4]).unwrap(),
            s4
        );

        // Reject invalid spell id (> NUM_SPELLS) or duration spell in repeat_bounced_plus1.
        let mut bad_id = raw115;
        bad_id[110] = (NUM_SPELLS as u8) + 1;
        assert!(SpellTurnSpec::from_bytes(&bad_id).is_err());
        let mut bad_dur = raw115;
        bad_dur[110] = (SpellId::Shield as u8) + 1;
        assert!(SpellTurnSpec::from_bytes(&bad_dur).is_err());

        // M10.1 CombatSpellPlan helper check.
        let empty_plan = CombatSpellPlan::empty(bit(3), Arc::from([]));
        assert_eq!(empty_plan.total_mana_no_well(), 0);
        assert_eq!(empty_plan.total_net_cards(), 0);
        assert_eq!(empty_plan.attacked_mask, bit(3));

        // M5.1 PhiEval::compute_with_repeat exact headroom checks:
        // Case A: m=0, H=2, [Repeat, Fester], bare Repeat->Fester (delta_after=0): phi_no=0 < 1 -> illegal!
        let p_bare = PhiEval::compute_with_repeat(0, 2, false, 0, 1, 0, 1, true, false, 0, 0);
        assert_eq!(p_bare.phi_no, 0);
        assert!(!p_bare.no_well_ok(1));
        assert!(!p_bare.is_legal(1));

        // Case B: m=0, H=2, [Repeat, Fester], Repeat->Fester->Fester (2nd Fester gives delta_after=1): legal!
        let p_dbl = PhiEval::compute_with_repeat(0, 2, false, 0, 2, 0, 1, true, false, 1, 1);
        assert_eq!(p_dbl.phi_no, -1);
        assert!(!p_dbl.no_well_ok(2));
        // With m=1: phi_no = 0, phi_no + delta_after = 1 >= 1 -> legal!
        let p_dbl_m1 = PhiEval::compute_with_repeat(1, 2, false, 0, 2, 0, 1, true, false, 1, 1);
        assert_eq!(p_dbl_m1.phi_no, 0);
        assert!(p_dbl_m1.no_well_ok(2));

        // Case C: Repeat->ManaWell with m=0, H=2, bare (delta_after=0) -> phi_well=0 < 1 -> illegal;
        // with Shield after (H=3, delta_after_with_well=1) -> phi_well=0, 0+1>=1 -> legal!
        let p_mw_bare = PhiEval::compute_with_repeat(0, 2, false, 1, 1, 0, 1, true, true, 0, 0);
        assert!(!p_mw_bare.with_well_ok(1));
        let p_mw_shield = PhiEval::compute_with_repeat(0, 3, false, 1, 2, 0, 1, true, true, 1, 1);
        assert!(p_mw_shield.with_well_ok(2));
        assert!(p_mw_shield.mana_well_forced(2));
    }

    #[test]
    fn wave5_masks_unit_dur_dur21_m4_and_115b_spec() {
        assert_eq!(WAVE5_ONLY_SPELL_MASK.count_ones(), 6);
        assert_eq!(WAVE5_SPELL_MASK.count_ones(), 41);
        assert_eq!(multiset_total(&full_deck_counts(WAVE5_ONLY_SPELL_MASK)), 12);
        assert_eq!(multiset_total(&full_deck_counts(WAVE5_SPELL_MASK)), 114);
        for sp in WAVE5_SPELLS {
            assert!(sp.is_wave5());
        }
        for sp in [
            SpellId::ImpendingDoom,
            SpellId::Taunt,
            SpellId::Sticky,
            SpellId::Absorb,
            SpellId::Undying,
            SpellId::SoulCatcher,
        ] {
            assert!(sp.is_wave5_only());
            assert!(sp.is_duration());
            assert!(sp.is_banner());
        }

        // 8B UnitDur: Shield M2.2 masked write + duplicate friendly banners + enemy doom coexistence.
        let base = UnitDef::new(4, 2, 2, 3, 2, 1, false, false, false, false).to_unit_stats();
        let mut d = UnitDur::EMPTY;
        d.apply_spell(&base, SpellId::Taunt);
        d.apply_spell(&base, SpellId::Taunt); // dup #1 -> def_shift[4..=5] = 1
        d.apply_spell(&base, SpellId::ImpendingDoom);
        assert_eq!(d.banner_count(), 3);
        assert!(d.has_taunt());
        assert_eq!(d.extra_friendly_banner_dups(), 1);
        assert_eq!(d.doom_count(), 1);
        assert_eq!(d.def_shift_val(), 0);
        // Shield must not clobber FRIENDLY_DUP_MASK, and dup bits must not inflate defense or has_shield!
        assert_eq!(d.apply_to(base).defense, base.defense);
        let enc_no_shield = encode_rdur_cell(&base, &d);
        assert_eq!(enc_no_shield[0], 0);
        assert_eq!(enc_no_shield[3] & (1 << 5), 0, "has_shield must be 0");
        d.apply_spell(&base, SpellId::Shield);
        assert_eq!(d.def_shift_val(), 1);
        assert_eq!(d.extra_friendly_banner_dups(), 1);
        assert_eq!(d.apply_to(base).defense, base.defense * 2);
        // V8 8-byte roundtrip.
        assert_eq!(UnitDur::from_bytes(d.to_bytes()), d);
        // clear_friendly strips Shield + Taunt + dup counter, KEEPS doom_cnt!
        d.clear_friendly();
        assert_eq!(d.def_shift_val(), 0);
        assert_eq!(d.extra_friendly_banner_dups(), 0);
        assert!(!d.has_taunt());
        assert_eq!(d.doom_count(), 1);
        assert_eq!(d.banner_count(), 1);
        // clear_enemy strips doom_cnt.
        d.clear_enemy();
        assert!(d.is_empty());

        // `#1621 M5.3` dur21 Byte 2 encoding parity with `_make_dur_b2_lut`:
        // (a) Enemy debuffs + doom (bit 7 == 0): `(atk_red.min(31)) | (doom_cnt << 5)`.
        let mut d_enemy = UnitDur::EMPTY;
        d_enemy.apply_spell(&base, SpellId::Weaken); // atk 2 -> 1 (atk_red = 1)
        d_enemy.apply_spell(&base, SpellId::ImpendingDoom);
        d_enemy.apply_spell(&base, SpellId::ImpendingDoom); // doom_cnt = 2
        let enc_e = encode_rdur_cell(&base, &d_enemy);
        assert_eq!(enc_e[2], 1 | (2 << 5));
        assert_eq!(enc_e[2] & 0x80, 0);
        assert_eq!(enc_e[3] & 0xC0, 0, "doom_cnt must NOT leak into ward_bonus bits");

        // (b) Friendly Wave-5 banners (bit 7 == 1):
        // `taunt | (sticky<<1) | (undying<<2) | (sc_cnt<<3) | (abs_cnt<<5) | 0x80`.
        let mut d_fr = UnitDur::EMPTY;
        d_fr.apply_spell(&base, SpellId::Taunt);
        d_fr.apply_spell(&base, SpellId::Sticky);
        d_fr.apply_spell(&base, SpellId::Undying);
        d_fr.apply_spell(&base, SpellId::SoulCatcher);
        d_fr.apply_spell(&base, SpellId::SoulCatcher); // sc = 2
        d_fr.apply_spell(&base, SpellId::Absorb); // abs = 1
        let enc_f = encode_rdur_cell(&base, &d_fr);
        assert_eq!(enc_f[2], 1 | (1 << 1) | (1 << 2) | (2 << 3) | (1 << 5) | 0x80);

        // M4 is_canonical_noop_cast: 3x ImpendingDoom and 3 friendly banners are NOT pruned!
        let c0 = [];
        let c1 = [DurCast::new(SpellId::ImpendingDoom, 5)];
        let c2 = [
            DurCast::new(SpellId::ImpendingDoom, 5),
            DurCast::new(SpellId::ImpendingDoom, 5),
        ];
        assert!(!is_canonical_noop_cast(&base, UnitDur::EMPTY, &c0, SpellId::ImpendingDoom, 5));
        assert!(!is_canonical_noop_cast(&base, UnitDur::EMPTY, &c1, SpellId::ImpendingDoom, 5));
        assert!(!is_canonical_noop_cast(&base, UnitDur::EMPTY, &c2, SpellId::ImpendingDoom, 5));
        // Duplicate Taunt up to 3 banners is NOT pruned (blocks enemy ImpendingDoom!).
        let t1 = [DurCast::new(SpellId::Taunt, 5)];
        let t2 = [DurCast::new(SpellId::Taunt, 5), DurCast::new(SpellId::Taunt, 5)];
        assert!(!is_canonical_noop_cast(&base, UnitDur::EMPTY, &t1, SpellId::Taunt, 5));
        assert!(!is_canonical_noop_cast(&base, UnitDur::EMPTY, &t2, SpellId::Taunt, 5));

        // 115B SpellTurnSpec roundtrip + is_empty + has_combat_spells.
        let mut s5 = SpellTurnSpec::EMPTY;
        assert!(s5.is_empty());
        assert!(!s5.has_combat_spells());
        s5.combat_dooms = 1;
        s5.combat_doom_ward_mana = 2;
        assert!(!s5.is_empty());
        assert!(s5.has_combat_spells());
        let raw = s5.to_bytes();
        assert_eq!(raw.len(), SPELL_TURN_SPEC_BYTES);
        assert_eq!(SpellTurnSpec::from_bytes(&raw).unwrap(), s5);
        assert_eq!(
            SpellTurnSpec::from_bytes(&raw[..SPELL_TURN_SPEC_BYTES_W5]).unwrap(),
            s5
        );
        // Legacy 45B/59B/101B/113B tiers decode cleanly with combat_dooms == 0.
        let mut s4_only = SpellTurnSpec::EMPTY;
        s4_only.combat_ward_mana = 1;
        let raw_s4 = s4_only.to_bytes();
        assert_eq!(
            SpellTurnSpec::from_bytes(&raw_s4[..SPELL_TURN_SPEC_BYTES_W4]).unwrap(),
            s4_only
        );
    }

    #[test]
    fn wave6_full46_masks_force_backed_and_137b_spec() {
        assert_eq!(CAT2A_SPELL_MASK.count_ones(), 5);
        assert_eq!(WAVE6_SPELL_MASK, FULL_46_SPELL_MASK);
        assert_eq!(WAVE6_SPELL_MASK.count_ones(), 46);
        assert_eq!(WAVE5_SPELL_MASK | CAT2A_SPELL_MASK, FULL_46_SPELL_MASK);
        assert_eq!(WAVE5_SPELL_MASK & CAT2A_SPELL_MASK, 0);
        assert_eq!(multiset_total(&full_deck_counts(CAT2A_SPELL_MASK)), 18);
        assert_eq!(multiset_total(&full_deck_counts(WAVE6_SPELL_MASK)), 132);
        assert_eq!(WILD_CARD_MODE_DAMAGE, 0xFE);
        assert_eq!(WILD_CARD_MODE_UNSUMMON, 0xFD);

        for sp in [
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::ForceBack,
            SpellId::WildCard,
            SpellId::Trap,
        ] {
            assert!(sp.is_cat2a_disp());
            assert!(sp.is_wave6());
            assert!(!sp.is_duration());
        }
        for sp in SpellId::ALL {
            assert!(sp.is_wave6());
        }

        // SpellState::force_backed: rotation, obs hash (skip default 0), determinizer, clear_cell, clear_turn_local.
        let mut sp = SpellState::new(WAVE6_SPELL_MASK, true, 0x6666);
        assert!(sp.cold.check_conservation());
        let obs_def = ObservableSpellView::from_spell_state(&sp, 0);
        let (mut ha0, mut hb0) = (11u64, 23u64);
        obs_def.mix_into_hash(&mut ha0, &mut hb0);

        sp.force_backed = bit(14) | bit(21);
        let obs_fb = ObservableSpellView::from_spell_state(&sp, 0);
        let (mut ha1, mut hb1) = (11u64, 23u64);
        obs_fb.mix_into_hash(&mut ha1, &mut hb1);
        assert_ne!((ha0, hb0), (ha1, hb1));

        let det = determinize_for_mover(&sp, 0, 0x8888);
        assert_eq!(det.force_backed, sp.force_backed);

        let r = sp.rotated();
        assert_eq!(r.force_backed, rot_bb(bit(14) | bit(21)));
        assert_eq!(r.rotated(), sp);

        sp.clear_cell_combat_state(14);
        assert_eq!(sp.force_backed, bit(21));
        sp.clear_turn_local_combat(false);
        assert_eq!(sp.force_backed, 0);

        // 137B SpellTurnSpec: EnemyDisp, cat2a_cards, rotated(), canonicalize(), all 6 tiers!
        let mut s6 = SpellTurnSpec::EMPTY;
        assert!(s6.is_empty());
        assert!(!s6.has_combat_spells());
        assert!(s6.push_disp(EnemyDisp::new(10, 11)));
        assert!(s6.push_disp(EnemyDisp::new(11, 21)));
        s6.cat2a_cards = [1, 1, 0, 0, 1];
        assert!(!s6.is_empty());
        assert!(s6.has_combat_spells());
        assert_eq!(s6.cat2a_cards_total(), 3);
        assert_eq!(s6.disps_slice().len(), 2);
        s6.canonicalize();

        let raw137 = s6.to_bytes();
        assert_eq!(raw137.len(), 137);
        assert_eq!(SpellTurnSpec::from_bytes(&raw137).unwrap(), s6);

        let sr = s6.rotated();
        assert_eq!(sr.disps[0], EnemyDisp::new(rot(10) as u8, rot(11) as u8));
        assert_eq!(sr.disps[1], EnemyDisp::new(rot(11) as u8, rot(21) as u8));
        assert_eq!(sr.rotated(), s6);

        // All 6 append-only tiers decode cleanly: 45B, 59B, 101B, 113B, 115B, 137B!
        let base = SpellTurnSpec::EMPTY.to_bytes();
        for &tier in &[
            SPELL_TURN_SPEC_BYTES_W1,
            SPELL_TURN_SPEC_BYTES_W2,
            SPELL_TURN_SPEC_BYTES_W3,
            SPELL_TURN_SPEC_BYTES_W4,
            SPELL_TURN_SPEC_BYTES_W5,
            SPELL_TURN_SPEC_BYTES,
        ] {
            assert_eq!(
                SpellTurnSpec::from_bytes(&base[..tier]).unwrap(),
                SpellTurnSpec::EMPTY
            );
        }
        assert!(SpellTurnSpec::from_bytes(&base[..100]).is_err());

        // Reject invalid n_disps or out-of-range disp cells.
        let mut bad_n = raw137;
        bad_n[131] = 9;
        assert!(SpellTurnSpec::from_bytes(&bad_n).is_err());
        let mut bad_dst = raw137;
        bad_dst[116] = 250;
        assert!(SpellTurnSpec::from_bytes(&bad_dst).is_err());
    }

    #[test]
    fn spell_mask_for_wave_maps_all_waves_and_rejects_invalid() {
        assert_eq!(MAX_SPELLS_WAVE, 6);
        assert_eq!(try_spell_mask_for_wave(0), Some(0));
        assert_eq!(spell_mask_for_wave(0), 0);

        let expected: [(u8, u64, u32, u16); 6] = [
            (1, WAVE1_SPELL_MASK, 12, 32),
            (2, WAVE2_SPELL_MASK, 19, 54),
            (3, WAVE3_SPELL_MASK, 26, 68),
            (4, WAVE4_SPELL_MASK, 35, 102),
            (5, WAVE5_SPELL_MASK, 41, 114),
            (6, WAVE6_SPELL_MASK, 46, 132),
        ];
        for (wave, mask, n_spells, n_cards) in expected {
            assert_eq!(try_spell_mask_for_wave(wave), Some(mask));
            assert_eq!(spell_mask_for_wave(wave), mask);
            assert_eq!(mask.count_ones(), n_spells);
            assert_eq!(multiset_total(&full_deck_counts(mask)), n_cards);
        }
        assert_eq!(spell_mask_for_wave(6), FULL_46_SPELL_MASK);
        assert_eq!(try_spell_mask_for_wave(7), None);
        assert_eq!(try_spell_mask_for_wave(u8::MAX), None);
    }

    #[test]
    #[should_panic(expected = "unsupported spells wave")]
    fn spell_mask_for_wave_panics_on_invalid_wave() {
        let _ = spell_mask_for_wave(7);
    }

    #[test]
    fn settle_mana_debt_random_decoupled_from_deck_seed_and_offer_draws() {
        let mut sp_base = SpellState::new(FULL_46_SPELL_MASK, true, 0x1234_5678_9ABC_DEF0);
        sp_base.cold_mut().hands[0][SpellId::Shield.index()] = 2;
        sp_base.cold_mut().hands[0][SpellId::Weaken.index()] = 2;
        sp_base.cold_mut().hands[0][SpellId::Drain.index()] = 1;
        sp_base.cold_mut().hands[1][SpellId::Shield.index()] = 2;
        let orig_seed = sp_base.cold.deck_seed;

        let mut sp_no_debt = sp_base.clone();
        sp_no_debt.mana = 0;
        let offer_no_debt = sp_no_debt.cold_mut().draw_offer();
        let seed_after_no_debt = sp_no_debt.cold.deck_seed;

        let mut sp_with_debt = sp_base.clone();
        sp_with_debt.mana = -2;
        let discards = sp_with_debt.settle_mana_debt_random(0);
        assert_eq!(discards.len(), 2);
        assert_eq!(sp_with_debt.mana, 0);
        // A0 invariant: deck_seed must never be mutated by random mana-debt discard.
        assert_eq!(
            sp_with_debt.cold.deck_seed, orig_seed,
            "settle_mana_debt_random must not mutate deck_seed"
        );
        let offer_with_debt = sp_with_debt.cold_mut().draw_offer();
        assert_eq!(
            offer_with_debt, offer_no_debt,
            "leaving mana debt must never shift opponent's Offer-2 draw"
        );
        assert_eq!(sp_with_debt.cold.deck_seed, seed_after_no_debt);

        // Paired world sampler must be 100% invariant to hidden opponent/deck fields.
        let mut sp_hidden_mut = sp_base.clone();
        {
            let c = sp_hidden_mut.cold_mut();
            c.deck_seed ^= 0xDEAD_BEEF_CAFE_BABE;
            c.hands[1] = [0; NUM_SPELLS];
            c.hands[1][SpellId::Firestorm.index()] = 2;
        }
        let w_a = sample_spell_worlds_for_mover(&sp_base, 0, 4, 0xCAFE_1234);
        let w_b = sample_spell_worlds_for_mover(&sp_hidden_mut, 0, 4, 0xCAFE_1234);
        assert_eq!(w_a.len(), 4);
        assert_eq!(w_a, w_b, "paired world sampler must ignore hidden opponent/deck fields");
        assert!(
            w_a.windows(2).any(|pair| pair[0].deck_seed != pair[1].deck_seed),
            "paired worlds must have distinct deck_seeds"
        );
    }

    #[test]
    fn w34_t3_spell_state_clone_and_clone_from_exactness() {
        let mut s_empty = SpellState::new(FULL_46_SPELL_MASK, true, 0x1111);
        s_empty.mana = 3;
        s_empty.terrains = [10, NO_CELL, 22, 33];
        s_empty.blockades = [bit(5), bit(6)];
        s_empty.crit_stacks[7] = 2;
        s_empty.last_attack_target[4] = 9;
        s_empty.force_backed = bit(9);
        s_empty.dmg_hi[9] = 17;

        let mut s_rich = SpellState::new(FULL_46_SPELL_MASK, true, 0x2222);
        s_rich.mana = -2;
        s_rich.inf_mana = true;
        s_rich.mana_drains = [1, 2];
        s_rich.unit_durs[12].ward_bonus = 2;
        s_rich.unit_durs[12].flags = 0x15;
        s_rich.unit_durs[55].banners = 1;
        s_rich.refresh_has_any_dur();
        assert!(s_rich.has_any_dur);
        s_rich.turn_spawn_grant = bit(3) | bit(8);
        assert!(s_rich.push_spawn_grant(12, 1));
        assert!(s_rich.push_spawn_grant(44, 2));
        s_rich.repeat_spell = true;
        s_rich.terrain_necro_just_picked = [true, false];
        s_rich.cold_mut().hands[0][SpellId::Fester.index()] = 2;

        // 1. `clone_boxed` must produce a 100% bit-exact copy and share `Arc` refcount.
        let b_empty = s_empty.clone_boxed();
        assert_eq!(*b_empty, s_empty);
        assert!(Arc::ptr_eq(&b_empty.cold, &s_empty.cold));
        let b_rich = s_rich.clone_boxed();
        assert_eq!(*b_rich, s_rich);
        assert!(Arc::ptr_eq(&b_rich.cold, &s_rich.cold));

        // 2. `clone_from` rich -> empty -> rich -> empty transitions (shared and unique `cold`).
        let mut dst = s_empty.clone();
        dst.clone_from(&s_rich);
        assert_eq!(dst, s_rich);
        assert_eq!(dst.unit_durs, s_rich.unit_durs);
        assert_eq!(dst.spawn_grants, s_rich.spawn_grants);

        // Mutate `dst.cold` uniquely, then `clone_from(&s_empty)` (rich -> empty must clear durs & grants!).
        dst.cold_mut().hands[0][SpellId::Shield.index()] += 1;
        dst.clone_from(&s_empty);
        assert_eq!(dst, s_empty);
        assert!(!dst.has_any_dur);
        assert!(dst.unit_durs.iter().all(|d| d.is_empty()));
        assert_eq!(dst.n_spawn_grants, 0);
        assert_eq!(dst.spawn_grants[0], SpawnGrant::default());
        assert_eq!(dst.spawn_grants[1], SpawnGrant::default());

        // Empty -> empty fast path must preserve exact equality (including raw `unit_durs` edits
        // made without setting `has_any_dur`, preserving 100% lossless semantics).
        let mut dst2 = s_empty.clone();
        let mut s_empty2 = s_empty.clone();
        s_empty2.mana = 7;
        s_empty2.dmg_hi[15] = 4;
        s_empty2.unit_durs[33].ward_bonus = 1;
        dst2.clone_from(&s_empty2);
        assert_eq!(dst2, s_empty2);
        assert_eq!(dst2.unit_durs[33].ward_bonus, 1);
        assert!(Arc::ptr_eq(&dst2.cold, &s_empty2.cold));

        // Microbenchmark: `clone_boxed` & `clone_from` vs naive `Box::new((*sp).clone())`.
        const N: usize = 50_000;
        let t0 = Instant::now();
        for _ in 0..N {
            let b = Box::new(black_box(&s_empty).clone());
            black_box(b);
        }
        let naive_ns = t0.elapsed().as_nanos();
        let t1 = Instant::now();
        for _ in 0..N {
            let b = black_box(&s_empty).clone_boxed();
            black_box(b);
        }
        let boxed_ns = t1.elapsed().as_nanos();
        let mut scratch = s_empty.clone();
        let t2 = Instant::now();
        for _ in 0..N {
            scratch.clone_from(black_box(&s_empty));
            black_box(&scratch);
        }
        let cf_ns = t2.elapsed().as_nanos();
        eprintln!(
            "[w34_t3_spell_state_clone_bench] N={N}: Box::new(clone)={:.2}ns/op | clone_boxed={:.2}ns/op ({:.2}x) | clone_from={:.2}ns/op ({:.2}x)",
            naive_ns as f64 / N as f64,
            boxed_ns as f64 / N as f64,
            naive_ns as f64 / boxed_ns.max(1) as f64,
            cf_ns as f64 / N as f64,
            naive_ns as f64 / cf_ns.max(1) as f64,
        );
    }
}

#[cfg(test)]
mod generaling_offer_pool_tests {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    use super::{
        compat_offer_pick_idx, determinize_for_mover, full_deck_counts, init_offer_alive,
        multiset_total, offer_slot_bit, DeckMode, OfferPool, PerTeamSide1Deck, SmallVec4, SpellId,
        SpellState, SpellTurnSpec, FULL_46_SPELL_MASK, MAX_OFFER, NUM_SPELLS, OFFER_MASK_NONE,
    };

    fn hash64<T: Hash>(v: &T) -> u64 {
        let mut h = DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    }

    #[test]
    fn offer_pool_len_2_to_24_and_duplicate_canon_invariants() {
        // 1. Every pool length `2..=MAX_OFFER` with distinct cards has exact full canon_mask.
        for len in 2..=MAX_OFFER {
            let cards: Vec<SpellId> = (0..len)
                .map(|i| SpellId::from_u8(i as u8).unwrap())
                .collect();
            let pool = OfferPool::from_slice(&cards);
            assert_eq!(pool.len(), len);
            assert!(!pool.is_empty());
            assert_eq!(pool.as_slice(), cards.as_slice());
            let expected_mask = (1u32 << len) - 1;
            assert_eq!(pool.full_mask(), expected_mask);
            assert_eq!(pool.canon_mask(), expected_mask);
            assert_eq!(init_offer_alive(Some(pool)), expected_mask);
            assert!(pool.has_distinct());
            assert!(!pool.all_same());
            for i in 0..len {
                assert_eq!(pool.get(i), Some(cards[i]));
                assert_eq!(pool.canon_idx(i as u8), i as u8);
                assert!(pool.contains(cards[i]));
                assert_eq!(
                    pool.first_alive_slot_for(cards[i], expected_mask),
                    Some(i as u8)
                );
                assert_eq!(
                    compat_offer_pick_idx(Some(pool), offer_slot_bit(i as u8)),
                    Some(i as u8)
                );
            }
            assert_eq!(pool.get(len), None);
        }

        // 2. Duplicate-card offer rows collapse duplicate slots to their first occurrence.
        let dup_cards = [
            SpellId::Fester,
            SpellId::Shield,
            SpellId::Fester,
            SpellId::ManaWell,
            SpellId::Shield,
            SpellId::Fester,
            SpellId::Repeat,
            SpellId::ManaWell,
        ];
        let dup = OfferPool::from_slice(&dup_cards);
        assert_eq!(dup.len(), 8);
        assert!(dup.has_distinct());
        assert!(!dup.all_same());
        // Distinct first occurrences are slots 0 (Fester), 1 (Shield), 3 (ManaWell), 6 (Repeat).
        let expected_canon = (1u32 << 0) | (1u32 << 1) | (1u32 << 3) | (1u32 << 6);
        assert_eq!(dup.canon_mask(), expected_canon);
        assert_eq!(init_offer_alive(Some(dup)), expected_canon);
        assert_eq!(dup.canon_idx(0), 0);
        assert_eq!(dup.canon_idx(2), 0);
        assert_eq!(dup.canon_idx(5), 0);
        assert_eq!(dup.canon_idx(1), 1);
        assert_eq!(dup.canon_idx(4), 1);
        assert_eq!(dup.canon_idx(3), 3);
        assert_eq!(dup.canon_idx(7), 3);
        assert_eq!(dup.canon_idx(6), 6);
        // `first_alive_slot_for` respects `alive_mask`.
        assert_eq!(
            dup.first_alive_slot_for(SpellId::Fester, expected_canon),
            Some(0)
        );
        assert_eq!(
            dup.first_alive_slot_for(SpellId::Fester, (1u32 << 2) | (1u32 << 5)),
            Some(2)
        );
        assert_eq!(
            dup.first_alive_slot_for(SpellId::ManaWell, expected_canon & !(1u32 << 3)),
            None
        );

        // 3. All-identical offer row of length 10 collapses to singleton slot 0.
        let same10 = OfferPool::from_slice(&[SpellId::Shield; 10]);
        assert!(same10.all_same());
        assert!(!same10.has_distinct());
        assert_eq!(same10.canon_mask(), 1u32);
        for i in 0..10u8 {
            assert_eq!(same10.canon_idx(i), 0);
        }

        // 4. Equality & Hash depend strictly on `as_slice()` (unused tail bytes ignored).
        let mut p1 = OfferPool::from_pair(SpellId::Shield, SpellId::Drain);
        let mut p2 = OfferPool::from_pair(SpellId::Shield, SpellId::Drain);
        p1.cards[2] = SpellId::Fester;
        p2.cards[2] = SpellId::Portal;
        assert_eq!(p1, p2);
        assert_eq!(hash64(&p1), hash64(&p2));

        // 5. `push` stops cleanly at `MAX_OFFER`, and `init_offer_alive(None)` is 0.
        let mut full = OfferPool::EMPTY;
        for i in 0..MAX_OFFER {
            assert!(full.push(SpellId::from_u8((i % NUM_SPELLS) as u8).unwrap()));
        }
        assert!(!full.push(SpellId::Fester));
        assert_eq!(full.len(), MAX_OFFER);
        assert_eq!(init_offer_alive(None), OFFER_MASK_NONE);

        // 6. Exercise `SmallVec4` inline (0..=4) and heap (> 4) paths including `iter()`.
        let mut sv: SmallVec4<u32> = SmallVec4::new();
        assert!(sv.is_empty());
        for k in 1..=6u32 {
            sv.push(k * 10);
            assert_eq!(sv.len(), k as usize);
        }
        let collected: Vec<u32> = sv.iter().copied().collect();
        assert_eq!(collected, vec![10, 20, 30, 40, 50, 60]);
    }

    #[test]
    fn deck_mode_per_team_vs_shared_determinizer_and_conservation() {
        // 1. SharedDeck (default): `draw_offer_n(k)` for k in [2, 6, 12, 24] preserves conservation
        //    and `determinize_for_mover` is invariant to hidden opponent state.
        for offer_n in [2usize, 6, 12, 24] {
            let mut st = SpellState::new(FULL_46_SPELL_MASK, false, 0x51A0_0000 + offer_n as u64);
            {
                let cold = st.cold_mut();
                assert_eq!(cold.deck_mode, DeckMode::SharedDeck);
                let drawn = cold.draw_offer_n(offer_n);
                cold.offered = drawn;
                assert_eq!(cold.offered.map(|p| p.len()), Some(offer_n));
                assert!(
                    cold.check_conservation(),
                    "SharedDeck conservation violated for offer_n={offer_n}"
                );
            }
            let det = determinize_for_mover(&st, 0, 0x7777_0001 + offer_n as u64);
            assert!(det.cold.check_conservation());
            assert_eq!(det.cold.hands[0], st.cold.hands[0]);
            assert_eq!(det.cold.offered, st.cold.offered);
            assert_eq!(
                multiset_total(&det.cold.hands[1]),
                multiset_total(&st.cold.hands[1])
            );
        }

        // 2. PerTeamDeck: opponent's determinized hand is drawn from an independent team deck
        //    (unaffected by mover's hand/offer/passed) and invariant to opponent's hidden hand.
        let mut pt = SpellState::new(FULL_46_SPELL_MASK, false, 0x9E27_0001);
        {
            let c = pt.cold_mut();
            c.deck_mode = DeckMode::PerTeamDeck;
            // Put ALL 3 copies of Shield into mover 0's hand + offer.
            c.hands[0] = [0; NUM_SPELLS];
            c.hands[0][SpellId::Shield.index()] = 2;
            c.offered = Some(OfferPool::from_slice(&[
                SpellId::Shield,
                SpellId::Fester,
                SpellId::Shield,
                SpellId::Drain,
                SpellId::ManaWell,
                SpellId::Portal,
            ]));
            c.hands[1] = [0; NUM_SPELLS];
            c.hands[1][SpellId::Weaken.index()] = 2;
            c.hands[1][SpellId::Nerf.index()] = 2;
            c.hands[1][SpellId::FreezeRay.index()] = 1;
        }

        let mut pt_alt = pt.clone();
        {
            let c2 = pt_alt.cold_mut();
            c2.deck_seed ^= 0xDEAD_BEEF_CAFE_BABE;
            c2.hands[1] = [0; NUM_SPELLS];
            c2.hands[1][SpellId::Portal.index()] = 2;
            c2.hands[1][SpellId::Spawn.index()] = 2;
            c2.hands[1][SpellId::Retreat.index()] = 1;
        }

        let mut opp_ever_drew_shield = false;
        for seed in 0..64u64 {
            let d1 = determinize_for_mover(&pt, 0, 0xBEEF_0000 + seed);
            let d2 = determinize_for_mover(&pt_alt, 0, 0xBEEF_0000 + seed);
            assert_eq!(
                d1, d2,
                "PerTeamDeck determinize_for_mover must ignore hidden opp hand & deck_seed"
            );
            assert_eq!(d1.cold.deck_mode, DeckMode::PerTeamDeck);
            assert_eq!(d1.cold.hands[0], pt.cold.hands[0]);
            assert_eq!(d1.cold.offered, pt.cold.offered);
            assert_eq!(multiset_total(&d1.cold.hands[1]), 5);
            if d1.cold.hands[1][SpellId::Shield.index()] > 0 {
                opp_ever_drew_shield = true;
            }
        }
        assert!(
            opp_ever_drew_shield,
            "PerTeamDeck opponent deck must be independent of mover's Shield cards"
        );
    }

    #[test]
    fn spell_turn_spec_wide_pick_offer_roundtrip() {
        for pick in 0..=(MAX_OFFER as u8) {
            let mut sp = SpellTurnSpec::EMPTY;
            sp.pick_offer = pick;
            sp.canonicalize();
            assert_eq!(sp.pick_offer, pick);
            let bytes = sp.to_bytes();
            let dec = SpellTurnSpec::from_bytes(&bytes).expect("valid pick_offer roundtrip");
            assert_eq!(dec.pick_offer, pick);
            assert_eq!(dec, sp);
        }
        // Out-of-range pick_offer (`MAX_OFFER + 1`) at its exact wire byte must be rejected.
        let b0 = SpellTurnSpec::EMPTY.to_bytes();
        let mut sp1 = SpellTurnSpec::EMPTY;
        sp1.pick_offer = 1;
        let b1 = sp1.to_bytes();
        let pick_byte = (0..b0.len())
            .find(|&i| b0[i] != b1[i])
            .expect("pick_offer wire byte");
        let mut bad = b0;
        bad[pick_byte] = (MAX_OFFER as u8) + 1;
        assert!(SpellTurnSpec::from_bytes(&bad).is_err());
    }

    #[test]
    fn per_team_deck_mover0_and_mover1_conservation_rotation_and_isolated_reshuffle() {
        let full = full_deck_counts(FULL_46_SPELL_MASK);
        let mut pt = SpellState::empty_hands(FULL_46_SPELL_MASK, true, 0x9E27_1111);
        {
            let c = pt.cold_mut();
            c.deck_mode = DeckMode::PerTeamDeck;
            // Side 0 holds 3 Shields + 1 Drain in hand and [Fester, Portal] offered; passed 1 ManaWell.
            c.hands[0][SpellId::Shield.index()] = 3;
            c.hands[0][SpellId::Drain.index()] = 1;
            c.passed[0][SpellId::ManaWell.index()] = 1;
            c.pub_passed_cnt[0] = 1;
            c.pub_spent[SpellId::Weaken.index()] = 1;
            c.offered = Some(OfferPool::from_pair(SpellId::Fester, SpellId::Portal));
            // Deduct side 0's cards from deck_counts.
            c.deck_counts[SpellId::Shield.index()] -= 3;
            c.deck_counts[SpellId::Drain.index()] -= 1;
            c.deck_counts[SpellId::ManaWell.index()] -= 1;
            c.deck_counts[SpellId::Weaken.index()] -= 1;
            c.deck_counts[SpellId::Fester.index()] -= 1;
            c.deck_counts[SpellId::Portal.index()] -= 1;

            // Side 1 holds ALL 2 Drains + 2 Festers, passed 1 Shield, pub_spent 1 Nerf.
            c.hands[1][SpellId::Drain.index()] = full[SpellId::Drain.index()];
            c.hands[1][SpellId::Fester.index()] = 2;
            c.passed[1][SpellId::Shield.index()] = 1;
            c.pub_passed_cnt[1] = 1;
            let s1 = c.ensure_per_team_side1();
            s1.deck_counts[SpellId::Nerf.index()] -= 1;
            s1.pub_spent[SpellId::Nerf.index()] = 1;
            assert!(c.check_conservation());
        }

        // 1. Rotation is an exact involution and swaps per-team decks & pub_spent!
        let rot1 = pt.rotated();
        assert_eq!(rot1.cold.deck_counts, pt.cold.per_team_side1.as_ref().unwrap().deck_counts);
        assert_eq!(rot1.cold.pub_spent, pt.cold.per_team_side1.as_ref().unwrap().pub_spent);
        assert_eq!(rot1.cold.per_team_side1.as_ref().unwrap().deck_counts, pt.cold.deck_counts);
        assert_eq!(rot1.cold.per_team_side1.as_ref().unwrap().pub_spent, pt.cold.pub_spent);
        assert!(rot1.cold.check_conservation());
        assert_eq!(rot1.rotated(), pt);

        // 2. Determinizing for BOTH mover == 0 AND mover == 1 satisfies exact conservation!
        for seed in 0..16u64 {
            let d0 = determinize_for_mover(&pt, 0, 0xAA00 + seed);
            assert!(
                d0.cold.check_conservation(),
                "PerTeamDeck determinize(mover=0) must satisfy exact conservation"
            );
            assert!(d0.cold.per_team_side1.is_some());
            // Simulate Ply-1 offer pick (`slot 0 -> hands[0]`, `slot 1 -> passed[0]`) before
            // rotating to Ply-2, so `d0_rot_cold` is a real pre-offer Ply-2 state!
            let mut d0_pre_ply2 = (*d0.cold).clone();
            if let Some(pool) = d0_pre_ply2.offered.take() {
                d0_pre_ply2.hands[0][pool.cards[0].index()] += 1;
                for &p in &pool.as_slice()[1..] {
                    d0_pre_ply2.passed[0][p.index()] += 1;
                    d0_pre_ply2.pub_passed_cnt[0] += 1;
                }
            }
            assert!(d0_pre_ply2.check_conservation());
            // Side 1's rotated pre_offer draw_offer draws strictly from side 1's unseen_opp deck!
            let mut d0_rot_cold = d0_pre_ply2.rotated();
            let opp_offer = d0_rot_cold.draw_offer();
            d0_rot_cold.offered = opp_offer;
            assert!(
                d0_rot_cold.check_conservation(),
                "rotated PerTeamDeck Ply-2 draw_offer must conserve both teams"
            );
            // Copy counts for opp (now side 0 after rotation) must NEVER exceed D_full!
            let mut opp_total = [0u16; NUM_SPELLS];
            for i in 0..NUM_SPELLS {
                opp_total[i] = u16::from(d0_rot_cold.deck_counts[i])
                    + u16::from(d0_rot_cold.hands[0][i])
                    + u16::from(d0_rot_cold.pub_spent[i])
                    + u16::from(d0_rot_cold.passed[0][i]);
            }
            if let Some(pool) = d0_rot_cold.offered {
                for &card in pool.as_slice() {
                    opp_total[card.index()] += 1;
                }
            }
            for i in 0..NUM_SPELLS {
                assert_eq!(opp_total[i], u16::from(full[i]));
            }
        }

        // mover == 1 (rotated state where side 1 is the active mover with offered cards!):
        let pt_m1 = pt.rotated();
        for seed in 0..16u64 {
            let d1 = determinize_for_mover(&pt_m1, 1, 0xBB00 + seed);
            assert!(
                d1.cold.check_conservation(),
                "PerTeamDeck determinize(mover=1) must satisfy exact conservation"
            );
            assert!(d1.cold.per_team_side1.is_some());
            assert_eq!(d1.cold.hands[1], pt_m1.cold.hands[1]);
            assert_eq!(d1.cold.passed[1], pt_m1.cold.passed[1]);
            assert_eq!(d1.cold.offered, pt_m1.cold.offered);
        }

        // 3. Isolated reshuffle: emptying side 0's deck reshuffles ONLY side 0's spent+passed,
        //    leaving side 1's passed[1] & per_team_side1.pub_spent completely untouched!
        let mut r_st = SpellState::empty_hands(FULL_46_SPELL_MASK, true, 0x9E27_2222);
        {
            let c = r_st.cold_mut();
            c.deck_mode = DeckMode::PerTeamDeck;
            c.deck_counts = [0; NUM_SPELLS];
            c.pub_spent[SpellId::Fester.index()] = 2;
            c.passed[0][SpellId::ManaWell.index()] = 1;
            c.pub_passed_cnt[0] = 1;
            c.passed[1][SpellId::Shield.index()] = 3;
            c.pub_passed_cnt[1] = 3;
            c.per_team_side1 = Some(Box::new(PerTeamSide1Deck {
                deck_counts: [0; NUM_SPELLS],
                pub_spent: {
                    let mut arr = [0; NUM_SPELLS];
                    arr[SpellId::Drain.index()] = 2;
                    arr
                },
            }));
            c.reshuffle_side(0);
            assert_eq!(c.deck_counts[SpellId::Fester.index()], 2);
            assert_eq!(c.deck_counts[SpellId::ManaWell.index()], 1);
            assert_eq!(c.deck_counts[SpellId::Shield.index()], 0);
            assert_eq!(c.deck_counts[SpellId::Drain.index()], 0);
            assert_eq!(c.passed[1][SpellId::Shield.index()], 3);
            assert_eq!(c.pub_passed_cnt[1], 3);
            assert_eq!(c.per_team_side1.as_ref().unwrap().pub_spent[SpellId::Drain.index()], 2);
        }
    }
}
