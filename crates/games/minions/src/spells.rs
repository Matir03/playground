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
use std::mem::{align_of, size_of};
use std::sync::Arc;

use anyhow::{bail, Result};

use crate::bitboard::{bit, Bb};
use crate::map::{rot, rot_bb, NO_CELL, NUM_CELLS};
use crate::units::{Attack, UnitStats};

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

/// Active spell bitmask covering all 46 taxonomy spells (`132` cards total).
pub const FULL_46_SPELL_MASK: u64 = (1u64 << NUM_SPELLS) - 1;

/// Maximum duration casts tracked in one [`SpellTurnSpec`].
pub const MAX_DUR_CASTS: usize = 16;

/// Maximum voluntary non-cantrip discards tracked in one [`SpellTurnSpec`].
pub const MAX_VOLUNTARY_DISCARDS: usize = 8;

/// Maximum concurrent turn-local single-use spawn grants (`LesserSpawn` / `Farspawn`).
pub const MAX_SPAWN_GRANTS: usize = 16;

/// Legacy Wave-1 fixed byte width of [`SpellTurnSpec`] (`45B`, `repr(C)`, align 1).
pub const SPELL_TURN_SPEC_BYTES_W1: usize = MAX_DUR_CASTS * 2 + 1 + 1 + MAX_VOLUNTARY_DISCARDS + 3;

/// Fixed Wave-2 byte width of [`SpellTurnSpec`] (`59B`, `repr(C)`, align 1):
/// 45B Wave-1 prefix + `pcb_mode` (1B) + `pcb_cards` (7B) + `pcb_money_spent` (2B) + `pcb_exiled_mask` (4B).
pub const SPELL_TURN_SPEC_BYTES: usize = SPELL_TURN_SPEC_BYTES_W1 + 1 + 7 + 2 + 4;

/// Number of channels in `rspell` / `nspell` (`[my_hand, pub_spent, my_passed, offer_mask]`).
pub const RSPELL_CHANNELS: usize = 4;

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
            _ => 11 + (self as u8),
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

/// Bitmask of all friendly-caster duration flags (cleared on unit owner's turn start).
pub const DUR_FRIENDLY_FLAGS: u8 = DUR_PERSISTENT;
/// Bitmask of all enemy-caster duration flags (cleared on opponent's turn start).
pub const DUR_ENEMY_FLAGS: u8 =
    DUR_LUMBERING | DUR_SHACKLE | DUR_WING_CLIP | DUR_ATK_MOD | DUR_FROZEN_SYM;

/// Compact 8-byte per-cell active EOT duration record.
///
/// Friendly buffs (`def_shift`, `ward_bonus`, `def_add`, `DUR_PERSISTENT`) and
/// enemy debuffs (`atk_val`, `DUR_LUMBERING | DUR_SHACKLE | DUR_WING_CLIP | DUR_ATK_MOD | DUR_FROZEN_SYM`)
/// are strictly disjoint, matching `game.py:9595-9599` expiration without heap allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct UnitDur {
    /// Friendly `Shield` stacks (`0..=15`); `eff_def = (base_def << def_shift) + def_add`.
    pub def_shift: u8,
    /// Friendly bonus Ward (`+1` per `Shield`).
    pub ward_bonus: u8,
    /// Friendly additive defense (`Protection`: `+= 3`; `Shield`: `<<= 1`).
    pub def_add: u16,
    /// Enemy unclamped running numeric attack when `DUR_ATK_MOD` is set.
    pub atk_val: i16,
    /// Duration flag bitmask (`b0` friendly, `b1..b5` enemy).
    pub flags: u8,
    /// Reserved for Wave 5 banners.
    pub _pad: u8,
}

const _: () = assert!(size_of::<UnitDur>() == 8);

impl UnitDur {
    pub const EMPTY: UnitDur = UnitDur {
        def_shift: 0,
        ward_bonus: 0,
        def_add: 0,
        atk_val: 0,
        flags: 0,
        _pad: 0,
    };

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.def_shift == 0
            && self.ward_bonus == 0
            && self.def_add == 0
            && self.atk_val == 0
            && self.flags == 0
            && self._pad == 0
    }

    /// Number of persistent spell banners stored inside this `UnitDur` (`0` in Wave 2;
    /// extended in Wave 5 for Cat 4c banners).
    #[inline]
    pub const fn banner_count(self) -> u8 {
        0
    }

    /// Expire friendly-caster durations (called at start of the unit owner's turn).
    #[inline]
    pub fn clear_friendly(&mut self) {
        self.def_shift = 0;
        self.ward_bonus = 0;
        self.def_add = 0;
        self.flags &= !DUR_FRIENDLY_FLAGS;
    }

    /// Expire enemy-caster durations (called at start of the opponent's turn).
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
            self._pad,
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
            _pad: b[7],
        }
    }

    /// Apply one Cat 4a duration spell in exact `minions-python/minions/rules/units.py:1346-1389`
    /// operational order.
    pub fn apply_spell(&mut self, base: &UnitStats, spell: SpellId) {
        match spell {
            SpellId::Shield => {
                self.def_shift = self.def_shift.saturating_add(1).min(15);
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
            .checked_shl(u32::from(self.def_shift))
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
    /// - Friendly: `Protection* -> Shield* -> Persistent` (maximizes defense `(d + 3p) * 2^s`)
    /// - Enemy: `Nerf* -> RayOfEnfeeblement* -> Weaken* -> FreezeRay* -> Lumbering -> Shackle -> WingClip`
    ///   (minimizes attack; handles `nerf` on 0-atk numeric units -> `1` and `freeze_ray` zeroing `*`/`**`/`***`).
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
                _ => {}
            }
        }

        let mut out = existing;
        // Friendly canonical order: Protection* -> Shield* -> Persistent.
        for _ in 0..n_prot {
            out.apply_spell(base, SpellId::Protection);
        }
        for _ in 0..n_shield {
            out.apply_spell(base, SpellId::Shield);
        }
        if has_pers {
            out.apply_spell(base, SpellId::Persistent);
        }

        // Enemy canonical order: Nerf* -> Ray* -> Weaken* -> FreezeRay* -> keywords.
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
        out
    }
}

/// Non-overflowing 4-byte neural encoding of a cell's active duration (`W6`),
/// bit-exact with `python/minions_lattice_learner.py` & `python/test_spells_wave1_diff.py`:
/// - `[0]`: `def_shift` (`0..=15`)
/// - `[1]`: `def_add.min(255) as u8`
/// - `[2]`: `atk_red.min(255) as u8` (numeric attack reduction; `0` for symbolic attacks)
/// - `[3]`: `ward_and_dur_flags`:
///   - bit 0: `persistent`
///   - bit 1: `lumbering`
///   - bit 2: `shackle`
///   - bit 3: `wing_clip`
///   - bit 4: `zero_atk` (effective attack is `Attack::Damage(0)`)
///   - bit 5: `has_shield` (`dur.def_shift > 0`)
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
    let mut flags = (dur.flags & (DUR_PERSISTENT | DUR_LUMBERING | DUR_SHACKLE | DUR_WING_CLIP))
        | ((dur.ward_bonus.min(3)) << 6);
    if matches!(eff.attack, Attack::Damage(0)) {
        flags |= 1 << 4;
    }
    if dur.def_shift > 0 {
        flags |= 1 << 5;
    }
    [dur.def_shift, dur.def_add.min(255) as u8, atk_red, flags]
}

// ── Split Hot / Cold SpellState (`Opus N14`) ─────────────────────────────────

/// Cold spell state held behind `Arc<SpellColdState>` for copy-on-write sharing
/// across `MinionsState::clone()` during `Fates`/`Moves`/`Spawns` search (`Opus N14`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpellColdState {
    /// Active wave bitmask (`WAVE1_SPELL_MASK` in Wave 1, `FULL_46_SPELL_MASK` when full).
    pub active_mask: u64,
    /// `true`: shared 1-of-2 offer deck; `false`: 1-card direct draw (for `spell-diff` parity).
    pub offer_mode: bool,
    /// SplitMix64 RNG state for weighted-multiset deck draws and EOT random debt settlement.
    pub deck_seed: u64,
    /// Remaining unseen deck multiset.
    pub deck_counts: [u8; NUM_SPELLS],
    /// Private hands per side (`[side 0, side 1]`).
    pub hands: [[u8; NUM_SPELLS]; 2],
    /// Publicly cast or discarded spells since last reshuffle.
    pub pub_spent: [u8; NUM_SPELLS],
    /// Private cards each side passed in 1-of-2 offers since last reshuffle.
    pub passed: [[u8; NUM_SPELLS]; 2],
    /// Public count of cards each side passed since last reshuffle.
    pub pub_passed_cnt: [u8; 2],
    /// Active mover's current 1-of-2 offer (`None` in direct-draw mode or after `PickSpell`).
    pub offered: Option<(SpellId, SpellId)>,
}

impl SpellColdState {
    /// Reshuffle `pub_spent + passed[0] + passed[1]` back into `deck_counts`
    /// while leaving `hands[0]`, `hands[1]`, and any in-flight `offered` card untouched.
    pub fn reshuffle(&mut self) {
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
    }

    /// Draw a single card from `deck_counts`, reshuffling first if `deck_counts` is empty.
    pub fn draw_one(&mut self) -> Option<SpellId> {
        if multiset_total(&self.deck_counts) == 0 {
            self.reshuffle();
        }
        draw_weighted_from_counts(&mut self.deck_counts, &mut self.deck_seed)
    }

    /// Draw a 1-of-2 offer (`a` then `b`, reshuffling between draws if `deck_counts` just
    /// emptied, while keeping `a` out of the reshuffle so copy counts never exceed `D_full`).
    /// If only 0 or 1 cards remain outside hands, returns `None` (returning any single card `a`
    /// back into `deck_counts` to conserve `D_full`).
    pub fn draw_offer(&mut self) -> Option<(SpellId, SpellId)> {
        let a = self.draw_one()?;
        let Some(b) = self.draw_one() else {
            self.deck_counts[a.index()] = self.deck_counts[a.index()].saturating_add(1);
            return None;
        };
        Some((a, b))
    }

    /// Total cards held in `side`'s hand.
    #[inline]
    pub fn hand_size(&self, side: u8) -> u16 {
        multiset_total(&self.hands[side as usize])
    }

    /// Verify exact deck conservation law:
    /// `deck_counts + hands[0] + hands[1] + offered + pub_spent + passed[0] + passed[1] == D_full(active_mask)`.
    pub fn check_conservation(&self) -> bool {
        let full = full_deck_counts(self.active_mask);
        let mut sum = [0u16; NUM_SPELLS];
        for i in 0..NUM_SPELLS {
            sum[i] = u16::from(self.deck_counts[i])
                + u16::from(self.hands[0][i])
                + u16::from(self.hands[1][i])
                + u16::from(self.pub_spent[i])
                + u16::from(self.passed[0][i])
                + u16::from(self.passed[1][i]);
        }
        if let Some((a, b)) = self.offered {
            sum[a.index()] += 1;
            sum[b.index()] += 1;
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
#[derive(Clone, Debug, Eq)]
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
    /// Copy-on-write cold deck/hand state (`Arc::make_mut` on mutation).
    pub cold: Arc<SpellColdState>,
}

impl PartialEq for SpellState {
    fn eq(&self, other: &Self) -> bool {
        let n = (self.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        let m = (other.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        self.unit_durs == other.unit_durs
            && self.dmg_hi == other.dmg_hi
            && self.mana == other.mana
            && self.inf_mana == other.inf_mana
            && self.mana_drains == other.mana_drains
            && self.has_any_dur == other.has_any_dur
            && self.turn_spawn_grant == other.turn_spawn_grant
            && self.n_spawn_grants == other.n_spawn_grants
            && self.next_grant_order == other.next_grant_order
            && self.spawn_grants[..n] == other.spawn_grants[..m]
            && self.cold == other.cold
    }
}

impl SpellState {
    /// Construct an initial Turn-0 `SpellState` (`W5` start tempo):
    /// - Initializes `deck_counts = full_deck_counts(active_mask)`
    /// - Deals 1 initial card into `hands[0]` (Yellow)
    /// - If `offer_mode == true`, also draws Yellow's Turn-0 1-of-2 `offered` pair.
    ///   (Blue's 1 initial card is dealt at the start of Turn 1 in `start_turn`.)
    pub fn new(active_mask: u64, offer_mode: bool, seed: u64) -> Self {
        let mut cold = SpellColdState {
            active_mask,
            offer_mode,
            deck_seed: seed,
            deck_counts: full_deck_counts(active_mask),
            hands: [[0; NUM_SPELLS]; 2],
            pub_spent: [0; NUM_SPELLS],
            passed: [[0; NUM_SPELLS]; 2],
            pub_passed_cnt: [0, 0],
            offered: None,
        };
        if let Some(c0) = cold.draw_one() {
            cold.hands[0][c0.index()] += 1;
        }
        if offer_mode {
            cold.offered = cold.draw_offer();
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
            cold: Arc::new(cold),
        }
    }

    /// Construct an empty-hand `SpellState` (useful for deterministic unit tests and `spell-diff`
    /// replay injection where hands/draws are populated explicitly).
    pub fn empty_hands(active_mask: u64, offer_mode: bool, seed: u64) -> Self {
        let cold = SpellColdState {
            active_mask,
            offer_mode,
            deck_seed: seed,
            deck_counts: full_deck_counts(active_mask),
            hands: [[0; NUM_SPELLS]; 2],
            pub_spent: [0; NUM_SPELLS],
            passed: [[0; NUM_SPELLS]; 2],
            pub_passed_cnt: [0, 0],
            offered: None,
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
            cold: Arc::new(cold),
        }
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

    /// Rotate board-indexed arrays (`unit_durs`, `dmg_hi`, `turn_spawn_grant`, `spawn_grants`)
    /// by 180 degrees via `rot(i)` / `rot_bb` and swap per-side arrays (`hands`, `passed`,
    /// `pub_passed_cnt`, `mana_drains`).
    pub fn rotated(&self) -> Self {
        let mut unit_durs = [UnitDur::EMPTY; NUM_CELLS];
        let mut dmg_hi = [0u16; NUM_CELLS];
        for i in 0..NUM_CELLS {
            let j = rot(i);
            unit_durs[j] = self.unit_durs[i];
            dmg_hi[j] = self.dmg_hi[i];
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
        let mut cold = (*self.cold).clone();
        cold.hands.swap(0, 1);
        cold.passed.swap(0, 1);
        cold.pub_passed_cnt.swap(0, 1);
        let mut mana_drains = self.mana_drains;
        mana_drains.swap(0, 1);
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
            cold: Arc::new(cold),
        }
    }

    /// Settle residual negative `self.mana` for `side` by uniform random discard over the
    /// entire `hands[side]` (cantrips included, matching `game.py:9870-9899`).
    /// If `hands[side]` becomes empty while `mana < 0`, clamps `mana` to `0` (`W5`).
    /// Returns the list of discarded spells (in discard order).
    pub fn settle_mana_debt_random(&mut self, side: u8) -> Vec<SpellId> {
        let mut discarded = Vec::new();
        if self.mana >= 0 {
            return discarded;
        }
        let s = side as usize;
        let cold = Arc::make_mut(&mut self.cold);
        while self.mana < 0 {
            let Some(sp) = draw_weighted_from_counts(&mut cold.hands[s], &mut cold.deck_seed)
            else {
                self.mana = 0;
                break;
            };
            cold.pub_spent[sp.index()] = cold.pub_spent[sp.index()].saturating_add(1);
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
            cold.pub_spent[sp.index()] = cold.pub_spent[sp.index()].saturating_add(1);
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

    /// Auto-collapse an identical 1-of-2 offer `Some((a, a))` for `side`:
    /// increments `hands[side][a]`, `passed[side][a]`, and `pub_passed_cnt[side]`, clearing `offered`.
    pub fn auto_collapse_identical_offer(&mut self, side: u8) -> bool {
        let Some((a, b)) = self.cold.offered else {
            return false;
        };
        if a != b {
            return false;
        }
        let s = side as usize;
        let cold = Arc::make_mut(&mut self.cold);
        cold.hands[s][a.index()] = cold.hands[s][a.index()].saturating_add(1);
        cold.passed[s][a.index()] = cold.passed[s][a.index()].saturating_add(1);
        cold.pub_passed_cnt[s] = cold.pub_passed_cnt[s].saturating_add(1);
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
    pub my_hand: [u8; NUM_SPELLS],
    pub pub_spent: [u8; NUM_SPELLS],
    pub my_passed: [u8; NUM_SPELLS],
    pub pub_passed_cnt: [u8; 2], // [me, opp]
    pub opp_hand_size: u16,
    pub offered: Option<(SpellId, SpellId)>,
    pub mana: i8,
    pub inf_mana: bool,
    pub mana_drains: [u8; 2], // [me, opp]
    pub unit_durs: [UnitDur; NUM_CELLS],
    pub turn_spawn_grant: Bb,
    pub spawn_grants: [SpawnGrant; MAX_SPAWN_GRANTS],
    pub n_spawn_grants: u8,
}

impl PartialEq for ObservableSpellView {
    fn eq(&self, other: &Self) -> bool {
        let n = (self.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        let m = (other.n_spawn_grants as usize).min(MAX_SPAWN_GRANTS);
        self.active_mask == other.active_mask
            && self.offer_mode == other.offer_mode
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
            my_hand: c.hands[me],
            pub_spent: c.pub_spent,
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
        }
    }

    /// Encode the `rspell` / `nspell` tensor (`[4, 46]`):
    /// `[my_hand, pub_spent, my_passed, offer_mask]` (184 bytes, zero opponent private info).
    pub fn encode_rspell(&self) -> [[u8; NUM_SPELLS]; RSPELL_CHANNELS] {
        let mut offer_mask = [0u8; NUM_SPELLS];
        if let Some((a, b)) = self.offered {
            offer_mask[a.index()] = offer_mask[a.index()].saturating_add(1);
            offer_mask[b.index()] = offer_mask[b.index()].saturating_add(1);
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
            Some((x, y)) => (x as u8, y as u8),
            None => (0xFF, 0xFF),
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
    let me = mover as usize;
    let opp = 1 - me;
    let obs = ObservableSpellView::from_spell_state(sp, mover);
    let mut rng_state = seed ^ 0xD1B5_4A32_D192_ED03;

    // Build unseen pool U = D_full - my_hand - offered - pub_spent - my_passed.
    let mut unseen = full_deck_counts(obs.active_mask);
    for i in 0..NUM_SPELLS {
        let known = u16::from(obs.my_hand[i])
            + u16::from(obs.pub_spent[i])
            + u16::from(obs.my_passed[i]);
        unseen[i] = unseen[i].saturating_sub(known.min(u16::from(u8::MAX)) as u8);
    }
    if let Some((a, b)) = obs.offered {
        unseen[a.index()] = unseen[a.index()].saturating_sub(1);
        unseen[b.index()] = unseen[b.index()].saturating_sub(1);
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
        deck_seed: det_deck_seed,
        deck_counts: unseen,
        hands: det_hands,
        pub_spent: obs.pub_spent,
        passed: det_passed,
        pub_passed_cnt,
        offered: obs.offered,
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
        cold: Arc::new(cold),
    }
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

/// Whole-turn spell declaration appended to [`crate::turn::TurnSpec`] (`repr(C)`, align 1,
/// 59 bytes, all-zero default for spell-less turns).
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
}

const _: () = assert!(
    size_of::<SpellTurnSpec>() == SPELL_TURN_SPEC_BYTES && align_of::<SpellTurnSpec>() == 1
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
    }

    #[inline]
    pub fn durs_slice(&self) -> &[DurCast] {
        &self.durs[..(self.n_durs as usize).min(MAX_DUR_CASTS)]
    }

    #[inline]
    pub fn discards_slice(&self) -> &[u8] {
        &self.discards[..(self.n_discards as usize).min(MAX_VOLUNTARY_DISCARDS)]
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
        out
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
        self.pcb_mode = u8::from(self.pcb_mode != 0);
        if self.pick_offer > 2 {
            self.pick_offer = 0;
        }
    }

    /// Serialize to fixed `SPELL_TURN_SPEC_BYTES` (59B) raw little-endian bytes.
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
        debug_assert_eq!(at, SPELL_TURN_SPEC_BYTES);
        out
    }

    /// Deserialize from Wave-1 (`SPELL_TURN_SPEC_BYTES_W1` = 45B) or Wave-2
    /// (`SPELL_TURN_SPEC_BYTES` = 59B) raw bytes with validation.
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        if b.len() != SPELL_TURN_SPEC_BYTES_W1 && b.len() != SPELL_TURN_SPEC_BYTES {
            bail!(
                "spell turn spec: expected {SPELL_TURN_SPEC_BYTES_W1} or {SPELL_TURN_SPEC_BYTES} bytes, got {}",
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
        if b.len() == SPELL_TURN_SPEC_BYTES {
            s.pcb_mode = b[at];
            at += 1;
            if s.pcb_mode > 1 {
                bail!("spell turn spec: invalid pcb_mode {}", s.pcb_mode);
            }
            s.pcb_cards.copy_from_slice(&b[at..at + 7]);
            at += 7;
            s.pcb_money_spent_le.copy_from_slice(&b[at..at + 2]);
            at += 2;
            s.pcb_exiled_mask_le.copy_from_slice(&b[at..at + 4]);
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
        if s.pick_offer > 2 {
            bail!("spell turn spec: invalid pick_offer {}", s.pick_offer);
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
        Ok(s)
    }
}

// ── Exact O(1) Deferred-ManaWell Potential `Phi` Helpers (`#1538` §2.2 + `W5`)

/// Summary of the exact O(1) `Phi` potential for a candidate duration multiset `S`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhiEval {
    /// Potential without casting `ManaWell`: `m_0 + H_0 - |S| + K(S) - C(S)`.
    pub phi_no: i32,
    /// Potential if `ManaWell` is cast before durations: `m_0 + H_0 - |S| - 1 + K(S)`.
    pub phi_well: i32,
    /// Resulting mana after casting `S` without `ManaWell`: `m_0 + K(S) - C(S)`.
    pub mana_no_well: i32,
    /// Resulting mana after casting `ManaWell` + `S`: `m_0 + K(S)`.
    pub mana_with_well: i32,
    /// Whether `ManaWell` is available (`!base_inf_mana && rem_mana_well > 0`).
    pub can_use_well: bool,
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
        }
    }

    /// Exact legality predicate (`W5` / Opus `B5`):
    /// - Empty `S` (`count_s == 0`, i.e., `Done`) is ALWAYS legal, even when `Phi_0 < 0`
    ///   (e.g., double-drained with empty hand; EOT debt settlement clamps to `0`).
    /// - Non-empty `S` is legal iff `phi_no >= 0 || (can_use_well && phi_well >= 0)`.
    #[inline]
    pub const fn is_legal(self, count_s: i32) -> bool {
        if count_s == 0 {
            true
        } else {
            self.phi_no >= 0 || (self.can_use_well && self.phi_well >= 0)
        }
    }

    /// True when `ManaWell` is strictly required to legally pay for `S` (`phi_no < 0` and
    /// `can_use_well && phi_well >= 0`).
    #[inline]
    pub const fn mana_well_forced(self, count_s: i32) -> bool {
        count_s > 0 && self.phi_no < 0 && self.can_use_well && self.phi_well >= 0
    }

    /// True when `CardSettlement` S1 should expose the binary `{UseManaWell, SkipManaWell}`
    /// choice (both paths are legal and `mana_no_well < 0` so `ManaWell` saves debt).
    #[inline]
    pub const fn mana_well_optional(self) -> bool {
        self.can_use_well && self.mana_no_well < 0 && self.phi_no >= 0 && self.phi_well >= 0
    }
}

/// Check if casting `spell` on `cell` is a no-op relative to canonical stats on `cell` (`W5`).
///
/// Note: `Nerf` on a `0`-attack numeric unit raises attack to `1`, so it is NOT a no-op!
#[inline]
pub fn is_canonical_noop_cast(
    base: &UnitStats,
    existing: UnitDur,
    durs_so_far: &[DurCast],
    spell: SpellId,
    cell: u8,
) -> bool {
    let before = UnitDur::eval_canonical_multiset(base, existing, durs_so_far, cell).apply_to(*base);
    let mut extended = Vec::with_capacity(durs_so_far.len() + 1);
    extended.extend_from_slice(durs_so_far);
    extended.push(DurCast::new(spell, cell));
    let after = UnitDur::eval_canonical_multiset(base, existing, &extended, cell).apply_to(*base);
    before == after
}

#[cfg(test)]
mod tests {
    use super::{
        determinize_for_mover, encode_rdur_cell, full_deck_counts, is_canonical_noop_cast,
        multiset_total, DurCast, ObservableSpellView, PhiEval, SpawnGrant, SpellId, SpellState,
        SpellTurnSpec, UnitDur, CAT3_SPELL_MASK, FULL_46_SPELL_MASK, SPELL_META,
        SPELL_TURN_SPEC_BYTES, SPELL_TURN_SPEC_BYTES_W1, WAVE1_SPELLS, WAVE1_SPELL_MASK,
        WAVE2_SPELLS, WAVE2_SPELL_MASK,
    };
    use crate::bitboard::bit;
    use crate::map::{rot, rot_bb};
    use crate::units::{Attack, UnitDef};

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

        // SpellTurnSpec 45B W1 + 59B W2 wire compatibility & is_empty().
        assert_eq!(SPELL_TURN_SPEC_BYTES_W1, 45);
        assert_eq!(SPELL_TURN_SPEC_BYTES, 59);
        let mut spec = SpellTurnSpec::EMPTY;
        assert!(spec.is_empty());
        spec.pcb_mode = 1;
        spec.pcb_cards = [1, 0, 1, 0, 1, 1, 0];
        spec.set_pcb_money_spent(7);
        spec.set_pcb_exiled_mask(0b10101);
        assert!(!spec.is_empty());
        let raw59 = spec.to_bytes();
        let dec59 = SpellTurnSpec::from_bytes(&raw59).expect("59B roundtrip");
        assert_eq!(dec59, spec);
        assert_eq!(dec59.pcb_money_spent(), 7);
        assert_eq!(dec59.pcb_exiled_mask(), 0b10101);

        // Legacy 45B W1 slice decodes cleanly with zeroed PCB fields.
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
    }
}
