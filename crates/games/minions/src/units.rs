//! Variable 24-slot unit definitions, interned rosters, adopted named catalog,
//! and faithful port of `minions-python`'s random unit generator.
//!
//! Layout (`NUM_UNITS = 26`, `NUM_BUYABLE = 25`):
//! - `Unit(0)` (`Unit::NECROMANCER`): fixed necromancer (`def = 7`, `*`, `s1 r1`, `pers`, `spawn`)
//! - `Unit(1)` (`Unit::ZOMBIE`): fixed zombie (`2/0`, `1/1`, `s1 r1`, `lumb`, `spawn`), always buyable
//! - `Unit(2..26)` (`Unit::slot(0..24)`): 24 variable roster slots

use std::collections::HashMap;
use std::f64::consts::PI;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::ptr::eq as ptr_eq;
use std::sync::{Mutex, OnceLock};

use rand::Rng;

/// Maximum number of variable roster slots beyond fixed Necromancer and Zombie.
pub const MAX_ROSTER_SLOTS: usize = 24;

/// Total unit indices: `0 = Necromancer`, `1 = Zombie`, `2..26 = slots 0..23`.
pub const NUM_UNITS: usize = 2 + MAX_ROSTER_SLOTS;

/// Buyable unit indices: `0 = Zombie`, `1..25 = slots 0..23`.
pub const NUM_BUYABLE: usize = 1 + MAX_ROSTER_SLOTS;

/// Legacy classic unit count (`Necro`, `Zombie`, `Skeleton`, `Serpent`, `Warg`, `Ghost`).
pub const LEGACY_NUM_UNITS: usize = 6;

/// Legacy classic buyable unit count (`Zombie`, `Skeleton`, `Serpent`, `Warg`, `Ghost`).
pub const LEGACY_NUM_BUYABLE: usize = 5;

/// Dimensionality of a unit's neural stat vector (`UnitDef::to_stat_vec`).
pub const D_UNIT: usize = 15;

/// Dimensionality of a unit's Spell-Era neural stat vector (`UnitDef::to_stat_vec_16`,
/// activating the 16th slot for `ward`).
pub const D_UNIT_SPELLS: usize = 16;

/// Dimensionality of a unit's Wave-3+ Spell-Era neural stat vector (`UnitDef::to_stat_vec_20`,
/// appending the 4 native `terrain_spawn` flags `[firestorm, earthquake, flood, whirlwind]`
/// after `ward`).
pub const D_UNIT_SPELLS_W3: usize = 20;

/// Number of persistent ordinary-deck terrain types (`Firestorm`, `Earthquake`, `Flood`, `Whirlwind`).
pub const NUM_TERRAINS: usize = 4;

/// Availability bitmask for canonical classic-4 (`Zombie` + slots `0..4`, bits `1..=5`).
pub const CLASSIC_AVAIL: u32 = 0b0011_1110;

// ── UnitDef flag bits (exact parity with `MLRS` binary format) ────────────────

pub const FLAG_NECRO: u8 = 1 << 0;
pub const FLAG_LUMBERING: u8 = 1 << 1;
pub const FLAG_FLYING: u8 = 1 << 2;
pub const FLAG_PERSISTENT: u8 = 1 << 3;
pub const FLAG_SPAWN: u8 = 1 << 4;
pub const FLAG_UNSUMMON: u8 = 1 << 5;
pub const FLAG_OCCUPIED: u8 = 1 << 6;
const FLAG_VALID_MASK: u8 = 0x7F;

pub const FLAG2_FLURRY: u8 = 1 << 0;
pub const FLAG2_BLINK: u8 = 1 << 1;
pub const FLAG2_WARD: u8 = 1 << 2;
pub const FLAG2_INF_MANA: u8 = 1 << 3;
pub const FLAG2_TERRAIN_FIRESTORM: u8 = 1 << 4;
pub const FLAG2_TERRAIN_EARTHQUAKE: u8 = 1 << 5;
pub const FLAG2_TERRAIN_FLOOD: u8 = 1 << 6;
pub const FLAG2_TERRAIN_WHIRLWIND: u8 = 1 << 7;
pub const FLAG2_TERRAIN_MASK: u8 = FLAG2_TERRAIN_FIRESTORM
    | FLAG2_TERRAIN_EARTHQUAKE
    | FLAG2_TERRAIN_FLOOD
    | FLAG2_TERRAIN_WHIRLWIND;
const FLAG2_VALID_MASK: u8 =
    FLAG2_FLURRY | FLAG2_BLINK | FLAG2_WARD | FLAG2_INF_MANA | FLAG2_TERRAIN_MASK;

/// Canonical persistent singleton terrain kinds (`minions-python/minions/rules/maps.py:37-41, 248-261`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum TerrainKind {
    Firestorm = 0,
    Earthquake = 1,
    Flood = 2,
    Whirlwind = 3,
}

impl TerrainKind {
    pub const ALL: [TerrainKind; NUM_TERRAINS] = [
        TerrainKind::Firestorm,
        TerrainKind::Earthquake,
        TerrainKind::Flood,
        TerrainKind::Whirlwind,
    ];

    #[inline]
    pub const fn from_u8(v: u8) -> Option<TerrainKind> {
        match v {
            0 => Some(TerrainKind::Firestorm),
            1 => Some(TerrainKind::Earthquake),
            2 => Some(TerrainKind::Flood),
            3 => Some(TerrainKind::Whirlwind),
            _ => None,
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            TerrainKind::Firestorm => "firestorm",
            TerrainKind::Earthquake => "earthquake",
            TerrainKind::Flood => "flood",
            TerrainKind::Whirlwind => "whirlwind",
        }
    }

    pub fn from_name(s: &str) -> Option<TerrainKind> {
        match s.trim().to_ascii_lowercase().as_str() {
            "firestorm" => Some(TerrainKind::Firestorm),
            "earthquake" => Some(TerrainKind::Earthquake),
            "flood" => Some(TerrainKind::Flood),
            "whirlwind" => Some(TerrainKind::Whirlwind),
            _ => None,
        }
    }

    #[inline]
    pub const fn flag2_bit(self) -> u8 {
        1u8 << (4 + (self as u8))
    }

    /// Exact entry predicate (`maps.py:248-261`): evaluated against live effective stats.
    #[inline]
    pub const fn allows(self, st: &UnitStats) -> bool {
        match self {
            TerrainKind::Firestorm => st.defense >= 4,
            TerrainKind::Earthquake => st.speed >= 2,
            TerrainKind::Flood => st.flying,
            TerrainKind::Whirlwind => st.persistent,
        }
    }
}

impl Display for TerrainKind {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(self.name())
    }
}

/// What an attack does when it lands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attack {
    /// Deal this much damage. Damage accumulates within a turn and is wiped at
    /// end of turn; a piece dies the moment it reaches its defense.
    Damage(u8),
    /// Send the target back to its owner's reinforcements `k` times (`1` = `*`,
    /// `2` = `**`, `k` = `k*`). `persistent` targets take `1` damage per star instead.
    Unsummon(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitStats {
    pub name: &'static str,
    /// Uppercase FEN-style letter; lowercase is the second player's.
    pub ch: char,
    pub attack: Attack,
    pub defense: u16,
    /// Hexes of movement per turn.
    pub speed: u8,
    /// Hex distance an attack reaches (no line of sight is required).
    pub range: u8,
    pub cost: u16,
    /// Refunded to the *owner* when the unit dies (not when it is unsummoned).
    pub rebate: u16,
    /// Losing this unit loses the board.
    pub necromancer: bool,
    /// Cannot move and attack in the same turn.
    pub lumbering: bool,
    /// Moves through enemy units and over water.
    pub flying: bool,
    /// Immune to `Unsummon`; takes 1 damage from it instead.
    pub persistent: bool,
    /// New units may be spawned on this unit's empty neighbours.
    pub spawn: bool,
    /// Numeric damage may be split across multiple attacks/targets; also set on `k*` (`k >= 2`).
    pub flurry: bool,
    /// Exiling while non-exhausted returns this minion to its owner's reinforcements.
    pub blink: bool,
    /// Spell-targeting surcharge paid by opponent when targeting this unit (`0` without spells).
    pub ward: u8,
}

/// Unit index within a roster table (`0 = Necromancer`, `1 = Zombie`, `2..26 = slots 0..23`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Unit(pub u8);

impl Unit {
    pub const NECROMANCER: Unit = Unit(0);
    pub const ZOMBIE: Unit = Unit(1);
    /// Canonical classic-4 slot aliases (for tests & classic-4 constants).
    pub const SKELETON: Unit = Unit(2);
    pub const SERPENT: Unit = Unit(3);
    pub const WARG: Unit = Unit(4);
    pub const GHOST: Unit = Unit(5);

    #[inline]
    pub const fn slot(s: u8) -> Unit {
        debug_assert!((s as usize) < MAX_ROSTER_SLOTS);
        Unit(2 + s)
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn from_index(i: u8) -> Option<Unit> {
        if (i as usize) < NUM_UNITS {
            Some(Unit(i))
        } else {
            None
        }
    }

    /// Index into a side's reinforcement bag (`0..NUM_BUYABLE`); necromancers are never in one.
    #[inline]
    pub const fn reinforcement_slot(self) -> Option<usize> {
        if self.0 == 0 || (self.0 as usize) >= NUM_UNITS {
            None
        } else {
            Some(self.0 as usize - 1)
        }
    }

    /// Index into the 24 variable roster slots (`0..MAX_ROSTER_SLOTS`), or `None` for fixed units.
    #[inline]
    pub const fn roster_slot(self) -> Option<usize> {
        if self.0 >= 2 && (self.0 as usize) < NUM_UNITS {
            Some(self.0 as usize - 2)
        } else {
            None
        }
    }

    /// Fallback display name when no `UnitTable` is available.
    pub const fn fallback_name(self) -> &'static str {
        const NAMES: [&str; NUM_UNITS] = [
            "necromancer",
            "zombie",
            "skeleton",
            "serpent",
            "warg",
            "ghost",
            "slot4",
            "slot5",
            "slot6",
            "slot7",
            "slot8",
            "slot9",
            "slot10",
            "slot11",
            "slot12",
            "slot13",
            "slot14",
            "slot15",
            "slot16",
            "slot17",
            "slot18",
            "slot19",
            "slot20",
            "slot21",
            "slot22",
            "slot23",
        ];
        if (self.0 as usize) < NUM_UNITS {
            NAMES[self.0 as usize]
        } else {
            "unknown"
        }
    }

    /// Fallback FEN letter for slots when no catalog name matches.
    pub const fn fallback_ch(self) -> char {
        const CHARS: [char; NUM_UNITS] = [
            'N', 'Z', 'K', 'R', 'W', 'G', 'A', 'B', 'C', 'D', 'E', 'F', 'H', 'I', 'J', 'L', 'M',
            'O', 'P', 'Q', 'S', 'T', 'U', 'V', 'X', 'Y',
        ];
        if (self.0 as usize) < NUM_UNITS {
            CHARS[self.0 as usize]
        } else {
            '?'
        }
    }
}

/// All 25 buyable unit indices (`Zombie` + slots `0..23`).
pub const BUYABLE: [Unit; NUM_BUYABLE] = {
    let mut arr = [Unit(1); NUM_BUYABLE];
    let mut i = 0;
    while i < NUM_BUYABLE {
        arr[i] = Unit((i + 1) as u8);
        i += 1;
    }
    arr
};

/// Canonical classic-4 buyable units (`Zombie`, `Skeleton`, `Serpent`, `Warg`, `Ghost`).
pub const CLASSIC_BUYABLE: [Unit; LEGACY_NUM_BUYABLE] = [
    Unit::ZOMBIE,
    Unit::SKELETON,
    Unit::SERPENT,
    Unit::WARG,
    Unit::GHOST,
];

/// Compact 8-byte wire/table representation of a unit definition (exact `MLRS` layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct UnitDef {
    /// Damage per attack (`1..=31` if `!unsummon`; if `unsummon`: `0` => `*`, `2..=31` => `k*`, `1` rejected).
    pub attack_dmg: u8,
    /// Defense (`1..=31`).
    pub defense: u8,
    /// Movement speed (`1..=3`).
    pub speed: u8,
    /// Attack range (`1..=3`).
    pub range: u8,
    /// Gold cost (`0..=255`; `0` only for Necromancer or empty slot).
    pub cost: u8,
    /// Kill rebate (`0..cost` for occupied non-necro units).
    pub rebate: u8,
    /// Bitmask: `b0=necro, b1=lumb, b2=fly, b3=pers, b4=spawn, b5=unsummon, b6=occupied, b7=0`.
    pub flags: u8,
    /// Keyword bitmask: `b0=flurry, b1=blink, b2..b7=0` (0 in all legacy files).
    pub flags2: u8,
}

const _: () = assert!(size_of::<UnitDef>() == 8);

impl UnitDef {
    /// Unoccupied roster slot (all zeros).
    pub const EMPTY: UnitDef = UnitDef {
        attack_dmg: 0,
        defense: 0,
        speed: 0,
        range: 0,
        cost: 0,
        rebate: 0,
        flags: 0,
        flags2: 0,
    };

    /// Build an occupied non-necromancer damage unit definition.
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        cost: u8,
        rebate: u8,
        attack_dmg: u8,
        defense: u8,
        speed: u8,
        range: u8,
        lumbering: bool,
        flying: bool,
        persistent: bool,
        spawn: bool,
    ) -> Self {
        let mut flags = FLAG_OCCUPIED;
        if lumbering {
            flags |= FLAG_LUMBERING;
        }
        if flying {
            flags |= FLAG_FLYING;
        }
        if persistent {
            flags |= FLAG_PERSISTENT;
        }
        if spawn {
            flags |= FLAG_SPAWN;
        }
        Self {
            attack_dmg,
            defense,
            speed,
            range,
            cost,
            rebate,
            flags,
            flags2: 0,
        }
    }

    /// Build an occupied non-necromancer `*` (single-star unsummon) unit definition.
    #[allow(clippy::too_many_arguments)]
    pub const fn new_unsummon(
        cost: u8,
        rebate: u8,
        defense: u8,
        speed: u8,
        range: u8,
        lumbering: bool,
        flying: bool,
        persistent: bool,
        spawn: bool,
    ) -> Self {
        let mut flags = FLAG_OCCUPIED | FLAG_UNSUMMON;
        if lumbering {
            flags |= FLAG_LUMBERING;
        }
        if flying {
            flags |= FLAG_FLYING;
        }
        if persistent {
            flags |= FLAG_PERSISTENT;
        }
        if spawn {
            flags |= FLAG_SPAWN;
        }
        Self {
            attack_dmg: 0,
            defense,
            speed,
            range,
            cost,
            rebate,
            flags,
            flags2: 0,
        }
    }

    /// Build an occupied non-necromancer `k*` unsummon unit definition (`stars == 1` encodes
    /// canonical `attack_dmg = 0`; `stars >= 2` encodes `attack_dmg = stars` with `FLAG2_FLURRY`).
    #[allow(clippy::too_many_arguments)]
    pub const fn new_unsummon_k(
        cost: u8,
        rebate: u8,
        stars: u8,
        defense: u8,
        speed: u8,
        range: u8,
        lumbering: bool,
        flying: bool,
        persistent: bool,
        spawn: bool,
        blink: bool,
    ) -> Self {
        let mut flags = FLAG_OCCUPIED | FLAG_UNSUMMON;
        if lumbering {
            flags |= FLAG_LUMBERING;
        }
        if flying {
            flags |= FLAG_FLYING;
        }
        if persistent {
            flags |= FLAG_PERSISTENT;
        }
        if spawn {
            flags |= FLAG_SPAWN;
        }
        let mut flags2 = 0u8;
        if stars >= 2 {
            flags2 |= FLAG2_FLURRY;
        }
        if blink {
            flags2 |= FLAG2_BLINK;
        }
        Self {
            attack_dmg: if stars <= 1 { 0 } else { stars },
            defense,
            speed,
            range,
            cost,
            rebate,
            flags,
            flags2,
        }
    }

    /// Return a copy with `flurry` / `blink` keywords set in `flags2`.
    #[inline]
    pub const fn with_keywords(mut self, flurry: bool, blink: bool) -> Self {
        if flurry {
            self.flags2 |= FLAG2_FLURRY;
        } else {
            self.flags2 &= !FLAG2_FLURRY;
        }
        if blink {
            self.flags2 |= FLAG2_BLINK;
        } else {
            self.flags2 &= !FLAG2_BLINK;
        }
        self
    }

    /// Return a copy with `ward` (`FLAG2_WARD`) set or cleared in `flags2`.
    #[inline]
    pub const fn with_ward(mut self, ward: bool) -> Self {
        if ward {
            self.flags2 |= FLAG2_WARD;
        } else {
            self.flags2 &= !FLAG2_WARD;
        }
        self
    }

    /// Return a copy with native `terrain_spawn` bitmask (`FLAG2_TERRAIN_*`) set in `flags2`.
    #[inline]
    pub const fn with_terrain_mask(mut self, mask: u8) -> Self {
        self.flags2 = (self.flags2 & !FLAG2_TERRAIN_MASK) | (mask & FLAG2_TERRAIN_MASK);
        self
    }

    /// Return a copy with native `terrain_spawn` enabled for `kind` in `flags2`.
    #[inline]
    pub const fn with_terrain(mut self, kind: TerrainKind) -> Self {
        self.flags2 |= kind.flag2_bit();
        self
    }

    /// Bitmask of native `terrain_spawn` flags (`flags2 & FLAG2_TERRAIN_MASK`).
    #[inline]
    pub const fn terrain_spawn_mask(self) -> u8 {
        self.flags2 & FLAG2_TERRAIN_MASK
    }

    /// Whether this unit definition natively spawns `kind`.
    #[inline]
    pub const fn can_spawn_terrain(self, kind: TerrainKind) -> bool {
        (self.flags2 & kind.flag2_bit()) != 0
    }

    #[inline]
    pub const fn is_occupied(self) -> bool {
        self.flags & FLAG_OCCUPIED != 0
    }

    #[inline]
    pub const fn is_necro(self) -> bool {
        self.flags & FLAG_NECRO != 0
    }

    #[inline]
    pub const fn is_lumbering(self) -> bool {
        self.flags & FLAG_LUMBERING != 0
    }

    #[inline]
    pub const fn is_flying(self) -> bool {
        self.flags & FLAG_FLYING != 0
    }

    #[inline]
    pub const fn is_persistent(self) -> bool {
        self.flags & FLAG_PERSISTENT != 0
    }

    #[inline]
    pub const fn is_spawn(self) -> bool {
        self.flags & FLAG_SPAWN != 0
    }

    #[inline]
    pub const fn is_unsummon(self) -> bool {
        self.flags & FLAG_UNSUMMON != 0
    }

    #[inline]
    pub const fn is_flurry(self) -> bool {
        self.flags2 & FLAG2_FLURRY != 0
    }

    #[inline]
    pub const fn is_blink(self) -> bool {
        self.flags2 & FLAG2_BLINK != 0
    }

    #[inline]
    pub const fn is_ward(self) -> bool {
        self.flags2 & FLAG2_WARD != 0
    }

    #[inline]
    pub const fn ward(self) -> u8 {
        if self.is_ward() {
            1
        } else {
            0
        }
    }

    #[inline]
    pub const fn is_inf_mana(self) -> bool {
        self.flags2 & FLAG2_INF_MANA != 0
    }

    /// Number of unsummon stars (`0` for damage units, `1` for `*`, `k` for `k*`).
    #[inline]
    pub const fn unsummon_count(self) -> u8 {
        if self.is_unsummon() {
            if self.attack_dmg == 0 {
                1
            } else {
                self.attack_dmg
            }
        } else {
            0
        }
    }

    /// True if this unit can make multiple attacks in one turn (`flurry` or `k*` with `k >= 2`).
    #[inline]
    pub const fn is_multi_attack(self) -> bool {
        self.is_flurry() || self.unsummon_count() > 1
    }

    #[inline]
    pub const fn attack(self) -> Attack {
        if self.is_unsummon() {
            Attack::Unsummon(self.unsummon_count())
        } else {
            Attack::Damage(self.attack_dmg)
        }
    }

    #[inline]
    pub const fn to_bytes(self) -> [u8; 8] {
        [
            self.attack_dmg,
            self.defense,
            self.speed,
            self.range,
            self.cost,
            self.rebate,
            self.flags,
            self.flags2,
        ]
    }

    #[inline]
    pub const fn from_bytes(b: [u8; 8]) -> Self {
        Self {
            attack_dmg: b[0],
            defense: b[1],
            speed: b[2],
            range: b[3],
            cost: b[4],
            rebate: b[5],
            flags: b[6],
            flags2: b[7],
        }
    }

    /// Validate a variable roster slot definition (`slots[0..24]`).
    pub const fn is_valid_slot(self) -> bool {
        if !self.is_occupied() {
            return self.attack_dmg == 0
                && self.defense == 0
                && self.speed == 0
                && self.range == 0
                && self.cost == 0
                && self.rebate == 0
                && self.flags == 0
                && self.flags2 == 0;
        }
        if (self.flags2 & !FLAG2_VALID_MASK) != 0
            || (self.flags & !FLAG_VALID_MASK) != 0
            || self.is_necro()
            || self.is_inf_mana()
        {
            return false;
        }
        if self.is_spawn() && self.is_blink() {
            return false;
        }
        if self.defense == 0 || self.defense > 31 {
            return false;
        }
        if self.speed == 0 || self.speed > 3 {
            return false;
        }
        if self.range == 0 || self.range > 3 {
            return false;
        }
        if self.cost == 0 || self.rebate >= self.cost {
            return false;
        }
        if self.is_unsummon() {
            // Canonical encoding: `*` uses attack_dmg == 0 without flurry;
            // `k*` (k in 2..=31, e.g. Sorcerer `**`) uses attack_dmg == k with flurry.
            // `attack_dmg == 1` is rejected so every unsummon unit has one canonical encoding.
            if self.attack_dmg == 0 {
                !self.is_flurry()
            } else {
                self.attack_dmg >= 2 && self.attack_dmg <= 31 && self.is_flurry()
            }
        } else {
            self.attack_dmg > 0
                && self.attack_dmg <= 31
                && (!self.is_flurry() || self.attack_dmg >= 2)
        }
    }

    /// Convert to [`UnitStats`] with generic presentation metadata.
    #[inline]
    pub const fn to_unit_stats(self) -> UnitStats {
        self.to_unit_stats_named("custom", 'U')
    }

    /// Convert to [`UnitStats`] with explicit display name and FEN character.
    #[inline]
    pub const fn to_unit_stats_named(self, name: &'static str, ch: char) -> UnitStats {
        UnitStats {
            name,
            ch,
            attack: self.attack(),
            defense: self.defense as u16,
            speed: self.speed,
            range: self.range,
            cost: self.cost as u16,
            rebate: self.rebate as u16,
            necromancer: self.is_necro(),
            lumbering: self.is_lumbering(),
            flying: self.is_flying(),
            persistent: self.is_persistent(),
            spawn: self.is_spawn(),
            flurry: self.is_flurry(),
            blink: self.is_blink(),
            ward: self.ward(),
        }
    }

    /// Spell-Era 16-dim neural stat vector (`D_UNIT_SPELLS = 16`):
    /// identical prefix to [`Self::to_stat_vec`], with `stat_vec_16[15] = ward as f32`.
    #[inline]
    pub fn to_stat_vec_16(self) -> [f32; D_UNIT_SPELLS] {
        let base = self.to_stat_vec();
        let mut out = [0.0f32; D_UNIT_SPELLS];
        out[..D_UNIT].copy_from_slice(&base);
        if self.is_occupied() {
            out[15] = f32::from(self.ward());
        }
        out
    }

    /// Wave-3+ Spell-Era 20-dim neural stat vector (`D_UNIT_SPELLS_W3 = 20`):
    /// identical prefix to [`Self::to_stat_vec_16`], appending native `terrain_spawn` flags
    /// `[firestorm, earthquake, flood, whirlwind]` at indices `16..20`.
    #[inline]
    pub fn to_stat_vec_20(self) -> [f32; D_UNIT_SPELLS_W3] {
        let base = self.to_stat_vec_16();
        let mut out = [0.0f32; D_UNIT_SPELLS_W3];
        out[..D_UNIT_SPELLS].copy_from_slice(&base);
        if self.is_occupied() {
            out[16] = if self.can_spawn_terrain(TerrainKind::Firestorm) {
                1.0
            } else {
                0.0
            };
            out[17] = if self.can_spawn_terrain(TerrainKind::Earthquake) {
                1.0
            } else {
                0.0
            };
            out[18] = if self.can_spawn_terrain(TerrainKind::Flood) {
                1.0
            } else {
                0.0
            };
            out[19] = if self.can_spawn_terrain(TerrainKind::Whirlwind) {
                1.0
            } else {
                0.0
            };
        }
        out
    }

    /// Neural stat vector (`D_UNIT = 15`), exact parity with `python/minions_lattice_learner.py`:
    /// `[present, is_necro, attack_dmg/10, unsummon_count, defense/10, speed/3, range/3, cost/10, rebate/10, lumbering, flying, persistent, spawn, flurry, blink]`
    #[inline]
    pub fn to_stat_vec(self) -> [f32; D_UNIT] {
        if !self.is_occupied() {
            return [0.0; D_UNIT];
        }
        [
            1.0,
            if self.is_necro() { 1.0 } else { 0.0 },
            if self.is_unsummon() {
                0.0
            } else {
                f32::from(self.attack_dmg) / 10.0
            },
            f32::from(self.unsummon_count()),
            f32::from(self.defense) / 10.0,
            f32::from(self.speed) / 3.0,
            f32::from(self.range) / 3.0,
            f32::from(self.cost) / 10.0,
            f32::from(self.rebate) / 10.0,
            if self.is_lumbering() { 1.0 } else { 0.0 },
            if self.is_flying() { 1.0 } else { 0.0 },
            if self.is_persistent() { 1.0 } else { 0.0 },
            if self.is_spawn() { 1.0 } else { 0.0 },
            if self.is_flurry() { 1.0 } else { 0.0 },
            if self.is_blink() { 1.0 } else { 0.0 },
        ]
    }
}

// ── Fixed units & canonical Necromancers ──────────────────────────────────────

/// Shared flag bits on every valid Necromancer (`necro | persistent | spawn | occupied`).
pub const NECRO_BASE_FLAGS: u8 = FLAG_NECRO | FLAG_PERSISTENT | FLAG_SPAWN | FLAG_OCCUPIED;

/// Fixed basic Necromancer (`def = 7`, `*`, `s1 r1`, `pers`, `spawn`).
pub const DEF_NECROMANCER: UnitDef = UnitDef {
    attack_dmg: 0,
    defense: 7,
    speed: 1,
    range: 1,
    cost: 0,
    rebate: 0,
    flags: NECRO_BASE_FLAGS | FLAG_UNSUMMON,
    flags2: 0,
};

/// Compact 10-byte per-side Necromancer specification (exact parity with `MLRS` v2 & wire v6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct NecroSpec {
    pub def: UnitDef,
    /// Full base gold/turn income (`3` for Basic/Arcane, `2` for specialists).
    pub base_income: u8,
    /// Extra Zombies added to reinforcements at the start of each turn (`0` normal, `1` for Zombie Necro).
    pub extra_zombies: u8,
}

const _: () = assert!(size_of::<NecroSpec>() == 10);

/// 1. Basic Necromancer: `*`, def 7, s1 r1, pers, spawn, `$3/turn`, `+0Z`.
pub const NECRO_BASIC: NecroSpec = NecroSpec {
    def: DEF_NECROMANCER,
    base_income: 3,
    extra_zombies: 0,
};

/// 2. Arcane Necromancer (`basic_def10`): `*`, def 10, s1 r1, pers, spawn, `$3/turn`, `+0Z`.
pub const NECRO_ARCANE: NecroSpec = NecroSpec {
    def: UnitDef {
        attack_dmg: 0,
        defense: 10,
        speed: 1,
        range: 1,
        cost: 0,
        rebate: 0,
        flags: NECRO_BASE_FLAGS | FLAG_UNSUMMON,
        flags2: 0,
    },
    base_income: 3,
    extra_zombies: 0,
};

/// 3. Zombie Necromancer: `*`, def 10, s1 r1, pers, spawn, `$2/turn`, `+1Z/turn`.
pub const NECRO_ZOMBIE: NecroSpec = NecroSpec {
    def: UnitDef {
        attack_dmg: 0,
        defense: 10,
        speed: 1,
        range: 1,
        cost: 0,
        rebate: 0,
        flags: NECRO_BASE_FLAGS | FLAG_UNSUMMON,
        flags2: 0,
    },
    base_income: 2,
    extra_zombies: 1,
};

/// 4. Deadly Necromancer: `10` (`Damage(10)`, NOT unsummon!), def 15, s1 r1, pers, spawn, `$2/turn`, `+0Z`.
pub const NECRO_DEADLY: NecroSpec = NecroSpec {
    def: UnitDef {
        attack_dmg: 10,
        defense: 15,
        speed: 1,
        range: 1,
        cost: 0,
        rebate: 0,
        flags: NECRO_BASE_FLAGS,
        flags2: 0,
    },
    base_income: 2,
    extra_zombies: 0,
};

/// 5. Ranged Necromancer: `*`, def 15, s1 r2, pers, spawn, `$2/turn`, `+0Z`.
pub const NECRO_RANGED: NecroSpec = NecroSpec {
    def: UnitDef {
        attack_dmg: 0,
        defense: 15,
        speed: 1,
        range: 2,
        cost: 0,
        rebate: 0,
        flags: NECRO_BASE_FLAGS | FLAG_UNSUMMON,
        flags2: 0,
    },
    base_income: 2,
    extra_zombies: 0,
};

/// 6. Flurry Necromancer: `***` (`Unsummon(3)`), def 15, s1 r1, flurry, flying, pers, spawn, `$2/turn`, `+0Z`.
pub const NECRO_FLURRY: NecroSpec = NecroSpec {
    def: UnitDef {
        attack_dmg: 3,
        defense: 15,
        speed: 1,
        range: 1,
        cost: 0,
        rebate: 0,
        flags: NECRO_BASE_FLAGS | FLAG_UNSUMMON | FLAG_FLYING,
        flags2: FLAG2_FLURRY,
    },
    base_income: 2,
    extra_zombies: 0,
};

/// 7. Mounted Necromancer: `*`, def 15, s2 r1, lumbering, pers, spawn, `$2/turn`, `+0Z`.
pub const NECRO_MOUNTED: NecroSpec = NecroSpec {
    def: UnitDef {
        attack_dmg: 0,
        defense: 15,
        speed: 2,
        range: 1,
        cost: 0,
        rebate: 0,
        flags: NECRO_BASE_FLAGS | FLAG_UNSUMMON | FLAG_LUMBERING,
        flags2: 0,
    },
    base_income: 2,
    extra_zombies: 0,
};

/// 8. Mana Necromancer (Spell Era Wave 1): `*`, def 10, s1 r1, pers, spawn, `$2/turn`, `+0Z`,
/// infinite mana (`FLAG2_INF_MANA`, matching `game.py:169-173, 763-767`).
pub const NECRO_MANA: NecroSpec = NecroSpec {
    def: UnitDef {
        attack_dmg: 0,
        defense: 10,
        speed: 1,
        range: 1,
        cost: 0,
        rebate: 0,
        flags: NECRO_BASE_FLAGS | FLAG_UNSUMMON,
        flags2: FLAG2_INF_MANA,
    },
    base_income: 2,
    extra_zombies: 0,
};

/// 9. Terrain Necromancer (Spell Era Wave 3): `*`, def 10, s1 r1, pers, spawn, `$2/turn`, `+0Z`,
/// native `terrain_spawn` for all 4 ordinary terrains (`FLAG2_TERRAIN_MASK = 0xF0`).
///
/// Note on ordering vs `minions-python`:
/// Upstream `minions-python`'s `ADVANCED_NECROMANCER_TYPES` ends with `terrain (6), mana (7)`
/// and cycles after 8 types. Rust's [`ADV_NECROS_FULL`] places `mana` at slot `6` and `terrain`
/// at slot `7` so Wave 1/2 (`0x7F`, slots `0..7`) is a lossless prefix of the existing 6-necro
/// `0x3F` layout (`0..6`) and Wave 3 unlocks `0xFF` (`0..8`).
pub const NECRO_TERRAIN: NecroSpec = NecroSpec {
    def: UnitDef {
        attack_dmg: 0,
        defense: 10,
        speed: 1,
        range: 1,
        cost: 0,
        rebate: 0,
        flags: NECRO_BASE_FLAGS | FLAG_UNSUMMON,
        flags2: FLAG2_TERRAIN_MASK,
    },
    base_income: 2,
    extra_zombies: 0,
};

/// Named entry in the canonical 7-Necromancer catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NecroCatalogEntry {
    pub name: &'static str,
    pub spec: NecroSpec,
}

/// Number of selectable advanced Necromancer variants on board reset.
///
/// ## Intentional `minions-python` divergences (S9)
/// - Playground `arb24` uses the 6 spell/terrain-less advanced Necromancers
///   (`arcane`, `zombie`, `deadly`, `ranged`, `flurry`, `mounted`) with 6-bit
///   wrap-around (`0x3F -> 0x00`), whereas upstream `minions-python` has 8
///   types (adding `terrain` and `mana`) wrapping at 8.
/// - Selection is enforced pick-first at the start of each player's first turn
///   on a reset board with `NECRO_BASIC` as a neutral placeholder while pending
///   (avoiding `minions-python`'s provisional `available[0]` double-zombie quirk
///   where keeping provisional `"zombie"` across turn 1 granted 3 zombies vs 2).
/// - If a reset board ends before an unpicked player acts, that player's
///   outgoing `necros_used` mask is unchanged.
pub const N_ADV_NECROS: usize = 6;

/// 6-bit mask covering all [`N_ADV_NECROS`] advanced Necromancer slots (`0..6`).
pub const ALL_ADV_NECROS_MASK: u8 = 0x3F;

/// Total advanced Necromancer slots across Spell Era (`0..6` existing + `6 = mana` + `7 = terrain`).
///
/// Intentional ordering note: upstream `minions-python`'s `ADVANCED_NECROMANCER_TYPES` orders
/// the final two slots as `terrain (6), mana (7)`. Rust orders them as `mana (6), terrain (7)`
/// so Wave 1 (`ALL_ADV_NECROS_WAVE1_MASK = 0x7F`, 7 necros) extends `0..6` without renumbering.
pub const N_ADV_NECROS_FULL: usize = 8;

/// 7-bit mask covering Wave-1 selectable advanced Necromancers (`0..6` + `6 = mana`).
pub const ALL_ADV_NECROS_WAVE1_MASK: u8 = 0x7F;

/// 8-bit mask covering all 8 Spell-Era advanced Necromancers (`0..8`, Wave 3+).
pub const ALL_ADV_NECROS_FULL_MASK: u8 = 0xFF;

/// Alias for [`ALL_ADV_NECROS_FULL_MASK`] (`0xFF`, Wave 3+ selectable advanced Necromancers).
pub const ALL_ADV_NECROS_WAVE3_MASK: u8 = ALL_ADV_NECROS_FULL_MASK;

/// The 6 selectable advanced Necromancer specs in slot order `0..6`
/// (`0: arcane`, `1: zombie`, `2: deadly`, `3: ranged`, `4: flurry`, `5: mounted`).
pub const ADV_NECROS: [NecroSpec; N_ADV_NECROS] = [
    NECRO_ARCANE,
    NECRO_ZOMBIE,
    NECRO_DEADLY,
    NECRO_RANGED,
    NECRO_FLURRY,
    NECRO_MOUNTED,
];

/// Canonical lowercase names of the 6 advanced Necromancers in slot order `0..6`.
pub const ADV_NECRO_NAMES: [&str; N_ADV_NECROS] = [
    "arcane", "zombie", "deadly", "ranged", "flurry", "mounted",
];

/// Full 8-slot Spell-Era advanced Necromancer table (`0..6` existing + `6 = mana` + `7 = terrain`).
pub const ADV_NECROS_FULL: [NecroSpec; N_ADV_NECROS_FULL] = [
    NECRO_ARCANE,
    NECRO_ZOMBIE,
    NECRO_DEADLY,
    NECRO_RANGED,
    NECRO_FLURRY,
    NECRO_MOUNTED,
    NECRO_MANA,
    NECRO_TERRAIN,
];

/// Canonical lowercase names of all 8 Spell-Era advanced Necromancers (`0..8`).
pub const ADV_NECRO_FULL_NAMES: [&str; N_ADV_NECROS_FULL] = [
    "arcane", "zombie", "deadly", "ranged", "flurry", "mounted", "mana", "terrain",
];

/// All 8 Wave-1/2 Necromancer variants (`basic` + 7 Wave-1/2 advanced variants incl. `mana`).
pub const NECRO_CATALOG_WAVE1: [NecroCatalogEntry; 8] = [
    NecroCatalogEntry { name: "basic", spec: NECRO_BASIC },
    NecroCatalogEntry { name: "arcane", spec: NECRO_ARCANE },
    NecroCatalogEntry { name: "zombie", spec: NECRO_ZOMBIE },
    NecroCatalogEntry { name: "deadly", spec: NECRO_DEADLY },
    NecroCatalogEntry { name: "ranged", spec: NECRO_RANGED },
    NecroCatalogEntry { name: "flurry", spec: NECRO_FLURRY },
    NecroCatalogEntry { name: "mounted", spec: NECRO_MOUNTED },
    NecroCatalogEntry { name: "mana", spec: NECRO_MANA },
];

/// All 9 Wave-3+ Necromancer variants (`basic` + all 8 Spell-Era advanced variants incl. `mana` and `terrain`).
pub const NECRO_CATALOG_WAVE3: [NecroCatalogEntry; 9] = [
    NecroCatalogEntry { name: "basic", spec: NECRO_BASIC },
    NecroCatalogEntry { name: "arcane", spec: NECRO_ARCANE },
    NecroCatalogEntry { name: "zombie", spec: NECRO_ZOMBIE },
    NecroCatalogEntry { name: "deadly", spec: NECRO_DEADLY },
    NecroCatalogEntry { name: "ranged", spec: NECRO_RANGED },
    NecroCatalogEntry { name: "flurry", spec: NECRO_FLURRY },
    NecroCatalogEntry { name: "mounted", spec: NECRO_MOUNTED },
    NecroCatalogEntry { name: "mana", spec: NECRO_MANA },
    NecroCatalogEntry { name: "terrain", spec: NECRO_TERRAIN },
];

/// All 7 canonical Necromancer variants (exact parity with `NECRO_SPECS` in `python/minions_lattice_learner.py`).
pub const NECRO_CATALOG: [NecroCatalogEntry; 7] = [
    NecroCatalogEntry { name: "basic", spec: NECRO_BASIC },
    NecroCatalogEntry { name: "arcane", spec: NECRO_ARCANE },
    NecroCatalogEntry { name: "zombie", spec: NECRO_ZOMBIE },
    NecroCatalogEntry { name: "deadly", spec: NECRO_DEADLY },
    NecroCatalogEntry { name: "ranged", spec: NECRO_RANGED },
    NecroCatalogEntry { name: "flurry", spec: NECRO_FLURRY },
    NecroCatalogEntry { name: "mounted", spec: NECRO_MOUNTED },
];

/// Enum of the 7 canonical Necromancer variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NecroKind {
    Basic,
    Arcane,
    Zombie,
    Deadly,
    Ranged,
    Flurry,
    Mounted,
}

impl NecroKind {
    pub const ALL: [NecroKind; 7] = [
        NecroKind::Basic,
        NecroKind::Arcane,
        NecroKind::Zombie,
        NecroKind::Deadly,
        NecroKind::Ranged,
        NecroKind::Flurry,
        NecroKind::Mounted,
    ];

    pub const SPECIALISTS: [NecroKind; 5] = [
        NecroKind::Zombie,
        NecroKind::Deadly,
        NecroKind::Ranged,
        NecroKind::Flurry,
        NecroKind::Mounted,
    ];

    #[inline]
    pub const fn spec(self) -> NecroSpec {
        match self {
            NecroKind::Basic => NECRO_BASIC,
            NecroKind::Arcane => NECRO_ARCANE,
            NecroKind::Zombie => NECRO_ZOMBIE,
            NecroKind::Deadly => NECRO_DEADLY,
            NecroKind::Ranged => NECRO_RANGED,
            NecroKind::Flurry => NECRO_FLURRY,
            NecroKind::Mounted => NECRO_MOUNTED,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            NecroKind::Basic => "basic",
            NecroKind::Arcane => "arcane",
            NecroKind::Zombie => "zombie",
            NecroKind::Deadly => "deadly",
            NecroKind::Ranged => "ranged",
            NecroKind::Flurry => "flurry",
            NecroKind::Mounted => "mounted",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "basic" => Some(NecroKind::Basic),
            "arcane" | "basic_def10" => Some(NecroKind::Arcane),
            "zombie" => Some(NecroKind::Zombie),
            "deadly" => Some(NecroKind::Deadly),
            "ranged" => Some(NecroKind::Ranged),
            "flurry" => Some(NecroKind::Flurry),
            "mounted" => Some(NecroKind::Mounted),
            _ => None,
        }
    }
}

impl Default for NecroSpec {
    #[inline]
    fn default() -> Self {
        NECRO_BASIC
    }
}

const fn necro_eq(a: NecroSpec, b: NecroSpec) -> bool {
    defs_eq(a.def, b.def)
        && a.base_income == b.base_income
        && a.extra_zombies == b.extra_zombies
}

impl NecroSpec {
    /// Slot index `0..6` if `self` is one of the 6 spell-less advanced Necromancers
    /// (`ADV_NECROS`), or `None` for `NECRO_BASIC` / `NECRO_MANA` / `NECRO_TERRAIN` / custom specs.
    #[inline]
    pub const fn adv_slot(self) -> Option<u8> {
        let mut i = 0;
        while i < N_ADV_NECROS {
            if necro_eq(self, ADV_NECROS[i]) {
                return Some(i as u8);
            }
            i += 1;
        }
        None
    }

    /// Slot index `0..8` if `self` is one of the 8 Spell-Era advanced Necromancers
    /// (`ADV_NECROS_FULL`, including `6 = mana` and `7 = terrain`).
    #[inline]
    pub const fn adv_slot_full(self) -> Option<u8> {
        let mut i = 0;
        while i < N_ADV_NECROS_FULL {
            if necro_eq(self, ADV_NECROS_FULL[i]) {
                return Some(i as u8);
            }
            i += 1;
        }
        None
    }

    #[inline]
    pub const fn to_bytes(self) -> [u8; 10] {
        let d = self.def.to_bytes();
        [
            d[0],
            d[1],
            d[2],
            d[3],
            d[4],
            d[5],
            d[6],
            d[7],
            self.base_income,
            self.extra_zombies,
        ]
    }

    #[inline]
    pub const fn from_bytes(b: [u8; 10]) -> Self {
        Self {
            def: UnitDef::from_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            base_income: b[8],
            extra_zombies: b[9],
        }
    }

    /// Validate a Necromancer specification (canonical flags, stats, and economy bounds).
    pub const fn is_valid(self) -> bool {
        let d = self.def;
        if (d.flags & !FLAG_VALID_MASK) != 0 || (d.flags2 & !FLAG2_VALID_MASK) != 0 {
            return false;
        }
        if !d.is_occupied()
            || !d.is_necro()
            || !d.is_persistent()
            || !d.is_spawn()
            || d.is_blink()
        {
            return false;
        }
        if d.cost != 0 || d.rebate != 0 {
            return false;
        }
        if d.defense == 0 || d.defense > 31 {
            return false;
        }
        if d.speed == 0 || d.speed > 3 {
            return false;
        }
        if d.range == 0 || d.range > 3 {
            return false;
        }
        let atk_ok = if d.is_unsummon() {
            if d.attack_dmg == 0 {
                !d.is_flurry()
            } else {
                d.attack_dmg >= 2 && d.attack_dmg <= 31 && d.is_flurry()
            }
        } else {
            d.attack_dmg > 0 && d.attack_dmg <= 31 && (!d.is_flurry() || d.attack_dmg >= 2)
        };
        if !atk_ok {
            return false;
        }
        self.base_income >= 1 && self.base_income <= 16 && self.extra_zombies <= 8
    }

    #[inline]
    pub const fn is_basic(self) -> bool {
        necro_eq(self, NECRO_BASIC)
    }

    #[inline]
    pub const fn to_unit_stats(self) -> UnitStats {
        self.def.to_unit_stats_named("necromancer", 'N')
    }

    #[inline]
    pub fn stat_vec(self) -> [f32; D_UNIT] {
        self.def.to_stat_vec()
    }

    #[inline]
    pub fn stat_vec_16(self) -> [f32; D_UNIT_SPELLS] {
        self.def.to_stat_vec_16()
    }

    #[inline]
    pub fn stat_vec_20(self) -> [f32; D_UNIT_SPELLS_W3] {
        self.def.to_stat_vec_20()
    }

    pub const fn name(self) -> &'static str {
        let mut i = 0;
        while i < NECRO_CATALOG.len() {
            if necro_eq(self, NECRO_CATALOG[i].spec) {
                return NECRO_CATALOG[i].name;
            }
            i += 1;
        }
        if necro_eq(self, NECRO_MANA) {
            return "mana";
        }
        if necro_eq(self, NECRO_TERRAIN) {
            return "terrain";
        }
        "custom"
    }

    pub fn from_name(s: &str) -> Option<Self> {
        if let Some(kind) = NecroKind::from_name(s) {
            return Some(kind.spec());
        }
        match s.trim().to_ascii_lowercase().as_str() {
            "mana" => Some(NECRO_MANA),
            "terrain" => Some(NECRO_TERRAIN),
            _ => None,
        }
    }
}

/// Sample a `(P0, P1)` Necromancer pair using regime weights
/// `[sym_basic, sym_arcane, sym_specialist, asym_pair]` (defaults: `[0.25, 0.15, 0.20, 0.40]`).
pub fn sample_necros<R: Rng + ?Sized>(rng: &mut R, weights: [f64; 4]) -> [NecroSpec; 2] {
    let total: f64 = weights.iter().copied().filter(|&w| w > 0.0).sum();
    if total <= 0.0 {
        return [NECRO_BASIC; 2];
    }
    let roll = rng.gen::<f64>() * total;
    let mut acc = weights[0].max(0.0);
    if roll < acc {
        return [NECRO_BASIC; 2];
    }
    acc += weights[1].max(0.0);
    if roll < acc {
        return [NECRO_ARCANE; 2];
    }
    acc += weights[2].max(0.0);
    if roll < acc {
        let idx = rng.gen_range(0..NecroKind::SPECIALISTS.len());
        let spec = NecroKind::SPECIALISTS[idx].spec();
        return [spec, spec];
    }
    // Asymmetric pair drawn without replacement from all 7 canonical variants.
    let n = NECRO_CATALOG.len();
    let i0 = rng.gen_range(0..n);
    let mut i1 = rng.gen_range(0..(n - 1));
    if i1 >= i0 {
        i1 += 1;
    }
    [NECRO_CATALOG[i0].spec, NECRO_CATALOG[i1].spec]
}

/// Fixed Zombie (`2/0`, `1/1`, `s1 r1`, `lumb`, `spawn`).
pub const DEF_ZOMBIE: UnitDef = UnitDef::new(2, 0, 1, 1, 1, 1, true, false, false, true);

// ── Classic Playground 4 units ────────────────────────────────────────────────

pub const CLASSIC_SKELETON: UnitDef = UnitDef::new(4, 2, 5, 2, 1, 1, false, true, true, false);
pub const CLASSIC_SERPENT: UnitDef = UnitDef::new(4, 2, 3, 1, 2, 1, false, false, false, false);
pub const CLASSIC_WARG: UnitDef = UnitDef::new(3, 1, 1, 1, 3, 1, false, false, false, false);
pub const CLASSIC_GHOST: UnitDef = UnitDef::new(3, 0, 1, 4, 1, 1, false, true, true, false);

// ── Adopted named catalog (14 exact-parity minions-python units + classic Ghost) ─

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogEntry {
    pub name: &'static str,
    pub ch: char,
    pub def: UnitDef,
}

pub const CAT_HARPY: UnitDef = UnitDef::new(8, 5, 2, 5, 2, 2, false, true, false, false);
pub const CAT_GOBLIN: UnitDef = UnitDef::new(3, 0, 1, 2, 1, 2, false, false, false, false);
pub const CAT_BAT: UnitDef = UnitDef::new(4, 2, 1, 1, 3, 1, false, true, false, false);
pub const CAT_SKELETON: UnitDef = CLASSIC_SKELETON;
pub const CAT_SERPENT: UnitDef = UnitDef::new(4, 2, 3, 1, 2, 1, false, false, false, true);
pub const CAT_WARG: UnitDef = CLASSIC_WARG;
pub const CAT_SHRIEKER: UnitDef = UnitDef::new(5, 2, 3, 1, 3, 1, false, false, false, false);
pub const CAT_SPECTER: UnitDef = UnitDef::new(4, 2, 1, 5, 2, 1, false, true, false, false);
pub const CAT_RAT: UnitDef = UnitDef::new(2, 1, 5, 1, 1, 1, false, false, false, true);
pub const CAT_WITCH: UnitDef = UnitDef::new(3, 0, 1, 2, 2, 2, false, true, false, false);
pub const CAT_VAMPIRE: UnitDef = UnitDef::new(4, 2, 3, 5, 1, 1, false, true, true, false);
pub const CAT_LICH: UnitDef = UnitDef::new(5, 2, 7, 2, 1, 2, false, false, false, false);
pub const CAT_WRAITH: UnitDef = UnitDef::new(5, 2, 4, 7, 2, 2, true, true, true, true);
pub const CAT_BANSHEE: UnitDef = UnitDef::new(5, 3, 9, 2, 2, 1, false, true, true, false);
/// Remaining 7 ordinary-techline units (`minions-python/minions/rules/units.py`):
/// - `wight`, `sorcerer`: 100% exact parity
/// - `gargoyle`, `horror`: exact in spell-free PG (`ward=1` is a no-op without spells)
/// - `haunt`, `void`, `cerberus`: `terrain_spawn` omitted (same convention as `CLASSIC_GHOST`)
pub const CAT_WIGHT: UnitDef =
    UnitDef::new(4, 1, 5, 3, 2, 2, true, false, false, false).with_keywords(true, false);
pub const CAT_SORCERER: UnitDef =
    UnitDef::new_unsummon_k(5, 2, 2, 3, 2, 1, false, false, true, false, true);
pub const CAT_GARGOYLE: UnitDef = UnitDef::new(4, 1, 5, 7, 1, 1, false, true, false, false);
pub const CAT_HORROR: UnitDef =
    UnitDef::new(3, 0, 10, 6, 1, 1, false, false, false, false).with_keywords(true, true);
pub const CAT_HAUNT: UnitDef =
    UnitDef::new(5, 1, 2, 2, 2, 3, true, false, false, false).with_keywords(false, true);
pub const CAT_VOID: UnitDef =
    UnitDef::new_unsummon_k(4, 0, 1, 2, 3, 1, false, false, false, false, true);
pub const CAT_CERBERUS: UnitDef =
    UnitDef::new(5, 3, 2, 3, 3, 1, false, false, true, false).with_keywords(true, false);

/// 22 named units: all ordinary-techline `minions-python` buyable units plus Playground's classic `Ghost`.
/// Indices `[0..15]` are kept 100% identical to the pre-Track-B catalog; `[15..22]` append the
/// remaining 7 ordinary-techline units (`wight`, `sorcerer`, `gargoyle`, `horror`, `haunt`, `void`, `cerberus`).
pub const ADOPTED_CATALOG: [CatalogEntry; 22] = [
    CatalogEntry { name: "harpy", ch: 'H', def: CAT_HARPY },
    CatalogEntry { name: "goblin", ch: 'O', def: CAT_GOBLIN },
    CatalogEntry { name: "bat", ch: 'A', def: CAT_BAT },
    CatalogEntry { name: "skeleton", ch: 'K', def: CAT_SKELETON },
    CatalogEntry { name: "serpent", ch: 'R', def: CAT_SERPENT },
    CatalogEntry { name: "warg", ch: 'W', def: CAT_WARG },
    CatalogEntry { name: "shrieker", ch: 'S', def: CAT_SHRIEKER },
    CatalogEntry { name: "specter", ch: 'P', def: CAT_SPECTER },
    CatalogEntry { name: "rat", ch: 'T', def: CAT_RAT },
    CatalogEntry { name: "witch", ch: 'C', def: CAT_WITCH },
    CatalogEntry { name: "vampire", ch: 'V', def: CAT_VAMPIRE },
    CatalogEntry { name: "lich", ch: 'L', def: CAT_LICH },
    CatalogEntry { name: "wraith", ch: 'I', def: CAT_WRAITH },
    CatalogEntry { name: "banshee", ch: 'B', def: CAT_BANSHEE },
    CatalogEntry { name: "ghost", ch: 'G', def: CLASSIC_GHOST },
    CatalogEntry { name: "wight", ch: 'F', def: CAT_WIGHT },
    CatalogEntry { name: "sorcerer", ch: 'Q', def: CAT_SORCERER },
    CatalogEntry { name: "gargoyle", ch: 'Y', def: CAT_GARGOYLE },
    CatalogEntry { name: "horror", ch: 'X', def: CAT_HORROR },
    CatalogEntry { name: "haunt", ch: 'U', def: CAT_HAUNT },
    CatalogEntry { name: "void", ch: 'D', def: CAT_VOID },
    CatalogEntry { name: "cerberus", ch: 'E', def: CAT_CERBERUS },
];

/// Spell-Era 22-unit named catalog (`spells_enabled == true`): identical to [`ADOPTED_CATALOG`],
/// except `ghost`, `gargoyle`, and `horror` carry `FLAG2_WARD` (`ward = 1`, exact parity with
/// `minions-python/minions/rules/units.py:333,342,347`). Strictly gated on `spells_enabled`.
pub const CATALOG_SPELLS: [CatalogEntry; 22] = [
    CatalogEntry { name: "harpy", ch: 'H', def: CAT_HARPY },
    CatalogEntry { name: "goblin", ch: 'O', def: CAT_GOBLIN },
    CatalogEntry { name: "bat", ch: 'A', def: CAT_BAT },
    CatalogEntry { name: "skeleton", ch: 'K', def: CAT_SKELETON },
    CatalogEntry { name: "serpent", ch: 'R', def: CAT_SERPENT },
    CatalogEntry { name: "warg", ch: 'W', def: CAT_WARG },
    CatalogEntry { name: "shrieker", ch: 'S', def: CAT_SHRIEKER },
    CatalogEntry { name: "specter", ch: 'P', def: CAT_SPECTER },
    CatalogEntry { name: "rat", ch: 'T', def: CAT_RAT },
    CatalogEntry { name: "witch", ch: 'C', def: CAT_WITCH },
    CatalogEntry { name: "vampire", ch: 'V', def: CAT_VAMPIRE },
    CatalogEntry { name: "lich", ch: 'L', def: CAT_LICH },
    CatalogEntry { name: "wraith", ch: 'I', def: CAT_WRAITH },
    CatalogEntry { name: "banshee", ch: 'B', def: CAT_BANSHEE },
    CatalogEntry { name: "ghost", ch: 'G', def: CLASSIC_GHOST.with_ward(true) },
    CatalogEntry { name: "wight", ch: 'F', def: CAT_WIGHT },
    CatalogEntry { name: "sorcerer", ch: 'Q', def: CAT_SORCERER },
    CatalogEntry { name: "gargoyle", ch: 'Y', def: CAT_GARGOYLE.with_ward(true) },
    CatalogEntry { name: "horror", ch: 'X', def: CAT_HORROR.with_ward(true) },
    CatalogEntry { name: "haunt", ch: 'U', def: CAT_HAUNT },
    CatalogEntry { name: "void", ch: 'D', def: CAT_VOID },
    CatalogEntry { name: "cerberus", ch: 'E', def: CAT_CERBERUS },
];

/// Spell-Era Wave-3+ 22-unit named catalog: extends [`CATALOG_SPELLS`] with native
/// `terrain_spawn` flags on `ghost` (`Flood`), `haunt` (`Earthquake`), `void` (`Whirlwind`),
/// and `cerberus` (`Firestorm`) matching `minions-python/minions/rules/units.py:333,335,344,345`.
/// Leaves `CLASSIC_GHOST`, `ADOPTED_CATALOG`, and Wave 1/2 `CATALOG_SPELLS` untouched.
pub const CATALOG_SPELLS_WAVE3: [CatalogEntry; 22] = [
    CatalogEntry { name: "harpy", ch: 'H', def: CAT_HARPY },
    CatalogEntry { name: "goblin", ch: 'O', def: CAT_GOBLIN },
    CatalogEntry { name: "bat", ch: 'A', def: CAT_BAT },
    CatalogEntry { name: "skeleton", ch: 'K', def: CAT_SKELETON },
    CatalogEntry { name: "serpent", ch: 'R', def: CAT_SERPENT },
    CatalogEntry { name: "warg", ch: 'W', def: CAT_WARG },
    CatalogEntry { name: "shrieker", ch: 'S', def: CAT_SHRIEKER },
    CatalogEntry { name: "specter", ch: 'P', def: CAT_SPECTER },
    CatalogEntry { name: "rat", ch: 'T', def: CAT_RAT },
    CatalogEntry { name: "witch", ch: 'C', def: CAT_WITCH },
    CatalogEntry { name: "vampire", ch: 'V', def: CAT_VAMPIRE },
    CatalogEntry { name: "lich", ch: 'L', def: CAT_LICH },
    CatalogEntry { name: "wraith", ch: 'I', def: CAT_WRAITH },
    CatalogEntry { name: "banshee", ch: 'B', def: CAT_BANSHEE },
    CatalogEntry {
        name: "ghost",
        ch: 'G',
        def: CLASSIC_GHOST.with_ward(true).with_terrain(TerrainKind::Flood),
    },
    CatalogEntry { name: "wight", ch: 'F', def: CAT_WIGHT },
    CatalogEntry { name: "sorcerer", ch: 'Q', def: CAT_SORCERER },
    CatalogEntry { name: "gargoyle", ch: 'Y', def: CAT_GARGOYLE.with_ward(true) },
    CatalogEntry { name: "horror", ch: 'X', def: CAT_HORROR.with_ward(true) },
    CatalogEntry {
        name: "haunt",
        ch: 'U',
        def: CAT_HAUNT.with_terrain(TerrainKind::Earthquake),
    },
    CatalogEntry {
        name: "void",
        ch: 'D',
        def: CAT_VOID.with_terrain(TerrainKind::Whirlwind),
    },
    CatalogEntry {
        name: "cerberus",
        ch: 'E',
        def: CAT_CERBERUS.with_terrain(TerrainKind::Firestorm),
    },
];

// ── Curated Techline (19 units) + 3 Base Extras + Verified Variant Bank (107 UnitDefs) ──

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TechlineEntry {
    pub tier: u8,
    pub base: UnitDef,
    pub variants: [UnitDef; 4],
}

/// Ordered 19-unit `minions-python` techline (`tier 0..=18`), each with 4 verified balanced
/// variant substitutions (all 95 techline `UnitDef`s satisfy `is_valid_slot()` and `cost <= 7`).
pub const TECHLINE_UNITS: [TechlineEntry; 19] = [
    TechlineEntry {
        tier: 0,
        base: CAT_SKELETON,
        variants: [
            UnitDef::new(4, 2, 5, 3, 1, 1, false, false, true, false),
            UnitDef::new(4, 1, 6, 2, 1, 1, false, true, true, false),
            UnitDef::new(3, 1, 4, 2, 1, 1, false, true, true, false),
            UnitDef::new(5, 3, 5, 3, 1, 1, false, true, true, false),
        ],
    },
    TechlineEntry {
        tier: 1,
        base: CAT_SERPENT,
        variants: [
            UnitDef::new(4, 2, 3, 1, 2, 1, false, false, false, false),
            UnitDef::new(3, 1, 2, 1, 2, 1, false, false, false, true),
            UnitDef::new(5, 3, 4, 1, 2, 1, false, false, false, true),
            UnitDef::new(4, 1, 3, 2, 2, 1, false, false, false, true),
        ],
    },
    TechlineEntry {
        tier: 2,
        base: CAT_WARG,
        variants: [
            UnitDef::new(4, 2, 1, 2, 3, 1, false, false, false, false),
            UnitDef::new(4, 1, 2, 1, 3, 1, false, false, false, false),
            UnitDef::new(3, 0, 1, 2, 3, 1, false, false, false, false),
            UnitDef::new(4, 2, 1, 1, 3, 1, false, false, false, true),
        ],
    },
    TechlineEntry {
        tier: 3,
        base: CLASSIC_GHOST,
        variants: [
            UnitDef::new(3, 0, 1, 4, 1, 1, false, true, false, false),
            UnitDef::new(4, 2, 2, 4, 1, 1, false, true, true, false),
            UnitDef::new(4, 1, 1, 5, 1, 1, false, true, true, false),
            UnitDef::new(3, 1, 1, 3, 1, 1, false, true, true, false),
        ],
    },
    TechlineEntry {
        tier: 4,
        base: CAT_WIGHT,
        variants: [
            UnitDef::new(4, 2, 6, 4, 1, 1, false, false, true, false),
            UnitDef::new(5, 2, 6, 3, 2, 2, true, false, false, false).with_keywords(true, false),
            UnitDef::new(4, 1, 4, 4, 2, 2, true, false, false, false).with_keywords(true, false),
            UnitDef::new(4, 2, 5, 3, 2, 2, true, false, false, false),
        ],
    },
    TechlineEntry {
        tier: 5,
        base: CAT_HAUNT,
        variants: [
            UnitDef::new(4, 1, 3, 1, 1, 2, false, false, false, false),
            UnitDef::new(5, 2, 2, 2, 2, 3, true, false, false, false).with_keywords(false, true),
            UnitDef::new(4, 0, 2, 1, 2, 3, true, false, false, false).with_keywords(false, true),
            UnitDef::new(6, 2, 3, 2, 2, 3, true, false, false, false).with_keywords(false, true),
        ],
    },
    TechlineEntry {
        tier: 6,
        base: CAT_SHRIEKER,
        variants: [
            UnitDef::new(6, 3, 3, 1, 3, 1, false, false, false, false),
            UnitDef::new(5, 1, 4, 1, 3, 1, false, false, false, false),
            UnitDef::new(5, 1, 3, 2, 3, 1, false, false, false, false),
            UnitDef::new(4, 0, 3, 1, 3, 1, false, false, false, false),
        ],
    },
    TechlineEntry {
        tier: 7,
        base: CAT_SPECTER,
        variants: [
            UnitDef::new(5, 3, 1, 6, 2, 1, false, true, false, false),
            UnitDef::new(5, 2, 2, 5, 2, 1, false, true, false, false),
            UnitDef::new(5, 3, 1, 5, 2, 1, false, true, true, false),
            UnitDef::new(4, 1, 1, 6, 2, 1, false, true, false, false),
        ],
    },
    TechlineEntry {
        tier: 8,
        base: CAT_RAT,
        variants: [
            UnitDef::new(3, 2, 5, 1, 1, 1, false, false, false, true),
            UnitDef::new(2, 0, 5, 1, 1, 1, false, false, false, true),
            UnitDef::new(2, 0, 4, 1, 1, 1, false, false, false, true),
            UnitDef::new(3, 2, 5, 2, 1, 1, false, false, false, false),
        ],
    },
    TechlineEntry {
        tier: 9,
        base: CAT_SORCERER,
        variants: [
            UnitDef::new_unsummon_k(5, 2, 1, 3, 1, 2, false, true, false, false, false),
            UnitDef::new_unsummon_k(5, 1, 2, 4, 2, 1, false, false, true, false, true),
            UnitDef::new_unsummon_k(4, 1, 2, 2, 2, 1, false, false, true, false, true),
            UnitDef::new_unsummon_k(5, 3, 2, 3, 2, 1, false, false, false, false, true),
        ],
    },
    TechlineEntry {
        tier: 10,
        base: CAT_WITCH,
        variants: [
            UnitDef::new(4, 1, 1, 2, 2, 2, false, true, false, false),
            UnitDef::new(3, 0, 1, 1, 2, 2, false, true, false, false),
            UnitDef::new(4, 0, 2, 2, 2, 2, false, true, false, false),
            UnitDef::new(3, 0, 1, 2, 2, 2, false, false, false, false),
        ],
    },
    TechlineEntry {
        tier: 11,
        base: CAT_VAMPIRE,
        variants: [
            UnitDef::new(5, 3, 4, 5, 1, 1, false, true, true, false),
            UnitDef::new(5, 3, 3, 6, 1, 1, false, true, true, false),
            UnitDef::new(4, 1, 3, 5, 1, 1, false, true, true, true),
            UnitDef::new(4, 2, 4, 4, 1, 1, false, true, true, false),
        ],
    },
    TechlineEntry {
        tier: 12,
        base: CAT_GARGOYLE,
        variants: [
            UnitDef::new(4, 1, 7, 3, 1, 1, false, true, false, true),
            UnitDef::new(5, 2, 6, 7, 1, 1, false, true, false, false),
            UnitDef::new(5, 2, 5, 8, 1, 1, false, true, false, false),
            UnitDef::new(5, 2, 5, 6, 1, 1, false, true, true, false),
        ],
    },
    TechlineEntry {
        tier: 13,
        base: CAT_LICH,
        variants: [
            UnitDef::new(7, 3, 5, 3, 1, 3, true, false, false, false),
            UnitDef::new(5, 1, 8, 2, 1, 2, false, false, false, false),
            UnitDef::new(6, 3, 7, 3, 1, 2, false, false, false, false),
            UnitDef::new(5, 2, 6, 2, 1, 2, false, false, false, false).with_keywords(true, false),
        ],
    },
    TechlineEntry {
        tier: 14,
        base: CAT_VOID,
        variants: [
            UnitDef::new_unsummon_k(5, 1, 1, 3, 3, 1, false, false, false, false, true),
            UnitDef::new_unsummon_k(4, 1, 1, 2, 3, 1, false, false, false, false, false),
            UnitDef::new_unsummon_k(5, 2, 1, 2, 3, 1, false, true, false, false, false),
            UnitDef::new_unsummon_k(4, 0, 1, 1, 3, 1, false, false, true, false, true),
        ],
    },
    TechlineEntry {
        tier: 15,
        base: CAT_CERBERUS,
        variants: [
            UnitDef::new(6, 3, 3, 4, 3, 1, false, false, true, false),
            UnitDef::new(6, 3, 3, 3, 3, 1, false, false, true, false).with_keywords(true, false),
            UnitDef::new(5, 2, 2, 4, 3, 1, false, false, true, false).with_keywords(true, false),
            UnitDef::new(4, 2, 2, 2, 3, 1, false, false, true, false).with_keywords(true, false),
        ],
    },
    TechlineEntry {
        tier: 16,
        base: CAT_WRAITH,
        variants: [
            UnitDef::new(6, 3, 4, 7, 2, 2, true, true, true, true),
            UnitDef::new(5, 1, 5, 7, 2, 2, true, true, true, true),
            UnitDef::new(5, 2, 4, 6, 2, 2, true, true, true, false).with_keywords(true, false),
            UnitDef::new(6, 2, 5, 8, 2, 2, true, true, true, true),
        ],
    },
    TechlineEntry {
        tier: 17,
        base: CAT_HORROR,
        variants: [
            UnitDef::new(3, 0, 10, 6, 1, 1, false, false, false, false),
            UnitDef::new(4, 0, 10, 6, 1, 1, false, false, false, false).with_keywords(true, true),
            UnitDef::new(3, 0, 8, 6, 1, 1, false, false, false, false).with_keywords(true, true),
            UnitDef::new(4, 1, 9, 7, 1, 1, false, false, false, false).with_keywords(true, true),
        ],
    },
    TechlineEntry {
        tier: 18,
        base: CAT_BANSHEE,
        variants: [
            UnitDef::new(5, 3, 7, 2, 2, 1, false, true, true, false),
            UnitDef::new(6, 3, 9, 3, 2, 1, false, true, true, false),
            UnitDef::new(6, 3, 8, 3, 2, 1, false, true, true, false),
            UnitDef::new(5, 2, 8, 2, 2, 1, false, true, true, false),
        ],
    },
];

/// Non-techline base extras (`goblin` t2, `bat` t6, `harpy` t13) with 3 verified variants each
/// (12 `UnitDef`s total; combined with [`TECHLINE_UNITS`]'s 95 = 107 distinct valid `UnitDef`s).
pub const BASE_EXTRA_UNITS: [(u8, UnitDef, [UnitDef; 3]); 3] = [
    (
        2,
        CAT_GOBLIN,
        [
            UnitDef::new(3, 1, 1, 1, 1, 2, false, false, false, false),
            UnitDef::new(4, 1, 2, 2, 1, 2, false, false, false, false),
            UnitDef::new(3, 0, 1, 2, 1, 2, false, false, false, true),
        ],
    ),
    (
        6,
        CAT_BAT,
        [
            UnitDef::new(5, 2, 1, 4, 3, 1, false, true, false, false),
            UnitDef::new(4, 1, 2, 1, 3, 1, false, true, false, false),
            UnitDef::new(4, 2, 1, 2, 3, 1, false, true, false, false),
        ],
    ),
    (
        13,
        CAT_HARPY,
        [
            UnitDef::new(7, 4, 2, 4, 2, 2, false, true, false, false),
            UnitDef::new(7, 3, 3, 4, 2, 2, false, true, false, false),
            UnitDef::new(7, 3, 2, 4, 2, 2, false, true, true, false),
        ],
    ),
];

/// Canonical classic-4 variable slots (`[K, R, W, G, EMPTY...]`).
pub const CLASSIC_SLOTS: [UnitDef; MAX_ROSTER_SLOTS] = {
    let mut s = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
    s[0] = CLASSIC_SKELETON;
    s[1] = CLASSIC_SERPENT;
    s[2] = CLASSIC_WARG;
    s[3] = CLASSIC_GHOST;
    s
};

const fn defs_eq(a: UnitDef, b: UnitDef) -> bool {
    a.attack_dmg == b.attack_dmg
        && a.defense == b.defense
        && a.speed == b.speed
        && a.range == b.range
        && a.cost == b.cost
        && a.rebate == b.rebate
        && a.flags == b.flags
        && a.flags2 == b.flags2
}

const fn slots_are_classic(slots: &[UnitDef; MAX_ROSTER_SLOTS]) -> bool {
    let mut i = 0;
    while i < MAX_ROSTER_SLOTS {
        if !defs_eq(slots[i], CLASSIC_SLOTS[i]) {
            return false;
        }
        i += 1;
    }
    true
}

const fn fmix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51afd7ed558ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ceb9fe1a85ec53);
    k ^ (k >> 33)
}

const fn hash_slots(slots: &[UnitDef; MAX_ROSTER_SLOTS]) -> u64 {
    let mut h = 0x9e3779b97f4a7c15u64;
    let mut i = 0;
    while i < MAX_ROSTER_SLOTS {
        let b = slots[i].to_bytes();
        let w = u64::from_le_bytes(b);
        h = (h ^ w.wrapping_add((i as u64).wrapping_mul(0x517cc1b727220a95)))
            .wrapping_mul(0x87c37b91114253d5)
            .rotate_left(31);
        i += 1;
    }
    fmix64(h ^ 0x6a09e667f3bcc909u64)
}

const fn lookup_display(def: UnitDef, u: Unit) -> (&'static str, char) {
    if defs_eq(def, CLASSIC_SERPENT) {
        return ("serpent", 'R');
    }
    let mut i = 0;
    while i < ADOPTED_CATALOG.len() {
        if defs_eq(def, ADOPTED_CATALOG[i].def)
            || defs_eq(def, CATALOG_SPELLS[i].def)
            || defs_eq(def, CATALOG_SPELLS_WAVE3[i].def)
        {
            return (ADOPTED_CATALOG[i].name, ADOPTED_CATALOG[i].ch);
        }
        i += 1;
    }
    (u.fallback_name(), u.fallback_ch())
}

// ── UnitTable & global append-only interner ───────────────────────────────────

/// Borrowed reference to an interned, immutable 26-unit roster table (`Copy`, 8 bytes).
pub type RosterRef = &'static UnitTable;

#[derive(Debug)]
pub struct UnitTable {
    pub stats: [UnitDef; NUM_UNITS],
    pub unit_stats: [UnitStats; NUM_UNITS],
    pub occupied_mask: u32,
    pub max_range: u8,
    pub has_non_necro_unsummon: bool,
    pub has_multi_attack: bool,
    pub has_blink: bool,
    pub hash64: u64,
    pub is_canonical_classic: bool,
}

impl PartialEq for UnitTable {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        ptr_eq(self, other) || (self.hash64 == other.hash64 && self.stats == other.stats)
    }
}

impl Eq for UnitTable {}

impl UnitTable {
    const fn build_from_slots(slots: [UnitDef; MAX_ROSTER_SLOTS]) -> Self {
        let mut stats = [UnitDef::EMPTY; NUM_UNITS];
        stats[0] = DEF_NECROMANCER;
        stats[1] = DEF_ZOMBIE;

        let mut unit_stats = [DEF_NECROMANCER.to_unit_stats_named("empty", '.'); NUM_UNITS];
        unit_stats[0] = DEF_NECROMANCER.to_unit_stats_named("necromancer", 'N');
        unit_stats[1] = DEF_ZOMBIE.to_unit_stats_named("zombie", 'Z');

        let mut occupied_mask: u32 = 0b11;
        let mut max_range: u8 = 1;
        let mut has_non_necro_unsummon = false;
        let mut has_multi_attack = false;
        let mut has_blink = false;

        let mut s = 0;
        while s < MAX_ROSTER_SLOTS {
            let d = slots[s];
            let idx = 2 + s;
            stats[idx] = d;
            if d.is_occupied() {
                occupied_mask |= 1u32 << idx;
                if d.range > max_range {
                    max_range = d.range;
                }
                if d.is_unsummon() {
                    has_non_necro_unsummon = true;
                }
                if d.is_multi_attack() {
                    has_multi_attack = true;
                }
                if d.is_blink() {
                    has_blink = true;
                }
                let (name, ch) = lookup_display(d, Unit(idx as u8));
                unit_stats[idx] = d.to_unit_stats_named(name, ch);
            } else {
                unit_stats[idx] = UnitDef::EMPTY.to_unit_stats_named("empty", '.');
            }
            s += 1;
        }

        let is_canonical_classic = slots_are_classic(&slots);
        let hash64 = hash_slots(&slots);

        Self {
            stats,
            unit_stats,
            occupied_mask,
            max_range,
            has_non_necro_unsummon,
            has_multi_attack,
            has_blink,
            hash64,
            is_canonical_classic,
        }
    }

    /// Intern a 24-slot roster into a `'static` [`RosterRef`].
    ///
    /// Canonical classic rosters return `&CLASSIC_UNIT_TABLE` immediately with zero locking.
    pub fn intern(slots: &[UnitDef; MAX_ROSTER_SLOTS]) -> RosterRef {
        if *slots == CLASSIC_SLOTS {
            return &CLASSIC_UNIT_TABLE;
        }
        static INTERNER: OnceLock<Mutex<HashMap<[UnitDef; MAX_ROSTER_SLOTS], RosterRef>>> =
            OnceLock::new();
        let map = INTERNER.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = map.lock().expect("roster interner lock poisoned");
        if let Some(&existing) = guard.get(slots) {
            return existing;
        }
        let leaked: RosterRef = Box::leak(Box::new(Self::build_from_slots(*slots)));
        guard.insert(*slots, leaked);
        leaked
    }

    /// Build and intern a roster from up to 24 unit definitions placed in slots `0..units.len()`.
    pub fn from_slice(units: &[UnitDef]) -> RosterRef {
        assert!(
            units.len() <= MAX_ROSTER_SLOTS,
            "roster has {} units, max is {MAX_ROSTER_SLOTS}",
            units.len()
        );
        let mut slots = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        slots[..units.len()].copy_from_slice(units);
        Self::intern(&slots)
    }

    /// Stats for a non-necromancer unit (`Zombie` or variable slot `0..23`).
    /// For Necromancers, always use `MinionsState::stats_for(side, u)`.
    #[inline]
    pub const fn non_necro_stats(&self, u: Unit) -> UnitStats {
        debug_assert!(u.0 != Unit::NECROMANCER.0);
        self.unit_stats[u.0 as usize]
    }

    /// Raw [`UnitDef`] for a non-necromancer unit (`Zombie` or variable slot `0..23`).
    /// For Necromancers, always use `MinionsState::unit_def_for(side, u)`.
    #[inline]
    pub const fn non_necro_def(&self, u: Unit) -> UnitDef {
        debug_assert!(u.0 != Unit::NECROMANCER.0);
        self.stats[u.0 as usize]
    }

    /// Raw [`UnitDef`] for variable roster slot `slot` (`0..MAX_ROSTER_SLOTS`).
    #[inline]
    pub const fn slot_def(&self, slot: u8) -> UnitDef {
        debug_assert!((slot as usize) < MAX_ROSTER_SLOTS);
        self.stats[2 + slot as usize]
    }

    #[inline]
    pub fn slots(&self) -> &[UnitDef; MAX_ROSTER_SLOTS] {
        self.stats[2..NUM_UNITS]
            .try_into()
            .expect("24 roster slots")
    }

    #[inline]
    pub const fn is_occupied(&self, u: Unit) -> bool {
        (u.0 as usize) < NUM_UNITS && (self.occupied_mask & (1u32 << u.0)) != 0
    }

    /// Availability bitmask granting Zombie plus every occupied roster slot.
    #[inline]
    pub const fn all_buyable_mask(&self) -> u32 {
        self.occupied_mask & !1u32
    }
}

/// Pre-interned canonical classic-4 unit table (`Necro`, `Zombie`, `Skeleton`, `Serpent`, `Warg`, `Ghost`).
pub static CLASSIC_UNIT_TABLE: UnitTable = UnitTable::build_from_slots(CLASSIC_SLOTS);

// ── Random unit generator (faithful port of minions-python/minions/rules/units.py) ──

/// Exact `fit_alpha(EXISTING_UNITS)` from `minions-python`.
pub const GEN_ALPHA: f64 = 0.065064337731;
pub const MAX_RANDOM_UNIT_REROLLS: usize = 50;
pub const NOVELTY_CANDIDATE_COUNT: usize = 10;
const UNIT_SIMILARITY_DISTANCE_FLOOR: f64 = 0.01;

#[inline]
pub fn unit_strike_range(u: UnitDef) -> i32 {
    i32::from(u.range) + if u.is_lumbering() { 0 } else { i32::from(u.speed) }
}

/// Exact port of `minions-python`'s `unit_power` (bit-exact with spell-less `ward=0`;
/// adds `(d - 1.0) * ward * 0.5` when `FLAG2_WARD` is set, matching `units.py:510`).
pub fn unit_power(u: UnitDef) -> f64 {
    let a = if u.is_unsummon() {
        f64::from(u.unsummon_count()) * 2.0
    } else {
        f64::from(u.attack_dmg)
    };
    let d = f64::from(u.defense);
    let s = f64::from(u.speed);
    let r = i32::from(u.range);
    let flurry = if u.is_flurry() { 1.0 } else { 0.0 };
    let spawn = if u.is_spawn() { 1.0 } else { 0.0 };
    let persistent = if u.is_persistent() { 1.0 } else { 0.0 };
    let blink = if u.is_blink() { 1.0 } else { 0.0 };
    let flying = if u.is_flying() { 1.0 } else { 0.0 };
    let lumbering = if u.is_lumbering() { 1.0 } else { 0.0 };
    let dur_term = if u.is_ward() {
        s + d + (d - 2.0) * persistent * 0.75 + (d - 1.0) * f64::from(u.ward()) * 0.5
    } else {
        s + d + (d - 2.0) * persistent * 0.75
    };
    let core = (1.5 * a + (a - 1.0) * flurry + (1.0 + spawn * 0.5) * dur_term).max(0.1);
    let base_power =
        core * 3.0_f64.powi(r) * (2.0_f64 + 0.5 * blink).powf(s * (1.0 - lumbering) + 0.5 * flying);
    let ts_mask = u.terrain_spawn_mask();
    if ts_mask != 0 {
        let n_ts = f64::from((ts_mask >> 4).count_ones());
        base_power * (1.0 + 0.05 * n_ts)
    } else {
        base_power
    }
}

#[inline]
fn price_expression(cost: i32, rebate: i32) -> i32 {
    cost * cost - rebate * rebate
}

#[inline]
fn unit_generation_turn(turn_number: u32) -> f64 {
    1.0 + f64::from(turn_number.saturating_sub(1)) / 2.0
}

#[inline]
fn unit_generation_power_multiplier(turn_number: u32) -> f64 {
    (2.0 - 0.05 * (unit_generation_turn(turn_number) - 1.0)).max(0.5)
}

#[inline]
fn unit_generation_progress(turn_number: u32) -> f64 {
    ((unit_generation_turn(turn_number) - 1.0) / 30.0).min(1.0)
}

#[inline]
fn random_unit_cost_reference(turn_number: u32) -> f64 {
    (8.0 + 0.8 * (unit_generation_turn(turn_number) - 1.0)).min(32.0)
}

#[inline]
fn lerp(start: f64, end: f64, progress: f64) -> f64 {
    start + (end - start) * progress
}

fn sample_stat<R: Rng + ?Sized>(
    rng: &mut R,
    progress: f64,
    early_lambda: f64,
    late_lambda: f64,
) -> u8 {
    let lambda = lerp(early_lambda, late_lambda, progress);
    // Avoid ln(0) when gen::<f64>() == 1.0 (gen is in [0, 1)).
    let u = (1.0 - rng.gen::<f64>()).max(f64::MIN_POSITIVE);
    let exp_val = -u.ln() / lambda;
    let raw = (1.0 + exp_val).floor() as i32;
    raw.clamp(1, 20) as u8
}

fn sample_weighted_1_to_3<R: Rng + ?Sized>(
    rng: &mut R,
    start: [f64; 3],
    end: [f64; 3],
    progress: f64,
) -> u8 {
    let roll: f64 = rng.gen();
    let mut total = 0.0;
    for i in 0..3 {
        total += lerp(start[i], end[i], progress);
        if roll <= total {
            return (i + 1) as u8;
        }
    }
    3
}

fn sample_normal<R: Rng + ?Sized>(rng: &mut R, mean: f64, std_dev: f64) -> f64 {
    let u1 = (1.0 - rng.gen::<f64>()).max(f64::MIN_POSITIVE);
    let u2: f64 = rng.gen();
    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
    mean + std_dev * z
}

fn greedy_refine_cost_rebate(cost: i32, rebate: i32, target: f64) -> (i32, i32) {
    let dist = |c: i32, r: i32| (f64::from(price_expression(c, r)) - target).abs();
    let mut cur = (cost, rebate);
    loop {
        let mut best = cur;
        let mut best_d = dist(cur.0, cur.1);
        for (nc, nr) in [
            (cur.0 + 1, cur.1),
            (cur.0 - 1, cur.1),
            (cur.0, cur.1 + 1),
            (cur.0, cur.1 - 1),
        ] {
            if (1..=255).contains(&nc) && nr >= 0 && nr < nc {
                let d = dist(nc, nr);
                if d < best_d {
                    best = (nc, nr);
                    best_d = d;
                }
            }
        }
        if best == cur {
            return cur;
        }
        cur = best;
    }
}

fn sample_cost_rebate<R: Rng + ?Sized>(target: f64, rng: &mut R) -> (u8, u8) {
    let ratio = sample_normal(rng, 2.0, 0.25).clamp(1.15, 2.8);
    let denom = (1.0 - 1.0 / (ratio * ratio)).max(0.05);
    let cost_float = (target.max(1.0) / denom).sqrt();
    let mut cost = (cost_float.round() as i32).clamp(1, 255);
    let mut rebate = (f64::from(cost) / ratio).round() as i32;
    rebate = rebate.clamp(0, cost - 1);
    if f64::from(price_expression(cost, rebate)) < target * 0.7 && cost < 255 {
        cost += 1;
    }
    let (c, r) = greedy_refine_cost_rebate(cost, rebate, target);
    (c.clamp(1, 255) as u8, r.clamp(0, c - 1) as u8)
}

/// Exact port of `random_unit_reroll_probability`.
pub fn random_unit_reroll_probability(cost: u8, rebate: u8, turn_number: u32) -> f64 {
    let pe = f64::from(price_expression(i32::from(cost), i32::from(rebate)));
    let reference = random_unit_cost_reference(turn_number);
    let ratio = (pe / reference).max(reference / pe);
    1.0 - (-0.5 * (ratio - 1.0) * (ratio - 1.0)).exp()
}

/// Exact port of `unit_design_similarity` (with `ward=0, terrain_spawn=()`).
pub fn unit_design_similarity(left: UnitDef, right: UnitDef) -> f64 {
    let strike_delta = f64::from(unit_strike_range(left) - unit_strike_range(right));
    let attack_delta = if left.is_unsummon() && right.is_unsummon() {
        if left.unsummon_count() == right.unsummon_count() {
            0.0
        } else {
            3.0
        }
    } else if !left.is_unsummon() && !right.is_unsummon() {
        let la = f64::from(left.attack_dmg).max(0.25).log2();
        let ra = f64::from(right.attack_dmg).max(0.25).log2();
        (la - ra).abs()
    } else {
        3.0
    };
    let ld = f64::from(left.defense).max(0.25);
    let rd = f64::from(right.defense).max(0.25);
    let defense_delta = (ld.log2() - rd.log2()).abs();

    let mut distance = 3.0 * strike_delta * strike_delta
        + 2.0 * attack_delta * attack_delta
        + 2.0 * defense_delta * defense_delta;

    let speed_delta = f64::from(i32::from(left.speed) - i32::from(right.speed));
    let range_delta = f64::from(i32::from(left.range) - i32::from(right.range));
    distance += 0.08 * (speed_delta * speed_delta + range_delta * range_delta);

    let kw_mask = |u: UnitDef| -> u8 {
        u8::from(u.is_spawn())
            | (u8::from(u.is_blink()) << 1)
            | (u8::from(u.is_flurry()) << 2)
            | (u8::from(u.is_flying()) << 3)
            | (u8::from(u.is_lumbering()) << 4)
    };
    let keyword_mismatches = f64::from((kw_mask(left) ^ kw_mask(right)).count_ones());
    distance += 0.08 * keyword_mismatches;

    if left.ward() != right.ward() {
        let ward_delta = f64::from(i32::from(left.ward()) - i32::from(right.ward()));
        distance += 0.06 * ward_delta * ward_delta;
    }

    let ts_diff = left.terrain_spawn_mask() ^ right.terrain_spawn_mask();
    if ts_diff != 0 {
        distance += 0.06 * f64::from((ts_diff >> 4).count_ones());
    }

    if left.is_persistent() != right.is_persistent() {
        let gmean = (ld * rd).sqrt();
        let pscale = (1.0 + gmean).log2();
        distance += 0.16 * pscale * pscale;
    }

    let denom = UNIT_SIMILARITY_DISTANCE_FLOOR + distance;
    1.0 / (denom * denom)
}

/// Choose the lowest-similarity candidate against `existing`, preserving order on exact ties.
pub fn select_least_similar_unit_design(candidates: &[UnitDef], existing: &[UnitDef]) -> UnitDef {
    assert!(
        !candidates.is_empty(),
        "at least one generated unit candidate is required"
    );
    if existing.is_empty() {
        return candidates[0];
    }
    let mut best = candidates[0];
    let mut best_sim = f64::INFINITY;
    let inv_n = 1.0 / (existing.len() as f64);
    for &cand in candidates {
        let sim: f64 = existing
            .iter()
            .map(|&ex| unit_design_similarity(cand, ex))
            .sum::<f64>()
            * inv_n;
        if sim < best_sim {
            best_sim = sim;
            best = cand;
        }
    }
    best
}

fn generate_random_unit_candidate<R: Rng + ?Sized>(rng: &mut R, turn_number: u32) -> UnitDef {
    let progress = unit_generation_progress(turn_number);
    let raw_attack = sample_stat(rng, progress, 0.75, 0.35);
    let defense = sample_stat(rng, progress, 0.70, 0.33);
    let speed = sample_weighted_1_to_3(rng, [0.72, 0.23, 0.05], [0.28, 0.42, 0.30], progress);
    let range = sample_weighted_1_to_3(rng, [0.82, 0.15, 0.03], [0.45, 0.35, 0.20], progress);

    let keyword_chance = lerp(0.08, 0.30, progress);
    let mut spawn = rng.gen::<f64>() < keyword_chance;
    let persistent = rng.gen::<f64>() < keyword_chance;
    let mut blink = rng.gen::<f64>() < keyword_chance;
    if spawn && blink {
        if rng.gen::<f64>() < 0.5 {
            blink = false;
        } else {
            spawn = false;
        }
    }
    let mut flurry = rng.gen::<f64>() < keyword_chance;
    let flying = rng.gen::<f64>() < keyword_chance;

    let mut lumbering_chance = lerp(0.30, 0.08, progress);
    if speed == 1 && range == 1 {
        lumbering_chance /= 2.0;
    }
    let lumbering = rng.gen::<f64>() < lumbering_chance;

    let special_attack_chance = lerp(0.10, 0.30, progress);
    // Exact `minions-python/minions/rules/units.py:1218-1223` logic: draw a fresh RNG
    // roll in the `else if` branch for `**` (never reuse the first roll).
    let stars: u8 = if raw_attack >= 3 && rng.gen::<f64>() < special_attack_chance {
        1
    } else if raw_attack >= 6 && flurry && rng.gen::<f64>() < special_attack_chance {
        2
    } else {
        0
    };
    if stars == 1 || (stars == 0 && raw_attack == 1) {
        flurry = false;
    }

    let make = |cost: u8, rebate: u8| {
        if stars > 0 {
            UnitDef::new_unsummon_k(
                cost, rebate, stars, defense, speed, range, lumbering, flying, persistent, spawn,
                blink,
            )
        } else {
            UnitDef::new(
                cost, rebate, raw_attack, defense, speed, range, lumbering, flying, persistent,
                spawn,
            )
            .with_keywords(flurry, blink)
        }
    };

    let draft = make(1, 0);
    let target = GEN_ALPHA * unit_power(draft) * unit_generation_power_multiplier(turn_number);
    let (cost, rebate) = sample_cost_rebate(target, rng);
    make(cost, rebate)
}

fn generate_accepted_random_unit_candidate<R: Rng + ?Sized>(
    rng: &mut R,
    turn_number: u32,
) -> UnitDef {
    let mut best_fallback: Option<(f64, UnitDef)> = None;
    for _ in 0..=MAX_RANDOM_UNIT_REROLLS {
        let candidate = generate_random_unit_candidate(rng, turn_number);
        let reroll_prob =
            random_unit_reroll_probability(candidate.cost, candidate.rebate, turn_number);
        if rng.gen::<f64>() >= reroll_prob {
            return candidate;
        }
        match best_fallback {
            Some((best_p, _)) if reroll_prob >= best_p => {}
            _ => best_fallback = Some((reroll_prob, candidate)),
        }
    }
    best_fallback.expect("at least one candidate tried").1
}

fn generate_accepted_random_unit_candidate_capped<R: Rng + ?Sized>(
    rng: &mut R,
    turn_number: u32,
    max_cost: u8,
) -> UnitDef {
    if max_cost == u8::MAX {
        return generate_accepted_random_unit_candidate(rng, turn_number);
    }
    let mut best: Option<UnitDef> = None;
    for _ in 0..8 {
        let candidate = generate_accepted_random_unit_candidate(rng, turn_number);
        if candidate.cost <= max_cost {
            return candidate;
        }
        if best.is_none_or(|b| candidate.cost < b.cost) {
            best = Some(candidate);
        }
    }
    for _ in 0..16 {
        let candidate = generate_accepted_random_unit_candidate(rng, 1);
        if candidate.cost <= max_cost {
            return candidate;
        }
        if best.is_none_or(|b| candidate.cost < b.cost) {
            best = Some(candidate);
        }
    }
    let mut fallback = best.expect("at least one candidate tried");
    let capped_cost = max_cost.max(1);
    if fallback.cost > capped_cost {
        fallback.cost = capped_cost;
        if fallback.rebate >= fallback.cost {
            fallback.rebate = fallback.cost - 1;
        }
    }
    fallback
}

/// Generate one accepted random unit with `cost <= max_cost` enforced on every novelty
/// candidate before [`select_least_similar_unit_design`].
pub fn generate_random_unit_capped<R: Rng + ?Sized>(
    rng: &mut R,
    turn_number: u32,
    existing: &[UnitDef],
    max_cost: u8,
) -> UnitDef {
    if existing.is_empty() {
        return generate_accepted_random_unit_candidate_capped(rng, turn_number, max_cost);
    }
    let mut candidates = [UnitDef::EMPTY; NOVELTY_CANDIDATE_COUNT];
    for c in candidates.iter_mut() {
        *c = generate_accepted_random_unit_candidate_capped(rng, turn_number, max_cost);
    }
    select_least_similar_unit_design(&candidates, existing)
}

/// Generate one accepted random unit, applying `NOVELTY_CANDIDATE_COUNT` novelty
/// filtering against `existing` when `existing` is non-empty.
pub fn generate_random_unit<R: Rng + ?Sized>(
    rng: &mut R,
    turn_number: u32,
    existing: &[UnitDef],
) -> UnitDef {
    generate_random_unit_capped(rng, turn_number, existing, u8::MAX)
}

fn generate_random_unit_candidate_spells<R: Rng + ?Sized>(
    rng: &mut R,
    turn_number: u32,
) -> UnitDef {
    let progress = unit_generation_progress(turn_number);
    let raw_attack = sample_stat(rng, progress, 0.75, 0.35);
    let defense = sample_stat(rng, progress, 0.70, 0.33);
    let speed = sample_weighted_1_to_3(rng, [0.72, 0.23, 0.05], [0.28, 0.42, 0.30], progress);
    let range = sample_weighted_1_to_3(rng, [0.82, 0.15, 0.03], [0.45, 0.35, 0.20], progress);

    let keyword_chance = lerp(0.08, 0.30, progress);
    let mut spawn = rng.gen::<f64>() < keyword_chance;
    let persistent = rng.gen::<f64>() < keyword_chance;
    let mut blink = rng.gen::<f64>() < keyword_chance;
    if spawn && blink {
        if rng.gen::<f64>() < 0.5 {
            blink = false;
        } else {
            spawn = false;
        }
    }
    let mut flurry = rng.gen::<f64>() < keyword_chance;
    // Exact `minions-python/minions/rules/units.py:1206` ward roll (gated on `spells_enabled`).
    let ward = rng.gen::<f64>() < keyword_chance;
    let flying = rng.gen::<f64>() < keyword_chance;

    let mut lumbering_chance = lerp(0.30, 0.08, progress);
    if speed == 1 && range == 1 {
        lumbering_chance /= 2.0;
    }
    let lumbering = rng.gen::<f64>() < lumbering_chance;

    let special_attack_chance = lerp(0.10, 0.30, progress);
    let stars: u8 = if raw_attack >= 3 && rng.gen::<f64>() < special_attack_chance {
        1
    } else if raw_attack >= 6 && flurry && rng.gen::<f64>() < special_attack_chance {
        2
    } else {
        0
    };
    if stars == 1 || (stars == 0 && raw_attack == 1) {
        flurry = false;
    }

    let make = |cost: u8, rebate: u8| {
        let def = if stars > 0 {
            UnitDef::new_unsummon_k(
                cost, rebate, stars, defense, speed, range, lumbering, flying, persistent, spawn,
                blink,
            )
        } else {
            UnitDef::new(
                cost, rebate, raw_attack, defense, speed, range, lumbering, flying, persistent,
                spawn,
            )
            .with_keywords(flurry, blink)
        };
        def.with_ward(ward)
    };

    let draft = make(1, 0);
    let target = GEN_ALPHA * unit_power(draft) * unit_generation_power_multiplier(turn_number);
    let (cost, rebate) = sample_cost_rebate(target, rng);
    make(cost, rebate)
}

fn generate_accepted_random_unit_candidate_spells<R: Rng + ?Sized>(
    rng: &mut R,
    turn_number: u32,
) -> UnitDef {
    let mut best_fallback: Option<(f64, UnitDef)> = None;
    for _ in 0..=MAX_RANDOM_UNIT_REROLLS {
        let candidate = generate_random_unit_candidate_spells(rng, turn_number);
        let reroll_prob =
            random_unit_reroll_probability(candidate.cost, candidate.rebate, turn_number);
        if rng.gen::<f64>() >= reroll_prob {
            return candidate;
        }
        match best_fallback {
            Some((best_p, _)) if reroll_prob >= best_p => {}
            _ => best_fallback = Some((reroll_prob, candidate)),
        }
    }
    best_fallback.expect("at least one candidate tried").1
}

fn generate_accepted_random_unit_candidate_capped_spells<R: Rng + ?Sized>(
    rng: &mut R,
    turn_number: u32,
    max_cost: u8,
) -> UnitDef {
    if max_cost == u8::MAX {
        return generate_accepted_random_unit_candidate_spells(rng, turn_number);
    }
    let mut best: Option<UnitDef> = None;
    for _ in 0..8 {
        let candidate = generate_accepted_random_unit_candidate_spells(rng, turn_number);
        if candidate.cost <= max_cost {
            return candidate;
        }
        if best.is_none_or(|b| candidate.cost < b.cost) {
            best = Some(candidate);
        }
    }
    for _ in 0..16 {
        let candidate = generate_accepted_random_unit_candidate_spells(rng, 1);
        if candidate.cost <= max_cost {
            return candidate;
        }
        if best.is_none_or(|b| candidate.cost < b.cost) {
            best = Some(candidate);
        }
    }
    let mut fallback = best.expect("at least one candidate tried");
    let capped_cost = max_cost.max(1);
    if fallback.cost > capped_cost {
        fallback.cost = capped_cost;
        if fallback.rebate >= fallback.cost {
            fallback.rebate = fallback.cost - 1;
        }
    }
    fallback
}

/// Spell-Era random unit generator with `ward` roll (`units.py:1206`) and `cost <= max_cost`.
/// Strictly separate from [`generate_random_unit_capped`] so spell-less RNG stays bit-exact.
pub fn generate_random_unit_capped_spells<R: Rng + ?Sized>(
    rng: &mut R,
    turn_number: u32,
    existing: &[UnitDef],
    max_cost: u8,
) -> UnitDef {
    if existing.is_empty() {
        return generate_accepted_random_unit_candidate_capped_spells(rng, turn_number, max_cost);
    }
    let mut candidates = [UnitDef::EMPTY; NOVELTY_CANDIDATE_COUNT];
    for c in candidates.iter_mut() {
        *c = generate_accepted_random_unit_candidate_capped_spells(rng, turn_number, max_cost);
    }
    select_least_similar_unit_design(&candidates, existing)
}

/// Spell-Era random unit generator with `ward` roll (`units.py:1206`), strictly gated on `spells_enabled`.
pub fn generate_random_unit_spells<R: Rng + ?Sized>(
    rng: &mut R,
    turn_number: u32,
    existing: &[UnitDef],
) -> UnitDef {
    generate_random_unit_capped_spells(rng, turn_number, existing, u8::MAX)
}

/// Spell-Era roster sampler using [`CATALOG_SPELLS`] and [`generate_random_unit_capped_spells`]
/// (`spells_enabled == true`), keeping [`sample_roster`] 100% bit-exact for spell-less games.
pub fn sample_roster_spells<R: Rng + ?Sized>(
    rng: &mut R,
    kind: RosterKind,
) -> (RosterRef, [u32; 2]) {
    match kind {
        RosterKind::Catalog => {
            let k = rng.gen_range(4..=12usize);
            let mut pool: Vec<UnitDef> = CATALOG_SPELLS.iter().map(|e| e.def).collect();
            shuffle_slice(rng, &mut pool);
            pool.truncate(k);
            pool.sort_by(|a, b| {
                unit_power(*a)
                    .total_cmp(&unit_power(*b))
                    .then_with(|| a.cost.cmp(&b.cost))
            });
            let (roster, assigned) = place_shuffled(rng, &pool);
            let avail = sample_avail_stratified(rng, &assigned);
            (roster, avail)
        }
        RosterKind::Random => {
            let r: f64 = rng.gen();
            let k = if r < 0.80 {
                rng.gen_range(4..=10usize)
            } else if r < 0.90 {
                rng.gen_range(2..=3usize)
            } else {
                rng.gen_range(11..=12usize)
            };
            let base_turn = rng.gen_range(1..=24u32);
            let mut chosen = Vec::with_capacity(k);
            for _ in 0..k {
                let turn_number = rng.gen_range(base_turn..=(base_turn + 6).min(30));
                let u = generate_random_unit_capped_spells(rng, turn_number, &chosen, 8);
                chosen.push(u);
            }
            chosen.sort_by(|a, b| {
                unit_power(*a)
                    .total_cmp(&unit_power(*b))
                    .then_with(|| a.cost.cmp(&b.cost))
            });
            let (roster, assigned) = place_shuffled(rng, &chosen);
            let avail = sample_avail_stratified(rng, &assigned);
            (roster, avail)
        }
        _ => {
            let (roster, avail) = sample_roster(rng, kind);
            let mut slots = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
            let mut upgraded = false;
            for (i, dst) in slots.iter_mut().enumerate() {
                let d = roster.stats[2 + i];
                if d == CLASSIC_GHOST || d == CAT_GARGOYLE || d == CAT_HORROR {
                    *dst = d.with_ward(true);
                    upgraded = true;
                } else {
                    *dst = d;
                }
            }
            if upgraded {
                (UnitTable::intern(&slots), avail)
            } else {
                (roster, avail)
            }
        }
    }
}

fn generate_random_unit_candidate_spells_wave3<R: Rng + ?Sized>(
    rng: &mut R,
    turn_number: u32,
) -> UnitDef {
    let progress = unit_generation_progress(turn_number);
    let raw_attack = sample_stat(rng, progress, 0.75, 0.35);
    let defense = sample_stat(rng, progress, 0.70, 0.33);
    let speed = sample_weighted_1_to_3(rng, [0.72, 0.23, 0.05], [0.28, 0.42, 0.30], progress);
    let range = sample_weighted_1_to_3(rng, [0.82, 0.15, 0.03], [0.45, 0.35, 0.20], progress);

    let keyword_chance = lerp(0.08, 0.30, progress);
    let terrain_chance = lerp(0.03, 0.18, progress);
    let mut spawn = rng.gen::<f64>() < keyword_chance;
    let persistent = rng.gen::<f64>() < keyword_chance;
    let mut blink = rng.gen::<f64>() < keyword_chance;
    if spawn && blink {
        if rng.gen::<f64>() < 0.5 {
            blink = false;
        } else {
            spawn = false;
        }
    }
    let mut flurry = rng.gen::<f64>() < keyword_chance;
    let ward = rng.gen::<f64>() < keyword_chance;
    let flying = rng.gen::<f64>() < keyword_chance;

    let mut lumbering_chance = lerp(0.30, 0.08, progress);
    if speed == 1 && range == 1 {
        lumbering_chance /= 2.0;
    }
    let lumbering = rng.gen::<f64>() < lumbering_chance;

    // Exact `minions-python/minions/rules/units.py:1212-1216` terrain_spawn roll.
    let terrain_mask = if rng.gen::<f64>() < terrain_chance {
        TerrainKind::ALL[rng.gen_range(0..NUM_TERRAINS)].flag2_bit()
    } else {
        0
    };

    let special_attack_chance = lerp(0.10, 0.30, progress);
    let stars: u8 = if raw_attack >= 3 && rng.gen::<f64>() < special_attack_chance {
        1
    } else if raw_attack >= 6 && flurry && rng.gen::<f64>() < special_attack_chance {
        2
    } else {
        0
    };
    if stars == 1 || (stars == 0 && raw_attack == 1) {
        flurry = false;
    }

    let make = |cost: u8, rebate: u8| {
        let def = if stars > 0 {
            UnitDef::new_unsummon_k(
                cost, rebate, stars, defense, speed, range, lumbering, flying, persistent, spawn,
                blink,
            )
        } else {
            UnitDef::new(
                cost, rebate, raw_attack, defense, speed, range, lumbering, flying, persistent,
                spawn,
            )
            .with_keywords(flurry, blink)
        };
        def.with_ward(ward).with_terrain_mask(terrain_mask)
    };

    let draft = make(1, 0);
    let target = GEN_ALPHA * unit_power(draft) * unit_generation_power_multiplier(turn_number);
    let (cost, rebate) = sample_cost_rebate(target, rng);
    make(cost, rebate)
}

fn generate_accepted_random_unit_candidate_spells_wave3<R: Rng + ?Sized>(
    rng: &mut R,
    turn_number: u32,
) -> UnitDef {
    let mut best_fallback: Option<(f64, UnitDef)> = None;
    for _ in 0..=MAX_RANDOM_UNIT_REROLLS {
        let candidate = generate_random_unit_candidate_spells_wave3(rng, turn_number);
        let reroll_prob =
            random_unit_reroll_probability(candidate.cost, candidate.rebate, turn_number);
        if rng.gen::<f64>() >= reroll_prob {
            return candidate;
        }
        match best_fallback {
            Some((best_p, _)) if reroll_prob >= best_p => {}
            _ => best_fallback = Some((reroll_prob, candidate)),
        }
    }
    best_fallback.expect("at least one candidate tried").1
}

fn generate_accepted_random_unit_candidate_capped_spells_wave3<R: Rng + ?Sized>(
    rng: &mut R,
    turn_number: u32,
    max_cost: u8,
) -> UnitDef {
    if max_cost == u8::MAX {
        return generate_accepted_random_unit_candidate_spells_wave3(rng, turn_number);
    }
    let mut best: Option<UnitDef> = None;
    for _ in 0..8 {
        let candidate = generate_accepted_random_unit_candidate_spells_wave3(rng, turn_number);
        if candidate.cost <= max_cost {
            return candidate;
        }
        if best.is_none_or(|b| candidate.cost < b.cost) {
            best = Some(candidate);
        }
    }
    for _ in 0..16 {
        let candidate = generate_accepted_random_unit_candidate_spells_wave3(rng, 1);
        if candidate.cost <= max_cost {
            return candidate;
        }
        if best.is_none_or(|b| candidate.cost < b.cost) {
            best = Some(candidate);
        }
    }
    let mut fallback = best.expect("at least one candidate tried");
    let capped_cost = max_cost.max(1);
    if fallback.cost > capped_cost {
        fallback.cost = capped_cost;
        if fallback.rebate >= fallback.cost {
            fallback.rebate = fallback.cost - 1;
        }
    }
    fallback
}

/// Wave-3+ Spell-Era random unit generator with `ward` + `terrain_spawn` rolls
/// (`units.py:1196, 1206, 1212-1216`) and `cost <= max_cost`.
pub fn generate_random_unit_capped_spells_wave3<R: Rng + ?Sized>(
    rng: &mut R,
    turn_number: u32,
    existing: &[UnitDef],
    max_cost: u8,
) -> UnitDef {
    if existing.is_empty() {
        return generate_accepted_random_unit_candidate_capped_spells_wave3(
            rng,
            turn_number,
            max_cost,
        );
    }
    let mut candidates = [UnitDef::EMPTY; NOVELTY_CANDIDATE_COUNT];
    for c in candidates.iter_mut() {
        *c = generate_accepted_random_unit_candidate_capped_spells_wave3(
            rng,
            turn_number,
            max_cost,
        );
    }
    select_least_similar_unit_design(&candidates, existing)
}

/// Wave-3+ Spell-Era random unit generator with `ward` + `terrain_spawn` rolls.
pub fn generate_random_unit_spells_wave3<R: Rng + ?Sized>(
    rng: &mut R,
    turn_number: u32,
    existing: &[UnitDef],
) -> UnitDef {
    generate_random_unit_capped_spells_wave3(rng, turn_number, existing, u8::MAX)
}

/// Wave-3+ Spell-Era roster sampler using [`CATALOG_SPELLS_WAVE3`] and
/// [`generate_random_unit_capped_spells_wave3`], upgrading classic/techline
/// `ghost`/`haunt`/`void`/`cerberus` with native `terrain_spawn` bits without
/// mutating `CLASSIC_GHOST` or Wave 1/2 rosters.
pub fn sample_roster_spells_wave3<R: Rng + ?Sized>(
    rng: &mut R,
    kind: RosterKind,
) -> (RosterRef, [u32; 2]) {
    match kind {
        RosterKind::Catalog => {
            let k = rng.gen_range(4..=12usize);
            let mut pool: Vec<UnitDef> = CATALOG_SPELLS_WAVE3.iter().map(|e| e.def).collect();
            shuffle_slice(rng, &mut pool);
            pool.truncate(k);
            pool.sort_by(|a, b| {
                unit_power(*a)
                    .total_cmp(&unit_power(*b))
                    .then_with(|| a.cost.cmp(&b.cost))
            });
            let (roster, assigned) = place_shuffled(rng, &pool);
            let avail = sample_avail_stratified(rng, &assigned);
            (roster, avail)
        }
        RosterKind::Random => {
            let r: f64 = rng.gen();
            let k = if r < 0.80 {
                rng.gen_range(4..=10usize)
            } else if r < 0.90 {
                rng.gen_range(2..=3usize)
            } else {
                rng.gen_range(11..=12usize)
            };
            let base_turn = rng.gen_range(1..=24u32);
            let mut chosen = Vec::with_capacity(k);
            for _ in 0..k {
                let turn_number = rng.gen_range(base_turn..=(base_turn + 6).min(30));
                let u = generate_random_unit_capped_spells_wave3(rng, turn_number, &chosen, 8);
                chosen.push(u);
            }
            chosen.sort_by(|a, b| {
                unit_power(*a)
                    .total_cmp(&unit_power(*b))
                    .then_with(|| a.cost.cmp(&b.cost))
            });
            let (roster, assigned) = place_shuffled(rng, &chosen);
            let avail = sample_avail_stratified(rng, &assigned);
            (roster, avail)
        }
        _ => {
            let (roster, avail) = sample_roster(rng, kind);
            let mut slots = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
            let mut upgraded = false;
            for (i, dst) in slots.iter_mut().enumerate() {
                let d = roster.stats[2 + i];
                let up = if d == CLASSIC_GHOST {
                    d.with_ward(true).with_terrain(TerrainKind::Flood)
                } else if d == CAT_GARGOYLE || d == CAT_HORROR {
                    d.with_ward(true)
                } else if d == CAT_HAUNT {
                    d.with_terrain(TerrainKind::Earthquake)
                } else if d == CAT_VOID {
                    d.with_terrain(TerrainKind::Whirlwind)
                } else if d == CAT_CERBERUS {
                    d.with_terrain(TerrainKind::Firestorm)
                } else {
                    d
                };
                if up != d {
                    upgraded = true;
                }
                *dst = up;
            }
            if upgraded {
                (UnitTable::intern(&slots), avail)
            } else {
                (roster, avail)
            }
        }
    }
}

/// Wave-aware roster sampler:
/// - `spells_wave == 0`: spell-less [`sample_roster`]
/// - `spells_wave in 1..=2`: Wave 1/2 [`sample_roster_spells`] (`ward`)
/// - `spells_wave >= 3`: Wave 3+ [`sample_roster_spells_wave3`] (`ward` + `terrain_spawn`)
pub fn sample_roster_for_wave<R: Rng + ?Sized>(
    rng: &mut R,
    kind: RosterKind,
    spells_wave: u8,
) -> (RosterRef, [u32; 2]) {
    if spells_wave >= 3 {
        sample_roster_spells_wave3(rng, kind)
    } else if spells_wave >= 1 {
        sample_roster_spells(rng, kind)
    } else {
        sample_roster(rng, kind)
    }
}

// ── Roster sampling (#1228 §5, #1375 §1) ─────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RosterKind {
    Classic,
    Asym4,
    Catalog,
    Random,
    TechlineVar,
}

/// Canonical classic-4 roster (`K, R, W, G` in slots `0..4`, symmetric `CLASSIC_AVAIL`).
#[inline]
pub fn classic_roster() -> (RosterRef, [u32; 2]) {
    (&CLASSIC_UNIT_TABLE, [CLASSIC_AVAIL, CLASSIC_AVAIL])
}

/// Canonical asymmetric classic-4 eval roster: P0 gets `Z + K + W`, P1 gets `Z + R + G`.
#[inline]
pub fn asym4_kw_vs_rg_roster() -> (RosterRef, [u32; 2]) {
    let p0 = (1u32 << Unit::ZOMBIE.0) | (1u32 << Unit::SKELETON.0) | (1u32 << Unit::WARG.0);
    let p1 = (1u32 << Unit::ZOMBIE.0) | (1u32 << Unit::SERPENT.0) | (1u32 << Unit::GHOST.0);
    (&CLASSIC_UNIT_TABLE, [p0, p1])
}

fn shuffle_slice<T, R: Rng + ?Sized>(rng: &mut R, slice: &mut [T]) {
    let n = slice.len();
    for i in (1..n).rev() {
        let j = rng.gen_range(0..=i);
        slice.swap(i, j);
    }
}

/// Place `units` into `units.len()` uniformly shuffled slots in `0..MAX_ROSTER_SLOTS`,
/// returning `(interned_roster, slot_unit_ids)` where `slot_unit_ids[i]` is the `Unit`
/// assigned to `units[i]`.
fn place_shuffled<R: Rng + ?Sized>(
    rng: &mut R,
    units: &[UnitDef],
) -> (RosterRef, Vec<Unit>) {
    let mut perm = [0u8; MAX_ROSTER_SLOTS];
    for (i, p) in perm.iter_mut().enumerate() {
        *p = i as u8;
    }
    shuffle_slice(rng, &mut perm);

    let mut slots = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
    let mut assigned = Vec::with_capacity(units.len());
    for (i, &def) in units.iter().enumerate() {
        let s = perm[i];
        slots[s as usize] = def;
        assigned.push(Unit::slot(s));
    }
    (UnitTable::intern(&slots), assigned)
}

/// Assign symmetric or asymmetric (`both:0.45, P0:0.225, P1:0.225, neither:0.10`)
/// availability across `assigned` units, guaranteeing `>= 2` buyable units per side
/// (including Zombie).
fn sample_avail<R: Rng + ?Sized>(
    rng: &mut R,
    assigned: &[Unit],
    symmetric: bool,
) -> [u32; 2] {
    let mut avail = [1u32 << Unit::ZOMBIE.0; 2];
    if symmetric {
        for &u in assigned {
            avail[0] |= 1u32 << u.0;
            avail[1] |= 1u32 << u.0;
        }
        return avail;
    }

    for &u in assigned {
        let roll: f64 = rng.gen();
        let bit = 1u32 << u.0;
        if roll < 0.45 {
            avail[0] |= bit;
            avail[1] |= bit;
        } else if roll < 0.675 {
            avail[0] |= bit;
        } else if roll < 0.90 {
            avail[1] |= bit;
        }
    }

    // Enforce >= 2 buyable units per side (Zombie + at least 1 roster slot).
    for side in 0..2 {
        while avail[side].count_ones() < 2 && !assigned.is_empty() {
            let pick = assigned[rng.gen_range(0..assigned.len())];
            avail[side] |= 1u32 << pick.0;
        }
    }
    avail
}

/// Assign balanced `(P0, P1)` availability across `assigned` (which MUST be sorted ascending
/// by strength: `tier` for `TechlineVar`, `unit_power` for `Random`/`Catalog`).
///
/// Modes:
/// - `35%` symmetric (all `k` units to both sides);
/// - `40%` disjoint stratified split (top-down pairing `(i-2, i-1)` with fair coin, odd weakest
///   leftover `assigned[0]` to random side);
/// - `25%` copycat-style mixed (`1..=3` shared units + top-down pairwise split on remaining).
///
/// Guarantees `0` wasted `neither` slots, `|n_0 - n_1| <= 1`, `>= 2` buyable/side (for `k >= 2`),
/// and top-2 units are never same-side exclusive.
pub fn sample_avail_stratified<R: Rng + ?Sized>(rng: &mut R, assigned: &[Unit]) -> [u32; 2] {
    let mut avail = [1u32 << Unit::ZOMBIE.0; 2];
    let k = assigned.len();
    if k == 0 {
        return avail;
    }
    let mode: f64 = rng.gen();
    if mode < 0.35 || k <= 1 {
        for &u in assigned {
            let bit = 1u32 << u.0;
            avail[0] |= bit;
            avail[1] |= bit;
        }
        return avail;
    }
    let split_top_down = |rng: &mut R, slice: &[Unit], avail: &mut [u32; 2]| {
        let mut i = slice.len();
        while i >= 2 {
            i -= 2;
            let b0 = 1u32 << slice[i].0;
            let b1 = 1u32 << slice[i + 1].0;
            if rng.gen_bool(0.5) {
                avail[0] |= b0;
                avail[1] |= b1;
            } else {
                avail[0] |= b1;
                avail[1] |= b0;
            }
        }
        if i == 1 {
            let side = usize::from(rng.gen_bool(0.5));
            avail[side] |= 1u32 << slice[0].0;
        }
    };
    if mode < 0.75 || k == 2 {
        split_top_down(rng, assigned, &mut avail);
        return avail;
    }
    let max_s = 3usize.min(k - 2);
    let s = rng.gen_range(1..=max_s);
    let mut idxs: Vec<usize> = (0..k).collect();
    shuffle_slice(rng, &mut idxs);
    let mut is_shared = vec![false; k];
    for &idx in &idxs[..s] {
        is_shared[idx] = true;
        let bit = 1u32 << assigned[idx].0;
        avail[0] |= bit;
        avail[1] |= bit;
    }
    let rem: Vec<Unit> = (0..k)
        .filter(|&i| !is_shared[i])
        .map(|i| assigned[i])
        .collect();
    split_top_down(rng, &rem, &mut avail);
    avail
}

/// Sample a `(RosterRef, [u32; 2])` according to `#1228 §5` and `#1375 §1`.
pub fn sample_roster<R: Rng + ?Sized>(rng: &mut R, kind: RosterKind) -> (RosterRef, [u32; 2]) {
    match kind {
        RosterKind::Classic => {
            if rng.gen_bool(0.5) {
                return classic_roster();
            }
            let units = [
                CLASSIC_SKELETON,
                CLASSIC_SERPENT,
                CLASSIC_WARG,
                CLASSIC_GHOST,
            ];
            let (roster, assigned) = place_shuffled(rng, &units);
            let avail = sample_avail(rng, &assigned, true);
            (roster, avail)
        }
        RosterKind::Asym4 => {
            let mut units = [
                CLASSIC_SKELETON,
                CLASSIC_SERPENT,
                CLASSIC_WARG,
                CLASSIC_GHOST,
            ];
            // 50% canonical K+W vs R+G split (random side order), 50% random 2v2 split.
            if rng.gen_bool(0.5) {
                if rng.gen_bool(0.5) {
                    units = [CLASSIC_SKELETON, CLASSIC_WARG, CLASSIC_SERPENT, CLASSIC_GHOST];
                } else {
                    units = [CLASSIC_SERPENT, CLASSIC_GHOST, CLASSIC_SKELETON, CLASSIC_WARG];
                }
            } else {
                shuffle_slice(rng, &mut units);
            }
            let (roster, assigned) = place_shuffled(rng, &units);
            let p0 = (1u32 << Unit::ZOMBIE.0) | (1u32 << assigned[0].0) | (1u32 << assigned[1].0);
            let p1 = (1u32 << Unit::ZOMBIE.0) | (1u32 << assigned[2].0) | (1u32 << assigned[3].0);
            (roster, [p0, p1])
        }
        RosterKind::Catalog => {
            let k = rng.gen_range(4..=12usize);
            let mut pool: Vec<UnitDef> = ADOPTED_CATALOG.iter().map(|e| e.def).collect();
            shuffle_slice(rng, &mut pool);
            pool.truncate(k);
            pool.sort_by(|a, b| {
                unit_power(*a)
                    .total_cmp(&unit_power(*b))
                    .then_with(|| a.cost.cmp(&b.cost))
            });
            let (roster, assigned) = place_shuffled(rng, &pool);
            let avail = sample_avail_stratified(rng, &assigned);
            (roster, avail)
        }
        RosterKind::Random => {
            // k in 2..=12: 80% 4..=10, 10% 2..=3, 10% 11..=12.
            let r: f64 = rng.gen();
            let k = if r < 0.80 {
                rng.gen_range(4..=10usize)
            } else if r < 0.90 {
                rng.gen_range(2..=3usize)
            } else {
                rng.gen_range(11..=12usize)
            };

            let base_turn = rng.gen_range(1..=24u32);
            let mut chosen = Vec::with_capacity(k);
            for _ in 0..k {
                let turn_number = rng.gen_range(base_turn..=(base_turn + 6).min(30));
                let u = generate_random_unit_capped(rng, turn_number, &chosen, 8);
                chosen.push(u);
            }
            chosen.sort_by(|a, b| {
                unit_power(*a)
                    .total_cmp(&unit_power(*b))
                    .then_with(|| a.cost.cmp(&b.cost))
            });

            let (roster, assigned) = place_shuffled(rng, &chosen);
            let avail = sample_avail_stratified(rng, &assigned);
            (roster, avail)
        }
        RosterKind::TechlineVar => {
            let regime: f64 = rng.gen();
            let (mut k, a, b) = if regime < 0.30 {
                // Regime A — Early Prefix (30%): k in 4..=7, [0..=min(k + 0..=2, 9)].
                let k = rng.gen_range(4..=7usize);
                let b = (k + rng.gen_range(0..=2usize)).min(9);
                (k, 0usize, b)
            } else if regime < 0.72 {
                // Regime B — Mid Prefix / Sliding Window (42%): k in 5..=10, never hits 17..=18.
                let k = rng.gen_range(5..=10usize);
                if rng.gen_bool(0.5) {
                    let b = (k + rng.gen_range(1..=4usize)).min(15);
                    (k, 0usize, b)
                } else {
                    let mut a = rng.gen_range(2..=6usize);
                    let b = (a + k - 1 + rng.gen_range(0..=2usize)).min(16);
                    if b + 1 < a + k {
                        a = (b + 1).saturating_sub(k);
                    }
                    (k, a, b)
                }
            } else {
                // Regime C — Endgame Boss Window (28%): k in 4..=8, strictly in 10..=18,
                // guaranteeing >= 2 peers with tier >= 12.
                let k = rng.gen_range(4..=8usize);
                let b = rng.gen_range(16..=18usize);
                let span = k + rng.gen_range(0..=2usize);
                let a = (b + 1).saturating_sub(span).max(10);
                (k, a, b)
            };
            let window_len = b + 1 - a;
            if k > window_len {
                k = window_len;
            }
            let mut tiers: Vec<usize> = (a..=b).collect();
            shuffle_slice(rng, &mut tiers);
            tiers.truncate(k);

            let mut picked: Vec<(u8, UnitDef)> = tiers
                .into_iter()
                .map(|t| {
                    let entry = &TECHLINE_UNITS[t];
                    let def = if rng.gen_bool(0.5) {
                        entry.base
                    } else {
                        entry.variants[rng.gen_range(0..entry.variants.len())]
                    };
                    (entry.tier, def)
                })
                .collect();

            // Optional Base-Extra Cameo (15%): replace 1 slot with a tier-eligible extra.
            if rng.gen_bool(0.15) {
                let eligible: Vec<usize> = BASE_EXTRA_UNITS
                    .iter()
                    .enumerate()
                    .filter(|&(_, &(etier, _, _))| (a as u8..=b as u8).contains(&etier))
                    .map(|(idx, _)| idx)
                    .collect();
                if !eligible.is_empty() {
                    let &(etier, ebase, evariants) =
                        &BASE_EXTRA_UNITS[eligible[rng.gen_range(0..eligible.len())]];
                    let edef = if rng.gen_bool(0.5) {
                        ebase
                    } else {
                        evariants[rng.gen_range(0..evariants.len())]
                    };
                    let rep_idx = rng.gen_range(0..picked.len());
                    picked[rep_idx] = (etier, edef);
                }
            }

            picked.sort_by(|x, y| {
                x.0.cmp(&y.0)
                    .then_with(|| unit_power(x.1).total_cmp(&unit_power(y.1)))
            });
            let units: Vec<UnitDef> = picked.into_iter().map(|(_, d)| d).collect();
            let (roster, assigned) = place_shuffled(rng, &units);
            let avail = sample_avail_stratified(rng, &assigned);
            (roster, avail)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::mem::size_of;
    use std::ptr::eq as ptr_eq;

    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::{
        asym4_kw_vs_rg_roster, classic_roster, generate_random_unit, generate_random_unit_capped,
        generate_random_unit_spells, generate_random_unit_spells_wave3, price_expression,
        sample_avail_stratified, sample_necros, sample_roster, sample_roster_spells,
        sample_roster_spells_wave3, select_least_similar_unit_design, unit_design_similarity,
        unit_power, Attack, NecroKind, NecroSpec, RosterKind, TerrainKind, Unit, UnitDef,
        UnitTable, ADOPTED_CATALOG, ADV_NECROS_FULL, ALL_ADV_NECROS_WAVE1_MASK,
        ALL_ADV_NECROS_WAVE3_MASK, BASE_EXTRA_UNITS, CATALOG_SPELLS, CATALOG_SPELLS_WAVE3,
        CAT_CERBERUS, CAT_GARGOYLE, CAT_HAUNT, CAT_HORROR, CAT_SORCERER, CAT_VOID, CAT_WIGHT,
        CLASSIC_AVAIL, CLASSIC_GHOST, CLASSIC_SERPENT, CLASSIC_SKELETON, CLASSIC_UNIT_TABLE,
        CLASSIC_WARG, DEF_NECROMANCER, DEF_ZOMBIE, D_UNIT, D_UNIT_SPELLS, D_UNIT_SPELLS_W3,
        FLAG2_BLINK, FLAG2_FLURRY, FLAG2_INF_MANA, FLAG2_TERRAIN_EARTHQUAKE,
        FLAG2_TERRAIN_FIRESTORM, FLAG2_TERRAIN_FLOOD, FLAG2_TERRAIN_MASK, FLAG2_TERRAIN_WHIRLWIND,
        FLAG2_WARD, FLAG_FLYING, FLAG_LUMBERING, FLAG_NECRO, FLAG_OCCUPIED, FLAG_PERSISTENT,
        FLAG_SPAWN, FLAG_UNSUMMON, MAX_ROSTER_SLOTS, NECRO_ARCANE, NECRO_BASE_FLAGS, NECRO_BASIC,
        NECRO_CATALOG, NECRO_DEADLY, NECRO_FLURRY, NECRO_MANA, NECRO_MOUNTED, NECRO_RANGED,
        NECRO_TERRAIN, NECRO_ZOMBIE, NUM_BUYABLE, NUM_UNITS, N_ADV_NECROS_FULL, TECHLINE_UNITS,
    };

    #[test]
    fn unit_def_layout_flags_bytes_and_stat_vec() {
        assert_eq!(size_of::<UnitDef>(), 8);
        assert_eq!(MAX_ROSTER_SLOTS, 24);
        assert_eq!(NUM_UNITS, 26);
        assert_eq!(NUM_BUYABLE, 25);
        assert_eq!(D_UNIT, 15);

        // Verify exact MLRS flag bits (b0..b6, b7=0).
        assert_eq!(
            DEF_NECROMANCER.flags,
            FLAG_NECRO | FLAG_PERSISTENT | FLAG_SPAWN | FLAG_UNSUMMON | FLAG_OCCUPIED
        );
        assert_eq!(DEF_NECROMANCER.defense, 7);
        assert_eq!(
            DEF_ZOMBIE.flags,
            FLAG_LUMBERING | FLAG_SPAWN | FLAG_OCCUPIED
        );
        assert_eq!(
            CLASSIC_SKELETON.flags,
            FLAG_FLYING | FLAG_PERSISTENT | FLAG_OCCUPIED
        );
        assert_eq!(CLASSIC_SERPENT.flags, FLAG_OCCUPIED);
        assert_eq!(CLASSIC_WARG.flags, FLAG_OCCUPIED);
        assert_eq!(CLASSIC_GHOST.flags, FLAG_FLYING | FLAG_PERSISTENT | FLAG_OCCUPIED);
        assert_eq!(UnitDef::EMPTY.flags, 0);

        // Bytes round-trip for every adopted catalog unit + fixed + classic + empty.
        for def in [
            UnitDef::EMPTY,
            DEF_NECROMANCER,
            DEF_ZOMBIE,
            CLASSIC_SKELETON,
            CLASSIC_SERPENT,
            CLASSIC_WARG,
            CLASSIC_GHOST,
        ]
        .into_iter()
        .chain(ADOPTED_CATALOG.iter().map(|e| e.def))
        {
            let bytes = def.to_bytes();
            assert_eq!(UnitDef::from_bytes(bytes), def);
            assert_eq!(def.flags & 0x80, 0, "reserved flag bit b7 must stay 0");
        }

        // Exact D_UNIT = 15 stat vector order (M8, exact parity with minions_lattice_learner.py):
        // [present, is_necro, dmg/10, unsummon_count, def/10, spd/3, rng/3, cost/10, reb/10, lumb, fly, pers, spawn, flurry, blink]
        let empty_v = UnitDef::EMPTY.to_stat_vec();
        assert_eq!(empty_v, [0.0; D_UNIT]);

        let necro_v = DEF_NECROMANCER.to_stat_vec();
        assert_eq!(
            necro_v,
            [1.0, 1.0, 0.0, 1.0, 0.7, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        );

        let skel_v = CLASSIC_SKELETON.to_stat_vec();
        assert_eq!(
            skel_v,
            [1.0, 0.0, 0.5, 0.0, 0.2, 1.0 / 3.0, 1.0 / 3.0, 0.4, 0.2, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        );

        // Sorcerer (`**`, 5/2, def 3, spd 2, rng 1, pers, flurry, blink)
        let sorc_v = CAT_SORCERER.to_stat_vec();
        assert_eq!(
            sorc_v,
            [1.0, 0.0, 0.0, 2.0, 0.3, 2.0 / 3.0, 1.0 / 3.0, 0.5, 0.2, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]
        );

        // Void (`*`, 4/0, def 2, spd 3, rng 1, blink)
        let void_v = CAT_VOID.to_stat_vec();
        assert_eq!(
            void_v,
            [1.0, 0.0, 0.0, 1.0, 0.2, 1.0, 1.0 / 3.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        );

        // Wight (4/1, 5/3, s2 r2, lumb, flurry)
        let wight_v = CAT_WIGHT.to_stat_vec();
        assert_eq!(
            wight_v,
            [1.0, 0.0, 0.5, 0.0, 0.3, 2.0 / 3.0, 2.0 / 3.0, 0.4, 0.1, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        );
    }

    #[test]
    fn unit_table_intern_dedup_and_classic_ptr_fast_path() {
        let mut classic_slots = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        classic_slots[0] = CLASSIC_SKELETON;
        classic_slots[1] = CLASSIC_SERPENT;
        classic_slots[2] = CLASSIC_WARG;
        classic_slots[3] = CLASSIC_GHOST;

        let interned_classic = UnitTable::intern(&classic_slots);
        assert!(ptr_eq(interned_classic, &CLASSIC_UNIT_TABLE));
        assert!(interned_classic.is_canonical_classic);
        assert_eq!(interned_classic.occupied_mask, CLASSIC_AVAIL | 1);
        assert_eq!(interned_classic.max_range, 1);
        assert!(!interned_classic.has_non_necro_unsummon);

        // Custom table with a range-3 non-necro unsummon unit.
        let ranged_unsummon = UnitDef::new_unsummon(8, 3, 4, 2, 3, false, true, false, false);
        assert!(ranged_unsummon.is_valid_slot());
        let mut custom_slots = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        custom_slots[7] = ranged_unsummon;
        custom_slots[23] = CLASSIC_WARG;

        let r1 = UnitTable::intern(&custom_slots);
        let r2 = UnitTable::intern(&custom_slots);
        assert!(ptr_eq(r1, r2), "identical rosters must share one &'static UnitTable");
        assert!(!r1.is_canonical_classic);
        assert_eq!(r1.max_range, 3);
        assert!(r1.has_non_necro_unsummon);
        assert!(r1.is_occupied(Unit::NECROMANCER));
        assert!(r1.is_occupied(Unit::ZOMBIE));
        assert!(r1.is_occupied(Unit::slot(7)));
        assert!(r1.is_occupied(Unit::slot(23)));
        assert!(!r1.is_occupied(Unit::slot(0)));
        assert_eq!(r1.non_necro_stats(Unit::slot(7)).attack, Attack::Unsummon(1));
        assert_eq!(r1.non_necro_stats(Unit::slot(7)).range, 3);
        assert_ne!(r1.hash64, CLASSIC_UNIT_TABLE.hash64);
    }

    #[test]
    fn adopted_catalog_parity_and_classic_serpent_difference() {
        assert_eq!(ADOPTED_CATALOG.len(), 22);
        let mut seen_chars = vec!['N', 'Z'];
        for entry in &ADOPTED_CATALOG {
            assert!(
                entry.def.is_valid_slot(),
                "catalog entry {} must be valid",
                entry.name
            );
            assert!(unit_power(entry.def) > 0.0);
            assert!(
                entry.ch.is_ascii_uppercase(),
                "catalog entry {} FEN char must be uppercase ASCII",
                entry.name
            );
            assert!(
                !seen_chars.contains(&entry.ch),
                "duplicate FEN char '{}' on {}",
                entry.ch,
                entry.name
            );
            seen_chars.push(entry.ch);
        }
        // Catalog serpent has spawn=true (`minions-python`), while CLASSIC_SERPENT has spawn=false.
        let cat_serpent = ADOPTED_CATALOG
            .iter()
            .find(|e| e.name == "serpent")
            .expect("serpent in catalog");
        assert!(cat_serpent.def.is_spawn());
        assert!(!CLASSIC_SERPENT.is_spawn());

        // Banshee (minions-python exact parity): 5/3, 9/2, s2 r1, fly, pers.
        let banshee = ADOPTED_CATALOG
            .iter()
            .find(|e| e.name == "banshee")
            .expect("banshee in catalog");
        assert_eq!(banshee.def.attack_dmg, 9);
        assert_eq!(banshee.def.defense, 2);
        assert_eq!(banshee.def.speed, 2);
        assert_eq!(banshee.def.range, 1);
        assert!(banshee.def.is_flying());
        assert!(banshee.def.is_persistent());

        // Harpy: range 2, speed 2, flying.
        let harpy = ADOPTED_CATALOG
            .iter()
            .find(|e| e.name == "harpy")
            .expect("harpy in catalog");
        assert_eq!(harpy.def.range, 2);
        assert_eq!(harpy.def.speed, 2);
        assert!(harpy.def.is_flying());

        // Verify all 7 new ordinary-techline units (`[15..22]`) match `minions-python/minions/rules/units.py`.
        assert_eq!(ADOPTED_CATALOG[15].name, "wight");
        assert_eq!(ADOPTED_CATALOG[15].def, CAT_WIGHT);
        assert_eq!(CAT_WIGHT.attack(), Attack::Damage(5));
        assert!(CAT_WIGHT.is_flurry() && CAT_WIGHT.is_lumbering() && !CAT_WIGHT.is_blink());

        assert_eq!(ADOPTED_CATALOG[16].name, "sorcerer");
        assert_eq!(ADOPTED_CATALOG[16].def, CAT_SORCERER);
        assert_eq!(CAT_SORCERER.attack(), Attack::Unsummon(2));
        assert_eq!(CAT_SORCERER.flags2, FLAG2_FLURRY | FLAG2_BLINK);
        assert!(CAT_SORCERER.is_persistent() && CAT_SORCERER.is_flurry() && CAT_SORCERER.is_blink());

        assert_eq!(ADOPTED_CATALOG[17].name, "gargoyle");
        assert_eq!(ADOPTED_CATALOG[17].def, CAT_GARGOYLE);
        assert_eq!(CAT_GARGOYLE.attack(), Attack::Damage(5));
        assert_eq!(CAT_GARGOYLE.defense, 7);
        assert!(CAT_GARGOYLE.is_flying());

        assert_eq!(ADOPTED_CATALOG[18].name, "horror");
        assert_eq!(ADOPTED_CATALOG[18].def, CAT_HORROR);
        assert_eq!(CAT_HORROR.attack(), Attack::Damage(10));
        assert_eq!(CAT_HORROR.defense, 6);
        assert_eq!(CAT_HORROR.cost, 3);
        assert!(CAT_HORROR.is_flurry() && CAT_HORROR.is_blink());

        assert_eq!(ADOPTED_CATALOG[19].name, "haunt");
        assert_eq!(ADOPTED_CATALOG[19].def, CAT_HAUNT);
        assert_eq!(CAT_HAUNT.range, 3);
        assert!(CAT_HAUNT.is_blink() && CAT_HAUNT.is_lumbering());

        assert_eq!(ADOPTED_CATALOG[20].name, "void");
        assert_eq!(ADOPTED_CATALOG[20].def, CAT_VOID);
        assert_eq!(CAT_VOID.attack(), Attack::Unsummon(1));
        assert_eq!(CAT_VOID.attack_dmg, 0);
        assert_eq!(CAT_VOID.speed, 3);
        assert!(CAT_VOID.is_blink() && !CAT_VOID.is_flurry());

        assert_eq!(ADOPTED_CATALOG[21].name, "cerberus");
        assert_eq!(ADOPTED_CATALOG[21].def, CAT_CERBERUS);
        assert_eq!(CAT_CERBERUS.attack(), Attack::Damage(2));
        assert_eq!(CAT_CERBERUS.speed, 3);
        assert!(CAT_CERBERUS.is_flurry() && CAT_CERBERUS.is_persistent());

        // M6 canonical validation rejections.
        let mut bad_uns1 = CAT_VOID;
        bad_uns1.attack_dmg = 1;
        assert!(!bad_uns1.is_valid_slot(), "attack_dmg==1 with FLAG_UNSUMMON must be rejected");

        let bad_star_flurry = CAT_VOID.with_keywords(true, true);
        assert!(!bad_star_flurry.is_valid_slot(), "`*` with flurry must be rejected");

        let mut bad_dbl_no_flurry = CAT_SORCERER;
        bad_dbl_no_flurry.flags2 &= !FLAG2_FLURRY;
        assert!(!bad_dbl_no_flurry.is_valid_slot(), "`**` without flurry must be rejected");

        let bad_dmg1_flurry = UnitDef::new(3, 0, 1, 2, 1, 1, false, false, false, false)
            .with_keywords(true, false);
        assert!(!bad_dmg1_flurry.is_valid_slot(), "damage 1 with flurry must be rejected");

        let bad_spawn_blink = UnitDef::new(4, 1, 2, 2, 1, 1, false, false, false, true)
            .with_keywords(false, true);
        assert!(!bad_spawn_blink.is_valid_slot(), "spawn + blink must be rejected");

        let mut bad_flags2 = CAT_WIGHT;
        bad_flags2.flags2 |= FLAG2_INF_MANA;
        assert!(!bad_flags2.is_valid_slot(), "FLAG2_INF_MANA must be rejected on non-necro slots");
        let ts_wight = CAT_WIGHT.with_terrain(TerrainKind::Whirlwind);
        assert!(ts_wight.is_valid_slot(), "FLAG2_TERRAIN_* bits must be accepted on slots");
    }

    #[test]
    fn generate_random_unit_and_sample_roster_invariants() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_CAFE);
        let mut existing = Vec::new();
        let mut n_blink = 0usize;
        let mut n_flurry = 0usize;
        let mut n_star1 = 0usize;
        let mut n_star2 = 0usize;
        for i in 0..400 {
            let turn = (i % 60) as u32 + 1;
            let u = generate_random_unit(&mut rng, turn, if existing.len() < 12 { &existing } else { &[] });
            assert!(u.is_valid_slot(), "generated unit must be valid: {u:?}");
            assert!((1..=20).contains(&u.defense));
            match u.attack() {
                Attack::Unsummon(1) => {
                    assert_eq!(u.attack_dmg, 0);
                    assert!(!u.is_flurry());
                    n_star1 += 1;
                }
                Attack::Unsummon(2) => {
                    assert_eq!(u.attack_dmg, 2);
                    assert!(u.is_flurry());
                    n_star2 += 1;
                }
                Attack::Unsummon(k) => panic!("unexpected star count {k}"),
                Attack::Damage(d) => assert!((1..=20).contains(&d)),
            }
            if u.is_blink() {
                assert!(!u.is_spawn());
                n_blink += 1;
            }
            if u.is_flurry() {
                n_flurry += 1;
            }
            assert!((1..=3).contains(&u.speed));
            assert!((1..=3).contains(&u.range));
            assert!(u.cost >= 1 && u.rebate < u.cost);
            if existing.len() < 12 {
                existing.push(u);
            }
        }
        // M7 RNG bug fix check: all 3 keyword archetypes must appear at non-zero rates.
        assert!(n_blink > 0, "expected blink units in random generation");
        assert!(n_flurry > 0, "expected flurry units in random generation");
        assert!(n_star1 > 0, "expected `*` units in random generation");
        assert!(n_star2 > 0, "expected `**` units in random generation (M7 RNG fix)");

        // Novelty selection picks the candidate least similar to `existing`.
        let cands = [CLASSIC_SKELETON, CLASSIC_WARG];
        let picked = select_least_similar_unit_design(&cands, &[CLASSIC_SKELETON]);
        assert_eq!(picked, CLASSIC_WARG);

        // Classic & Asym4 deterministic helpers.
        let (cr, ca) = classic_roster();
        assert!(cr.is_canonical_classic);
        assert_eq!(ca, [CLASSIC_AVAIL, CLASSIC_AVAIL]);
        let (ar, aa) = asym4_kw_vs_rg_roster();
        assert!(ptr_eq(ar, &CLASSIC_UNIT_TABLE));
        assert_eq!(aa[0] & aa[1], 1u32 << Unit::ZOMBIE.0);
        assert_eq!(aa[0] | aa[1], CLASSIC_AVAIL);

        // All five `RosterKind` variants obey slot, avail, and >=2-buyable invariants.
        for kind in [
            RosterKind::Classic,
            RosterKind::Asym4,
            RosterKind::Catalog,
            RosterKind::Random,
            RosterKind::TechlineVar,
        ] {
            for _ in 0..30 {
                let (roster, avail) = sample_roster(&mut rng, kind);
                let occ_slots = (roster.occupied_mask >> 2).count_ones();
                match kind {
                    RosterKind::Classic | RosterKind::Asym4 => assert_eq!(occ_slots, 4),
                    RosterKind::Catalog => assert!((4..=12).contains(&occ_slots)),
                    RosterKind::Random => assert!((2..=12).contains(&occ_slots)),
                    RosterKind::TechlineVar => assert!((4..=10).contains(&occ_slots)),
                }
                for side in 0..2 {
                    assert_eq!(avail[side] & 1, 0, "necromancer bit 0 must be 0");
                    assert_ne!(avail[side] & (1 << 1), 0, "zombie bit 1 must be 1");
                    assert_eq!(
                        avail[side] & !roster.occupied_mask,
                        0,
                        "avail bits must be subset of occupied slots"
                    );
                    assert!(
                        avail[side].count_ones() >= 2,
                        "each side must have >= 2 buyable units"
                    );
                }
            }
        }
    }

    #[test]
    fn techline_variant_bank_107_distinct_valid_and_balanced() {
        assert_eq!(TECHLINE_UNITS.len(), 19);
        assert_eq!(BASE_EXTRA_UNITS.len(), 3);

        let ratio = |u: UnitDef| -> f64 {
            let pe = f64::from(price_expression(i32::from(u.cost), i32::from(u.rebate)));
            unit_power(u) / pe
        };

        let mut all = HashSet::new();
        let mut total = 0usize;

        for (i, entry) in TECHLINE_UNITS.iter().enumerate() {
            assert_eq!(entry.tier as usize, i);
            assert!(
                entry.base.is_valid_slot(),
                "techline tier {i} base must be valid"
            );
            assert!(
                (2..=7).contains(&entry.base.cost),
                "techline tier {i} base cost {} out of 2..=7",
                entry.base.cost
            );
            assert!(
                all.insert(entry.base),
                "duplicate UnitDef on techline tier {i} base"
            );
            total += 1;

            let base_r = ratio(entry.base);
            for (vi, &v) in entry.variants.iter().enumerate() {
                assert!(
                    v.is_valid_slot(),
                    "techline tier {i} variant {vi} must be valid: {v:?}"
                );
                assert!(
                    (2..=7).contains(&v.cost),
                    "techline tier {i} variant {vi} cost {} out of 2..=7",
                    v.cost
                );
                let r = ratio(v);
                assert!(
                    (5.5..=26.0).contains(&r),
                    "techline tier {i} variant {vi} pwr/pe = {r:.2} out of [5.5, 26.0]"
                );
                assert!(
                    r <= base_r * 1.35 + 1e-9,
                    "techline tier {i} variant {vi} pwr/pe = {r:.2} > 1.35x base {base_r:.2}"
                );
                assert!(
                    all.insert(v),
                    "duplicate UnitDef on techline tier {i} variant {vi}: {v:?}"
                );
                total += 1;
            }
        }

        for (ei, &(tier, base, variants)) in BASE_EXTRA_UNITS.iter().enumerate() {
            assert!(tier <= 18);
            assert!(base.is_valid_slot(), "extra {ei} base must be valid");
            assert!(base.cost <= 8, "extra {ei} base cost {} > 8", base.cost);
            assert!(all.insert(base), "duplicate UnitDef on extra {ei} base");
            total += 1;

            let base_r = ratio(base);
            for (vi, &v) in variants.iter().enumerate() {
                assert!(v.is_valid_slot(), "extra {ei} variant {vi} must be valid");
                assert!(v.cost <= 8, "extra {ei} variant {vi} cost {} > 8", v.cost);
                let r = ratio(v);
                assert!(
                    (5.5..=26.0).contains(&r),
                    "extra {ei} variant {vi} pwr/pe = {r:.2} out of [5.5, 26.0]"
                );
                assert!(
                    r <= base_r * 1.35 + 1e-9,
                    "extra {ei} variant {vi} pwr/pe = {r:.2} > 1.35x base {base_r:.2}"
                );
                assert!(all.insert(v), "duplicate UnitDef on extra {ei} variant {vi}");
                total += 1;
            }
        }

        assert_eq!(total, 107);
        assert_eq!(all.len(), 107, "all 107 definitions must be globally distinct");
    }

    #[test]
    fn sample_avail_stratified_invariants() {
        let mut rng = ChaCha8Rng::seed_from_u64(0xA11A_57A7);
        let mut saw_sym = false;
        let mut saw_disjoint = false;
        let mut saw_mixed = false;
        for k in 2..=12usize {
            let assigned: Vec<Unit> = (0..k).map(|i| Unit::slot(i as u8)).collect();
            let mut full_mask = 1u32 << Unit::ZOMBIE.0;
            for &u in &assigned {
                full_mask |= 1u32 << u.0;
            }
            let top1 = 1u32 << assigned[k - 1].0;
            let top2 = 1u32 << assigned[k - 2].0;
            for _ in 0..40 {
                let avail = sample_avail_stratified(&mut rng, &assigned);
                assert_eq!(
                    avail[0] | avail[1],
                    full_mask,
                    "0 wasted neither slots allowed"
                );
                assert!(
                    avail[0].count_ones().abs_diff(avail[1].count_ones()) <= 1,
                    "|n0 - n1| must be <= 1 (got {} vs {})",
                    avail[0].count_ones(),
                    avail[1].count_ones()
                );
                assert!(avail[0].count_ones() >= 2 && avail[1].count_ones() >= 2);
                let p0_only = avail[0] & !avail[1];
                let p1_only = avail[1] & !avail[0];
                assert_ne!(
                    p0_only & (top1 | top2),
                    top1 | top2,
                    "top-2 units must never both be P0-exclusive"
                );
                assert_ne!(
                    p1_only & (top1 | top2),
                    top1 | top2,
                    "top-2 units must never both be P1-exclusive"
                );
                let shared_non_z = (avail[0] & avail[1]) & !(1u32 << Unit::ZOMBIE.0);
                if avail[0] == avail[1] {
                    saw_sym = true;
                } else if shared_non_z == 0 {
                    saw_disjoint = true;
                } else {
                    saw_mixed = true;
                }
            }
        }
        assert!(saw_sym && saw_disjoint && saw_mixed);
    }

    #[test]
    fn techline_var_and_tightened_random_rosters() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x7EC4_114E);

        let tier_of = |def: UnitDef| -> Option<u8> {
            for entry in &TECHLINE_UNITS {
                if entry.base == def || entry.variants.contains(&def) {
                    return Some(entry.tier);
                }
            }
            for &(tier, base, variants) in &BASE_EXTRA_UNITS {
                if base == def || variants.contains(&def) {
                    return Some(tier);
                }
            }
            None
        };

        let mut saw_boss_window = 0usize;
        for _ in 0..400 {
            let (roster, avail) = sample_roster(&mut rng, RosterKind::TechlineVar);
            let occ_slots = (roster.occupied_mask >> 2).count_ones();
            assert!((4..=10).contains(&occ_slots));
            assert_eq!(avail[0] | avail[1], roster.all_buyable_mask());
            assert!(avail[0].count_ones().abs_diff(avail[1].count_ones()) <= 1);

            let mut tiers = Vec::new();
            for &def in roster.slots() {
                if def.is_occupied() {
                    let t = tier_of(def).expect("TechlineVar unit must come from 107-unit bank");
                    tiers.push(t);
                }
            }
            let has_horror_or_banshee = tiers.iter().any(|&t| t >= 17);
            if has_horror_or_banshee {
                saw_boss_window += 1;
                let high_peers = tiers.iter().filter(|&&t| t >= 12).count();
                assert!(
                    high_peers >= 2,
                    "horror/banshee must always have >= 2 peers with tier >= 12 (tiers: {tiers:?})"
                );
                assert!(
                    tiers.iter().all(|&t| t >= 10),
                    "boss window must stay in tier >= 10 (tiers: {tiers:?})"
                );
            }
        }
        assert!(saw_boss_window > 0, "expected Regime C boss windows");

        // Tightened Random: 100% of slots must have cost <= 8, 0 wasted neither slots, |n0 - n1| <= 1.
        for _ in 0..200 {
            let (roster, avail) = sample_roster(&mut rng, RosterKind::Random);
            let occ_slots = (roster.occupied_mask >> 2).count_ones();
            assert!((2..=12).contains(&occ_slots));
            assert_eq!(avail[0] | avail[1], roster.all_buyable_mask());
            assert!(avail[0].count_ones().abs_diff(avail[1].count_ones()) <= 1);
            for &def in roster.slots() {
                if def.is_occupied() {
                    assert!(def.is_valid_slot());
                    assert!(
                        def.cost <= 8,
                        "tightened Random slot cost {} must be <= 8",
                        def.cost
                    );
                }
            }
        }

        // Direct generate_random_unit_capped check.
        let mut existing = Vec::new();
        for t in 1..=30u32 {
            let u = generate_random_unit_capped(&mut rng, t, &existing, 8);
            assert!(u.is_valid_slot() && u.cost <= 8);
            if existing.len() < 8 {
                existing.push(u);
            }
        }
    }

    #[test]
    fn necro_catalog_7_variants_layout_parity_and_sampling() {
        assert_eq!(size_of::<NecroSpec>(), 10);
        assert_eq!(NECRO_CATALOG.len(), 7);
        assert_eq!(NecroKind::ALL.len(), 7);
        assert_eq!(NecroKind::SPECIALISTS.len(), 5);
        assert_eq!(NecroSpec::default(), NECRO_BASIC);
        assert!(NECRO_BASIC.is_basic());

        // Exact byte-for-byte parity with `NECRO_SPECS` in `python/minions_lattice_learner.py`.
        let expected: [(&str, [u8; 10], Attack, [f32; D_UNIT]); 7] = [
            (
                "basic",
                [0, 7, 1, 1, 0, 0, NECRO_BASE_FLAGS | FLAG_UNSUMMON, 0, 3, 0],
                Attack::Unsummon(1),
                [1.0, 1.0, 0.0, 1.0, 0.7, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            ),
            (
                "arcane",
                [0, 10, 1, 1, 0, 0, NECRO_BASE_FLAGS | FLAG_UNSUMMON, 0, 3, 0],
                Attack::Unsummon(1),
                [1.0, 1.0, 0.0, 1.0, 1.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            ),
            (
                "zombie",
                [0, 10, 1, 1, 0, 0, NECRO_BASE_FLAGS | FLAG_UNSUMMON, 0, 2, 1],
                Attack::Unsummon(1),
                [1.0, 1.0, 0.0, 1.0, 1.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            ),
            (
                "deadly",
                [10, 15, 1, 1, 0, 0, NECRO_BASE_FLAGS, 0, 2, 0],
                Attack::Damage(10),
                [1.0, 1.0, 1.0, 0.0, 1.5, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            ),
            (
                "ranged",
                [0, 15, 1, 2, 0, 0, NECRO_BASE_FLAGS | FLAG_UNSUMMON, 0, 2, 0],
                Attack::Unsummon(1),
                [1.0, 1.0, 0.0, 1.0, 1.5, 1.0 / 3.0, 2.0 / 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            ),
            (
                "flurry",
                [
                    3,
                    15,
                    1,
                    1,
                    0,
                    0,
                    NECRO_BASE_FLAGS | FLAG_UNSUMMON | FLAG_FLYING,
                    FLAG2_FLURRY,
                    2,
                    0,
                ],
                Attack::Unsummon(3),
                [1.0, 1.0, 0.0, 3.0, 1.5, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            ),
            (
                "mounted",
                [
                    0,
                    15,
                    2,
                    1,
                    0,
                    0,
                    NECRO_BASE_FLAGS | FLAG_UNSUMMON | FLAG_LUMBERING,
                    0,
                    2,
                    0,
                ],
                Attack::Unsummon(1),
                [1.0, 1.0, 0.0, 1.0, 1.5, 2.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            ),
        ];

        for (i, &(name, raw, atk, svec)) in expected.iter().enumerate() {
            let entry = NECRO_CATALOG[i];
            let kind = NecroKind::ALL[i];
            assert_eq!(entry.name, name);
            assert_eq!(kind.name(), name);
            assert_eq!(kind.spec(), entry.spec);
            assert!(entry.spec.is_valid(), "{name} must be valid");
            assert_eq!(entry.spec.to_bytes(), raw, "10B layout mismatch for {name}");
            assert_eq!(NecroSpec::from_bytes(raw), entry.spec);
            assert_eq!(entry.spec.def.attack(), atk);
            assert_eq!(entry.spec.stat_vec(), svec, "stat_vec mismatch for {name}");
            assert_eq!(entry.spec.name(), name);
            assert_eq!(NecroSpec::from_name(name), Some(entry.spec));
            assert_eq!(NecroSpec::from_name(&name.to_uppercase()), Some(entry.spec));
            let st = entry.spec.to_unit_stats();
            assert!(st.necromancer && st.persistent && st.spawn && !st.blink);
            assert_eq!(st.cost, 0);
            assert_eq!(st.rebate, 0);
        }
        assert_eq!(NecroSpec::from_name("basic_def10"), Some(NECRO_ARCANE));
        assert_eq!(NecroSpec::from_name("unknown"), None);
        assert_eq!(NECRO_ZOMBIE.extra_zombies, 1);
        assert_eq!(NECRO_DEADLY.def.attack(), Attack::Damage(10));
        assert_eq!(NECRO_RANGED.def.range, 2);
        assert!(NECRO_FLURRY.def.is_flying() && NECRO_FLURRY.def.is_flurry());
        assert!(NECRO_MOUNTED.def.is_lumbering() && NECRO_MOUNTED.def.speed == 2);

        // Validation rejects corrupted specs.
        let mut bad = NECRO_BASIC;
        bad.def.cost = 1;
        assert!(!bad.is_valid());
        let mut bad = NECRO_BASIC;
        bad.def.flags &= !FLAG_NECRO;
        assert!(!bad.is_valid());
        let mut bad = NECRO_BASIC;
        bad.def.flags2 |= FLAG2_BLINK;
        assert!(!bad.is_valid());
        let mut bad = NECRO_BASIC;
        bad.def.attack_dmg = 1;
        assert!(!bad.is_valid(), "unsummon with attack_dmg == 1 must be rejected");
        let mut bad = NECRO_FLURRY;
        bad.def.flags2 &= !FLAG2_FLURRY;
        assert!(!bad.is_valid(), "*** without flurry must be rejected");
        let mut bad = NECRO_BASIC;
        bad.base_income = 0;
        assert!(!bad.is_valid());
        let mut bad = NECRO_ZOMBIE;
        bad.extra_zombies = 9;
        assert!(!bad.is_valid());

        // `sample_necros` hits all 4 regimes with valid specs.
        let mut rng = ChaCha8Rng::seed_from_u64(0x4EC0_5A4B);
        let mut saw = [false; 4];
        for _ in 0..400 {
            let pair = sample_necros(&mut rng, [0.25, 0.15, 0.20, 0.40]);
            assert!(pair[0].is_valid() && pair[1].is_valid());
            if pair == [NECRO_BASIC; 2] {
                saw[0] = true;
            } else if pair == [NECRO_ARCANE; 2] {
                saw[1] = true;
            } else if pair[0] == pair[1] {
                saw[2] = true;
            } else {
                saw[3] = true;
            }
        }
        assert!(saw.iter().all(|&b| b), "must cover all 4 regimes: {saw:?}");
    }

    #[test]
    fn spell_era_units_ward_necro_mana_and_stat_vec_16() {
        assert_eq!(D_UNIT_SPELLS, 16);
        assert_eq!(N_ADV_NECROS_FULL, 8);
        assert_eq!(ALL_ADV_NECROS_WAVE1_MASK, 0x7F);
        assert_eq!(ADV_NECROS_FULL[6], NECRO_MANA);
        assert_eq!(ADV_NECROS_FULL[7], NECRO_TERRAIN);
        assert!(NECRO_MANA.is_valid());
        assert!(NECRO_MANA.def.is_inf_mana());
        assert_eq!(NECRO_MANA.def.defense, 10);
        assert_eq!(NECRO_MANA.base_income, 2);
        assert_eq!(NECRO_MANA.extra_zombies, 0);
        assert_eq!(NECRO_MANA.name(), "mana");
        assert_eq!(NecroSpec::from_name("mana"), Some(NECRO_MANA));
        assert_eq!(NECRO_MANA.adv_slot(), None);
        assert_eq!(NECRO_MANA.adv_slot_full(), Some(6));
        assert_eq!(NECRO_TERRAIN.adv_slot_full(), Some(7));

        // Non-necro slot must reject FLAG2_INF_MANA, accept FLAG2_WARD.
        let mut bad_inf = CLASSIC_GHOST;
        bad_inf.flags2 |= FLAG2_INF_MANA;
        assert!(!bad_inf.is_valid_slot());
        let ward_ghost = CLASSIC_GHOST.with_ward(true);
        assert!(ward_ghost.is_valid_slot());
        assert_eq!(ward_ghost.flags2 & FLAG2_WARD, FLAG2_WARD);
        assert_eq!(ward_ghost.to_unit_stats().ward, 1);
        assert_eq!(ward_ghost.to_stat_vec_16()[15], 1.0);
        assert_eq!(CLASSIC_GHOST.to_stat_vec_16()[15], 0.0);

        // CATALOG_SPELLS grants FLAG2_WARD strictly to ghost, gargoyle, horror.
        for (i, (plain, sp)) in ADOPTED_CATALOG.iter().zip(CATALOG_SPELLS.iter()).enumerate() {
            assert_eq!(plain.name, sp.name);
            let want_ward = matches!(sp.name, "ghost" | "gargoyle" | "horror");
            assert!(!plain.def.is_ward(), "ADOPTED_CATALOG[{i}] must stay ward=0");
            assert_eq!(sp.def.is_ward(), want_ward, "CATALOG_SPELLS[{i}]={}", sp.name);
        }

        // unit_power and unit_design_similarity honor ward.
        assert!(unit_power(ward_ghost) > unit_power(CLASSIC_GHOST));
        assert!(unit_design_similarity(ward_ghost, CLASSIC_GHOST) < unit_design_similarity(CLASSIC_GHOST, CLASSIC_GHOST));

        // generate_random_unit_spells produces ward units; spell-less generator stays ward=0.
        let mut rng_plain = ChaCha8Rng::seed_from_u64(0x5EED_0001);
        let mut rng_sp = ChaCha8Rng::seed_from_u64(0x5EED_0001);
        let mut saw_ward = false;
        for t in 1..=120u32 {
            let up = generate_random_unit(&mut rng_plain, (t % 30) + 1, &[]);
            assert!(!up.is_ward(), "spell-less random unit must never roll ward");
            let us = generate_random_unit_spells(&mut rng_sp, (t % 30) + 1, &[]);
            assert!(us.is_valid_slot());
            if us.is_ward() {
                saw_ward = true;
            }
        }
        assert!(saw_ward, "expected ward units in generate_random_unit_spells");

        let (roster_sp, _) = sample_roster_spells(&mut rng_sp, RosterKind::Random);
        assert!(roster_sp.occupied_mask > 3);

        // N2: `sample_roster_spells` upgrades Ghost/Gargoyle/Horror to Ward across Classic/Asym4/TechlineVar.
        let (classic_sp, _) = sample_roster_spells(&mut rng_sp, RosterKind::Classic);
        assert!(
            classic_sp.stats[2..].iter().any(|d| d.is_ward()),
            "Classic spell roster must upgrade Ghost to Ward"
        );
        let (asym_sp, _) = sample_roster_spells(&mut rng_sp, RosterKind::Asym4);
        assert!(
            asym_sp.stats[2..].iter().any(|d| d.is_ward()),
            "Asym4 spell roster must upgrade Ghost to Ward"
        );
    }

    #[test]
    fn wave3_terrain_kind_necro_terrain_catalog_and_stat_vec_20() {
        assert_eq!(D_UNIT_SPELLS_W3, 20);
        assert_eq!(ALL_ADV_NECROS_WAVE3_MASK, 0xFF);
        assert_eq!(
            FLAG2_TERRAIN_MASK,
            FLAG2_TERRAIN_FIRESTORM
                | FLAG2_TERRAIN_EARTHQUAKE
                | FLAG2_TERRAIN_FLOOD
                | FLAG2_TERRAIN_WHIRLWIND
        );
        assert_eq!(NECRO_TERRAIN.def.flags2, FLAG2_TERRAIN_MASK);
        assert!(NECRO_TERRAIN.is_valid());
        assert_eq!(NECRO_TERRAIN.name(), "terrain");
        assert_eq!(NecroSpec::from_name("terrain"), Some(NECRO_TERRAIN));
        assert_eq!(NECRO_TERRAIN.adv_slot_full(), Some(7));
        let nt20 = NECRO_TERRAIN.stat_vec_20();
        assert_eq!(&nt20[16..20], &[1.0, 1.0, 1.0, 1.0]);
        assert_eq!(&NECRO_BASIC.stat_vec_20()[16..20], &[0.0, 0.0, 0.0, 0.0]);

        // Opus R3 / Carbon M1: CLASSIC_GHOST and CATALOG_SPELLS remain untouched (no terrain_spawn).
        assert_eq!(CLASSIC_GHOST.terrain_spawn_mask(), 0);
        assert!(!CLASSIC_GHOST.is_ward());
        assert!(CLASSIC_UNIT_TABLE.is_canonical_classic);
        for entry in &CATALOG_SPELLS {
            assert_eq!(entry.def.terrain_spawn_mask(), 0);
        }

        // CATALOG_SPELLS_WAVE3 grants exact native terrain_spawn bits to ghost/haunt/void/cerberus.
        for entry in &CATALOG_SPELLS_WAVE3 {
            assert!(entry.def.is_valid_slot());
            let want = match entry.name {
                "ghost" => FLAG2_TERRAIN_FLOOD,
                "haunt" => FLAG2_TERRAIN_EARTHQUAKE,
                "void" => FLAG2_TERRAIN_WHIRLWIND,
                "cerberus" => FLAG2_TERRAIN_FIRESTORM,
                _ => 0,
            };
            assert_eq!(
                entry.def.terrain_spawn_mask(),
                want,
                "CATALOG_SPELLS_WAVE3 terrain mask mismatch on {}",
                entry.name
            );
        }

        // TerrainKind::allows predicates.
        let ghost_st = CLASSIC_GHOST.to_unit_stats();
        assert!(TerrainKind::Firestorm.allows(&ghost_st)); // def 4 >= 4
        assert!(!TerrainKind::Earthquake.allows(&ghost_st)); // spd 1 < 2
        assert!(TerrainKind::Flood.allows(&ghost_st)); // flying
        assert!(TerrainKind::Whirlwind.allows(&ghost_st)); // persistent

        let warg_st = CLASSIC_WARG.to_unit_stats();
        assert!(!TerrainKind::Firestorm.allows(&warg_st)); // def 1 < 4
        assert!(TerrainKind::Earthquake.allows(&warg_st)); // spd 3 >= 2
        assert!(!TerrainKind::Flood.allows(&warg_st));
        assert!(!TerrainKind::Whirlwind.allows(&warg_st));

        // to_stat_vec_20 preserves to_stat_vec_16 prefix and appends 4 terrain bits.
        let w3_ghost = CATALOG_SPELLS_WAVE3[14].def;
        let v16 = w3_ghost.to_stat_vec_16();
        let v20 = w3_ghost.to_stat_vec_20();
        assert_eq!(&v20[..16], &v16[..]);
        assert_eq!(&v20[16..20], &[0.0, 0.0, 1.0, 0.0]);
        assert_eq!(UnitDef::EMPTY.to_stat_vec_20(), [0.0; 20]);

        // Random Wave-3 generator produces valid terrain_spawn units without touching Wave-1/2 generator.
        let mut rng_w3 = ChaCha8Rng::seed_from_u64(0x5EED_0003);
        let mut saw_ts = false;
        for t in 1..=200u32 {
            let u = generate_random_unit_spells_wave3(&mut rng_w3, (t % 30) + 1, &[]);
            assert!(u.is_valid_slot());
            if u.terrain_spawn_mask() != 0 {
                saw_ts = true;
            }
        }
        assert!(saw_ts, "expected terrain_spawn units in generate_random_unit_spells_wave3");

        let (classic_w3, _) = sample_roster_spells_wave3(&mut rng_w3, RosterKind::Classic);
        assert!(
            classic_w3.stats[2..]
                .iter()
                .any(|d| d.can_spawn_terrain(TerrainKind::Flood) && d.is_ward()),
            "Wave-3 Classic roster must upgrade Ghost to Ward + Flood"
        );
    }
}
