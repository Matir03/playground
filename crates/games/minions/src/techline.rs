//! Locked `minions-python` techline rules (`game.py:5010-5405, 8971-8973, 9528-9534, 9937`).
//!
//! Key invariants:
//! - 2-pile randomized techline shuffle matching `minions-python/_setup_techline_game`.
//! - Strictly ordered `March` frontier (`credits[s][0..frontier[s]] >= 1`) and any-order
//!   `Tech(idx)` completion for `idx < frontier[s]` (`2` credits total).
//! - Unit exclusivity: opponent-completed units cannot be completed unless the active side owns
//!   [`SpecialTech::Copycat`]. Special techs are never exclusive.
//! - Unit unlock delay (exact ply-3 delay): unit techs completed on side `s`'s turn enter
//!   `teched[s]` immediately and sync into `avail_this_turn[s]` inside [`TechlineState::end_turn`],
//!   so they cannot be bought on the turn they are completed and become buyable on `s`'s next turn.
//!   Special techs (`Copycat`, `Metamagic`, `Thaumaturgy`) take effect immediately on completion.
//! - `$5n` extra credit purchase + `+$1n` refund on every completion (free or paid), with
//!   `must_complete_count: u8` encoding the `$1n` completion-refund debt allowance without any
//!   signed money, `u16` underflow, EOT rollback, or March-after-`$4n`-buy exploit:
//!   - Invariant: `credits_left >= must_complete_count` and
//!     `completable_target_count(side) >= must_complete_count` at all times.
//!   - Any non-completing credit spend (`March`, `ActivateMetamagic`, `ActivateThaumaturgy`) that
//!     would leave `credits_left < must_complete_count` is illegal, and `EndGeneraling` is illegal
//!     whenever `must_complete_count > 0`.
//! - Affordability is checked against effective money `m_eff = money[side] + r_doom_total`
//!   (max-doom-rebate baseline), so doomed friendly units collecting mid-turn rebate can fund
//!   extra `$5n` tech/spell buys.

use anyhow::{bail, Result};
use rand::seq::SliceRandom;
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::units::{
    RosterRef, UnitDef, UnitTable, ADOPTED_CATALOG, CATALOG_SPELLS, CATALOG_SPELLS_WAVE3,
    MAX_ROSTER_SLOTS,
};

/// Maximum number of techline slots (`24`, matching `MAX_ROSTER_SLOTS`; ordinary techline uses `22`:
/// `19` units + `3` special techs).
pub const MAX_TECHLINE: usize = MAX_ROSTER_SLOTS;

/// `avail` bitmask bit for the always-buyable Zombie (`Unit(1)`).
pub const ZOMBIE_AVAIL_BIT: u32 = 1u32 << 1;

/// Bitmask bit in `special_owned` / `special_used_this_turn` for [`SpecialTech::Copycat`].
pub const SPECIAL_COPYCAT_BIT: u8 = 1u8 << 0;

/// Bitmask bit in `special_owned` / `special_used_this_turn` for [`SpecialTech::Metamagic`].
pub const SPECIAL_METAMAGIC_BIT: u8 = 1u8 << 1;

/// Bitmask bit in `special_owned` / `special_used_this_turn` for [`SpecialTech::Thaumaturgy`].
pub const SPECIAL_THAUMATURGY_BIT: u8 = 1u8 << 2;

/// Canonical 19-unit order from `minions-python/minions/rules/units.py:329-349` (`EXISTING_UNITS`).
pub const ORDINARY_TECHLINE_UNIT_NAMES: [&str; 19] = [
    "skeleton",
    "serpent",
    "warg",
    "ghost",
    "wight",
    "haunt",
    "shrieker",
    "specter",
    "rat",
    "sorcerer",
    "witch",
    "vampire",
    "gargoyle",
    "lich",
    "void",
    "cerberus",
    "wraith",
    "horror",
    "banshee",
];

/// Locked special technologies on the techline (`minions-python/minions/rules/game.py:206-224`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SpecialTech {
    /// Allows completing units that the opponent has already completed.
    Copycat,
    /// Once per turn, spend 1 credit to draw 1 extra spell on every board.
    Metamagic,
    /// Once per turn, spend 1 credit to reduce opponent's next EOT income by `$2` per board.
    Thaumaturgy,
}

impl SpecialTech {
    /// Bit flag in `special_owned` / `special_used_this_turn`.
    #[inline]
    pub const fn bit(self) -> u8 {
        match self {
            SpecialTech::Copycat => SPECIAL_COPYCAT_BIT,
            SpecialTech::Metamagic => SPECIAL_METAMAGIC_BIT,
            SpecialTech::Thaumaturgy => SPECIAL_THAUMATURGY_BIT,
        }
    }

    /// Dense index `0..3` for feature encoding (`Copycat = 0`, `Metamagic = 1`, `Thaumaturgy = 2`).
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            SpecialTech::Copycat => 0,
            SpecialTech::Metamagic => 1,
            SpecialTech::Thaumaturgy => 2,
        }
    }

    /// Canonical `minions-python` identifier.
    #[inline]
    pub const fn id(self) -> &'static str {
        match self {
            SpecialTech::Copycat => "copycat",
            SpecialTech::Metamagic => "metamagic",
            SpecialTech::Thaumaturgy => "thaumaturgy",
        }
    }
}

/// One slot on the techline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TechSlot {
    /// Unit index in `2..26` matching `RosterRef` / `avail` bit index (`0` = unused placeholder).
    Unit(u8),
    /// Special tech (`Copycat`, `Metamagic`, or `Thaumaturgy`).
    Special(SpecialTech),
}

impl TechSlot {
    /// Unused placeholder slot (`Unit(0)` is Necromancer, never a buyable techline slot).
    pub const EMPTY: TechSlot = TechSlot::Unit(0);

    /// Whether this slot is a special tech.
    #[inline]
    pub const fn is_special(self) -> bool {
        matches!(self, TechSlot::Special(_))
    }

    /// Unit bit in `avail` / `teched` if this is a unit slot (`2..26`).
    #[inline]
    pub const fn unit_bit(self) -> u32 {
        match self {
            TechSlot::Unit(u) if u >= 2 && u < 26 => 1u32 << (u as u32),
            _ => 0,
        }
    }
}

/// Immutable configuration parameters for techline rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TechlineConfig {
    /// Extra credit cost per board (locked: `$5`).
    pub extra_credit_cost_per_board: u16,
    /// Refund per board on every tech completion, free or paid (locked: `$1`).
    pub completion_refund_per_board: u16,
    /// Opponent next EOT income penalty per board when Thaumaturgy is active (locked: `$2`).
    pub thaumaturgy_penalty_per_board: u16,
    /// Whether `BuyExtraCredit` draws `+1` spell from mover's own deck into the offer row (locked: `true`).
    pub extra_credit_draws_spell: bool,
    /// Whether special techs (`Copycat`, `Metamagic`, `Thaumaturgy`) are active (locked: `true`).
    pub enable_special_techs: bool,
}

impl TechlineConfig {
    /// Locked standard `minions-python` + Spell-Era techline configuration.
    pub const LOCKED: Self = Self {
        extra_credit_cost_per_board: 5,
        completion_refund_per_board: 1,
        thaumaturgy_penalty_per_board: 2,
        extra_credit_draws_spell: true,
        enable_special_techs: true,
    };

    /// Full extra credit cost for `num_boards` boards (`$5n`).
    #[inline]
    pub const fn extra_credit_cost(self, num_boards: u8) -> u16 {
        self.extra_credit_cost_per_board * (num_boards as u16)
    }

    /// Completion refund for `num_boards` boards (`$1n`).
    #[inline]
    pub const fn completion_refund(self, num_boards: u8) -> u16 {
        self.completion_refund_per_board * (num_boards as u16)
    }

    /// Pre-credited (`$4n`) extra credit cost when a completion refund is guaranteed.
    #[inline]
    pub const fn discounted_credit_cost(self, num_boards: u8) -> u16 {
        self.extra_credit_cost(num_boards)
            .saturating_sub(self.completion_refund(num_boards))
    }

    /// Per-board Thaumaturgy income penalty (`$2` per board).
    #[inline]
    pub const fn thaumaturgy_penalty_for_board(self) -> u16 {
        self.thaumaturgy_penalty_per_board
    }
}

impl Default for TechlineConfig {
    fn default() -> Self {
        Self::LOCKED
    }
}

/// Complete techline state shared across all boards of a match.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TechlineState {
    pub order: [TechSlot; MAX_TECHLINE],
    pub len: u8,
    /// Credits invested per side per slot (`0`, `1`, or `2`).
    pub credits: [[u8; MAX_TECHLINE]; 2],
    /// Contiguous march frontier index per side (`credits[s][0..frontier[s]] >= 1`).
    pub march_frontier: [u8; 2],
    /// Units legally buyable on boards *this turn* (synced from `teched` at EOT -> ply-3 delay).
    pub avail_this_turn: [u32; 2],
    /// Completed unit techs (`2` credits), including units completed this turn.
    pub teched: [u32; 2],
    /// Owned special techs (`bit 0 = Copycat, 1 = Metamagic, 2 = Thaumaturgy`).
    pub special_owned: [u8; 2],
    /// Special techs already activated on the current turn (`bit 1 = Metamagic, 2 = Thaumaturgy`).
    pub special_used_this_turn: u8,
    /// `thaumaturgy_active[s] == true` means side `s` activated Thaumaturgy on its turn, so
    /// side `1 - s` suffers `-$2` per board on its upcoming EOT income.
    pub thaumaturgy_active: [bool; 2],
    /// Whether the active side still holds its 1 free turn tech credit.
    pub free_credit_left: bool,
    /// Number of paid extra credits bought on the current turn.
    pub extra_credits_bought: u8,
    /// Number of tech completions performed on the current turn.
    pub completions_this_turn: u8,
    /// Total unspent credits remaining on the current turn (`free + paid`).
    pub credits_left: u8,
    /// Number of upcoming `Tech(idx)` completions already pre-credited to fund a `$4n` buy.
    /// Invariant: `credits_left >= must_complete_count` at all times; any non-completing move
    /// that would leave `credits_left < must_complete_count` (or `EndGeneraling` while `> 0`)
    /// is illegal.
    pub must_complete_count: u8,
}

/// Legal moves during `TurnPhase::Generaling`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GeneralingMove {
    /// Place 1 credit on `march_frontier[side]` (strictly in order).
    March,
    /// Place 2nd credit on slot `idx < march_frontier[side]` (completes tech -> buyable ply 3).
    /// Pays `+$1n` if `must_complete_count == 0`, else pays `$0` and decrements `must_complete_count`.
    Tech(u8),
    /// Sequential extra credit:
    /// - If `m_eff >= 5n`: deducts `5n`, `credits_left += 1`.
    /// - Else if `4n <= m_eff < 5n` AND `#completable_targets > must_complete_count`
    ///   AND `credits_left + 1 > must_complete_count`: deducts `4n`, `credits_left += 1`,
    ///   `must_complete_count += 1`.
    /// Triggers `SpellRevealChance` drawing 1 card from mover's own deck into the `B + 1 + k`
    /// offer row when `extra_credit_draws_spell` is enabled.
    BuyExtraCredit,
    /// Active Metamagic (`minions-python`): spend 1 tech credit (once/turn) -> draw +1 spell on
    /// every board.
    ActivateMetamagic,
    /// Active Thaumaturgy (`minions-python`): spend 1 tech credit (once/turn) -> opp next EOT
    /// income `-$2` per board.
    ActivateThaumaturgy,
    /// Transitions `TurnPhase::Generaling -> TurnPhase::BoardPlay` (legal when
    /// `must_complete_count == 0` and either `credits_left == 0` or no credit-spending move
    /// exists).
    EndGeneraling,
}

/// Outcome returned by [`TechlineState::apply_move`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeneralingStepResult {
    /// Net effective money spent (`> 0` on `BuyExtraCredit`, `0` otherwise).
    pub cost_paid: u16,
    /// Immediate refund credited (`+$1n` on un-precredited completion, `0` otherwise).
    pub refund_gained: u16,
    /// Whether this move paid the discounted `$4n` price (pre-crediting a future completion).
    pub used_precredit_discount: bool,
    /// Whether this move completed a techline slot.
    pub completed_slot: Option<TechSlot>,
    /// Whether `TurnPhase` should transition to `SpellRevealChance` for an extra-credit offer draw.
    pub triggers_extra_credit_spell_draw: bool,
    /// Whether `TurnPhase` should transition to `SpellRevealChance` for Metamagic per-board draws.
    pub triggers_metamagic_spell_draws: bool,
    /// Whether `TurnPhase` transitions to `BoardPlay`.
    pub ends_generaling: bool,
}

/// Build the canonical 19-unit `minions-python` ordinary-techline [`RosterRef`] and 22-slot
/// canonical [`TechSlot`] ordering (`19` units in `EXISTING_UNITS` order + `Copycat`, `Thaumaturgy`,
/// `Metamagic` matching `TECHLINE_ORDER` in `game.py:223`).
pub fn ordinary_techline_roster_and_order(spells_wave: u8) -> (RosterRef, [TechSlot; 22]) {
    let catalog = if spells_wave >= 3 {
        &CATALOG_SPELLS_WAVE3
    } else if spells_wave >= 1 {
        &CATALOG_SPELLS
    } else {
        &ADOPTED_CATALOG
    };
    let mut defs = [UnitDef::EMPTY; 19];
    for (i, &name) in ORDINARY_TECHLINE_UNIT_NAMES.iter().enumerate() {
        let entry = catalog
            .iter()
            .find(|e| e.name == name)
            .expect("ordinary techline unit must exist in catalog");
        defs[i] = entry.def;
    }
    let roster = UnitTable::from_slice(&defs);
    let mut order = [TechSlot::EMPTY; 22];
    for i in 0..19 {
        order[i] = TechSlot::Unit((2 + i) as u8);
    }
    // Exact `TECHLINE_SPECIALS` insertion order in `game.py:206-223`: copycat, thaumaturgy, metamagic.
    order[19] = TechSlot::Special(SpecialTech::Copycat);
    order[20] = TechSlot::Special(SpecialTech::Thaumaturgy);
    order[21] = TechSlot::Special(SpecialTech::Metamagic);
    (roster, order)
}

impl TechlineState {
    /// Construct a fresh techline from an explicit ordered slice of slots (`<= MAX_TECHLINE`).
    /// Starts on side 0's turn with `1` free credit (`credits_left = 1`) and Zombie-only `avail`.
    pub fn from_order(order_slice: &[TechSlot]) -> Self {
        assert!(
            order_slice.len() <= MAX_TECHLINE,
            "techline length {} exceeds MAX_TECHLINE {}",
            order_slice.len(),
            MAX_TECHLINE
        );
        let mut order = [TechSlot::EMPTY; MAX_TECHLINE];
        order[..order_slice.len()].copy_from_slice(order_slice);
        Self {
            order,
            len: order_slice.len() as u8,
            credits: [[0; MAX_TECHLINE]; 2],
            march_frontier: [0, 0],
            avail_this_turn: [ZOMBIE_AVAIL_BIT, ZOMBIE_AVAIL_BIT],
            teched: [0, 0],
            special_owned: [0, 0],
            special_used_this_turn: 0,
            thaumaturgy_active: [false, false],
            free_credit_left: true,
            extra_credits_bought: 0,
            completions_this_turn: 0,
            credits_left: 1,
            must_complete_count: 0,
        }
    }

    /// Construct a techline using the exact 2-pile randomized shuffle from
    /// `minions-python/minions/rules/game.py:5010-5043`:
    /// - Pin `top_first` at the head of pile 0 and `bottom_first` at the head of pile 1.
    /// - Uniformly shuffle all remaining items from `canonical`.
    /// - Split at `half = remaining.len() / 2`; sort each half by its original index in `canonical`.
    /// - Interleave `top[0], bottom[0], top[1], bottom[1], ...` to form `order`.
    pub fn new_two_pile_shuffled<R: Rng + ?Sized>(
        canonical: &[TechSlot],
        top_first: TechSlot,
        bottom_first: TechSlot,
        rng: &mut R,
    ) -> Self {
        assert!(
            canonical.len() <= MAX_TECHLINE,
            "canonical techline length {} exceeds MAX_TECHLINE {}",
            canonical.len(),
            MAX_TECHLINE
        );
        assert_ne!(top_first, bottom_first, "top_first and bottom_first must differ");
        let mut remaining: Vec<(usize, TechSlot)> = canonical
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, item)| item != top_first && item != bottom_first)
            .collect();
        remaining.shuffle(rng);
        let half = remaining.len() / 2;
        let mut top_tail = remaining[..half].to_vec();
        let mut bottom_tail = remaining[half..].to_vec();
        top_tail.sort_by_key(|&(idx, _)| idx);
        bottom_tail.sort_by_key(|&(idx, _)| idx);

        let mut top = Vec::with_capacity(1 + top_tail.len());
        top.push(top_first);
        top.extend(top_tail.into_iter().map(|(_, item)| item));

        let mut bottom = Vec::with_capacity(1 + bottom_tail.len());
        bottom.push(bottom_first);
        bottom.extend(bottom_tail.into_iter().map(|(_, item)| item));

        let max_pile_len = top.len().max(bottom.len());
        let mut interleaved = Vec::with_capacity(top.len() + bottom.len());
        for i in 0..max_pile_len {
            if i < top.len() {
                interleaved.push(top[i]);
            }
            if i < bottom.len() {
                interleaved.push(bottom[i]);
            }
        }
        Self::from_order(&interleaved)
    }

    /// Construct a fresh shuffled ordinary techline (`skeleton` top-first, `serpent` bottom-first)
    /// matching `_setup_techline_game` (`game.py:5010-5043`).
    pub fn new_ordinary_shuffled<R: Rng + ?Sized>(
        spells_wave: u8,
        rng: &mut R,
    ) -> (RosterRef, Self) {
        let (roster, canonical) = ordinary_techline_roster_and_order(spells_wave);
        let state = Self::new_two_pile_shuffled(&canonical, canonical[0], canonical[1], rng);
        (roster, state)
    }

    /// Active slice of techline slots.
    #[inline]
    pub fn slots(&self) -> &[TechSlot] {
        &self.order[..self.len as usize]
    }

    /// Return the two visual piles `(top, bottom)` reconstructed from the interleaved `order`.
    pub fn piles(&self) -> (Vec<TechSlot>, Vec<TechSlot>) {
        let n = self.len as usize;
        let top_len = n / 2;
        let mut top = Vec::with_capacity(top_len);
        let mut bottom = Vec::with_capacity(n - top_len);
        // For even `n`, top has `n/2` and bottom has `n/2`; for odd `n` (where `half = (n-2)/2`),
        // `top` has `1 + (n-2)/2 = n/2` and `bottom` has `n - n/2 = top.len() + 1`, so the final
        // unpaired element at index `n - 1` belongs to `bottom`.
        let paired = top_len * 2;
        let mut i = 0;
        while i < paired {
            top.push(self.order[i]);
            bottom.push(self.order[i + 1]);
            i += 2;
        }
        if paired < n {
            bottom.push(self.order[paired]);
        }
        (top, bottom)
    }

    /// Whether `side` owns special tech `sp`.
    #[inline]
    pub const fn has_special(&self, side: u8, sp: SpecialTech) -> bool {
        (self.special_owned[side as usize] & sp.bit()) != 0
    }

    /// Whether `side` has completed slot `idx` (`credits[side][idx] >= 2`).
    #[inline]
    pub fn is_completed(&self, side: u8, idx: usize) -> bool {
        idx < self.len as usize && self.credits[side as usize][idx] >= 2
    }

    /// Whether `side` is allowed to complete slot `idx` under unit exclusivity + Copycat
    /// (`game.py:5001-5008`).
    #[inline]
    pub fn can_complete_slot(&self, side: u8, idx: usize) -> bool {
        if idx >= self.len as usize {
            return false;
        }
        match self.order[idx] {
            TechSlot::Special(_) => true,
            TechSlot::Unit(_) => {
                let opp = (1 - side) as usize;
                if self.credits[opp][idx] < 2 {
                    return true;
                }
                self.has_special(side, SpecialTech::Copycat)
            }
        }
    }

    /// Whether `Tech(idx)` is a currently eligible completion target for `side`
    /// (`credits[side][idx] == 1` and allowed by exclusivity/Copycat).
    #[inline]
    pub fn is_tech_target(&self, side: u8, idx: usize) -> bool {
        idx < self.len as usize
            && self.credits[side as usize][idx] == 1
            && self.can_complete_slot(side, idx)
    }

    /// Count of currently eligible `Tech(idx)` completion targets for `side`.
    pub fn completable_target_count(&self, side: u8) -> u8 {
        let mut count = 0u8;
        for idx in 0..self.len as usize {
            if self.is_tech_target(side, idx) {
                count += 1;
            }
        }
        count
    }

    /// Whether `March` is geometrically available (there is an unmarched slot ahead).
    #[inline]
    pub const fn has_march_slot(&self, side: u8) -> bool {
        self.march_frontier[side as usize] < self.len
    }

    /// Whether `side` can activate `Metamagic` given current credits, `must_complete_count`,
    /// config, and whether the spell deck can draw one card per board.
    #[inline]
    pub const fn can_activate_metamagic(
        &self,
        cfg: TechlineConfig,
        side: u8,
        can_metamagic_draw: bool,
    ) -> bool {
        cfg.enable_special_techs
            && can_metamagic_draw
            && self.has_special(side, SpecialTech::Metamagic)
            && (self.special_used_this_turn & SPECIAL_METAMAGIC_BIT) == 0
            && self.credits_left > self.must_complete_count
    }

    /// Whether `side` can activate `Thaumaturgy` given current credits and `must_complete_count`.
    #[inline]
    pub const fn can_activate_thaumaturgy(&self, cfg: TechlineConfig, side: u8) -> bool {
        cfg.enable_special_techs
            && self.has_special(side, SpecialTech::Thaumaturgy)
            && (self.special_used_this_turn & SPECIAL_THAUMATURGY_BIT) == 0
            && self.credits_left > self.must_complete_count
    }

    /// Whether `side` can legally play `March` right now.
    #[inline]
    pub const fn can_march(&self, side: u8) -> bool {
        self.has_march_slot(side) && self.credits_left > self.must_complete_count
    }

    /// Whether `side` can legally buy an extra credit right now, returning `(legal, uses_precredit)`.
    pub fn buy_extra_credit_eligibility(
        &self,
        cfg: TechlineConfig,
        side: u8,
        num_boards: u8,
        m_eff: u16,
        can_draw_extra_spell: bool,
    ) -> (bool, bool) {
        if cfg.extra_credit_draws_spell && !can_draw_extra_spell {
            return (false, false);
        }
        let full_cost = cfg.extra_credit_cost(num_boards);
        if m_eff >= full_cost {
            return (true, false);
        }
        let refund = cfg.completion_refund(num_boards);
        let disc_cost = cfg.discounted_credit_cost(num_boards);
        if refund > 0
            && m_eff >= disc_cost
            && self.completable_target_count(side) > self.must_complete_count
            && self.credits_left.saturating_add(1) > self.must_complete_count
        {
            return (true, true);
        }
        (false, false)
    }

    /// Whether at least one credit-spending move (`March`, `Tech`, `ActivateMetamagic`,
    /// `ActivateThaumaturgy`) is legal for `side`.
    pub fn has_any_credit_spending_move(
        &self,
        cfg: TechlineConfig,
        side: u8,
        can_metamagic_draw: bool,
    ) -> bool {
        if self.credits_left == 0 {
            return false;
        }
        if self.can_march(side) {
            return true;
        }
        if self.completable_target_count(side) > 0 {
            return true;
        }
        if self.can_activate_metamagic(cfg, side, can_metamagic_draw) {
            return true;
        }
        self.can_activate_thaumaturgy(cfg, side)
    }

    /// Whether `EndGeneraling` is legal for `side`.
    ///
    /// Normally requires `credits_left == 0 && must_complete_count == 0`. If the techline is
    /// completely exhausted so no credit-spending move exists (and `must_complete_count == 0`),
    /// `EndGeneraling` is also legal to prevent soft-locking an unspendable free credit.
    pub fn can_end_generaling(
        &self,
        cfg: TechlineConfig,
        side: u8,
        can_metamagic_draw: bool,
    ) -> bool {
        if self.must_complete_count > 0 {
            return false;
        }
        self.credits_left == 0 || !self.has_any_credit_spending_move(cfg, side, can_metamagic_draw)
    }

    /// Enumerate all legal [`GeneralingMove`]s in canonical deterministic order.
    pub fn legal_moves(
        &self,
        cfg: TechlineConfig,
        side: u8,
        num_boards: u8,
        m_eff: u16,
        can_draw_extra_spell: bool,
        can_metamagic_draw: bool,
    ) -> Vec<GeneralingMove> {
        let mut out = Vec::with_capacity(self.len as usize + 4);
        if self.can_march(side) {
            out.push(GeneralingMove::March);
        }
        if self.credits_left > 0 {
            for idx in 0..self.len as usize {
                if self.is_tech_target(side, idx) {
                    out.push(GeneralingMove::Tech(idx as u8));
                }
            }
        }
        if self.can_activate_metamagic(cfg, side, can_metamagic_draw) {
            out.push(GeneralingMove::ActivateMetamagic);
        }
        if self.can_activate_thaumaturgy(cfg, side) {
            out.push(GeneralingMove::ActivateThaumaturgy);
        }
        let (can_buy, _) = self.buy_extra_credit_eligibility(
            cfg,
            side,
            num_boards,
            m_eff,
            can_draw_extra_spell,
        );
        if can_buy {
            out.push(GeneralingMove::BuyExtraCredit);
        }
        if self.can_end_generaling(cfg, side, can_metamagic_draw) {
            out.push(GeneralingMove::EndGeneraling);
        }
        out
    }

    /// Consume 1 credit (free credit first, then paid credit, matching `game.py:5144-5150`).
    fn consume_one_credit(&mut self) -> Result<()> {
        if self.credits_left == 0 {
            bail!("no tech credit available");
        }
        self.credits_left -= 1;
        if self.free_credit_left {
            self.free_credit_left = false;
        }
        Ok(())
    }

    /// Apply a legal [`GeneralingMove`], mutating `self` and `m_eff` in place.
    pub fn apply_move(
        &mut self,
        cfg: TechlineConfig,
        side: u8,
        num_boards: u8,
        m_eff: &mut u16,
        mv: GeneralingMove,
        can_draw_extra_spell: bool,
        can_metamagic_draw: bool,
    ) -> Result<GeneralingStepResult> {
        let s = side as usize;
        match mv {
            GeneralingMove::March => {
                if !self.can_march(side) {
                    bail!("illegal March: frontier={} len={} credits_left={} must_complete={}",
                        self.march_frontier[s], self.len, self.credits_left, self.must_complete_count);
                }
                self.consume_one_credit()?;
                let idx = self.march_frontier[s] as usize;
                self.credits[s][idx] = 1;
                self.march_frontier[s] += 1;
                debug_assert!(self.credits_left >= self.must_complete_count);
                Ok(GeneralingStepResult {
                    cost_paid: 0,
                    refund_gained: 0,
                    used_precredit_discount: false,
                    completed_slot: None,
                    triggers_extra_credit_spell_draw: false,
                    triggers_metamagic_spell_draws: false,
                    ends_generaling: false,
                })
            }
            GeneralingMove::Tech(idx_u8) => {
                let idx = idx_u8 as usize;
                if self.credits_left == 0 || !self.is_tech_target(side, idx) {
                    bail!(
                        "illegal Tech({}): credits_left={} slot_credits={}",
                        idx_u8,
                        self.credits_left,
                        self.credits[s].get(idx).copied().unwrap_or(0)
                    );
                }
                self.consume_one_credit()?;
                self.credits[s][idx] = 2;
                self.completions_this_turn = self.completions_this_turn.saturating_add(1);
                let slot = self.order[idx];
                match slot {
                    TechSlot::Unit(_) => {
                        self.teched[s] |= slot.unit_bit();
                    }
                    TechSlot::Special(sp) => {
                        self.special_owned[s] |= sp.bit();
                    }
                }
                let refund_gained = if self.must_complete_count > 0 {
                    self.must_complete_count -= 1;
                    0
                } else {
                    let r = cfg.completion_refund(num_boards);
                    *m_eff = m_eff.saturating_add(r);
                    r
                };
                debug_assert!(self.credits_left >= self.must_complete_count);
                Ok(GeneralingStepResult {
                    cost_paid: 0,
                    refund_gained,
                    used_precredit_discount: false,
                    completed_slot: Some(slot),
                    triggers_extra_credit_spell_draw: false,
                    triggers_metamagic_spell_draws: false,
                    ends_generaling: false,
                })
            }
            GeneralingMove::BuyExtraCredit => {
                let (can_buy, uses_precredit) = self.buy_extra_credit_eligibility(
                    cfg,
                    side,
                    num_boards,
                    *m_eff,
                    can_draw_extra_spell,
                );
                if !can_buy {
                    bail!(
                        "illegal BuyExtraCredit: m_eff={} num_boards={} must_complete={} completable={}",
                        *m_eff,
                        num_boards,
                        self.must_complete_count,
                        self.completable_target_count(side)
                    );
                }
                let cost_paid = if uses_precredit {
                    self.must_complete_count = self.must_complete_count.saturating_add(1);
                    cfg.discounted_credit_cost(num_boards)
                } else {
                    cfg.extra_credit_cost(num_boards)
                };
                *m_eff -= cost_paid;
                self.credits_left = self.credits_left.saturating_add(1);
                self.extra_credits_bought = self.extra_credits_bought.saturating_add(1);
                debug_assert!(self.credits_left >= self.must_complete_count);
                Ok(GeneralingStepResult {
                    cost_paid,
                    refund_gained: 0,
                    used_precredit_discount: uses_precredit,
                    completed_slot: None,
                    triggers_extra_credit_spell_draw: cfg.extra_credit_draws_spell,
                    triggers_metamagic_spell_draws: false,
                    ends_generaling: false,
                })
            }
            GeneralingMove::ActivateMetamagic => {
                if !self.can_activate_metamagic(cfg, side, can_metamagic_draw) {
                    bail!("illegal ActivateMetamagic");
                }
                self.consume_one_credit()?;
                self.special_used_this_turn |= SPECIAL_METAMAGIC_BIT;
                debug_assert!(self.credits_left >= self.must_complete_count);
                Ok(GeneralingStepResult {
                    cost_paid: 0,
                    refund_gained: 0,
                    used_precredit_discount: false,
                    completed_slot: None,
                    triggers_extra_credit_spell_draw: false,
                    triggers_metamagic_spell_draws: true,
                    ends_generaling: false,
                })
            }
            GeneralingMove::ActivateThaumaturgy => {
                if !self.can_activate_thaumaturgy(cfg, side) {
                    bail!("illegal ActivateThaumaturgy");
                }
                self.consume_one_credit()?;
                self.special_used_this_turn |= SPECIAL_THAUMATURGY_BIT;
                self.thaumaturgy_active[s] = true;
                debug_assert!(self.credits_left >= self.must_complete_count);
                Ok(GeneralingStepResult {
                    cost_paid: 0,
                    refund_gained: 0,
                    used_precredit_discount: false,
                    completed_slot: None,
                    triggers_extra_credit_spell_draw: false,
                    triggers_metamagic_spell_draws: false,
                    ends_generaling: false,
                })
            }
            GeneralingMove::EndGeneraling => {
                if !self.can_end_generaling(cfg, side, can_metamagic_draw) {
                    bail!(
                        "illegal EndGeneraling: credits_left={} must_complete={}",
                        self.credits_left,
                        self.must_complete_count
                    );
                }
                // Discard any unspendable free credit when techline is exhausted.
                self.credits_left = 0;
                self.free_credit_left = false;
                Ok(GeneralingStepResult {
                    cost_paid: 0,
                    refund_gained: 0,
                    used_precredit_discount: false,
                    completed_slot: None,
                    triggers_extra_credit_spell_draw: false,
                    triggers_metamagic_spell_draws: false,
                    ends_generaling: true,
                })
            }
        }
    }

    /// End-of-turn techline transition for `side` (handing turn to `opp = 1 - side`):
    /// - Syncs `avail_this_turn[opp] |= teched[opp]` at the start of `opp`'s turn so units
    ///   completed by a side on turn `T` stay locked during `T` (ply 1) and the opponent's reply
    ///   (ply 2), becoming buyable at the start of that side's *next* turn (ply 3), matching
    ///   `minions-python/_sync_techline_research` (`game.py:5152-5162, 5321, 9534`).
    /// - Clears opponent's active Thaumaturgy flag (`thaumaturgy_active[1 - side] = false`), since
    ///   `side` just paid that EOT income penalty (`game.py:9937`).
    /// - Resets per-turn generaling counters and grants `1` free credit to `opp`.
    pub fn end_turn(&mut self, side: u8) {
        let s = side as usize;
        let opp = 1 - s;
        self.avail_this_turn[opp] |= self.teched[opp];
        self.thaumaturgy_active[opp] = false;
        self.special_used_this_turn = 0;
        self.free_credit_left = true;
        self.extra_credits_bought = 0;
        self.completions_this_turn = 0;
        self.credits_left = 1;
        self.must_complete_count = 0;
    }

    /// Thaumaturgy income penalty applied to each board of `side` at `side`'s EOT
    /// (`game.py:8971-8973`).
    #[inline]
    pub const fn eot_thaumaturgy_penalty_per_board(&self, cfg: TechlineConfig, side: u8) -> u16 {
        let opp = (1 - side) as usize;
        if self.thaumaturgy_active[opp] {
            cfg.thaumaturgy_penalty_for_board()
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use crate::techline::{
        ordinary_techline_roster_and_order, GeneralingMove, SpecialTech, TechSlot, TechlineConfig,
        TechlineState, SPECIAL_COPYCAT_BIT, SPECIAL_METAMAGIC_BIT, SPECIAL_THAUMATURGY_BIT,
        ZOMBIE_AVAIL_BIT,
    };

    #[test]
    fn two_pile_shuffle_invariants_match_minions_python() {
        let (_roster, canonical) = ordinary_techline_roster_and_order(6);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let tl = TechlineState::new_two_pile_shuffled(&canonical, canonical[0], canonical[1], &mut rng);
        assert_eq!(tl.len, 22);
        assert_eq!(tl.order[0], canonical[0]); // skeleton pinned top-first
        assert_eq!(tl.order[1], canonical[1]); // serpent pinned bottom-first
        let (top, bottom) = tl.piles();
        assert_eq!(top.len(), 11);
        assert_eq!(bottom.len(), 11);
        assert_eq!(top[0], canonical[0]);
        assert_eq!(bottom[0], canonical[1]);

        let pos = |slot: TechSlot| canonical.iter().position(|&x| x == slot).unwrap();
        for w in top[1..].windows(2) {
            assert!(pos(w[0]) < pos(w[1]), "top pile tail must preserve canonical order");
        }
        for w in bottom[1..].windows(2) {
            assert!(pos(w[0]) < pos(w[1]), "bottom pile tail must preserve canonical order");
        }
        // Every canonical item appears exactly once.
        for &item in &canonical {
            assert_eq!(tl.slots().iter().filter(|&&x| x == item).count(), 1);
        }
    }

    #[test]
    fn precredit_4n_buy_prevents_underflow_and_march_exploit() {
        let cfg = TechlineConfig::LOCKED;
        let order = [
            TechSlot::Unit(2),
            TechSlot::Unit(3),
            TechSlot::Special(SpecialTech::Metamagic),
        ];
        let mut tl = TechlineState::from_order(&order);
        let num_boards = 2u8; // 5n = 10, 4n = 8, refund = 2

        // Turn 0, side 0 starts with m_eff = 8 (4n), 0 completable targets: cannot buy $4n before March.
        let mut m_eff = 8u16;
        let (can_buy, _) = tl.buy_extra_credit_eligibility(cfg, 0, num_boards, m_eff, true);
        assert!(!can_buy, "cannot buy $4n with 0 completable targets");

        // March slot 0 using free credit -> credits_left = 0, completable = 1.
        tl.apply_move(cfg, 0, num_boards, &mut m_eff, GeneralingMove::March, true, false)
            .unwrap();
        assert_eq!(tl.credits_left, 0);
        assert_eq!(tl.completable_target_count(0), 1);

        // Now BuyExtraCredit at $4n = 8 is legal!
        let (can_buy, precredit) = tl.buy_extra_credit_eligibility(cfg, 0, num_boards, m_eff, true);
        assert!(can_buy && precredit);
        let res = tl
            .apply_move(cfg, 0, num_boards, &mut m_eff, GeneralingMove::BuyExtraCredit, true, false)
            .unwrap();
        assert_eq!(res.cost_paid, 8);
        assert!(res.used_precredit_discount);
        assert_eq!(m_eff, 0);
        assert_eq!(tl.credits_left, 1);
        assert_eq!(tl.must_complete_count, 1);

        // March and EndGeneraling MUST be illegal while credits_left == must_complete_count == 1!
        assert!(!tl.can_march(0));
        assert!(!tl.can_end_generaling(cfg, 0, false));
        assert!(tl
            .apply_move(cfg, 0, num_boards, &mut m_eff, GeneralingMove::March, true, false)
            .is_err());
        assert!(tl
            .apply_move(cfg, 0, num_boards, &mut m_eff, GeneralingMove::EndGeneraling, true, false)
            .is_err());

        // Completing Tech(0) pays $0 additional refund (already pre-credited) and clears must_complete_count.
        let res_tech = tl
            .apply_move(cfg, 0, num_boards, &mut m_eff, GeneralingMove::Tech(0), true, false)
            .unwrap();
        assert_eq!(res_tech.refund_gained, 0);
        assert_eq!(m_eff, 0);
        assert_eq!(tl.credits_left, 0);
        assert_eq!(tl.must_complete_count, 0);
        assert_eq!(tl.teched[0], 1u32 << 2);
        // Ply-3 unlock delay: NOT in avail_this_turn yet!
        assert_eq!(tl.avail_this_turn[0], ZOMBIE_AVAIL_BIT);

        // EndGeneraling now legal; Unit(2) stays locked during ply 2 (side 1's turn)
        // and unlocks at start of ply 3 (after end_turn(1))!
        tl.apply_move(cfg, 0, num_boards, &mut m_eff, GeneralingMove::EndGeneraling, true, false)
            .unwrap();
        tl.end_turn(0);
        assert_eq!(tl.avail_this_turn[0], ZOMBIE_AVAIL_BIT, "still locked on ply 2");
        tl.end_turn(1);
        assert_eq!(
            tl.avail_this_turn[0],
            ZOMBIE_AVAIL_BIT | (1u32 << 2),
            "unlocked on ply 3"
        );
    }

    #[test]
    fn copycat_metamagic_thaumaturgy_and_exclusivity() {
        let cfg = TechlineConfig::LOCKED;
        let order = [
            TechSlot::Unit(2),
            TechSlot::Special(SpecialTech::Copycat),
            TechSlot::Special(SpecialTech::Metamagic),
            TechSlot::Special(SpecialTech::Thaumaturgy),
        ];
        let mut tl = TechlineState::from_order(&order);
        let mut m0 = 20u16;

        // Side 0 marches & techs Unit(2).
        tl.apply_move(cfg, 0, 1, &mut m0, GeneralingMove::March, true, false).unwrap();
        tl.apply_move(cfg, 0, 1, &mut m0, GeneralingMove::BuyExtraCredit, true, false).unwrap();
        let r = tl.apply_move(cfg, 0, 1, &mut m0, GeneralingMove::Tech(0), true, false).unwrap();
        assert_eq!(r.refund_gained, 1);
        assert_eq!(m0, 16); // 20 - 5 + 1
        tl.end_turn(0);

        // Side 1 marches Unit(2) and Copycat; Unit(2) is blocked until Copycat is completed.
        let mut m1 = 50u16;
        tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::March, true, false).unwrap();
        assert!(!tl.is_tech_target(1, 0), "Unit(2) blocked by side 0 without Copycat");

        tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::BuyExtraCredit, true, false).unwrap();
        tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::March, true, false).unwrap();
        tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::BuyExtraCredit, true, false).unwrap();
        tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::Tech(1), true, false).unwrap();
        assert_eq!(tl.special_owned[1] & SPECIAL_COPYCAT_BIT, SPECIAL_COPYCAT_BIT);
        assert!(tl.is_tech_target(1, 0), "Copycat immediately unlocks opponent-owned Unit(2)");

        // Side 1 completes Unit(2), marches & completes Metamagic and Thaumaturgy, activates both once.
        tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::BuyExtraCredit, true, false).unwrap();
        tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::Tech(0), true, false).unwrap();
        assert_ne!(tl.teched[1] & (1u32 << 2), 0);

        // March + Tech Metamagic (slot 2) & Thaumaturgy (slot 3).
        for _ in 0..4 {
            tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::BuyExtraCredit, true, false).unwrap();
        }
        tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::March, true, true).unwrap();
        tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::Tech(2), true, true).unwrap();
        tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::March, true, true).unwrap();
        tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::Tech(3), true, true).unwrap();
        assert_ne!(tl.special_owned[1] & SPECIAL_METAMAGIC_BIT, 0);
        assert_ne!(tl.special_owned[1] & SPECIAL_THAUMATURGY_BIT, 0);

        // Activate each once per turn.
        tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::BuyExtraCredit, true, true).unwrap();
        let rm = tl
            .apply_move(cfg, 1, 1, &mut m1, GeneralingMove::ActivateMetamagic, true, true)
            .unwrap();
        assert!(rm.triggers_metamagic_spell_draws);
        assert!(!tl.can_activate_metamagic(cfg, 1, true), "Metamagic is once per turn");

        tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::BuyExtraCredit, true, true).unwrap();
        tl.apply_move(cfg, 1, 1, &mut m1, GeneralingMove::ActivateThaumaturgy, true, true)
            .unwrap();
        assert!(tl.thaumaturgy_active[1]);
        assert!(!tl.can_activate_thaumaturgy(cfg, 1), "Thaumaturgy is once per turn");

        // End side 1's turn -> side 0 now faces Thaumaturgy penalty = $2/board.
        tl.end_turn(1);
        assert_eq!(tl.eot_thaumaturgy_penalty_per_board(cfg, 0), 2);
        assert_eq!(tl.eot_thaumaturgy_penalty_per_board(cfg, 1), 0);

        // End side 0's turn -> opponent's Thaumaturgy penalty is consumed and cleared.
        tl.end_turn(0);
        assert!(!tl.thaumaturgy_active[1]);
        assert_eq!(tl.eot_thaumaturgy_penalty_per_board(cfg, 0), 0);
    }

    #[test]
    fn exhausted_techline_allows_end_generaling_without_deadlock() {
        let cfg = TechlineConfig::LOCKED;
        let order = [TechSlot::Unit(2)];
        let mut tl = TechlineState::from_order(&order);
        let mut m = 10u16;
        tl.apply_move(cfg, 0, 1, &mut m, GeneralingMove::March, true, false).unwrap();
        tl.apply_move(cfg, 0, 1, &mut m, GeneralingMove::BuyExtraCredit, true, false).unwrap();
        tl.apply_move(cfg, 0, 1, &mut m, GeneralingMove::Tech(0), true, false).unwrap();
        tl.end_turn(0);
        tl.end_turn(1);
        // Back to side 0: slot 0 already completed, march_frontier == len, credits_left == 1.
        assert_eq!(tl.credits_left, 1);
        assert!(tl.can_end_generaling(cfg, 0, false));
        let res = tl
            .apply_move(cfg, 0, 1, &mut m, GeneralingMove::EndGeneraling, true, false)
            .unwrap();
        assert!(res.ends_generaling);
        assert_eq!(tl.credits_left, 0);
    }
}
