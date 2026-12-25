//! Multi-board match state (`B_MAX = 5`) integrating the shared techline, shared non-negative
//! money pool with max-doom-rebate baseline, independent per-team spell decks (`TeamSpellPool`),
//! sequential `BuyExtraCredit / ActivateMetamagic -> SpellRevealChance`, single EOT offer-row
//! flush, and strict no-simultaneous-draw win resolution.

use std::sync::Arc;

use anyhow::{anyhow, bail, ensure, Result};
use playground_core::Game;
use serde::{Deserialize, Serialize};
use serde_json::{from_slice as json_from_slice, to_vec as json_to_vec};
use zstd::stream::{decode_all as zstd_decode_all, encode_all as zstd_encode_all};

use crate::game::{net_worth, BoardStepDelta, Minions, MinionsMove, MinionsState};
use crate::spells::{
    draw_weighted_from_counts, full_deck_counts, multiset_total, DeckMode, OfferPool,
    PerTeamSide1Deck, SpellId, MAX_OFFER, NUM_SPELLS,
};
use crate::techline::{
    GeneralingMove, GeneralingStepResult, SpecialTech, TechSlot, TechlineConfig, TechlineState,
};
use crate::tree_save::{hex, unhex};
use crate::units::Unit;

/// Maximum number of simultaneous boards supported in a match.
pub const B_MAX: usize = 5;

/// Wire prefix for stateless zstd+hex serialized [`MatchState`] UI tokens.
pub const MATCH_TOKEN_PREFIX: &str = "m1:";

/// High-level phase within a turn of [`MatchState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TurnPhase {
    /// Active team executes sequential techline moves (`March`, `Tech`, `BuyExtraCredit`,
    /// `ActivateMetamagic`, `ActivateThaumaturgy`, `EndGeneraling`).
    Generaling,
    /// Chance node resolving mover-own-deck card reveal(s) triggered by `BuyExtraCredit` or
    /// `ActivateMetamagic`.
    SpellRevealChance,
    /// Active team plays all `num_boards` boards under the remaining effective budget `m_eff_rem`
    /// and shared `B + 1 + k` offer row.
    BoardPlay,
    /// Chance transition between sides: draws the upcoming mover's initial `B + 1` offer row
    /// from the upcoming mover's own deck and refreshes the turn's max-doom-rebate baseline.
    BetweenColorChance,
}

/// Which spell reveal is pending during [`TurnPhase::SpellRevealChance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PendingSpellReveal {
    None,
    /// Draw 1 card from mover's own deck into `TeamSpellPool::offer_row`.
    ExtraCreditOffer,
    /// Draw 1 card per active board (`next_board..num_boards`) from mover's own deck directly
    /// into each board's mover hand (`ActivateMetamagic`).
    MetamagicHands { next_board: u8 },
}

/// Independent per-team spell decks + active team's shared `B + 1 + k` offer row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TeamSpellPool {
    /// Active spell-wave bitmask determining `full_deck_counts(active_mask)` per team.
    pub active_mask: u64,
    /// Independent per-team SplitMix64 RNG seeds.
    pub deck_seed: [u64; 2],
    /// Remaining unseen draw pile per team.
    pub deck_counts: [[u8; NUM_SPELLS]; 2],
    /// Publicly cast or discarded spells since each team's last reshuffle.
    pub pub_spent: [[u8; NUM_SPELLS]; 2],
    /// Unpicked offer-row cards flushed at EOT since each team's last reshuffle.
    pub passed: [[u8; NUM_SPELLS]; 2],
    /// Public count of unpicked cards flushed per team since its last reshuffle.
    pub pub_passed_cnt: [u8; 2],
    /// Active team's `B + 1 + k` offer row (`len <= MAX_OFFER = 24`).
    pub offer_row: OfferPool,
}

impl TeamSpellPool {
    /// Create independent full decks for both teams under `active_mask`.
    pub fn new(active_mask: u64, deck_seeds: [u64; 2]) -> Self {
        let full = full_deck_counts(active_mask);
        Self {
            active_mask,
            deck_seed: deck_seeds,
            deck_counts: [full, full],
            pub_spent: [[0; NUM_SPELLS]; 2],
            passed: [[0; NUM_SPELLS]; 2],
            pub_passed_cnt: [0, 0],
            offer_row: OfferPool::EMPTY,
        }
    }

    /// Cards currently sitting in `side`'s draw pile (before reshuffling).
    #[inline]
    pub fn total_in_deck(&self, side: u8) -> u16 {
        multiset_total(&self.deck_counts[side as usize])
    }

    /// Total cards available to draw for `side`, including `pub_spent[side] + passed[side]` that
    /// would be reshuffled if `deck_counts[side]` empties.
    #[inline]
    pub fn total_reshuffleable(&self, side: u8) -> u16 {
        let s = side as usize;
        multiset_total(&self.deck_counts[s])
            + multiset_total(&self.pub_spent[s])
            + multiset_total(&self.passed[s])
    }

    /// Reshuffle `side`'s own `pub_spent[side] + passed[side]` back into `deck_counts[side]`
    /// (matching `spells.rs:1445`, strictly isolated from the opponent's deck!).
    pub fn reshuffle(&mut self, side: u8) {
        let s = side as usize;
        for i in 0..NUM_SPELLS {
            let add = u16::from(self.pub_spent[s][i]) + u16::from(self.passed[s][i]);
            self.deck_counts[s][i] = self.deck_counts[s][i].saturating_add(add as u8);
            self.pub_spent[s][i] = 0;
            self.passed[s][i] = 0;
        }
        self.pub_passed_cnt[s] = 0;
    }

    /// Draw 1 weighted-random card from `side`'s own deck, reshuffling `side`'s own
    /// `pub_spent + passed` if `deck_counts[side]` is empty.
    pub fn draw_one(&mut self, side: u8) -> Option<SpellId> {
        let s = side as usize;
        if multiset_total(&self.deck_counts[s]) == 0 {
            self.reshuffle(side);
        }
        draw_weighted_from_counts(&mut self.deck_counts[s], &mut self.deck_seed[s])
    }

    /// Deterministically draw a specific `spell` from `side`'s own deck (for search chance
    /// branching and differential replay), reshuffling first if `deck_counts[side]` is empty.
    pub fn draw_specific(&mut self, side: u8, spell: SpellId) -> bool {
        let s = side as usize;
        if multiset_total(&self.deck_counts[s]) == 0 {
            self.reshuffle(side);
        }
        let idx = spell.index();
        if self.deck_counts[s][idx] == 0 {
            return false;
        }
        self.deck_counts[s][idx] -= 1;
        true
    }

    /// Draw the initial `B + 1` offer-row cards from `side`'s own deck at turn start.
    /// Returns the number of cards actually drawn.
    pub fn draw_initial_offer_row(&mut self, side: u8, num_boards: u8) -> usize {
        self.offer_row = OfferPool::EMPTY;
        let target = (num_boards as usize + 1).min(MAX_OFFER);
        let mut drawn = 0usize;
        for _ in 0..target {
            let Some(card) = self.draw_one(side) else {
                break;
            };
            if self.offer_row.push(card) {
                drawn += 1;
            }
        }
        drawn
    }

    /// Draw 1 extra offer card from `side`'s own deck and append it to `offer_row`
    /// (for `BuyExtraCredit` -> `SpellRevealChance`).
    pub fn draw_extra_offer_card(&mut self, side: u8) -> Option<SpellId> {
        if self.offer_row.len() >= MAX_OFFER {
            return None;
        }
        let card = self.draw_one(side)?;
        let pushed = self.offer_row.push(card);
        debug_assert!(pushed);
        Some(card)
    }

    /// Push a deterministically chosen `card` (drawn from `side`'s own deck) onto `offer_row`.
    pub fn draw_specific_extra_offer_card(&mut self, side: u8, card: SpellId) -> Result<()> {
        if self.offer_row.len() >= MAX_OFFER {
            bail!("offer row full (len = {})", self.offer_row.len());
        }
        if !self.draw_specific(side, card) {
            bail!("card {:?} unavailable in side {} deck", card, side);
        }
        let pushed = self.offer_row.push(card);
        debug_assert!(pushed);
        Ok(())
    }

    /// Single EOT flush of all unpicked cards in `offer_row` into `passed[side]`, then clear
    /// `offer_row`. Every slot `i < offer_row.len()` with `(picked_slots_mask & (1 << i)) == 0`
    /// is flushed once (never per board!).
    pub fn flush_unpicked_offers(&mut self, side: u8, picked_slots_mask: u32) {
        let s = side as usize;
        let len = self.offer_row.len();
        for i in 0..len {
            if (picked_slots_mask & (1u32 << i)) == 0 {
                let card = self.offer_row.cards[i];
                self.passed[s][card.index()] = self.passed[s][card.index()].saturating_add(1);
                self.pub_passed_cnt[s] = self.pub_passed_cnt[s].saturating_add(1);
            }
        }
        self.offer_row = OfferPool::EMPTY;
    }

    /// Record a cast or discarded card into `pub_spent[side]`.
    #[inline]
    pub fn record_spent(&mut self, side: u8, card: SpellId, count: u8) {
        let s = side as usize;
        let idx = card.index();
        self.pub_spent[s][idx] = self.pub_spent[s][idx].saturating_add(count);
    }

    /// Verify exact per-team deck conservation for `side`:
    /// `deck_counts[s] + pub_spent[s] + passed[s] + sum_b hands_b[s] + (offer_row if active) == full_deck_counts`.
    pub fn check_conservation(
        &self,
        side: u8,
        board_hands: &[Option<&[u8; NUM_SPELLS]>],
        is_active_offer_side: bool,
    ) -> bool {
        let s = side as usize;
        let full = full_deck_counts(self.active_mask);
        let mut sum = [0u16; NUM_SPELLS];
        for i in 0..NUM_SPELLS {
            sum[i] = u16::from(self.deck_counts[s][i])
                + u16::from(self.pub_spent[s][i])
                + u16::from(self.passed[s][i]);
        }
        for hand_opt in board_hands {
            if let Some(hand) = hand_opt {
                for i in 0..NUM_SPELLS {
                    sum[i] += u16::from(hand[i]);
                }
            }
        }
        if is_active_offer_side {
            for &card in self.offer_row.as_slice() {
                sum[card.index()] += 1;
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

/// Curried CGT transition delta emitted by one board turn using the max-doom-rebate baseline.
///
/// Every monetary quantity is strictly unsigned `u16`:
/// - `adjusted_spend_me = buy_spend + (max_doom_rebate - doom_rebate_collected) >= 0`
///   (collecting max doom rebate and buying nothing equals `0`).
/// - Cross-board budget legality is simply `sum_b adjusted_spend_me <= m_eff_rem`.
/// - EOT money update is `money[me] = m_eff_rem - sum_b adjusted_spend_me + sum_b eot_income_me`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoardDelta {
    /// Total raw buy spend on this board during the turn.
    pub buy_spend: u16,
    /// Actual mid-turn friendly `ImpendingDoom` rebate collected on this board.
    pub doom_rebate_collected: u16,
    /// Turn-start upper bound `board.max_collectable_doom_rebate(side)` on this board.
    pub max_doom_rebate: u16,
    /// Unsigned adjusted spend relative to the max-doom baseline:
    /// `buy_spend + (max_doom_rebate - doom_rebate_collected)`.
    pub adjusted_spend_me: u16,
    /// End-of-turn income on this board (including any EOT doom rebates +
    /// `max(0, graveyards_held + base_income - thaumaturgy_penalty)`).
    pub eot_income_me: u16,
    /// Immediate opponent rebates from enemy units killed on this board.
    pub rebate_opp: u16,
    /// Points scored by active side (`me`) on this board (`0` or `1`).
    pub d_points_me: u8,
    /// Points scored by opponent (`opp`) on this board (`0` or `1`).
    pub d_points_opp: u8,
    /// Offer-row slot index claimed by this board on Ply 1 (`MatchState` flushes all unpicked
    /// slots into `TeamSpellPool.passed[side]` once at EOT).
    pub offer_pick_slot: Option<u8>,
    /// Resulting board state after the board turn completes.
    pub next_board: MinionsState,
}

impl From<BoardStepDelta> for BoardDelta {
    fn from(d: BoardStepDelta) -> Self {
        Self {
            buy_spend: d.buy_spend,
            doom_rebate_collected: d.doom_rebate_collected,
            max_doom_rebate: d.max_doom_rebate,
            adjusted_spend_me: d.adjusted_spend_me,
            eot_income_me: d.eot_income_me,
            rebate_opp: d.rebate_opp,
            d_points_me: d.d_points_me,
            d_points_opp: d.d_points_opp,
            offer_pick_slot: d.offer_pick_slot,
            next_board: d.next_board,
        }
    }
}

/// Complete multi-board Minions match state (`1 <= num_boards <= B_MAX = 5`).
#[derive(Clone, Debug)]
pub struct MatchState {
    pub num_boards: u8,
    pub boards: [Option<MinionsState>; B_MAX],
    pub techline_cfg: Option<TechlineConfig>,
    pub techline: Option<TechlineState>,
    /// Authoritative strictly non-negative shared money pool (no debt state, no EOT rollback).
    pub money: [u16; 2],
    pub scores: [u8; 2],
    /// Configurable match win threshold (`>= 1`).
    pub points_to_win: u8,
    pub turn: u16,
    pub turn_cap: u16,
    pub side: u8,
    pub phase: TurnPhase,
    pub pending_reveal: PendingSpellReveal,
    /// `0` = ongoing, `1` = side 0 wins, `2` = side 1 wins.
    pub winner: u8,
    pub spell_pool: Option<TeamSpellPool>,
    /// Turn-start per-board max collectable mid-turn `ImpendingDoom` rebate for `side`.
    pub r_doom_board: [u16; B_MAX],
    /// Sum of `r_doom_board[0..num_boards]`.
    pub r_doom_total: u16,
    /// Remaining effective turn budget (`money[side] + r_doom_total` before generaling, updated
    /// strictly as `u16` by `BuyExtraCredit` and `Tech` refunds).
    pub m_eff_rem: u16,
}

impl MatchState {
    /// Construct a new multi-board match from `boards_slice` (`1..=B_MAX` boards).
    ///
    /// Automatically initializes:
    /// - `money`: passed starting money (authoritative match pool).
    /// - `r_doom_board`, `r_doom_total`, and `m_eff_rem = money[side] + r_doom_total`.
    /// - `offer_row`: if `spell_pool` is `Some` and its `offer_row` is currently empty, draws the
    ///   initial `B + 1` offer cards from `side`'s own deck.
    /// - `phase`: `TurnPhase::Generaling` if `techline` is `Some`, else `TurnPhase::BoardPlay`.
    pub fn new(
        boards_slice: Vec<MinionsState>,
        techline_cfg: Option<TechlineConfig>,
        techline: Option<TechlineState>,
        money: [u16; 2],
        points_to_win: u8,
        turn_cap: u16,
        side: u8,
        mut spell_pool: Option<TeamSpellPool>,
    ) -> Result<Self> {
        let n = boards_slice.len();
        if n == 0 || n > B_MAX {
            bail!("num_boards must be in 1..={} (got {})", B_MAX, n);
        }
        if points_to_win == 0 {
            bail!("points_to_win must be >= 1");
        }
        if techline.is_some() != techline_cfg.is_some() {
            bail!("techline and techline_cfg must both be Some or both be None");
        }
        let mut boards: [Option<MinionsState>; B_MAX] = [None, None, None, None, None];
        for (i, mut b) in boards_slice.into_iter().enumerate() {
            b.side = side;
            b.money = money;
            b.scores = [0, 0];
            b.points_to_win = points_to_win;
            b.turn = 0;
            b.turn_cap = turn_cap;
            if let Some(ref tl) = techline {
                b.avail = tl.avail_this_turn;
            }
            boards[i] = Some(b);
        }
        if let Some(ref mut pool) = spell_pool {
            if pool.offer_row.is_empty() {
                pool.draw_initial_offer_row(side, n as u8);
            }
        }
        let phase = if techline.is_some() {
            TurnPhase::Generaling
        } else {
            TurnPhase::BoardPlay
        };
        let mut st = Self {
            num_boards: n as u8,
            boards,
            techline_cfg,
            techline,
            money,
            scores: [0, 0],
            points_to_win,
            turn: 0,
            turn_cap,
            side,
            phase,
            pending_reveal: PendingSpellReveal::None,
            winner: 0,
            spell_pool,
            r_doom_board: [0; B_MAX],
            r_doom_total: 0,
            m_eff_rem: 0,
        };
        st.refresh_turn_doom_baseline();
        st.sync_boards_public_view();
        Ok(st)
    }

    /// Recompute `r_doom_board[0..num_boards]`, `r_doom_total`, and reset
    /// `m_eff_rem = money[side] + r_doom_total` at the start of `side`'s turn.
    pub fn refresh_turn_doom_baseline(&mut self) {
        self.r_doom_board = [0; B_MAX];
        let mut total = 0u16;
        for b in 0..self.num_boards as usize {
            if let Some(ref board) = self.boards[b] {
                let r = board.max_collectable_doom_rebate(self.side);
                self.r_doom_board[b] = r;
                total = total.saturating_add(r);
            }
        }
        self.r_doom_total = total;
        self.m_eff_rem = self.money[self.side as usize].saturating_add(total);
    }

    /// Sync authoritative match-global scalars (`scores`, `points_to_win`, `turn`, `turn_cap`,
    /// `side`, `avail`) and per-team spell pool state (`deck_mode`, `deck_counts`, `pub_spent`,
    /// `passed`, `pub_passed_cnt`, `per_team_side1`, and optionally `offered`) onto one board.
    fn sync_single_board_view(&self, board: &mut MinionsState, include_offer: bool) {
        board.side = self.side;
        board.scores = self.scores;
        board.points_to_win = self.points_to_win;
        board.turn = self.turn;
        board.turn_cap = self.turn_cap;
        if let Some(tl) = self.techline {
            board.avail = tl.avail_this_turn;
        }
        if let Some(ref pool) = self.spell_pool {
            if let Some(sp) = board.spells.as_deref_mut() {
                let mut cold = (*sp.cold).clone();
                cold.deck_mode = DeckMode::PerTeamDeck;
                cold.active_mask = pool.active_mask;
                cold.deck_counts = pool.deck_counts[0];
                cold.pub_spent = pool.pub_spent[0];
                cold.passed = pool.passed;
                cold.pub_passed_cnt = pool.pub_passed_cnt;
                cold.per_team_side1 = Some(Box::new(PerTeamSide1Deck {
                    deck_counts: pool.deck_counts[1],
                    pub_spent: pool.pub_spent[1],
                }));
                cold.offered = if include_offer && !pool.offer_row.is_empty() {
                    Some(pool.offer_row)
                } else {
                    None
                };
                sp.cold = Arc::new(cold);
            }
        }
    }

    /// Sync each board's match-global scalars (`scores`, `points_to_win`, `turn`, `turn_cap`,
    /// `side`, `avail`) and per-team spell pool state (`deck_counts`, `pub_spent`, `passed`,
    /// `pub_passed_cnt`, `per_team_side1`, `offered`) from the authoritative `MatchState`.
    pub fn sync_boards_public_view(&mut self) {
        let include_offer = matches!(
            self.phase,
            TurnPhase::Generaling | TurnPhase::SpellRevealChance | TurnPhase::BoardPlay
        );
        let n = self.num_boards as usize;
        for b in 0..n {
            if let Some(mut board) = self.boards[b].take() {
                self.sync_single_board_view(&mut board, include_offer);
                self.boards[b] = Some(board);
            }
        }
    }

    /// Whether `BuyExtraCredit` can legally draw an extra spell into `offer_row`.
    #[inline]
    pub fn can_draw_extra_credit_spell(&self) -> bool {
        match self.spell_pool {
            None => true,
            Some(ref pool) => {
                pool.offer_row.len() < MAX_OFFER && pool.total_reshuffleable(self.side) > 0
            }
        }
    }

    /// Whether `ActivateMetamagic` can legally draw 1 spell per board from mover's own deck.
    #[inline]
    pub fn can_draw_metamagic_spells(&self) -> bool {
        match self.spell_pool {
            None => false,
            Some(ref pool) => pool.total_reshuffleable(self.side) >= u16::from(self.num_boards),
        }
    }

    /// Enumerate all legal [`GeneralingMove`]s for the current state (empty unless
    /// `phase == TurnPhase::Generaling && winner == 0`).
    pub fn legal_generaling_moves(&self) -> Vec<GeneralingMove> {
        if self.winner != 0 || self.phase != TurnPhase::Generaling {
            return Vec::new();
        }
        let (Some(cfg), Some(tl)) = (self.techline_cfg, self.techline) else {
            return Vec::new();
        };
        tl.legal_moves(
            cfg,
            self.side,
            self.num_boards,
            self.m_eff_rem,
            self.can_draw_extra_credit_spell(),
            self.can_draw_metamagic_spells(),
        )
    }

    /// Apply one [`GeneralingMove`] during `TurnPhase::Generaling` and return the detailed
    /// [`GeneralingStepResult`] (costs, refunds, completion, spell reveal triggers).
    ///
    /// Transitions:
    /// - `BuyExtraCredit` (when spells active & `extra_credit_draws_spell`) ->
    ///   `TurnPhase::SpellRevealChance` (`PendingSpellReveal::ExtraCreditOffer`).
    /// - `ActivateMetamagic` (when spells active) ->
    ///   `TurnPhase::SpellRevealChance` (`PendingSpellReveal::MetamagicHands { next_board: 0 }`).
    /// - `EndGeneraling` -> `TurnPhase::BoardPlay`.
    pub fn apply_generaling_move_detailed(
        &mut self,
        mv: GeneralingMove,
    ) -> Result<GeneralingStepResult> {
        if self.winner != 0 {
            bail!("match already finished (winner = {})", self.winner);
        }
        if self.phase != TurnPhase::Generaling {
            bail!("apply_generaling_move requires TurnPhase::Generaling (got {:?})", self.phase);
        }
        let Some(cfg) = self.techline_cfg else {
            bail!("techline not enabled");
        };
        let can_extra = self.can_draw_extra_credit_spell();
        let can_meta = self.can_draw_metamagic_spells();
        let side = self.side;
        let num_boards = self.num_boards;
        let mut m_eff = self.m_eff_rem;
        let tl = self
            .techline
            .as_mut()
            .expect("techline checked alongside techline_cfg");
        let step = tl.apply_move(cfg, side, num_boards, &mut m_eff, mv, can_extra, can_meta)?;
        self.m_eff_rem = m_eff;

        if step.triggers_extra_credit_spell_draw && self.spell_pool.is_some() {
            self.phase = TurnPhase::SpellRevealChance;
            self.pending_reveal = PendingSpellReveal::ExtraCreditOffer;
        } else if step.triggers_metamagic_spell_draws && self.spell_pool.is_some() {
            self.phase = TurnPhase::SpellRevealChance;
            self.pending_reveal = PendingSpellReveal::MetamagicHands { next_board: 0 };
        } else if step.ends_generaling {
            self.phase = TurnPhase::BoardPlay;
            self.sync_boards_public_view();
        }
        Ok(step)
    }

    /// Apply one [`GeneralingMove`] during `TurnPhase::Generaling`.
    pub fn apply_generaling_move(&mut self, mv: GeneralingMove) -> Result<()> {
        self.apply_generaling_move_detailed(mv).map(|_| ())
    }

    /// Deterministically resolve the next single card draw in [`TurnPhase::SpellRevealChance`]
    /// using the supplied `card` from mover's own deck.
    pub fn resolve_spell_reveal_card(&mut self, card: SpellId) -> Result<()> {
        if self.phase != TurnPhase::SpellRevealChance {
            bail!("resolve_spell_reveal_card requires SpellRevealChance (got {:?})", self.phase);
        }
        let side = self.side;
        match self.pending_reveal {
            PendingSpellReveal::None => {
                bail!("SpellRevealChance with PendingSpellReveal::None");
            }
            PendingSpellReveal::ExtraCreditOffer => {
                let Some(ref mut pool) = self.spell_pool else {
                    bail!("missing TeamSpellPool");
                };
                pool.draw_specific_extra_offer_card(side, card)?;
                self.pending_reveal = PendingSpellReveal::None;
                self.phase = TurnPhase::Generaling;
                self.sync_boards_public_view();
                Ok(())
            }
            PendingSpellReveal::MetamagicHands { next_board } => {
                let b = next_board as usize;
                if b >= self.num_boards as usize {
                    bail!("MetamagicHands next_board {} out of range", next_board);
                }
                let Some(ref mut pool) = self.spell_pool else {
                    bail!("missing TeamSpellPool");
                };
                if !pool.draw_specific(side, card) {
                    bail!("card {:?} unavailable in side {} deck", card, side);
                }
                self.add_card_to_board_hand(b, side, card)?;
                if next_board + 1 >= self.num_boards {
                    self.pending_reveal = PendingSpellReveal::None;
                    self.phase = TurnPhase::Generaling;
                } else {
                    self.pending_reveal = PendingSpellReveal::MetamagicHands {
                        next_board: next_board + 1,
                    };
                }
                self.sync_boards_public_view();
                Ok(())
            }
        }
    }

    /// Resolve all pending draws in [`TurnPhase::SpellRevealChance`] using mover's own RNG seed,
    /// returning the list of revealed cards and transitioning back to [`TurnPhase::Generaling`].
    pub fn resolve_spell_reveal_random(&mut self) -> Result<Vec<SpellId>> {
        if self.phase != TurnPhase::SpellRevealChance {
            bail!(
                "resolve_spell_reveal_random requires SpellRevealChance (got {:?})",
                self.phase
            );
        }
        let side = self.side;
        let mut drawn = Vec::new();
        match self.pending_reveal {
            PendingSpellReveal::None => {
                bail!("SpellRevealChance with PendingSpellReveal::None");
            }
            PendingSpellReveal::ExtraCreditOffer => {
                let Some(ref mut pool) = self.spell_pool else {
                    bail!("missing TeamSpellPool");
                };
                let Some(card) = pool.draw_extra_offer_card(side) else {
                    bail!("mover deck exhausted or offer row full during ExtraCreditOffer");
                };
                drawn.push(card);
                self.pending_reveal = PendingSpellReveal::None;
                self.phase = TurnPhase::Generaling;
                self.sync_boards_public_view();
            }
            PendingSpellReveal::MetamagicHands { next_board } => {
                for b in (next_board as usize)..(self.num_boards as usize) {
                    let card = {
                        let Some(ref mut pool) = self.spell_pool else {
                            bail!("missing TeamSpellPool");
                        };
                        let Some(c) = pool.draw_one(side) else {
                            bail!("mover deck exhausted during Metamagic draw on board {}", b);
                        };
                        c
                    };
                    self.add_card_to_board_hand(b, side, card)?;
                    drawn.push(card);
                }
                self.pending_reveal = PendingSpellReveal::None;
                self.phase = TurnPhase::Generaling;
                self.sync_boards_public_view();
            }
        }
        Ok(drawn)
    }

    /// Helper: add 1 `card` directly into `boards[b]`'s `hands[side]`.
    fn add_card_to_board_hand(&mut self, b: usize, side: u8, card: SpellId) -> Result<()> {
        let Some(ref mut board) = self.boards[b] else {
            bail!("missing board {}", b);
        };
        let Some(sp) = board.spells.as_deref_mut() else {
            bail!("board {} does not have spells enabled", b);
        };
        let mut cold = (*sp.cold).clone();
        cold.hands[side as usize][card.index()] =
            cold.hands[side as usize][card.index()].saturating_add(1);
        sp.cold = Arc::new(cold);
        Ok(())
    }

    /// Prepare a standalone copy of board `board_idx` for `BoardPlay` under `allocated_budget`,
    /// injecting `avail_this_turn`, `offer_row`, `DeckMode::PerTeamDeck`, and `money[side]`.
    ///
    /// Note on `avail[opp]`: during Hero's Ply-1 board play, legality only checks `can_buy(me, u)`.
    /// Stamping `out.avail[opp] = tl.avail_this_turn[opp] | tl.teched[opp]` on the returned copy
    /// (without mutating `self.boards[board_idx]`'s own public view) lets Ply-2 opponent nodes in
    /// Stage-2 `Tier1` and `build_ply1_money_menu` legally buy units `opp` completed on Turn `T-1`.
    ///
    /// Note on the max-doom-rebate baseline: if the caller is allocating an adjusted budget
    /// `adj_budget_b` to board `b`, pass `allocated_budget = adj_budget_b.saturating_sub(r_doom_board[b])`
    /// so `MinionsState` sees exact spendable cash before any mid-turn doom rebate is collected.
    pub fn prepare_board_for_play(
        &self,
        board_idx: usize,
        allocated_budget: u16,
    ) -> Result<MinionsState> {
        if board_idx >= self.num_boards as usize {
            bail!("board_idx {} out of range (num_boards = {})", board_idx, self.num_boards);
        }
        let Some(ref board) = self.boards[board_idx] else {
            bail!("missing board {}", board_idx);
        };
        let mut out = board.clone();
        self.sync_single_board_view(&mut out, true);
        if let Some(tl) = self.techline {
            let opp = (1 - self.side) as usize;
            out.avail[opp] = tl.avail_this_turn[opp] | tl.teched[opp];
        }
        out.money[self.side as usize] = allocated_budget;
        out.money[(1 - self.side) as usize] = self.money[(1 - self.side) as usize];
        Ok(out)
    }

    /// Active Thaumaturgy income penalty applied per board at the current side's EOT.
    #[inline]
    pub fn current_thaumaturgy_penalty_per_board(&self) -> u16 {
        match (self.techline_cfg, self.techline) {
            (Some(cfg), Some(tl)) => tl.eot_thaumaturgy_penalty_per_board(cfg, self.side),
            _ => 0,
        }
    }

    /// Fold all `num_boards` [`BoardDelta`]s back into `MatchState`:
    /// - Verifies exact max-doom-rebate baseline identity on every board and cross-board unsigned
    ///   budget legality `sum_b adjusted_spend_me <= m_eff_rem`.
    /// - Verifies disjoint offer-row picks across boards and flushes all unpicked cards once at EOT
    ///   into `TeamSpellPool.passed[me]`.
    /// - Syncs cast/discarded spell counts into `TeamSpellPool.pub_spent[me]`.
    /// - Folds money via exact baseline formula:
    ///   `money[me] = m_eff_rem - sum_b adjusted_spend_me + sum_b eot_income_me`,
    ///   `money[opp] += sum_b rebate_opp`.
    /// - Resolves wins with **no simultaneous draws**: mover (`me`) points are checked first
    ///   (necro-kills / SOT 8-GY), then opponent (`opp`) points (resigns / opp 8-GY).
    /// - Advances `techline.end_turn(me)` (ply-3 unlock sync + clearing opponent Thaumaturgy),
    ///   flips `side`, increments `turn`, and transitions to `TurnPhase::BetweenColorChance`.
    pub fn apply_board_deltas(&mut self, deltas: &[BoardDelta]) -> Result<()> {
        if self.winner != 0 {
            bail!("match already finished (winner = {})", self.winner);
        }
        if self.phase != TurnPhase::BoardPlay {
            bail!("apply_board_deltas requires TurnPhase::BoardPlay (got {:?})", self.phase);
        }
        let n = self.num_boards as usize;
        if deltas.len() != n {
            bail!("expected {} board deltas, got {}", n, deltas.len());
        }

        let me = self.side;
        let opp = 1 - me;
        let me_idx = me as usize;
        let opp_idx = opp as usize;

        // 1. Validate budget legality and disjoint offer picks before mutating state.
        let mut total_adj_spend: u32 = 0;
        let mut total_eot_income: u32 = 0;
        let mut total_rebate_opp: u32 = 0;
        let mut total_pts_me: u8 = 0;
        let mut total_pts_opp: u8 = 0;
        let mut picked_mask: u32 = 0;
        let offer_len = self
            .spell_pool
            .as_ref()
            .map_or(0usize, |p| p.offer_row.len());

        for (b, d) in deltas.iter().enumerate() {
            if d.max_doom_rebate != self.r_doom_board[b] {
                bail!(
                    "board {} max_doom_rebate mismatch: delta={} expected={}",
                    b,
                    d.max_doom_rebate,
                    self.r_doom_board[b]
                );
            }
            if d.doom_rebate_collected > d.max_doom_rebate {
                bail!(
                    "board {} doom_rebate_collected {} exceeds max_doom_rebate {}",
                    b,
                    d.doom_rebate_collected,
                    d.max_doom_rebate
                );
            }
            let expected_adj = d
                .buy_spend
                .saturating_add(d.max_doom_rebate - d.doom_rebate_collected);
            if d.adjusted_spend_me != expected_adj {
                bail!(
                    "board {} adjusted_spend_me {} != buy_spend({}) + (R({}) - r({})) = {}",
                    b,
                    d.adjusted_spend_me,
                    d.buy_spend,
                    d.max_doom_rebate,
                    d.doom_rebate_collected,
                    expected_adj
                );
            }
            total_adj_spend += u32::from(d.adjusted_spend_me);
            total_eot_income += u32::from(d.eot_income_me);
            total_rebate_opp += u32::from(d.rebate_opp);
            total_pts_me = total_pts_me.saturating_add(d.d_points_me);
            total_pts_opp = total_pts_opp.saturating_add(d.d_points_opp);

            if let Some(slot) = d.offer_pick_slot {
                let s_idx = slot as usize;
                if s_idx >= offer_len {
                    bail!(
                        "board {} picked out-of-range offer slot {} (offer_len = {})",
                        b,
                        slot,
                        offer_len
                    );
                }
                let bit = 1u32 << s_idx;
                if (picked_mask & bit) != 0 {
                    bail!("duplicate offer slot {} claimed by multiple boards", slot);
                }
                picked_mask |= bit;
            }
        }

        if total_adj_spend > u32::from(self.m_eff_rem) {
            bail!(
                "cross-board adjusted spend {} exceeds m_eff_rem {}",
                total_adj_spend,
                self.m_eff_rem
            );
        }

        // 2. Sync cast/discarded spells into TeamSpellPool.pub_spent[me] and flush unpicked offers once.
        if let Some(ref mut pool) = self.spell_pool {
            for (b, d) in deltas.iter().enumerate() {
                if let (Some(ref old_board), Some(ref new_sp)) =
                    (&self.boards[b], &d.next_board.spells)
                {
                    if let Some(ref old_sp) = old_board.spells {
                        let mut before = old_sp.cold.hands[me_idx];
                        if let Some(slot) = d.offer_pick_slot {
                            let picked_card = pool.offer_row.cards[slot as usize];
                            before[picked_card.index()] =
                                before[picked_card.index()].saturating_add(1);
                        }
                        let after = new_sp.cold.hands[me_idx];
                        for i in 0..NUM_SPELLS {
                            if before[i] > after[i] {
                                pool.pub_spent[me_idx][i] =
                                    pool.pub_spent[me_idx][i].saturating_add(before[i] - after[i]);
                            }
                        }
                    }
                }
            }
            pool.flush_unpicked_offers(me, picked_mask);
        }

        // 3. Fold money exactly: M' = m_eff_rem - sum_b adjusted_spend_me + sum_b eot_income_me.
        let rem_after_spend = self.m_eff_rem - (total_adj_spend as u16);
        self.money[me_idx] = rem_after_spend.saturating_add(total_eot_income.min(u32::from(u16::MAX)) as u16);
        self.money[opp_idx] = self.money[opp_idx].saturating_add(total_rebate_opp.min(u32::from(u16::MAX)) as u16);

        // 4. Commit board states with folded match money.
        // `apply_board_deltas` always advances the turn to `opp`, so clear any board-local
        // `post_reset_same_turn` marker from a mid-turn Necromancer-kill reset while preserving
        // `necro_pick_pending` so each side executes `PickNecro` on its next turn on the reset board.
        for (b, d) in deltas.iter().enumerate() {
            let mut nb = d.next_board.clone();
            nb.money = self.money;
            nb.post_reset_same_turn = false;
            self.boards[b] = Some(nb);
        }

        // 5. No simultaneous draws: mover wins resolve first, then opponent wins.
        self.scores[me_idx] = self.scores[me_idx].saturating_add(total_pts_me);
        if self.scores[me_idx] >= self.points_to_win {
            self.winner = me + 1;
            self.sync_boards_public_view();
            return Ok(());
        }
        self.scores[opp_idx] = self.scores[opp_idx].saturating_add(total_pts_opp);
        if self.scores[opp_idx] >= self.points_to_win {
            self.winner = opp + 1;
            self.sync_boards_public_view();
            return Ok(());
        }

        // 6. Advance techline (ply-3 unlock sync + clear opponent Thaumaturgy), turn, and side.
        if let Some(ref mut tl) = self.techline {
            tl.end_turn(me);
        }
        self.turn = self.turn.saturating_add(1);
        self.side = opp;

        // 7. Turn cap adjudication (scores first, then total match net worth).
        if self.turn_cap > 0 && self.turn >= self.turn_cap {
            self.winner = self.adjudicate_match();
            self.sync_boards_public_view();
            return Ok(());
        }

        self.phase = TurnPhase::BetweenColorChance;
        self.sync_boards_public_view();
        Ok(())
    }

    /// Execute `MinionsState::step_board_for_match` across all `num_boards` boards and fold the
    /// resulting deltas into `self`.
    pub fn execute_board_turn(
        &mut self,
        allocated_budgets: &[u16],
        board_actions: &[&[MinionsMove]],
    ) -> Result<Vec<BoardDelta>> {
        let n = self.num_boards as usize;
        if allocated_budgets.len() != n || board_actions.len() != n {
            bail!(
                "expected {} allocated_budgets and board_actions (got {}, {})",
                n,
                allocated_budgets.len(),
                board_actions.len()
            );
        }
        let thaum_pen = self.current_thaumaturgy_penalty_per_board();
        let mut deltas = Vec::with_capacity(n);
        for b in 0..n {
            let prepared = self.prepare_board_for_play(b, allocated_budgets[b])?;
            let step_delta = prepared.step_board_for_match(
                allocated_budgets[b],
                board_actions[b],
                thaum_pen,
            )?;
            deltas.push(BoardDelta::from(step_delta));
        }
        self.apply_board_deltas(&deltas)?;
        Ok(deltas)
    }

    /// Resolve [`TurnPhase::BetweenColorChance`] using the upcoming mover's RNG seed:
    /// draws the `B + 1` initial offer row (if spells enabled), refreshes the max-doom-rebate
    /// baseline (`r_doom_board`, `r_doom_total`, `m_eff_rem`), syncs board public views, and
    /// transitions to `TurnPhase::Generaling` (or `BoardPlay` when techline is disabled).
    pub fn begin_next_turn_random(&mut self) -> Result<()> {
        if self.winner != 0 {
            bail!("match already finished (winner = {})", self.winner);
        }
        if self.phase != TurnPhase::BetweenColorChance {
            bail!(
                "begin_next_turn_random requires BetweenColorChance (got {:?})",
                self.phase
            );
        }
        if let Some(ref mut pool) = self.spell_pool {
            pool.draw_initial_offer_row(self.side, self.num_boards);
        }
        self.refresh_turn_doom_baseline();
        self.phase = if self.techline.is_some() {
            TurnPhase::Generaling
        } else {
            TurnPhase::BoardPlay
        };
        self.sync_boards_public_view();
        Ok(())
    }

    /// Resolve [`TurnPhase::BetweenColorChance`] with an explicit deterministic offer row
    /// (drawing each card from the upcoming mover's own deck).
    pub fn begin_next_turn_with_offer(&mut self, offer_cards: &[SpellId]) -> Result<()> {
        if self.winner != 0 {
            bail!("match already finished (winner = {})", self.winner);
        }
        if self.phase != TurnPhase::BetweenColorChance {
            bail!(
                "begin_next_turn_with_offer requires BetweenColorChance (got {:?})",
                self.phase
            );
        }
        if let Some(ref mut pool) = self.spell_pool {
            pool.offer_row = OfferPool::EMPTY;
            for &card in offer_cards {
                pool.draw_specific_extra_offer_card(self.side, card)?;
            }
        }
        self.refresh_turn_doom_baseline();
        self.phase = if self.techline.is_some() {
            TurnPhase::Generaling
        } else {
            TurnPhase::BoardPlay
        };
        self.sync_boards_public_view();
        Ok(())
    }

    /// Global match net worth for `side`: `money[side] + sum_b board_material(b, side)`.
    pub fn total_net_worth(&self, side: u8) -> u32 {
        let mut total = u32::from(self.money[side as usize]);
        for b in 0..self.num_boards as usize {
            if let Some(ref board) = self.boards[b] {
                let board_nw = net_worth(board, side);
                let mat = board_nw.saturating_sub(u32::from(board.money[side as usize]));
                total = total.saturating_add(mat);
            }
        }
        total
    }

    /// Turn-cap adjudication (`1` = side 0 wins, `2` = side 1 wins): higher match score wins,
    /// breaking ties by higher total net worth, and breaking exact ties in favor of side 1
    /// (second player, matching `game::adjudicate` conventions).
    pub fn adjudicate_match(&self) -> u8 {
        if self.scores[0] != self.scores[1] {
            return if self.scores[0] > self.scores[1] { 1 } else { 2 };
        }
        let nw0 = self.total_net_worth(0);
        let nw1 = self.total_net_worth(1);
        if nw0 > nw1 {
            1
        } else {
            2
        }
    }

    /// Verify exact per-team spell deck conservation for `side`.
    pub fn check_spell_conservation(&self, side: u8) -> bool {
        let Some(ref pool) = self.spell_pool else {
            return true;
        };
        let mut hands: [Option<&[u8; NUM_SPELLS]>; B_MAX] = [None; B_MAX];
        for b in 0..self.num_boards as usize {
            if let Some(ref board) = self.boards[b] {
                if let Some(ref sp) = board.spells {
                    hands[b] = Some(&sp.cold.hands[side as usize]);
                }
            }
        }
        pool.check_conservation(side, &hands[..self.num_boards as usize], side == self.side)
    }

    /// Encode this `MatchState` into a stateless `"m1:<hex(zstd(json))>"` UI token.
    pub fn encode_match_token(&self) -> Result<String> {
        let ser = MatchStateSer::from_match_state(self);
        let raw = json_to_vec(&ser)?;
        let compressed = zstd_encode_all(raw.as_slice(), 3)?;
        Ok(format!("{MATCH_TOKEN_PREFIX}{}", hex(&compressed)))
    }

    /// Decode a stateless `"m1:<hex(zstd(json))>"` UI token back into a lossless [`MatchState`].
    pub fn decode_match_token(tok: &str) -> Result<Self> {
        let trimmed = tok.trim();
        let body = trimmed.strip_prefix(MATCH_TOKEN_PREFIX).ok_or_else(|| {
            anyhow!("match_state token must start with '{MATCH_TOKEN_PREFIX}'")
        })?;
        let compressed = unhex(body)?;
        let raw = zstd_decode_all(compressed.as_slice())?;
        let ser: MatchStateSer = json_from_slice(&raw)?;
        ser.into_match_state()
    }

    /// Human-readable title-cased name for one techline slot (`"Skeleton"`, `"Copycat"`, etc.).
    pub fn tech_slot_display_name(&self, slot: TechSlot) -> String {
        match slot {
            TechSlot::Unit(u) => {
                let raw = self
                    .boards[0]
                    .as_ref()
                    .map(|b| b.buyable_stats(Unit(u)).name)
                    .unwrap_or("unit");
                title_case_word(raw)
            }
            TechSlot::Special(sp) => match sp {
                SpecialTech::Copycat => "Copycat".to_string(),
                SpecialTech::Metamagic => "Metamagic".to_string(),
                SpecialTech::Thaumaturgy => "Thaumaturgy".to_string(),
            },
        }
    }

    /// Human-readable label for a [`GeneralingMove`] in this match state.
    pub fn format_generaling_move_label(&self, mv: GeneralingMove) -> String {
        let cfg = self.techline_cfg.unwrap_or(TechlineConfig::LOCKED);
        match mv {
            GeneralingMove::March => {
                if let Some(tl) = self.techline {
                    let idx = tl.march_frontier[self.side as usize] as usize;
                    if idx < tl.len as usize {
                        let name = self.tech_slot_display_name(tl.order[idx]);
                        return format!("March #{idx} {name}");
                    }
                }
                "March".to_string()
            }
            GeneralingMove::Tech(idx_u8) => {
                let idx = idx_u8 as usize;
                let (name, refund) = if let Some(tl) = self.techline {
                    let n = if idx < tl.len as usize {
                        self.tech_slot_display_name(tl.order[idx])
                    } else {
                        "Slot".to_string()
                    };
                    let r = if tl.must_complete_count > 0 {
                        0
                    } else {
                        cfg.completion_refund(self.num_boards)
                    };
                    (n, r)
                } else {
                    ("Slot".to_string(), 0)
                };
                if refund > 0 {
                    format!("Tech #{idx} {name} (+${refund})")
                } else {
                    format!("Tech #{idx} {name}")
                }
            }
            GeneralingMove::BuyExtraCredit => {
                let discounted = self.techline.is_some_and(|tl| {
                    tl.buy_extra_credit_eligibility(
                        cfg,
                        self.side,
                        self.num_boards,
                        self.m_eff_rem,
                        self.can_draw_extra_credit_spell(),
                    )
                    .1
                });
                let cost = if discounted {
                    cfg.discounted_credit_cost(self.num_boards)
                } else {
                    cfg.extra_credit_cost(self.num_boards)
                };
                if cfg.extra_credit_draws_spell && self.spell_pool.is_some() {
                    format!("Buy Extra Credit (${cost}, +1 offer)")
                } else {
                    format!("Buy Extra Credit (${cost})")
                }
            }
            GeneralingMove::ActivateMetamagic => "Activate Metamagic (+1 spell)".to_string(),
            GeneralingMove::ActivateThaumaturgy => {
                let pen = cfg.thaumaturgy_penalty_for_board();
                format!("Activate Thaumaturgy (-${pen} opp EOT)")
            }
            GeneralingMove::EndGeneraling => "End Generaling".to_string(),
        }
    }
}

fn title_case_word(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => {
            let mut out = first.to_uppercase().to_string();
            out.push_str(chars.as_str());
            out
        }
        None => String::new(),
    }
}

/// Serializable representation of [`TeamSpellPool`] for cross-gen generaling carryover and
/// stateless UI tokens.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeamSpellPoolSer {
    pub active_mask: u64,
    pub deck_seed: [u64; 2],
    pub deck_counts: [Vec<u8>; 2],
    pub pub_spent: [Vec<u8>; 2],
    pub passed: [Vec<u8>; 2],
    pub pub_passed_cnt: [u8; 2],
    pub offer_cards: Vec<u8>,
}

impl TeamSpellPoolSer {
    pub fn from_pool(pool: &TeamSpellPool) -> Self {
        let offer_cards = pool
            .offer_row
            .as_slice()
            .iter()
            .map(|&s| s as u8)
            .collect();
        Self {
            active_mask: pool.active_mask,
            deck_seed: pool.deck_seed,
            deck_counts: [pool.deck_counts[0].to_vec(), pool.deck_counts[1].to_vec()],
            pub_spent: [pool.pub_spent[0].to_vec(), pool.pub_spent[1].to_vec()],
            passed: [pool.passed[0].to_vec(), pool.passed[1].to_vec()],
            pub_passed_cnt: pool.pub_passed_cnt,
            offer_cards,
        }
    }

    pub fn to_pool(&self) -> Result<TeamSpellPool> {
        let mut deck_counts = [[0u8; NUM_SPELLS]; 2];
        let mut pub_spent = [[0u8; NUM_SPELLS]; 2];
        let mut passed = [[0u8; NUM_SPELLS]; 2];
        for s in 0..2 {
            ensure!(
                self.deck_counts[s].len() == NUM_SPELLS
                    && self.pub_spent[s].len() == NUM_SPELLS
                    && self.passed[s].len() == NUM_SPELLS,
                "gen carryover: TeamSpellPool multiset length mismatch (expected {NUM_SPELLS})"
            );
            deck_counts[s].copy_from_slice(&self.deck_counts[s]);
            pub_spent[s].copy_from_slice(&self.pub_spent[s]);
            passed[s].copy_from_slice(&self.passed[s]);
        }
        ensure!(
            self.offer_cards.len() <= MAX_OFFER,
            "gen carryover: offer_row len {} > MAX_OFFER ({MAX_OFFER})",
            self.offer_cards.len()
        );
        let mut cards = Vec::with_capacity(self.offer_cards.len());
        for &raw in &self.offer_cards {
            let sid = SpellId::from_u8(raw)
                .ok_or_else(|| anyhow!("gen carryover: invalid SpellId byte {raw}"))?;
            cards.push(sid);
        }
        Ok(TeamSpellPool {
            active_mask: self.active_mask,
            deck_seed: self.deck_seed,
            deck_counts,
            pub_spent,
            passed,
            pub_passed_cnt: self.pub_passed_cnt,
            offer_row: OfferPool::from_slice(&cards),
        })
    }
}

/// Serializable representation of [`MatchState`] preserving every board (`Minions::encode_state`),
/// techline, money pool, scores, doom baseline, and per-team spell pool losslessly.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MatchStateSer {
    pub num_boards: u8,
    pub boards: Vec<Vec<u8>>,
    pub techline_cfg: Option<TechlineConfig>,
    pub techline: Option<TechlineState>,
    pub money: [u16; 2],
    pub scores: [u8; 2],
    pub points_to_win: u8,
    pub turn: u16,
    pub turn_cap: u16,
    pub side: u8,
    pub phase: TurnPhase,
    pub pending_reveal: PendingSpellReveal,
    pub winner: u8,
    pub spell_pool: Option<TeamSpellPoolSer>,
    pub r_doom_board: [u16; B_MAX],
    pub r_doom_total: u16,
    pub m_eff_rem: u16,
}

impl MatchStateSer {
    pub fn from_match_state(ms: &MatchState) -> Self {
        let nb = usize::from(ms.num_boards).min(B_MAX);
        let mut boards = Vec::with_capacity(nb);
        for b in &ms.boards[..nb] {
            if let Some(ref st) = b {
                boards.push(Minions::encode_state(st));
            }
        }
        Self {
            num_boards: ms.num_boards,
            boards,
            techline_cfg: ms.techline_cfg,
            techline: ms.techline,
            money: ms.money,
            scores: ms.scores,
            points_to_win: ms.points_to_win,
            turn: ms.turn,
            turn_cap: ms.turn_cap,
            side: ms.side,
            phase: ms.phase,
            pending_reveal: ms.pending_reveal,
            winner: ms.winner,
            spell_pool: ms.spell_pool.as_ref().map(TeamSpellPoolSer::from_pool),
            r_doom_board: ms.r_doom_board,
            r_doom_total: ms.r_doom_total,
            m_eff_rem: ms.m_eff_rem,
        }
    }

    pub fn to_match_state(&self) -> Result<MatchState> {
        let nb = usize::from(self.num_boards);
        ensure!(
            (1..=B_MAX).contains(&nb) && self.boards.len() == nb,
            "gen carryover: invalid num_boards={} / boards.len()={}",
            self.num_boards,
            self.boards.len()
        );
        ensure!(
            self.side <= 1 && self.winner <= 2 && self.points_to_win >= 1,
            "gen carryover: invalid side/winner/p2w"
        );
        let mut boards: [Option<MinionsState>; B_MAX] = [None, None, None, None, None];
        for (i, raw) in self.boards.iter().enumerate() {
            boards[i] = Some(Minions::decode_state(raw)?);
        }
        let spell_pool = match &self.spell_pool {
            Some(sp) => Some(sp.to_pool()?),
            None => None,
        };
        Ok(MatchState {
            num_boards: self.num_boards,
            boards,
            techline_cfg: self.techline_cfg,
            techline: self.techline,
            money: self.money,
            scores: self.scores,
            points_to_win: self.points_to_win,
            turn: self.turn,
            turn_cap: self.turn_cap,
            side: self.side,
            phase: self.phase,
            pending_reveal: self.pending_reveal,
            winner: self.winner,
            spell_pool,
            r_doom_board: self.r_doom_board,
            r_doom_total: self.r_doom_total,
            m_eff_rem: self.m_eff_rem,
        })
    }

    pub fn into_match_state(self) -> Result<MatchState> {
        self.to_match_state()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::game::{encode_cell, MinionsMove, MinionsState, MAX_TURNS};
    use crate::map::idx;
    use crate::multiboard::{BoardDelta, MatchState, PendingSpellReveal, TeamSpellPool, TurnPhase};
    use crate::spells::{
        full_deck_counts, multiset_total, DeckMode, SpellId, MAX_OFFER, NUM_SPELLS,
        WAVE1_SPELL_MASK,
    };
    use crate::techline::{
        GeneralingMove, SpecialTech, TechSlot, TechlineConfig, TechlineState, ZOMBIE_AVAIL_BIT,
    };
    use crate::units::Unit;

    fn make_spell_board(mask: u64, seed: u64) -> MinionsState {
        let mut b = MinionsState::default().with_spells_empty_hands(mask, true, seed);
        if let Some(sp) = b.spells.as_deref_mut() {
            let mut cold = (*sp.cold).clone();
            cold.deck_mode = DeckMode::PerTeamDeck;
            cold.offered = None;
            cold.hands = [[0; NUM_SPELLS]; 2];
            sp.cold = Arc::new(cold);
        }
        b
    }

    #[test]
    fn per_team_spell_pool_reshuffle_and_single_eot_flush_conserve_deck() {
        let mask = WAVE1_SPELL_MASK;
        let full_total = multiset_total(&full_deck_counts(mask));
        let mut pool = TeamSpellPool::new(mask, [111, 222]);

        // Initial B+1 = 4 cards for B = 3 boards on side 0.
        let drawn = pool.draw_initial_offer_row(0, 3);
        assert_eq!(drawn, 4);
        assert_eq!(pool.offer_row.len(), 4);
        assert!(pool.check_conservation(0, &[None, None, None], true));
        assert!(pool.check_conservation(1, &[None, None, None], false));
        assert_eq!(pool.total_in_deck(1), full_total, "side 1 deck untouched");

        // Buy extra credit -> draw 5th offer card from side 0 deck.
        let extra = pool.draw_extra_offer_card(0).unwrap();
        assert_eq!(pool.offer_row.len(), 5);
        assert!(pool.offer_row.contains(extra));
        assert!(pool.check_conservation(0, &[None, None, None], true));

        // Suppose boards picked slots 0 and 2; unpicked slots 1, 3, 4 flush once into passed[0].
        let mut hand0 = [0u8; NUM_SPELLS];
        hand0[pool.offer_row.cards[0].index()] += 1;
        let mut hand2 = [0u8; NUM_SPELLS];
        hand2[pool.offer_row.cards[2].index()] += 1;
        pool.flush_unpicked_offers(0, (1u32 << 0) | (1u32 << 2));
        assert_eq!(pool.offer_row.len(), 0);
        assert_eq!(pool.pub_passed_cnt[0], 3);
        assert!(pool.check_conservation(0, &[Some(&hand0), None, Some(&hand2)], false));

        // Drain rest of side 0 draw pile into pub_spent and verify automatic reshuffle.
        while let Some(c) = pool.draw_one(0) {
            pool.record_spent(0, c, 1);
            if pool.total_in_deck(0) == 0 {
                break;
            }
        }
        assert_eq!(pool.total_in_deck(0), 0);
        // Next draw reshuffles pub_spent[0] + passed[0] (without touching side 1!).
        let after_reshuffle = pool.draw_one(0).unwrap();
        assert_eq!(pool.pub_passed_cnt[0], 0);
        assert_eq!(pool.total_in_deck(1), full_total);
        pool.record_spent(0, after_reshuffle, 1);
        assert!(pool.check_conservation(0, &[Some(&hand0), None, Some(&hand2)], false));
    }

    #[test]
    fn match_state_max_doom_rebate_money_algebra_and_ply3_unlock() {
        let cfg = TechlineConfig::LOCKED;
        let order = [
            TechSlot::Unit(2),
            TechSlot::Unit(3),
            TechSlot::Special(SpecialTech::Metamagic),
        ];
        let tl = TechlineState::from_order(&order);
        let b0 = make_spell_board(WAVE1_SPELL_MASK, 1);
        let b1 = make_spell_board(WAVE1_SPELL_MASK, 2);
        let pool = TeamSpellPool::new(WAVE1_SPELL_MASK, [10, 20]);

        // Start with M = 8 for B = 2 (5n = 10, 4n = 8). Simulate r_doom_board = [2, 0] -> m_eff = 10!
        let mut ms = MatchState::new(
            vec![b0.clone(), b1.clone()],
            Some(cfg),
            Some(tl),
            [8, 4],
            2,
            MAX_TURNS,
            0,
            Some(pool),
        )
        .unwrap();
        assert_eq!(ms.phase, TurnPhase::Generaling);
        assert_eq!(ms.spell_pool.as_ref().unwrap().offer_row.len(), 3); // B + 1 = 3

        // Inject synthetic doom baseline R = [2, 0] -> m_eff = 8 + 2 = 10.
        ms.r_doom_board = [2, 0, 0, 0, 0];
        ms.r_doom_total = 2;
        ms.m_eff_rem = 10;

        // With m_eff = 10 == 5n, side 0 can buy an extra credit funded by its collectable doom rebate!
        ms.apply_generaling_move(GeneralingMove::BuyExtraCredit).unwrap();
        assert_eq!(ms.phase, TurnPhase::SpellRevealChance);
        assert_eq!(ms.pending_reveal, PendingSpellReveal::ExtraCreditOffer);
        assert_eq!(ms.m_eff_rem, 0);

        let drawn = ms.resolve_spell_reveal_random().unwrap();
        assert_eq!(drawn.len(), 1);
        assert_eq!(ms.phase, TurnPhase::Generaling);
        assert_eq!(ms.spell_pool.as_ref().unwrap().offer_row.len(), 4); // B + 1 + 1

        // March slot 0, then Tech slot 0 (+$2 refund -> m_eff_rem = 2).
        ms.apply_generaling_move(GeneralingMove::March).unwrap();
        ms.apply_generaling_move(GeneralingMove::Tech(0)).unwrap();
        assert_eq!(ms.m_eff_rem, 2);
        // Ply-3 unlock delay: Unit(2) NOT in avail_this_turn yet!
        assert_eq!(ms.techline.unwrap().avail_this_turn[0], ZOMBIE_AVAIL_BIT);
        ms.apply_generaling_move(GeneralingMove::EndGeneraling).unwrap();
        assert_eq!(ms.phase, TurnPhase::BoardPlay);

        // Board 0 collects its $2 doom rebate and spends $2 on buys -> adjusted_spend = 2 + (2 - 2) = 2.
        // Board 1 spends $0 (R=0, r=0) -> adjusted_spend = 0.
        // Total adjusted spend = 2 <= m_eff_rem = 2!
        let mut nb0 = ms.boards[0].clone().unwrap();
        let picked0 = ms.spell_pool.as_ref().unwrap().offer_row.cards[0];
        if let Some(sp) = nb0.spells.as_deref_mut() {
            let mut cold = (*sp.cold).clone();
            cold.hands[0][picked0.index()] += 1;
            sp.cold = Arc::new(cold);
        }
        let nb1 = ms.boards[1].clone().unwrap();

        let d0 = BoardDelta {
            buy_spend: 2,
            doom_rebate_collected: 2,
            max_doom_rebate: 2,
            adjusted_spend_me: 2,
            eot_income_me: 4,
            rebate_opp: 3,
            d_points_me: 0,
            d_points_opp: 0,
            offer_pick_slot: Some(0),
            next_board: nb0,
        };
        let d1 = BoardDelta {
            buy_spend: 0,
            doom_rebate_collected: 0,
            max_doom_rebate: 0,
            adjusted_spend_me: 0,
            eot_income_me: 3,
            rebate_opp: 1,
            d_points_me: 0,
            d_points_opp: 0,
            offer_pick_slot: None,
            next_board: nb1,
        };
        ms.apply_board_deltas(&[d0, d1]).unwrap();

        // Check exact money algebra:
        // M_start(8) - extra_credit(10) + tech_refund(2) - buys(2) + doom_rebate(2) + eot(4+3) = 7!
        // Formula: m_eff_rem(2) - total_adj(2) + eot(7) = 7!
        assert_eq!(ms.money[0], 7);
        assert_eq!(ms.money[1], 4 + 3 + 1);
        assert_eq!(ms.side, 1);
        assert_eq!(ms.turn, 1);
        assert_eq!(ms.phase, TurnPhase::BetweenColorChance);
        // Unit(2) stays locked on ply 2 (side 1's turn), then unlocks on ply 3 (after side 1's EOT)!
        assert_eq!(ms.techline.unwrap().avail_this_turn[0], ZOMBIE_AVAIL_BIT);
        // Unpicked 3 of 4 offer cards flushed once into passed[0] and deck conserved!
        assert_eq!(ms.spell_pool.as_ref().unwrap().pub_passed_cnt[0], 3);
        assert!(ms.check_spell_conservation(0));
        assert!(ms.check_spell_conservation(1));

        // Advance through side 1's turn -> verify Unit(2) unlocks on ply 3!
        ms.begin_next_turn_random().unwrap();
        ms.apply_generaling_move(GeneralingMove::March).unwrap();
        ms.apply_generaling_move(GeneralingMove::EndGeneraling).unwrap();
        let d1_0 = BoardDelta {
            buy_spend: 0,
            doom_rebate_collected: 0,
            max_doom_rebate: 0,
            adjusted_spend_me: 0,
            eot_income_me: 3,
            rebate_opp: 0,
            d_points_me: 0,
            d_points_opp: 0,
            offer_pick_slot: None,
            next_board: ms.boards[0].clone().unwrap(),
        };
        let d1_1 = BoardDelta {
            buy_spend: 0,
            doom_rebate_collected: 0,
            max_doom_rebate: 0,
            adjusted_spend_me: 0,
            eot_income_me: 3,
            rebate_opp: 0,
            d_points_me: 0,
            d_points_opp: 0,
            offer_pick_slot: None,
            next_board: ms.boards[1].clone().unwrap(),
        };
        ms.apply_board_deltas(&[d1_0, d1_1]).unwrap();
        assert_eq!(ms.side, 0);
        assert_eq!(
            ms.techline.unwrap().avail_this_turn[0],
            ZOMBIE_AVAIL_BIT | (1u32 << 2),
            "Unit(2) unlocked at start of ply 3"
        );
    }

    #[test]
    fn no_simultaneous_draws_mover_wins_before_opponent() {
        let b0 = make_spell_board(WAVE1_SPELL_MASK, 1);
        let b1 = make_spell_board(WAVE1_SPELL_MASK, 2);
        let mut ms = MatchState::new(
            vec![b0.clone(), b1.clone()],
            None,
            None,
            [4, 4],
            1,
            MAX_TURNS,
            0,
            None,
        )
        .unwrap();
        let d0 = BoardDelta {
            buy_spend: 0,
            doom_rebate_collected: 0,
            max_doom_rebate: 0,
            adjusted_spend_me: 0,
            eot_income_me: 3,
            rebate_opp: 0,
            d_points_me: 1,
            d_points_opp: 0,
            offer_pick_slot: None,
            next_board: b0,
        };
        let d1 = BoardDelta {
            buy_spend: 0,
            doom_rebate_collected: 0,
            max_doom_rebate: 0,
            adjusted_spend_me: 0,
            eot_income_me: 3,
            rebate_opp: 0,
            d_points_me: 0,
            d_points_opp: 1,
            offer_pick_slot: None,
            next_board: b1,
        };
        ms.apply_board_deltas(&[d0, d1]).unwrap();
        assert_eq!(ms.winner, 1, "mover's point resolves first, preventing simultaneous draw");
    }

    #[test]
    fn duplicate_offer_slot_claim_is_rejected() {
        let b0 = make_spell_board(WAVE1_SPELL_MASK, 1);
        let b1 = make_spell_board(WAVE1_SPELL_MASK, 2);
        let pool = TeamSpellPool::new(WAVE1_SPELL_MASK, [1, 2]);
        let mut ms = MatchState::new(
            vec![b0.clone(), b1.clone()],
            None,
            None,
            [4, 4],
            2,
            MAX_TURNS,
            0,
            Some(pool),
        )
        .unwrap();
        let d0 = BoardDelta {
            buy_spend: 0,
            doom_rebate_collected: 0,
            max_doom_rebate: 0,
            adjusted_spend_me: 0,
            eot_income_me: 3,
            rebate_opp: 0,
            d_points_me: 0,
            d_points_opp: 0,
            offer_pick_slot: Some(1),
            next_board: b0,
        };
        let d1 = BoardDelta {
            buy_spend: 0,
            doom_rebate_collected: 0,
            max_doom_rebate: 0,
            adjusted_spend_me: 0,
            eot_income_me: 3,
            rebate_opp: 0,
            d_points_me: 0,
            d_points_opp: 0,
            offer_pick_slot: Some(1),
            next_board: b1,
        };
        assert!(ms.apply_board_deltas(&[d0, d1]).is_err());
    }

    #[test]
    fn metamagic_draws_one_spell_per_board_and_conserves_deck() {
        let cfg = TechlineConfig::LOCKED;
        let order = [TechSlot::Special(SpecialTech::Metamagic)];
        let mut tl = TechlineState::from_order(&order);
        tl.credits[0][0] = 2;
        tl.march_frontier[0] = 1;
        tl.special_owned[0] = SpecialTech::Metamagic.bit();

        let b0 = make_spell_board(WAVE1_SPELL_MASK, 1);
        let b1 = make_spell_board(WAVE1_SPELL_MASK, 2);
        let b2 = make_spell_board(WAVE1_SPELL_MASK, 3);
        let pool = TeamSpellPool::new(WAVE1_SPELL_MASK, [7, 8]);
        let mut ms = MatchState::new(
            vec![b0, b1, b2],
            Some(cfg),
            Some(tl),
            [4, 4],
            2,
            MAX_TURNS,
            0,
            Some(pool),
        )
        .unwrap();
        ms.apply_generaling_move(GeneralingMove::ActivateMetamagic).unwrap();
        assert_eq!(ms.phase, TurnPhase::SpellRevealChance);
        assert_eq!(ms.pending_reveal, PendingSpellReveal::MetamagicHands { next_board: 0 });

        let cards = ms.resolve_spell_reveal_random().unwrap();
        assert_eq!(cards.len(), 3);
        assert_eq!(ms.phase, TurnPhase::Generaling);
        for (b, &card) in cards.iter().enumerate() {
            let hand = &ms.boards[b].as_ref().unwrap().spells.as_ref().unwrap().cold.hands[0];
            assert_eq!(hand[card.index()], 1);
        }
        assert!(ms.check_spell_conservation(0));
        assert!(ms.check_spell_conservation(1));
        assert!(ms.spell_pool.as_ref().unwrap().offer_row.len() <= MAX_OFFER);
        let _ = SpellId::Shield;
    }

    #[test]
    fn multipoint_necro_reset_and_spell_pool_board_view_sync() {
        // Boards start with default `points_to_win == 1`, inside a `points_to_win == 2` match!
        let mut b0 = make_spell_board(WAVE1_SPELL_MASK, 1);
        let b1 = make_spell_board(WAVE1_SPELL_MASK, 2);
        assert_eq!(b0.points_to_win, 1);

        // Set up an immediate lethal necro-kill on board 0: place side 1's Necromancer at (4, 4)
        // with 6 damage (def = 7) and side 0's Skeleton adjacent at (4, 3) (atk = 5).
        let enemy_necro_cell = b0.necro_cell(1).expect("enemy necro present");
        b0.cells[enemy_necro_cell as usize] = 0;
        b0.pstate[enemy_necro_cell as usize] = 0;
        let target_necro = idx(4, 4);
        let attacker_cell = idx(4, 3);
        b0.cells[target_necro as usize] = encode_cell(1, Unit::NECROMANCER);
        b0.pstate[target_necro as usize] = 6 << 3;
        b0.cells[attacker_cell as usize] = encode_cell(0, Unit::slot(0));
        b0.pstate[attacker_cell as usize] = 0;
        // Also give side 0 one Shield in hand on board 0 so we can cast it and verify sibling sync,
        // and set `dmg_hi` on the damaged enemy Necromancer (`spells_enabled` reads `dmg_hi`)!
        if let Some(sp) = b0.spells.as_deref_mut() {
            sp.dmg_hi[target_necro as usize] = 6;
            let mut cold = (*sp.cold).clone();
            cold.hands[0][SpellId::Shield.index()] = 1;
            sp.cold = Arc::new(cold);
        }

        let mut pool = TeamSpellPool::new(WAVE1_SPELL_MASK, [31, 41]);
        // Remove the pre-seeded Shield from side 0's deck so conservation stays exact.
        assert!(pool.draw_specific(0, SpellId::Shield));

        let mut ms = MatchState::new(
            vec![b0, b1],
            None,
            None,
            [6, 6],
            2,  // points_to_win = 2
            40, // turn_cap = 40
            0,
            Some(pool),
        )
        .expect("MatchState::new");

        // Verify MatchState::new synced points_to_win, scores, turn, turn_cap, and PerTeamSide1Deck!
        for b in 0..2 {
            let brd = ms.boards[b].as_ref().unwrap();
            assert_eq!(brd.points_to_win, 2);
            assert_eq!(brd.scores, [0, 0]);
            assert_eq!(brd.turn, 0);
            assert_eq!(brd.turn_cap, 40);
            let cold = &brd.spells.as_ref().unwrap().cold;
            assert_eq!(cold.deck_counts, ms.spell_pool.as_ref().unwrap().deck_counts[0]);
            assert_eq!(
                cold.per_team_side1.as_ref().unwrap().deck_counts,
                ms.spell_pool.as_ref().unwrap().deck_counts[1]
            );
        }

        // Turn 0 (side 0):
        // - Board 0: Cast Shield on attacker (records pub_spent[0][Shield] = 1), kill enemy Necro
        //   (d_points_me = 1 -> board 0 MUST reset with winner == 0 since points_to_win == 2!),
        //   pick offer slot 0, end turn.
        // - Board 1: pick offer slot 1, end turn. (Offer slot 2 flushes into passed[0]!)
        let b0_actions = [
            MinionsMove::CastSpell {
                spell: SpellId::Shield,
                target: attacker_cell,
            },
            MinionsMove::Attack {
                from: attacker_cell,
                to: target_necro,
            },
            MinionsMove::PickSpell { idx: 0 },
            MinionsMove::EndPhase,
        ];
        let b1_actions = [MinionsMove::PickSpell { idx: 1 }, MinionsMove::EndPhase];
        let deltas = ms
            .execute_board_turn(&[3, 3], &[&b0_actions, &b1_actions])
            .expect("Turn 0 board execution");
        assert_eq!(deltas[0].d_points_me, 1);
        assert_eq!(ms.winner, 0, "match continues at 1-0 out of 2");
        assert_eq!(ms.scores, [1, 0]);
        assert_eq!(ms.turn, 1);

        // Both boards MUST have synced scores=[1, 0], points_to_win=2, turn=1, turn_cap=40,
        // winner == 0 (board 0 reset properly!), AND synced pub_spent/passed/pub_passed_cnt!
        let pool_ref = ms.spell_pool.as_ref().unwrap();
        assert_eq!(pool_ref.pub_spent[0][SpellId::Shield.index()], 1);
        assert_eq!(pool_ref.pub_passed_cnt[0], 1);
        for b in 0..2 {
            let brd = ms.boards[b].as_ref().unwrap();
            assert_eq!(brd.winner, 0, "board {} must NOT be terminal after 1/2 points", b);
            assert_eq!(brd.scores, [1, 0], "board {} scores synced", b);
            assert_eq!(brd.points_to_win, 2);
            assert_eq!(brd.turn, 1, "board {} turn synced", b);
            assert_eq!(brd.turn_cap, 40);
            let cold = &brd.spells.as_ref().unwrap().cold;
            assert_eq!(cold.pub_spent, pool_ref.pub_spent[0], "sibling board {} sees Shield spent", b);
            assert_eq!(cold.passed, pool_ref.passed, "board {} sees passed", b);
            assert_eq!(cold.pub_passed_cnt, pool_ref.pub_passed_cnt, "board {} sees pub_passed_cnt", b);
            assert_eq!(cold.per_team_side1.as_ref().unwrap().pub_spent, pool_ref.pub_spent[1]);
        }

        // Turn 1 (side 1): verify begin_next_turn_random synced the drawn offer_row onto BOTH boards!
        ms.begin_next_turn_random().unwrap();
        let expected_offer = ms.spell_pool.as_ref().unwrap().offer_row;
        assert_eq!(expected_offer.len(), 3);
        for b in 0..2 {
            let cold = &ms.boards[b].as_ref().unwrap().spells.as_ref().unwrap().cold;
            assert_eq!(
                cold.offered,
                Some(expected_offer),
                "board {} must see drawn Turn 1 offer_row immediately after begin_next_turn_random",
                b
            );
        }
        // On a B = 1 match, per-board `cold.check_conservation()` must ALSO hold right after `begin_next_turn_random`!
        let b_single = make_spell_board(WAVE1_SPELL_MASK, 99);
        let pool_single = TeamSpellPool::new(WAVE1_SPELL_MASK, [51, 61]);
        let mut ms_single = MatchState::new(
            vec![b_single],
            None,
            None,
            [6, 6],
            2,
            40,
            0,
            Some(pool_single),
        )
        .unwrap();
        let single_t0 = [MinionsMove::PickSpell { idx: 0 }, MinionsMove::EndPhase];
        ms_single.execute_board_turn(&[6], &[&single_t0]).unwrap();
        ms_single.begin_next_turn_random().unwrap();
        let single_cold = &ms_single.boards[0].as_ref().unwrap().spells.as_ref().unwrap().cold;
        assert!(single_cold.offered.is_some());
        assert!(
            single_cold.check_conservation(),
            "B=1 board cold.check_conservation must hold right after begin_next_turn_random"
        );
        // Step Turn 1 on reset board 0 and board 1!
        let pass_b0 = [
            MinionsMove::PickSpell { idx: 0 },
            MinionsMove::EndPhase,
            MinionsMove::EndPhase,
        ];
        let pass_b1 = [
            MinionsMove::PickSpell { idx: 1 },
            MinionsMove::EndPhase,
            MinionsMove::EndPhase,
        ];
        ms.execute_board_turn(&[3, 3], &[&pass_b0, &pass_b1])
            .expect("Turn 1 on reset board 0 must not crash");
        assert_eq!(ms.turn, 2);
        assert_eq!(ms.boards[0].as_ref().unwrap().turn, 2);
        assert_eq!(ms.boards[1].as_ref().unwrap().turn, 2);

        // Force side 0 reshuffle and verify sync clears pub_spent[0] / passed[0] / pub_passed_cnt[0]
        // on BOTH boards!
        ms.spell_pool.as_mut().unwrap().reshuffle(0);
        ms.sync_boards_public_view();
        let pool_after = ms.spell_pool.as_ref().unwrap();
        assert_eq!(pool_after.pub_spent[0][SpellId::Shield.index()], 0);
        assert_eq!(pool_after.pub_passed_cnt[0], 0);
        for b in 0..2 {
            let cold = &ms.boards[b].as_ref().unwrap().spells.as_ref().unwrap().cold;
            assert_eq!(cold.pub_spent, [0; NUM_SPELLS]);
            assert_eq!(cold.passed[0], [0; NUM_SPELLS]);
            assert_eq!(cold.pub_passed_cnt[0], 0);
            assert_eq!(cold.deck_counts, pool_after.deck_counts[0]);
        }
        assert!(ms.check_spell_conservation(0));
        assert!(ms.check_spell_conservation(1));
    }

    #[test]
    fn prepare_board_for_play_syncs_opp_teched_avail_without_mutating_public_view() {
        let mut tl = TechlineState::from_order(&[TechSlot::Unit(Unit::SKELETON.0), TechSlot::Unit(Unit::GHOST.0)]);
        let skel_bit = 1u32 << Unit::SKELETON.0;
        let ghost_bit = 1u32 << Unit::GHOST.0;
        // Side 1 (opp) completed Skeleton on Turn T-1 (`teched[1]` has it, `avail_this_turn[1]` does not yet).
        // Side 0 (me) completed Ghost on Turn T (`teched[0]` has it, `avail_this_turn[0]` must stay locked!).
        tl.avail_this_turn = [ZOMBIE_AVAIL_BIT, ZOMBIE_AVAIL_BIT];
        tl.teched = [ZOMBIE_AVAIL_BIT | ghost_bit, ZOMBIE_AVAIL_BIT | skel_bit];
        let b0 = MinionsState::default();
        let ms = MatchState::new(
            vec![b0],
            Some(TechlineConfig::LOCKED),
            Some(tl),
            [6, 6],
            1,
            MAX_TURNS,
            0,
            None,
        )
        .unwrap();

        // Public view on MatchState.boards[0] keeps exact `avail_this_turn` (no mutation).
        let pub_b0 = ms.boards[0].as_ref().unwrap();
        assert_eq!(pub_b0.avail[0], ZOMBIE_AVAIL_BIT);
        assert_eq!(pub_b0.avail[1], ZOMBIE_AVAIL_BIT);

        // Prepared standalone copy for Stage-2 / Ply-1 menu exposes opp's pending `teched[opp]`
        // for Ply-2 opponent nodes while keeping Hero's newly completed `teched[me]` locked.
        let prep = ms.prepare_board_for_play(0, 6).unwrap();
        assert_eq!(prep.avail[0], ZOMBIE_AVAIL_BIT);
        assert_eq!(prep.avail[1], ZOMBIE_AVAIL_BIT | skel_bit);
        assert!(!prep.can_buy(0, Unit::GHOST));
        assert!(prep.can_buy(1, Unit::SKELETON));
        // Original MatchState.boards[0] remains untouched.
        assert_eq!(ms.boards[0].as_ref().unwrap().avail[1], ZOMBIE_AVAIL_BIT);
    }

    #[test]
    fn match_state_token_round_trip_preserves_full_state() {
        let cfg = TechlineConfig::LOCKED;
        let order = [
            TechSlot::Unit(2),
            TechSlot::Unit(3),
            TechSlot::Special(SpecialTech::Copycat),
            TechSlot::Special(SpecialTech::Metamagic),
            TechSlot::Special(SpecialTech::Thaumaturgy),
        ];
        let tl = TechlineState::from_order(&order);
        let b0 = make_spell_board(WAVE1_SPELL_MASK, 77);
        let pool = TeamSpellPool::new(WAVE1_SPELL_MASK, [101, 202]);
        let mut ms = MatchState::new(
            vec![b0],
            Some(cfg),
            Some(tl),
            [6, 9],
            2,
            240,
            0,
            Some(pool),
        )
        .unwrap();

        let step_m = ms.apply_generaling_move_detailed(GeneralingMove::March).unwrap();
        assert_eq!(step_m.cost_paid, 0);
        let step_buy = ms
            .apply_generaling_move_detailed(GeneralingMove::BuyExtraCredit)
            .unwrap();
        assert_eq!(step_buy.cost_paid, 5);
        assert!(step_buy.triggers_extra_credit_spell_draw);
        assert_eq!(ms.phase, TurnPhase::SpellRevealChance);
        let drawn = ms.resolve_spell_reveal_random().unwrap();
        assert_eq!(drawn.len(), 1);
        assert_eq!(ms.phase, TurnPhase::Generaling);

        let tok = ms.encode_match_token().unwrap();
        assert!(tok.starts_with("m1:"));
        let dec = MatchState::decode_match_token(&tok).unwrap();
        assert_eq!(dec.num_boards, ms.num_boards);
        assert_eq!(dec.money, ms.money);
        assert_eq!(dec.scores, ms.scores);
        assert_eq!(dec.points_to_win, ms.points_to_win);
        assert_eq!(dec.turn, ms.turn);
        assert_eq!(dec.turn_cap, ms.turn_cap);
        assert_eq!(dec.side, ms.side);
        assert_eq!(dec.phase, ms.phase);
        assert_eq!(dec.pending_reveal, ms.pending_reveal);
        assert_eq!(dec.winner, ms.winner);
        assert_eq!(dec.techline, ms.techline);
        assert_eq!(dec.techline_cfg, ms.techline_cfg);
        assert_eq!(dec.spell_pool, ms.spell_pool);
        assert_eq!(dec.r_doom_board, ms.r_doom_board);
        assert_eq!(dec.r_doom_total, ms.r_doom_total);
        assert_eq!(dec.m_eff_rem, ms.m_eff_rem);
        assert_eq!(dec.boards[0].as_ref().unwrap().money, ms.boards[0].as_ref().unwrap().money);
        assert_eq!(dec.boards[0].as_ref().unwrap().avail, ms.boards[0].as_ref().unwrap().avail);

        assert!(MatchState::decode_match_token("bad_prefix:00").is_err());
        assert!(MatchState::decode_match_token("m1:zzzz").is_err());
    }
}
