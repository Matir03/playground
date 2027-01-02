//! Fresh, purpose-built Cat-3 (`Reposition`, `Retreat`, `Portal`, `Spawn`, `LesserSpawn`,
//! `Farspawn`, `RaiseZombie`) post-combat engine for the per-variable arbitrary-order lattice:
//!
//!   `Stage::PostMoves` (per-unit arbitrary-order non-combat moves, board-wide `dst in 0..100`)
//!     -> `Stage::Spawns` (per-hex arbitrary-order spawns + Cat-3b + `RaiseZombie` + `Repo`-shift)
//!     -> `Stage::PostPortal` (optional tiny joint stage ONLY when `Portal` is held)
//!     -> `Stage::EndDurations` -> `Stage::CardSettlement`
//!
//! Replaces unordered `Stage::PostCombatBoard` (eliminating `k!` permutation explosion and
//! 55-way flat `kbest` targets while preserving 100% arbitrary-order lattice semantics and
//! exact `Minions::is_legal` + `Minions::apply` soundness).

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use playground_core::Game;

use crate::bitboard::{bit, cells, dilate, has, reachable, Bb, FULL};
use crate::game::{
    Minions, MinionsMove, MinionsState, ATTACKED, EXHAUSTED, MOVED, PHASE_ATTACK, PHASE_SPAWN,
};
use crate::map::{dist, NEIGHBORS, NO_CELL, NUM_CELLS};
use crate::pcb::{
    CAT3_FAR, CAT3_LESSER, CAT3_PORTAL, CAT3_RAISE, CAT3_REPO, CAT3_RETREAT, CAT3_SPAWN, NUM_CAT3,
};
use crate::spells::{
    offer_slot_bit, SpellId, CAT3_SPELL_MASK, MAX_CAT3_MOVES, MAX_OFFER, MAX_PORTALS,
    MAX_RAISE_ZOMBIES, MAX_SPAWN_GRANTS, OFFER_MASK_NONE,
};
use crate::turn::{move_dest_opt, offset_index, TurnSpec, MOVE_EXILE, NO_MOVE};
use crate::units::{Unit, BUYABLE};

/// Choice code in `Stage::Spawns` for free `$0` `SpellId::RaiseZombie` at the current hex.
pub const SPAWN_RAISE_ZOMBIE_CHOICE: u8 = 26;

/// Exile sentinel destination in `Stage::PostMoves` and `SpellTurnSpec::cat3_moves` (`0..NUM_CELLS`
/// are board hexes; `MOVE_EXILE == 37` collides with hex cell `37 = (7, 3)` on 10x10!).
pub const POST_MOVE_EXILE_DST: u8 = 254;

/// Done sentinel choice in `Stage::PostPortal`.
pub const PORTAL_DONE_CHOICE: u8 = 255;

/// Map a Cat-3 [`SpellId`] to its index `0..7` in `pcb_cards` / `PostCat3State` arrays.
#[inline]
pub const fn cat3_index(spell: SpellId) -> Option<usize> {
    match spell {
        SpellId::Reposition => Some(CAT3_REPO),
        SpellId::Portal => Some(CAT3_PORTAL),
        SpellId::Retreat => Some(CAT3_RETREAT),
        SpellId::Spawn => Some(CAT3_SPAWN),
        SpellId::LesserSpawn => Some(CAT3_LESSER),
        SpellId::Farspawn => Some(CAT3_FAR),
        SpellId::RaiseZombie => Some(CAT3_RAISE),
        _ => None,
    }
}

/// One legal option for a single friendly unit during `Stage::PostMoves`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PostMoveOption {
    /// Destination hex `0..NUM_CELLS`, or [`POST_MOVE_EXILE_DST`] (`254`).
    pub dst: u8,
    /// Minimum Cat-3a cards required (`0` for normal move / stay / exile, `>= 1` for `Retreat`/`Reposition`).
    pub cat3_cards: u8,
    /// True iff 1 `Retreat` card is used for the first extra step (remaining `cat3_cards - 1` are `Reposition`).
    pub used_retreat: bool,
}

/// One committed unit decision during `Stage::PostMoves`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PostMoveCommit {
    /// Unit's origin cell on `s_cs` (the post-combat `PHASE_ATTACK` board).
    pub orig: u8,
    /// Final destination cell `0..NUM_CELLS`, or [`POST_MOVE_EXILE_DST`] (`254`).
    pub dst: u8,
    /// Total Cat-3a cards spent for this unit (`0` = stay/normal move/exile).
    pub cat3_cards: u8,
    /// Whether the first Cat-3a step used `Retreat` (else all `Reposition`).
    pub used_retreat: bool,
}

/// Exact Cat-3b realization mode for a single spawn committed during `Stage::Spawns`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpawnMode {
    /// Native `spawn_bb(0)` or an anchor that already received `SpellId::Spawn` this turn (0 cards).
    Native,
    /// Grant unlimited turn-long adjacent spawns to ready non-Necro `anchor` (`SpellId::Spawn`).
    GrantSpawn(u8),
    /// Grant 1-use adjacent spawn to ready non-Necro `anchor` (`SpellId::LesserSpawn`).
    GrantLesser(u8),
    /// Grant 1-use range-2 spawn to ready `anchor` (`SpellId::Farspawn`).
    GrantFar(u8),
    /// Free `$0` `SpellId::RaiseZombie` from ready non-Necro `anchor` (dist 1).
    RaiseZombie(u8),
    /// Free `$0` `Farspawn(anchor)` + `RaiseZombie(anchor, at)` (dist 2).
    FarRaiseZombie(u8),
    /// Spawn at adjacent hex `via` (via `inner_mode`) then `Reposition(via -> at)`.
    RepoShift {
        via: u8,
        via_anchor: u8,
        via_kind: u8, // 0=Native, 1=Spawn, 2=Lesser, 3=Far, 4=RaiseZombie
    },
}

/// One committed spawn during `Stage::Spawns`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PostSpawnCommit {
    pub at: u8,
    pub unit: u8,
    pub is_raise_zombie: bool,
    pub mode: SpawnMode,
}

/// Lightweight per-turn state carried cleanly across `Stage::PostMoves -> Spawns -> PostPortal`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostCat3State {
    /// Post-combat `PHASE_ATTACK` state at entry to `Stage::PostMoves`.
    pub s_cs: Arc<MinionsState>,
    /// Friendly units on `s_cs` eligible to move in `Stage::PostMoves` (non-empty movers).
    pub mover_origs_bb: Bb,
    /// Fixed occupied friendly cells: immovable friendly units + already-committed final destinations.
    pub fixed_occ_bb: Bb,
    /// Friendly units on `s_cs` exiled in `Stage::PostMoves`.
    pub exiled_bb: Bb,
    /// Base hand Cat-3 card counts `[repo, portal, retreat, spawn, lesser, far, raise]`.
    pub base_cards: [u8; NUM_CAT3],
    /// Offer slots holding a Cat-3 spell (`slot_idx -> cat3_idx`).
    pub offer_cat3: [u8; MAX_OFFER],
    pub n_offer_slots: u8,
    /// Cards spent so far across `PostMoves`, `Spawns`, `PostPortal`.
    pub spent_cards: [u8; NUM_CAT3],
    /// Maximum total Cat-3 cards spendable under turn `Phi` budget (including optional `ManaWell`).
    pub max_phi: u8,
    /// Total Cat-3 cards spent so far (`sum(spent_cards)`).
    pub spent_phi: u8,
    /// Committed `PostMoves` decisions.
    pub moves: Vec<PostMoveCommit>,
    /// Post-move `PHASE_SPAWN` state snapshot (filled on exit of `Stage::PostMoves`).
    pub post_moves_state: Option<Arc<MinionsState>>,
    /// Exact action sequence emitted by `Stage::PostMoves` (including `EndPhase` if `!spawn_locked`).
    pub post_move_actions: Vec<MinionsMove>,
    /// Cells on post-move board that received `SpellId::Spawn` this turn (unlimited adj-1 spawns).
    pub spawn_granted_bb: Bb,
    /// Committed `Stage::Spawns` entries.
    pub spawns: Vec<PostSpawnCommit>,
    /// Committed `Stage::PostPortal` swaps `(c1, c2)`.
    pub portals: Vec<(u8, u8)>,
    /// Total gold spent on paid spawns so far.
    pub money_spent: u16,
}

impl PostCat3State {
    /// Construct initial [`PostCat3State`] from post-combat `PHASE_ATTACK` state `s_cs`
    /// and the current `offer_alive` bitmask + `phi_avail` budget.
    pub fn new(
        s_cs: Arc<MinionsState>,
        phi_avail: i32,
        offer_alive: u32,
    ) -> (Self, Vec<u8>) {
        let mut base_cards = [0u8; NUM_CAT3];
        let mut offer_cat3 = [u8::MAX; MAX_OFFER];
        let mut n_offer_slots = 0u8;
        if s_cs.spells_enabled {
            if let Some(sp) = s_cs.spells.as_deref() {
                let me = s_cs.side as usize;
                let active = sp.cold.active_mask & CAT3_SPELL_MASK;
                for (idx, spell) in [
                    SpellId::Reposition,
                    SpellId::Portal,
                    SpellId::Retreat,
                    SpellId::Spawn,
                    SpellId::LesserSpawn,
                    SpellId::Farspawn,
                    SpellId::RaiseZombie,
                ]
                .into_iter()
                .enumerate()
                {
                    if (active & spell.bit()) != 0 {
                        base_cards[idx] = sp.cold.hands[me][spell.index()];
                    }
                }
                if let Some(pool) = sp.cold.offered {
                    n_offer_slots = pool.len().min(MAX_OFFER) as u8;
                    for (si, &card) in pool.as_slice().iter().take(MAX_OFFER).enumerate() {
                        if (active & card.bit()) != 0 {
                            if let Some(ci) = cat3_index(card) {
                                offer_cat3[si] = ci as u8;
                            }
                        }
                    }
                }
            }
        }
        let max_phi = phi_avail.clamp(0, 32) as u8;
        let mut st = Self {
            s_cs: Arc::clone(&s_cs),
            mover_origs_bb: 0,
            fixed_occ_bb: 0,
            exiled_bb: 0,
            base_cards,
            offer_cat3,
            n_offer_slots,
            spent_cards: [0; NUM_CAT3],
            max_phi,
            spent_phi: 0,
            moves: Vec::new(),
            post_moves_state: None,
            post_move_actions: Vec::new(),
            spawn_granted_bb: s_cs
                .spells
                .as_deref()
                .map_or(0, |sp| sp.turn_spawn_grant),
            spawns: Vec::new(),
            portals: Vec::new(),
            money_spent: 0,
        };
        let has_repo = st.rem_cards(CAT3_REPO, offer_alive) > 0 && st.rem_phi() > 0;
        let has_retreat = st.rem_cards(CAT3_RETREAT, offer_alive) > 0 && st.rem_phi() > 0;
        let my_bb = s_cs.side_bb(0);
        let mut movers = Vec::new();
        for c in cells(my_bb) {
            let Some((_, _u)) = s_cs.piece_at(c) else {
                continue;
            };
            let eff = s_cs.effective_stats_at(c);
            let ps = s_cs.pstate[c as usize];
            let can_normal = (ps & (MOVED | ATTACKED | EXHAUSTED)) == 0 && eff.speed > 0;
            let can_exile = !eff.necromancer
                && Minions::is_legal(&s_cs, &MinionsMove::Exile { at: c });
            let can_repo = !eff.necromancer && has_repo;
            let can_retreat = !eff.necromancer && has_retreat && (ps & ATTACKED) != 0;
            if can_normal || can_exile || can_repo || can_retreat {
                movers.push(c);
                st.mover_origs_bb |= bit(c);
            } else {
                st.fixed_occ_bb |= bit(c);
            }
        }
        // Sound monotone fixed-point pruning: `fixed_occ_bb` only grows and `rem_phi`/`rem_cards`
        // only shrink as `PostMoves` proceeds, so any mover whose only legal option right now is
        // staying in place can never gain another option later. Moving it into `fixed_occ_bb`
        // eliminates forced 1-option `PostMoves` vars (enabling 0-decision auto-pass) and
        // tightens `can_claim_dest` for remaining movers.
        loop {
            let mut pruned = false;
            let mut i = 0usize;
            while i < movers.len() {
                let c = movers[i];
                let opts = st.move_options_for(c, st.mover_origs_bb, offer_alive);
                if opts.len() <= 1 && opts.first().is_none_or(|o| o.dst == c) {
                    movers.remove(i);
                    st.mover_origs_bb &= !bit(c);
                    st.fixed_occ_bb |= bit(c);
                    pruned = true;
                } else {
                    i += 1;
                }
            }
            if !pruned {
                break;
            }
        }
        (st, movers)
    }

    /// Remaining total `Phi` headroom for Cat-3 spells.
    #[inline]
    pub fn rem_phi(&self) -> u8 {
        self.max_phi.saturating_sub(self.spent_phi)
    }

    /// Remaining usable copies of Cat-3 card `ci` given `offer_alive`.
    #[inline]
    pub fn rem_cards(&self, ci: usize, offer_alive: u32) -> u8 {
        let mut extra = 0u8;
        if self.n_offer_slots > 0 && offer_alive != OFFER_MASK_NONE {
            for si in 0..(self.n_offer_slots as usize) {
                if (offer_alive & offer_slot_bit(si as u8)) != 0
                    && self.offer_cat3[si] == ci as u8
                {
                    extra = 1;
                    break;
                }
            }
        }
        self.base_cards[ci]
            .saturating_add(extra)
            .saturating_sub(self.spent_cards[ci])
    }

    /// Spend `n` copies of Cat-3 card `ci`, narrowing `offer_alive` if base hand is exceeded.
    /// Returns `false` if unaffordable.
    pub fn spend_card(&mut self, ci: usize, n: u8, offer_alive: &mut u32) -> bool {
        if n == 0 {
            return true;
        }
        if n > self.rem_phi() || n > self.rem_cards(ci, *offer_alive) {
            return false;
        }
        let next_spent = self.spent_cards[ci].saturating_add(n);
        if next_spent > self.base_cards[ci] {
            let mut need_mask = OFFER_MASK_NONE;
            for si in 0..(self.n_offer_slots as usize) {
                if self.offer_cat3[si] == ci as u8 {
                    need_mask |= offer_slot_bit(si as u8);
                }
            }
            let narrowed = *offer_alive & need_mask;
            if narrowed == OFFER_MASK_NONE {
                return false;
            }
            *offer_alive = narrowed;
        }
        self.spent_cards[ci] = next_spent;
        self.spent_phi = self.spent_phi.saturating_add(n);
        true
    }

    /// True iff any Cat-3 card has been spent so far.
    #[inline]
    pub fn any_cat3_spent(&self) -> bool {
        self.spent_phi > 0
    }

    /// Compute all legal [`PostMoveOption`]s for undecided unit at `orig` on `self.s_cs`.
    pub fn move_options_for(
        &self,
        orig: u8,
        undecided_bb: Bb,
        offer_alive: u32,
    ) -> Vec<PostMoveOption> {
        let s = &self.s_cs;
        let Some((sd, _u)) = s.piece_at(orig) else {
            return Vec::new();
        };
        if sd != 0 {
            return Vec::new();
        }
        let eff = s.effective_stats_at(orig);
        let ps = s.pstate[orig as usize];
        let can_normal = (ps & (MOVED | ATTACKED | EXHAUSTED)) == 0 && eff.speed > 0;
        let u_attacked = (ps & ATTACKED) != 0;
        let enemies_bb = s.side_bb(1);
        let passable_all = !s.blocked_enter_bb_for_stats(&eff) & !enemies_bb;
        let fixed_occ = self.fixed_occ_bb;
        // Normal reach: flying ignores unit blockers; non-flying can pass through undecided
        // friendly movers (who may vacate) but never fixed_occ or enemies.
        let reach_0: Bb = if can_normal {
            if eff.flying {
                (reachable(bit(orig), eff.speed, passable_all) & !fixed_occ) | bit(orig)
            } else {
                reachable(bit(orig), eff.speed, passable_all & !fixed_occ)
            }
        } else {
            bit(orig)
        };

        let mut out = Vec::with_capacity(16);
        let mut emitted: Bb = 0;

        let rem_repo_now = self.rem_cards(CAT3_REPO, offer_alive);
        let rem_ret_now = self.rem_cards(CAT3_RETREAT, offer_alive);
        let rem_phi_now = self.rem_phi();

        // 0-spell destinations (`reach_0`, excluding `fixed_occ` except stay if not claimed).
        let free_reach_0 = reach_0 & !fixed_occ;
        for dst in cells(free_reach_0) {
            if dst != orig
                && !self.can_claim_dest(
                    orig,
                    dst,
                    undecided_bb,
                    rem_repo_now,
                    rem_ret_now,
                    rem_phi_now,
                )
            {
                continue;
            }
            out.push(PostMoveOption {
                dst,
                cat3_cards: 0,
                used_retreat: false,
            });
            emitted |= bit(dst);
        }

        let cat3_move_slots_used = self
            .moves
            .iter()
            .filter(|m| {
                m.cat3_cards > 0
                    || (m.dst == POST_MOVE_EXILE_DST
                        && (s.pstate[m.orig as usize] & (MOVED | ATTACKED | EXHAUSTED)) != 0)
            })
            .count();

        // Exile option (0 spells, non-Necro only).
        let exile_needs_slot = (ps & (MOVED | ATTACKED | EXHAUSTED)) != 0;
        if !eff.necromancer
            && (!exile_needs_slot || cat3_move_slots_used < MAX_CAT3_MOVES)
            && Minions::is_legal(s, &MinionsMove::Exile { at: orig })
        {
            out.push(PostMoveOption {
                dst: POST_MOVE_EXILE_DST,
                cat3_cards: 0,
                used_retreat: false,
            });
        }

        // Cat-3a (`Reposition` / `Retreat`) BFS for non-Necro units up to `max_extra` steps
        // beyond `reach_0`, allowing ANY destination hex `0..NUM_CELLS` on the board!
        if !eff.necromancer && rem_phi_now > 0 && cat3_move_slots_used < MAX_CAT3_MOVES {
            let can_ret = u_attacked && rem_ret_now > 0;
            let max_extra = rem_repo_now
                .saturating_add(u8::from(can_ret))
                .min(rem_phi_now);
            if max_extra > 0 {
                let step_pass = passable_all & !fixed_occ;
                let mut seen = reach_0;
                let mut frontier = reach_0;
                for d in 1..=max_extra {
                    let next = dilate(frontier) & step_pass & !seen;
                    if next == 0 {
                        break;
                    }
                    seen |= next;
                    frontier = next;
                    let ret_used = u8::from(can_ret);
                    let repo_used = d.saturating_sub(ret_used);
                    let rem_repo_after = rem_repo_now.saturating_sub(repo_used);
                    let rem_ret_after = rem_ret_now.saturating_sub(ret_used);
                    let rem_phi_after = rem_phi_now.saturating_sub(d);
                    for dst in cells(next) {
                        if has(emitted, dst) {
                            continue;
                        }
                        if !self.can_claim_dest(
                            orig,
                            dst,
                            undecided_bb,
                            rem_repo_after,
                            rem_ret_after,
                            rem_phi_after,
                        ) {
                            continue;
                        }
                        out.push(PostMoveOption {
                            dst,
                            cat3_cards: d,
                            used_retreat: can_ret,
                        });
                        emitted |= bit(dst);
                    }
                }
            }
        }
        out
    }

    /// Fast soundness guard preventing dead ends when claiming `dst`:
    /// 1. Rejects any `orig -> dst` that closes a directed cycle among already-committed moves
    ///    (which `realize_post_moves_on` can never sequentially order).
    /// 2. If `dst` is currently occupied by an undecided friendly mover `v`, verifies `v` actually
    ///    retains a legal way to vacate under the post-choice card budget.
    fn can_claim_dest(
        &self,
        orig: u8,
        dst: u8,
        undecided_bb: Bb,
        rem_repo_after: u8,
        rem_ret_after: u8,
        rem_phi_after: u8,
    ) -> bool {
        if has(self.fixed_occ_bb, dst) {
            return false;
        }
        // 1. Cycle check along already-committed moves: if `dst -> ... -> orig`, adding `orig -> dst`
        //    forms an unorderable cycle in `realize_post_moves_on`.
        if dst != orig {
            let mut cur = dst;
            for _ in 0..self.moves.len() {
                if let Some(m) = self.moves.iter().find(|m| m.orig == cur) {
                    if m.dst == POST_MOVE_EXILE_DST || m.dst == cur {
                        break;
                    }
                    if m.dst == orig {
                        return false;
                    }
                    cur = m.dst;
                } else {
                    break;
                }
            }
        }
        let other_undecided = undecided_bb & !bit(orig);
        if !has(other_undecided, dst) {
            return true;
        }
        // 2. `dst` is currently occupied by an undecided mover `v`: verify `v` can actually vacate.
        let s = &self.s_cs;
        let Some((0, _)) = s.piece_at(dst) else {
            return true;
        };
        let eff_v = s.effective_stats_at(dst);
        let ps_v = s.pstate[dst as usize];
        let can_normal_v = (ps_v & (MOVED | ATTACKED | EXHAUSTED)) == 0 && eff_v.speed > 0;
        let can_spell_v = !eff_v.necromancer
            && rem_phi_after > 0
            && (rem_repo_after > 0 || ((ps_v & ATTACKED) != 0 && rem_ret_after > 0));
        let next_fixed = self.fixed_occ_bb | bit(dst);
        let enemies_bb = s.side_bb(1);
        let pass_v = !s.blocked_enter_bb_for_stats(&eff_v) & !enemies_bb & !next_fixed;
        if (can_normal_v || can_spell_v) && (dilate(bit(dst)) & pass_v) != 0 {
            return true;
        }
        if can_normal_v
            && eff_v.flying
            && (reachable(
                bit(dst),
                eff_v.speed,
                !s.blocked_enter_bb_for_stats(&eff_v) & !enemies_bb,
            ) & !next_fixed)
                != 0
        {
            return true;
        }
        !eff_v.necromancer && Minions::is_legal(s, &MinionsMove::Exile { at: dst })
    }

    /// Apply one unit's `PostMoves` choice (`dst` or [`POST_MOVE_EXILE_DST`]) and narrow `offer_alive`.
    pub fn apply_move_choice(
        &mut self,
        orig: u8,
        opt: PostMoveOption,
        offer_alive: &mut u32,
    ) -> bool {
        if opt.cat3_cards > 0 {
            if opt.used_retreat {
                if !self.spend_card(CAT3_RETREAT, 1, offer_alive) {
                    return false;
                }
                if opt.cat3_cards > 1 && !self.spend_card(CAT3_REPO, opt.cat3_cards - 1, offer_alive) {
                    return false;
                }
            } else if !self.spend_card(CAT3_REPO, opt.cat3_cards, offer_alive) {
                return false;
            }
        }
        if opt.dst == POST_MOVE_EXILE_DST {
            self.exiled_bb |= bit(orig);
        } else {
            self.fixed_occ_bb |= bit(opt.dst);
        }
        self.moves.push(PostMoveCommit {
            orig,
            dst: opt.dst,
            cat3_cards: opt.cat3_cards,
            used_retreat: opt.used_retreat,
        });
        true
    }

    /// Replay all committed `PostMoves` on `self.s_cs`, verifying every action with
    /// `Minions::is_legal` + `Minions::apply`, then enter `PHASE_SPAWN` (unless `spawn_locked`).
    pub fn finish_post_moves(&mut self) -> Result<MinionsState> {
        let max_repo = self.spent_cards[CAT3_REPO];
        let (post, acts) = realize_post_moves_on_budget(&self.s_cs, &self.moves, max_repo)?;
        let mut actual_repo = 0u8;
        let mut actual_retreat = 0u8;
        for mv in &acts {
            if let MinionsMove::CastSpell2 { spell, .. } = mv {
                match spell {
                    SpellId::Reposition => actual_repo = actual_repo.saturating_add(1),
                    SpellId::Retreat => actual_retreat = actual_retreat.saturating_add(1),
                    _ => {}
                }
            }
        }
        self.spent_cards[CAT3_REPO] = actual_repo;
        self.spent_cards[CAT3_RETREAT] = actual_retreat;
        self.spent_phi = self.spent_cards.iter().copied().fold(0u8, u8::saturating_add);
        self.post_moves_state = Some(Arc::new(post.clone()));
        self.post_move_actions = acts;
        Ok(post)
    }

    /// Compute the bitboard of all candidate spawn hexes on `post` (native `spawn_bb(0)` plus
    /// Cat-3b `Spawn`/`LesserSpawn`/`Farspawn`/`RaiseZombie` and `Reposition`-shifted hexes).
    pub fn candidate_spawn_bb(&self, post: &MinionsState, offer_alive: u32) -> Bb {
        if post.spawn_locked || post.phase != PHASE_SPAWN {
            return 0;
        }
        let occ = post.side_bb(0) | post.side_bb(1);
        let empty = !occ & FULL;
        let native = post.spawn_bb(0);
        if self.rem_phi() == 0 {
            return native;
        }
        let rem_spawn = self.rem_cards(CAT3_SPAWN, offer_alive);
        let rem_lesser = self.rem_cards(CAT3_LESSER, offer_alive);
        let rem_far = self.rem_cards(CAT3_FAR, offer_alive);
        let rem_raise = self.rem_cards(CAT3_RAISE, offer_alive);
        let rem_repo = self.rem_cards(CAT3_REPO, offer_alive);

        let mut ready_non_necro: Bb = 0;
        let mut ready_any: Bb = 0;
        for c in cells(post.side_bb(0)) {
            if (post.pstate[c as usize] & EXHAUSTED) != 0 {
                continue;
            }
            ready_any |= bit(c);
            if let Some((0, u)) = post.piece_at(c) {
                if !post.stats_for(0, u).necromancer {
                    ready_non_necro |= bit(c);
                }
            }
        }

        let mut extra: Bb = 0;
        if (rem_spawn | rem_lesser | rem_far | rem_raise) > 0 {
            extra |= dilate(ready_non_necro) & empty;
        }
        if rem_far > 0 {
            let r1 = dilate(ready_any);
            let r2 = dilate(r1) & !ready_any;
            extra |= (r1 | r2) & empty;
        }
        let base_spawns = native | extra;
        if rem_repo > 0 && base_spawns != 0 {
            // `Spawn(u, h_src) -> Reposition(h_src -> dst)` (requires `h_src` empty & spawnable).
            let shifted = dilate(base_spawns) & empty;
            return base_spawns | shifted;
        }
        base_spawns
    }

    /// Find the cheapest legal [`SpawnMode`] for a paid unit `u` at `at` on `post`.
    pub fn best_paid_spawn_mode(
        &self,
        post: &MinionsState,
        at: u8,
        unit: Unit,
        offer_alive: u32,
    ) -> Option<SpawnMode> {
        if post.cells[at as usize] != 0 || !post.can_spawn_at(unit, at) {
            return None;
        }
        // 0-card native spawn (adjacent to Necro, native spawner, or already `Spawn`-granted unit).
        if has(post.spawn_bb(0), at) {
            return Some(SpawnMode::Native);
        }
        if self.rem_phi() == 0 {
            return None;
        }
        let rem_spawn = self.rem_cards(CAT3_SPAWN, offer_alive);
        let rem_lesser = self.rem_cards(CAT3_LESSER, offer_alive);
        let rem_far = self.rem_cards(CAT3_FAR, offer_alive);
        let rem_repo = self.rem_cards(CAT3_REPO, offer_alive);

        // 1-card dist-1 anchor: prefer `LesserSpawn` (if single use) or `Spawn` or `Farspawn`.
        if let Some(m) = self.find_dist1_paid_anchor(post, at, rem_spawn, rem_lesser, rem_far) {
            return Some(m);
        }
        // 1-card dist-2 anchor via `Farspawn`.
        if rem_far > 0 {
            if let Some(a) = find_farspawn_anchor(post, at) {
                return Some(SpawnMode::GrantFar(a));
            }
        }
        // `Reposition`-shifted spawn (`Spawn(u, via) -> Reposition(via -> at)`).
        if rem_repo > 0 {
            let eff = post.buyable_stats(unit);
            if !has(post.blocked_enter_bb_for_stats(&eff), at) {
                for via in NEIGHBORS[at as usize] {
                    if via == NO_CELL {
                        continue;
                    }
                    if post.cells[via as usize] != 0 || !post.can_spawn_at(unit, via) {
                        continue;
                    }
                    if has(post.spawn_bb(0), via) {
                        return Some(SpawnMode::RepoShift {
                            via,
                            via_anchor: NO_CELL,
                            via_kind: 0,
                        });
                    }
                    if self.rem_phi() >= 2 {
                        if let Some(inner) =
                            self.find_dist1_paid_anchor(post, via, rem_spawn, rem_lesser, rem_far)
                        {
                            let (va, vk) = match inner {
                                SpawnMode::GrantSpawn(a) => (a, 1),
                                SpawnMode::GrantLesser(a) => (a, 2),
                                SpawnMode::GrantFar(a) => (a, 3),
                                _ => continue,
                            };
                            return Some(SpawnMode::RepoShift {
                                via,
                                via_anchor: va,
                                via_kind: vk,
                            });
                        }
                        if rem_far > 0 {
                            if let Some(a) = find_farspawn_anchor(post, via) {
                                return Some(SpawnMode::RepoShift {
                                    via,
                                    via_anchor: a,
                                    via_kind: 3,
                                });
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn find_dist1_paid_anchor(
        &self,
        post: &MinionsState,
        at: u8,
        rem_spawn: u8,
        rem_lesser: u8,
        rem_far: u8,
    ) -> Option<SpawnMode> {
        let mut best_lesser = None;
        let mut best_spawn = None;
        let mut best_far = None;
        for n in NEIGHBORS[at as usize] {
            if n == NO_CELL {
                continue;
            }
            let Some((0, u)) = post.piece_at(n) else {
                continue;
            };
            if (post.pstate[n as usize] & EXHAUSTED) != 0 {
                continue;
            }
            let is_necro = post.stats_for(0, u).necromancer;
            let banners_ok = post.banner_count_at(n as usize) < 3
                && post
                    .spells
                    .as_deref()
                    .is_none_or(|sp| (sp.n_spawn_grants as usize) < MAX_SPAWN_GRANTS);
            if !is_necro && rem_spawn > 0 && best_spawn.is_none() {
                best_spawn = Some(n);
            }
            if !is_necro && rem_lesser > 0 && banners_ok && best_lesser.is_none() {
                best_lesser = Some(n);
            }
            if rem_far > 0 && banners_ok && best_far.is_none() {
                best_far = Some(n);
            }
        }
        // Prefer `Spawn` when anchor has multiple empty neighbors, else `LesserSpawn` -> `Spawn` -> `Farspawn`.
        if let Some(a) = best_spawn {
            let empty_adj = NEIGHBORS[a as usize]
                .iter()
                .filter(|&&x| x != NO_CELL && post.cells[x as usize] == 0)
                .count();
            if empty_adj >= 2 || best_lesser.is_none() {
                return Some(SpawnMode::GrantSpawn(a));
            }
        }
        if let Some(a) = best_lesser {
            return Some(SpawnMode::GrantLesser(a));
        }
        if let Some(a) = best_spawn {
            return Some(SpawnMode::GrantSpawn(a));
        }
        best_far.map(SpawnMode::GrantFar)
    }

    /// Find the cheapest legal [`SpawnMode`] for free `$0` `SpellId::RaiseZombie` at `at` on `post`.
    pub fn best_raise_zombie_mode(
        &self,
        post: &MinionsState,
        at: u8,
        offer_alive: u32,
    ) -> Option<SpawnMode> {
        if post.spawn_locked
            || post.cells[at as usize] != 0
            || !post.can_spawn_at(Unit::ZOMBIE, at)
            || self.rem_phi() == 0
            || self.rem_cards(CAT3_RAISE, offer_alive) == 0
            || (self.spent_cards[CAT3_RAISE] as usize) >= MAX_RAISE_ZOMBIES
        {
            return None;
        }
        // Dist-1 ready non-Necro anchor (1 card: `RaiseZombie`).
        for n in NEIGHBORS[at as usize] {
            if n == NO_CELL {
                continue;
            }
            if let Some((0, u)) = post.piece_at(n) {
                if !post.stats_for(0, u).necromancer && (post.pstate[n as usize] & EXHAUSTED) == 0 {
                    return Some(SpawnMode::RaiseZombie(n));
                }
            }
        }
        // Dist-2 ready non-Necro anchor via `Farspawn(a)` + `RaiseZombie(a, at)` (2 cards).
        if self.rem_phi() >= 2 && self.rem_cards(CAT3_FAR, offer_alive) > 0 {
            let grants_ok = post
                .spells
                .as_deref()
                .is_none_or(|sp| (sp.n_spawn_grants as usize) < MAX_SPAWN_GRANTS);
            if grants_ok {
                for a in cells(post.side_bb(0)) {
                    if dist(a, at) != 2 || (post.pstate[a as usize] & EXHAUSTED) != 0 {
                        continue;
                    }
                    if let Some((0, u)) = post.piece_at(a) {
                        if !post.stats_for(0, u).necromancer && post.banner_count_at(a as usize) < 3 {
                            return Some(SpawnMode::FarRaiseZombie(a));
                        }
                    }
                }
            }
        }
        None
    }

    /// Legal spawn choice codes at cell `at` (`0` = skip, `1..=25` = paid/reinf unit,
    /// `26` = free `RaiseZombie`).
    pub fn spawn_options_at(&self, post: &MinionsState, at: u8, offer_alive: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(10);
        out.push(0u8);
        if post.cells[at as usize] != 0 || post.spawn_locked {
            return out;
        }
        for &u in BUYABLE.iter() {
            if !post.roster.is_occupied(u) {
                continue;
            }
            let st = post.buyable_stats(u);
            let slot = u.reinforcement_slot().expect("buyable");
            let can_pay = post.reinforcements[0][slot] > 0
                || (post.can_buy(0, u) && post.money[0] >= st.cost);
            if !can_pay {
                continue;
            }
            if self.best_paid_spawn_mode(post, at, u, offer_alive).is_some() {
                out.push(u.0);
            }
        }
        if self.best_raise_zombie_mode(post, at, offer_alive).is_some() {
            out.push(SPAWN_RAISE_ZOMBIE_CHOICE);
        }
        out
    }

    /// Apply one spawn choice (`0`, `1..=25`, or `SPAWN_RAISE_ZOMBIE_CHOICE`) to `post`,
    /// spending Cat-3b cards and narrowing `offer_alive`. Returns `true` on success.
    pub fn apply_spawn_choice(
        &mut self,
        post: &mut MinionsState,
        at: u8,
        choice: u8,
        offer_alive: &mut u32,
    ) -> bool {
        if choice == 0 {
            return true;
        }
        if choice == SPAWN_RAISE_ZOMBIE_CHOICE {
            let Some(mode) = self.best_raise_zombie_mode(post, at, *offer_alive) else {
                return false;
            };
            let ok = match mode {
                SpawnMode::RaiseZombie(a) => {
                    if !self.spend_card(CAT3_RAISE, 1, offer_alive) {
                        return false;
                    }
                    apply_spell2_unchecked_hand(post, SpellId::RaiseZombie, a, at)
                }
                SpawnMode::FarRaiseZombie(a) => {
                    if !self.spend_card(CAT3_FAR, 1, offer_alive)
                        || !self.spend_card(CAT3_RAISE, 1, offer_alive)
                    {
                        return false;
                    }
                    apply_spell1_unchecked_hand(post, SpellId::Farspawn, a)
                        && apply_spell2_unchecked_hand(post, SpellId::RaiseZombie, a, at)
                }
                _ => false,
            };
            if ok {
                self.spawns.push(PostSpawnCommit {
                    at,
                    unit: Unit::ZOMBIE.0,
                    is_raise_zombie: true,
                    mode,
                });
            }
            return ok;
        }
        let Some(unit) = Unit::from_index(choice) else {
            return false;
        };
        let Some(mode) = self.best_paid_spawn_mode(post, at, unit, *offer_alive) else {
            return false;
        };
        let slot = match unit.reinforcement_slot() {
            Some(s) => s,
            None => return false,
        };
        let need_buy = post.reinforcements[0][slot] == 0;
        let cost = if need_buy {
            post.buyable_stats(unit).cost
        } else {
            0
        };
        let ok = match mode {
            SpawnMode::Native => true,
            SpawnMode::GrantSpawn(a) => {
                if !self.spend_card(CAT3_SPAWN, 1, offer_alive) {
                    return false;
                }
                self.spawn_granted_bb |= bit(a);
                apply_spell1_unchecked_hand(post, SpellId::Spawn, a)
            }
            SpawnMode::GrantLesser(a) => {
                if !self.spend_card(CAT3_LESSER, 1, offer_alive) {
                    return false;
                }
                apply_spell1_unchecked_hand(post, SpellId::LesserSpawn, a)
            }
            SpawnMode::GrantFar(a) => {
                if !self.spend_card(CAT3_FAR, 1, offer_alive) {
                    return false;
                }
                apply_spell1_unchecked_hand(post, SpellId::Farspawn, a)
            }
            SpawnMode::RepoShift {
                via,
                via_anchor,
                via_kind,
            } => {
                let grant_ok = match via_kind {
                    0 => true,
                    1 => {
                        self.spend_card(CAT3_SPAWN, 1, offer_alive)
                            && {
                                self.spawn_granted_bb |= bit(via_anchor);
                                apply_spell1_unchecked_hand(post, SpellId::Spawn, via_anchor)
                            }
                    }
                    2 => {
                        self.spend_card(CAT3_LESSER, 1, offer_alive)
                            && apply_spell1_unchecked_hand(post, SpellId::LesserSpawn, via_anchor)
                    }
                    3 => {
                        self.spend_card(CAT3_FAR, 1, offer_alive)
                            && apply_spell1_unchecked_hand(post, SpellId::Farspawn, via_anchor)
                    }
                    _ => false,
                };
                if !grant_ok || !self.spend_card(CAT3_REPO, 1, offer_alive) {
                    return false;
                }
                if need_buy {
                    if !Minions::is_legal(post, &MinionsMove::Buy(unit)) {
                        return false;
                    }
                    post.apply_in_place(&MinionsMove::Buy(unit));
                }
                let sp_mv = MinionsMove::Spawn { unit, at: via };
                if !Minions::is_legal(post, &sp_mv) {
                    return false;
                }
                post.apply_in_place(&sp_mv);
                if !apply_spell2_unchecked_hand(post, SpellId::Reposition, via, at) {
                    return false;
                }
                self.money_spent = self.money_spent.saturating_add(cost);
                self.spawns.push(PostSpawnCommit {
                    at,
                    unit: choice,
                    is_raise_zombie: false,
                    mode,
                });
                return true;
            }
            SpawnMode::RaiseZombie(_) | SpawnMode::FarRaiseZombie(_) => false,
        };
        if !ok {
            return false;
        }
        if need_buy {
            if !Minions::is_legal(post, &MinionsMove::Buy(unit)) {
                return false;
            }
            post.apply_in_place(&MinionsMove::Buy(unit));
        }
        let sp_mv = MinionsMove::Spawn { unit, at };
        if !Minions::is_legal(post, &sp_mv) {
            return false;
        }
        post.apply_in_place(&sp_mv);
        self.money_spent = self.money_spent.saturating_add(cost);
        self.spawns.push(PostSpawnCommit {
            at,
            unit: choice,
            is_raise_zombie: false,
            mode,
        });
        true
    }

    /// True iff `Stage::PostPortal` has at least one legal `Portal` swap available.
    pub fn has_portal_options(&self, post: &MinionsState, offer_alive: u32) -> bool {
        if self.portals.len() >= MAX_PORTALS
            || self.rem_phi() == 0
            || self.rem_cards(CAT3_PORTAL, offer_alive) == 0
        {
            return false;
        }
        let mut non_necros = [0u8; 32];
        let mut n = 0usize;
        for c in cells(post.side_bb(0)) {
            if let Some((0, u)) = post.piece_at(c) {
                if !post.stats_for(0, u).necromancer && n < non_necros.len() {
                    non_necros[n] = c;
                    n += 1;
                }
            }
        }
        for i in 0..n {
            let c1 = non_necros[i];
            let eff1 = post.effective_stats_at(c1);
            let blk1 = post.blocked_enter_bb_for_stats(&eff1);
            for &c2 in &non_necros[i + 1..n] {
                if has(blk1, c2) {
                    continue;
                }
                let eff2 = post.effective_stats_at(c2);
                if !has(post.blocked_enter_bb_for_stats(&eff2), c1) {
                    return true;
                }
            }
        }
        false
    }

    /// Legal `(choice, cell)` options for `Stage::PostPortal`:
    /// `(PORTAL_DONE_CHOICE, 0)` plus `(c2, c1)` for every legal swap pair `c1 < c2`.
    pub fn portal_options(&self, post: &MinionsState, offer_alive: u32) -> Vec<(u8, u8)> {
        let mut out = Vec::new();
        out.push((PORTAL_DONE_CHOICE, 0));
        if self.portals.len() >= MAX_PORTALS
            || self.rem_phi() == 0
            || self.rem_cards(CAT3_PORTAL, offer_alive) == 0
        {
            return out;
        }
        let mut non_necros = Vec::new();
        for c in cells(post.side_bb(0)) {
            if let Some((0, u)) = post.piece_at(c) {
                if !post.stats_for(0, u).necromancer {
                    non_necros.push(c);
                }
            }
        }
        for i in 0..non_necros.len() {
            let c1 = non_necros[i];
            let eff1 = post.effective_stats_at(c1);
            let blk1 = post.blocked_enter_bb_for_stats(&eff1);
            for &c2 in &non_necros[i + 1..] {
                if self.portals.contains(&(c1, c2)) || has(blk1, c2) {
                    continue;
                }
                let eff2 = post.effective_stats_at(c2);
                if !has(post.blocked_enter_bb_for_stats(&eff2), c1) {
                    out.push((c2, c1));
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// Apply one `Portal(c1, c2)` swap to `post`, updating `spent_cards` and `offer_alive`.
    pub fn apply_portal_swap(
        &mut self,
        post: &mut MinionsState,
        c1: u8,
        c2: u8,
        offer_alive: &mut u32,
    ) -> bool {
        if c1 == c2 || !self.spend_card(CAT3_PORTAL, 1, offer_alive) {
            return false;
        }
        if !apply_spell2_unchecked_hand(post, SpellId::Portal, c1, c2) {
            return false;
        }
        let (a, b) = if c1 < c2 { (c1, c2) } else { (c2, c1) };
        self.portals.push((a, b));
        true
    }
}

fn find_farspawn_anchor(post: &MinionsState, at: u8) -> Option<u8> {
    let grants_ok = post
        .spells
        .as_deref()
        .is_none_or(|sp| (sp.n_spawn_grants as usize) < MAX_SPAWN_GRANTS);
    if !grants_ok {
        return None;
    }
    for c in cells(post.side_bb(0)) {
        let d = dist(c, at);
        if (d == 1 || d == 2)
            && (post.pstate[c as usize] & EXHAUSTED) == 0
            && post.banner_count_at(c as usize) < 3
        {
            return Some(c);
        }
    }
    None
}

/// Apply a single-target Cat-3 spell on `post` during search simulation, temporarily granting
/// 1 copy of `spell` in hand if it is coming from the deferred 1-of-2 offer (the offer pick
/// itself is settled cleanly in `Stage::CardSettlement` `S3_OFFER`).
fn apply_spell1_unchecked_hand(post: &mut MinionsState, spell: SpellId, target: u8) -> bool {
    let mv = MinionsMove::CastSpell { spell, target };
    let mut borrowed = false;
    if let Some(sp) = post.spells.as_deref_mut() {
        let me = post.side as usize;
        if sp.cold.hands[me][spell.index()] == 0 {
            sp.cold_mut().hands[me][spell.index()] = 1;
            borrowed = true;
        }
    }
    let ok = Minions::is_legal(post, &mv);
    if ok {
        post.apply_in_place(&mv);
    } else if borrowed {
        if let Some(sp) = post.spells.as_deref_mut() {
            let me = post.side as usize;
            sp.cold_mut().hands[me][spell.index()] = 0;
        }
    }
    ok
}

/// Apply a two-target Cat-3 spell on `post` during search simulation (borrowing 1 offer copy
/// temporarily if needed; exact hand/offer economy is reconciled in `CardSettlement`).
fn apply_spell2_unchecked_hand(
    post: &mut MinionsState,
    spell: SpellId,
    target: u8,
    target2: u8,
) -> bool {
    let mv = MinionsMove::CastSpell2 {
        spell,
        target,
        target2,
    };
    let mut borrowed = false;
    if let Some(sp) = post.spells.as_deref_mut() {
        let me = post.side as usize;
        if sp.cold.hands[me][spell.index()] == 0 {
            sp.cold_mut().hands[me][spell.index()] = 1;
            borrowed = true;
        }
    }
    let ok = Minions::is_legal(post, &mv);
    if ok {
        post.apply_in_place(&mv);
    } else if borrowed {
        if let Some(sp) = post.spells.as_deref_mut() {
            let me = post.side as usize;
            sp.cold_mut().hands[me][spell.index()] = 0;
        }
    }
    ok
}

/// Shortest passable empty-hex path from `start` to `goal` (for `Reposition`/`Retreat` steps).
fn bfs_empty_path(
    s: &MinionsState,
    unit_cell: u8,
    start: u8,
    goal: u8,
    max_steps: usize,
) -> Option<Vec<u8>> {
    if start == goal {
        return Some(Vec::new());
    }
    let eff = s.effective_stats_at(unit_cell);
    let occ = (s.side_bb(0) | s.side_bb(1)) & !bit(unit_cell);
    let pass = !s.blocked_enter_bb_for_stats(&eff) & !occ;
    if !has(pass, goal) {
        return None;
    }
    let mut parent = [NO_CELL; NUM_CELLS];
    let mut depth = [u8::MAX; NUM_CELLS];
    let mut q = VecDeque::new();
    depth[start as usize] = 0;
    q.push_back(start);
    while let Some(cur) = q.pop_front() {
        let d = depth[cur as usize] as usize;
        if d >= max_steps {
            continue;
        }
        for nb in NEIGHBORS[cur as usize] {
            if nb == NO_CELL || !has(pass, nb) || depth[nb as usize] != u8::MAX {
                continue;
            }
            depth[nb as usize] = (d + 1) as u8;
            parent[nb as usize] = cur;
            if nb == goal {
                let mut rev = Vec::with_capacity(d + 1);
                let mut x = goal;
                while x != start {
                    rev.push(x);
                    x = parent[x as usize];
                }
                rev.reverse();
                return Some(rev);
            }
            q.push_back(nb);
        }
    }
    None
}

/// Execute committed `PostMoves` cleanly on `s_cs` (verifying every action with
/// `Minions::is_legal` + `Minions::apply`) and transition `PHASE_ATTACK -> PHASE_SPAWN`
/// (unless `spawn_locked`).
pub fn realize_post_moves_on(
    s_cs: &MinionsState,
    commits: &[PostMoveCommit],
) -> Result<(MinionsState, Vec<MinionsMove>)> {
    let sum_repo = commits
        .iter()
        .map(|c| {
            if c.used_retreat {
                c.cat3_cards.saturating_sub(1)
            } else {
                c.cat3_cards
            }
        })
        .fold(0u8, u8::saturating_add);
    realize_post_moves_on_budget(s_cs, commits, sum_repo)
}

fn count_repo_in_acts(acts: &[MinionsMove]) -> u8 {
    let mut n = 0u8;
    for mv in acts {
        if matches!(
            mv,
            MinionsMove::CastSpell2 {
                spell: SpellId::Reposition,
                ..
            }
        ) {
            n = n.saturating_add(1);
        }
    }
    n
}

const POST_MOVE_DFS_NODE_CAP: usize = 512;
const SPAWN_MRV_DFS_NODE_CAP: usize = 4096;

/// True iff the `orig -> dst` assignment among `movers` contains a directed cycle
/// (`orig_1 -> orig_2 -> ... -> orig_1`), which cannot be realized by sequential moves.
fn has_directed_move_cycle(movers: &[PostMoveCommit]) -> bool {
    let mut dst_of = [NO_CELL; NUM_CELLS];
    for c in movers {
        if (c.orig as usize) < NUM_CELLS && (c.dst as usize) < NUM_CELLS && c.dst != c.orig {
            dst_of[c.orig as usize] = c.dst;
        }
    }
    let mut state = [0u8; NUM_CELLS]; // 0 = unvisited, 1 = visiting, 2 = done
    for c in movers {
        let mut cur = c.orig;
        if (cur as usize) >= NUM_CELLS || state[cur as usize] != 0 {
            continue;
        }
        let mut path = [NO_CELL; 32];
        let mut plen = 0usize;
        while (cur as usize) < NUM_CELLS && dst_of[cur as usize] != NO_CELL {
            if state[cur as usize] == 1 {
                return true;
            }
            if state[cur as usize] == 2 {
                break;
            }
            state[cur as usize] = 1;
            if plen < path.len() {
                path[plen] = cur;
                plen += 1;
            }
            cur = dst_of[cur as usize];
        }
        for &p in &path[..plen] {
            state[p as usize] = 2;
        }
    }
    false
}

fn realize_post_moves_on_budget(
    s_cs: &MinionsState,
    commits: &[PostMoveCommit],
    max_total_repo: u8,
) -> Result<(MinionsState, Vec<MinionsMove>)> {
    let mut s = s_cs.clone();
    let mut actions = Vec::new();

    // 1. Apply all Exiles first (in canonical cell order) to immediately free their cells.
    let mut exiles: Vec<u8> = commits
        .iter()
        .filter(|c| c.dst == POST_MOVE_EXILE_DST)
        .map(|c| c.orig)
        .collect();
    exiles.sort_unstable();
    for orig in exiles {
        let mv = MinionsMove::Exile { at: orig };
        if !Minions::is_legal(&s, &mv) {
            bail!("post_cat3: illegal exile at {orig}");
        }
        s.apply_in_place(&mv);
        actions.push(mv);
    }

    let s_after_exiles = s.clone();
    let exile_actions_len = actions.len();

    // 2. Partition remaining movers in canonical `(orig, dst)` order so `StepState` and
    //    `realize_post_cat3_from_spec` are 100% independent of `friends` shuffle order.
    let mut all_movers: Vec<PostMoveCommit> = commits
        .iter()
        .copied()
        .filter(|c| c.dst != POST_MOVE_EXILE_DST && (c.cat3_cards > 0 || c.dst != c.orig))
        .collect();
    all_movers.sort_by_key(|c| (c.orig, c.dst));
    let mut pending_normal: Vec<(u8, u8)> = all_movers
        .iter()
        .filter(|c| c.cat3_cards == 0)
        .map(|c| (c.orig, c.dst))
        .collect();
    let mut pending_cat3: Vec<PostMoveCommit> = all_movers
        .iter()
        .copied()
        .filter(|c| c.cat3_cards > 0)
        .collect();

    // 3. Fast topological pass: execute normal moves + Cat-3a moves whenever their target path is clear.
    let mut repo_used = 0u8;
    let mut progress = true;
    while progress && (!pending_normal.is_empty() || !pending_cat3.is_empty()) {
        progress = false;
        let mut i = 0;
        while i < pending_normal.len() {
            let (from, to) = pending_normal[i];
            let mv = MinionsMove::Move { from, to };
            if Minions::is_legal(&s, &mv) {
                s.apply_in_place(&mv);
                actions.push(mv);
                pending_normal.remove(i);
                progress = true;
            } else {
                i += 1;
            }
        }
        let mut j = 0;
        while j < pending_cat3.len() {
            let mut c = pending_cat3[j];
            let rem_r = max_total_repo.saturating_sub(repo_used);
            c.cat3_cards = c.cat3_cards.min(rem_r.saturating_add(u8::from(c.used_retreat)));
            if let Some(sub_acts) = try_realize_one_cat3_move(&mut s, c) {
                repo_used = repo_used.saturating_add(count_repo_in_acts(&sub_acts));
                actions.extend(sub_acts);
                pending_cat3.remove(j);
                progress = true;
            } else {
                j += 1;
            }
        }
    }

    // 3c. Complete budget-aware backtracking ordering fallback if greedy order stalled or
    //     exceeded `max_total_repo` (e.g. a Cat-3 mover detoured around another mover that
    //     had not yet vacated its origin hex). Skip immediately on directed `orig -> dst` cycles.
    if (!pending_normal.is_empty() || !pending_cat3.is_empty() || repo_used > max_total_repo)
        && !has_directed_move_cycle(&all_movers)
    {
        if all_movers.len() <= 32 {
            let full_mask = if all_movers.len() == 32 {
                u32::MAX
            } else {
                (1u32 << all_movers.len()) - 1
            };
            let mut failed: HashSet<(u32, u8)> = HashSet::new();
            let mut bt_acts = Vec::new();
            let mut bt_state = None;
            let mut budget = POST_MOVE_DFS_NODE_CAP;
            if dfs_post_move_order(
                &s_after_exiles,
                &all_movers,
                full_mask,
                max_total_repo,
                &mut budget,
                &mut failed,
                &mut bt_acts,
                &mut bt_state,
            ) {
                s = bt_state.expect("bt_state");
                actions.truncate(exile_actions_len);
                actions.extend(bt_acts);
                pending_normal.clear();
                pending_cat3.clear();
                repo_used = count_repo_in_acts(&actions[exile_actions_len..]);
            }
        }
    }

    if !pending_normal.is_empty() || !pending_cat3.is_empty() || repo_used > max_total_repo {
        bail!(
            "post_cat3: unorderable move cycle/blockage (normal={}, cat3={}, repo={repo_used}/{max_total_repo})",
            pending_normal.len(),
            pending_cat3.len()
        );
    }

    // 4. Transition `PHASE_ATTACK -> PHASE_SPAWN` (unless `spawn_locked`).
    if s.phase == PHASE_ATTACK && !s.spawn_locked {
        let ep = MinionsMove::EndPhase;
        if !Minions::is_legal(&s, &ep) {
            bail!("post_cat3: illegal EndPhase after PostMoves");
        }
        s.apply_in_place(&ep);
        actions.push(ep);
    }
    Ok((s, actions))
}

#[allow(clippy::too_many_arguments)]
fn dfs_post_move_order(
    s: &MinionsState,
    movers: &[PostMoveCommit],
    rem_mask: u32,
    rem_repo: u8,
    budget: &mut usize,
    failed: &mut HashSet<(u32, u8)>,
    out_acts: &mut Vec<MinionsMove>,
    out_state: &mut Option<MinionsState>,
) -> bool {
    if rem_mask == 0 {
        *out_state = Some(s.clone());
        return true;
    }
    if *budget == 0 {
        return false;
    }
    let key = (rem_mask, rem_repo);
    if failed.contains(&key) {
        return false;
    }
    *budget -= 1;

    // Non-blocking reduction (0 branching): any legal 0-card normal mover whose destination does
    // not touch any other remaining mover's origin, destination, or 1-ring cannot block any
    // remaining mover and strictly frees its own origin, so commit it immediately.
    let mut all_orig_bb: Bb = 0;
    let mut all_dst_bb: Bb = 0;
    for (i, &c) in movers.iter().enumerate() {
        if (rem_mask & (1u32 << i)) != 0 {
            all_orig_bb |= bit(c.orig);
            all_dst_bb |= bit(c.dst);
        }
    }
    for (i, &c) in movers.iter().enumerate() {
        if (rem_mask & (1u32 << i)) == 0 || c.cat3_cards != 0 || c.used_retreat {
            continue;
        }
        let other_zone = (all_orig_bb & !bit(c.orig)) | (all_dst_bb & !bit(c.dst));
        if ((bit(c.dst) | dilate(bit(c.dst))) & other_zone) == 0 {
            let mv = MinionsMove::Move {
                from: c.orig,
                to: c.dst,
            };
            if Minions::is_legal(s, &mv) {
                let mut next = s.clone();
                next.apply_in_place(&mv);
                let saved_len = out_acts.len();
                out_acts.push(mv);
                let ok = dfs_post_move_order(
                    &next,
                    movers,
                    rem_mask & !(1u32 << i),
                    rem_repo,
                    budget,
                    failed,
                    out_acts,
                    out_state,
                );
                if ok {
                    return true;
                }
                out_acts.truncate(saved_len);
                failed.insert(key);
                return false;
            }
        }
    }

    let saved_len = out_acts.len();
    for (i, &orig_c) in movers.iter().enumerate() {
        if *budget == 0 {
            break;
        }
        if (rem_mask & (1u32 << i)) == 0 {
            continue;
        }
        let mut next = s.clone();
        let mut c = orig_c;
        if c.cat3_cards > 0 {
            c.cat3_cards = c.cat3_cards.min(rem_repo.saturating_add(u8::from(c.used_retreat)));
        }
        let sub_acts = if c.cat3_cards == 0 && !c.used_retreat {
            let mv = MinionsMove::Move {
                from: c.orig,
                to: c.dst,
            };
            if Minions::is_legal(&next, &mv) {
                next.apply_in_place(&mv);
                Some(vec![mv])
            } else {
                None
            }
        } else {
            try_realize_one_cat3_move(&mut next, c)
        };
        if let Some(acts) = sub_acts {
            let spent_r = count_repo_in_acts(&acts);
            if spent_r <= rem_repo {
                out_acts.extend(acts);
                if dfs_post_move_order(
                    &next,
                    movers,
                    rem_mask & !(1u32 << i),
                    rem_repo - spent_r,
                    budget,
                    failed,
                    out_acts,
                    out_state,
                ) {
                    return true;
                }
                out_acts.truncate(saved_len);
            }
        }
    }
    failed.insert(key);
    false
}

fn try_realize_one_cat3_move(s: &mut MinionsState, c: PostMoveCommit) -> Option<Vec<MinionsMove>> {
    let orig = c.orig;
    let dst = c.dst;
    let Some((0, _)) = s.piece_at(orig) else {
        return None;
    };
    let ps = s.pstate[orig as usize];
    let eff = s.effective_stats_at(orig);
    let can_normal = (ps & (MOVED | ATTACKED | EXHAUSTED)) == 0 && eff.speed > 0;
    // Candidate normal-move landing hexes `mid` (including `orig` = no normal move).
    let mut mids: Vec<u8> = vec![orig];
    if can_normal {
        let enemies = s.side_bb(1);
        let occ = (s.side_bb(0) | enemies) & !bit(orig);
        let pass = !s.blocked_enter_bb_for_stats(&eff) & !enemies;
        let reach = if eff.flying {
            reachable(bit(orig), eff.speed, pass) & !occ
        } else {
            reachable(bit(orig), eff.speed, pass & !occ)
        };
        for m in cells(reach) {
            if m != orig {
                mids.push(m);
            }
        }
        mids.sort_by_key(|&m| dist(m, dst));
    }
    // Always pick the legal `(mid, path)` using the FEWEST Cat-3 cards (minimum `path.len()`),
    // never wasting extra `Reposition` cards around obstacles when a shorter path exists.
    let mut best: Option<(usize, MinionsState, Vec<MinionsMove>)> = None;
    for mid in mids {
        let max_steps = best
            .as_ref()
            .map_or(c.cat3_cards as usize, |(b_len, _, _)| b_len.saturating_sub(1));
        if dist(mid, dst) as usize > max_steps {
            continue;
        }
        let mut trial = s.clone();
        let mut acts = Vec::new();
        if mid != orig {
            let mv = MinionsMove::Move { from: orig, to: mid };
            if !Minions::is_legal(&trial, &mv) {
                continue;
            }
            trial.apply_in_place(&mv);
            acts.push(mv);
        }
        let Some(path) = bfs_empty_path(&trial, mid, mid, dst, max_steps) else {
            continue;
        };
        let mut cur = mid;
        let mut ok = true;
        for (step_i, &nxt) in path.iter().enumerate() {
            let spell = if step_i == 0 && c.used_retreat {
                SpellId::Retreat
            } else {
                SpellId::Reposition
            };
            if !apply_spell2_unchecked_hand(&mut trial, spell, cur, nxt) {
                ok = false;
                break;
            }
            acts.push(MinionsMove::CastSpell2 {
                spell,
                target: cur,
                target2: nxt,
            });
            cur = nxt;
        }
        if ok {
            let plen = path.len();
            best = Some((plen, trial, acts));
            if plen == 0 || (plen == 1 && !can_normal) {
                break;
            }
        }
    }
    if let Some((_, trial, acts)) = best {
        *s = trial;
        Some(acts)
    } else {
        None
    }
}

/// Deterministic replay of `Stage::PostMoves -> Stage::Spawns -> Stage::PostPortal` from
/// `(s_cs, spec)` (`pcb_mode == 2`), emitting 100%-legal `MinionsMove` actions verified
/// against `Minions::is_legal` + `Minions::apply` on the real board.
pub fn realize_post_cat3_from_spec(
    s_cs: &MinionsState,
    _base: &MinionsState,
    spec: &TurnSpec,
) -> Result<(MinionsState, Vec<MinionsMove>)> {
    let mut actions = Vec::new();
    let mut commits = Vec::new();

    // Build `PostMoveCommit`s from `spec.moves` (0-spell non-combat moves & exiles)
    // and `spec.spells.cat3_moves` (Cat-3a `Reposition`/`Retreat` moves).
    let mut cat3_orig_bb: Bb = 0;
    for m in spec.spells.cat3_moves_slice() {
        cat3_orig_bb |= bit(m.src);
    }
    for c in cells(s_cs.side_bb(0)) {
        if has(cat3_orig_bb, c) {
            continue;
        }
        let ps = s_cs.pstate[c as usize];
        if (ps & (MOVED | ATTACKED | EXHAUSTED)) != 0 {
            continue;
        }
        // Check if `c` was a non-combat unit on `base` with a declared move/exile.
        let k = spec.moves[c as usize];
        if k == MOVE_EXILE {
            commits.push(PostMoveCommit {
                orig: c,
                dst: POST_MOVE_EXILE_DST,
                cat3_cards: 0,
                used_retreat: false,
            });
        } else if k != NO_MOVE && k != 0 {
            if let Some(dst) = move_dest_opt(c as usize, k) {
                commits.push(PostMoveCommit {
                    orig: c,
                    dst: dst as u8,
                    cat3_cards: 0,
                    used_retreat: false,
                });
            }
        }
    }
    // Reconstruct exact Cat-3a move budgets from `spec.spells.cat3_moves`.
    let mut rem_retreat = spec.spells.pcb_cards[CAT3_RETREAT];
    let rem_repo = spec.spells.pcb_cards[CAT3_REPO];
    for m in spec.spells.cat3_moves_slice() {
        if m.dst == POST_MOVE_EXILE_DST {
            commits.push(PostMoveCommit {
                orig: m.src,
                dst: POST_MOVE_EXILE_DST,
                cat3_cards: 0,
                used_retreat: false,
            });
            continue;
        }
        let u_att = (s_cs.pstate[m.src as usize] & ATTACKED) != 0;
        let use_ret = u_att && rem_retreat > 0;
        let max_s = rem_repo.saturating_add(u8::from(use_ret));
        commits.push(PostMoveCommit {
            orig: m.src,
            dst: m.dst,
            cat3_cards: max_s,
            used_retreat: use_ret,
        });
        if use_ret {
            rem_retreat = rem_retreat.saturating_sub(1);
        }
    }

    let mut raise_bb: Bb = 0;
    for &c in spec.spells.raise_zombies_slice() {
        if (c as usize) < NUM_CELLS {
            raise_bb |= bit(c);
        }
    }
    let mut spawn_list: Vec<(u8, u8, bool)> = Vec::new();
    for c in 0..NUM_CELLS {
        let code = spec.spawns[c];
        if code != 0 {
            let is_rz = has(raise_bb, c as u8) && code == Unit::ZOMBIE.0;
            spawn_list.push((c as u8, code, is_rz));
        }
    }

    // Try `PostMoves` within `spec.spells.pcb_cards[CAT3_REPO]` budget, then solve `Spawns` with
    // exact remaining Cat-3 cards; if `PostMoves` spent extra `Reposition`s needed by `RepoShift`
    // spawns, retry tighter `PostMoves` repo budgets down to 0.
    let mut pm_budget = spec.spells.pcb_cards[CAT3_REPO];
    let mut solved_post_spawns: Option<(MinionsState, Vec<MinionsMove>)> = None;
    let mut last_err = None;
    loop {
        match realize_post_moves_on_budget(s_cs, &commits, pm_budget) {
            Ok((s_pm, pm_acts)) => {
                let mut pm_repo_spent = 0u8;
                let mut pm_retreat_spent = 0u8;
                for mv in &pm_acts {
                    if let MinionsMove::CastSpell2 { spell, .. } = mv {
                        match spell {
                            SpellId::Reposition => {
                                pm_repo_spent = pm_repo_spent.saturating_add(1)
                            }
                            SpellId::Retreat => {
                                pm_retreat_spent = pm_retreat_spent.saturating_add(1)
                            }
                            _ => {}
                        }
                    }
                }
                if pm_repo_spent <= spec.spells.pcb_cards[CAT3_REPO]
                    && pm_retreat_spent == spec.spells.pcb_cards[CAT3_RETREAT]
                {
                    let mut target_spawn_cards = [0u8; NUM_CAT3];
                    target_spawn_cards[CAT3_REPO] =
                        spec.spells.pcb_cards[CAT3_REPO] - pm_repo_spent;
                    target_spawn_cards[CAT3_SPAWN] = spec.spells.pcb_cards[CAT3_SPAWN];
                    target_spawn_cards[CAT3_LESSER] = spec.spells.pcb_cards[CAT3_LESSER];
                    target_spawn_cards[CAT3_FAR] = spec.spells.pcb_cards[CAT3_FAR];
                    target_spawn_cards[CAT3_RAISE] = spec.spells.pcb_cards[CAT3_RAISE];

                    match realize_spawns_mrv_backtrack(&s_pm, &spawn_list, target_spawn_cards) {
                        Ok((s_sp, spawn_acts)) => {
                            let mut combined = pm_acts;
                            combined.extend(spawn_acts);
                            solved_post_spawns = Some((s_sp, combined));
                            break;
                        }
                        Err(e) => {
                            last_err = Some(e);
                            if pm_repo_spent == 0 {
                                break;
                            }
                            pm_budget = pm_repo_spent - 1;
                        }
                    }
                } else {
                    last_err = Some(anyhow!(
                        "post_cat3: PostMoves Cat-3a mismatch (repo {pm_repo_spent}/{}, retreat {pm_retreat_spent}/{})",
                        spec.spells.pcb_cards[CAT3_REPO],
                        spec.spells.pcb_cards[CAT3_RETREAT],
                    ));
                    break;
                }
            }
            Err(e) => {
                if last_err.is_none() {
                    last_err = Some(e);
                }
                break;
            }
        }
    }
    let Some((mut s, pm_sp_acts)) = solved_post_spawns else {
        return Err(last_err.unwrap_or_else(|| anyhow!("post_cat3: realize failed")));
    };
    actions.extend(pm_sp_acts);

    // Replay `Portal` swaps in declared order.
    for p in spec.spells.portals_slice() {
        let mv = MinionsMove::CastSpell2 {
            spell: SpellId::Portal,
            target: p.src,
            target2: p.dst,
        };
        if !apply_spell2_unchecked_hand(&mut s, SpellId::Portal, p.src, p.dst) {
            bail!("post_cat3: illegal portal swap ({}, {})", p.src, p.dst);
        }
        actions.push(mv);
    }

    Ok((s, actions))
}

/// Complete MRV backtracking solver for `Stage::Spawns` replay from `(post0, spawn_list, target_cards)`.
/// Finds a 100%-legal ordered sequence of `PostSpawnCommit`s placing every spawn in `spawn_list`
/// while spending the EXACT Cat-3 card counts `target_cards`.
fn realize_spawns_mrv_backtrack(
    post0: &MinionsState,
    spawn_list: &[(u8, u8, bool)],
    target_cards: [u8; NUM_CAT3],
) -> Result<(MinionsState, Vec<MinionsMove>)> {
    if spawn_list.is_empty() {
        if target_cards == [0; NUM_CAT3] {
            return Ok((post0.clone(), Vec::new()));
        }
        bail!(
            "post_cat3: empty spawn_list with non-zero target_cards={target_cards:?}"
        );
    }
    if spawn_list.len() > 64 {
        bail!("post_cat3: too many spawns ({})", spawn_list.len());
    }
    let full_mask = if spawn_list.len() == 64 {
        u64::MAX
    } else {
        (1u64 << spawn_list.len()) - 1
    };
    let init_granted = post0
        .spells
        .as_deref()
        .map_or(0, |sp| sp.turn_spawn_grant);
    let mut failed: HashSet<(u64, [u8; NUM_CAT3], Bb)> = HashSet::new();
    let mut commits: Vec<PostSpawnCommit> = Vec::with_capacity(spawn_list.len());
    let mut budget = SPAWN_MRV_DFS_NODE_CAP;

    if !dfs_spawns_mrv(
        post0,
        spawn_list,
        full_mask,
        target_cards,
        init_granted,
        &mut budget,
        &mut failed,
        &mut commits,
    ) {
        bail!(
            "post_cat3: MRV spawn solver found no valid realization for {} spawns with target_cards={target_cards:?}",
            spawn_list.len()
        );
    }

    // Re-emit exact `MinionsMove`s in chronological order from `post0`.
    let mut s = post0.clone();
    let mut actions = Vec::with_capacity(commits.len() * 3);
    for &sc in &commits {
        let before = s.clone();
        if !apply_spawn_commit_on(&mut s, sc) {
            bail!("post_cat3: internal error replaying solved spawn commit {sc:?}");
        }
        append_spawn_commit_actions(&before, sc, &mut actions);
    }
    Ok((s, actions))
}

fn spawn_mode_card_delta(mode: SpawnMode) -> [u8; NUM_CAT3] {
    let mut d = [0u8; NUM_CAT3];
    match mode {
        SpawnMode::Native => {}
        SpawnMode::GrantSpawn(_) => d[CAT3_SPAWN] = 1,
        SpawnMode::GrantLesser(_) => d[CAT3_LESSER] = 1,
        SpawnMode::GrantFar(_) => d[CAT3_FAR] = 1,
        SpawnMode::RaiseZombie(_) => d[CAT3_RAISE] = 1,
        SpawnMode::FarRaiseZombie(_) => {
            d[CAT3_FAR] = 1;
            d[CAT3_RAISE] = 1;
        }
        SpawnMode::RepoShift { via_kind, .. } => {
            d[CAT3_REPO] = 1;
            match via_kind {
                1 => d[CAT3_SPAWN] = 1,
                2 => d[CAT3_LESSER] = 1,
                3 => d[CAT3_FAR] = 1,
                _ => {}
            }
        }
    }
    d
}

fn apply_spawn_commit_on(post: &mut MinionsState, sc: PostSpawnCommit) -> bool {
    if sc.is_raise_zombie {
        return match sc.mode {
            SpawnMode::RaiseZombie(a) => {
                apply_spell2_unchecked_hand(post, SpellId::RaiseZombie, a, sc.at)
            }
            SpawnMode::FarRaiseZombie(a) => {
                apply_spell1_unchecked_hand(post, SpellId::Farspawn, a)
                    && apply_spell2_unchecked_hand(post, SpellId::RaiseZombie, a, sc.at)
            }
            _ => false,
        };
    }
    let Some(unit) = Unit::from_index(sc.unit) else {
        return false;
    };
    let Some(slot) = unit.reinforcement_slot() else {
        return false;
    };
    let need_buy = post.reinforcements[0][slot] == 0;
    match sc.mode {
        SpawnMode::Native => {}
        SpawnMode::GrantSpawn(a) => {
            if !apply_spell1_unchecked_hand(post, SpellId::Spawn, a) {
                return false;
            }
        }
        SpawnMode::GrantLesser(a) => {
            if !apply_spell1_unchecked_hand(post, SpellId::LesserSpawn, a) {
                return false;
            }
        }
        SpawnMode::GrantFar(a) => {
            if !apply_spell1_unchecked_hand(post, SpellId::Farspawn, a) {
                return false;
            }
        }
        SpawnMode::RepoShift {
            via,
            via_anchor,
            via_kind,
        } => {
            let grant_ok = match via_kind {
                0 => true,
                1 => apply_spell1_unchecked_hand(post, SpellId::Spawn, via_anchor),
                2 => apply_spell1_unchecked_hand(post, SpellId::LesserSpawn, via_anchor),
                3 => apply_spell1_unchecked_hand(post, SpellId::Farspawn, via_anchor),
                _ => false,
            };
            if !grant_ok {
                return false;
            }
            if need_buy {
                let bmv = MinionsMove::Buy(unit);
                if !Minions::is_legal(post, &bmv) {
                    return false;
                }
                post.apply_in_place(&bmv);
            }
            let sp_mv = MinionsMove::Spawn { unit, at: via };
            if !Minions::is_legal(post, &sp_mv) {
                return false;
            }
            post.apply_in_place(&sp_mv);
            return apply_spell2_unchecked_hand(post, SpellId::Reposition, via, sc.at);
        }
        SpawnMode::RaiseZombie(_) | SpawnMode::FarRaiseZombie(_) => return false,
    }
    if need_buy {
        let bmv = MinionsMove::Buy(unit);
        if !Minions::is_legal(post, &bmv) {
            return false;
        }
        post.apply_in_place(&bmv);
    }
    let sp_mv = MinionsMove::Spawn { unit, at: sc.at };
    if !Minions::is_legal(post, &sp_mv) {
        return false;
    }
    post.apply_in_place(&sp_mv);
    true
}

/// Enumerate all state-distinct legal [`SpawnMode`]s for `(at, code, is_rz)` on `post` within
/// remaining card budget `rem`. Single-use grants (`LesserSpawn`, `Farspawn`, `RaiseZombie`,
/// `FarRaiseZombie`) and `RepoShift` with `via_kind in {0, 2, 3}` are losslessly deduplicated
/// since all valid anchors/vias yield the identical post-spawn `MinionsState`; `GrantSpawn` and
/// `RepoShift { via_kind: 1 }` enumerate every distinct ready non-Necro anchor because
/// `turn_spawn_grant` persists across subsequent spawns.
fn enumerate_spawn_modes(
    post: &MinionsState,
    at: u8,
    code: u8,
    is_rz: bool,
    rem: &[u8; NUM_CAT3],
    rem_paid_bb: Bb,
) -> Vec<SpawnMode> {
    let mut out = Vec::with_capacity(8);
    if post.spawn_locked || post.cells[at as usize] != 0 {
        return out;
    }
    let grants_ok = post
        .spells
        .as_deref()
        .is_none_or(|sp| (sp.n_spawn_grants as usize) < MAX_SPAWN_GRANTS);
    if is_rz {
        if rem[CAT3_RAISE] == 0 || !post.can_spawn_at(Unit::ZOMBIE, at) {
            return out;
        }
        for n in NEIGHBORS[at as usize] {
            if n == NO_CELL {
                continue;
            }
            if let Some((0, u)) = post.piece_at(n) {
                if !post.stats_for(0, u).necromancer && (post.pstate[n as usize] & EXHAUSTED) == 0 {
                    out.push(SpawnMode::RaiseZombie(n));
                    break;
                }
            }
        }
        if rem[CAT3_FAR] > 0 && grants_ok {
            for a in cells(post.side_bb(0)) {
                if dist(a, at) != 2 || (post.pstate[a as usize] & EXHAUSTED) != 0 {
                    continue;
                }
                if let Some((0, u)) = post.piece_at(a) {
                    if !post.stats_for(0, u).necromancer && post.banner_count_at(a as usize) < 3 {
                        out.push(SpawnMode::FarRaiseZombie(a));
                        break;
                    }
                }
            }
        }
        return out;
    }

    let Some(unit) = Unit::from_index(code) else {
        return out;
    };
    if !post.can_spawn_at(unit, at) {
        return out;
    }
    let Some(slot) = unit.reinforcement_slot() else {
        return out;
    };
    let cost = post.buyable_stats(unit).cost;
    let can_pay =
        post.reinforcements[0][slot] > 0 || (post.can_buy(0, unit) && post.money[0] >= cost);
    if !can_pay {
        return out;
    }
    let native_bb = post.spawn_bb(0);
    if has(native_bb, at) {
        out.push(SpawnMode::Native);
        return out;
    }

    let rem_spawn = rem[CAT3_SPAWN];
    let rem_lesser = rem[CAT3_LESSER];
    let rem_far = rem[CAT3_FAR];
    let rem_repo = rem[CAT3_REPO];

    // 1-card dist-1 modes.
    let mut spawn_anchors: Vec<(u32, u8)> = Vec::new();
    let mut lesser_opt = None;
    let mut far_opt = None;
    for n in NEIGHBORS[at as usize] {
        if n == NO_CELL {
            continue;
        }
        let Some((0, u)) = post.piece_at(n) else {
            continue;
        };
        if (post.pstate[n as usize] & EXHAUSTED) != 0 {
            continue;
        }
        let is_necro = post.stats_for(0, u).necromancer;
        let banners_ok = grants_ok && post.banner_count_at(n as usize) < 3;
        if !is_necro && rem_spawn > 0 {
            let cover = (dilate(bit(n)) & rem_paid_bb).count_ones();
            spawn_anchors.push((cover, n));
        }
        if !is_necro && rem_lesser > 0 && banners_ok && lesser_opt.is_none() {
            lesser_opt = Some(n);
        }
        if rem_far > 0 && banners_ok && far_opt.is_none() {
            far_opt = Some(n);
        }
    }
    // Prefer `GrantSpawn` anchors covering the most remaining spawns first.
    spawn_anchors.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, a) in spawn_anchors {
        out.push(SpawnMode::GrantSpawn(a));
    }
    if let Some(a) = lesser_opt {
        out.push(SpawnMode::GrantLesser(a));
    }
    if let Some(a) = far_opt {
        out.push(SpawnMode::GrantFar(a));
    } else if rem_far > 0 && grants_ok {
        if let Some(a) = find_farspawn_anchor(post, at) {
            out.push(SpawnMode::GrantFar(a));
        }
    }

    // `Reposition`-shifted spawn modes (`Spawn(u, via) -> Reposition(via -> at)`).
    if rem_repo > 0 {
        let eff = post.buyable_stats(unit);
        if !has(post.blocked_enter_bb_for_stats(&eff), at) {
            let mut got_via_native = false;
            let mut got_via_lesser = false;
            let mut got_via_far = false;
            let mut via_spawn_seen: Bb = 0;
            let mut via_spawn_modes: Vec<(u32, SpawnMode)> = Vec::new();
            let mut via_other_modes: Vec<SpawnMode> = Vec::new();

            for via in NEIGHBORS[at as usize] {
                if via == NO_CELL {
                    continue;
                }
                if post.cells[via as usize] != 0 || !post.can_spawn_at(unit, via) {
                    continue;
                }
                if has(native_bb, via) {
                    if !got_via_native {
                        out.push(SpawnMode::RepoShift {
                            via,
                            via_anchor: NO_CELL,
                            via_kind: 0,
                        });
                        got_via_native = true;
                    }
                    continue;
                }
                for n in NEIGHBORS[via as usize] {
                    if n == NO_CELL {
                        continue;
                    }
                    let Some((0, u)) = post.piece_at(n) else {
                        continue;
                    };
                    if (post.pstate[n as usize] & EXHAUSTED) != 0 {
                        continue;
                    }
                    let is_necro = post.stats_for(0, u).necromancer;
                    let banners_ok = grants_ok && post.banner_count_at(n as usize) < 3;
                    if !is_necro && rem_spawn > 0 && !has(via_spawn_seen, n) {
                        via_spawn_seen |= bit(n);
                        let cover = (dilate(bit(n)) & rem_paid_bb).count_ones();
                        via_spawn_modes.push((
                            cover,
                            SpawnMode::RepoShift {
                                via,
                                via_anchor: n,
                                via_kind: 1,
                            },
                        ));
                    }
                    if !is_necro && rem_lesser > 0 && banners_ok && !got_via_lesser {
                        got_via_lesser = true;
                        via_other_modes.push(SpawnMode::RepoShift {
                            via,
                            via_anchor: n,
                            via_kind: 2,
                        });
                    }
                    if rem_far > 0 && banners_ok && !got_via_far {
                        got_via_far = true;
                        via_other_modes.push(SpawnMode::RepoShift {
                            via,
                            via_anchor: n,
                            via_kind: 3,
                        });
                    }
                }
                if rem_far > 0 && !got_via_far && grants_ok {
                    if let Some(a) = find_farspawn_anchor(post, via) {
                        got_via_far = true;
                        via_other_modes.push(SpawnMode::RepoShift {
                            via,
                            via_anchor: a,
                            via_kind: 3,
                        });
                    }
                }
            }
            via_spawn_modes.sort_by(|a, b| b.0.cmp(&a.0));
            for (_, m) in via_spawn_modes {
                out.push(m);
            }
            out.extend(via_other_modes);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn dfs_spawns_mrv(
    post: &MinionsState,
    spawn_list: &[(u8, u8, bool)],
    rem_mask: u64,
    rem_cards: [u8; NUM_CAT3],
    spawn_granted_bb: Bb,
    budget: &mut usize,
    failed: &mut HashSet<(u64, [u8; NUM_CAT3], Bb)>,
    out_commits: &mut Vec<PostSpawnCommit>,
) -> bool {
    if rem_mask == 0 {
        return rem_cards == [0; NUM_CAT3];
    }
    if *budget == 0 {
        return false;
    }
    let key = (rem_mask, rem_cards, spawn_granted_bb);
    if failed.contains(&key) {
        return false;
    }
    *budget -= 1;

    // Fast exact-count feasibility pruning.
    let mut rem_paid = 0u8;
    let mut rem_rz = 0u8;
    let mut rem_all_bb: Bb = 0;
    let mut rem_paid_bb: Bb = 0;
    for (i, &(at, _, is_rz)) in spawn_list.iter().enumerate() {
        if (rem_mask & (1u64 << i)) == 0 {
            continue;
        }
        rem_all_bb |= bit(at);
        if is_rz {
            rem_rz += 1;
        } else {
            rem_paid += 1;
            rem_paid_bb |= bit(at);
        }
    }
    if rem_cards[CAT3_PORTAL] != 0
        || rem_cards[CAT3_RETREAT] != 0
        || rem_cards[CAT3_RAISE] != rem_rz
        || rem_cards[CAT3_REPO] > rem_paid
        || rem_cards[CAT3_SPAWN].saturating_add(rem_cards[CAT3_LESSER]) > rem_paid
        || rem_cards[CAT3_SPAWN]
            .saturating_add(rem_cards[CAT3_LESSER])
            .saturating_add(rem_cards[CAT3_FAR])
            > rem_paid.saturating_add(rem_rz)
    {
        failed.insert(key);
        return false;
    }

    // Enumerate legal candidate modes for every remaining spawn; prune immediately if any has 0 modes.
    let mut active: Vec<(usize, Vec<SpawnMode>)> = Vec::with_capacity((rem_paid + rem_rz) as usize);
    let mut rem_non_native_paid_bb: Bb = 0;
    for (i, &(at, code, is_rz)) in spawn_list.iter().enumerate() {
        if (rem_mask & (1u64 << i)) == 0 {
            continue;
        }
        let modes = enumerate_spawn_modes(post, at, code, is_rz, &rem_cards, rem_paid_bb);
        if modes.is_empty() {
            failed.insert(key);
            return false;
        }
        if !is_rz && !(modes.len() == 1 && modes[0] == SpawnMode::Native) {
            rem_non_native_paid_bb |= bit(at);
        }
        active.push((i, modes));
    }

    // Safe forced-Native reduction (0 branching): any already-Native spawn that cannot serve as a
    // `RepoShift` `via` hex for any remaining non-native paid spawn can always be placed immediately.
    for &(i, ref modes) in &active {
        if modes.len() == 1 && modes[0] == SpawnMode::Native {
            let (at, code, is_rz) = spawn_list[i];
            if rem_cards[CAT3_REPO] == 0 || (dilate(bit(at)) & rem_non_native_paid_bb) == 0 {
                let sc = PostSpawnCommit {
                    at,
                    unit: code,
                    is_raise_zombie: is_rz,
                    mode: SpawnMode::Native,
                };
                let mut next_post = post.clone();
                if apply_spawn_commit_on(&mut next_post, sc) {
                    out_commits.push(sc);
                    if dfs_spawns_mrv(
                        &next_post,
                        spawn_list,
                        rem_mask & !(1u64 << i),
                        rem_cards,
                        spawn_granted_bb,
                        budget,
                        failed,
                        out_commits,
                    ) {
                        return true;
                    }
                    out_commits.pop();
                }
                failed.insert(key);
                return false;
            }
        }
    }

    // When neither `Reposition` nor `Spawn` cards remain, all remaining spawns are provably
    // order-independent: pure MRV (branch ONLY on the single minimum-domain spawn) is 100% complete!
    let order_independent = rem_cards[CAT3_REPO] == 0 && rem_cards[CAT3_SPAWN] == 0;
    if order_independent {
        active.sort_by_key(|&(i, ref modes)| (modes.len(), spawn_list[i].0));
        let (i, ref modes) = active[0];
        let (at, code, is_rz) = spawn_list[i];
        for &mode in modes {
            let delta = spawn_mode_card_delta(mode);
            let mut next_cards = rem_cards;
            let mut ok_cards = true;
            for ci in 0..NUM_CAT3 {
                if delta[ci] > next_cards[ci] {
                    ok_cards = false;
                    break;
                }
                next_cards[ci] -= delta[ci];
            }
            if !ok_cards {
                continue;
            }
            let sc = PostSpawnCommit {
                at,
                unit: code,
                is_raise_zombie: is_rz,
                mode,
            };
            let mut next_post = post.clone();
            if !apply_spawn_commit_on(&mut next_post, sc) {
                continue;
            }
            out_commits.push(sc);
            if dfs_spawns_mrv(
                &next_post,
                spawn_list,
                rem_mask & !(1u64 << i),
                next_cards,
                spawn_granted_bb,
                budget,
                failed,
                out_commits,
            ) {
                return true;
            }
            out_commits.pop();
        }
        failed.insert(key);
        return false;
    }

    // Order-sensitive regime (`rem[CAT3_REPO] > 0 || rem[CAT3_SPAWN] > 0`):
    // Try remaining spawns in MRV order (prioritizing spawns with a `RepoShift` through an
    // unplaced spawn hex so they run before that hex gets occupied).
    active.sort_by_key(|&(i, ref modes)| {
        let uses_rem_via = modes.iter().any(|m| {
            matches!(m, SpawnMode::RepoShift { via, .. } if has(rem_all_bb, *via))
        });
        let prio = if uses_rem_via { 0u8 } else { 1u8 };
        (prio, modes.len(), spawn_list[i].0)
    });
    for &(i, ref modes) in &active {
        let (at, code, is_rz) = spawn_list[i];
        for &mode in modes {
            let delta = spawn_mode_card_delta(mode);
            let mut next_cards = rem_cards;
            let mut ok_cards = true;
            for ci in 0..NUM_CAT3 {
                if delta[ci] > next_cards[ci] {
                    ok_cards = false;
                    break;
                }
                next_cards[ci] -= delta[ci];
            }
            if !ok_cards {
                continue;
            }
            let sc = PostSpawnCommit {
                at,
                unit: code,
                is_raise_zombie: is_rz,
                mode,
            };
            let mut next_post = post.clone();
            if !apply_spawn_commit_on(&mut next_post, sc) {
                continue;
            }
            let next_granted = match mode {
                SpawnMode::GrantSpawn(a) => spawn_granted_bb | bit(a),
                SpawnMode::RepoShift {
                    via_anchor,
                    via_kind: 1,
                    ..
                } => spawn_granted_bb | bit(via_anchor),
                _ => spawn_granted_bb,
            };
            out_commits.push(sc);
            if dfs_spawns_mrv(
                &next_post,
                spawn_list,
                rem_mask & !(1u64 << i),
                next_cards,
                next_granted,
                budget,
                failed,
                out_commits,
            ) {
                return true;
            }
            out_commits.pop();
        }
    }

    failed.insert(key);
    false
}

fn append_spawn_commit_actions(
    before: &MinionsState,
    sc: PostSpawnCommit,
    actions: &mut Vec<MinionsMove>,
) {
    if sc.is_raise_zombie {
        match sc.mode {
            SpawnMode::RaiseZombie(a) => actions.push(MinionsMove::CastSpell2 {
                spell: SpellId::RaiseZombie,
                target: a,
                target2: sc.at,
            }),
            SpawnMode::FarRaiseZombie(a) => {
                actions.push(MinionsMove::CastSpell {
                    spell: SpellId::Farspawn,
                    target: a,
                });
                actions.push(MinionsMove::CastSpell2 {
                    spell: SpellId::RaiseZombie,
                    target: a,
                    target2: sc.at,
                });
            }
            _ => {}
        }
        return;
    }
    let Some(unit) = Unit::from_index(sc.unit) else {
        return;
    };
    let slot = unit.reinforcement_slot().expect("buyable");
    let need_buy = before.reinforcements[0][slot] == 0;
    match sc.mode {
        SpawnMode::Native => {}
        SpawnMode::GrantSpawn(a) => actions.push(MinionsMove::CastSpell {
            spell: SpellId::Spawn,
            target: a,
        }),
        SpawnMode::GrantLesser(a) => actions.push(MinionsMove::CastSpell {
            spell: SpellId::LesserSpawn,
            target: a,
        }),
        SpawnMode::GrantFar(a) => actions.push(MinionsMove::CastSpell {
            spell: SpellId::Farspawn,
            target: a,
        }),
        SpawnMode::RepoShift {
            via,
            via_anchor,
            via_kind,
        } => {
            match via_kind {
                1 => actions.push(MinionsMove::CastSpell {
                    spell: SpellId::Spawn,
                    target: via_anchor,
                }),
                2 => actions.push(MinionsMove::CastSpell {
                    spell: SpellId::LesserSpawn,
                    target: via_anchor,
                }),
                3 => actions.push(MinionsMove::CastSpell {
                    spell: SpellId::Farspawn,
                    target: via_anchor,
                }),
                _ => {}
            }
            if need_buy {
                actions.push(MinionsMove::Buy(unit));
            }
            actions.push(MinionsMove::Spawn { unit, at: via });
            actions.push(MinionsMove::CastSpell2 {
                spell: SpellId::Reposition,
                target: via,
                target2: sc.at,
            });
            return;
        }
        SpawnMode::RaiseZombie(_) | SpawnMode::FarRaiseZombie(_) => return,
    }
    if need_buy {
        actions.push(MinionsMove::Buy(unit));
    }
    actions.push(MinionsMove::Spawn { unit, at: sc.at });
}

/// Helper: classify the NN slot for a `Stage::PostMoves` option (`orig -> dst`):
/// - [`POST_MOVE_EXILE_DST`] (`254`) -> `EXILE_SLOT_ARB` (66)
/// - `cat3_cards == 0` -> `MOVE_OFF + offset_index(orig, dst)` (`3..39`, 100% `gen760` compatible!)
/// - `cat3_cards == 1` -> `POST_MOVE_REPO1_SLOT` (`104`)
/// - `cat3_cards >= 2` -> `POST_MOVE_REPO2_SLOT` (`105`)
#[inline]
pub fn post_move_nn_slot(orig: u8, opt: PostMoveOption) -> u8 {
    if opt.dst == POST_MOVE_EXILE_DST {
        return 66;
    }
    if opt.cat3_cards == 0 {
        if let Some(k) = offset_index(orig, opt.dst) {
            return 3 + k;
        }
    }
    if opt.cat3_cards == 1 {
        104
    } else {
        105
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Instant;

    use anyhow::Result;
    use playground_core::Game;

    use super::{
        realize_post_cat3_from_spec, realize_post_moves_on, realize_spawns_mrv_backtrack,
        PostCat3State, PostMoveCommit, PORTAL_DONE_CHOICE, POST_MOVE_EXILE_DST,
        SPAWN_RAISE_ZOMBIE_CHOICE,
    };
    use crate::bitboard::{bit, has};
    use crate::game::{
        encode_cell, Minions, MinionsMove, MinionsState, ATTACKED, PHASE_ATTACK, PHASE_SPAWN,
    };
    use crate::lattice::{
        Cursor, ExpandOut, ExpandReq, Kind, Lattice, LatticeEval, ValueOut, MAX_VARS,
    };
    use crate::map::{dist, idx, NEIGHBORS, NO_CELL, NUM_CELLS};
    use crate::pcb::{
        CAT3_FAR, CAT3_LESSER, CAT3_PORTAL, CAT3_RAISE, CAT3_REPO, CAT3_RETREAT, CAT3_SPAWN,
        NUM_CAT3,
    };
    use crate::spells::{splitmix64_next, OfferPool, SpellId, OFFER_MASK_NONE};
    use crate::steps::{turn_actions, Stage, StepState};
    use crate::turn::{attack_part_combat_only, realize, realize_pcb_turn, TARGET_KILL};
    use crate::units::Unit;

    fn clean_wave6_board(seed: u64) -> MinionsState {
        let mut s = MinionsState::with_bid(0).with_spells_wave6(seed);
        s.turn = 4;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.money = [12, 12];
        s.cells.fill(0);
        s.pstate.fill(0);
        s.cells[idx(8, 2) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(1, 7) as usize] = encode_cell(1, Unit::NECROMANCER);
        if let Some(sp) = s.spells.as_deref_mut() {
            sp.mana = 6;
            let c = sp.cold_mut();
            c.hands[0] = [0; 46];
            c.offered = None;
        }
        s
    }

    #[test]
    fn multi_reposition_reaches_dist5_across_board_and_replays_legally() {
        let mut s = clean_wave6_board(0xC301);
        let orig = idx(7, 2);
        s.cells[orig as usize] = encode_cell(0, Unit::ZOMBIE); // speed 1
        s.spells.as_deref_mut().unwrap().cold_mut().hands[0][SpellId::Reposition.index()] = 4;

        let (mut p3, movers) = PostCat3State::new(Arc::new(s.clone()), 10, OFFER_MASK_NONE);
        assert!(movers.contains(&orig));
        let opts = p3.move_options_for(orig, p3.mover_origs_bb, OFFER_MASK_NONE);
        // Zombie (speed 1) + 4 Repositions must reach distance 5!
        let far_opt = opts
            .iter()
            .copied()
            .find(|o| o.dst != POST_MOVE_EXILE_DST && dist(orig, o.dst) == 5)
            .expect("must reach dist 5 with speed 1 + 4 Repositions");
        assert_eq!(far_opt.cat3_cards, 4);
        assert!(!far_opt.used_retreat);

        let mut oa = OFFER_MASK_NONE;
        assert!(p3.apply_move_choice(orig, far_opt, &mut oa));
        assert_eq!(p3.spent_cards[CAT3_REPO], 4);
        let post = p3.finish_post_moves().expect("finish_post_moves");
        assert_eq!(post.piece_at(far_opt.dst), Some((0, Unit::ZOMBIE)));
        assert_eq!(post.piece_at(orig), None);

        // Replay emitted actions on original state and verify exact parity.
        let mut replay = s.clone();
        for mv in &p3.post_move_actions {
            assert!(Minions::is_legal(&replay, mv), "illegal move {mv:?}");
            replay.apply_in_place(mv);
        }
        assert_eq!(replay.cells, post.cells);
    }

    #[test]
    fn retreat_farspawn_raise_zombie_and_fresh_spawn_portal_all_replay_legally() {
        let mut s = clean_wave6_board(0xC302);
        let skel = idx(5, 5);
        s.cells[skel as usize] = encode_cell(0, Unit::SKELETON);
        s.pstate[skel as usize] = ATTACKED; // already attacked in combat!
        let ready_z = idx(6, 3);
        s.cells[ready_z as usize] = encode_cell(0, Unit::ZOMBIE); // ready non-necro anchor
        {
            let h = &mut s.spells.as_deref_mut().unwrap().cold_mut().hands[0];
            h[SpellId::Retreat.index()] = 1;
            h[SpellId::Farspawn.index()] = 1;
            h[SpellId::RaiseZombie.index()] = 1;
            h[SpellId::Portal.index()] = 1;
        }

        let (mut p3, movers) = PostCat3State::new(Arc::new(s.clone()), 10, OFFER_MASK_NONE);
        assert!(movers.contains(&skel));
        let skel_opts = p3.move_options_for(skel, p3.mover_origs_bb, OFFER_MASK_NONE);
        let ret_opt = skel_opts
            .iter()
            .copied()
            .find(|o| o.used_retreat && dist(skel, o.dst) == 1)
            .expect("attacked skeleton must have 1-step Retreat option");
        let mut oa = OFFER_MASK_NONE;
        assert!(p3.apply_move_choice(skel, ret_opt, &mut oa));
        assert_eq!(p3.spent_cards[CAT3_RETREAT], 1);

        let mut post = p3.finish_post_moves().expect("finish_post_moves");
        assert_eq!(post.piece_at(ret_opt.dst), Some((0, Unit::SKELETON)));

        // Candidate spawns must include dist-2 Farspawn hex from ready_z AND RaiseZombie dist-1 hex!
        let cand = p3.candidate_spawn_bb(&post, oa);
        let far_hex = idx(4, 3); // dist 2 from ready_z (6,3), not adjacent to Necro (8,2)
        assert!(has(cand, far_hex), "Farspawn dist-2 hex must be in candidate_spawn_bb");
        let sp_opts = p3.spawn_options_at(&post, far_hex, oa);
        assert!(sp_opts.contains(&Unit::SKELETON.0));
        assert!(p3.apply_spawn_choice(&mut post, far_hex, Unit::SKELETON.0, &mut oa));
        assert_eq!(p3.spent_cards[CAT3_FAR], 1);
        assert_eq!(post.piece_at(far_hex), Some((0, Unit::SKELETON)));

        // Free RaiseZombie at dist-1 from ready_z!
        let rz_hex = idx(6, 4);
        let rz_opts = p3.spawn_options_at(&post, rz_hex, oa);
        assert!(rz_opts.contains(&SPAWN_RAISE_ZOMBIE_CHOICE));
        let money_before = post.money[0];
        assert!(p3.apply_spawn_choice(&mut post, rz_hex, SPAWN_RAISE_ZOMBIE_CHOICE, &mut oa));
        assert_eq!(post.money[0], money_before, "RaiseZombie must cost $0");
        assert_eq!(p3.spent_cards[CAT3_RAISE], 1);
        assert_eq!(post.piece_at(rz_hex), Some((0, Unit::ZOMBIE)));

        // PostPortal: swap freshly spawned Skeleton at far_hex with ready_z!
        assert!(p3.has_portal_options(&post, oa));
        let port_opts = p3.portal_options(&post, oa);
        assert!(
            port_opts.windows(2).all(|w| w[0] < w[1]),
            "portal_options must be strictly sorted by (choice, cell) for lattice binary_search"
        );
        assert_eq!(port_opts.last().copied(), Some((PORTAL_DONE_CHOICE, 0)));
        let (a, b) = if far_hex < ready_z {
            (far_hex, ready_z)
        } else {
            (ready_z, far_hex)
        };
        assert!(port_opts.contains(&(b, a)));
        assert!(p3.apply_portal_swap(&mut post, a, b, &mut oa));
        assert_eq!(p3.spent_cards[CAT3_PORTAL], 1);
        assert_eq!(post.piece_at(ready_z), Some((0, Unit::SKELETON)));
        assert_eq!(post.piece_at(far_hex), Some((0, Unit::ZOMBIE)));
    }

    struct HashEval(u64);

    impl LatticeEval for HashEval {
        fn both(
            &self,
            expands: &[ExpandReq<'_>],
            values: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let ex = expands
                .iter()
                .map(|r| {
                    let mut logits = Vec::with_capacity(r.slots.len());
                    let mut vals = Vec::with_capacity(r.slots.len());
                    for (i, &(c, s)) in r.slots.iter().enumerate() {
                        let mut x = self.0
                            ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                            ^ ((u64::from(c) << 8) | u64::from(s));
                        let h = splitmix64_next(&mut x);
                        logits.push(((h & 0xFF) as f32 / 128.0) - 1.0);
                        vals.push(0.5);
                    }
                    ExpandOut {
                        logits,
                        values: vals,
                        value: 0.5,
                        energy: f32::NAN,
                        trunk: None,
                    }
                })
                .collect();
            let vs = values
                .iter()
                .map(|_| ValueOut { v: 0.5, trunk: None })
                .collect();
            Ok((ex, vs))
        }
    }

    #[test]
    fn mrv_spawn_solver_orders_reposhift_before_via_spawn_and_matches_exact_cards() {
        let mut s = clean_wave6_board(0xC305);
        s.phase = PHASE_SPAWN;
        s.money = [12, 12];
        // Ready non-Necro anchor near top edge `(3, 8) = 83` (tests edge-cell `NEIGHBORS` with `NO_CELL` gaps!).
        let anchor = idx(3, 8);
        s.cells[anchor as usize] = encode_cell(0, Unit::GHOST);
        {
            let h = &mut s.spells.as_deref_mut().unwrap().cold_mut().hands[0];
            h[SpellId::Spawn.index()] = 1;
            h[SpellId::LesserSpawn.index()] = 1;
            h[SpellId::Reposition.index()] = 1;
        }
        // Spawn at:
        // - `93 = (3, 9)` (top-edge hex adjacent to `83`, needs `LesserSpawn` BEFORE `Spawn`)
        // - `84 = (4, 8)` (adjacent to `83`, ALSO serves as `RepoShift` `via` for `85 = (5, 8)`!)
        // - `85 = (5, 8)` (dist 2 from `83`, must `RepoShift` through `84` BEFORE `84` is occupied!)
        let c_edge = idx(3, 9);
        let c_via = idx(4, 8);
        let c_far = idx(5, 8);
        let spawn_list = vec![
            (c_edge, Unit::ZOMBIE.0, false),
            (c_via, Unit::SKELETON.0, false),
            (c_far, Unit::ZOMBIE.0, false),
        ];
        let mut target = [0u8; NUM_CAT3];
        target[CAT3_REPO] = 1;
        target[CAT3_SPAWN] = 1;
        target[CAT3_LESSER] = 1;

        let (end_st, acts) =
            realize_spawns_mrv_backtrack(&s, &spawn_list, target).expect("MRV solver must succeed");
        let mut replay = s.clone();
        for mv in &acts {
            assert!(Minions::is_legal(&replay, mv), "illegal move {mv:?}");
            replay.apply_in_place(mv);
        }
        assert_eq!(replay.piece_at(c_edge), Some((0, Unit::ZOMBIE)));
        assert_eq!(replay.piece_at(c_via), Some((0, Unit::SKELETON)));
        assert_eq!(replay.piece_at(c_far), Some((0, Unit::ZOMBIE)));
        assert_eq!(replay.cells, end_st.cells);
        let sp = replay.spells.as_deref().unwrap();
        assert_eq!(sp.cold.hands[0][SpellId::Spawn.index()], 0);
        assert_eq!(sp.cold.hands[0][SpellId::LesserSpawn.index()], 0);
        assert_eq!(sp.cold.hands[0][SpellId::Reposition.index()], 0);
    }

    #[test]
    fn post_moves_backtrack_orders_blocking_normal_moves() {
        let mut s = clean_wave6_board(0xC306);
        // Corridor surrounded by water so `mid = (4, 5)` is the ONLY passage from `a = (3, 5)` to `a_dst = (5, 5)`.
        let a = idx(3, 5);
        let mid = idx(4, 5);
        let a_dst = idx(5, 5);
        let b = idx(4, 6);
        s.cells[a as usize] = encode_cell(0, Unit::WARG); // speed 2, non-flying
        s.cells[b as usize] = encode_cell(0, Unit::ZOMBIE); // speed 1
        // Surround `a` and `a_dst` with water except `mid` and `b`.
        for c in 0..NUM_CELLS as u8 {
            if c != a
                && c != mid
                && c != a_dst
                && c != b
                && s.cells[c as usize] == 0
                && (dist(c, a) <= 2 || dist(c, mid) <= 1)
            {
                s.water |= bit(c);
            }
        }
        // Put `b -> mid` FIRST in `commits` so greedy pass blocks `a -> a_dst`; backtracking must reverse order!
        let commits = vec![
            PostMoveCommit {
                orig: b,
                dst: mid,
                cat3_cards: 0,
                used_retreat: false,
            },
            PostMoveCommit {
                orig: a,
                dst: a_dst,
                cat3_cards: 0,
                used_retreat: false,
            },
        ];
        let (post, acts) = realize_post_moves_on(&s, &commits).expect("backtracking must order a before b");
        let mut replay = s.clone();
        for mv in &acts {
            assert!(Minions::is_legal(&replay, mv), "illegal move {mv:?}");
            replay.apply_in_place(mv);
        }
        assert_eq!(post.piece_at(a_dst), Some((0, Unit::WARG)));
        assert_eq!(post.piece_at(mid), Some((0, Unit::ZOMBIE)));
        assert_eq!(replay.cells, post.cells);
    }

    #[test]
    fn differential_wave6_lattice_post_cat3_soundness_500_boards() {
        let cat3_spells = [
            SpellId::Reposition,
            SpellId::Portal,
            SpellId::Retreat,
            SpellId::Spawn,
            SpellId::LesserSpawn,
            SpellId::Farspawn,
            SpellId::RaiseZombie,
        ];
        let combat_spells = [
            SpellId::Cleave,
            SpellId::Stumble,
            SpellId::Fester,
            SpellId::Shield,
            SpellId::Weaken,
            SpellId::Undying,
            SpellId::FreezeRay,
        ];
        let unit_pool = [
            Unit::ZOMBIE,
            Unit::SKELETON,
            Unit::SERPENT,
            Unit::WARG,
            Unit::GHOST,
        ];
        let mut saw_post_moves = 0usize;
        let mut saw_spawns = 0usize;
        let mut saw_post_portal = 0usize;
        let mut saw_cat3_move = 0usize;
        let mut saw_dist4_cat3_move = 0usize;
        let mut saw_retreat = 0usize;
        let mut saw_spawn_spell = 0usize;
        let mut saw_lesser_spawn = 0usize;
        let mut saw_farspawn = 0usize;
        let mut saw_raise_zombie = 0usize;
        let mut saw_repo_shift = 0usize;
        let mut saw_portal_used = 0usize;
        let mut saw_mana_well = 0usize;
        let mut saw_offer_used = 0usize;
        let mut saw_water_board = 0usize;
        let mut saw_combat_kill = 0usize;
        let mut total_sinks = 0usize;

        for bi in 0u64..500 {
            let mut rng = 0x51A7_C300_0000_0000u64 ^ (bi.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut s = clean_wave6_board(0xC3000 + bi);
            s.money = [((splitmix64_next(&mut rng) % 10) + 5) as u16, 10];

            // Water tiles on 40% of boards (never on Necros).
            if bi % 5 < 2 {
                let n_water = ((splitmix64_next(&mut rng) % 9) + 6) as usize;
                for _ in 0..n_water {
                    let c = (splitmix64_next(&mut rng) % NUM_CELLS as u64) as u8;
                    if s.cells[c as usize] == 0 {
                        s.water |= bit(c);
                    }
                }
            }

            // Combat + post-combat priming on 50% of boards (places a friendly attacker next to an enemy).
            if bi % 2 == 0 {
                let anchor = idx(
                    ((splitmix64_next(&mut rng) % 6) + 2) as u8,
                    ((splitmix64_next(&mut rng) % 6) + 2) as u8,
                );
                if s.cells[anchor as usize] == 0 && !has(s.water, anchor) {
                    let f_unit = if bi % 4 == 0 { Unit::WARG } else { Unit::SKELETON };
                    s.cells[anchor as usize] = encode_cell(0, f_unit);
                    for nb in NEIGHBORS[anchor as usize] {
                        if nb != NO_CELL && s.cells[nb as usize] == 0 && !has(s.water, nb) {
                            let e_unit = if bi % 6 == 0 { Unit::SKELETON } else { Unit::ZOMBIE };
                            s.cells[nb as usize] = encode_cell(1, e_unit);
                            break;
                        }
                    }
                }
            }

            let n_friends = ((splitmix64_next(&mut rng) % 3) + 1) as usize;
            let n_enemies = (splitmix64_next(&mut rng) % 3) as usize;
            for _ in 0..n_friends {
                let c = (splitmix64_next(&mut rng) % NUM_CELLS as u64) as u8;
                if s.cells[c as usize] == 0 {
                    let u = unit_pool[(splitmix64_next(&mut rng) as usize) % unit_pool.len()];
                    if !has(s.water, c) || s.stats_for(0, u).flying {
                        s.cells[c as usize] = encode_cell(0, u);
                    }
                }
            }
            for _ in 0..n_enemies {
                let c = (splitmix64_next(&mut rng) % NUM_CELLS as u64) as u8;
                if s.cells[c as usize] == 0 {
                    let u = unit_pool[(splitmix64_next(&mut rng) as usize) % unit_pool.len()];
                    if !has(s.water, c) || s.stats_for(1, u).flying {
                        s.cells[c as usize] = encode_cell(1, u);
                    }
                }
            }
            {
                let sp = s.spells.as_deref_mut().unwrap();
                sp.mana = if bi % 9 == 0 {
                    0
                } else {
                    ((splitmix64_next(&mut rng) % 4) + 2) as i8
                };
                let cold = sp.cold_mut();
                let add_card = |hands: &mut [u8; 46], cid: SpellId, n: u8| {
                    let cur = hands[cid.index()];
                    hands[cid.index()] = cur.saturating_add(n).min(cid.deck_copies());
                };
                match bi % 7 {
                    0 => {
                        // Stress multi-Reposition dist>=4 + RepoShift.
                        add_card(&mut cold.hands[0], SpellId::Reposition, 4);
                        add_card(&mut cold.hands[0], SpellId::Spawn, 1);
                    }
                    1 => {
                        // Stress Retreat + Reposition + combat.
                        add_card(&mut cold.hands[0], SpellId::Retreat, 2);
                        add_card(&mut cold.hands[0], SpellId::Reposition, 2);
                        add_card(&mut cold.hands[0], SpellId::LesserSpawn, 1);
                    }
                    2 => {
                        // Stress Spawn + LesserSpawn + RepoShift exact ordering.
                        add_card(&mut cold.hands[0], SpellId::Spawn, 1);
                        add_card(&mut cold.hands[0], SpellId::LesserSpawn, 2);
                        add_card(&mut cold.hands[0], SpellId::Reposition, 2);
                    }
                    3 => {
                        // Stress Farspawn + RaiseZombie + Portal.
                        add_card(&mut cold.hands[0], SpellId::Farspawn, 2);
                        add_card(&mut cold.hands[0], SpellId::RaiseZombie, 2);
                        add_card(&mut cold.hands[0], SpellId::Portal, 2);
                    }
                    _ => {
                        for _ in 0..5 {
                            let cid = cat3_spells
                                [(splitmix64_next(&mut rng) as usize) % cat3_spells.len()];
                            add_card(&mut cold.hands[0], cid, 1);
                        }
                    }
                }
                if bi % 8 == 0 {
                    let cs = combat_spells
                        [(splitmix64_next(&mut rng) as usize) % combat_spells.len()];
                    add_card(&mut cold.hands[0], cs, 1);
                }
                if bi % 3 == 0 {
                    add_card(&mut cold.hands[0], SpellId::ManaWell, 1);
                }
                if bi % 9 == 0 {
                    // Force `mana_no_well < 0` with a 1-mana duration spell so `CardSettlement` S1
                    // genuinely exercises `ManaWell` (`use_mana_well == 1`) alongside Cat-3 spells!
                    add_card(&mut cold.hands[0], SpellId::ManaWell, 1);
                    add_card(&mut cold.hands[0], SpellId::Undying, 2);
                }
                if bi % 2 == 0 {
                    let o0 =
                        cat3_spells[(splitmix64_next(&mut rng) as usize) % cat3_spells.len()];
                    let o1 =
                        cat3_spells[(splitmix64_next(&mut rng) as usize) % cat3_spells.len()];
                    cold.offered = Some(OfferPool::from_pair(o0, o1));
                }
            }

            let start = StepState::begin(&s, 0x1000 + bi);
            let mut lat = Lattice::new(start.clone()).expect("lattice");
            if lat.terminal.is_some() {
                continue;
            }
            let eval = HashEval(0xBEEF ^ bi);
            let mut board_sinks = 0usize;
            for _ in 0..16 {
                let Ok((sink, _, _)) = lat.descend(&eval, Cursor::at(0, 0.0), 1.5) else {
                    break;
                };
                if lat.nodes[sink as usize].kind != Kind::Sink {
                    continue;
                }
                lat.ensure_state(sink);
                let st_sink = lat.nodes[sink as usize].state();
                if st_sink.is_terminal() && st_sink.base.winner != 0 {
                    continue;
                }
                let spec = *st_sink.done();
                assert_eq!(
                    spec.spells.pcb_mode, 2,
                    "board {bi}: Wave-6 post_cat3 sink must have pcb_mode == 2"
                );
                if spec.spells.n_cat3_moves > 0 {
                    saw_cat3_move += 1;
                    if spec
                        .spells
                        .cat3_moves_slice()
                        .iter()
                        .any(|m| m.dst != POST_MOVE_EXILE_DST && dist(m.src, m.dst) >= 4)
                    {
                        saw_dist4_cat3_move += 1;
                    }
                }
                if spec.spells.pcb_cards[CAT3_RETREAT] > 0 {
                    saw_retreat += 1;
                }
                if spec.spells.pcb_cards[CAT3_SPAWN] > 0 {
                    saw_spawn_spell += 1;
                }
                if spec.spells.pcb_cards[CAT3_LESSER] > 0 {
                    saw_lesser_spawn += 1;
                }
                if spec.spells.pcb_cards[CAT3_FAR] > 0 {
                    saw_farspawn += 1;
                }
                if spec.spells.n_raise_zombies > 0 {
                    saw_raise_zombie += 1;
                }
                if spec.spells.n_portals > 0 {
                    saw_portal_used += 1;
                }
                if spec.spells.use_mana_well != 0 {
                    saw_mana_well += 1;
                }
                if spec.spells.pick_offer != 0 {
                    saw_offer_used += 1;
                }
                if s.water != 0 {
                    saw_water_board += 1;
                }
                if spec.targets.contains(&TARGET_KILL) {
                    saw_combat_kill += 1;
                }
                let pcb_res = realize_pcb_turn(&s, &spec);
                if let Err(err) = pcb_res {
                    let diag = match attack_part_combat_only(&s, &spec) {
                        Ok((s_cs, _)) => format!(
                            "direct={:?}",
                            realize_post_cat3_from_spec(&s_cs, &s, &spec).err()
                        ),
                        Err(ce) => format!("combat_err={ce}"),
                    };
                    panic!(
                        "board {bi}: realize_pcb_turn FAILED: {err:?} ({diag})\n\
                         spec_pcb_cards={:?} pick_offer={} cat3_moves={:?} portals={:?} rz={:?} spec_spawns={:?}",
                        spec.spells.pcb_cards,
                        spec.spells.pick_offer,
                        spec.spells.cat3_moves_slice(),
                        spec.spells.portals_slice(),
                        spec.spells.raise_zombies_slice(),
                        spec.spawns
                            .iter()
                            .enumerate()
                            .filter(|&(_, &u)| u != 0)
                            .collect::<Vec<_>>(),
                    );
                }
                let realized = realize(&s, &spec);
                let actions = &realized.actions;
                if actions.windows(2).any(|w| {
                    matches!(
                        w,
                        [
                            MinionsMove::Spawn { at: via, .. },
                            MinionsMove::CastSpell2 {
                                spell: SpellId::Reposition,
                                target: src,
                                ..
                            }
                        ] if via == src
                    )
                }) {
                    saw_repo_shift += 1;
                }
                let mut replay = s.clone();
                for mv in actions {
                    assert!(
                        Minions::is_legal(&replay, mv),
                        "board {bi}: illegal realized move {mv:?}\nactions={actions:?}"
                    );
                    replay.apply_in_place(mv);
                }
                let rc = replay.canonical();
                if rc.pos_key() != st_sink.base.pos_key() {
                    let diffs: Vec<(usize, u8, u8)> = (0..NUM_CELLS)
                        .filter(|&i| rc.cells[i] != st_sink.base.cells[i])
                        .map(|i| (i, rc.cells[i], st_sink.base.cells[i]))
                        .collect();
                    panic!(
                        "board {bi}: realize() pos_key mismatch vs StepState sink!\n\
                         actions={actions:?}\n\
                         diffs={diffs:?} money={:?}/{:?} side={}/{} spells_eq={}\n\
                         spec_portals={:?} spec_cat3_moves={:?} spec_spawns={:?}",
                        rc.money,
                        st_sink.base.money,
                        rc.side,
                        st_sink.base.side,
                        rc.spells == st_sink.base.spells,
                        spec.spells.portals_slice(),
                        spec.spells.cat3_moves_slice(),
                        spec.spawns
                            .iter()
                            .enumerate()
                            .filter(|&(_, &u)| u != 0)
                            .collect::<Vec<_>>(),
                    );
                }
                // Also verify side-1 rotated `turn_actions` replay on 10% of boards!
                if bi % 10 == 9 && board_sinks == 0 {
                    let s_rot = s.rotated();
                    let rot_acts = turn_actions(&s_rot, &spec)
                        .unwrap_or_else(|e| panic!("board {bi}: side-1 turn_actions failed: {e}"));
                    let mut r1 = s_rot.clone();
                    for mv in &rot_acts {
                        assert!(
                            Minions::is_legal(&r1, mv),
                            "board {bi}: illegal side-1 move {mv:?}"
                        );
                        r1.apply_in_place(mv);
                    }
                    let r1c = r1.canonical();
                    assert_eq!(
                        r1c.cells, st_sink.base.cells,
                        "board {bi}: side-1 rotated cells mismatch"
                    );
                    assert_eq!(
                        r1c.money, st_sink.base.money,
                        "board {bi}: side-1 rotated money mismatch"
                    );
                    if spec.spells.settle_random == 0 {
                        assert_eq!(
                            r1c.pos_key(),
                            st_sink.base.pos_key(),
                            "board {bi}: side-1 rotated pos_key mismatch"
                        );
                    }
                }
                board_sinks += 1;
                total_sinks += 1;
            }
            for nd in &lat.nodes {
                match nd.stage {
                    Stage::PostMoves => saw_post_moves += 1,
                    Stage::Spawns => saw_spawns += 1,
                    Stage::PostPortal => saw_post_portal += 1,
                    _ => {}
                }
            }
            assert!(
                board_sinks > 0 || lat.nodes[0].terminal || lat.nodes[0].kind == Kind::Dead,
                "board {bi}: produced 0 valid sinks!"
            );
        }
        assert!(total_sinks >= 1500, "expected >= 1500 sinks, got {total_sinks}");
        assert!(saw_post_moves > 0, "must visit Stage::PostMoves");
        assert!(saw_spawns > 0, "must visit Stage::Spawns");
        assert!(saw_post_portal > 0, "must visit Stage::PostPortal");
        assert!(saw_cat3_move > 0, "must realize Cat-3a Reposition/Retreat moves");
        assert!(saw_dist4_cat3_move > 0, "must realize multi-Reposition dist>=4 moves");
        assert!(saw_retreat > 0, "must realize Retreat moves");
        assert!(saw_spawn_spell > 0, "must realize SpellId::Spawn");
        assert!(saw_lesser_spawn > 0, "must realize SpellId::LesserSpawn");
        assert!(saw_farspawn > 0, "must realize SpellId::Farspawn");
        assert!(saw_raise_zombie > 0, "must realize RaiseZombie spawns");
        assert!(saw_repo_shift > 0, "must realize RepoShift spawns");
        assert!(saw_portal_used > 0, "must realize Portal swaps");
        assert!(saw_mana_well > 0, "must realize ManaWell turns");
        assert!(saw_offer_used > 0, "must realize OfferPool turns");
        assert!(saw_water_board > 0, "must verify water boards");
        assert!(saw_combat_kill > 0, "must verify combat + post-combat kills");
    }

    /// Regression test for C4: dense midgame board with `Reposition` + `Farspawn` + `Spawn`
    /// where `Stage::Spawns` variable indices exceed the old `MAX_VARS` ceiling (`>= 128` on
    /// `board10`, `>= 64` on 7x7). Verifies `Lattice::prepare` never overflows `MAX_VARS`,
    /// high-var Farspawn buys commit and realize bit-for-bit legally, and incremental vs direct
    /// stats stay consistent across `Stage::PostMoves` and `Stage::Spawns`.
    #[test]
    fn c4_dense_post_moves_farspawn_high_vars_and_soundness() {
        let mut s = MinionsState::with_bid(0).with_spells_wave6(0xC4_D3E5);
        s.turn = 8;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        // `$2` lets us afford a Skeleton/Zombie on ANY Farspawn cell while immediately collapsing
        // remaining unbuyable spawn cells after 1 purchase (fast even in unoptimized debug builds).
        s.money = [2, 2];
        s.water = 0;
        s.cells.fill(0);
        s.pstate.fill(0);

        let (n_friends, n_enemies, old_limit) = if NUM_CELLS > 64 {
            (36usize, 12usize, 128usize)
        } else {
            (18usize, 6usize, 64usize)
        };
        // Spread `n_friends` friendly units across even cells `0, 2, 4, ...` so every unit has
        // adjacent empty hexes (entering `PostMoves`) and every empty cell is within dist <= 2
        // of a ready friendly unit (opened by `Farspawn`), driving `max_var >= old_limit`
        // (`>= 134 > 128` on board10, `>= 65 > 64` on 7x7).
        s.cells[0] = encode_cell(0, Unit::NECROMANCER);
        s.cells[NUM_CELLS - 1] = encode_cell(1, Unit::NECROMANCER);
        for i in 1..n_friends {
            s.cells[i * 2] = encode_cell(0, Unit::SKELETON);
        }
        for e in 0..n_enemies {
            s.cells[NUM_CELLS - 2 - e] = encode_cell(1, Unit::ZOMBIE);
        }
        if let Some(sp) = s.spells.as_deref_mut() {
            sp.mana = 6;
            let cold = sp.cold_mut();
            cold.hands[0] = [0; 46];
            cold.hands[0][SpellId::Reposition.index()] = 1;
            cold.hands[0][SpellId::Farspawn.index()] = 1;
            cold.hands[0][SpellId::Spawn.index()] = 1;
            cold.offered = None;
        }
        s.prime_nw_hist();

        let start = StepState::begin(&s, 0xC4_1001);
        let mut lat = Lattice::new(start).expect("Lattice::new must succeed");
        assert!(lat.terminal.is_none());
        assert!(MAX_VARS > old_limit);

        // Walk cleanly through Fates (all STAY) -> Moves (all stay/0) -> PostMoves (all stay/in-place)
        // into Stage::Spawns where Farspawn opens all empty hexes across high variables >= old_limit!
        let mut at = 0u32;
        let mut pm_nodes: Vec<u32> = Vec::new();
        while lat.nodes[at as usize].kind == Kind::Inner
            && lat.nodes[at as usize].stage != Stage::Spawns
        {
            assert!(lat.prepare_for_test(at).expect("prepare before Spawns must succeed"));
            let nd = &lat.nodes[at as usize];
            if nd.stage == Stage::PostMoves {
                pm_nodes.push(at);
            }
            let ki = nd
                .kids
                .iter()
                .position(|k| {
                    !k.dead
                        && match nd.stage {
                            Stage::Fates => k.choice == 0,
                            Stage::Moves => k.choice == 0,
                            Stage::PostMoves => k.choice == k.cell,
                            _ => true,
                        }
                })
                .expect("expected stay kid");
            at = lat.child(at, ki).expect("child step must succeed");
        }
        assert!(!pm_nodes.is_empty(), "must pass through Stage::PostMoves");
        let last_pm = *pm_nodes.last().unwrap();
        assert_eq!(lat.nodes[at as usize].stage, Stage::Spawns);
        assert!(
            lat.prepare_for_test(at)
                .expect("prepare in dense Farspawn Stage::Spawns must not overflow MAX_VARS")
        );

        let max_var = lat.nodes[at as usize]
            .kids
            .iter()
            .map(|k| k.var as usize)
            .max()
            .expect("Spawns must have kids");
        assert!(
            max_var >= old_limit,
            "expected spawn var >= old ceiling {old_limit}, got {max_var}"
        );

        // Pick a non-zero Farspawn buy at the highest variable (`>= old_limit`) and descend to Sink!
        let hi_buy_ki = lat.nodes[at as usize]
            .kids
            .iter()
            .enumerate()
            .rev()
            .find(|(_, k)| !k.dead && (k.var as usize) >= old_limit && k.choice != 0)
            .map(|(i, _)| i)
            .expect("expected non-zero buy kid at var >= old_limit");
        let hi_var = lat.nodes[at as usize].kids[hi_buy_ki].var as usize;
        let hi_cell = lat.nodes[at as usize].kids[hi_buy_ki].cell;
        let hi_child = lat.child(at, hi_buy_ki).expect("high-var spawn child");
        assert!(lat.nodes[hi_child as usize].key.has(hi_var));

        let eval = HashEval(0xC4_E501);
        let (sink, _, _) = lat
            .descend(&eval, Cursor::at(hi_child, 0.0), 1.5)
            .expect("descend from high-var Farspawn child must succeed");
        assert_eq!(lat.nodes[sink as usize].kind, Kind::Sink);
        assert!(lat.nodes[sink as usize].key.has(hi_var));
        lat.ensure_state(sink);
        let st_sink = lat.nodes[sink as usize].state();
        let spec = *st_sink.done();
        assert_ne!(
            spec.spawns[hi_cell as usize], 0,
            "high-var Farspawn cell {hi_cell} must be spawned in realized spec"
        );
        let actions = realize_pcb_turn(&s, &spec)
            .unwrap_or_else(|e| panic!("realize_pcb_turn failed on C4 dense Farspawn turn: {e}"));
        let mut replay = s.clone();
        for mv in &actions {
            assert!(Minions::is_legal(&replay, mv), "illegal move {mv:?}");
            replay.apply_in_place(mv);
        }
        assert_eq!(replay.canonical().pos_key(), st_sink.base.pos_key());

        // Also run descents from `last_pm` (`Stage::PostMoves`) with incremental stats enabled to
        // exercise `stage_code(Stage::PostMoves) == 2` and `CommitIndex`/`KidIndex` on high vars.
        lat.incremental = true;
        let mut pm_sinks = 0usize;
        for _ in 0..6 {
            let (sk, _, _) = lat
                .descend(&eval, Cursor::at(last_pm, 0.0), 1.5)
                .expect("PostMoves descent on dense C4 board must succeed");
            if lat.nodes[sk as usize].kind == Kind::Sink {
                pm_sinks += 1;
            }
        }
        assert!(pm_sinks >= 1);
    }

    #[test]
    fn dfs_post_move_order_20_movers_deadlock_terminates_fast() {
        let mut s = clean_wave6_board(0xDEAD_20);
        // Place 18 free non-interfering movers + 2 movers in an impossible 2-cycle / blocked pair.
        let mut commits = Vec::new();
        let a = idx(5, 5);
        let b = idx(5, 6);
        s.cells[a as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[b as usize] = encode_cell(0, Unit::ZOMBIE);
        commits.push(PostMoveCommit {
            orig: a,
            dst: b,
            cat3_cards: 0,
            used_retreat: false,
        });
        commits.push(PostMoveCommit {
            orig: b,
            dst: a,
            cat3_cards: 0,
            used_retreat: false,
        });
        for r in [0u8, 2, 4, 6, 8] {
            for c in [0u8, 2, 4, 7] {
                if commits.len() >= 20 {
                    break;
                }
                let orig = idx(r, c);
                let dst = idx(r, c + 1);
                if s.cells[orig as usize] == 0 && s.cells[dst as usize] == 0 {
                    s.cells[orig as usize] = encode_cell(0, Unit::ZOMBIE);
                    commits.push(PostMoveCommit {
                        orig,
                        dst,
                        cat3_cards: 0,
                        used_retreat: false,
                    });
                }
            }
        }
        assert_eq!(commits.len(), 20);
        let t0 = Instant::now();
        let res = realize_post_moves_on(&s, &commits);
        assert!(res.is_err(), "2-cycle must fail cleanly");
        assert!(
            t0.elapsed().as_millis() < 100,
            "20-mover 2-cycle must terminate in <100ms, took {:?}",
            t0.elapsed()
        );
        // Non-cycle impossible move (b tries to move 3 hexes with speed 1) still exercises DFS + budget cap.
        commits[0].dst = idx(5, 7);
        commits[1].dst = idx(5, 9);
        let t1 = Instant::now();
        let res2 = realize_post_moves_on(&s, &commits);
        assert!(res2.is_err(), "non-cycle impossible 20-mover set must fail cleanly");
        assert!(
            t1.elapsed().as_millis() < 200,
            "20-mover non-cycle DFS must terminate in <200ms, took {:?}",
            t1.elapsed()
        );
    }
}
