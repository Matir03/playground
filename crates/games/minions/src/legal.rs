//! Three-verdict legality of a turn under construction (user design, 2026-11-12).
//!
//! A lattice node commits some enemies' fates (removed by a kill or an unsummon, or staying) and some friends' final
//! hexes; everything else is open. [`decide`] answers in polynomial time:
//!
//! * `Accept`: an action list that realizes a completion of the commitments, built by back-deduction and checked
//!   by replaying it through the game rules (so an accept is sound whatever the construction did);
//! * `Reject`: a necessary condition that every realization satisfies fails (a relaxation: all enemies that are not
//!   committed to stay are treated as removable in any order);
//! * `Undecided`: neither.
//!
//! The construction, per the design:
//!
//! 1. *At the turn start* ([`Root::new`]): for every friend and every hex it could end on, the minimal sets of
//!    enemies whose removal opens a path there (paths have at most three steps, so these are tiny), and for every
//!    hex the friends that could end on it.
//! 2. *Layers* ([`layers`]): an enemy is in layer 0 if it can be removed with nothing removed before, in layer k if
//!    it can once layers below k are gone (staying enemies never are). An enemy committed to removal that is in no
//!    layer cannot be removed: reject.
//! 3. *Back-deduction* ([`construct`]): targets in decreasing layer; each gets an attacking group (who attacks from
//!    which hex); the enemies blocking those hexes' paths join the targets (from the open ones -- never one that must
//!    stay), with lower layers, so they are handled later. Non-attackers stay, or step aside when another friend
//!    needs their hex.
//! 4. *Schedule*: moves whenever possible (moving never hurts: friends pass through friends), cycles when friends
//!    want each other's hexes, an attack group's blows as soon as all its members are in place; replayed on the real
//!    position.
//!
//! The relaxations behind each reject (`Reason`) are stated and proved sound in
//! `proofs/MinionsRealize/MinionsRealize/Legal.lean`.

use std::borrow::Cow;
#[cfg(test)]
use std::cell::Cell;
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::HashSet;
use std::env::{self, var as env_var};
use std::hash::{BuildHasher, Hash, Hasher};
use std::ops::Deref;
use std::rc::Rc;
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use foldhash::quality::FixedState;

use crate::bitboard::{bit, cells, dilate, has, reachable, Bb, FULL};
use crate::game::{
    attack_ring, byte_mask, flying_reach_ball, Minions, MinionsMove, MinionsState, ATTACKED,
    MAX_CYCLE, MOVED, REACH_BALL,
};
use crate::map::{dist, NEIGHBORS, NO_CELL, NUM_CELLS};
use crate::sat::{
    combat_board_hash, has_combat_spells, has_disp_spells, populate_combat_spell_spec,
    verify as sat_verify,
};
use crate::spells::{
    EnemyDisp, PhiEval, SpellId, UnitDur, NUM_SPELLS, WILD_CARD_MODE_DAMAGE,
    WILD_CARD_MODE_UNSUMMON,
};
use crate::steps::{spell_hall_feasible_query, terrain_clear_masks, Stage, StepState};
use crate::tally::{add, DIS, INC, LEGAL, MOVE_PASS as TALLY_MOVE_PASS};
use crate::terrain_solve::in_terrain_solve;
use crate::turn::{
    kill_damage_against_cells, move_dest_opt, offset_index, TurnSpec, MOVE_EXILE, NO_MOVE,
    TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON,
};
#[cfg(test)]
use crate::turn::{MOVE_DEST, N_OFFSETS};
use crate::units::{Attack, NecroSpec, Unit, UnitStats, NUM_BUYABLE, NUM_TERRAINS};
use playground_core::Game;

/// A commitment on one enemy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fate {
    Open,
    Stay,
    Kill,
    Unsummon,
}

#[derive(Clone, Copy, Debug)]
pub struct Friend {
    pub cell: u8,
    pub unit: Unit,
}

#[derive(Clone, Copy, Debug)]
pub struct Enemy {
    pub cell: u8,
    pub unit: Unit,
}

/// One hex a friend could end the turn on: the minimal sets of enemy hexes whose removal opens a path there (an
/// enemy standing on the hex itself is in every set).
#[derive(Clone, Debug)]
pub struct Dest {
    pub cell: u8,
    pub blockers: Vec<Bb>,
}

/// Packed 4-byte enemy attacker slot (`4×` denser than the old 16B tuple):
/// `flags_kd`: bits `0..5` = `kill_dmg` (`<= 31`), bit 5 = `can_unsummon`,
/// bit 6 = `is_free` (`has(free_bb[f], h)`), bit 7 = `is_orig` (`h == friends[f].cell`).
#[derive(Clone, Copy, Debug)]
struct ESlot {
    h: u8,
    f: u8,
    di: u8,
    flags_kd: u8,
}

impl ESlot {
    #[inline]
    fn new(h: u8, f: u8, di: u8, kd: u32, un: bool, is_free: bool, is_orig: bool) -> Self {
        assert!(kd <= 31, "kill_dmg {kd} exceeds 5-bit ESlot capacity");
        let flags_kd = (kd as u8 & 0x1F)
            | if un { 0x20 } else { 0 }
            | if is_free { 0x40 } else { 0 }
            | if is_orig { 0x80 } else { 0 };
        Self { h, f, di, flags_kd }
    }

    #[inline]
    fn kd(self) -> u32 {
        u32::from(self.flags_kd & 0x1F)
    }

    #[inline]
    fn un(self) -> bool {
        (self.flags_kd & 0x20) != 0
    }

    #[inline]
    fn is_free(self) -> bool {
        (self.flags_kd & 0x40) != 0
    }

    #[inline]
    fn is_orig(self) -> bool {
        (self.flags_kd & 0x80) != 0
    }
}

/// Precomputed turn-start Wave 4/5/6 combat & displacement spell capacities (`O(1)`).
#[derive(Clone, Copy, Debug, Default)]
struct CombatSpellCap {
    hand_cat1: [u8; 8],
    hand_cat2a: [u8; 5],
    hand_doom: u8,
    hand_rep: u8,
    hand_mw: u8,
    repeat_armed: bool,
    base_inf: bool,
    m0: i32,
    h0: i32,
}

impl CombatSpellCap {
    fn from_state(base: &MinionsState) -> Self {
        let mut c = Self {
            base_inf: base.side_has_inf_mana(base.side),
            ..Self::default()
        };
        if !base.spells_enabled {
            return c;
        }
        let Some(sp) = base.spells.as_deref() else {
            return c;
        };
        let active = sp.cold.active_mask;
        let hand = &sp.cold.hands[base.side as usize];
        for s in 0..8usize {
            if (active & (1u64 << s)) != 0 {
                c.hand_cat1[s] = hand[s];
            }
        }
        for k in 0..5usize {
            let sid = SpellId::Stumble.index() + k;
            if (active & (1u64 << sid)) != 0 {
                c.hand_cat2a[k] = hand[sid];
            }
        }
        if (active & SpellId::ImpendingDoom.bit()) != 0 {
            c.hand_doom = hand[SpellId::ImpendingDoom.index()];
        }
        if (active & SpellId::Repeat.bit()) != 0 {
            c.hand_rep = hand[SpellId::Repeat.index()].min(2);
        }
        if (active & SpellId::ManaWell.bit()) != 0 {
            c.hand_mw = hand[SpellId::ManaWell.index()];
        }
        // Wave 43: optimistically include start-of-turn playable offer (`+1` copy of `a`, `+1` of
        // `b` if `b != a`, and `h0 + 1`) so combat/disp/doom pruning never falsely rejects a move
        // that uses the offered card.
        if let Some((a, b)) = sp.cold.offered {
            let mut add_offer_card = |spell: SpellId| {
                if (active & spell.bit()) == 0 {
                    return;
                }
                let si = spell.index();
                if si < 8 {
                    c.hand_cat1[si] = c.hand_cat1[si].saturating_add(1);
                } else if si >= SpellId::Stumble.index() && si < SpellId::Stumble.index() + 5 {
                    let k = si - SpellId::Stumble.index();
                    c.hand_cat2a[k] = c.hand_cat2a[k].saturating_add(1);
                } else if spell == SpellId::ImpendingDoom {
                    c.hand_doom = c.hand_doom.saturating_add(1);
                } else if spell == SpellId::Repeat {
                    c.hand_rep = c.hand_rep.saturating_add(1).min(2);
                } else if spell == SpellId::ManaWell {
                    c.hand_mw = c.hand_mw.saturating_add(1);
                }
            };
            add_offer_card(a);
            if b != a {
                add_offer_card(b);
            }
        }
        c.repeat_armed = sp.repeat_spell;
        c.m0 = i32::from(sp.mana);
        c.h0 = i32::from(sp.cold.hand_size(base.side)) + i32::from(sp.cold.offered.is_some());
        c
    }

    #[inline]
    fn can_afford(&self, net_cards: i32, cantrips: i32, raw_mana: i32) -> bool {
        let ev = PhiEval::compute(
            self.m0,
            self.h0,
            self.base_inf,
            self.hand_mw,
            net_cards,
            cantrips,
            raw_mana,
        );
        ev.is_legal(net_cards)
    }

    /// True if combat `ImpendingDoom` (or pre-existing `doom_count > 0`, `#135` A2) can legally
    /// convert `SoulCatcher(1)` enemy at `ec` to `Kill`.
    #[inline]
    fn can_doom_kill(&self, base: &MinionsState, ec: u8) -> bool {
        let dur = base.unit_dur_at(ec);
        if dur.soul_catcher_count() != 1 {
            return false;
        }
        if dur.doom_count() > 0 {
            return true;
        }
        if self.hand_doom == 0 {
            return false;
        }
        if base
            .banner_count_at(ec as usize)
            .saturating_sub(dur.absorb_count())
            >= 3
        {
            return false;
        }
        let est = base.unsticky_stats_at(ec);
        if est.necromancer || (base.damage_on(ec) == 0 && est.defense <= 1) {
            return false;
        }
        self.can_afford(1, 0, 1 + i32::from(est.ward))
    }

    /// Upper bound on `(max_casts, max_hexes)` achievable via Cat 2a displacements (+ `Repeat`,
    /// including pre-armed `sp.repeat_spell`) against targets with ward `>= ward`.
    #[inline]
    fn max_disp_casts_and_hexes(&self, ward: u8) -> (u8, u8) {
        let w = i32::from(ward);
        let c_st = self.hand_cat2a[0];
        let c_ds = self.hand_cat2a[1];
        let c_fb = self.hand_cat2a[2];
        let c_wc = self.hand_cat2a[3];
        let c_tr = self.hand_cat2a[4];
        let any_disp = (c_st | c_ds | c_fb | c_wc | c_tr) > 0;
        if !any_disp {
            return (0, 0);
        }
        // Build candidate cast pool on stack: `(net_cards, cantrips, mana, hexes)`.
        // Max entries = 1 (repeat_armed) + 4 (rep) + 4 (fb) + 4 (st) + 4 (ds) + 4 (wc+tr) = 21 <= 24.
        let mut pool = [(0i32, 0i32, 0i32, 0u8); 24];
        let cheapest_dup = |for_hexes: bool| -> (i32, i32, u8) {
            if for_hexes && c_ds > 0 {
                (0, 1 + w, 2)
            } else if c_fb > 0 {
                (1, w, 1)
            } else if c_st > 0 {
                (0, w, 1)
            } else if c_ds > 0 {
                (0, 1 + w, 2)
            } else {
                (0, 1 + w, 1)
            }
        };
        let eval_greedy = |for_hexes: bool, pool: &mut [(i32, i32, i32, u8); 24]| -> (u8, u8) {
            let mut n = 0usize;
            if self.repeat_armed {
                let (cant, mana, hx) = cheapest_dup(for_hexes);
                pool[n] = (0, cant, mana, hx);
                n += 1;
            }
            for _ in 0..self.hand_rep.min(4) {
                let (cant, mana, hx) = cheapest_dup(for_hexes);
                pool[n] = (1, cant, 1 + mana, hx);
                n += 1;
            }
            for _ in 0..c_fb.min(4) {
                pool[n] = (1, 1, w, 1);
                n += 1;
            }
            for _ in 0..c_st.min(4) {
                pool[n] = (1, 0, w, 1);
                n += 1;
            }
            for _ in 0..c_ds.min(4) {
                pool[n] = (1, 0, 1 + w, 2);
                n += 1;
            }
            for _ in 0..c_wc.saturating_add(c_tr).min(4) {
                pool[n] = (1, 0, 1 + w, 1);
                n += 1;
            }
            // Stable zero-alloc insertion sort (`n <= 21`), preserving exact tie order.
            if for_hexes {
                for i in 1..n {
                    let cur = pool[i];
                    let cur_k = (u8::MAX - cur.3, cur.2 - cur.1, cur.0);
                    let mut j = i;
                    while j > 0 {
                        let prev = pool[j - 1];
                        if (u8::MAX - prev.3, prev.2 - prev.1, prev.0) <= cur_k {
                            break;
                        }
                        pool[j] = prev;
                        j -= 1;
                    }
                    pool[j] = cur;
                }
            } else {
                for i in 1..n {
                    let cur = pool[i];
                    let cur_k = (cur.2 - cur.1, cur.0);
                    let mut j = i;
                    while j > 0 {
                        let prev = pool[j - 1];
                        if (prev.2 - prev.1, prev.0) <= cur_k {
                            break;
                        }
                        pool[j] = prev;
                        j -= 1;
                    }
                    pool[j] = cur;
                }
            }
            let mut sum_nc = 0i32;
            let mut sum_cant = 0i32;
            let mut sum_mana = 0i32;
            let mut casts = 0u8;
            let mut hexes = 0u8;
            for &(nc, cant, mana, hx) in &pool[..n] {
                if self.can_afford(sum_nc + nc, sum_cant + cant, sum_mana + mana) {
                    sum_nc += nc;
                    sum_cant += cant;
                    sum_mana += mana;
                    casts = casts.saturating_add(1);
                    hexes = hexes.saturating_add(hx);
                }
            }
            (casts, hexes)
        };
        let (casts_a, hexes_a) = eval_greedy(false, &mut pool);
        let (casts_b, hexes_b) = eval_greedy(true, &mut pool);
        (casts_a.max(casts_b), hexes_a.max(hexes_b))
    }

    /// Maximum affordable displacement hex radius against an enemy with `ward` (`#1618 M2.2`).
    #[cfg(test)]
    #[inline]
    fn max_disp_radius(&self, ward: u8) -> u8 {
        self.max_disp_casts_and_hexes(ward).1.min(2)
    }

    /// True if at least one displacement card (`Stumble`/`DoubleStumble`/`ForceBack`/`WildCard`/`Trap`)
    /// is affordable against an enemy with `ward`.
    #[cfg(test)]
    #[inline]
    fn can_afford_any_disp(&self, ward: u8) -> bool {
        self.max_disp_casts_and_hexes(ward).0 >= 1
    }
}

/// Precomputed static per-friend combat info for `disp_tier2_may_help` (100% board-only).
#[derive(Clone, Copy)]
struct DispFriendInfo {
    attack: Attack,
    range: u8,
    flurry: bool,
    necro: bool,
    lumbering: bool,
    can_atk: bool,
    already_atk: bool,
    /// Precomputed attack-origin bitboard for `Open`/`Exiled` (`bit(cell)` if lumbering, else union of `reach[fi]`).
    open_pos_bb: Bb,
    /// Union of `bit(d.cell)` and all `d.blockers` across `reach[fi]` for O(1) `unblocks_path` check.
    unblock_bb: Bb,
}

/// Precomputed static per-enemy displacement info for `disp_tier2_may_help` (100% board-only).
#[derive(Clone, Copy)]
struct DispEnemyInfo {
    cell: u8,
    necro: bool,
    ward: u8,
    defense: u16,
    persistent: bool,
    enter_bb: Bb,
    already_damaged: bool,
    force_backed: bool,
    abs_cnt: u8,
    has_taunt_or_sticky: bool,
}

/// Board-only static turn-start geometry shared across all `K=4` sibling worlds via
/// `Arc<BoardRoot>` (strictly zero hidden-hand/deck/mana fields).
pub struct BoardRoot {
    pub friends: Vec<Friend>,
    pub enemies: Vec<Enemy>,
    /// `enemy_at[c]`: index of the enemy on hex `c`, or `u8::MAX`.
    pub enemy_at: [u8; NUM_CELLS],
    pub friend_at: [u8; NUM_CELLS],
    /// Per friend: every hex it could end on if enough enemies were removed, its own hex first.
    pub reach: Vec<Vec<Dest>>,
    /// Per hex: (friend, index into `reach[friend]`) of the friends that could end on it.
    pub at_cell: Vec<Vec<(u16, u16)>>,
    /// The enemy necromancer's index (removing it wins at once) and ours.
    pub enemy_necro: Option<usize>,
    pub own_necro: Option<usize>,
    /// Bitmask of non-necromancer friend indices (exilable when not `DestCommit::At`).
    non_necro_mask: u128,
    /// Per friend: total attack capacity (`d` for flurry `Damage(d)`, `k` for `Unsummon(k >= 2)`, else `1`).
    friend_multi_cap: Vec<u8>,
    /// Bitmask of friend indices with `Attack::Unsummon(_)`.
    friend_is_unsummon: u128,
    /// Bitmask of friend indices with `friend_multi_cap[f] > 1` (`flurry` or `Unsummon(k >= 2)`).
    multi_mask: u128,
    /// Maximum attack range among friendly units (`1` for classic rosters -> `NEIGHBORS` fast path).
    #[allow(dead_code)]
    max_friend_range: u8,
    /// Wave 5 board-only trigger gate (all `false` on classic / Wave 1–3 turns -> zero overhead).
    has_w5_enemy_triggers: bool,
    /// (2026-11-15) Per friend: `reach` index of each hex (`u8::MAX`: none), and the hexes it reaches with no enemy
    /// removed (a blocker set is empty).
    di_of: Vec<[u8; NUM_CELLS]>,
    free_bb: Vec<Bb>,
    /// Per friend: `reach` indices of the hexes it reaches only with enemies removed.
    blocked_di: Vec<Vec<u8>>,
    /// Prefix sums of `blocked_di[f].len()` (`len = nf + 1`) indexing compact `ord_memo`.
    blocked_ord_off: Vec<u16>,
    /// (2026-11-15) Per enemy, the hexes within attack range of it with the friends able to reach them, in
    /// [`NEIGHBORS`] (when `max_friend_range == 1`) or ascending bitboard order then `at_cell` order:
    /// packed 4-byte [`ESlot`]; lumbering friends only on their own hex, and no friend that can neither damage
    /// nor unsummon it.
    eslots: Vec<Vec<ESlot>>,
    /// Per enemy: union of all blocker bitboards across non-free slots in `eslots[e]` (for `occupancy_fix_in` delta skip).
    eslot_blk_bb: Vec<Bb>,
    /// Per enemy: bitmask of distinct starting friends standing on hexes in `eslots[e]` (for `occupancy_fix_in` delta skip).
    eslot_friend_mask: Vec<u128>,
    /// Precomputed board-only friend tables for `disp_tier2_may_help`.
    disp_friends: Vec<DispFriendInfo>,
    /// Precomputed board-only `unsticky_stats_at` per friend (`len = friends.len()`).
    friend_stats: Vec<UnitStats>,
    /// Precomputed board-only enemy tables for `disp_tier2_may_help`.
    disp_enemies: Vec<DispEnemyInfo>,
    /// Precomputed kill defense needed per enemy (`need(base, en.cell)`).
    enemy_need: Vec<u32>,
    /// Union of `disp_friends[fi].unblock_bb` across all friends for O(1) `disp_tier2_may_help` skip.
    disp_all_unblock_bb: Bb,
    /// Bitmask of friends with `disp_friends[fi].can_atk`.
    disp_can_atk_mask: u128,
    /// Bitmask of friends with `disp_friends[fi].can_atk || disp_friends[fi].already_atk`.
    disp_b3_cand_mask: u128,
    /// Minimum effective ward across non-Necromancer enemies (`0` if none).
    min_non_necro_ward: u8,
}

/// The turn start, precomputed once and shared by every node of a turn.
/// Static board geometry lives in shared `Arc<BoardRoot>` (accessible transparently via `Deref`),
/// while hand-dependent spell caps and per-world query memos live on `Root`.
pub struct Root {
    pub base: MinionsState,
    pub(crate) board: Arc<BoardRoot>,
    pub(crate) has_combat_spells: bool,
    pub(crate) has_disp_spells: bool,
    combat_cap: CombatSpellCap,
    /// Precomputed global max displacement casts for `board.min_non_necro_ward` (`0` if `!has_disp_spells`).
    disp_casts_global: u8,
    /// Precomputed `(max_casts, max_hexes)` for wards `0..=3` (`[(0, 0); 4]` if `!has_disp_spells`).
    disp_casts_by_ward: [(u8, u8); 4],
    /// (2026-11-16) [`blocker_assignment`]'s per-friend hexes before the query's masks for the last `all_dead` it
    /// saw: the free hexes and those whose some blocker set is all dead (consecutive queries usually share it)
    homes_memo: RefCell<Option<(Bb, Vec<Bb>)>>,
    /// (2026-11-16) [`blocker_assignment`]'s order check: lazily allocated and compactly indexed by `blocked_ord_off`,
    /// storing `(stamp, common_enemy_events)` under `.0` = `all_dead` (`0` = no common blocker edge).
    ord_memo: RefCell<(Bb, u32, Vec<(u32, u128)>)>,
    /// Lazily computed 128-bit board + active-hand combat key and exact snapshot for
    /// collision-safe `disp_tier3_search` memoization.
    disp_root_key: RefCell<Option<((u64, u64), Rc<DispBoardKey>)>>,
}

impl Deref for Root {
    type Target = BoardRoot;

    #[inline]
    fn deref(&self) -> &BoardRoot {
        &self.board
    }
}

/// Candidate attacker hexes within `max_range` of a target cell (excluding the target cell itself).
/// Preserves exact [`NEIGHBORS`] order on the `max_range <= 1` fast path.
enum AttackHexes {
    Adj { nb: [u8; 6], idx: usize },
    Ball(Bb),
}

impl Iterator for AttackHexes {
    type Item = u8;

    #[inline]
    fn next(&mut self) -> Option<u8> {
        match self {
            AttackHexes::Adj { nb, idx } => {
                while *idx < 6 {
                    let h = nb[*idx];
                    *idx += 1;
                    if h != NO_CELL {
                        return Some(h);
                    }
                }
                None
            }
            AttackHexes::Ball(bb) => {
                if *bb == 0 {
                    None
                } else {
                    let c = bb.trailing_zeros() as u8;
                    *bb &= *bb - 1;
                    Some(c)
                }
            }
        }
    }
}

#[inline]
fn attack_hexes(cell: u8, max_range: u8) -> AttackHexes {
    if max_range <= 1 {
        AttackHexes::Adj {
            nb: NEIGHBORS[cell as usize],
            idx: 0,
        }
    } else {
        AttackHexes::Ball(attack_ring(cell, max_range))
    }
}

fn insert_minimal(sets: &mut Vec<Bb>, b: Bb) {
    if sets.iter().any(|&s| s & b == s) {
        return; // a subset is already there
    }
    sets.retain(|&s| s & b != b);
    sets.push(b);
}

impl BoardRoot {
    /// Compute all board-only static geometry and `disp_tier2_may_help` tables from `base`.
    /// Reads strictly zero hidden-hand/deck/mana fields.
    pub fn new(base: &MinionsState) -> BoardRoot {
        let mut friends = Vec::new();
        let mut enemies = Vec::new();
        let mut enemy_at = [u8::MAX; NUM_CELLS];
        let mut friend_at = [u8::MAX; NUM_CELLS];
        for c in 0..NUM_CELLS as u8 {
            if let Some((side, unit)) = base.piece_at(c) {
                if side == base.side {
                    friend_at[c as usize] = friends.len() as u8;
                    friends.push(Friend { cell: c, unit });
                } else {
                    enemy_at[c as usize] = enemies.len() as u8;
                    enemies.push(Enemy { cell: c, unit });
                }
            }
        }
        let has_w5_enemy_triggers = base.has_any_enemy_w5_trigger();
        let has_tb = base.spells_enabled && base.has_any_terrain_or_blockade();
        let enemy_bb = base.side_bb(1 - base.side);
        let water_bb = base.water;
        // Precompute `unsticky_stats_at` ONCE per friend (eliminates 4+ redundant lookups/friend
        // and hundreds inside `eslots`).
        let mut friend_stats: Vec<UnitStats> = Vec::with_capacity(friends.len());
        for f in &friends {
            friend_stats.push(base.unsticky_stats_at(f.cell));
        }
        let mut reach = Vec::with_capacity(friends.len());
        let mut at_cell: Vec<Vec<(u16, u16)>> = vec![Vec::new(); NUM_CELLS];
        // Reuse `sets` and DFS `stack` across all friends (clearing only touched cells).
        let mut sets: Vec<Option<Vec<Bb>>> = vec![None; NUM_CELLS];
        let mut stack: Vec<(u8, u8, Bb, Bb)> = Vec::with_capacity(32);
        for (fi, f) in friends.iter().enumerate() {
            // `#1620 M3.3`: use `unsticky_stats_at` so Sticky-pinned movers retain optimistic reach
            // once the adjacent Sticky enemy is removed/popped.
            let st = friend_stats[fi];
            let blocked_bb = if has_tb {
                base.blocked_enter_bb_for_stats(&st)
            } else if st.flying {
                0
            } else {
                water_bb
            };
            // dests[c] = minimal blocker sets for ending on c
            let mut touched: Bb = bit(f.cell);
            sets[f.cell as usize] = Some(vec![0]);
            // depth-first over simple paths of at most `speed` steps
            stack.clear();
            stack.push((f.cell, 0, 0, bit(f.cell))); // (at, steps, blockers so far, visited)
            while let Some((at, steps, blk, seen)) = stack.pop() {
                if steps == st.speed {
                    continue;
                }
                for &n in &NEIGHBORS[at as usize] {
                    if n == NO_CELL || has(seen, n) {
                        continue;
                    }
                    if has(blocked_bb, n) {
                        continue;
                    }
                    let enemy_here = has(enemy_bb, n);
                    // ending on n: n must be clear (an enemy there must be removed first)
                    let end = blk | if enemy_here { bit(n) } else { 0 };
                    touched |= bit(n);
                    insert_minimal(sets[n as usize].get_or_insert_with(Vec::new), end);
                    // passing through n: a flier ignores enemies, a walker needs n's enemy removed
                    let through = if st.flying || !enemy_here { blk } else { blk | bit(n) };
                    stack.push((n, steps + 1, through, seen | bit(n)));
                }
            }
            sets[f.cell as usize] = None;
            let mut ds = vec![Dest { cell: f.cell, blockers: vec![0] }];
            for c in cells(touched & !bit(f.cell)) {
                if let Some(b) = sets[c as usize].take() {
                    ds.push(Dest { cell: c, blockers: b });
                }
            }
            for (di, d) in ds.iter().enumerate() {
                at_cell[d.cell as usize].push((fi as u16, di as u16));
            }
            reach.push(ds);
        }
        let mut disp_enemies = Vec::with_capacity(enemies.len());
        let mut enemy_need = Vec::with_capacity(enemies.len());
        let mut enemy_necro = None;
        let mut min_ward = u8::MAX;
        for (ei, en) in enemies.iter().enumerate() {
            let h1 = en.cell;
            let est = base.unsticky_stats_at(h1);
            if est.necromancer {
                enemy_necro = Some(ei);
            } else {
                let w = est.ward;
                if w < min_ward {
                    min_ward = w;
                }
            }
            enemy_need.push(u32::from(est.defense));
            let enter_bb = FULL & !base.blocked_enter_bb_for_stats(&est);
            let dur = base.unit_dur_at(h1);
            disp_enemies.push(DispEnemyInfo {
                cell: h1,
                necro: est.necromancer,
                ward: est.ward,
                defense: est.defense,
                persistent: est.persistent,
                enter_bb,
                already_damaged: base.damage_on(h1) > 0,
                force_backed: base.is_force_backed(h1),
                abs_cnt: dur.absorb_count(),
                has_taunt_or_sticky: dur.has_taunt() || dur.has_sticky(),
            });
        }
        let min_non_necro_ward = if min_ward == u8::MAX { 0 } else { min_ward };

        let mut own_necro = None;
        let mut non_necro_mask: u128 = 0;
        let mut friend_multi_cap = Vec::with_capacity(friends.len());
        let mut friend_is_unsummon: u128 = 0;
        let mut multi_mask: u128 = 0;
        let mut max_friend_range = 1u8;
        for (fi, st) in friend_stats.iter().enumerate() {
            if st.necromancer {
                own_necro = Some(fi);
            } else {
                non_necro_mask |= bit(fi as u8);
            }
            if st.range > max_friend_range {
                max_friend_range = st.range;
            }
            let cap = match st.attack {
                Attack::Damage(0) => 0,
                Attack::Damage(d) if st.flurry => d,
                Attack::Unsummon(k) => {
                    friend_is_unsummon |= bit(fi as u8);
                    k.max(1)
                }
                Attack::Damage(_) => 1,
            };
            if cap > 1 {
                multi_mask |= bit(fi as u8);
            }
            friend_multi_cap.push(cap);
        }
        let mut di_of = vec![[u8::MAX; NUM_CELLS]; friends.len()];
        let mut free_bb = vec![0 as Bb; friends.len()];
        let mut blocked_di = vec![Vec::new(); friends.len()];
        for (f, ds) in reach.iter().enumerate() {
            debug_assert!(ds.len() < u8::MAX as usize);
            for (di, d) in ds.iter().enumerate() {
                di_of[f][d.cell as usize] = di as u8;
                if d.blockers.contains(&0) {
                    free_bb[f] |= bit(d.cell);
                } else {
                    blocked_di[f].push(di as u8);
                }
            }
        }
        let mut blocked_ord_off = Vec::with_capacity(friends.len() + 1);
        let mut ord_acc = 0u16;
        blocked_ord_off.push(0);
        for bd in &blocked_di {
            ord_acc += bd.len() as u16;
            blocked_ord_off.push(ord_acc);
        }
        let mut eslot_blk_bb = Vec::with_capacity(enemies.len());
        let mut eslot_friend_mask = Vec::with_capacity(enemies.len());
        let eslots = enemies
            .iter()
            .enumerate()
            .map(|(ei, en)| {
                let mut v = Vec::new();
                let mut blk_bb: Bb = 0;
                let mut fr_mask: u128 = 0;
                let en_pers = disp_enemies[ei].persistent;
                for h in attack_hexes(en.cell, max_friend_range) {
                    let g = friend_at[h as usize];
                    for &(f, di) in &at_cell[h as usize] {
                        let fi = f as usize;
                        let fr = friends[fi];
                        let fst = &friend_stats[fi];
                        if max_friend_range > 1 && dist(h, en.cell) > u32::from(fst.range) {
                            continue;
                        }
                        if fst.lumbering && h != fr.cell {
                            continue;
                        }
                        let (kd, un) = match fst.attack {
                            Attack::Damage(d) => (u32::from(d), false),
                            Attack::Unsummon(k) => {
                                if en_pers {
                                    (u32::from(k), false)
                                } else {
                                    (0, true)
                                }
                            }
                        };
                        if kd > 0 || un {
                            let is_free = has(free_bb[fi], h);
                            let is_orig = h == fr.cell;
                            if !is_free {
                                for &b in &reach[fi][di as usize].blockers {
                                    blk_bb |= b;
                                }
                            }
                            if g != u8::MAX && g as u16 != f {
                                fr_mask |= bit(g);
                            }
                            v.push(ESlot::new(h, f as u8, di as u8, kd, un, is_free, is_orig));
                        }
                    }
                }
                eslot_blk_bb.push(blk_bb);
                eslot_friend_mask.push(fr_mask);
                v
            })
            .collect();

        // Precompute static per-friend `disp_tier2_may_help` tables (100% board-only).
        let mut disp_friends = Vec::with_capacity(friends.len());
        let mut disp_all_unblock_bb: Bb = 0;
        let mut disp_can_atk_mask: u128 = 0;
        let mut disp_b3_cand_mask: u128 = 0;
        for (fi, fr) in friends.iter().enumerate() {
            let fst = &friend_stats[fi];
            let has_atk = !matches!(fst.attack, Attack::Damage(0));
            let can_atk = has_atk && base.can_attack_with_stats(fr.cell, fst);
            let already_atk = has_atk && (base.pstate[fr.cell as usize] & ATTACKED) != 0;
            let mut reach_union: Bb = 0;
            let mut unblock_bb: Bb = 0;
            for d in &reach[fi] {
                let db = bit(d.cell);
                reach_union |= db;
                unblock_bb |= db;
                for &b in &d.blockers {
                    unblock_bb |= b;
                }
            }
            disp_all_unblock_bb |= unblock_bb;
            if can_atk {
                disp_can_atk_mask |= bit(fi as u8);
                disp_b3_cand_mask |= bit(fi as u8);
            } else if already_atk {
                disp_b3_cand_mask |= bit(fi as u8);
            }
            let open_pos_bb = if fst.lumbering {
                bit(fr.cell)
            } else {
                reach_union
            };
            disp_friends.push(DispFriendInfo {
                attack: fst.attack,
                range: fst.range,
                flurry: fst.flurry,
                necro: fst.necromancer,
                lumbering: fst.lumbering,
                can_atk,
                already_atk,
                open_pos_bb,
                unblock_bb,
            });
        }

        BoardRoot {
            friends,
            enemies,
            enemy_at,
            friend_at,
            reach,
            at_cell,
            enemy_necro,
            own_necro,
            non_necro_mask,
            friend_multi_cap,
            friend_is_unsummon,
            multi_mask,
            max_friend_range,
            has_w5_enemy_triggers,
            di_of,
            free_bb,
            blocked_di,
            blocked_ord_off,
            eslots,
            eslot_blk_bb,
            eslot_friend_mask,
            disp_friends,
            friend_stats,
            disp_enemies,
            enemy_need,
            disp_all_unblock_bb,
            disp_can_atk_mask,
            disp_b3_cand_mask,
            min_non_necro_ward,
        }
    }
}

impl Root {
    /// `base`: a canonical turn start (side 0 to move, attack phase, nothing moved or attacked yet).
    pub fn new(base: &MinionsState) -> Root {
        let board = board_root_of(base);
        Self::from_board_root(base, board)
    }

    #[cfg(test)]
    fn new_uncached(base: &MinionsState) -> Root {
        let board = Arc::new(BoardRoot::new(base));
        Self::from_board_root(base, board)
    }

    fn from_board_root(base: &MinionsState, board: Arc<BoardRoot>) -> Root {
        let has_combat_sp = has_combat_spells(base);
        let has_disp_sp = has_disp_spells(base);
        let combat_cap = CombatSpellCap::from_state(base);
        let (disp_casts_global, disp_casts_by_ward) = if has_disp_sp {
            let g = combat_cap.max_disp_casts_and_hexes(board.min_non_necro_ward).0;
            let by_w = [
                combat_cap.max_disp_casts_and_hexes(0),
                combat_cap.max_disp_casts_and_hexes(1),
                combat_cap.max_disp_casts_and_hexes(2),
                combat_cap.max_disp_casts_and_hexes(3),
            ];
            (g, by_w)
        } else {
            (0, [(0, 0); 4])
        };
        Root {
            base: base.clone(),
            board,
            has_combat_spells: has_combat_sp,
            has_disp_spells: has_disp_sp,
            combat_cap,
            disp_casts_global,
            disp_casts_by_ward,
            homes_memo: RefCell::new(None),
            ord_memo: RefCell::new((0, 0, Vec::new())),
            disp_root_key: RefCell::new(None),
        }
    }

    #[inline]
    fn disp_casts_and_hexes(&self, ward: u8) -> (u8, u8) {
        if (ward as usize) < self.disp_casts_by_ward.len() {
            self.disp_casts_by_ward[ward as usize]
        } else {
            self.combat_cap.max_disp_casts_and_hexes(ward)
        }
    }

    #[inline]
    fn disp_root_key(&self) -> ((u64, u64), Rc<DispBoardKey>) {
        if let Some((h, ref k)) = *self.disp_root_key.borrow() {
            return (h, Rc::clone(k));
        }
        let h = compute_disp_root_hash(&self.base);
        let k = Rc::new(DispBoardKey::from_state(&self.base));
        *self.disp_root_key.borrow_mut() = Some((h, Rc::clone(&k)));
        (h, k)
    }

    #[inline]
    fn dest_index(&self, f: usize, cell: u8) -> Option<usize> {
        if (cell as usize) >= NUM_CELLS {
            return None;
        }
        let d = self.di_of[f][cell as usize];
        (d != u8::MAX).then_some(d as usize)
    }
}

/// Per-friend commitment in [`Query`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DestCommit {
    Open,
    At(u8),
    Exiled,
}

impl DestCommit {
    #[inline]
    pub fn at(self) -> Option<u8> {
        match self {
            DestCommit::At(c) => Some(c),
            DestCommit::Open | DestCommit::Exiled => None,
        }
    }
}

/// A node's commitments: per enemy a fate, per friend its commitment (`Open`, `At(hex)`, or `Exiled`).
#[derive(Clone, Debug)]
pub struct Query {
    pub fate: Vec<Fate>,
    pub dest: Vec<DestCommit>,
}

impl Query {
    pub fn open(root: &Root) -> Query {
        Query {
            fate: vec![Fate::Open; root.enemies.len()],
            dest: vec![DestCommit::Open; root.friends.len()],
        }
    }
}

/// Why a node was rejected or left undecided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reason {
    /// A committed mover cannot reach its hex even with every non-staying enemy removed (or a staying enemy holds it).
    MoverUnreachable(usize),
    /// An enemy committed to removal is in no layer: no attack on it can ever be set up.
    Unremovable(usize),
    /// Too few attacker slots: a set of targets needs more distinct attackers on distinct hexes than exist.
    Deficient(Vec<usize>),
    /// Too little damage: a set of targets needs more damage than all friends able to hit it could deal.
    Hall(Vec<usize>),
    /// As `Deficient` / `Hall`, over the committed targets and the removals they imply ([`implied_reject`]).
    ImpliedDeficient(Vec<usize>),
    ImpliedHall(Vec<usize>),
    /// No relaxed assignment of attackers to the (committed and implied) targets exists ([`relaxed_assignment`]).
    NoAssignment(Vec<usize>),
    /// [`occupancy_reject`]: the committed removal of this enemy, or the committed move of this friend, can never
    /// happen once friends' hexes count.
    OccupiedTarget(usize),
    OccupiedMover(usize),
    /// [`blocker_assignment`]: no assignment of attackers exists once the enemies each attacker's path needs removed
    /// need attackers of their own.
    NoBlockerAssignment(Vec<usize>),
    /// The construction failed at this step.
    NoPlan(&'static str),
}

/// A realization found by the construction: the actions, and the complete declaration they realize.
#[derive(Clone, Debug)]
pub struct Plan {
    pub actions: Vec<MinionsMove>,
    pub spec: TurnSpec,
    /// The plan kills the enemy necromancer: the game ends there, so `spec`'s later moves are not realized.
    pub won: bool,
    /// The position after `actions` (the attack phase not yet closed): the incremental queries' context.
    pub end: MinionsState,
}

#[derive(Clone, Debug)]
pub enum Verdict {
    Accept(Box<Plan>),
    Reject(Reason),
    Undecided(Reason),
}

impl Verdict {
    pub fn tag(&self) -> u8 {
        match self {
            Verdict::Accept(_) => 0,
            Verdict::Reject(_) => 1,
            Verdict::Undecided(_) => 2,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Kill,
    Unsummon,
    /// Rejections only: a removal either way (an unsummon counts as the full defense).
    Either,
}

/// Damage friend on `f_cell` contributes toward killing enemy on `e_cell` (0: none;
/// an unsummon on a non-persistent unit is not a kill). Honors active durations (`W6`).
fn kill_dmg(base: &MinionsState, f_cell: u8, e_cell: u8) -> u32 {
    u32::from(kill_damage_against_cells(base, f_cell, e_cell))
}

fn can_unsummon(base: &MinionsState, f_cell: u8, e_cell: u8) -> bool {
    matches!(base.unsticky_stats_at(f_cell).attack, Attack::Unsummon(_))
        && !base.effective_persistent_at(e_cell)
}

fn need(base: &MinionsState, e_cell: u8) -> u32 {
    u32::from(base.effective_defense_at(e_cell))
}

/// True if friend `f` can be exiled under `q` (non-necromancer, not committed to end on a hex).
#[inline]
fn can_exile_f(root: &Root, q: &Query, f: usize) -> bool {
    has(root.non_necro_mask, f as u8) && !matches!(q.dest[f], DestCommit::At(_))
}

/// Bitmask of hexes permanently occupied throughout the turn: friends committed to stay on their
/// turn-start hex, plus hexes in a committed cycle of non-exiled movers (which swap atomically).
#[inline]
fn committed_stay_bb(root: &Root, q: &Query) -> Bb {
    let mut b: Bb = 0;
    let mut mover_mask: u128 = 0;
    let mut n_movers = 0u32;
    for (f, &d) in q.dest.iter().enumerate() {
        if let DestCommit::At(c) = d {
            if c == root.friends[f].cell {
                b |= bit(c);
            } else {
                mover_mask |= bit(f as u8);
                n_movers += 1;
            }
        }
    }
    if n_movers < 2 {
        return b;
    }
    let nf = root.friends.len();
    let mut checked: Bb = b;
    for f_u8 in cells(mover_mask) {
        let f = f_u8 as usize;
        let start = root.friends[f].cell;
        if has(checked, start) {
            continue;
        }
        let DestCommit::At(mut cur) = q.dest[f] else {
            continue;
        };
        let mut cyc = bit(start);
        for _ in 0..nf {
            if cur == start {
                b |= cyc;
                checked |= cyc;
                break;
            }
            if (cur as usize) >= NUM_CELLS || has(cyc, cur) || has(checked, cur) {
                checked |= bit(start);
                break;
            }
            let next_f = root.friend_at[cur as usize];
            if next_f == u8::MAX {
                checked |= cyc;
                break;
            }
            let DestCommit::At(next_c) = q.dest[next_f as usize] else {
                checked |= cyc;
                break;
            };
            cyc |= bit(cur);
            cur = next_c;
        }
    }
    b
}

/// Bitmask of hexes some friend is committed to end on (`DestCommit::At`).
#[inline]
fn committed_all_bb(q: &Query) -> Bb {
    let mut b: Bb = 0;
    for &d in &q.dest {
        if let DestCommit::At(c) = d {
            if (c as usize) < NUM_CELLS {
                b |= bit(c);
            }
        }
    }
    b
}

/// The cells of the enemies committed to stay.
fn stay_bb(root: &Root, q: &Query) -> Bb {
    root.enemies.iter().zip(&q.fate).filter(|(_, f)| **f == Fate::Stay).fold(0, |b, (e, _)| b | bit(e.cell))
}

/// Whether enemy `e` could be removed (in `modes`) once the enemies on `dead` are gone: non-exilable friends
/// stand on distinct hexes next to it, while exilable friends may relay through shared non-stayer hexes (each
/// counted at most once across `e`'s neighbors).
#[allow(clippy::too_many_arguments)]
fn removable_in(
    root: &Root,
    q: &Query,
    e: usize,
    dead: Bb,
    stay_occ: Bb,
    kill: bool,
    unsummon: bool,
    win_only: bool,
) -> bool {
    let alive_enemies = root.base.side_bb(1 - root.base.side) & !dead;
    let en_need = root.enemy_need[e];
    let mut total_non_exile = 0u32;
    let mut total_exile = 0u32;
    let mut exile_seen: u128 = 0;
    let sl = &root.eslots[e];
    let mut i = 0;
    while i < sl.len() {
        let h = sl[i].h;
        if has(alive_enemies, h) {
            while i < sl.len() && sl[i].h == h {
                i += 1;
            }
            continue;
        }
        let mut best_stay = 0u32;
        while i < sl.len() && sl[i].h == h {
            let slot = sl[i];
            i += 1;
            let f = slot.f as usize;
            if let DestCommit::At(d) = q.dest[f] {
                if d != h && !(win_only && slot.is_orig()) {
                    continue;
                }
            }
            let f_ex = can_exile_f(root, q, f);
            if f_ex && has(stay_occ, h) {
                continue;
            }
            if !slot.is_free()
                && (dead == 0
                    || !root.reach[f][slot.di as usize]
                        .blockers
                        .iter()
                        .any(|&b| b & !dead == 0))
            {
                continue;
            }
            if unsummon && slot.un() {
                return true;
            }
            if kill {
                let d = slot.kd();
                if d > 0 {
                    if f_ex {
                        if !has(exile_seen, f as u8) {
                            exile_seen |= bit(f as u8);
                            total_exile += d;
                        }
                    } else {
                        best_stay = best_stay.max(d);
                    }
                }
            }
        }
        total_non_exile += best_stay;
        if kill && (total_non_exile + total_exile) >= en_need {
            return true;
        }
    }
    kill && (total_non_exile + total_exile) >= en_need
}

fn removable(root: &Root, q: &Query, e: usize, dead: Bb, kill: bool, unsummon: bool) -> bool {
    removable_in(root, q, e, dead, committed_stay_bb(root, q), kill, unsummon, false)
}

fn modes(base: &MinionsState, f: Fate, e_cell: u8) -> (bool, bool) {
    match f {
        Fate::Kill => (true, false),
        Fate::Unsummon => (false, true),
        Fate::Open => (true, base.can_enemy_have_unsummon_fate(e_cell)),
        Fate::Stay => (false, false),
    }
}

/// `LEGAL_OCC=0` turns [`occupancy_reject`] off.
fn occ_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LEGAL_OCC").map_or(true, |v| v != "0"))
}

/// (2026-11-15, user: "no disproof = possible") [`layers`] with friends' hexes counted: the least set of events
/// closed under
///
/// * a removal, once friends can attack it from distinct hexes next to it dealing enough (or one can unsummon it),
///   each from a usable slot;
/// * a slot (friend `f` attacking from hex `h`): `f` may end on `h` (its commitment, lumbering), no other friend is
///   committed to end on `h`, some blocker set of `f`'s path there is removed, and the friend standing on `h` at the
///   turn start (if any, not `f`) has left;
/// * a friend leaving its hex: always for an uncommitted friend (a relaxation), never for one committed to stay; a
///   committed mover once some blocker set of its path is removed and the friend on its destination has left -- or
///   is a committed mover in a rotation of such movers back to it (one cycle move).
///
/// Every event of a legal turn is in that set (by induction along the turn: each event's preconditions happen before
/// it, a rotation's members at once), so a committed removal or committed move outside it cannot happen. Ignored
/// (relaxations): an attacker counted on several targets and hexes, uncommitted friends always able to step aside.
/// [`occupancy_reject`]'s fixpoints, also used to narrow the slots of the other rejections ([`relaxed_slots`]).
pub(crate) struct OccView {
    /// Per friend (`LEGAL_OCC_BEFORE=1` only): hexes of the enemies removable before it moves (its attack takes no
    /// part, it holds its hex).
    before: Option<Vec<Bb>>,
    /// Hexes of the enemies removable at all, and which friends (bit per friend index) can leave their hexes.
    dead: Bb,
    left: u128,
}

impl OccView {
    /// The enemies a slot of friend `f` on hex `h` may count as gone on its path.
    #[inline]
    fn open(&self, root: &Root, f: usize, h: u8) -> Bb {
        match &self.before {
            Some(b) if h != root.friends[f].cell => self.dead & b[f],
            _ => self.dead,
        }
    }
    #[inline]
    fn has_left(&self, g: usize) -> bool {
        has(self.left, g as u8)
    }
}

fn occ_view_in(root: &Root, q: &Query, win_only: bool) -> OccView {
    let nf = root.friends.len();
    // Removals possible before friend f moves: f's attack takes no part in them (a friend cannot move after
    // attacking) and f still stands on its hex. A slot of f off its own hex needs its path opened by those.
    let before: Option<Vec<Bb>> = occ_before_on()
        .then(|| (0..nf).map(|f| if root.reach[f].len() > 1 { occupancy_fix_in(root, q, Some(f), 0, None, win_only).0 } else { 0 }).collect());
    let (dead, left) = occupancy_fix_in(root, q, None, 0, before.as_deref(), win_only);
    OccView { before, dead, left }
}

fn occ_view_excl_atk(root: &Root, q: &Query, excl_atk: u128) -> OccView {
    let nf = root.friends.len();
    let before: Option<Vec<Bb>> = occ_before_on()
        .then(|| (0..nf).map(|f| if root.reach[f].len() > 1 { occupancy_fix_in(root, q, Some(f), excl_atk, None, false).0 } else { 0 }).collect());
    let (dead, left) = occupancy_fix_in(root, q, None, excl_atk, before.as_deref(), false);
    OccView { before, dead, left }
}

fn occ_view(root: &Root, q: &Query) -> OccView {
    occ_view_in(root, q, false)
}

fn occupancy_reject(root: &Root, q: &Query, targets: &[(usize, Mode)], o: &OccView) -> Option<Reason> {
    for (f, dst) in q.dest.iter().enumerate() {
        if *dst == DestCommit::Exiled && !has(root.non_necro_mask, f as u8) {
            return Some(Reason::MoverUnreachable(f));
        }
    }
    if let Some(&(e, _)) = targets.iter().find(|&&(e, _)| !has(o.dead, root.enemies[e].cell)) {
        return Some(Reason::OccupiedTarget(e));
    }
    (0..root.friends.len())
        .find(|&f| q.dest[f].at().is_some_and(|c| c != root.friends[f].cell) && !o.has_left(f))
        .map(Reason::OccupiedMover)
}

/// `LEGAL_OCC_BEFORE=1`: [`occupancy_reject`] with the "removed before the attacker moves" refinement (one more
/// fixpoint per friend). Off by default since 2026-11-15: [`blocker_assignment`] (an attacker never removes its own
/// blockers) covers it -- 0 infeasible-but-possible without it on 470k board10 census nodes, at 40% of the cost.
fn occ_before_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_var("LEGAL_OCC_BEFORE").is_ok_and(|v| v == "1"))
}

/// [`occupancy_reject`]'s least fixpoint: the hexes of the enemies that can be removed, and which friends can have
/// left their hexes. `excl`: a friend that neither attacks nor leaves. `excl_atk`: friends excluded from attacking
/// (may still leave). `before[f]`: removals possible before friend `f` moves.
fn occupancy_fix_in(
    root: &Root,
    q: &Query,
    excl: Option<usize>,
    excl_atk: u128,
    before: Option<&[Bb]>,
    win_only: bool,
) -> (Bb, u128) {
    // (2026-11-15) friend sets as bitmasks (friends < 128): the per-pass Vecs were a third of its cost
    let (ne, nf) = (root.enemies.len(), root.friends.len());
    let xb: u128 = excl.map_or(0, |f| bit(f as u8));
    let mut has_at: u128 = 0;
    let mut movers: u128 = 0;
    let mut left: u128 = 0;
    for f in 0..nf {
        match q.dest[f] {
            DestCommit::Open | DestCommit::Exiled => left |= bit(f as u8),
            DestCommit::At(c) => {
                has_at |= bit(f as u8);
                if c != root.friends[f].cell {
                    movers |= bit(f as u8);
                }
            }
        }
    }
    let mut dest_at = [u8::MAX; 128];
    let mut fin_of = [u8::MAX; NUM_CELLS];
    if has_at != 0 {
        let mut m = has_at;
        while m != 0 {
            let f = m.trailing_zeros() as usize;
            m &= m - 1;
            if let DestCommit::At(c) = q.dest[f] {
                dest_at[f] = c;
                if (c as usize) < NUM_CELLS && (!win_only || c == root.friends[f].cell) {
                    fin_of[c as usize] = f as u8;
                }
            }
        }
    }
    let committed_stay = if has_at != 0 { committed_stay_bb(root, q) } else { 0 };
    let can_exile = root.non_necro_mask & !has_at;
    left &= !xb;
    movers &= !xb;
    let atk_excl = xb | excl_atk;
    let all_left = has_at == 0 && xb == 0;
    let mut removed: u128 = 0;
    let mut dead: Bb = 0;
    // enemies still to decide (not committed to stay)
    let mut todo: u128 = 0;
    for e in 0..ne {
        if q.fate[e] != Fate::Stay {
            todo |= bit(e as u8);
        }
    }
    let mut first_iter = true;
    let mut prev_dead_start: Bb = 0;
    let mut prev_left: u128 = 0;
    loop {
        let mut changed = false;
        let pending_movers = movers & !left;
        if pending_movers != 0 {
            let mut ready: u128 = 0;
            let mut m = pending_movers;
            while m != 0 {
                let f = m.trailing_zeros() as usize;
                m &= m - 1;
                let c = dest_at[f];
                let open = before.map_or(dead, |b| dead & b[f]);
                // (2026-11-16) a hex with an empty blocker set (free_bb) passes whatever is open
                if (c as usize) < NUM_CELLS
                    && (has(root.free_bb[f], c)
                        || (open != 0
                            && root
                                .dest_index(f, c)
                                .is_some_and(|di| root.reach[f][di].blockers.iter().any(|&b| b & !open == 0))))
                {
                    ready |= bit(f as u8);
                }
            }
            // movers that have left stay ready
            ready |= movers & left;
            let mut m = ready & !left;
            while m != 0 {
                let f = m.trailing_zeros() as usize;
                m &= m - 1;
                // the chain of friends standing on each next destination: it ends on a hex nobody holds, a friend that
                // has left, or back at `f` through ready movers (a rotation)
                let mut x = f;
                let mut ok = false;
                for _ in 0..nf {
                    let c = dest_at[x];
                    let g = root.friend_at[c as usize];
                    if g == u8::MAX || g as usize == x || g as usize == f || has(left, g as u8) {
                        ok = true;
                        break;
                    }
                    if !has(ready, g as u8) {
                        break;
                    }
                    x = g as usize;
                }
                if ok {
                    left |= bit(f as u8);
                    changed = true;
                }
            }
        }
        let cur_dead_start = dead;
        let cur_left = left;
        let new_left = cur_left & !prev_left;
        let mut t = todo & !removed;
        while t != 0 {
            let e = t.trailing_zeros() as usize;
            t &= t - 1;
            if !first_iter {
                let new_dead = dead & !prev_dead_start;
                if (root.eslot_blk_bb[e] & new_dead) == 0 && (root.eslot_friend_mask[e] & new_left) == 0 {
                    continue;
                }
            }
            let en = root.enemies[e];
            let (kl, un) = modes(&root.base, q.fate[e], en.cell);
            let (mut total, mut exile_total, mut uns) = (0u32, 0u32, false);
            let mut exile_seen: u128 = 0;
            // (2026-11-15) the enemy's precomputed slots ([`Root::eslots`]: neighbour hexes in order, the lumbering
            // test and the zero-damage slots done) in runs per hex; stops once removable (the verdict is the same)
            let sl = &root.eslots[e];
            let nd = need(&root.base, en.cell);
            let mut i = 0;
            while i < sl.len() && (kl || un) {
                let h = sl[i].h;
                let fh = if has_at != 0 { fin_of[h as usize] } else { u8::MAX };
                let g = if all_left { u8::MAX } else { root.friend_at[h as usize] };
                let mut best = 0u32;
                while i < sl.len() && sl[i].h == h {
                    let slot = sl[i];
                    i += 1;
                    let f = slot.f as usize;
                    if has(atk_excl, slot.f) {
                        continue;
                    }
                    let f_ex = has(can_exile, slot.f);
                    if has_at != 0 {
                        let d_at = dest_at[f];
                        if (d_at != u8::MAX && d_at != h && !(win_only && slot.is_orig()))
                            || if f_ex {
                                has(committed_stay, h)
                            } else {
                                fh != u8::MAX && fh as usize != f
                            }
                        {
                            continue;
                        }
                    }
                    if g != u8::MAX && g as usize != f && !has(left, g) {
                        continue;
                    }
                    if !slot.is_free() {
                        let open = if slot.is_orig() {
                            dead
                        } else {
                            before.map_or(dead, |b| dead & b[f])
                        };
                        if open == 0
                            || !root.reach[f][slot.di as usize]
                                .blockers
                                .iter()
                                .any(|&b| b & !open == 0)
                        {
                            continue;
                        }
                    }
                    if un && slot.un() {
                        uns = true;
                        break;
                    }
                    if kl {
                        let kd = slot.kd();
                        if kd > 0 {
                            if f_ex {
                                if !has(exile_seen, slot.f) {
                                    exile_seen |= bit(slot.f);
                                    exile_total += kd;
                                }
                            } else {
                                best = best.max(kd);
                            }
                        }
                    }
                }
                if uns {
                    break;
                }
                total += best;
                if kl && total + exile_total >= nd {
                    break;
                }
            }
            if uns || (kl && total + exile_total >= nd) {
                removed |= bit(e as u8);
                dead |= bit(en.cell);
                changed = true;
            }
        }
        prev_dead_start = cur_dead_start;
        prev_left = cur_left;
        first_iter = false;
        if !changed {
            break;
        }
    }
    (dead, left)
}

/// Per enemy its layer (`u8::MAX`: in none), and the hexes of all enemies in some layer.
fn layers_in(root: &Root, q: &Query, win_only: bool) -> (Vec<u8>, Bb) {
    let n = root.enemies.len();
    let stay_occ = committed_stay_bb(root, q);
    let mut layer = vec![u8::MAX; n];
    let mut dead: Bb = 0;
    for k in 0..n as u8 {
        let mut fresh: Bb = 0;
        for e in 0..n {
            if layer[e] != u8::MAX || q.fate[e] == Fate::Stay {
                continue;
            }
            let (kl, un) = modes(&root.base, q.fate[e], root.enemies[e].cell);
            if removable_in(root, q, e, dead, stay_occ, kl, un, win_only) {
                layer[e] = k;
                fresh |= bit(root.enemies[e].cell);
            }
        }
        if fresh == 0 {
            break;
        }
        dead |= fresh;
    }
    (layer, dead)
}

pub fn layers(root: &Root, q: &Query) -> (Vec<u8>, Bb) {
    layers_in(root, q, false)
}

// ── Rejections ───────────────────────────────────────────────────────────────

/// Simple augmenting-path max flow on a small dense-ish graph (adjacency lists with residual capacities).
struct Flow {
    head: Vec<Vec<usize>>,
    to: Vec<usize>,
    cap: Vec<u32>,
}

impl Flow {
    fn new(n: usize) -> Flow {
        Flow { head: vec![Vec::new(); n], to: Vec::new(), cap: Vec::new() }
    }
    fn add(&mut self, a: usize, b: usize, c: u32) {
        self.head[a].push(self.to.len());
        self.to.push(b);
        self.cap.push(c);
        self.head[b].push(self.to.len());
        self.to.push(a);
        self.cap.push(0);
    }
    /// Max flow from `s` to `t`; afterwards `reach_from(s)` is a minimum cut's source side.
    fn run(&mut self, s: usize, t: usize) -> u32 {
        let mut total = 0;
        // every augmentation carries at least one unit out of the source
        let out: u32 = self.head[s].iter().map(|&ei| self.cap[ei]).sum();
        for _ in 0..=out {
            let mut prev = vec![usize::MAX; self.head.len()];
            prev[s] = usize::MAX - 1;
            let mut queue = std::collections::VecDeque::from([s]);
            while let Some(x) = queue.pop_front() {
                if x == t {
                    break;
                }
                for &ei in &self.head[x] {
                    let y = self.to[ei];
                    if self.cap[ei] > 0 && prev[y] == usize::MAX {
                        prev[y] = ei;
                        queue.push_back(y);
                    }
                }
            }
            if prev[t] == usize::MAX {
                return total;
            }
            // bottleneck
            let mut b = u32::MAX;
            let mut y = t;
            while y != s {
                let ei = prev[y];
                b = b.min(self.cap[ei]);
                y = self.to[ei ^ 1];
            }
            let mut y = t;
            while y != s {
                let ei = prev[y];
                self.cap[ei] -= b;
                self.cap[ei ^ 1] += b;
                y = self.to[ei ^ 1];
            }
            total += b;
        }
        total
    }
    fn reach_from(&self, s: usize) -> Vec<bool> {
        let mut seen = vec![false; self.head.len()];
        seen[s] = true;
        let mut stack = vec![s];
        while let Some(x) = stack.pop() {
            for &ei in &self.head[x] {
                let y = self.to[ei];
                if self.cap[ei] > 0 && !seen[y] {
                    seen[y] = true;
                    stack.push(y);
                }
            }
        }
        seen
    }
}

/// The relaxed slots of target `e`: friends that could attack it usefully from a hex next to it, with every
/// non-staying enemy (`removable_bb`) gone. Returns (friend, hex, damage or 1 for an unsummon).
#[allow(clippy::too_many_arguments)]
fn relaxed_slots_in(
    root: &Root,
    q: &Query,
    e: usize,
    mode: Mode,
    open_bb: Bb,
    stays: Bb,
    occ: Option<&OccView>,
    win_only: bool,
    out: &mut Vec<(usize, u8, u32)>,
) {
    out.clear();
    let en = root.enemies[e];
    let en_need = need(&root.base, en.cell);
    let committed = committed_all_bb(q);
    let committed_stay = committed_stay_bb(root, q);
    let blk_h = if win_only { committed_stay } else { committed };
    for &slot in &root.eslots[e] {
        let h = slot.h;
        if has(stays, h) {
            continue;
        }
        let d = match mode {
            Mode::Kill => slot.kd(),
            Mode::Unsummon => u32::from(slot.un()),
            Mode::Either if slot.un() => en_need,
            Mode::Either => slot.kd(),
        };
        if d == 0 {
            continue;
        }
        let f = slot.f as usize;
        if let DestCommit::At(dst) = q.dest[f] {
            if dst != h && !(win_only && slot.is_orig()) {
                continue;
            }
        }
        if !slot.is_free()
            && (open_bb == 0
                || !root.reach[f][slot.di as usize]
                    .blockers
                    .iter()
                    .any(|&b| b & !open_bb == 0))
        {
            continue;
        }
        // (2026-11-15) with the occupancy fixpoint: the path opened by removals possible before `f` moves, and the
        // friend on `h` (not `f`) able to leave
        if let Some(o) = occ {
            let g = root.friend_at[h as usize];
            if g != u8::MAX && g as usize != f && !o.has_left(g as usize) {
                continue;
            }
            if !slot.is_free() {
                let open = o.open(root, f, h);
                if open == 0
                    || !root.reach[f][slot.di as usize]
                        .blockers
                        .iter()
                        .any(|&b| b & !open == 0)
                {
                    continue;
                }
            }
        }
        // committed stayers permanently block `h`; committed movers only block non-exilable friends (when !win_only)
        if can_exile_f(root, q, f) {
            if has(committed_stay, h) {
                continue;
            }
        } else if has(blk_h, h) && q.dest[f] != DestCommit::At(h) && !(win_only && slot.is_orig()) {
            continue;
        }
        out.push((f, h, d));
    }
}

fn relaxed_slots(root: &Root, q: &Query, e: usize, mode: Mode, open_bb: Bb, stays: Bb, occ: Option<&OccView>, out: &mut Vec<(usize, u8, u32)>) {
    relaxed_slots_in(root, q, e, mode, open_bb, stays, occ, false, out);
}

/// Necessary conditions for removing all of `targets`: non-exilable attackers go through
/// `hex_in -> hex_out(cap) -> target`, while exilable attackers bypass the hex gate
/// (`friend -> target`) because they can relay through shared hexes. For multi-attackers
/// (`flurry`, `k*`), single-hex capacities `c_{f,h} = min(cap_f, targets_in_range(f, h))`
/// and `c_f = max_h c_{f,h}` preserve the single-hex-per-attacker rule cleanly.
fn deficiency_in(root: &Root, q: &Query, targets: &[(usize, Mode)], open_bb: Bb, occ: Option<&OccView>, win_only: bool) -> Option<Reason> {
    if targets.is_empty() {
        return None;
    }
    let stays = stay_bb(root, q);
    let nf = root.friends.len();
    let nt = targets.len();
    let can_ex: Vec<bool> = (0..nf).map(|f| can_exile_f(root, q, f)).collect();
    let mut demand = 0u32;
    let mut slots = Vec::new();
    // damage bound bookkeeping: per target, per friend its best damage
    let mut best: Vec<Vec<(usize, u32)>> = Vec::with_capacity(nt);
    // per target: its fewest attackers and its slots (for flow graph & cover certificate)
    let mut ms: Vec<u32> = Vec::with_capacity(nt);
    let mut tslots: Vec<Vec<(usize, u8)>> = Vec::with_capacity(nt);
    let mut friend_seen = vec![false; nf];
    for &(e, mode) in targets {
        relaxed_slots_in(root, q, e, mode, open_bb, stays, occ, win_only, &mut slots);
        // the fewest attackers: best damage per distinct friend, largest first
        let mut per_friend: Vec<(usize, u32)> = Vec::new();
        for &(f, _, d) in &slots {
            friend_seen[f] = true;
            match per_friend.iter_mut().find(|(g, _)| *g == f) {
                Some(x) => x.1 = x.1.max(d),
                None => per_friend.push((f, d)),
            }
        }
        let mut ds: Vec<u32> = per_friend.iter().map(|x| x.1).collect();
        ds.sort_unstable_by(|a, b| b.cmp(a));
        let hexes: Bb = slots.iter().fold(0, |b, s| b | bit(s.1));
        let any_exile = slots.iter().any(|&(f, _, _)| can_ex[f]);
        let need_e = match mode {
            Mode::Kill | Mode::Either => need(&root.base, root.enemies[e].cell),
            Mode::Unsummon => 1,
        };
        let mut m = 0u32;
        let mut acc = 0u32;
        for &d in &ds {
            if acc >= need_e {
                break;
            }
            acc += d;
            m += 1;
        }
        if acc < need_e || (!any_exile && m > hexes.count_ones()) {
            return Some(Reason::Deficient(vec![e]));
        }
        demand += m;
        ms.push(m);
        tslots.push(slots.iter().map(|s| (s.0, s.1)).collect());
        best.push(per_friend);
    }
    // Per-friend and per-(friend, hex) capacities under the single-hex multi-target rule.
    let mut c_f: Vec<u32> = vec![0; nf];
    let mut multi_fh_cnt: Vec<[u8; NUM_CELLS]> = Vec::new();
    let mut multi_slot_idx: Vec<usize> = Vec::new();
    let has_multi_here = root.multi_mask != 0
        && (0..nf).any(|f| friend_seen[f] && has(root.multi_mask, f as u8));
    if has_multi_here {
        multi_slot_idx.resize(nf, usize::MAX);
        for f in 0..nf {
            if friend_seen[f] && has(root.multi_mask, f as u8) {
                multi_slot_idx[f] = multi_fh_cnt.len();
                multi_fh_cnt.push([0u8; NUM_CELLS]);
            }
        }
        for ts in &tslots {
            for &(f, h) in ts {
                let mi = multi_slot_idx[f];
                if mi != usize::MAX {
                    multi_fh_cnt[mi][h as usize] = multi_fh_cnt[mi][h as usize].saturating_add(1);
                }
            }
        }
        for f in 0..nf {
            if !friend_seen[f] {
                continue;
            }
            let mi = multi_slot_idx[f];
            if mi != usize::MAX {
                let cap_f = u32::from(root.friend_multi_cap[f]);
                let mut best_c = 0u32;
                for &cnt in &multi_fh_cnt[mi] {
                    if cnt > 0 {
                        best_c = best_c.max(cap_f.min(u32::from(cnt)));
                    }
                }
                c_f[f] = best_c;
            } else {
                c_f[f] = 1;
            }
        }
    } else {
        for f in 0..nf {
            if friend_seen[f] {
                c_f[f] = 1;
            }
        }
    }
    let any_multi_cap_gt1 = has_multi_here && c_f.iter().any(|&c| c > 1);
    // node ids: 0 source, 1 sink, friends 2.., hex_in, targets, hex_out (gate)
    let hex_base = 2 + nf;
    let tgt_base = hex_base + NUM_CELLS;
    let gate_base = tgt_base + nt;
    let mut h2 = Flow::new(gate_base + NUM_CELLS);
    let mut hex_gate_cap = [0u32; NUM_CELLS];
    let mut fh_seen: HashSet<(usize, u8)> = HashSet::new();
    let mut ft_seen: HashSet<(usize, usize)> = HashSet::new();
    for f in 0..nf {
        if c_f[f] > 0 {
            h2.add(0, 2 + f, c_f[f]);
        }
    }
    for (ti, ts) in tslots.iter().enumerate() {
        h2.add(tgt_base + ti, 1, ms[ti]);
        let mut non_ex_hexes: Bb = 0;
        for &(f, h) in ts {
            if can_ex[f] {
                if ft_seen.insert((f, ti)) {
                    h2.add(2 + f, tgt_base + ti, 1);
                }
            } else {
                non_ex_hexes |= bit(h);
                let cfh = if has_multi_here && multi_slot_idx[f] != usize::MAX {
                    let cnt = u32::from(multi_fh_cnt[multi_slot_idx[f]][h as usize]);
                    u32::from(root.friend_multi_cap[f]).min(cnt)
                } else {
                    1
                };
                if cfh > hex_gate_cap[h as usize] {
                    hex_gate_cap[h as usize] = cfh;
                }
                if fh_seen.insert((f, h)) {
                    h2.add(2 + f, hex_base + h as usize, cfh);
                }
            }
        }
        for h in cells(non_ex_hexes) {
            h2.add(gate_base + h as usize, tgt_base + ti, 1);
        }
    }
    for h in 0..NUM_CELLS {
        if hex_gate_cap[h] > 0 {
            h2.add(hex_base + h, gate_base + h, hex_gate_cap[h]);
        }
    }
    let v = h2.run(0, 1);
    if v < demand {
        let side = h2.reach_from(0);
        let tset: Vec<usize> = (0..nt).filter(|&ti| !side[tgt_base + ti]).collect();
        if any_multi_cap_gt1 {
            debug_assert!(!tset.is_empty(), "min-cut with v < demand must leave a target on sink side");
            return Some(Reason::Deficient(tset.iter().map(|&ti| targets[ti].0).collect()));
        }
        let mut a = vec![false; nf];
        for f in 0..nf {
            if friend_seen[f] && !side[2 + f] {
                a[f] = true;
            }
        }
        for &(f, h) in &fh_seen {
            if side[2 + f] && !side[hex_base + h as usize] {
                a[f] = true;
            }
        }
        for &(f, ti) in &ft_seen {
            if side[2 + f] && !side[tgt_base + ti] {
                a[f] = true;
            }
        }
        let mut b: Bb = 0;
        for h in 0..NUM_CELLS {
            if hex_gate_cap[h] > 0 && side[hex_base + h] && !side[gate_base + h] {
                b |= bit(h as u8);
            }
        }
        for &ti in &tset {
            for &(f, h) in &tslots[ti] {
                if !can_ex[f] && side[gate_base + h as usize] {
                    b |= bit(h);
                }
            }
        }
        let covered = tset
            .iter()
            .all(|&ti| tslots[ti].iter().all(|&(f, h)| a[f] || (!can_ex[f] && has(b, h))));
        let lhs: u32 = tset.iter().map(|&ti| ms[ti]).sum();
        let rhs = a.iter().filter(|&&x| x).count() as u32 + b.count_ones();
        if covered && lhs > rhs {
            return Some(Reason::Deficient(tset.iter().map(|&ti| targets[ti].0).collect()));
        }
        debug_assert!(false, "a minimum cut without a cover certificate");
    }
    // damage bound over connected groups (targets sharing a possible attacker)
    let mut comp: Vec<usize> = (0..nt).collect();
    fn find(c: &mut Vec<usize>, x: usize) -> usize {
        let mut r = x;
        while c[r] != r {
            r = c[r];
        }
        let mut y = x;
        while c[y] != r {
            let z = c[y];
            c[y] = r;
            y = z;
        }
        r
    }
    for a in 0..nt {
        for b in a + 1..nt {
            if best[a].iter().any(|(f, _)| best[b].iter().any(|(g, _)| g == f)) {
                let (ra, rb) = (find(&mut comp, a), find(&mut comp, b));
                comp[ra] = rb;
            }
        }
    }
    for r in 0..nt {
        if find(&mut comp, r) != r {
            continue;
        }
        let members: Vec<usize> = (0..nt).filter(|&x| find(&mut comp, x) == r).collect();
        let needed: u32 = members
            .iter()
            .map(|&ti| match targets[ti].1 {
                Mode::Kill | Mode::Either => need(&root.base, root.enemies[targets[ti].0].cell),
                Mode::Unsummon => 1,
            })
            .sum();
        let mut fb: Vec<(usize, u32)> = Vec::new();
        for &ti in &members {
            for &(f, d) in &best[ti] {
                match fb.iter_mut().find(|(g, _)| *g == f) {
                    Some(x) => x.1 = x.1.max(d),
                    None => fb.push((f, d)),
                }
            }
        }
        let supply: u32 = if !any_multi_cap_gt1 || members.len() <= 1 {
            fb.iter().map(|x| x.1).sum()
        } else {
            fb.iter()
                .map(|&(f, max_d)| {
                    if !has(root.multi_mask, f as u8) || c_f[f] <= 1 {
                        return max_d;
                    }
                    // Check whether `f` can actually hit >= 2 targets in `members` from a single hex.
                    let mut once_h: Bb = 0;
                    let mut overlaps_in_comp = false;
                    for &ti in &members {
                        let mut cur_h: Bb = 0;
                        for &(sf, h) in &tslots[ti] {
                            if sf == f {
                                cur_h |= bit(h);
                            }
                        }
                        if once_h & cur_h != 0 {
                            overlaps_in_comp = true;
                            break;
                        }
                        once_h |= cur_h;
                    }
                    if !overlaps_in_comp {
                        return max_d;
                    }
                    let cap_f = u32::from(root.friend_multi_cap[f]);
                    if !has(root.friend_is_unsummon, f as u8) {
                        // Flurry numeric attacker: total damage across the entire component is `rem_dmg`.
                        cap_f
                    } else {
                        // Unsummon(k): `k * max_{e in comp hit by f} single_star_val(e)`.
                        let mut max_star = 0u32;
                        for &ti in &members {
                            if !best[ti].iter().any(|&(g, _)| g == f) {
                                continue;
                            }
                            let (e, mode) = targets[ti];
                            let pers = root.base.effective_persistent_at(root.enemies[e].cell);
                            let sv = match mode {
                                Mode::Unsummon => 1,
                                Mode::Kill => u32::from(pers),
                                Mode::Either => {
                                    if pers {
                                        1
                                    } else {
                                        need(&root.base, root.enemies[e].cell)
                                    }
                                }
                            };
                            max_star = max_star.max(sv);
                        }
                        cap_f * max_star
                    }
                })
                .sum()
        };
        if supply < needed {
            return Some(Reason::Hall(members.iter().map(|&ti| targets[ti].0).collect()));
        }
    }
    None
}

fn deficiency(root: &Root, q: &Query, targets: &[(usize, Mode)], open_bb: Bb, occ: Option<&OccView>) -> Option<Reason> {
    deficiency_in(root, q, targets, open_bb, occ, false)
}

// ── Construction ─────────────────────────────────────────────────────────────

/// The back-deduced plan before scheduling (flat representation with multi-attacker support).
#[derive(Clone)]
struct Draft {
    /// Per friend: its operating/final hex (`NO_CELL`: not placed yet).
    fin: [u8; NUM_CELLS],
    /// Bitmask of friends exiled after their attack (or immediately if non-attacker).
    exiled: u128,
    /// Per friend (`len = nf`): bitmask of enemy indices it attacks (`0`: none), pooled in `AssignScratch`.
    attack_mask: Vec<u128>,
    /// Per friend: remaining attack capacity (`friend_multi_cap[f]` initially).
    rem_cap: [u8; NUM_CELLS],
    /// Planned capacity spends `(f, e, spend)` for multi-attackers (`friend_multi_cap[f] > 1`).
    attack_spends: Vec<(u8, u8, u8)>,
    /// Per enemy: removed mode (`0`: none, `1`: Kill, `2`: Unsummon, `3`: Either).
    removed: [u8; NUM_CELLS],
    /// Bitboard of enemy cells marked removed (`removed[e] != 0`), maintained incrementally in O(1).
    removed_bb: Bb,
    /// Hexes some non-exiled friend ends on.
    taken: Bb,
    /// Hexes some non-exilable (`!can_exile_f`) friend ends on.
    perm_taken: Bb,
    /// Currently non-exiled exilable occupant of each hex (`u8::MAX`: none), promotable to exiled.
    ex_occupant: [u8; NUM_CELLS],
    /// Hexes transiently visited by an exiled relay mover (`is_exiled(r) && fin_of(r) == Some(h) && h != orig(r)`).
    relay_hexes: Bb,
    /// The dependency graph over events: node `e < ne` is enemy `e`'s removal, node `ne + f` friend `f`'s move;
    /// `deps[v]` is `(hard_mask, soft_mask)` of events that must happen before `v`. Every choice keeps it acyclic.
    deps: Vec<(u128, u128)>,
}

impl Draft {
    #[inline]
    fn new(ne: usize, nf: usize, multi_cap: &[u8]) -> Self {
        let mut rem_cap = [1u8; NUM_CELLS];
        for f in 0..nf.min(NUM_CELLS) {
            rem_cap[f] = multi_cap[f];
        }
        Self {
            fin: [NO_CELL; NUM_CELLS],
            exiled: 0,
            attack_mask: vec![0; nf],
            rem_cap,
            attack_spends: Vec::new(),
            removed: [0; NUM_CELLS],
            removed_bb: 0,
            taken: 0,
            perm_taken: 0,
            ex_occupant: [u8::MAX; NUM_CELLS],
            relay_hexes: 0,
            deps: vec![(0, 0); ne + nf],
        }
    }

    #[inline]
    fn fin_of(&self, f: usize) -> Option<u8> {
        let c = self.fin[f];
        (c != NO_CELL).then_some(c)
    }

    #[inline]
    fn is_exiled(&self, f: usize) -> bool {
        has(self.exiled, f as u8)
    }

    #[inline]
    fn set_exiled(&mut self, f: usize) {
        self.exiled |= bit(f as u8);
    }

    #[inline]
    fn has_attack(&self, f: usize) -> bool {
        self.attack_mask[f] != 0
    }

    #[inline]
    fn attacks_enemy(&self, f: usize, e: usize) -> bool {
        has(self.attack_mask[f], e as u8)
    }

    #[inline]
    fn spend_on(&self, f: usize, e: usize) -> u8 {
        self.attack_spends
            .iter()
            .find(|&&(ff, ee, _)| ff as usize == f && ee as usize == e)
            .map_or(0, |&(_, _, sp)| sp)
    }

    #[inline]
    fn removed_of(&self, e: usize) -> Option<Mode> {
        match self.removed[e] {
            1 => Some(Mode::Kill),
            2 => Some(Mode::Unsummon),
            3 => Some(Mode::Either),
            _ => None,
        }
    }

    #[inline]
    fn set_removed(&mut self, e: usize, e_cell: u8, m: Mode) {
        self.removed[e] = match m {
            Mode::Kill => 1,
            Mode::Unsummon => 2,
            Mode::Either => 3,
        };
        self.removed_bb |= bit(e_cell);
    }
}

/// Whether event `from` (transitively) needs event `to` first; with `hard`, along a path with a non-soft edge.
fn reach_impl(d: &Draft, from: usize, to: usize, hard: bool) -> bool {
    if from == to && !hard {
        return true;
    }
    if !hard {
        let mut seen: u128 = bit(from as u8);
        let mut front: u128 = seen;
        while front != 0 {
            let mut next: u128 = 0;
            let mut fr = front;
            while fr != 0 {
                let y = fr.trailing_zeros() as usize;
                fr &= fr - 1;
                let (hd, sf) = d.deps[y];
                next |= hd | sf;
            }
            if has(next, to as u8) {
                return true;
            }
            front = next & !seen;
            seen |= next;
        }
        return false;
    }
    let mut seen0: u128 = bit(from as u8);
    let mut seen1: u128 = 0;
    let mut front0: u128 = seen0;
    let mut front1: u128 = 0;
    while (front0 | front1) != 0 {
        let mut next0: u128 = 0;
        let mut next1: u128 = 0;
        let mut f0 = front0;
        while f0 != 0 {
            let y = f0.trailing_zeros() as usize;
            f0 &= f0 - 1;
            let (hd, sf) = d.deps[y];
            next1 |= hd;
            next0 |= sf;
        }
        let mut f1 = front1;
        while f1 != 0 {
            let y = f1.trailing_zeros() as usize;
            f1 &= f1 - 1;
            let (hd, sf) = d.deps[y];
            next1 |= hd | sf;
        }
        if has(next1, to as u8) {
            return true;
        }
        front0 = next0 & !seen0;
        front1 = next1 & !seen1;
        seen0 |= next0;
        seen1 |= next1;
    }
    false
}

fn reaches(d: &Draft, from: usize, to: usize) -> bool {
    reach_impl(d, from, to, false)
}

fn reaches_hard(d: &Draft, from: usize, to: usize) -> bool {
    reach_impl(d, from, to, true)
}

/// Whether giving friend `f`'s move the needs `(need_hard, need_soft)` (and, with `for_e`, making removal `for_e`
/// wait for the move) keeps every cycle soft.
fn acyclic_with(d: &Draft, ne: usize, f: usize, need: (u128, u128), for_e: Option<usize>) -> bool {
    let mf = ne + f;
    let mut hd = need.0;
    while hd != 0 {
        let x = hd.trailing_zeros() as usize;
        hd &= hd - 1;
        if for_e.is_some_and(|e| reaches(d, x, e)) || reaches(d, x, mf) {
            return false;
        }
    }
    let mut sf = need.1 & !need.0;
    while sf != 0 {
        let x = sf.trailing_zeros() as usize;
        sf &= sf - 1;
        if for_e.is_some_and(|e| reaches(d, x, e)) || reaches_hard(d, x, mf) {
            return false;
        }
    }
    true
}

/// The events a move of friend `f` to `h` along a path with blockers `b` waits for as `(hard_mask, soft_mask)`:
/// those removals (hard), and the departure of a different friend standing on `h` (soft).
#[inline]
fn move_needs_mask(root: &Root, f: usize, h: u8, b: Bb) -> (u128, u128) {
    let ne = root.enemies.len();
    let mut hard: u128 = 0;
    for c in cells(b) {
        hard |= bit(root.enemy_at[c as usize]);
    }
    let g = root.friend_at[h as usize];
    let soft = if g != u8::MAX && g as usize != f {
        bit((ne + g as usize) as u8)
    } else {
        0
    };
    (hard, soft)
}

fn mode_for(root: &Root, q: &Query, e: usize, layer_dead: Bb) -> Option<Mode> {
    let e_cell = root.enemies[e].cell;
    match q.fate[e] {
        Fate::Kill => Some(Mode::Kill),
        Fate::Unsummon => Some(Mode::Unsummon),
        Fate::Stay => None,
        Fate::Open => {
            if removable(root, q, e, layer_dead, true, false) {
                Some(Mode::Kill)
            } else if root.base.can_enemy_have_unsummon_fate(e_cell) {
                Some(Mode::Unsummon)
            } else {
                Some(Mode::Kill)
            }
        }
    }
}

/// (friend, hex it attacks from, damage or 1 for an unsummon, the blockers its path there needs removed)
type Slot = (usize, u8, u32, Bb);

#[inline]
fn need_of(root: &Root, e: usize, mode: Mode) -> u32 {
    match mode {
        Mode::Kill | Mode::Either => root.enemy_need[e],
        Mode::Unsummon => 1,
    }
}

/// Hexes permanently occupied by non-exilable stayers or non-exilable mover cycles in `d`
/// (hoisted out of [`slots_for`] into [`assign`]).
fn draft_perm_staying_taken(root: &Root, d: &Draft, can_ex: u128) -> Bb {
    let nf = root.friends.len();
    let mut perm_staying_taken: Bb = 0;
    for (g, fr) in root.friends.iter().enumerate() {
        if !d.is_exiled(g) && !has(can_ex, g as u8) && d.fin[g] == fr.cell {
            perm_staying_taken |= bit(fr.cell);
        }
    }
    // Hexes belonging to a cycle of non-exilable movers are never empty during the turn
    // (a cycle swaps atomically), so an exilable relay cannot transiently occupy them either.
    for (g, fr) in root.friends.iter().enumerate() {
        if d.is_exiled(g) || has(can_ex, g as u8) {
            continue;
        }
        let Some(mut cur) = d.fin_of(g) else { continue };
        if cur == fr.cell || has(perm_staying_taken, fr.cell) {
            continue;
        }
        let mut cyc = bit(fr.cell);
        for _ in 0..nf {
            if cur == fr.cell {
                perm_staying_taken |= cyc;
                break;
            }
            if (cur as usize) >= NUM_CELLS || has(cyc, cur) {
                break;
            }
            let next_f = root.friend_at[cur as usize];
            if next_f == u8::MAX || d.is_exiled(next_f as usize) || has(can_ex, next_f) {
                break;
            }
            let Some(next_c) = d.fin_of(next_f as usize) else { break };
            cyc |= bit(cur);
            cur = next_c;
        }
    }
    perm_staying_taken
}

/// The ways a free friend could attack target `e` from a free hex next to it, through paths whose blockers are all
/// in strictly lower layers (so removable before) and none must stay.
#[allow(clippy::too_many_arguments)]
fn slots_for(
    root: &Root,
    q: &Query,
    d: &Draft,
    stays: Bb,
    layer: &[u8],
    e: usize,
    win_only: bool,
    rb: Bb,
    can_ex: u128,
    perm_staying_taken: Bb,
    out: &mut Vec<Slot>,
    good_b: &mut Vec<Bb>,
) {
    out.clear();
    let mode = d.removed_of(e).unwrap();
    let ne = root.enemies.len();
    let nf = root.friends.len();
    for &slot in &root.eslots[e] {
        let h = slot.h;
        if has(stays, h) {
            continue;
        }
        let f = slot.f as usize;
        if d.rem_cap[f] == 0 || d.attacks_enemy(f, e) {
            continue;
        }
        let already_placed = d.has_attack(f);
        let is_orig = slot.is_orig();
        if let DestCommit::At(dst) = q.dest[f] {
            if dst != h && !(win_only && is_orig) {
                continue;
            }
        }
        if d.fin[f] != NO_CELL && d.fin[f] != h {
            continue;
        }
        let dmg = match mode {
            Mode::Kill | Mode::Either => {
                let kd = slot.kd();
                if kd == 0 {
                    0
                } else if root.friend_multi_cap[f] > 1 {
                    u32::from(d.rem_cap[f])
                } else {
                    kd
                }
            }
            Mode::Unsummon => u32::from(slot.un()),
        };
        if dmg == 0 {
            continue;
        }
        let f_ex = has(can_ex, slot.f);
        let moving = !is_orig;
        if already_placed {
            // Multi-attacker already placed on `d.fin[f] == h`: its move and path blockers are already committed.
            if moving && reaches(d, ne + f, e) {
                continue;
            }
            out.push((f, h, dmg, 0));
            continue;
        }
        if f_ex {
            if has(perm_staying_taken, h) {
                continue;
            }
        } else {
            if has(d.perm_taken, h) && d.fin[f] != h {
                continue;
            }
            if !moving && (has(d.relay_hexes, h) || (d.ex_occupant[h as usize] != u8::MAX && d.ex_occupant[h as usize] as usize != f)) {
                continue;
            }
        }
        // Non-exilable permanent mover already placed on `h` (if `f_ex` will relay before it).
        let perm_occ: Option<usize> = if f_ex && has(d.perm_taken, h) {
            (0..nf).find(|&p| !d.is_exiled(p) && !has(can_ex, p as u8) && d.fin[p] == h && root.friends[p].cell != h)
        } else {
            None
        };
        // Precompute extra non-exilable relay hard dependencies on `h` once per slot.
        let mut extra_hard: u128 = 0;
        if moving && !f_ex {
            let g = d.ex_occupant[h as usize];
            if g != u8::MAX && g as usize != f && root.friends[g as usize].cell != h {
                extra_hard |= bit((ne + g as usize) as u8);
            }
            if has(d.relay_hexes, h) {
                for r in 0..nf {
                    if d.is_exiled(r) && d.fin[r] == h && root.friends[r].cell != h {
                        extra_hard |= bit((ne + r) as u8);
                    }
                }
            }
        }
        // Every blocker removable, and nothing the move waits for needing `e` gone first (acyclic).
        if slot.is_free() {
            if moving {
                let (nh, ns) = move_needs_mask(root, f, h, 0);
                let need_mask = (nh | extra_hard, ns);
                if !acyclic_with(d, ne, f, need_mask, Some(e)) {
                    continue;
                }
                if let Some(p) = perm_occ {
                    let mut all_n = need_mask.0 | need_mask.1;
                    let mut hit = false;
                    while all_n != 0 {
                        let x = all_n.trailing_zeros() as usize;
                        all_n &= all_n - 1;
                        if reaches(d, x, ne + p) {
                            hit = true;
                            break;
                        }
                    }
                    if hit {
                        continue;
                    }
                }
            }
            out.push((f, h, dmg, 0));
            continue;
        }
        good_b.clear();
        for &b in &root.reach[f][slot.di as usize].blockers {
            if b & stays != 0 || cells(b).any(|c| layer[root.enemy_at[c as usize] as usize] == u8::MAX) {
                continue;
            }
            if moving {
                let (nh, ns) = move_needs_mask(root, f, h, b);
                let need_mask = (nh | extra_hard, ns);
                if !acyclic_with(d, ne, f, need_mask, Some(e)) {
                    continue;
                }
                if let Some(p) = perm_occ {
                    let mut all_n = need_mask.0 | need_mask.1;
                    let mut hit = false;
                    while all_n != 0 {
                        let x = all_n.trailing_zeros() as usize;
                        all_n &= all_n - 1;
                        if reaches(d, x, ne + p) {
                            hit = true;
                            break;
                        }
                    }
                    if hit {
                        continue;
                    }
                }
            }
            good_b.push(b);
        }
        if good_b.is_empty() {
            continue;
        }
        good_b.sort_unstable_by_key(|&b| ((b & !rb).count_ones(), b.count_ones()));
        if good_b[0] == 0 {
            out.push((f, h, dmg, 0));
        } else {
            for &b in good_b.iter().take(2) {
                out.push((f, h, dmg, b));
            }
        }
    }
}

/// Group choices tried in all (the search over attacking groups is depth-first with this many nodes at most, so a
/// decision is polynomial whatever the position).
const ASSIGN_BUDGET: u32 = 256;
/// Groups tried per target.
const GROUPS_PER_TARGET: usize = 6;
/// Widened group cap for complete specifications (all fates and moves decided).
const COMPLETE_GROUPS_PER_TARGET: usize = 16;

/// Candidate attacking groups for a target needing `need_e` from `slots`, best first: ranked by
/// `(new_blockers, relays, uses, len, excess)` so zero-blocker exile relays outrank blocker-pulling groups.
const ASSIGN_POOL_CAP: usize = 64;

type FoundSpan = (u32, u32, usize, usize, u32, u128, Bb, usize, usize);

/// Panic-proof, re-entrancy-safe thread-local scratch & `Vec` pool for `legal::assign` / `groups`.
struct AssignScratch {
    slots_buf: Vec<Slot>,
    target_spans: Vec<(usize, usize, usize)>,
    chosen_slots: Vec<Slot>,
    singles: Vec<Slot>,
    cand: Vec<Slot>,
    cur: Vec<Slot>,
    good_b: Vec<Bb>,
    found: Vec<FoundSpan>,
    found_slots: Vec<Slot>,
    seen: HashSet<(u128, Bb)>,
    skipped: Vec<(usize, usize)>,
    frame_slots: Vec<Slot>,
    frame_spans: Vec<(usize, usize)>,
    ordered_group: Vec<Slot>,
    work_pool: Vec<Vec<usize>>,
    atk_mask_pool: Vec<Vec<u128>>,
    deps_pool: Vec<Vec<(u128, u128)>>,
    spends_pool: Vec<Vec<(u8, u8, u8)>>,
}

impl AssignScratch {
    fn new() -> Self {
        Self {
            slots_buf: Vec::new(),
            target_spans: Vec::new(),
            chosen_slots: Vec::new(),
            singles: Vec::new(),
            cand: Vec::new(),
            cur: Vec::new(),
            good_b: Vec::new(),
            found: Vec::new(),
            found_slots: Vec::new(),
            seen: HashSet::new(),
            skipped: Vec::new(),
            frame_slots: Vec::new(),
            frame_spans: Vec::new(),
            ordered_group: Vec::new(),
            work_pool: Vec::new(),
            atk_mask_pool: Vec::new(),
            deps_pool: Vec::new(),
            spends_pool: Vec::new(),
        }
    }

    #[inline]
    fn reset_frames(&mut self) {
        self.frame_slots.clear();
        self.frame_spans.clear();
    }

    #[inline]
    fn clone_work(&mut self, work: &[usize]) -> Vec<usize> {
        let mut v = self.work_pool.pop().unwrap_or_default();
        v.clear();
        v.extend_from_slice(work);
        v
    }

    #[inline]
    fn recycle_work(&mut self, mut v: Vec<usize>) {
        if self.work_pool.len() < ASSIGN_POOL_CAP {
            v.clear();
            self.work_pool.push(v);
        }
    }

    #[inline]
    fn clone_draft(&mut self, d: &Draft) -> Draft {
        let mut attack_mask = self.atk_mask_pool.pop().unwrap_or_default();
        attack_mask.clear();
        attack_mask.extend_from_slice(&d.attack_mask);
        let mut deps = self.deps_pool.pop().unwrap_or_default();
        deps.clear();
        deps.extend_from_slice(&d.deps);
        let mut attack_spends = self.spends_pool.pop().unwrap_or_default();
        attack_spends.clear();
        if !d.attack_spends.is_empty() {
            attack_spends.extend_from_slice(&d.attack_spends);
        }
        Draft {
            fin: d.fin,
            exiled: d.exiled,
            attack_mask,
            rem_cap: d.rem_cap,
            attack_spends,
            removed: d.removed,
            removed_bb: d.removed_bb,
            taken: d.taken,
            perm_taken: d.perm_taken,
            ex_occupant: d.ex_occupant,
            relay_hexes: d.relay_hexes,
            deps,
        }
    }

    #[inline]
    fn recycle_draft(&mut self, mut d: Draft) {
        if self.atk_mask_pool.len() < ASSIGN_POOL_CAP {
            d.attack_mask.clear();
            self.atk_mask_pool.push(d.attack_mask);
        }
        if self.deps_pool.len() < ASSIGN_POOL_CAP {
            d.deps.clear();
            self.deps_pool.push(d.deps);
        }
        if d.attack_spends.capacity() > 0 && self.spends_pool.len() < ASSIGN_POOL_CAP {
            d.attack_spends.clear();
            self.spends_pool.push(d.attack_spends);
        }
    }
}

thread_local! {
    static ASSIGN_SCRATCH: RefCell<AssignScratch> = RefCell::new(AssignScratch::new());
}

/// Pooled version of `groups` appending selected attacking groups directly into `scratch.frame_slots` /
/// `scratch.frame_spans` and returning the number of groups pushed (bit-exact with original `groups`).
#[allow(clippy::too_many_arguments)]
fn groups_into(
    need_e: u32,
    rb: Bb,
    can_exile: u128,
    multi_cap: &[u8],
    uses: &[u16; NUM_CELLS],
    max_groups: usize,
    scratch: &mut AssignScratch,
) -> usize {
    scratch.singles.clear();
    for &s in &scratch.chosen_slots {
        if s.2 >= need_e {
            scratch.singles.push(s);
        }
    }
    scratch
        .singles
        .sort_by_key(|s| ((s.3 & !rb).count_ones(), uses[s.0], s.2));
    let is_wide = max_groups > GROUPS_PER_TARGET;
    let has_split_multi = is_wide
        && need_e > 1
        && scratch
            .singles
            .iter()
            .any(|s| multi_cap[s.0] > 1 && uses[s.0] > 0);
    let spans_start = scratch.frame_spans.len();
    let slots_start = scratch.frame_slots.len();
    // Fast path: enough distinct zero-blocker singles already exist (skipped on wide complete specs
    // when an overlapping multi-attacker may need to split with a weaker partner).
    if !has_split_multi {
        let mut zero_seen: u128 = 0;
        let mut zero_count = 0usize;
        for &s in &scratch.singles {
            let blk = s.3 & !rb;
            if blk != 0 {
                break;
            }
            if !has(zero_seen, s.0 as u8) {
                zero_seen |= bit(s.0 as u8);
                let st = scratch.frame_slots.len();
                scratch.frame_slots.push(s);
                scratch.frame_spans.push((st, 1));
                zero_count += 1;
                if zero_count >= max_groups {
                    return zero_count;
                }
            }
        }
        scratch.frame_spans.truncate(spans_start);
        scratch.frame_slots.truncate(slots_start);
    }

    scratch.found.clear();
    scratch.found_slots.clear();
    let single_cap = max_groups.max(16);
    for &s in &scratch.singles {
        let blk = s.3 & !rb;
        let st = scratch.found_slots.len();
        scratch.found_slots.push(s);
        scratch.found.push((
            blk.count_ones(),
            0,
            usize::from(uses[s.0]),
            1,
            s.2 - need_e,
            bit(s.0 as u8),
            blk,
            st,
            1,
        ));
        if scratch.found.len() >= single_cap {
            break;
        }
    }
    // multi-attacker groups: fewest new blockers first, then strongest, then scarcest elsewhere
    scratch.cand.clear();
    for &s in &scratch.chosen_slots {
        if s.2 < need_e {
            scratch.cand.push(s);
        }
    }
    scratch
        .cand
        .sort_by_key(|s| ((s.3 & !rb).count_ones(), Reverse(s.2), uses[s.0]));
    // Allow an overlapping multi-attacker that could solo `need_e` to split the target with a
    // weaker partner so it preserves remaining capacity for another target.
    if need_e > 1 && !scratch.cand.is_empty() {
        let split_singles = if is_wide { max_groups } else { 4 };
        let split_cands = if is_wide { max_groups } else { 6 };
        let n_sing = scratch.singles.len().min(split_singles);
        let n_cand = scratch.cand.len().min(split_cands);
        for si in 0..n_sing {
            let s = scratch.singles[si];
            if multi_cap[s.0] <= 1 || uses[s.0] == 0 {
                continue;
            }
            for ci in 0..n_cand {
                let c = scratch.cand[ci];
                if c.0 == s.0 {
                    continue;
                }
                if !has(can_exile, s.0 as u8) && !has(can_exile, c.0 as u8) && c.1 == s.1 {
                    continue;
                }
                let blk = (s.3 | c.3) & !rb;
                let relays = u32::from(s.1 == c.1);
                let fmask = bit(s.0 as u8) | bit(c.0 as u8);
                let excess = (s.2 + c.2).saturating_sub(need_e);
                let st = scratch.found_slots.len();
                scratch.found_slots.push(s);
                scratch.found_slots.push(c);
                scratch.found.push((
                    blk.count_ones(),
                    relays,
                    usize::from(uses[s.0]) + usize::from(uses[c.0]),
                    2,
                    excess,
                    fmask,
                    blk,
                    st,
                    2,
                ));
            }
        }
    }
    let found_cap = (max_groups * 4).max(32);
    let mut nodes = 0u32;
    #[allow(clippy::too_many_arguments)]
    fn dfs(
        cand: &[Slot],
        i: usize,
        acc: u32,
        need_e: u32,
        cur: &mut Vec<Slot>,
        rb: Bb,
        can_exile: u128,
        uses: &[u16; NUM_CELLS],
        found: &mut Vec<FoundSpan>,
        found_slots: &mut Vec<Slot>,
        found_cap: usize,
        nodes: &mut u32,
    ) {
        *nodes += 1;
        if *nodes > 512 || found.len() >= found_cap {
            return;
        }
        if acc >= need_e {
            let blk = cur.iter().fold(0, |b, s| b | s.3) & !rb;
            let fmask = cur.iter().fold(0u128, |m, s| m | bit(s.0 as u8));
            let mut hmask: Bb = 0;
            let mut relays = 0u32;
            for s in cur.iter() {
                if has(hmask, s.1) {
                    relays += 1;
                }
                hmask |= bit(s.1);
            }
            let st = found_slots.len();
            found_slots.extend_from_slice(cur);
            found.push((
                blk.count_ones(),
                relays,
                cur.iter().map(|s| usize::from(uses[s.0])).sum(),
                cur.len(),
                acc - need_e,
                fmask,
                blk,
                st,
                cur.len(),
            ));
            return;
        }
        let rest: u32 = cand[i..].iter().map(|s| s.2).sum();
        if acc + rest < need_e {
            return;
        }
        for j in i..cand.len() {
            let s = cand[j];
            if cur.iter().any(|t| t.0 == s.0) {
                continue;
            }
            // At most one non-exilable attacker per hex; exilable attackers may relay through shared hexes.
            if !has(can_exile, s.0 as u8)
                && cur.iter().any(|t| t.1 == s.1 && !has(can_exile, t.0 as u8))
            {
                continue;
            }
            cur.push(s);
            dfs(
                cand,
                j + 1,
                acc + s.2,
                need_e,
                cur,
                rb,
                can_exile,
                uses,
                found,
                found_slots,
                found_cap,
                nodes,
            );
            cur.pop();
        }
    }
    scratch.cur.clear();
    dfs(
        &scratch.cand,
        0,
        0,
        need_e,
        &mut scratch.cur,
        rb,
        can_exile,
        uses,
        &mut scratch.found,
        &mut scratch.found_slots,
        found_cap,
        &mut nodes,
    );
    scratch.found.sort_by_key(|x| (x.0, x.1, x.2, x.3, x.4));
    scratch.seen.clear();
    scratch.skipped.clear();
    let mut emitted = 0usize;
    for &(.., fmask, blk, st, len) in &scratch.found {
        if scratch.seen.insert((fmask, blk)) {
            let dst = scratch.frame_slots.len();
            scratch
                .frame_slots
                .extend_from_slice(&scratch.found_slots[st..st + len]);
            scratch.frame_spans.push((dst, len));
            emitted += 1;
            if emitted >= max_groups {
                return emitted;
            }
        } else if scratch.skipped.len() < max_groups {
            scratch.skipped.push((st, len));
        }
    }
    for &(st, len) in &scratch.skipped {
        if emitted >= max_groups {
            break;
        }
        let dst = scratch.frame_slots.len();
        scratch
            .frame_slots
            .extend_from_slice(&scratch.found_slots[st..st + len]);
        scratch.frame_spans.push((dst, len));
        emitted += 1;
    }
    emitted
}

/// Re-entrancy-safe entry point borrowing TLS `ASSIGN_SCRATCH` via `.try_borrow_mut()` with local fallback.
#[allow(clippy::too_many_arguments)]
fn assign_pooled(
    root: &Root,
    q: &Query,
    d: Draft,
    work: Vec<usize>,
    layer: &[u8],
    stays: Bb,
    all_dead: Bb,
    win_only: bool,
    layer_order: bool,
    budget: &mut u32,
) -> Result<Draft, &'static str> {
    let nf = root.friends.len();
    let mut can_ex: u128 = 0;
    for f in 0..nf {
        if can_exile_f(root, q, f) {
            can_ex |= bit(f as u8);
        }
    }
    let is_complete = q.fate.iter().all(|&f| f != Fate::Open)
        && q.dest.iter().all(|&d| d != DestCommit::Open);
    let max_groups = if is_complete {
        COMPLETE_GROUPS_PER_TARGET
    } else {
        GROUPS_PER_TARGET
    };
    ASSIGN_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            guard.reset_frames();
            match assign(
                root,
                q,
                d,
                work,
                layer,
                stays,
                all_dead,
                win_only,
                layer_order,
                can_ex,
                max_groups,
                budget,
                &mut guard,
            ) {
                Ok(done) => Ok(done),
                Err((why, d_back, w_back)) => {
                    guard.recycle_draft(d_back);
                    guard.recycle_work(w_back);
                    Err(why)
                }
            }
        } else {
            let mut local = AssignScratch::new();
            match assign(
                root,
                q,
                d,
                work,
                layer,
                stays,
                all_dead,
                win_only,
                layer_order,
                can_ex,
                max_groups,
                budget,
                &mut local,
            ) {
                Ok(done) => Ok(done),
                Err((why, _, _)) => Err(why),
            }
        }
    })
}

/// Choose attacking groups for every target in `work` (and the blockers they pull in), most constrained target
/// first (least spare damage; `layer_order`: deepest layer first), backtracking over [`groups_into`] within `budget`.
#[allow(clippy::too_many_arguments)]
fn assign(
    root: &Root,
    q: &Query,
    d: Draft,
    mut work: Vec<usize>,
    layer: &[u8],
    stays: Bb,
    all_dead: Bb,
    win_only: bool,
    layer_order: bool,
    can_ex: u128,
    max_groups: usize,
    budget: &mut u32,
    scratch: &mut AssignScratch,
) -> Result<Draft, (&'static str, Draft, Vec<usize>)> {
    if work.is_empty() {
        scratch.recycle_work(work);
        return Ok(d);
    }
    let ne = root.enemies.len();
    let nf = root.friends.len();
    let rb: Bb = d.removed_bb;
    let perm_staying_taken = draft_perm_staying_taken(root, &d, can_ex);
    scratch.slots_buf.clear();
    scratch.target_spans.clear();
    for &e in &work {
        if layer[e] == u8::MAX {
            return Err(("target in no layer", d, work));
        }
        let start = scratch.slots_buf.len();
        slots_for(
            root,
            q,
            &d,
            stays,
            layer,
            e,
            win_only,
            rb,
            can_ex,
            perm_staying_taken,
            &mut scratch.cur,
            &mut scratch.good_b,
        );
        scratch.slots_buf.extend_from_slice(&scratch.cur);
        scratch.target_spans.push((e, start, scratch.slots_buf.len()));
    }
    let slack = |e: usize, v: &[Slot]| -> i64 {
        let mut per = [0u32; NUM_CELLS];
        let mut seen: u128 = 0;
        let mut sum = 0i64;
        for s in v {
            let fi = s.0;
            if !has(seen, fi as u8) {
                seen |= bit(fi as u8);
                per[fi] = s.2;
                sum += i64::from(s.2);
            } else if s.2 > per[fi] {
                sum += i64::from(s.2 - per[fi]);
                per[fi] = s.2;
            }
        }
        sum - i64::from(need_of(root, e, d.removed_of(e).unwrap()))
    };
    let wi = if layer_order {
        (0..scratch.target_spans.len())
            .max_by_key(|&i| layer[scratch.target_spans[i].0])
            .unwrap()
    } else {
        (0..scratch.target_spans.len())
            .min_by_key(|&i| {
                let (e_i, s_st, s_en) = scratch.target_spans[i];
                (slack(e_i, &scratch.slots_buf[s_st..s_en]), Reverse(layer[e_i]))
            })
            .unwrap()
    };
    let (e, e_start, e_end) = scratch.target_spans.swap_remove(wi);
    scratch.chosen_slots.clear();
    scratch
        .chosen_slots
        .extend_from_slice(&scratch.slots_buf[e_start..e_end]);
    let mut uses_arr = [0u16; NUM_CELLS];
    for &(_, s_st, s_en) in &scratch.target_spans {
        let mut seen_f: u128 = 0;
        for s in &scratch.slots_buf[s_st..s_en] {
            seen_f |= bit(s.0 as u8);
        }
        while seen_f != 0 {
            let f = seen_f.trailing_zeros() as usize;
            seen_f &= seen_f - 1;
            uses_arr[f] += 1;
        }
    }
    work.retain(|&x| x != e);
    let mode_e = d.removed_of(e).unwrap();
    let need_e = need_of(root, e, mode_e);
    let frame_slots_base = scratch.frame_slots.len();
    let frame_spans_base = scratch.frame_spans.len();
    let n_groups = groups_into(
        need_e,
        rb,
        can_ex,
        &root.friend_multi_cap,
        &uses_arr,
        max_groups,
        scratch,
    );
    let mut why = "no attacking group";
    for gi in 0..n_groups {
        if *budget == 0 {
            scratch.frame_slots.truncate(frame_slots_base);
            scratch.frame_spans.truncate(frame_spans_base);
            return Err(("assignment budget", d, work));
        }
        *budget -= 1;
        let (g_start, g_len) = scratch.frame_spans[frame_spans_base + gi];
        scratch.ordered_group.clear();
        scratch
            .ordered_group
            .extend_from_slice(&scratch.frame_slots[g_start..g_start + g_len]);
        // Place non-exilable attackers first; among exilable attackers place movers before stayers
        // (`origin == h`) so a unit already standing on `h` attacks and exiles first, freeing `h`
        // for a moving partner to step onto afterwards.
        if scratch.ordered_group.len() > 1 {
            scratch
                .ordered_group
                .sort_by_key(|s| (has(can_ex, s.0 as u8), root.friends[s.0].cell == s.1));
        }
        let mut d2 = scratch.clone_draft(&d);
        let mut w2 = scratch.clone_work(&work);
        let mut bad = false;
        let mut other_dmg = 0u32;
        if mode_e != Mode::Unsummon {
            for &(f, _, dmg, _) in &scratch.ordered_group {
                if root.friend_multi_cap[f] <= 1 {
                    other_dmg += dmg;
                }
            }
        }
        let mut rem_need = need_e.saturating_sub(other_dmg);
        for &(f, h, _, b) in &scratch.ordered_group {
            let is_multi = root.friend_multi_cap[f] > 1;
            let spend: u8 = if mode_e == Mode::Unsummon {
                1
            } else if is_multi {
                let sp = rem_need.min(u32::from(d2.rem_cap[f])) as u8;
                rem_need = rem_need.saturating_sub(u32::from(sp));
                sp
            } else {
                d2.rem_cap[f]
            };
            if spend == 0 || d2.rem_cap[f] < spend {
                bad = true;
                break;
            }
            let moving = root.friends[f].cell != h;
            if d2.has_attack(f) {
                // Multi-attacker already placed at `d2.fin[f] == h`.
                if d2.fin[f] != h {
                    bad = true;
                    break;
                }
                if moving {
                    if reaches(&d2, ne + f, e) {
                        bad = true;
                        break;
                    }
                    d2.deps[e].0 |= bit((ne + f) as u8);
                }
            } else {
                let f_ex = has(can_ex, f as u8);
                let mut v = if moving {
                    move_needs_mask(root, f, h, b)
                } else {
                    (0, 0)
                };
                if !f_ex {
                    if (has(d2.perm_taken, h) && d2.fin[f] != h)
                        || (!moving && (has(d2.relay_hexes, h) || (d2.ex_occupant[h as usize] != u8::MAX && d2.ex_occupant[h as usize] as usize != f)))
                    {
                        bad = true;
                        break;
                    }
                    let prev_ex = d2.ex_occupant[h as usize];
                    if prev_ex != u8::MAX && prev_ex as usize != f {
                        let g = prev_ex as usize;
                        d2.set_exiled(g);
                        d2.ex_occupant[h as usize] = u8::MAX;
                        if root.friends[g].cell != h {
                            d2.relay_hexes |= bit(h);
                        }
                    }
                    if moving {
                        if has(d2.relay_hexes, h) {
                            for r in 0..nf {
                                if d2.is_exiled(r) && d2.fin[r] == h && root.friends[r].cell != h {
                                    v.0 |= bit((ne + r) as u8);
                                }
                            }
                        }
                        if !acyclic_with(&d2, ne, f, v, Some(e)) {
                            bad = true;
                            break;
                        }
                        d2.deps[ne + f] = v;
                        d2.deps[e].0 |= bit((ne + f) as u8);
                    }
                    d2.perm_taken |= bit(h);
                    d2.taken |= bit(h);
                } else {
                    if has(d2.perm_taken, h) {
                        let Some(p) = (0..nf).find(|&p| !d2.is_exiled(p) && !has(can_ex, p as u8) && d2.fin[p] == h) else {
                            bad = true;
                            break;
                        };
                        if root.friends[p].cell == h {
                            bad = true;
                            break;
                        }
                        d2.set_exiled(f);
                        if moving {
                            let mut hit = false;
                            let mut all_n = v.0 | v.1;
                            while all_n != 0 {
                                let x = all_n.trailing_zeros() as usize;
                                all_n &= all_n - 1;
                                if reaches(&d2, x, ne + p) {
                                    hit = true;
                                    break;
                                }
                            }
                            if !acyclic_with(&d2, ne, f, v, Some(e)) || hit {
                                bad = true;
                                break;
                            }
                            d2.deps[ne + f] = v;
                            d2.deps[e].0 |= bit((ne + f) as u8);
                            d2.deps[ne + p].0 |= bit((ne + f) as u8);
                            d2.relay_hexes |= bit(h);
                        }
                    } else if d2.ex_occupant[h as usize] != u8::MAX && d2.ex_occupant[h as usize] as usize != f {
                        let g = d2.ex_occupant[h as usize] as usize;
                        d2.set_exiled(g);
                        d2.ex_occupant[h as usize] = u8::MAX;
                        d2.taken &= !bit(h);
                        if root.friends[g].cell != h {
                            d2.relay_hexes |= bit(h);
                        }
                        d2.set_exiled(f);
                        if moving {
                            if !acyclic_with(&d2, ne, f, v, Some(e)) {
                                bad = true;
                                break;
                            }
                            d2.deps[ne + f] = v;
                            d2.deps[e].0 |= bit((ne + f) as u8);
                            d2.relay_hexes |= bit(h);
                        }
                    } else if has(d2.relay_hexes, h) || d2.is_exiled(f) {
                        d2.set_exiled(f);
                        if moving {
                            if !acyclic_with(&d2, ne, f, v, Some(e)) {
                                bad = true;
                                break;
                            }
                            d2.deps[ne + f] = v;
                            d2.deps[e].0 |= bit((ne + f) as u8);
                            d2.relay_hexes |= bit(h);
                        }
                    } else {
                        if moving {
                            if !acyclic_with(&d2, ne, f, v, Some(e)) {
                                bad = true;
                                break;
                            }
                            d2.deps[ne + f] = v;
                            d2.deps[e].0 |= bit((ne + f) as u8);
                        }
                        d2.taken |= bit(h);
                        d2.ex_occupant[h as usize] = f as u8;
                    }
                }
                for c in cells(b) {
                    let x = root.enemy_at[c as usize] as usize;
                    if d2.removed[x] == 0 {
                        match mode_for(root, q, x, all_dead) {
                            Some(m) => {
                                d2.set_removed(x, c, m);
                                w2.push(x);
                            }
                            None => bad = true,
                        }
                    }
                }
            }
            d2.attack_mask[f] |= bit(e as u8);
            d2.rem_cap[f] -= spend;
            if is_multi {
                d2.attack_spends.push((f as u8, e as u8, spend));
            }
            d2.fin[f] = h;
        }
        if bad {
            scratch.recycle_draft(d2);
            scratch.recycle_work(w2);
            continue;
        }
        match assign(
            root,
            q,
            d2,
            w2,
            layer,
            stays,
            all_dead,
            win_only,
            layer_order,
            can_ex,
            max_groups,
            budget,
            scratch,
        ) {
            Ok(done) => {
                scratch.frame_slots.truncate(frame_slots_base);
                scratch.frame_spans.truncate(frame_spans_base);
                scratch.recycle_draft(d);
                scratch.recycle_work(work);
                return Ok(done);
            }
            Err((w, d_back, w_back)) => {
                scratch.recycle_draft(d_back);
                scratch.recycle_work(w_back);
                why = w;
            }
        }
    }
    scratch.frame_slots.truncate(frame_slots_base);
    scratch.frame_spans.truncate(frame_spans_base);
    Err((why, d, work))
}

/// Total `assign` node budget shared across passes and blocker-set retries inside [`construct`].
const CONSTRUCT_TOTAL_BUDGET: u32 = 768;
/// Tighter [`construct`] budget for complete-declaration `plan::verify` fallback on combat exiles.
const VERIFY_CONSTRUCT_BUDGET: u32 = 64;

/// Back-deduce attackers for `targets` (and the blockers they pull in), place everyone, schedule and replay.
fn construct(root: &Root, q: &Query, targets: &[(usize, Mode)], layer: &[u8], all_dead: Bb, win_only: bool) -> Result<Plan, &'static str> {
    construct_budgeted(root, q, targets, layer, all_dead, win_only, CONSTRUCT_TOTAL_BUDGET)
}

fn construct_budgeted(
    root: &Root,
    q: &Query,
    targets: &[(usize, Mode)],
    layer: &[u8],
    all_dead: Bb,
    win_only: bool,
    mut total_budget: u32,
) -> Result<Plan, &'static str> {
    let first = construct_in(root, q, targets, layer, all_dead, win_only, false, &mut total_budget);
    if first.is_ok() || total_budget == 0 {
        return first;
    }
    let w = first.unwrap_err();
    construct_in(root, q, targets, layer, all_dead, win_only, true, &mut total_budget).map_err(|_| w)
}

#[allow(clippy::too_many_arguments)]
fn construct_in(
    root: &Root,
    q: &Query,
    targets: &[(usize, Mode)],
    layer: &[u8],
    all_dead: Bb,
    win_only: bool,
    layer_order: bool,
    total_budget: &mut u32,
) -> Result<Plan, &'static str> {
    let nf = root.friends.len();
    let ne = root.enemies.len();
    let stays = stay_bb(root, q);
    let mut base_d = Draft::new(ne, nf, &root.friend_multi_cap);
    let mut base_work: Vec<usize> = Vec::with_capacity(targets.len());
    let push = |d: &mut Draft, work: &mut Vec<usize>, e: usize, m: Mode| {
        if d.removed[e] == 0 {
            d.set_removed(e, root.enemies[e].cell, m);
            work.push(e);
        }
    };
    for &(e, m) in targets {
        push(&mut base_d, &mut base_work, e, m);
    }
    // Committed friends end where committed; movers pull in their blockers; committed exiles marked exiled.
    // For committed movers with >=2 valid minimal blocker sets, rank sets lazily to avoid cyclic dependencies
    // through committed-mover soft edges and retry up to 8 combinations if `assign` fails.
    let mut cmovers: Vec<(usize, u8, Vec<Bb>)> = Vec::new();
    let mut any_multi_cmover = false;
    if !win_only {
        for f in 0..nf {
            match q.dest[f] {
                DestCommit::At(c) => {
                    base_d.fin[f] = c;
                    base_d.taken |= bit(c);
                    base_d.perm_taken |= bit(c);
                }
                DestCommit::Exiled => {
                    if !has(root.non_necro_mask, f as u8) {
                        return Err("cannot exile necromancer");
                    }
                    base_d.set_exiled(f);
                }
                DestCommit::Open => {}
            }
        }
        for f in 0..nf {
            let Some(c) = q.dest[f].at() else { continue };
            if c == root.friends[f].cell {
                continue;
            }
            let di = root.dest_index(f, c).ok_or("committed hex out of reach")?;
            let valid: Vec<Bb> = root.reach[f][di]
                .blockers
                .iter()
                .copied()
                .filter(|&b| b & stays == 0 && b & !all_dead == 0)
                .collect();
            if valid.is_empty() {
                return Err("committed mover blocked");
            }
            if valid.len() > 1 {
                any_multi_cmover = true;
            }
            cmovers.push((f, c, valid));
        }
        // Only build `dep_on` + `enemy_atkers` when at least one committed mover has >=2 valid paths.
        if any_multi_cmover {
            let mut soft_next = [u8::MAX; NUM_CELLS];
            for f in 0..nf {
                if let Some(c) = q.dest[f].at() {
                    if c != root.friends[f].cell && (c as usize) < NUM_CELLS {
                        let g = root.friend_at[c as usize];
                        if g != u8::MAX && g as usize != f {
                            soft_next[f] = g;
                        }
                    }
                }
            }
            let mut dep_on = [0u128; NUM_CELLS];
            for g in 0..nf {
                let mut cur = g;
                let mut seen = 0u128;
                for _ in 0..nf {
                    if has(seen, cur as u8) {
                        break;
                    }
                    seen |= bit(cur as u8);
                    dep_on[cur] |= bit(g as u8);
                    let nxt = soft_next[cur];
                    if nxt == u8::MAX {
                        break;
                    }
                    cur = nxt as usize;
                }
            }
            let mut enemy_atkers = [0u128; NUM_CELLS];
            for (e, en) in root.enemies.iter().enumerate() {
                if q.fate[e] == Fate::Stay {
                    continue;
                }
                let (kl, un) = modes(&root.base, q.fate[e], en.cell);
                for &slot in &root.eslots[e] {
                    let f = slot.f as usize;
                    let h = slot.h;
                    if let DestCommit::At(dst) = q.dest[f] {
                        if dst != h {
                            continue;
                        }
                    }
                    if !((kl && slot.kd() > 0) || (un && slot.un())) {
                        continue;
                    }
                    if slot.is_free()
                        || (all_dead != 0
                            && root.reach[f][slot.di as usize]
                                .blockers
                                .iter()
                                .any(|&b| b & stays == 0 && b & !all_dead == 0))
                    {
                        enemy_atkers[e] |= bit(slot.f);
                    }
                }
            }
            let rb_init = base_d.removed_bb;
            for (f, _, valid) in &mut cmovers {
                if valid.len() > 1 {
                    let df = dep_on[*f];
                    valid.sort_unstable_by_key(|&b| {
                        let risk = cells(b)
                            .filter(|&ec| {
                                let x = root.enemy_at[ec as usize] as usize;
                                let atks = enemy_atkers[x];
                                atks != 0 && (atks & !df) == 0
                            })
                            .count();
                        (risk, (b & !rb_init).count_ones(), b.count_ones())
                    });
                }
            }
        }
    }
    let has_open_ex = (0..nf)
        .any(|f| q.dest[f] == DestCommit::Open && has(root.non_necro_mask, f as u8));

    // Fast single-combination path (95%+ of calls): move `base_d` + `base_work` directly without
    // allocating `combos` or cloning `base_d`/`base_work`.
    if !any_multi_cmover {
        if *total_budget == 0 {
            return Err("no attacking group");
        }
        for &(f, c, ref valid) in &cmovers {
            let b = valid[0];
            let rb = base_d.removed_bb;
            for ec in cells(b & !rb) {
                let e = root.enemy_at[ec as usize] as usize;
                match mode_for(root, q, e, all_dead) {
                    Some(m) => push(&mut base_d, &mut base_work, e, m),
                    None => return Err("blocker must stay"),
                }
            }
            base_d.deps[ne + f] = move_needs_mask(root, f, c, b);
        }
        let cap = ASSIGN_BUDGET.min(*total_budget);
        let mut budget = cap;
        let mut d = match assign_pooled(
            root,
            q,
            base_d,
            base_work,
            layer,
            stays,
            all_dead,
            win_only,
            layer_order,
            &mut budget,
        ) {
            Ok(done) => {
                *total_budget = total_budget.saturating_sub(cap - budget);
                done
            }
            Err(w) => {
                *total_budget = total_budget.saturating_sub(cap - budget);
                return Err(w);
            }
        };
        if has_open_ex {
            let mut d_alt = d.clone();
            return match finish_draft(root, q, &mut d, win_only, false) {
                Ok(plan) => Ok(plan),
                Err(w) => finish_draft(root, q, &mut d_alt, win_only, true).map_err(|_| w),
            };
        }
        return finish_draft(root, q, &mut d, win_only, false);
    }

    // Build up to 8 blocker-set combinations across multi-path committed movers.
    let mut combos: Vec<Vec<usize>> = Vec::with_capacity(8);
    let base_idx = vec![0usize; cmovers.len()];
    combos.push(base_idx.clone());
    let multi: Vec<usize> = (0..cmovers.len()).filter(|&i| cmovers[i].2.len() >= 2).collect();
    for &mi in &multi {
        for alt in 1..cmovers[mi].2.len() {
            if combos.len() >= 8 {
                break;
            }
            let mut v = base_idx.clone();
            v[mi] = alt;
            combos.push(v);
        }
    }
    if combos.len() < 8 && multi.len() >= 2 {
        'pairs: for a in 0..multi.len() {
            for b in a + 1..multi.len() {
                if combos.len() >= 8 {
                    break 'pairs;
                }
                let mut v = base_idx.clone();
                v[multi[a]] = 1;
                v[multi[b]] = 1;
                combos.push(v);
            }
        }
    }
    let mut last_err = "no attacking group";
    for combo in &combos {
        if *total_budget == 0 {
            break;
        }
        let mut d = base_d.clone();
        let mut work = base_work.clone();
        let mut setup_ok = true;
        for (mi, &(f, c, ref valid)) in cmovers.iter().enumerate() {
            let b = valid[combo[mi]];
            let rb = d.removed_bb;
            for ec in cells(b & !rb) {
                let e = root.enemy_at[ec as usize] as usize;
                match mode_for(root, q, e, all_dead) {
                    Some(m) => push(&mut d, &mut work, e, m),
                    None => {
                        setup_ok = false;
                        last_err = "blocker must stay";
                        break;
                    }
                }
            }
            if !setup_ok {
                break;
            }
            d.deps[ne + f] = move_needs_mask(root, f, c, b);
        }
        if !setup_ok {
            continue;
        }
        let cap = ASSIGN_BUDGET.min(*total_budget);
        let mut budget = cap;
        let mut d = match assign_pooled(root, q, d, work, layer, stays, all_dead, win_only, layer_order, &mut budget) {
            Ok(done) => {
                *total_budget = total_budget.saturating_sub(cap - budget);
                done
            }
            Err(w) => {
                *total_budget = total_budget.saturating_sub(cap - budget);
                last_err = w;
                continue;
            }
        };
        if has_open_ex {
            let mut d_alt = d.clone();
            match finish_draft(root, q, &mut d, win_only, false) {
                Ok(plan) => return Ok(plan),
                Err(w) => {
                    if let Ok(plan) = finish_draft(root, q, &mut d_alt, win_only, true) {
                        return Ok(plan);
                    }
                    last_err = w;
                }
            }
        } else {
            match finish_draft(root, q, &mut d, win_only, false) {
                Ok(plan) => return Ok(plan),
                Err(w) => last_err = w,
            }
        }
    }
    Err(last_err)
}

fn finish_draft(
    root: &Root,
    q: &Query,
    d: &mut Draft,
    win_only: bool,
    exile_bystanders: bool,
) -> Result<Plan, &'static str> {
    let nf = root.friends.len();
    let ne = root.enemies.len();
    // Fix 4a: hexes an exiled relay moves onto must be vacated by any uncommitted occupant.
    let mut must_vacate: Bb = 0;
    for f in 0..nf {
        if d.is_exiled(f) {
            if let Some(h) = d.fin_of(f) {
                if h != root.friends[f].cell {
                    must_vacate |= bit(h);
                }
            }
        }
    }
    // Fix 4b: edges from non-exiled movers into any `must_vacate` hex are HARD (cannot form a cycle
    // through `relay_reserved`), and non-exiled movers landing on `must_vacate` wait for its relays.
    if must_vacate != 0 {
        let mut mv_friend_ev: u128 = 0;
        for g in 0..nf {
            if has(must_vacate, root.friends[g].cell) {
                mv_friend_ev |= bit((ne + g) as u8);
            }
        }
        for f in 0..nf {
            if d.is_exiled(f) {
                continue;
            }
            let promote = d.deps[ne + f].1 & mv_friend_ev;
            d.deps[ne + f].1 &= !promote;
            d.deps[ne + f].0 |= promote;
            if let Some(h) = d.fin_of(f) {
                if h != root.friends[f].cell && has(must_vacate, h) {
                    for r in 0..nf {
                        if d.is_exiled(r) && d.fin[r] == h && root.friends[r].cell != h {
                            d.deps[ne + f].0 |= bit((ne + r) as u8);
                        }
                    }
                }
            }
        }
    }
    let rb: Bb = d.removed_bb;
    let alive_enemy = root.base.side_bb(1 - root.base.side) & !rb;
    let mut flexible: u128 = 0;
    let mut disp_buf = [0usize; NUM_CELLS];
    let mut n_disp = 0usize;
    for f in 0..nf {
        if d.fin[f] == NO_CELL {
            if d.is_exiled(f) || (exile_bystanders && can_exile_f(root, q, f)) {
                d.set_exiled(f);
                d.fin[f] = root.friends[f].cell;
            } else if !has(d.taken | must_vacate, root.friends[f].cell) {
                d.fin[f] = root.friends[f].cell;
                d.taken |= bit(root.friends[f].cell);
                flexible |= bit(f as u8);
            } else {
                disp_buf[n_disp] = f;
                n_disp += 1;
            }
        }
    }
    if n_disp == 0 {
        return schedule(root, q, d, win_only);
    }
    // Fix 4c: process displaced friends non-exilable first (Necromancer first, fewest reach hexes first).
    let disp = &mut disp_buf[..n_disp];
    if n_disp > 1 {
        disp.sort_unstable_by_key(|&f| {
            (
                can_exile_f(root, q, f),
                has(root.non_necro_mask, f as u8),
                root.reach[f].len(),
            )
        });
    }
    let step_needs = |x: usize, dest: u8, bb: Bb, d: &Draft| -> (u128, u128) {
        let (mut hd, mut sf) = move_needs_mask(root, x, dest, bb);
        if has(must_vacate, dest) {
            hd |= sf;
            sf = 0;
            for r in 0..nf {
                if d.is_exiled(r) && d.fin[r] == dest && root.friends[r].cell != dest {
                    hd |= bit((ne + r) as u8);
                }
            }
        }
        (hd, sf)
    };
    let mut queue = [0usize; NUM_CELLS];
    for &f in disp.iter() {
        if d.fin[f] != NO_CELL {
            continue;
        }
        // BFS over friends: parent[y] = (x, hex of y that x takes, blockers of x's path)
        let mut parent: [Option<(usize, u8, Bb)>; NUM_CELLS] = [None; NUM_CELLS];
        let mut seen: u128 = bit(f as u8);
        let mut q_head = 0usize;
        let mut q_tail = 1usize;
        queue[0] = f;
        let mut end: Option<(usize, u8, Bb)> = None;
        let mut fallback_mv: Option<(usize, u8, Bb)> = None;
        let mut fallback_ex: Option<(usize, u8, Bb, usize)> = None;
        'bfs: while q_head < q_tail {
            let x = queue[q_head];
            q_head += 1;
            for ds in &root.reach[x] {
                if ds.cell == root.friends[x].cell || has(alive_enemy, ds.cell) {
                    continue;
                }
                if let DestCommit::At(cd) = q.dest[x] {
                    if ds.cell != cd {
                        continue;
                    }
                }
                let Some(&bb) = ds.blockers.iter().filter(|&&bb| bb & !rb == 0).min_by_key(|bb| bb.count_ones()) else { continue };
                let need_mask = step_needs(x, ds.cell, bb, d);
                if !acyclic_with(d, ne, x, need_mask, None) {
                    continue;
                }
                if !has(d.taken | must_vacate, ds.cell) {
                    end = Some((x, ds.cell, bb));
                    break 'bfs;
                }
                if !has(d.taken, ds.cell) && fallback_mv.is_none() {
                    fallback_mv = Some((x, ds.cell, bb));
                }
                let y = root.friend_at[ds.cell as usize];
                if y != u8::MAX && has(flexible, y) && !has(seen, y) && d.fin[y as usize] == ds.cell {
                    let yi = y as usize;
                    if fallback_ex.is_none() && can_exile_f(root, q, yi) {
                        fallback_ex = Some((x, ds.cell, bb, yi));
                    }
                    seen |= bit(y);
                    parent[yi] = Some((x, ds.cell, bb));
                    queue[q_tail] = yi;
                    q_tail += 1;
                }
            }
        }
        let chosen = if let Some(e) = end {
            Some(e)
        } else if let Some(e) = fallback_mv {
            Some(e)
        } else if let Some((x, c, bb, yi)) = fallback_ex {
            // Displace by exiling the flexible exilable stayer `yi` at `c`.
            d.set_exiled(yi);
            d.taken &= !bit(c);
            flexible &= !bit(yi as u8);
            Some((x, c, bb))
        } else {
            None
        };
        let Some((mut x, mut c, mut bb)) = chosen else {
            if can_exile_f(root, q, f) {
                d.set_exiled(f);
                d.fin[f] = root.friends[f].cell;
                continue;
            }
            if legal_trace_on() {
                let plan: Vec<String> = (0..nf)
                    .filter(|&g| d.fin_of(g).is_some_and(|c| c != root.friends[g].cell) || d.has_attack(g))
                    .map(|g| format!("{}{:?}->{}{}", root.friends[g].cell, root.friends[g].unit, d.fin[g], if d.has_attack(g) { format!(" x{:#x}", d.attack_mask[g]) } else { String::new() }))
                    .collect();
                eprintln!("TRACE step-aside of {}{:?}: draft {plan:?}", root.friends[f].cell, root.friends[f].unit);
            }
            return Err("no hex to step aside to");
        };
        d.taken |= bit(c);
        // the chain back to `f` along the search tree: each friend at most once
        for _ in 0..nf {
            d.deps[ne + x] = step_needs(x, c, bb, d);
            d.fin[x] = c;
            flexible &= !bit(x as u8);
            match parent[x] {
                Some((px, pc, pb)) => {
                    (x, c, bb) = (px, pc, pb);
                }
                None => break,
            }
        }
    }
    schedule(root, q, d, win_only)
}

/// Apply `MinionsMove::Exile { at }` in place and, if a doomed `Undying` unit revived in place at
/// `at`, immediately apply a 2nd `Exile { at }` so the hex is cleanly vacated (`N4`).
#[inline]
fn apply_clearing_exile_in_place(
    s: &mut MinionsState,
    at: u8,
    mut actions: Option<&mut Vec<MinionsMove>>,
) {
    let side = s.side;
    let mv = MinionsMove::Exile { at };
    s.apply_in_place(&mv);
    if let Some(acts) = actions.as_deref_mut() {
        acts.push(mv);
    }
    if s.piece_at(at).is_some_and(|(sd, _)| sd == side) && s.can_exile_piece(at) {
        s.apply_in_place(&mv);
        if let Some(acts) = actions {
            acts.push(mv);
        }
    }
}

/// Apply `MinionsMove::Exile { at }` and, if a doomed `Undying` unit revived in place at `at`,
/// immediately apply a 2nd `Exile { at }` so the hex is cleanly vacated (`N4`).
#[inline]
fn apply_clearing_exile(
    s: &MinionsState,
    at: u8,
    actions: Option<&mut Vec<MinionsMove>>,
) -> MinionsState {
    let mut next = s.clone();
    apply_clearing_exile_in_place(&mut next, at, actions);
    next
}

/// Play the draft: moves whenever possible (prioritizing exiled relays, and cycles when friends want each other's
/// hexes), exiled attackers strike all their targets and exile immediately, and each target's remaining blows fire once ready.
fn schedule(root: &Root, q: &Query, d: &Draft, win_only: bool) -> Result<Plan, &'static str> {
    let nf = root.friends.len();
    let ne = root.enemies.len();
    let mut s = root.base.clone();
    let mut actions = Vec::new();
    let mut at = [0u8; NUM_CELLS];
    for (f, fr) in root.friends.iter().enumerate() {
        at[f] = fr.cell;
    }
    let mut moved: u128 = 0;
    let mut moved_or_attacked: u128 = 0;
    let mut attacked_e = [0u128; NUM_CELLS];
    let mut exiled_done: u128 = 0;
    let mut gone: u128 = 0;
    let me = root.base.side;
    let group = |e: usize| (0..nf).filter(move |&f| d.attacks_enemy(f, e));
    let apply_blow = |s: &mut MinionsState,
                      actions: &mut Vec<MinionsMove>,
                      from: u8,
                      tc: u8,
                      f: usize,
                      e: usize|
     -> Result<(), &'static str> {
        let (_, u) = s.piece_at(from).ok_or("attacker missing")?;
        let st = s.unsticky_stats_at(from);
        if !s.can_attack_piece(from, u) || dist(from, tc) > u32::from(st.range) {
            return Err("attack not possible");
        }
        if root.friend_multi_cap[f] > 1 {
            let spend = d.spend_on(f, e);
            if st.flurry && matches!(st.attack, Attack::Damage(_)) {
                let _ = s.piece_at(tc).ok_or("target missing")?;
                let tgt_rem = s.effective_defense_at(tc).saturating_sub(s.damage_on(tc));
                let rem = s.remaining_attack_capacity(from, u);
                let deal = if spend > 0 {
                    (u16::from(spend.min(rem)).min(tgt_rem)) as u8
                } else {
                    (u16::from(rem).min(tgt_rem)) as u8
                };
                if deal == 0 {
                    return Err("attack not possible");
                }
                let mv = if u16::from(deal) == u16::from(rem).min(tgt_rem) {
                    MinionsMove::Attack { from, to: tc }
                } else {
                    MinionsMove::AttackSplit {
                        from,
                        to: tc,
                        dmg: deal,
                    }
                };
                s.apply_in_place(&mv);
                actions.push(mv);
            } else {
                let n = if spend > 0 { spend } else { 1 };
                for _ in 0..n {
                    if s.winner != 0 || s.piece_at(tc).is_none() || !s.can_attack_piece(from, u) {
                        break;
                    }
                    let mv = MinionsMove::Attack { from, to: tc };
                    s.apply_in_place(&mv);
                    actions.push(mv);
                }
            }
        } else {
            while s.winner == 0 && s.piece_at(tc).is_some() && s.can_attack_piece(from, u) {
                let mv = MinionsMove::Attack { from, to: tc };
                s.apply_in_place(&mv);
                actions.push(mv);
            }
        }
        Ok(())
    };
    // every round makes progress (move, attack, or exile)
    for _round in 0..=4 * nf + ne + 2 {
        if s.winner != 0 {
            break;
        }
        let mut progress = false;
        // 1. Exiled non-attackers exile immediately (freeing their origins).
        for f in 0..nf {
            if d.is_exiled(f) && !d.has_attack(f) && !has(exiled_done, f as u8) && s.can_exile_piece(at[f]) {
                apply_clearing_exile_in_place(&mut s, at[f], Some(&mut actions));
                exiled_done |= bit(f as u8);
                progress = true;
            }
        }
        // 2. Exiled attackers already at their operating hex strike all scheduled targets and then exile.
        for f in 0..nf {
            if s.winner != 0 {
                break;
            }
            if !d.is_exiled(f) || has(exiled_done, f as u8) || !d.has_attack(f) {
                continue;
            }
            if at[f] != d.fin[f] {
                continue;
            }
            let mut rem_e = d.attack_mask[f] & !attacked_e[f];
            while rem_e != 0 {
                let e = rem_e.trailing_zeros() as usize;
                rem_e &= rem_e - 1;
                let tc = root.enemies[e].cell;
                if s.piece_at(tc).is_some() {
                    apply_blow(&mut s, &mut actions, at[f], tc, f, e)?;
                    moved_or_attacked |= bit(f as u8);
                    if s.piece_at(tc).is_none() {
                        gone |= bit(e as u8);
                    }
                    progress = true;
                }
                attacked_e[f] |= bit(e as u8);
                if s.winner != 0 {
                    break;
                }
            }
            if s.winner != 0 {
                break;
            }
            if (d.attack_mask[f] & !attacked_e[f]) == 0 && s.can_exile_piece(at[f]) {
                apply_clearing_exile_in_place(&mut s, at[f], Some(&mut actions));
                exiled_done |= bit(f as u8);
                progress = true;
            }
        }
        if s.winner != 0 {
            break;
        }
        // 3. Single moves to a free hex, prioritizing exiled relay attackers first so they vacate the hex
        //    for non-exiling movers/finishers. Never let a non-exiled mover occupy a hex still needed by an
        //    unexiled relay unit (which must visit, attack, and exile before the permanent occupant arrives).
        let mut relay_reserved: Bb = 0;
        for g in 0..nf {
            if d.is_exiled(g) && !has(exiled_done, g as u8) {
                if let Some(h) = d.fin_of(g) {
                    relay_reserved |= bit(h);
                }
            }
        }
        for &pass_exile in &[true, false] {
            for _ in 0..nf {
                let mut any = false;
                let enemies = s.side_bb(1 - me);
                let empty = s.empty_bb();
                for f in 0..nf {
                    if d.is_exiled(f) != pass_exile || has(exiled_done, f as u8) {
                        continue;
                    }
                    let to = d.fin[f];
                    if has(moved, f as u8) || has(moved_or_attacked, f as u8) || at[f] == to {
                        continue;
                    }
                    if !pass_exile && has(relay_reserved, to) {
                        continue;
                    }
                    if s.can_move_piece(at[f]) && has(s.move_target_bb_in(at[f], enemies, empty), to) {
                        let mv = MinionsMove::Move { from: at[f], to };
                        s.apply_in_place(&mv);
                        actions.push(mv);
                        at[f] = to;
                        moved |= bit(f as u8);
                        any = true;
                        break;
                    }
                }
                if !any {
                    break;
                }
                progress = true;
                // If an exiled attacker moved into position, or relays are still pending, yield immediately
                // so step 2 / `pass_exile` runs before unrelated non-exiled movers clog paths.
                if pass_exile || relay_reserved != 0 {
                    break;
                }
            }
            if pass_exile && progress {
                break;
            }
        }
        if progress && (relay_reserved != 0 || (0..nf).any(|f| d.is_exiled(f) && !has(exiled_done, f as u8) && at[f] == d.fin[f])) {
            continue;
        }
        // 4. Cycles: pending movers whose destinations hold each other. Allow exiled relay movers to
        //    participate in a cycle (e.g. swapping into their operating hex to attack and exile),
        //    while still preventing a non-exiled mover from sealing a hex reserved by an unexiled relay.
        let pending: Vec<usize> = (0..nf)
            .filter(|&f| !has(exiled_done, f as u8) && !has(moved, f as u8) && !has(moved_or_attacked, f as u8) && at[f] != d.fin[f])
            .collect();
        for &f0 in &pending {
            if has(moved, f0 as u8) {
                continue;
            }
            let mut ring = vec![f0];
            let mut x = f0;
            let ok = loop {
                let to = d.fin[x];
                if !d.is_exiled(x) && has(relay_reserved, to) {
                    break false;
                }
                let Some(&y) = pending.iter().find(|&&y| at[y] == to && !has(moved, y as u8)) else { break false };
                if y == f0 {
                    break true;
                }
                if ring.contains(&y) || ring.len() >= MAX_CYCLE {
                    break false;
                }
                ring.push(y);
                x = y;
            };
            if !ok {
                continue;
            }
            let cells_: Vec<u8> = ring.iter().map(|&f| at[f]).collect();
            if s.cycle_ok(&cells_) {
                let mv = MinionsMove::cycle(&cells_);
                s.apply_in_place(&mv);
                actions.push(mv);
                for &f in &ring {
                    at[f] = d.fin[f];
                    moved |= bit(f as u8);
                }
                progress = true;
            }
        }
        // 5. Attacks: a target whose exiled attackers have already struck and whose remaining group stands ready.
        for e in 0..ne {
            if has(gone, e as u8) || d.removed[e] == 0 {
                continue;
            }
            let g: Vec<usize> = group(e).collect();
            if g.is_empty() {
                continue;
            }
            let ready = g.iter().all(|&f| {
                if d.is_exiled(f) {
                    has(exiled_done, f as u8)
                } else {
                    at[f] == d.fin[f] && !has(attacked_e[f], e as u8)
                }
            });
            if !ready {
                continue;
            }
            let tc = root.enemies[e].cell;
            // Fire single-attackers before multi-attackers so multi-attackers spend exact remaining HP.
            for &want_multi in &[false, true] {
                for &f in &g {
                    if (root.friend_multi_cap[f] > 1) != want_multi {
                        continue;
                    }
                    if has(attacked_e[f], e as u8) || has(exiled_done, f as u8) {
                        continue;
                    }
                    if s.piece_at(tc).is_none() {
                        break;
                    }
                    apply_blow(&mut s, &mut actions, at[f], tc, f, e)?;
                    attacked_e[f] |= bit(e as u8);
                    moved_or_attacked |= bit(f as u8);
                    if s.winner != 0 {
                        break;
                    }
                }
                if s.winner != 0 {
                    break;
                }
            }
            if s.winner == 0 && s.piece_at(tc).is_some() {
                return Err("group fell short");
            }
            gone |= bit(e as u8);
            progress = true;
            if s.winner != 0 {
                break;
            }
        }
        if !progress {
            break;
        }
    }
    let won = s.winner != 0;
    if !won {
        if win_only {
            return Err("necromancer not reached");
        }
        if (0..ne).any(|e| d.removed[e] != 0 && !has(gone, e as u8)) {
            if legal_trace_on() {
                let plan: Vec<String> = (0..nf)
                    .filter(|&f| d.fin[f] != root.friends[f].cell || d.has_attack(f) || d.is_exiled(f))
                    .map(|f| format!("{}{:?}->{}{}{}", root.friends[f].cell, root.friends[f].unit, d.fin[f], if d.is_exiled(f) { "!" } else { "" }, if d.has_attack(f) { format!(" x{:#x}", d.attack_mask[f]) } else { String::new() }))
                    .collect();
                let left: Vec<u8> = (0..ne).filter(|&e| d.removed[e] != 0 && !has(gone, e as u8)).map(|e| root.enemies[e].cell).collect();
                eprintln!("TRACE draft {plan:?}\n  done {actions:?}\n  not removed {left:?}");
            }
            return Err("a removal never happened");
        }
        if (0..nf).any(|f| if d.is_exiled(f) { !has(exiled_done, f as u8) } else { at[f] != d.fin[f] }) {
            return Err("a move never happened");
        }
    }
    // the completion this realizes
    let mut spec = TurnSpec::empty();
    for (f, fr) in root.friends.iter().enumerate() {
        spec.moves[fr.cell as usize] = if has(exiled_done, f as u8) || (!won && d.is_exiled(f)) || q.dest[f] == DestCommit::Exiled {
            MOVE_EXILE
        } else {
            let to = if won && !has(moved, f as u8) { fr.cell } else { at[f] };
            let k = offset_index(fr.cell, to).ok_or("offset")?;
            if let Some(c) = q.dest[f].at() {
                if (c as usize) < NUM_CELLS {
                    offset_index(fr.cell, c).unwrap_or(k)
                } else {
                    k
                }
            } else {
                k
            }
        };
    }
    for (e, en) in root.enemies.iter().enumerate() {
        spec.targets[en.cell as usize] = match d.removed_of(e) {
            Some(Mode::Kill) if has(gone, e as u8) => TARGET_KILL,
            Some(Mode::Unsummon) if has(gone, e as u8) => TARGET_UNSUMMON,
            _ => match q.fate[e] {
                Fate::Kill => TARGET_KILL,
                Fate::Unsummon => TARGET_UNSUMMON,
                _ => TARGET_STAY,
            },
        };
    }
    Ok(Plan { actions, spec, won, end: s })
}

// ── The decision ─────────────────────────────────────────────────────────────

fn targets_of(root: &Root, q: &Query) -> Vec<(usize, Mode)> {
    (0..root.enemies.len())
        .filter_map(|e| match q.fate[e] {
            Fate::Kill => Some((e, Mode::Kill)),
            Fate::Unsummon => Some((e, Mode::Unsummon)),
            _ => None,
        })
        .collect()
}

/// Second-tier rejection, run only when the construction failed: the removals every realization needs besides the
/// committed ones, then the slot/damage bounds over all of them jointly. An open enemy `x` is implied when, with
/// `x` made to stay, some needed target is in no layer (layers over-approximate what any realization can remove),
/// or when it lies on every opened path of a committed mover.
fn implied_reject(root: &Root, q: &Query, targets: &[(usize, Mode)], all_dead: Bb, occ: Option<&OccView>) -> Option<Reason> {
    let (all, extra) = implied_targets(root, q, targets, all_dead);
    if extra > 0 {
        if let Some(r) = deficiency(root, q, &all, all_dead, occ) {
            return Some(match r {
                Reason::Deficient(v) => Reason::ImpliedDeficient(v),
                Reason::Hall(v) => Reason::ImpliedHall(v),
                r => r,
            });
        }
    }
    match relaxed_assignment(root, q, &all, all_dead, occ) {
        Some(false) => Some(Reason::NoAssignment(all.iter().map(|t| t.0).collect())),
        _ => None,
    }
}

/// The targets with the enemies their removal or a committed mover's path forces removed (each with the open mode),
/// and how many were added.
fn implied_targets(root: &Root, q: &Query, targets: &[(usize, Mode)], all_dead: Bb) -> (Vec<(usize, Mode)>, usize) {
    let ne = root.enemies.len();
    // only open enemies are ever added (every fate decided: the move stage)
    if !q.fate.contains(&Fate::Open) {
        let mut all = targets.to_vec();
        all.sort_unstable_by_key(|t| t.0);
        return (all, 0);
    }
    let open_mode = |x: usize| {
        if !root.base.can_enemy_have_unsummon_fate(root.enemies[x].cell) {
            Mode::Kill
        } else {
            Mode::Either
        }
    };
    let mut forced: Vec<Option<Mode>> = vec![None; ne];
    let mut work: Vec<usize> = Vec::new();
    for &(e, m) in targets {
        forced[e] = Some(m);
        work.push(e);
    }
    let mut extra = 0;
    for (f, dst) in q.dest.iter().enumerate() {
        let Some(c) = dst.at() else { continue };
        if c == root.friends[f].cell {
            continue;
        }
        let Some(di) = root.dest_index(f, c) else { continue };
        let common = root.reach[f][di].blockers.iter().filter(|&&b| b & !all_dead == 0).fold(!0 as Bb, |a, &b| a & b);
        if common == !0 {
            continue;
        }
        for c in cells(common) {
            let x = root.enemy_at[c as usize] as usize;
            if forced[x].is_none() && q.fate[x] == Fate::Open {
                forced[x] = Some(open_mode(x));
                work.push(x);
                extra += 1;
            }
        }
    }
    while let Some(e) = work.pop() {
        let mut cand: Bb = 0;
        for &slot in &root.eslots[e] {
            if slot.is_free() {
                continue;
            }
            let f = slot.f as usize;
            if let DestCommit::At(dst) = q.dest[f] {
                if dst != slot.h {
                    continue;
                }
            }
            for &b in &root.reach[f][slot.di as usize].blockers {
                if b & !all_dead == 0 {
                    cand |= b;
                }
            }
        }
        for c in cells(cand) {
            let x = root.enemy_at[c as usize] as usize;
            if forced[x].is_some() || q.fate[x] != Fate::Open {
                continue;
            }
            let mut q2 = q.clone();
            q2.fate[x] = Fate::Stay;
            let (l2, _) = layers(root, &q2);
            if l2[e] == u8::MAX {
                forced[x] = Some(open_mode(x));
                work.push(x);
                extra += 1;
            }
        }
    }
    let all: Vec<(usize, Mode)> = (0..ne).filter_map(|x| forced[x].map(|m| (x, m))).collect();
    (all, extra)
}

/// Nodes the exact relaxed-assignment search may visit (a constant, so it is polynomial; past it: undecided).
const RELAXED_BUDGET: u32 = 16384;

/// Exact search of the relaxed assignment problem for `targets`: every non-overlapping friend attacks at most one
/// target, while overlapping multi-attackers (`flurry`, `k*`) lock onto one attack hex `h` and spend from `rem_cap`,
/// with every non-staying enemy counted as removed (paths, order and occupancy ignored), and each target receives
/// enough (`relaxed_slots`). `Some(false)`: no assignment exists, so no realization does; `Some(true)`: one exists;
/// `None`: out of budget or requires splitting one target across >=2 overlapping multi-attackers.
fn relaxed_assignment(root: &Root, q: &Query, targets: &[(usize, Mode)], all_dead: Bb, occ: Option<&OccView>) -> Option<bool> {
    let stays = stay_bb(root, q);
    let nf = root.friends.len();
    let can_ex: Vec<bool> = (0..nf).map(|f| can_exile_f(root, q, f)).collect();
    let orig: Vec<u8> = root.friends.iter().map(|f| f.cell).collect();
    let mut non_ex_orig: Bb = 0;
    for f in 0..nf {
        if !can_ex[f] {
            non_ex_orig |= bit(orig[f]);
        }
    }
    let committed = committed_all_bb(q);
    let mut raw_per: Vec<(usize, Mode, Vec<(usize, u8, u32)>)> = Vec::with_capacity(targets.len());
    for &(e, m) in targets {
        let mut sl = Vec::new();
        relaxed_slots(root, q, e, m, all_dead, stays, occ, &mut sl);
        raw_per.push((e, m, sl));
    }
    let mut overlap_multi: u128 = 0;
    if root.multi_mask != 0 && targets.len() >= 2 {
        let mut once_h = [0 as Bb; 128];
        for (_, _, sl) in &raw_per {
            let mut cur_h = [0 as Bb; 128];
            let mut cur_f: u128 = 0;
            for &(f, h, _) in sl {
                if has(root.multi_mask, f as u8) {
                    cur_h[f] |= bit(h);
                    cur_f |= bit(f as u8);
                }
            }
            let mut m = cur_f;
            while m != 0 {
                let f = m.trailing_zeros() as usize;
                m &= m - 1;
                if once_h[f] & cur_h[f] != 0 {
                    overlap_multi |= bit(f as u8);
                }
                once_h[f] |= cur_h[f];
            }
        }
    }
    let mut per: Vec<(u32, Vec<(usize, u8, u32, bool)>)> = Vec::with_capacity(targets.len());
    for (e, m, sl) in raw_per {
        let e_pers = root.base.effective_persistent_at(root.enemies[e].cell);
        // For non-overlapping exilable friends: any hex not in `non_ex_orig` can never conflict with
        // `stay_h` and dominates all other hexes of that friend on this target (encoded with `NO_CELL`).
        // Overlapping multi-attackers keep all distinct hexes so the single-hex lock stays exact.
        let mut ex_safe_best = vec![0u32; nf];
        for &(f, h, d) in &sl {
            if can_ex[f] && !has(overlap_multi, f as u8) && !has(non_ex_orig, h) && d > ex_safe_best[f] {
                ex_safe_best[f] = d;
            }
        }
        let mut ex_safe_added = vec![false; nf];
        let mut v: Vec<(usize, u8, u32, bool)> = Vec::with_capacity(sl.len());
        for &(f, h, d) in &sl {
            let is_1star_un = has(root.friend_is_unsummon, f as u8) && !e_pers;
            if can_ex[f] && !has(overlap_multi, f as u8) {
                if ex_safe_best[f] > 0 {
                    if !ex_safe_added[f] {
                        ex_safe_added[f] = true;
                        v.push((f, NO_CELL, ex_safe_best[f], is_1star_un));
                    }
                } else {
                    v.push((f, h, d, is_1star_un));
                }
            } else {
                v.push((f, h, d, is_1star_un));
            }
        }
        v.sort_by_key(|s| (has(overlap_multi, s.0 as u8), Reverse(s.2)));
        per.push((need_of(root, e, m), v));
    }
    // most constrained first
    per.sort_by_key(|(n, v)| (v.len(), Reverse(*n)));
    let homes: Vec<Vec<u8>> = (0..nf)
        .map(|f| match q.dest[f] {
            DestCommit::At(c) => vec![c],
            DestCommit::Exiled => Vec::new(),
            DestCommit::Open if can_ex[f] => Vec::new(),
            DestCommit::Open => root.reach[f]
                .iter()
                .filter(|d| {
                    !has(stays, d.cell)
                        && !has(committed, d.cell)
                        && d.blockers.iter().any(|&b| b & !all_dead == 0)
                })
                .map(|d| d.cell)
                .collect(),
        })
        .collect();
    struct S<'a> {
        per: &'a [(u32, Vec<(usize, u8, u32, bool)>)],
        homes: &'a [Vec<u8>],
        can_ex: &'a [bool],
        orig: &'a [u8],
        overlap_multi: u128,
        used_f: Vec<bool>,
        participated_f: u128,
        locked_h: [u8; 128],
        rem_cap: [u8; 128],
        used_h: Bb,
        stay_h: Bb,
        ex_h_cnt: [u8; NUM_CELLS],
        cstack: Vec<(usize, u32, bool)>,
        nodes: u32,
        out: bool,
        saw_multi_pair: bool,
    }
    fn target(s: &mut S, t: usize) -> bool {
        if t == s.per.len() {
            return homes_match(s);
        }
        let base = s.cstack.len();
        group(s, t, 0, 0, 0, base)
    }
    // Kuhn's augmenting paths: each non-exilable non-attacking friend needs a distinct home outside non-exilable attackers' hexes
    fn homes_match(s: &mut S) -> bool {
        let nf = s.homes.len();
        let mut owner = [u16::MAX; NUM_CELLS];
        fn aug(s: &S, f: usize, seen: &mut Bb, owner: &mut [u16; NUM_CELLS]) -> bool {
            for &c in &s.homes[f] {
                if has(s.used_h, c) || has(*seen, c) {
                    continue;
                }
                *seen |= bit(c);
                let o = owner[c as usize];
                if o == u16::MAX || aug(s, o as usize, seen, owner) {
                    owner[c as usize] = f as u16;
                    return true;
                }
            }
            false
        }
        for f in 0..nf {
            if has(s.participated_f, f as u8) || s.can_ex[f] {
                continue;
            }
            s.nodes += 1;
            let mut seen: Bb = 0;
            if !aug(s, f, &mut seen, &mut owner) {
                return false;
            }
        }
        true
    }
    // choose attackers for target t among its slots from index i on, with `acc` so far
    fn group(s: &mut S, t: usize, i: usize, acc: u32, group_f: u128, base: usize) -> bool {
        s.nodes += 1;
        if s.nodes > RELAXED_BUDGET {
            s.out = true;
            return false;
        }
        let (need, slots) = (&s.per[t].0, &s.per[t].1);
        if acc >= *need {
            if s.overlap_multi == 0 {
                return target(s, t + 1);
            }
            let mut other_dmg = 0u32;
            let mut split_multi = [0usize; NUM_CELLS];
            let mut n_split = 0usize;
            let mut saved = [(0usize, 0u8, false); NUM_CELLS];
            let mut n_saved = 0usize;
            for &(f, eff_d, is_1star_un) in &s.cstack[base..] {
                if !has(s.overlap_multi, f as u8) {
                    other_dmg += eff_d;
                } else if is_1star_un {
                    other_dmg += eff_d;
                    saved[n_saved] = (f, s.rem_cap[f], s.used_f[f]);
                    n_saved += 1;
                    s.rem_cap[f] -= 1;
                    if s.rem_cap[f] == 0 {
                        s.used_f[f] = true;
                    }
                } else {
                    split_multi[n_split] = f;
                    n_split += 1;
                }
            }
            if n_split > 0 {
                if n_split >= 2 {
                    s.saw_multi_pair = true;
                }
                let mut rem_need = (*need).saturating_sub(other_dmg);
                for &f in &split_multi[..n_split] {
                    let spend = rem_need.min(u32::from(s.rem_cap[f])) as u8;
                    rem_need = rem_need.saturating_sub(u32::from(spend));
                    saved[n_saved] = (f, s.rem_cap[f], s.used_f[f]);
                    n_saved += 1;
                    s.rem_cap[f] -= spend;
                    if s.rem_cap[f] == 0 {
                        s.used_f[f] = true;
                    }
                }
            }
            let ok = target(s, t + 1);
            for &(f, prev_cap, prev_used) in &saved[..n_saved] {
                s.rem_cap[f] = prev_cap;
                s.used_f[f] = prev_used;
            }
            return ok;
        }
        let mut seen_f: u128 = 0;
        let mut rest = 0u32;
        let mut avail_split_multi = 0u32;
        for &(f, h, d, is_1star_un) in &slots[i..] {
            if s.used_f[f] || has(group_f, f as u8) || has(seen_f, f as u8) {
                continue;
            }
            let is_ov = has(s.overlap_multi, f as u8);
            if is_ov && s.locked_h[f] != NO_CELL {
                if h != s.locked_h[f] {
                    continue;
                }
            } else if s.can_ex[f] {
                if h != NO_CELL && has(s.stay_h, h) {
                    continue;
                }
            } else if has(s.used_h, h) || (h == s.orig[f] && s.ex_h_cnt[h as usize] > 0) {
                continue;
            }
            seen_f |= bit(f as u8);
            let eff_d = if is_ov && !is_1star_un {
                avail_split_multi += 1;
                u32::from(s.rem_cap[f])
            } else {
                d
            };
            rest += eff_d;
        }
        if acc + rest < *need {
            return false;
        }
        if i == 0 && avail_split_multi >= 2 {
            s.saw_multi_pair = true;
        }
        for j in i..slots.len() {
            let (f, h, dmg, is_1star_un) = s.per[t].1[j];
            let f_ex = s.can_ex[f];
            if s.used_f[f] || has(group_f, f as u8) {
                continue;
            }
            let is_ov = has(s.overlap_multi, f as u8);
            let newly_locked = if is_ov && s.locked_h[f] != NO_CELL {
                if h != s.locked_h[f] {
                    continue;
                }
                false
            } else {
                if f_ex {
                    if h != NO_CELL && has(s.stay_h, h) {
                        continue;
                    }
                } else if has(s.used_h, h) || (h == s.orig[f] && s.ex_h_cnt[h as usize] > 0) {
                    continue;
                }
                true
            };
            let eff_d = if is_ov && !is_1star_un {
                u32::from(s.rem_cap[f])
            } else {
                dmg
            };
            if newly_locked {
                if is_ov {
                    s.locked_h[f] = h;
                } else {
                    s.used_f[f] = true;
                }
                s.participated_f |= bit(f as u8);
                if f_ex {
                    if h != NO_CELL {
                        s.ex_h_cnt[h as usize] += 1;
                    }
                } else {
                    s.used_h |= bit(h);
                    if h == s.orig[f] {
                        s.stay_h |= bit(h);
                    }
                }
            }
            s.cstack.push((f, eff_d, is_1star_un));
            let ok = group(s, t, j + 1, acc + eff_d, group_f | bit(f as u8), base);
            s.cstack.pop();
            if newly_locked {
                if is_ov {
                    s.locked_h[f] = NO_CELL;
                } else {
                    s.used_f[f] = false;
                }
                s.participated_f &= !bit(f as u8);
                if f_ex {
                    if h != NO_CELL {
                        s.ex_h_cnt[h as usize] -= 1;
                    }
                } else {
                    s.used_h &= !bit(h);
                    if h == s.orig[f] {
                        s.stay_h &= !bit(h);
                    }
                }
            }
            if ok {
                return true;
            }
            if s.out {
                return false;
            }
        }
        false
    }
    let mut rem_cap = [1u8; 128];
    for f in 0..nf {
        rem_cap[f] = root.friend_multi_cap[f];
    }
    let mut st = S {
        per: &per,
        homes: &homes,
        can_ex: &can_ex,
        orig: &orig,
        overlap_multi,
        used_f: vec![false; nf],
        participated_f: 0,
        locked_h: [NO_CELL; 128],
        rem_cap,
        used_h: 0,
        stay_h: 0,
        ex_h_cnt: [0; NUM_CELLS],
        cstack: Vec::with_capacity(16),
        nodes: 0,
        out: false,
        saw_multi_pair: false,
    };
    let found = target(&mut st, 0);
    if found {
        Some(true)
    } else if st.out || st.saw_multi_pair {
        None
    } else {
        Some(false)
    }
}

/// `LEGAL_BLK=0` turns [`blocker_assignment`] off.
fn blk_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_var("LEGAL_BLK").map_or(true, |v| v != "0"))
}

/// Tighter node budget for [`blocker_assignment`] during option-filter [`disprove`]: rare deep calls
/// degrade soundly to `None` (pending) rather than stalling option enumeration.
const DISPROVE_BLK_BUDGET: u32 = 2048;

/// Summary of a successful [`blocker_assignment`] solution, used by [`MoveDisproveCtx`] /
/// [`NodeMoveDisproveCtx`] to certify other non-conflicting destinations in O(1).
#[derive(Clone, Copy, Debug)]
struct BlkCert {
    used_f: u128,
    used_h: Bb,
    ex_h: Bb,
    homes_h: Bb,
    dead_bb: Bb,
}

/// (2026-11-15) [`relaxed_assignment`] with path blockers paying their way: choosing an attacker's slot also chooses
/// one of its path's minimal blocker sets, and those enemies (not already targets; never one committed to stay)
/// become targets needing attacking groups of their own -- from friends not used anywhere else (a friend attacks
/// once) on hexes not used anywhere else (an attacker ends where it attacks from). Exhaustive within
/// `budget` nodes: `Some(false)` means no assignment exists, so no legal turn does (a legal turn's removals,
/// attackers and the blockers each attacker's path actually had removed form one); `None`: out of budget.
/// Relaxed: the order of events (beyond a blocker before its attacker's move), final hexes of non-attackers only by
/// the matching of [`relaxed_assignment`].
#[derive(Clone, Copy)]
struct BlkSlot {
    f: u8,
    h: u8,
    is_orig: bool,
    is_1star_un: bool,
    d: u32,
    a0: u32,
    an: u32,
}

/// a target: enemy, its need, its slots `slots[s0..s0 + sn]` (by damage, best first)
#[derive(Clone, Copy)]
struct BlkTg {
    e: usize,
    need: u32,
    s0: u32,
    sn: u32,
}

struct BlkBufs {
    homes: Vec<Bb>,
    tl: Vec<BlkTg>,
    slots: Vec<BlkSlot>,
    alts: Vec<Bb>,
    chosen: Vec<(usize, u8, usize, Bb)>,
    cstack: Vec<(usize, bool)>,
    graph: Vec<(u128, u128)>,
    ex_h_cnt: [u8; NUM_CELLS],
}

impl Default for BlkBufs {
    fn default() -> Self {
        Self {
            homes: Vec::new(),
            tl: Vec::new(),
            slots: Vec::new(),
            alts: Vec::new(),
            chosen: Vec::new(),
            cstack: Vec::new(),
            graph: Vec::new(),
            ex_h_cnt: [0; NUM_CELLS],
        }
    }
}

thread_local! {
    static BLK_SCRATCH: RefCell<BlkBufs> = const {
        RefCell::new(BlkBufs {
            homes: Vec::new(),
            tl: Vec::new(),
            slots: Vec::new(),
            alts: Vec::new(),
            chosen: Vec::new(),
            cstack: Vec::new(),
            graph: Vec::new(),
            ex_h_cnt: [0; NUM_CELLS],
        })
    };
}

#[allow(clippy::too_many_arguments)]
fn blocker_assignment_in(
    root: &Root,
    q: &Query,
    targets: &[(usize, Mode)],
    all_dead: Bb,
    occ: Option<&OccView>,
    win: bool,
    budget: u32,
    seed_used_f: u128,
    cert_out: Option<&mut BlkCert>,
) -> Option<bool> {
    blocker_assignment_cert(root, q, targets, all_dead, occ, win, budget, seed_used_f, cert_out, None)
}

#[allow(clippy::too_many_arguments)]
fn blocker_assignment_cert(
    root: &Root,
    q: &Query,
    targets: &[(usize, Mode)],
    all_dead: Bb,
    occ: Option<&OccView>,
    win: bool,
    budget: u32,
    seed_used_f: u128,
    cert_out: Option<&mut BlkCert>,
    chosen_out: Option<&mut Vec<(u8, u8, u8, bool)>>,
) -> Option<bool> {
    BLK_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut b) => blocker_assignment_with_bufs(
            root,
            q,
            targets,
            all_dead,
            occ,
            win,
            budget,
            seed_used_f,
            cert_out,
            chosen_out,
            &mut b,
        ),
        Err(_) => {
            let mut b = BlkBufs::default();
            blocker_assignment_with_bufs(
                root,
                q,
                targets,
                all_dead,
                occ,
                win,
                budget,
                seed_used_f,
                cert_out,
                chosen_out,
                &mut b,
            )
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn blocker_assignment_with_bufs(
    root: &Root,
    q: &Query,
    targets: &[(usize, Mode)],
    all_dead: Bb,
    occ: Option<&OccView>,
    win: bool,
    budget: u32,
    seed_used_f: u128,
    cert_out: Option<&mut BlkCert>,
    chosen_out: Option<&mut Vec<(u8, u8, u8, bool)>>,
    bufs: &mut BlkBufs,
) -> Option<bool> {
    // (2026-11-15) flat arenas, no per-slot allocations: the search usually succeeds on its first path, so its setup
    // was most of its cost
    struct Cx<'a> {
        root: &'a Root,
        q: &'a Query,
        all_dead: Bb,
        stays: Bb,
        occ: Option<&'a OccView>,
        homes: &'a [Bb],
        win: bool,
        has_at: u128,
        committed: Bb,
        committed_stay: Bb,
        can_exile: u128,
        open_non_ex: u128,
        has_dup_commit: bool,
        seed_used_f: u128,
        fin_of: [u8; NUM_CELLS],
        non_ex_move_hexes: Bb,
        overlap_multi: u128,
        budget: u32,
    }
    struct St<'a> {
        tl: &'a mut Vec<BlkTg>,
        slots: &'a mut Vec<BlkSlot>,
        alts: &'a mut Vec<Bb>,
        inlist: Bb,
        used_f: u128,
        participated_f: u128,
        locked_h: [u8; 128],
        locked_b: [Bb; 128],
        rem_cap: [u8; 128],
        used_h: Bb,
        stay_h: Bb,
        ex_h_cnt: &'a mut [u8; NUM_CELLS],
        ex_h_dirty: Bb,
        nodes: u32,
        out: bool,
        saw_multi_pair: bool,
        homes_owned: Bb,
        /// (friend, attack hex, target, chosen blocker set) of every chosen slot
        chosen: &'a mut Vec<(usize, u8, usize, Bb)>,
        /// (2026-11-15) the chosen slots of every target level, one stack `(slot_idx, newly_locked)`
        cstack: &'a mut Vec<(usize, bool)>,
        /// (2026-11-16) [`ordered`]'s event graph, (hard, soft) per event: sized to the events each call (two
        /// zeroed 128-entry arrays before)
        graph: &'a mut Vec<(u128, u128)>,
    }
    fn push_target(cx: &Cx, s: &mut St, e: usize, m: Mode) {
        let (root, en) = (cx.root, cx.root.enemies[e]);
        let en_need = need(&root.base, en.cell);
        let en_pers = root.base.effective_persistent_at(en.cell);
        let s0 = s.slots.len();
        // (2026-11-15) [`relaxed_slots`] fused in: one pass over each slot's blocker sets (every alternative kept
        // here passes its "some set open" tests, so a slot it drops would have no alternative here either; the
        // same slots in the same order)
        let blk_h = if cx.win { cx.committed_stay } else { cx.committed };
        // Track non-overlapping exilable friends that already have a dominating blocker-free non-friend-origin slot.
        let mut ex_dom: u128 = 0;
        // (2026-11-15) the enemy's precomputed slots ([`Root::eslots`]): only the query's filters here
        let sls = &root.eslots[e];
        let mut idx = 0;
        while idx < sls.len() {
            let h = sls[idx].h;
            if has(cx.stays, h) {
                while idx < sls.len() && sls[idx].h == h {
                    idx += 1;
                }
                continue;
            }
            let g_at_h = root.friend_at[h as usize];
            while idx < sls.len() && sls[idx].h == h {
                let slot = sls[idx];
                idx += 1;
                let f = slot.f as usize;
                let f_ex = has(cx.can_exile, slot.f);
                let is_ov = has(cx.overlap_multi, slot.f);
                if f_ex && !is_ov && has(ex_dom, slot.f) {
                    continue;
                }
                let d = match m {
                    Mode::Kill => slot.kd(),
                    Mode::Unsummon => u32::from(slot.un()),
                    Mode::Either if slot.un() => en_need,
                    Mode::Either => slot.kd(),
                };
                // attacks_from's query part: committed non-exiling friend only from its committed hex (or origin on win);
                // committed stayers permanently block `h`; committed movers only block non-exilable friends when `!cx.win`.
                let is_orig = slot.is_orig();
                if d == 0
                    || cx.q.dest[f].at().is_some_and(|x| x != h && !(cx.win && is_orig))
                    || if f_ex {
                        has(cx.committed_stay, h)
                    } else {
                        has(blk_h, h) && cx.q.dest[f] != DestCommit::At(h) && !(cx.win && is_orig)
                    }
                {
                    continue;
                }
                let open = match cx.occ {
                    Some(o) => {
                        if g_at_h != u8::MAX && g_at_h as usize != f && !o.has_left(g_at_h as usize) {
                            continue;
                        }
                        o.open(root, f, h)
                    }
                    None => cx.all_dead,
                };
                let a0 = s.alts.len();
                let mut zero = false;
                if slot.is_free() {
                    zero = true;
                } else {
                    if open == 0 || cx.all_dead == 0 {
                        continue;
                    }
                    for &b in &root.reach[f][slot.di as usize].blockers {
                        if b & !open == 0 && b & !cx.all_dead == 0 && b & cx.stays == 0 && !has(b, en.cell) {
                            if b == 0 {
                                zero = true;
                                break;
                            }
                            s.alts.push(b);
                        }
                    }
                }
                if zero {
                    // an open path dominates every blocker set
                    s.alts.truncate(a0);
                    s.alts.push(0);
                } else if s.alts.len() - a0 > 1 {
                    // a superset of another alternative never helps (more targets, more order constraints)
                    let mut k = a0;
                    while k < s.alts.len() {
                        let b = s.alts[k];
                        if s.alts[a0..].iter().enumerate().any(|(x, &c)| a0 + x != k && c != b && c & !b == 0) {
                            s.alts.remove(k);
                        } else {
                            k += 1;
                        }
                    }
                    s.alts[a0..].sort_unstable();
                }
                let an = s.alts.len() - a0;
                if an == 0 {
                    continue;
                }
                let is_1star_un = has(root.friend_is_unsummon, slot.f) && !en_pers;
                if f_ex && !is_ov {
                    let is_free_b0 = zero && (is_orig || g_at_h == u8::MAX);
                    if is_free_b0 {
                        // Strictly dominates every other slot of exilable `f` on target `e` (out-degree 0 in
                        // `ordered`, zero blockers, never collides with `stay_h` / `ex_h_cnt`).
                        ex_dom |= bit(slot.f);
                        let mut k = s0;
                        while k < s.slots.len() {
                            if s.slots[k].f == slot.f {
                                s.slots.swap_remove(k);
                            } else {
                                k += 1;
                            }
                        }
                        s.slots.push(BlkSlot { f: slot.f, h, is_orig, is_1star_un, d, a0: a0 as u32, an: an as u32 });
                        continue;
                    }
                    // Free-hex dedup for exilable `f`: two hexes with identical blocker alternatives where
                    // neither holds a starting friend, committed dest, or non-exilable move candidate are
                    // 100% isomorphic across `group`/`alts`/`ordered`/`homes_ok`/`stay_h`.
                    if g_at_h == u8::MAX
                        && cx.fin_of[h as usize] == u8::MAX
                        && !has(cx.non_ex_move_hexes, h)
                    {
                        let new_alts = &s.alts[a0..a0 + an];
                        let dup = s.slots[s0..].iter().any(|prev| {
                            prev.f == slot.f
                                && root.friend_at[prev.h as usize] == u8::MAX
                                && cx.fin_of[prev.h as usize] == u8::MAX
                                && !has(cx.non_ex_move_hexes, prev.h)
                                && &s.alts[prev.a0 as usize..(prev.a0 + prev.an) as usize] == new_alts
                        });
                        if dup {
                            s.alts.truncate(a0);
                            continue;
                        }
                    }
                }
                s.slots.push(BlkSlot { f: slot.f, h, is_orig, is_1star_un, d, a0: a0 as u32, an: an as u32 });
            }
        }
        if cx.overlap_multi != 0 {
            s.slots[s0..].sort_unstable_by_key(|x| (has(cx.overlap_multi, x.f), Reverse(x.d)));
        } else {
            s.slots[s0..].sort_unstable_by_key(|x| Reverse(x.d));
        }
        s.tl.push(BlkTg { e, need: need_of(root, e, m), s0: s0 as u32, sn: (s.slots.len() - s0) as u32 });
    }
    fn mode_of(cx: &Cx, x: usize) -> Mode {
        match cx.q.fate[x] {
            Fate::Kill => Mode::Kill,
            Fate::Unsummon => Mode::Unsummon,
            _ if !cx.root.base.can_enemy_have_unsummon_fate(cx.root.enemies[x].cell) => Mode::Kill,
            _ => Mode::Either,
        }
    }
    fn target(cx: &Cx, s: &mut St, t: usize) -> bool {
        if t == s.tl.len() {
            s.nodes += 1;
            if s.nodes > cx.budget {
                s.out = true;
                return false;
            }
            let ok = ordered(cx, s.chosen, s.graph);
            return ok && (cx.win || homes_ok(cx, s));
        }
        // Forward damage check on strictly later targets `(t + 1)..s.tl.len()` (`group` checks `t` immediately).
        for t2 in (t + 1)..s.tl.len() {
            let tg = s.tl[t2];
            let (lo, hi) = (tg.s0 as usize, (tg.s0 + tg.sn) as usize);
            let mut seen_f: u128 = 0;
            let mut avail = 0u32;
            for &sl in &s.slots[lo..hi] {
                if has(s.used_f, sl.f) || has(seen_f, sl.f) {
                    continue;
                }
                let is_ov = has(cx.overlap_multi, sl.f);
                if is_ov && s.locked_h[sl.f as usize] != NO_CELL {
                    if sl.h != s.locked_h[sl.f as usize] {
                        continue;
                    }
                } else {
                    if has(s.stay_h, sl.h) {
                        continue;
                    }
                    if !has(cx.can_exile, sl.f)
                        && (has(s.used_h, sl.h) || (sl.is_orig && s.ex_h_cnt[sl.h as usize] > 0))
                    {
                        continue;
                    }
                }
                seen_f |= bit(sl.f);
                avail += if is_ov && !sl.is_1star_un {
                    u32::from(s.rem_cap[sl.f as usize])
                } else {
                    sl.d
                };
                if avail >= tg.need {
                    break;
                }
            }
            if avail < tg.need {
                return false;
            }
        }
        let base = s.cstack.len();
        group(cx, s, t, 0, 0, 0, base)
    }
    // The chosen events can be put in an order: a removal after its moving attackers' moves, a move after its
    // chosen (an attacker) or certain (a committed mover: every blocker set's common enemies) blockers' removals, a
    // move onto a friend's hex after that friend's move (soft: a rotation moves together), and a non-exilable
    // mover to `h` strictly after any exilable relay mover using `h` (hard: relay must move, attack, and exile
    // before the permanent occupant enters `h`). A cycle through a hard edge has no order.
    fn ordered(cx: &Cx, chosen: &[(usize, u8, usize, Bb)], g: &mut Vec<(u128, u128)>) -> bool {
        // (2026-11-15) the event graph as bitmasks (events = enemies then friends, < 128): `g[v].0` / `g[v].1` (hard
        // / soft) are the events v needs first. Some cycle has a hard edge iff some hard edge v -> u has u reaching v.
        let (root, q) = (cx.root, cx.q);
        let (ne, nf) = (root.enemies.len(), root.friends.len());
        g.clear();
        g.resize(ne + nf, (0, 0));
        // the events with hard edges
        let mut hm: u128 = 0;
        let mut dest = [u8::MAX; 128];
        let mut chosen_f: u128 = 0;
        // If no friend vertex has a hard outgoing edge, every hard edge is `enemy -> friend` and no path
        // from a friend can reach an enemy, so no cycle can contain a hard edge.
        let mut any_friend_hard = false;
        if !cx.win {
            for f in 0..nf {
                if let Some(c) = q.dest[f].at().filter(|&c| c != root.friends[f].cell) {
                    dest[f] = c;
                }
            }
        }
        let ev = |b: Bb| cells(b).fold(0u128, |m, c| m | bit(root.enemy_at[c as usize] as u8));
        for &(f, h, e, b) in chosen {
            chosen_f |= bit(f as u8);
            if h != root.friends[f].cell {
                dest[f] = h;
                g[e].0 |= bit((ne + f) as u8);
                hm |= bit(e as u8);
                if b != 0 {
                    g[ne + f].0 |= ev(b);
                    hm |= bit((ne + f) as u8);
                    any_friend_hard = true;
                }
            }
        }
        // Record non-exilable movers by their destination hex so exilable relays on the same hex add
        // the necessary hard ordering edge `move(p) depends on move(r)`.
        let mut perm_dest_of = [u8::MAX; NUM_CELLS];
        let can_use_om = !cx.win && cx.has_at != 0 && cx.all_dead != 0;
        let mut om_opt = None;
        for f in 0..nf {
            let c = dest[f];
            if c == u8::MAX {
                continue;
            }
            if !has(cx.can_exile, f as u8) && (c as usize) < NUM_CELLS {
                perm_dest_of[c as usize] = f as u8;
            }
            if can_use_om && !has(chosen_f, f as u8) && !has(root.free_bb[f], c) {
                if let Some(di) = root.dest_index(f, c) {
                    if let Ok(pos) = root.blocked_di[f].binary_search(&(di as u8)) {
                        let om = om_opt.get_or_insert_with(|| {
                            let mut om = root.ord_memo.borrow_mut();
                            let ord_len = root.blocked_ord_off[nf] as usize;
                            if om.2.len() != ord_len || om.0 != cx.all_dead || om.1 == u32::MAX {
                                if om.2.len() != ord_len || om.1 == u32::MAX {
                                    om.2.clear();
                                    om.2.resize(ord_len, (0, 0));
                                    om.1 = 0;
                                }
                                om.0 = cx.all_dead;
                                om.1 += 1;
                            }
                            om
                        });
                        let om_stamp = om.1;
                        let slot_idx = root.blocked_ord_off[f] as usize + pos;
                        let slot = &mut om.2[slot_idx];
                        let e = if slot.0 == om_stamp {
                            slot.1
                        } else {
                            let common = root.reach[f][di]
                                .blockers
                                .iter()
                                .filter(|&&b| b & !cx.all_dead == 0)
                                .fold(!0 as Bb, |a, &b| a & b);
                            let res = if common != !0 && common != 0 { ev(common) } else { 0 };
                            *slot = (om_stamp, res);
                            res
                        };
                        if e != 0 {
                            g[ne + f].0 |= e;
                            hm |= bit((ne + f) as u8);
                            any_friend_hard = true;
                        }
                    }
                }
            }
            let gi = root.friend_at[c as usize];
            if gi != u8::MAX && gi as usize != f && dest[gi as usize] != u8::MAX {
                g[ne + f].1 |= bit((ne + gi as usize) as u8);
            }
        }
        for &(r, h, _, _) in chosen {
            if has(cx.can_exile, r as u8) && h != root.friends[r].cell {
                let p = perm_dest_of[h as usize];
                if p != u8::MAX && p as usize != r {
                    g[ne + p as usize].0 |= bit((ne + r) as u8);
                    hm |= bit((ne + p as usize) as u8);
                    any_friend_hard = true;
                }
            }
        }
        if !any_friend_hard {
            return true;
        }
        while hm != 0 {
            let v = hm.trailing_zeros() as usize;
            hm &= hm - 1;
            let hv = g[v].0;
            if has(hv, v as u8) {
                return false;
            }
            // Multi-source BFS: does any hard-neighbor `u ∈ g[v].0` transitively reach `v`?
            let mut seen: u128 = hv;
            let mut front: u128 = hv;
            while front != 0 {
                let mut next: u128 = 0;
                let mut fr = front;
                while fr != 0 {
                    let x = fr.trailing_zeros() as usize;
                    fr &= fr - 1;
                    next |= g[x].0 | g[x].1;
                }
                if has(next, v as u8) {
                    return false;
                }
                front = next & !seen;
                seen |= next;
            }
        }
        true
    }
    fn homes_ok(cx: &Cx, s: &mut St) -> bool {
        let busy_f = s.participated_f | cx.seed_used_f;
        if !cx.has_dup_commit
            && (cx.has_at & cx.seed_used_f) == 0
            && cx.open_non_ex.count_ones() <= 1
        {
            let comm_owned = cx.committed & !s.used_h;
            if cx.open_non_ex == 0 {
                s.homes_owned = comm_owned;
                return true;
            }
            let uf = cx.open_non_ex.trailing_zeros() as usize;
            if has(busy_f, uf as u8) {
                s.homes_owned = comm_owned;
                return true;
            }
            let avail = cx.homes[uf] & !s.used_h;
            if avail == 0 {
                return false;
            }
            let c = cx.root.friends[uf].cell;
            let uh = if has(avail, c) {
                bit(c)
            } else {
                s.nodes += 1;
                bit(avail.trailing_zeros() as u8)
            };
            s.homes_owned = comm_owned | uh;
            return true;
        }
        let mut owner = [u16::MAX; NUM_CELLS];
        let mut owned_bb: Bb = 0;
        fn aug(cx: &Cx, s: &St, f: usize, seen: &mut Bb, owner: &mut [u16; NUM_CELLS], owned_bb: &mut Bb) -> bool {
            for c in cells(cx.homes[f] & !s.used_h & !*seen) {
                *seen |= bit(c);
                let o = owner[c as usize];
                if o == u16::MAX {
                    owner[c as usize] = f as u16;
                    *owned_bb |= bit(c);
                    return true;
                }
                if aug(cx, s, o as usize, seen, owner, owned_bb) {
                    owner[c as usize] = f as u16;
                    return true;
                }
            }
            false
        }
        // (2026-11-15) first every friend that can keep its own (or committed) hex, then augmenting paths for the rest
        let mut rest: u128 = 0;
        let nf = cx.homes.len();
        let mut fm: u128 = if nf >= 128 { !0 } else { (1u128 << nf) - 1 };
        fm &= !(busy_f | cx.can_exile);
        while fm != 0 {
            let f = fm.trailing_zeros() as usize;
            fm &= fm - 1;
            let c = cx.q.dest[f].at().unwrap_or(cx.root.friends[f].cell);
            if has(cx.homes[f] & !s.used_h, c) && owner[c as usize] == u16::MAX {
                owner[c as usize] = f as u16;
                owned_bb |= bit(c);
            } else {
                rest |= bit(f as u8);
            }
        }
        while rest != 0 {
            let f = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            s.nodes += 1;
            let mut seen: Bb = 0;
            if !aug(cx, s, f, &mut seen, &mut owner, &mut owned_bb) {
                return false;
            }
        }
        s.homes_owned = owned_bb;
        true
    }
    fn group(cx: &Cx, s: &mut St, t: usize, i: usize, acc: u32, group_f: u128, base: usize) -> bool {
        s.nodes += 1;
        if s.nodes > cx.budget {
            s.out = true;
            return false;
        }
        let tg = s.tl[t];
        if acc >= tg.need {
            if cx.overlap_multi == 0 {
                return alts(cx, s, t, base, 0);
            }
            let mut other_dmg = 0u32;
            let mut split_multi = [0u8; NUM_CELLS];
            let mut n_split = 0usize;
            let mut saved = [(0u8, 0u8); NUM_CELLS];
            let mut n_saved = 0usize;
            let prev_used_f = s.used_f;
            for &(slot_idx, _) in &s.cstack[base..] {
                let sl = s.slots[slot_idx];
                if !has(cx.overlap_multi, sl.f) {
                    other_dmg += sl.d;
                } else if sl.is_1star_un {
                    other_dmg += sl.d;
                    let fi = sl.f as usize;
                    saved[n_saved] = (sl.f, s.rem_cap[fi]);
                    n_saved += 1;
                    s.rem_cap[fi] -= 1;
                    if s.rem_cap[fi] == 0 {
                        s.used_f |= bit(sl.f);
                    }
                } else {
                    split_multi[n_split] = sl.f;
                    n_split += 1;
                }
            }
            if n_split > 0 {
                if n_split >= 2 {
                    s.saw_multi_pair = true;
                }
                let mut rem_need = tg.need.saturating_sub(other_dmg);
                for &f in &split_multi[..n_split] {
                    let fi = f as usize;
                    let spend = rem_need.min(u32::from(s.rem_cap[fi])) as u8;
                    rem_need = rem_need.saturating_sub(u32::from(spend));
                    saved[n_saved] = (f, s.rem_cap[fi]);
                    n_saved += 1;
                    s.rem_cap[fi] -= spend;
                    if s.rem_cap[fi] == 0 {
                        s.used_f |= bit(f);
                    }
                }
            }
            let ok = alts(cx, s, t, base, 0);
            for &(f, prev_cap) in &saved[..n_saved] {
                s.rem_cap[f as usize] = prev_cap;
            }
            s.used_f = prev_used_f;
            return ok;
        }
        let (lo, hi) = ((tg.s0 as usize) + i, (tg.s0 + tg.sn) as usize);
        let mut seen_f: u128 = 0;
        let mut rest = 0u32;
        let mut avail_split_multi = 0u32;
        for x in &s.slots[lo..hi] {
            if has(s.used_f, x.f) || has(group_f, x.f) || has(seen_f, x.f) {
                continue;
            }
            let is_ov = has(cx.overlap_multi, x.f);
            if is_ov && s.locked_h[x.f as usize] != NO_CELL {
                if x.h != s.locked_h[x.f as usize] {
                    continue;
                }
            } else {
                if has(s.stay_h, x.h) {
                    continue;
                }
                if !has(cx.can_exile, x.f)
                    && (has(s.used_h, x.h) || (x.is_orig && s.ex_h_cnt[x.h as usize] > 0))
                {
                    continue;
                }
            }
            seen_f |= bit(x.f);
            rest += if is_ov && !x.is_1star_un {
                avail_split_multi += 1;
                u32::from(s.rem_cap[x.f as usize])
            } else {
                x.d
            };
        }
        if acc + rest < tg.need {
            return false;
        }
        if i == 0 && avail_split_multi >= 2 {
            s.saw_multi_pair = true;
        }
        for j in lo..hi {
            let sl = s.slots[j];
            if has(s.used_f, sl.f) || has(group_f, sl.f) {
                continue;
            }
            let f_ex = has(cx.can_exile, sl.f);
            let is_stay = !f_ex && sl.is_orig;
            let is_ov = has(cx.overlap_multi, sl.f);
            let newly_locked = if is_ov && s.locked_h[sl.f as usize] != NO_CELL {
                if sl.h != s.locked_h[sl.f as usize] {
                    continue;
                }
                false
            } else {
                if has(s.stay_h, sl.h)
                    || (!f_ex && (has(s.used_h, sl.h) || (is_stay && s.ex_h_cnt[sl.h as usize] > 0)))
                {
                    continue;
                }
                true
            };
            let eff_d = if is_ov && !sl.is_1star_un {
                u32::from(s.rem_cap[sl.f as usize])
            } else {
                sl.d
            };
            if newly_locked {
                if is_ov {
                    s.locked_h[sl.f as usize] = sl.h;
                } else {
                    s.used_f |= bit(sl.f);
                }
                s.participated_f |= bit(sl.f);
                if f_ex {
                    s.ex_h_cnt[sl.h as usize] += 1;
                    s.ex_h_dirty |= bit(sl.h);
                } else {
                    s.used_h |= bit(sl.h);
                    if is_stay {
                        s.stay_h |= bit(sl.h);
                    }
                }
            }
            s.cstack.push((j, newly_locked));
            let ok = group(cx, s, t, j + 1 - tg.s0 as usize, acc + eff_d, group_f | bit(sl.f), base);
            s.cstack.pop();
            if newly_locked {
                if is_ov {
                    s.locked_h[sl.f as usize] = NO_CELL;
                } else {
                    s.used_f &= !bit(sl.f);
                }
                s.participated_f &= !bit(sl.f);
                if f_ex {
                    s.ex_h_cnt[sl.h as usize] -= 1;
                } else {
                    s.used_h &= !bit(sl.h);
                    if is_stay {
                        s.stay_h &= !bit(sl.h);
                    }
                }
            }
            if ok {
                return true;
            }
            if s.out {
                return false;
            }
        }
        false
    }
    // one blocker set per chosen slot; its new enemies join the targets
    fn alts(cx: &Cx, s: &mut St, t: usize, base: usize, k: usize) -> bool {
        if base + k == s.cstack.len() {
            return target(cx, s, t + 1);
        }
        s.nodes += 1;
        if s.nodes > cx.budget {
            s.out = true;
            return false;
        }
        let (slot_idx, newly_locked) = s.cstack[base + k];
        let sl = s.slots[slot_idx];
        let e = s.tl[t].e;
        if !newly_locked {
            // `sl.f` already moved to `sl.h` with blocker set `s.locked_b[sl.f]`; `e` cannot be on its path.
            if has(s.locked_b[sl.f as usize], cx.root.enemies[e].cell) {
                return false;
            }
            s.chosen.push((sl.f as usize, sl.h, e, 0));
            let ok = alts(cx, s, t, base, k + 1);
            s.chosen.pop();
            return ok;
        }
        let is_ov = has(cx.overlap_multi, sl.f);
        for ai in sl.a0..sl.a0 + sl.an {
            let b = s.alts[ai as usize];
            let new = b & !s.inlist;
            let (tl0, sl0, al0) = (s.tl.len(), s.slots.len(), s.alts.len());
            if is_ov {
                s.locked_b[sl.f as usize] = b;
            }
            s.chosen.push((sl.f as usize, sl.h, e, b));
            for c in cells(new) {
                let x = cx.root.enemy_at[c as usize] as usize;
                push_target(cx, s, x, mode_of(cx, x));
            }
            s.inlist |= new;
            if alts(cx, s, t, base, k + 1) {
                return true;
            }
            s.chosen.pop();
            s.tl.truncate(tl0);
            s.slots.truncate(sl0);
            s.alts.truncate(al0);
            s.inlist &= !new;
            if s.out {
                return false;
            }
        }
        if is_ov {
            s.locked_b[sl.f as usize] = 0;
        }
        false
    }
    let homes = &mut bufs.homes;
    let tl = &mut bufs.tl;
    let slots = &mut bufs.slots;
    let alts = &mut bufs.alts;
    let chosen = &mut bufs.chosen;
    let cstack = &mut bufs.cstack;
    let graph = &mut bufs.graph;
    let ex_h_cnt = &mut bufs.ex_h_cnt;
    cstack.clear();
    homes.clear();
    tl.clear();
    slots.clear();
    alts.clear();
    chosen.clear();
    let stays = stay_bb(root, q);
    let nf = root.friends.len();
    let mut has_at: u128 = 0;
    let mut committed: Bb = 0;
    let mut fin_of = [u8::MAX; NUM_CELLS];
    let mut open_non_ex: u128 = 0;
    let mut has_dup_commit = false;
    for f in 0..nf {
        match q.dest[f] {
            DestCommit::At(c) => {
                has_at |= bit(f as u8);
                if (c as usize) < NUM_CELLS {
                    if has(committed, c) {
                        has_dup_commit = true;
                    }
                    committed |= bit(c);
                    fin_of[c as usize] = f as u8;
                } else {
                    has_dup_commit = true;
                }
            }
            DestCommit::Exiled => {}
            DestCommit::Open => {
                if !has(root.non_necro_mask, f as u8) {
                    open_non_ex |= bit(f as u8);
                }
            }
        }
    }
    let can_exile = root.non_necro_mask & !has_at;
    let committed_stay = if has_at != 0 { committed_stay_bb(root, q) } else { 0 };
    let mut non_ex_move_hexes: Bb = 0;
    if open_non_ex == 0 {
        homes.extend((0..nf).map(|f| match q.dest[f] {
            DestCommit::At(c) => bit(c),
            DestCommit::Exiled | DestCommit::Open => 0,
        }));
    } else if open_non_ex.count_ones() == 1 {
        let uf = open_non_ex.trailing_zeros() as usize;
        let mut h = root.free_bb[uf];
        if all_dead != 0 {
            for &di in &root.blocked_di[uf] {
                let d = &root.reach[uf][di as usize];
                if d.blockers.iter().any(|&b| b & !all_dead == 0) {
                    h |= bit(d.cell);
                }
            }
        }
        non_ex_move_hexes = h & !bit(root.friends[uf].cell);
        homes.extend((0..nf).map(|f| match q.dest[f] {
            DestCommit::At(c) => bit(c),
            DestCommit::Exiled => 0,
            DestCommit::Open if !win && f == uf => h & !(stays | committed),
            DestCommit::Open => 0,
        }));
    } else {
        let mut memo = root.homes_memo.borrow_mut();
        if memo.as_ref().is_none_or(|m| m.0 != all_dead) {
            let mut raw = memo.take().map(|m| m.1).unwrap_or_default();
            raw.clear();
            raw.extend((0..nf).map(|f| {
                let mut h = root.free_bb[f];
                if all_dead != 0 {
                    for &di in &root.blocked_di[f] {
                        let d = &root.reach[f][di as usize];
                        if d.blockers.iter().any(|&b| b & !all_dead == 0) {
                            h |= bit(d.cell);
                        }
                    }
                }
                h
            }));
            *memo = Some((all_dead, raw));
        }
        let raw = &memo.as_ref().expect("just set").1;
        let mut m = open_non_ex;
        while m != 0 {
            let f = m.trailing_zeros() as usize;
            m &= m - 1;
            non_ex_move_hexes |= raw[f] & !bit(root.friends[f].cell);
        }
        homes.extend((0..nf).map(|f| match q.dest[f] {
            DestCommit::At(c) => bit(c),
            DestCommit::Exiled => 0,
            DestCommit::Open if win || has(can_exile, f as u8) => 0,
            DestCommit::Open => raw[f] & !(stays | committed),
        }));
    }
    let mut overlap_multi: u128 = 0;
    let live_multi = root.multi_mask & !seed_used_f;
    if live_multi != 0 && (targets.len() >= 2 || (all_dead & !stays).count_ones() >= 2) {
        let blk_h = if win { committed_stay } else { committed };
        let mut once_h = [0 as Bb; 128];
        let mut seen_e: u128 = 0;
        let mut check_enemy = |e: usize, m: Mode, once_h: &mut [Bb; 128], overlap_multi: &mut u128| {
            if has(seen_e, e as u8) {
                return;
            }
            seen_e |= bit(e as u8);
            let en = root.enemies[e];
            let mut cur_h = [0 as Bb; 128];
            let mut cur_f: u128 = 0;
            for &slot in &root.eslots[e] {
                if !has(live_multi, slot.f) || has(*overlap_multi, slot.f) {
                    continue;
                }
                let h = slot.h;
                if has(stays, h) {
                    continue;
                }
                let ok_mode = match m {
                    Mode::Kill => slot.kd() > 0,
                    Mode::Unsummon => slot.un(),
                    Mode::Either => slot.kd() > 0 || slot.un(),
                };
                if !ok_mode {
                    continue;
                }
                let f = slot.f as usize;
                let f_ex = has(can_exile, slot.f);
                let is_orig = slot.is_orig();
                if q.dest[f].at().is_some_and(|x| x != h && !(win && is_orig)) {
                    continue;
                }
                if if f_ex {
                    has(committed_stay, h)
                } else {
                    has(blk_h, h) && q.dest[f] != DestCommit::At(h) && !(win && is_orig)
                } {
                    continue;
                }
                let open = match occ {
                    Some(o) => {
                        let g_at_h = root.friend_at[h as usize];
                        if g_at_h != u8::MAX && g_at_h as usize != f && !o.has_left(g_at_h as usize) {
                            continue;
                        }
                        o.open(root, f, h)
                    }
                    None => all_dead,
                };
                let reachable = slot.is_free()
                    || (open != 0
                        && all_dead != 0
                        && root.reach[f][slot.di as usize]
                            .blockers
                            .iter()
                            .any(|&b| b & !open == 0 && b & !all_dead == 0 && b & stays == 0 && !has(b, en.cell)));
                if reachable {
                    cur_h[f] |= bit(h);
                    cur_f |= bit(slot.f);
                }
            }
            let mut fm = cur_f;
            while fm != 0 {
                let f = fm.trailing_zeros() as usize;
                fm &= fm - 1;
                if once_h[f] & cur_h[f] != 0 {
                    *overlap_multi |= bit(f as u8);
                }
                once_h[f] |= cur_h[f];
            }
        };
        for &(e, m) in targets {
            check_enemy(e, m, &mut once_h, &mut overlap_multi);
        }
        if overlap_multi != live_multi && all_dead != 0 {
            for c in cells(all_dead & !stays) {
                let e = root.enemy_at[c as usize] as usize;
                let m = match q.fate[e] {
                    Fate::Kill => Mode::Kill,
                    Fate::Unsummon => Mode::Unsummon,
                    _ if !root.base.can_enemy_have_unsummon_fate(root.enemies[e].cell) => Mode::Kill,
                    _ => Mode::Either,
                };
                check_enemy(e, m, &mut once_h, &mut overlap_multi);
            }
        }
    }
    let mut rem_cap = [1u8; 128];
    for f in 0..nf {
        rem_cap[f] = root.friend_multi_cap[f];
    }
    let cx = Cx {
        root,
        q,
        all_dead,
        stays,
        occ,
        homes: homes.as_slice(),
        win,
        has_at,
        committed,
        committed_stay,
        can_exile,
        open_non_ex,
        has_dup_commit,
        seed_used_f,
        fin_of,
        non_ex_move_hexes,
        overlap_multi,
        budget,
    };
    let mut st = St {
        tl,
        slots,
        alts,
        inlist: targets.iter().fold(0, |b, &(e, _)| b | bit(root.enemies[e].cell)),
        used_f: seed_used_f,
        participated_f: 0,
        locked_h: [NO_CELL; 128],
        locked_b: [0; 128],
        rem_cap,
        used_h: 0,
        stay_h: 0,
        ex_h_cnt,
        ex_h_dirty: 0,
        nodes: 0,
        out: false,
        saw_multi_pair: false,
        homes_owned: 0,
        chosen,
        cstack,
        graph,
    };
    for &(e, m) in targets {
        push_target(&cx, &mut st, e, m);
    }
    // most constrained first (the targets added for blockers are searched in the order they arrive)
    st.tl.sort_unstable_by_key(|x| (x.sn, Reverse(x.need)));
    let found = target(&cx, &mut st, 0);
    if st.ex_h_dirty != 0 {
        for c in cells(st.ex_h_dirty) {
            st.ex_h_cnt[c as usize] = 0;
        }
    }
    if found {
        if let Some(cert) = cert_out {
            let (mut used_f, mut used_h, mut ex_h): (u128, Bb, Bb) = (0, 0, 0);
            for &(f, h, _, _) in st.chosen.iter() {
                used_f |= bit(f as u8);
                if has(cx.can_exile, f as u8) {
                    ex_h |= bit(h);
                } else {
                    used_h |= bit(h);
                }
            }
            *cert = BlkCert {
                used_f,
                used_h,
                ex_h,
                homes_h: st.homes_owned,
                dead_bb: all_dead,
            };
        }
        if let Some(co) = chosen_out {
            co.clear();
            for &(f, h, e, _) in st.chosen.iter() {
                co.push((f as u8, h, e as u8, has(cx.can_exile, f as u8)));
            }
        }
        Some(true)
    } else if st.out || st.saw_multi_pair {
        None
    } else {
        Some(false)
    }
}

fn blocker_assignment(root: &Root, q: &Query, targets: &[(usize, Mode)], all_dead: Bb, occ: Option<&OccView>, win: bool) -> Option<bool> {
    blocker_assignment_in(root, q, targets, all_dead, occ, win, RELAXED_BUDGET, 0, None)
}

/// Whether no turn kills the enemy necromancer `n` (then wins): the occupancy fixpoint cannot remove it, or the
/// blocker-aware assignment has no group for it (non-attackers' final hexes do not matter once the game is won).
fn win_disproved(root: &Root, q: &Query, n: usize, _all_dead: Bb) -> bool {
    if !occ_on() || !blk_on() {
        return false;
    }
    let o = occ_view_in(root, q, true);
    !has(o.dead, root.enemies[n].cell) || blocker_assignment(root, q, &[(n, Mode::Kill)], o.dead, Some(&o), true) == Some(false)
}

/// Fast O(1)/allocation-free `homes_ok` check for `targets.is_empty() && all_dead == 0`:
/// exact equivalent of `blocker_assignment_in(root, q, &[], 0, Some(&o), false, ...)` after `occupancy_reject`.
fn empty_targets_homes_ok(root: &Root, q: &Query, stays: Bb) -> bool {
    let nf = root.friends.len();
    let mut committed: Bb = 0;
    let mut open_non_ex: u128 = 0;
    for f in 0..nf {
        match q.dest[f] {
            DestCommit::At(c) => {
                if (c as usize) >= NUM_CELLS || has(committed, c) {
                    return false;
                }
                committed |= bit(c);
            }
            DestCommit::Exiled => {}
            DestCommit::Open => {
                if !has(root.non_necro_mask, f as u8) {
                    open_non_ex |= bit(f as u8);
                }
            }
        }
    }
    let blocked = stays | committed;
    if open_non_ex == 0 {
        return true;
    }
    if open_non_ex.count_ones() == 1 {
        let uf = open_non_ex.trailing_zeros() as usize;
        return (root.free_bb[uf] & !blocked) != 0;
    }
    let mut owner = [u16::MAX; NUM_CELLS];
    let mut rest: u128 = 0;
    let mut fm = open_non_ex;
    while fm != 0 {
        let f = fm.trailing_zeros() as usize;
        fm &= fm - 1;
        let h = root.free_bb[f] & !blocked;
        if h == 0 {
            return false;
        }
        let c = root.friends[f].cell;
        if has(h, c) && owner[c as usize] == u16::MAX {
            owner[c as usize] = f as u16;
        } else {
            rest |= bit(f as u8);
        }
    }
    fn aug(root: &Root, blocked: Bb, f: usize, seen: &mut Bb, owner: &mut [u16; NUM_CELLS]) -> bool {
        for c in cells(root.free_bb[f] & !blocked & !*seen) {
            *seen |= bit(c);
            let o = owner[c as usize];
            if o == u16::MAX || aug(root, blocked, o as usize, seen, owner) {
                owner[c as usize] = f as u16;
                return true;
            }
        }
        false
    }
    while rest != 0 {
        let f = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        let mut seen: Bb = 0;
        if !aug(root, blocked, f, &mut seen, &mut owner) {
            return false;
        }
    }
    true
}

/// Hexes enemy minion at `h1` may legally be displaced onto (`final = true`, using
/// `unsticky_stats_at(h1)` so a friendly `Sticky` minion stepping away before displacement
/// still allows `h1` to enter `Earthquake`, `#1602 §1.1`).
#[cfg(test)]
#[inline]
fn enemy_can_enter_final_bb(base: &MinionsState, h1: u8) -> Bb {
    let est = base.unsticky_stats_at(h1);
    FULL & !base.blocked_enter_bb_for_stats(&est)
}

/// Wave-6 Tier-2 O(1) Union-Bitboard Pruner (`#1602 §2.1`, `#1618 M2.1, M2.2`, `#237`, `#243`):
/// returns `true` iff displacing at least one non-Necromancer enemy `e` at `h_1`
/// (including `Fate::Stay` choke/aura unblockers!) could potentially rescue a static-`epos` miss.
pub(crate) fn disp_tier2_may_help(root: &Root, q: &Query) -> bool {
    if !root.has_disp_spells {
        return false;
    }
    let board = &root.board;
    let cap = &root.combat_cap;
    let has_non_necro_b3 =
        root.has_combat_spells && (cap.hand_cat1[4] | cap.hand_cat1[5] | cap.hand_cat1[6]) > 0;
    let has_necro_b3 = root.has_combat_spells && cap.hand_cat1[7] > 0;
    let has_b3 = has_non_necro_b3 || has_necro_b3;
    let hand_trap = cap.hand_cat2a[4];
    let has_multi_trap =
        hand_trap >= 2 || (hand_trap >= 1 && (cap.hand_rep > 0 || cap.repeat_armed));

    // Single pass over `q.fate`: compute `stays` and `has_any_kill_or_uns`.
    let mut stays: Bb = 0;
    let mut has_any_kill_or_uns = false;
    for (ei, &f) in q.fate.iter().enumerate() {
        match f {
            Fate::Stay => stays |= bit(board.enemies[ei].cell),
            Fate::Kill | Fate::Unsummon => has_any_kill_or_uns = true,
            Fate::Open => {}
        }
    }
    let necro_may_die = board.enemy_necro.is_some_and(|ne| q.fate[ne] != Fate::Stay);
    let necro_stay_bb = board
        .enemy_necro
        .filter(|&n| q.fate[n] == Fate::Stay)
        .map_or(0, |n| bit(board.enemies[n].cell));

    // Single pass over `q.dest`: compute `friend_committed` (staying + cycles),
    // `has_any_committed_mover`, and `committed_dest_bb`.
    let nf = board.friends.len();
    let mut friend_committed: Bb = 0;
    let mut committed_dest_bb: Bb = 0;
    let mut mover_mask: u128 = 0;
    let mut n_movers = 0u32;
    for (f, &d) in q.dest.iter().enumerate() {
        if let DestCommit::At(c) = d {
            if (c as usize) < NUM_CELLS {
                committed_dest_bb |= bit(c);
            }
            if c == board.friends[f].cell {
                friend_committed |= bit(c);
            } else {
                mover_mask |= bit(f as u8);
                n_movers += 1;
            }
        }
    }
    let has_any_committed_mover = n_movers > 0;
    if n_movers >= 2 {
        let mut checked: Bb = friend_committed;
        for f_u8 in cells(mover_mask) {
            let f = f_u8 as usize;
            let start = board.friends[f].cell;
            if has(checked, start) {
                continue;
            }
            let DestCommit::At(mut cur) = q.dest[f] else {
                continue;
            };
            let mut cyc = bit(start);
            for _ in 0..nf {
                if cur == start {
                    friend_committed |= cyc;
                    checked |= cyc;
                    break;
                }
                if (cur as usize) >= NUM_CELLS || has(cyc, cur) || has(checked, cur) {
                    checked |= bit(start);
                    break;
                }
                let next_f = board.friend_at[cur as usize];
                if next_f == u8::MAX {
                    checked |= cyc;
                    break;
                }
                let DestCommit::At(next_c) = q.dest[next_f as usize] else {
                    checked |= cyc;
                    break;
                };
                cyc |= bit(cur);
                cur = next_c;
            }
        }
    }
    let base_committed = friend_committed | stays;
    let max_casts_global = root.disp_casts_global;

    let mut b3_strikes = 0usize;
    if has_b3 {
        for s in 4..8usize {
            if cap.hand_cat1[s] > 0 {
                b3_strikes += usize::from(cap.hand_cat1[s]);
            }
        }
        if b3_strikes > 0 {
            b3_strikes += usize::from(cap.hand_rep) + usize::from(cap.repeat_armed);
        }
    }

    // Lazily populate query-dependent per-friend attack-origin bitboards and `q_unblock_bb`
    // ONLY if at least one enemy passes the fast gates.
    const DISP_STACK_F: usize = 32;
    let mut eff_pos_stack = [0 as Bb; DISP_STACK_F];
    let mut b3_pos_stack = [0 as Bb; DISP_STACK_F];
    let mut eff_pos_heap: Vec<Bb> = Vec::new();
    let mut b3_pos_heap: Vec<Bb> = Vec::new();
    let mut friend_pos_ready = false;
    let mut q_unblock_bb_opt: Option<Bb> = None;

    for (e, en_info) in board.disp_enemies.iter().enumerate() {
        if en_info.necro {
            continue;
        }
        let h1 = en_info.cell;
        let (max_casts_e, max_hexes_e) = root.disp_casts_and_hexes(en_info.ward);
        if max_casts_e == 0 {
            continue;
        }
        let max_r = max_hexes_e.min(2);
        // `#1618 M2.1`: `committed_stay_bb` excludes `bit(h1)` so `Fate::Stay` enemies can be displaced;
        // when `>= 2` displacement casts are affordable, exclude all non-Necro `Fate::Stay` enemies so
        // 2-card `Stay -> Stay` relay chains are never falsely pruned!
        let committed_no_e = if max_casts_global >= 2 {
            friend_committed | necro_stay_bb
        } else {
            base_committed & !bit(h1)
        };
        let ball = REACH_BALL[h1 as usize][max_r as usize] & !bit(h1);
        let b_r = ball & en_info.enter_bb & !committed_no_e;
        if b_r == 0 {
            continue;
        }
        let already_damaged = en_info.already_damaged;
        // An undamaged 1-defense enemy dies immediately from any damage and can never be displaced alive;
        // an undamaged ForceBacked enemy cannot be attacked by units or B3 spells (`B1` requires `damage > 0`).
        if !already_damaged && (en_info.defense <= 1 || en_info.force_backed) {
            continue;
        }

        let ensure_friend_pos = |ready: &mut bool,
                                 eff_s: &mut [Bb; DISP_STACK_F],
                                 b3_s: &mut [Bb; DISP_STACK_F],
                                 eff_h: &mut Vec<Bb>,
                                 b3_h: &mut Vec<Bb>| {
            if *ready {
                return;
            }
            *ready = true;
            if nf > DISP_STACK_F {
                eff_h.resize(nf, 0);
                b3_h.resize(nf, 0);
            }
            let (eff_sl, b3_sl): (&mut [Bb], &mut [Bb]) = if nf <= DISP_STACK_F {
                (&mut eff_s[..nf], &mut b3_s[..nf])
            } else {
                (eff_h.as_mut_slice(), b3_h.as_mut_slice())
            };
            for fi_u8 in cells(board.disp_b3_cand_mask) {
                let fi = fi_u8 as usize;
                let fi_info = &board.disp_friends[fi];
                if fi_info.can_atk {
                    let fr_cell = board.friends[fi].cell;
                    let pos_bb = match q.dest[fi] {
                        DestCommit::At(dst) => {
                            let mut b: Bb = 0;
                            if !fi_info.lumbering || dst == fr_cell {
                                b |= bit(dst);
                            }
                            if necro_may_die {
                                b |= bit(fr_cell);
                            }
                            b
                        }
                        DestCommit::Open | DestCommit::Exiled => fi_info.open_pos_bb,
                    };
                    eff_sl[fi] = pos_bb;
                    b3_sl[fi] = pos_bb;
                } else {
                    b3_sl[fi] = bit(board.friends[fi].cell);
                }
            }
        };

        let abs_cnt = en_info.abs_cnt as usize;
        let mut chipper_count = 0usize;
        let mut sole_chipper: Option<usize> = None;
        let mut eff_b3_strikes = 0usize;
        if !already_damaged {
            ensure_friend_pos(
                &mut friend_pos_ready,
                &mut eff_pos_stack,
                &mut b3_pos_stack,
                &mut eff_pos_heap,
                &mut b3_pos_heap,
            );
            let (f_eff_pos, f_b3_pos): (&[Bb], &[Bb]) = if nf <= DISP_STACK_F {
                (&eff_pos_stack[..nf], &b3_pos_stack[..nf])
            } else {
                (&eff_pos_heap, &b3_pos_heap)
            };
            let mut total_strikes = 0usize;
            let mut non_necro_b3_hit = false;
            let mut necro_b3_hit = false;
            let ring1 = attack_ring(h1, 1);
            let iter_mask = if has_b3 {
                board.disp_b3_cand_mask
            } else {
                board.disp_can_atk_mask
            };
            for fi_u8 in cells(iter_mask) {
                let fi = fi_u8 as usize;
                let fi_info = &board.disp_friends[fi];
                let ring = if fi_info.range == 1 {
                    ring1
                } else {
                    attack_ring(h1, fi_info.range)
                };
                if fi_info.can_atk && (f_eff_pos[fi] & ring) != 0 {
                    total_strikes += usize::from(board.friend_multi_cap[fi]);
                    let can_nonlethal_chip = match fi_info.attack {
                        Attack::Damage(0) => false,
                        Attack::Damage(_) if fi_info.flurry => true,
                        Attack::Damage(d) => u16::from(d) < en_info.defense,
                        Attack::Unsummon(_) => en_info.persistent,
                    };
                    if can_nonlethal_chip {
                        chipper_count += 1;
                        sole_chipper = Some(fi);
                    }
                }
                if has_b3 && f_b3_pos[fi] != 0 {
                    if fi_info.necro {
                        if has_necro_b3
                            && (f_b3_pos[fi]
                                & if fi_info.range >= 1 {
                                    ring1
                                } else {
                                    0
                                })
                                != 0
                        {
                            necro_b3_hit = true;
                        }
                    } else if has_non_necro_b3 && (f_b3_pos[fi] & ring) != 0 {
                        non_necro_b3_hit = true;
                    }
                }
            }
            if non_necro_b3_hit || necro_b3_hit {
                eff_b3_strikes = b3_strikes;
            }
            let b3_can_nonlethal_chip = (non_necro_b3_hit
                && (cap.hand_cat1[4] > 0
                    || (cap.hand_cat1[5] > 0 && en_info.defense > 2)
                    || (cap.hand_cat1[6] > 0 && en_info.persistent)))
                || necro_b3_hit;
            total_strikes += eff_b3_strikes;
            if total_strikes <= abs_cnt || (chipper_count == 0 && !b3_can_nonlethal_chip) {
                continue;
            }
        }
        // `#1618 M2.2`: Moving a `Taunt` or `Sticky` holder satisfies Tier 2's unblock condition!
        if en_info.has_taunt_or_sticky {
            return true;
        }
        // Check if vacating `h1` unblocks any path or committed destination in `board.reach`
        // using a single lazily-precomputed query bitboard `q_unblock_bb` (O(1) per enemy!).
        if has(board.disp_all_unblock_bb | committed_dest_bb, h1) {
            let q_unblock_bb = *q_unblock_bb_opt.get_or_insert_with(|| {
                let mut u = committed_dest_bb;
                let allow_open_unblock = has_any_committed_mover || has_any_kill_or_uns;
                for (fi, fi_info) in board.disp_friends.iter().enumerate() {
                    if let DestCommit::At(dst) = q.dest[fi] {
                        if let Some(di) = root.dest_index(fi, dst) {
                            for &b in &board.reach[fi][di].blockers {
                                u |= b;
                            }
                        }
                    } else if allow_open_unblock {
                        u |= fi_info.unblock_bb;
                    }
                }
                u
            });
            if has(q_unblock_bb, h1) {
                return true;
            }
        }
        // Fix (b): spell-interaction checks per fate (`#243`).
        match q.fate[e] {
            Fate::Stay => {
                // Displacing a Stay enemy could enable a B3 setup hit onto a removal target.
                if has_b3 && has_any_kill_or_uns {
                    return true;
                }
                continue;
            }
            Fate::Open => {
                if has_b3 && has_any_kill_or_uns {
                    return true;
                }
                if !board.has_w5_enemy_triggers || !has_any_kill_or_uns {
                    continue;
                }
            }
            Fate::Kill | Fate::Unsummon => {
                if has_b3 || has_multi_trap || board.has_w5_enemy_triggers {
                    return true;
                }
            }
        }
        // Sound escape hatch for `3+`-hex displacement chains (e.g., `3x Stumble` or `DoubleStumble + Stumble`
        // or pre-armed `Repeat` chains) exceeding the radius-2 `REACH_BALL` bound, checked ONLY after
        // verifying `b_r != 0`, non-lethal pre-chipping at `h1`, and non-trivial fate interaction!
        if max_hexes_e >= 3 {
            return true;
        }
        // Fix (a): check per-unit new attack positions `u_atk_fi & !ring_h1` (`#243`),
        // with sound sole-chipper pruning (sole chipper gets `ATTACKED` at `h1` so cannot move).
        ensure_friend_pos(
            &mut friend_pos_ready,
            &mut eff_pos_stack,
            &mut b3_pos_stack,
            &mut eff_pos_heap,
            &mut b3_pos_heap,
        );
        let f_eff_pos: &[Bb] = if nf <= DISP_STACK_F {
            &eff_pos_stack[..nf]
        } else {
            &eff_pos_heap
        };
        let skip_sole = if !already_damaged && eff_b3_strikes == 0 && chipper_count == 1 {
            sole_chipper
        } else {
            None
        };
        let mut u_atk_by_range = [0 as Bb; 5];
        let mut range_cached = 0u8;
        let ring1_h1 = attack_ring(h1, 1);
        for fi_u8 in cells(board.disp_can_atk_mask) {
            let fi = fi_u8 as usize;
            if skip_sole == Some(fi) {
                continue;
            }
            let r_fi = board.disp_friends[fi].range;
            let ring_h1 = if r_fi == 1 {
                ring1_h1
            } else {
                attack_ring(h1, r_fi)
            };
            let u_atk_fi = if r_fi == 1 {
                if (range_cached & 0x02) == 0 {
                    u_atk_by_range[1] = dilate(b_r);
                    range_cached |= 0x02;
                }
                u_atk_by_range[1]
            } else if (r_fi as usize) < u_atk_by_range.len() {
                let rbit = 1u8 << r_fi;
                if (range_cached & rbit) == 0 {
                    let mut u: Bb = 0;
                    for h_prime in cells(b_r) {
                        u |= attack_ring(h_prime, r_fi);
                    }
                    u_atk_by_range[r_fi as usize] = u;
                    range_cached |= rbit;
                }
                u_atk_by_range[r_fi as usize]
            } else {
                let mut u: Bb = 0;
                for h_prime in cells(b_r) {
                    u |= attack_ring(h_prime, r_fi);
                }
                u
            };
            let new_atk_hexes = u_atk_fi & !ring_h1;
            if new_atk_hexes == 0 {
                continue;
            }
            if (f_eff_pos[fi] & new_atk_hexes) != 0 {
                return true;
            }
        }
    }
    false
}

/// Fast cached wrapper around [`disp_tier2_may_help`] for `steps.rs` (`resolve_witness_with_end`,
/// `fate_options_at`, `verify_complete_combat_spec`).
pub(crate) fn disp_tier2_may_help_spec(
    base: &MinionsState,
    spec: &TurnSpec,
    fated: &[u8],
    moved: &[u8],
) -> bool {
    if !has_disp_spells(base) {
        return false;
    }
    let root = root_of(base);
    let q = query_from(&root, spec, fated, moved);
    disp_tier2_may_help(&root, &q)
}

/// Fast sound universal rejections valid even with Wave 4/5/6 combat & displacement spells.
fn disprove_universal_spells(root: &Root, q: &Query) -> Option<Reason> {
    let base = &root.base;
    let stays = stay_bb(root, q);
    for (f, dst) in q.dest.iter().enumerate() {
        if *dst == DestCommit::Exiled && !has(root.non_necro_mask, f as u8) {
            return Some(Reason::MoverUnreachable(f));
        }
        if let DestCommit::At(c) = *dst {
            if c != root.friends[f].cell {
                if root.dest_index(f, c).is_none() {
                    return Some(Reason::MoverUnreachable(f));
                }
                // Without displacement spells, no friend can end on a committed `Stay` enemy hex.
                if !root.has_disp_spells && has(stays, c) {
                    return Some(Reason::MoverUnreachable(f));
                }
            }
        }
    }
    for (e, en) in root.enemies.iter().enumerate() {
        let ec = en.cell;
        match q.fate[e] {
            Fate::Unsummon => {
                if !base.can_enemy_have_unsummon_fate(ec) {
                    return Some(Reason::Unremovable(e));
                }
            }
            Fate::Kill => {
                let dur = base.unit_dur_at(ec);
                if dur.soul_catcher_count() > 0
                    && !(dur.soul_catcher_count() == 1
                        && (dur.doom_count() > 0
                            || (root.has_combat_spells && root.combat_cap.can_doom_kill(base, ec))))
                {
                    return Some(Reason::Unremovable(e));
                }
                // Enemy Necromancer is 100% immune to all Cat 1 / Cat 2a spells (`game.py:7857`).
                if base.stats_for(1 - base.side, en.unit).necromancer {
                    let en_need = need(base, ec).saturating_sub(u32::from(base.damage_on(ec)));
                    let mut opt_dmg = 0u32;
                    for (fi, fr) in root.friends.iter().enumerate() {
                        let fst = base.unsticky_stats_at(fr.cell);
                        let kd = kill_dmg(base, fr.cell, ec);
                        if kd == 0 {
                            continue;
                        }
                        let ring = attack_ring(ec, fst.range);
                        let can_reach = root.reach[fi].iter().any(|d| {
                            has(ring, d.cell)
                                && (!fst.lumbering || d.cell == fr.cell)
                                && (d.cell == fr.cell || q.dest[fi].at().is_none_or(|c| c == d.cell))
                        });
                        if can_reach {
                            opt_dmg = opt_dmg.saturating_add(kd);
                        }
                    }
                    if opt_dmg < en_need {
                        return Some(Reason::Unremovable(e));
                    }
                }
            }
            _ => {}
        }
    }
    // Pure Wave 5 (no combat/displacement spells): sound `Absorb` / `Undying` strike-count bound.
    if root.has_w5_enemy_triggers && !root.has_combat_spells && !root.has_disp_spells {
        for (e, en) in root.enemies.iter().enumerate() {
            if !matches!(q.fate[e], Fate::Kill | Fate::Unsummon) {
                continue;
            }
            let ec = en.cell;
            let dur = base.unit_dur_at(ec);
            let abs = dur.absorb_count() as u32;
            if abs == 0 {
                continue;
            }
            let mut total_strikes = 0u32;
            for (fi, fr) in root.friends.iter().enumerate() {
                let fst = base.unsticky_stats_at(fr.cell);
                if matches!(fst.attack, Attack::Damage(0)) {
                    continue;
                }
                let ring = attack_ring(ec, fst.range);
                let ok = root.reach[fi].iter().any(|d| {
                    has(ring, d.cell)
                        && (!fst.lumbering || d.cell == fr.cell)
                        && q.dest[fi].at().is_none_or(|c| c == d.cell)
                });
                if ok {
                    total_strikes = total_strikes.saturating_add(u32::from(root.friend_multi_cap[fi]));
                }
            }
            if total_strikes <= abs {
                return Some(Reason::Unremovable(e));
            }
        }
    }
    let clearable_masks = if in_terrain_solve() {
        1
    } else {
        terrain_clear_masks(base)
    };
    spell_hall_feasible_query(root, q, clearable_masks)
}

#[cfg(test)]
thread_local! {
    static VERIFY_BUILD_PLAN_CALLS: Cell<u64> = const { Cell::new(0) };
    static DISP_T3_MEMO_DISABLED: Cell<bool> = const { Cell::new(false) };
}

/// Replay-verified check that an action trace `actions` from `root.base` satisfies every
/// commitment in `q`, returning `Some(Plan)` if valid (handling displaced `Stay` enemies too).
fn verify_and_build_plan(
    root: &Root,
    q: &Query,
    actions: Vec<MinionsMove>,
    disps: &[EnemyDisp],
) -> Option<Plan> {
    #[cfg(test)]
    VERIFY_BUILD_PLAN_CALLS.with(|c| c.set(c.get().wrapping_add(1)));
    let base = &root.base;
    let mut s = base.clone();
    let mut origin = [NO_CELL; NUM_CELLS];
    let mut enemy_cur = [NO_CELL; NUM_CELLS];
    let mut enemy_fate = [TARGET_STAY; NUM_CELLS];
    let mut exiled: Bb = 0;
    let opp = (1 - base.side) as usize;
    for c in 0..NUM_CELLS as u8 {
        if let Some((sd, _)) = base.piece_at(c) {
            if sd == base.side {
                origin[c as usize] = c;
            } else {
                enemy_cur[c as usize] = c;
            }
        }
    }
    let start_post_reset = base.post_reset_same_turn;
    let start_scores = base.scores;
    for &mv in &actions {
        if !Minions::is_legal(&s, &mv) {
            return None;
        }
        match mv {
            MinionsMove::Move { from, to } => {
                let o = origin[from as usize];
                origin[from as usize] = NO_CELL;
                origin[to as usize] = o;
            }
            MinionsMove::Cycle { .. } => {
                let mut moved = [(0u8, 0u8); MAX_CYCLE];
                let mut n_moved = 0usize;
                for (f, t) in mv.relocations() {
                    moved[n_moved] = (origin[f as usize], t);
                    n_moved += 1;
                }
                for (f, _) in mv.relocations() {
                    origin[f as usize] = NO_CELL;
                }
                for &(o, t) in &moved[..n_moved] {
                    origin[t as usize] = o;
                }
            }
            MinionsMove::Exile { at } => {
                let o = origin[at as usize];
                if o == NO_CELL {
                    return None;
                }
                s.apply_in_place(&mv);
                if s.piece_at(at).is_none_or(|(sd, _)| sd != base.side) {
                    exiled |= bit(o);
                    origin[at as usize] = NO_CELL;
                }
                continue;
            }
            MinionsMove::CastSpell2 {
                spell,
                target,
                target2,
            } if spell.is_cat2a_disp() && (target2 as usize) < NUM_CELLS => {
                for cur in &mut enemy_cur {
                    if *cur == target {
                        *cur = target2;
                    }
                }
            }
            _ => {}
        }
        let reinf_before = s.reinforcements[opp];
        s.apply_in_place(&mv);
        for en in &root.enemies {
            let cur_e = enemy_cur[en.cell as usize];
            if cur_e == NO_CELL {
                continue;
            }
            if s.piece_at(cur_e).is_none_or(|(sd, _)| sd == base.side) {
                let bounced_now = en
                    .unit
                    .reinforcement_slot()
                    .is_some_and(|slot| s.reinforcements[opp][slot] > reinf_before[slot]);
                enemy_fate[en.cell as usize] = if bounced_now {
                    TARGET_UNSUMMON
                } else {
                    TARGET_KILL
                };
                enemy_cur[en.cell as usize] = NO_CELL;
            }
        }
    }
    let board_reset =
        (!start_post_reset && s.post_reset_same_turn) || s.scores != start_scores;
    let won = s.winner == base.side + 1 || board_reset;

    let mut spec = TurnSpec::empty();
    // Validate friend commitments.
    for (fi, fr) in root.friends.iter().enumerate() {
        if has(exiled, fr.cell) {
            if matches!(q.dest[fi], DestCommit::At(_)) {
                return None;
            }
            spec.moves[fr.cell as usize] = MOVE_EXILE;
        } else {
            let cur_pos = (0..NUM_CELLS as u8).find(|&c| origin[c as usize] == fr.cell)?;
            if !won {
                match q.dest[fi] {
                    DestCommit::At(want_c) if cur_pos != want_c => return None,
                    DestCommit::Exiled => return None,
                    _ => {}
                }
            }
            spec.moves[fr.cell as usize] = offset_index(fr.cell, cur_pos)?;
        }
    }
    // Validate enemy fate commitments using exact per-cell removal fates.
    let mut unsummon_expected = [0u8; NUM_BUYABLE];
    for (ei, en) in root.enemies.iter().enumerate() {
        if won {
            spec.targets[en.cell as usize] = match q.fate[ei] {
                Fate::Kill => TARGET_KILL,
                Fate::Unsummon => TARGET_UNSUMMON,
                _ => TARGET_STAY,
            };
            continue;
        }
        let actual = enemy_fate[en.cell as usize];
        let ok = match q.fate[ei] {
            Fate::Stay => actual == TARGET_STAY,
            Fate::Kill => actual == TARGET_KILL,
            Fate::Unsummon => actual == TARGET_UNSUMMON,
            Fate::Open => true,
        };
        if !ok {
            return None;
        }
        spec.targets[en.cell as usize] = actual;
        if actual == TARGET_UNSUMMON {
            if let Some(slot) = en.unit.reinforcement_slot() {
                unsummon_expected[slot] = unsummon_expected[slot].saturating_add(1);
            }
        }
    }
    if !won {
        for slot in 0..NUM_BUYABLE {
            let got = s.reinforcements[opp][slot].saturating_sub(base.reinforcements[opp][slot]);
            if got != unsummon_expected[slot] {
                return None;
            }
        }
    }
    populate_combat_spell_spec(base, &actions, &mut spec);
    for &d in disps {
        let _ = spec.spells.push_disp(d);
    }
    Some(Plan {
        actions,
        spec,
        won,
        end: s,
    })
}

/// Wave-4 Tier-1 FPT spell-combat lifter (`<= 1` `CriticalHit` per target, `<= 16` candidates,
/// `#1608 §2.1`, `#1617 M3.3`): fast replay-verified witness search before escalating to `TurnSat`.
/// Never rejects — returns `None` on truncation/miss so `decide` returns `Verdict::Undecided`.
fn fpt_spell_lift(root: &Root, q: &Query) -> Option<Plan> {
    if !root.has_combat_spells || root.enemies.is_empty() {
        return None;
    }
    let base = &root.base;
    let targets = targets_of(root, q);
    if targets.is_empty() || targets.len() > 3 {
        return None;
    }
    let cap = &root.combat_cap;
    let mut tried = 0usize;
    const FPT_CAP: usize = 16;

    // Try hoisting ManaWell = false first, then true (if available).
    let mw_opts: &[bool] = if !cap.base_inf && cap.hand_mw > 0 {
        &[false, true]
    } else {
        &[false]
    };

    for &use_mw in mw_opts {
        // Simple greedy move + chip + B1/B2/B3 finish for each target in `targets`.
        let mut s = base.clone();
        let mut acts: Vec<MinionsMove> = Vec::new();
        if use_mw {
            let mv = MinionsMove::CastSpell {
                spell: SpellId::ManaWell,
                target: NO_CELL,
            };
            if Minions::is_legal(&s, &mv) {
                s.apply_in_place(&mv);
                acts.push(mv);
            }
        }

        // First move committed movers onto empty hexes (simple single pass).
        let mut f_pos: Vec<u8> = root.friends.iter().map(|f| f.cell).collect();
        for (fi, fr) in root.friends.iter().enumerate() {
            if let DestCommit::At(dst) = q.dest[fi] {
                if dst != fr.cell {
                    let mv = MinionsMove::Move {
                        from: fr.cell,
                        to: dst,
                    };
                    if Minions::is_legal(&s, &mv) {
                        s.apply_in_place(&mv);
                        acts.push(mv);
                        f_pos[fi] = dst;
                    }
                }
            }
        }

        // For each committed target, try (0 or 1 CriticalHit) + normal attacks + B3 + B1.
        for crit_mask in 0usize..(1usize << targets.len()) {
            if tried >= FPT_CAP {
                return None;
            }
            if crit_mask != 0 && cap.hand_cat1[SpellId::CriticalHit.index()] == 0 {
                continue;
            }
            if (crit_mask.count_ones() as usize)
                > usize::from(cap.hand_cat1[SpellId::CriticalHit.index()]) + usize::from(cap.hand_rep)
            {
                continue;
            }
            tried += 1;

            let mut cur = s.clone();
            let mut cur_acts = acts.clone();
            let mut cur_fpos = f_pos.clone();
            let mut ok_all = true;

            for (ti, &(ei, mode)) in targets.iter().enumerate() {
                if cur.winner != 0
                    || (!base.post_reset_same_turn && cur.post_reset_same_turn)
                    || cur.scores != base.scores
                {
                    break;
                }
                let ec = root.enemies[ei].cell;
                if cur.piece_at(ec).is_none_or(|(sd, _)| sd == base.side) {
                    continue;
                }
                let want_crit = ((crit_mask >> ti) & 1) != 0;
                // Move one uncommitted friend into range if no friend currently in range.
                let has_in_range = (0..root.friends.len()).any(|fi| {
                    let p = cur_fpos[fi];
                    cur.piece_at(p).is_some_and(|(sd, u)| {
                        sd == base.side
                            && cur.can_attack_piece(p, u)
                            && dist(p, ec) <= u32::from(cur.unsticky_stats_at(p).range)
                    })
                });
                if !has_in_range {
                    for fi in 0..root.friends.len() {
                        if !matches!(q.dest[fi], DestCommit::Open) {
                            continue;
                        }
                        let p = cur_fpos[fi];
                        if cur.piece_at(p).is_none_or(|(sd, _)| sd != base.side)
                            || !cur.can_move_piece(p)
                        {
                            continue;
                        }
                        let fst = cur.unsticky_stats_at(p);
                        if fst.lumbering || matches!(fst.attack, Attack::Damage(0)) {
                            continue;
                        }
                        let ring = attack_ring(ec, fst.range);
                        let reach_bb = cur.move_reach_raw(p) & cur.empty_bb() & ring;
                        if let Some(m) = cells(reach_bb).next() {
                            let mv = MinionsMove::Move { from: p, to: m };
                            if Minions::is_legal(&cur, &mv) {
                                cur.apply_in_place(&mv);
                                cur_acts.push(mv);
                                cur_fpos[fi] = m;
                                break;
                            }
                        }
                    }
                }
                // Apply `<= 1` `CriticalHit` on `ec` before strongest attack (`#1617 M3.3`).
                if want_crit {
                    let mv = MinionsMove::CastSpell {
                        spell: SpellId::CriticalHit,
                        target: ec,
                    };
                    if Minions::is_legal(&cur, &mv) {
                        cur.apply_in_place(&mv);
                        cur_acts.push(mv);
                    }
                }
                // Execute normal attacks (non-lethal chip first if `Mode::Unsummon` + `SpellId::Unsummon` in hand).
                let want_b1_uns = mode == Mode::Unsummon
                    && !cur.effective_persistent_at(ec)
                    && (cur
                        .spells
                        .as_deref()
                        .is_some_and(|sp| sp.cold.hands[0][SpellId::Unsummon.index()] > 0)
                        || cur
                            .spells
                            .as_deref()
                            .is_some_and(|sp| sp.cold.hands[0][SpellId::WildCard.index()] > 0));
                for fi in 0..root.friends.len() {
                    if cur.piece_at(ec).is_none_or(|(sd, _)| sd == base.side) {
                        break;
                    }
                    let p = cur_fpos[fi];
                    let Some((sd, u)) = cur.piece_at(p) else {
                        continue;
                    };
                    if sd != base.side || !cur.can_attack_piece(p, u) {
                        continue;
                    }
                    let fst = cur.unsticky_stats_at(p);
                    if dist(p, ec) > u32::from(fst.range) || !cur.taunt_allows(p, ec) {
                        continue;
                    }
                    if want_b1_uns && cur.damage_on(ec) == 0 {
                        // Prefer non-lethal chip so B1 `Unsummon` can finish!
                        let rem_hp = cur.effective_defense_at(ec);
                        let mv = if fst.flurry && matches!(fst.attack, Attack::Damage(_)) && rem_hp > 1 {
                            Some(MinionsMove::AttackSplit {
                                from: p,
                                to: ec,
                                dmg: 1,
                            })
                        } else if let Attack::Damage(d) = fst.attack {
                            if d > 0 && u16::from(d) < rem_hp {
                                Some(MinionsMove::Attack { from: p, to: ec })
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(m) = mv {
                            if Minions::is_legal(&cur, &m) {
                                cur.apply_in_place(&m);
                                cur_acts.push(m);
                                break;
                            }
                        }
                    } else if mode == Mode::Kill || matches!(fst.attack, Attack::Unsummon(_)) {
                        let m = MinionsMove::Attack { from: p, to: ec };
                        if Minions::is_legal(&cur, &m) {
                            cur.apply_in_place(&m);
                            cur_acts.push(m);
                        }
                    }
                }
                // Try B1 finishers on `ec` (cheapest first: Fester/Unsummon -> Dismember/WildCard/Trap).
                let b1_order: &[MinionsMove] = if mode == Mode::Unsummon {
                    &[
                        MinionsMove::CastSpell {
                            spell: SpellId::Unsummon,
                            target: ec,
                        },
                        MinionsMove::CastSpell2 {
                            spell: SpellId::WildCard,
                            target: ec,
                            target2: WILD_CARD_MODE_UNSUMMON,
                        },
                    ]
                } else {
                    &[
                        MinionsMove::CastSpell {
                            spell: SpellId::Fester,
                            target: ec,
                        },
                        MinionsMove::CastSpell {
                            spell: SpellId::Dismember,
                            target: ec,
                        },
                        MinionsMove::CastSpell2 {
                            spell: SpellId::WildCard,
                            target: ec,
                            target2: WILD_CARD_MODE_DAMAGE,
                        },
                        MinionsMove::CastSpell {
                            spell: SpellId::Trap,
                            target: ec,
                        },
                    ]
                };
                for _ in 0..4 {
                    if cur.piece_at(ec).is_none_or(|(sd, _)| sd == base.side) {
                        break;
                    }
                    let mut cast_any = false;
                    for &mv in b1_order {
                        if Minions::is_legal(&cur, &mv) {
                            cur.apply_in_place(&mv);
                            cur_acts.push(mv);
                            cast_any = true;
                            break;
                        }
                    }
                    if !cast_any {
                        break;
                    }
                }
                if cur.piece_at(ec).is_some_and(|(sd, _)| sd != base.side) {
                    ok_all = false;
                    break;
                }
            }
            if !ok_all {
                continue;
            }
            // Retry any committed movers whose hexes just opened up.
            for fi in 0..root.friends.len() {
                if let DestCommit::At(dst) = q.dest[fi] {
                    if cur_fpos[fi] != dst {
                        let mv = MinionsMove::Move {
                            from: cur_fpos[fi],
                            to: dst,
                        };
                        if Minions::is_legal(&cur, &mv) {
                            cur.apply_in_place(&mv);
                            cur_acts.push(mv);
                            cur_fpos[fi] = dst;
                        }
                    }
                } else if q.dest[fi] == DestCommit::Exiled {
                    let mv = MinionsMove::Exile { at: cur_fpos[fi] };
                    if Minions::is_legal(&cur, &mv) {
                        apply_clearing_exile_in_place(&mut cur, cur_fpos[fi], Some(&mut cur_acts));
                    }
                }
            }
            if let Some(plan) = verify_and_build_plan(root, q, cur_acts, &[]) {
                return Some(plan);
            }
        }
    }
    None
}

/// Exact combat/spell/hand snapshot of `base` covering every field read by `disp_tier3_search`
/// and `verify_and_build_plan`, shared via `Rc` across all `DISP_T3_MEMO` entries from the same
/// `Root` for O(1) `Rc::ptr_eq` same-root checks and exact cross-world collision-safe equality.
#[derive(PartialEq, Eq)]
struct DispSpellKey {
    mana: i8,
    inf_mana: bool,
    has_any_dur: bool,
    turn_spawn_grant: Bb,
    terrains: [u8; NUM_TERRAINS],
    blockades: [Bb; 2],
    terrain_necro_just_picked: bool,
    repeat_spell: bool,
    force_backed: Bb,
    active_mask: u64,
    my_hand: [u8; NUM_SPELLS],
    offered: Option<(SpellId, SpellId)>,
    occ_cells: Vec<(u8, u16, u8, u8, UnitDur)>,
}

#[derive(PartialEq, Eq)]
struct DispBoardKey {
    cells: [u8; NUM_CELLS],
    pstate: [u8; NUM_CELLS],
    side: u8,
    phase: u8,
    winner: u8,
    graveyards: Bb,
    water: Bb,
    scores: [u8; 2],
    points_to_win: u8,
    spawn_locked: bool,
    post_reset_same_turn: bool,
    necro_pick_pending: [bool; 2],
    opp_reinf: [u8; NUM_BUYABLE],
    necros: [NecroSpec; 2],
    roster_hash64: u64,
    spells_enabled: bool,
    spells: Option<DispSpellKey>,
}

impl DispBoardKey {
    fn from_state(base: &MinionsState) -> Self {
        let spells = base.spells.as_deref().map(|sp| {
            let occ = base.side_bb(0) | base.side_bb(1);
            let mut occ_cells = Vec::with_capacity(occ.count_ones() as usize);
            for c in cells(occ) {
                let ci = c as usize;
                let dur = if sp.has_any_dur {
                    sp.unit_durs[ci]
                } else {
                    UnitDur::default()
                };
                occ_cells.push((
                    c,
                    sp.dmg_hi[ci],
                    sp.crit_stacks[ci],
                    sp.last_attack_target[ci],
                    dur,
                ));
            }
            DispSpellKey {
                mana: sp.mana,
                inf_mana: sp.inf_mana,
                has_any_dur: sp.has_any_dur,
                turn_spawn_grant: sp.turn_spawn_grant,
                terrains: sp.terrains,
                blockades: sp.blockades,
                terrain_necro_just_picked: sp.terrain_necro_just_picked[base.side as usize],
                repeat_spell: sp.repeat_spell,
                force_backed: sp.force_backed,
                active_mask: sp.cold.active_mask,
                my_hand: sp.cold.hands[base.side as usize],
                offered: sp.cold.offered,
                occ_cells,
            }
        });
        Self {
            cells: base.cells,
            pstate: base.pstate,
            side: base.side,
            phase: base.phase,
            winner: base.winner,
            graveyards: base.graveyards,
            water: base.water,
            scores: base.scores,
            points_to_win: base.points_to_win,
            spawn_locked: base.spawn_locked,
            post_reset_same_turn: base.post_reset_same_turn,
            necro_pick_pending: base.necro_pick_pending,
            opp_reinf: base.reinforcements[(1 - base.side) as usize],
            necros: base.necros,
            roster_hash64: base.roster.hash64,
            spells_enabled: base.spells_enabled,
            spells,
        }
    }
}

/// 128-bit combat/spell/hand hash of `base` covering every field read by `disp_tier3_search`
/// and `verify_and_build_plan` (independent of opponent hidden hand, deck RNG, `ply`, `turn`).
fn compute_disp_root_hash(base: &MinionsState) -> (u64, u64) {
    let mut h1 = FixedState::with_seed(0x9e37_79b9_7f4a_7c15).build_hasher();
    let mut h2 = FixedState::with_seed(0xbf58_476d_1ce4_e5b9).build_hasher();
    macro_rules! feed {
        ($v:expr) => {{
            let val = $v;
            val.hash(&mut h1);
            val.hash(&mut h2);
        }};
    }
    feed!(base.cells);
    feed!(base.pstate);
    feed!(base.side);
    feed!(base.phase);
    feed!(base.winner);
    feed!(base.graveyards);
    feed!(base.water);
    feed!(base.scores);
    feed!(base.points_to_win);
    feed!(base.spawn_locked);
    feed!(base.post_reset_same_turn);
    feed!(base.necro_pick_pending);
    feed!(base.reinforcements[(1 - base.side) as usize]);
    feed!(base.necros);
    feed!(base.roster.hash64);
    feed!(base.spells_enabled);
    if let Some(sp) = base.spells.as_deref() {
        feed!(sp.mana);
        feed!(sp.inf_mana);
        feed!(sp.has_any_dur);
        feed!(sp.turn_spawn_grant);
        feed!(sp.terrains);
        feed!(sp.blockades);
        feed!(sp.terrain_necro_just_picked[base.side as usize]);
        feed!(sp.repeat_spell);
        feed!(sp.force_backed);
        feed!(sp.cold.active_mask);
        feed!(sp.cold.hands[base.side as usize]);
        feed!(sp.cold.offered);
        let occ = base.side_bb(0) | base.side_bb(1);
        for c in cells(occ) {
            let ci = c as usize;
            feed!(c);
            feed!(sp.dmg_hi[ci]);
            feed!(sp.crit_stacks[ci]);
            feed!(sp.last_attack_target[ci]);
            if sp.has_any_dur {
                feed!(sp.unit_durs[ci]);
            }
        }
    }
    (h1.finish(), h2.finish())
}

const DISP_T3_MEMO_SETS: usize = 2048;
const DISP_T3_MEMO_WAYS: usize = 2;
const DISP_T3_MEMO_SLOTS: usize = DISP_T3_MEMO_SETS * DISP_T3_MEMO_WAYS;
const DISP_MEMO_MAX_UNITS: usize = 32;

#[inline]
fn encode_disp_query_key(
    r1: u64,
    r2: u64,
    q: &Query,
    q_fate: &mut [u8; DISP_MEMO_MAX_UNITS],
    q_dest: &mut [u8; DISP_MEMO_MAX_UNITS],
) -> (u64, u64) {
    let ne = q.fate.len();
    let nf = q.dest.len();
    for (i, &f) in q.fate.iter().enumerate() {
        q_fate[i] = match f {
            Fate::Open => 0,
            Fate::Stay => 1,
            Fate::Kill => 2,
            Fate::Unsummon => 3,
        };
    }
    for (i, &d) in q.dest.iter().enumerate() {
        q_dest[i] = match d {
            DestCommit::Open => 0,
            DestCommit::Exiled => 1,
            DestCommit::At(c) => 2u8.wrapping_add(c),
        };
    }
    let mut h1 = FixedState::with_seed(r1 ^ 0x243f_6a88_85a3_08d3).build_hasher();
    let mut h2 = FixedState::with_seed(r2 ^ 0x1319_8a2e_0370_7344).build_hasher();
    r1.hash(&mut h1);
    r2.hash(&mut h2);
    q_fate[..ne].hash(&mut h1);
    q_fate[..ne].hash(&mut h2);
    q_dest[..nf].hash(&mut h1);
    q_dest[..nf].hash(&mut h2);
    (h1.finish(), h2.finish())
}

#[derive(Clone, Default)]
struct DispT3MemoEntry {
    valid: bool,
    k1: u64,
    k2: u64,
    ne: u8,
    nf: u8,
    board: Option<Rc<DispBoardKey>>,
    q_fate: [u8; DISP_MEMO_MAX_UNITS],
    q_dest: [u8; DISP_MEMO_MAX_UNITS],
    hit: Option<(Vec<MinionsMove>, [EnemyDisp; 4], u8)>,
}

/// Reusable thread-local scratch buffers for `disp_tier3_search_uncached` (zero per-call heap
/// allocations for `MinionsState`/`Box<SpellState>`/`Vec<MinionsMove>`, RSS-neutral).
struct DispT3Scratch {
    s1: Option<MinionsState>,
    sm: Option<MinionsState>,
    s_try: Option<MinionsState>,
    hoisted_s: [Option<MinionsState>; 2],
    hoisted_acts: [Vec<MinionsMove>; 2],
    acts: Vec<MinionsMove>,
    m_acts: Vec<MinionsMove>,
    f_chip_pos: [Bb; NUM_CELLS],
}

impl DispT3Scratch {
    fn new() -> Self {
        Self {
            s1: None,
            sm: None,
            s_try: None,
            hoisted_s: [None, None],
            hoisted_acts: [Vec::with_capacity(8), Vec::with_capacity(8)],
            acts: Vec::with_capacity(16),
            m_acts: Vec::with_capacity(4),
            f_chip_pos: [0; NUM_CELLS],
        }
    }
}

thread_local! {
    static DISP_T3_MEMO: RefCell<Vec<DispT3MemoEntry>> = const { RefCell::new(Vec::new()) };
    static DISP_T3_SCRATCH: RefCell<DispT3Scratch> = RefCell::new(DispT3Scratch::new());
}

/// 100% sound necessary pre-check on live `s1` before calling `verify_and_build_plan`:
/// verifies early-win guard, every committed friend `At`/`Exiled`, every committed enemy
/// `Stay`/`Kill`/`Unsummon`, and opponent reinforcement unsummon bounds (`0` false rejections).
#[inline]
fn s1_passes_verify_precheck(
    root: &Root,
    q: &Query,
    s1: &MinionsState,
    f_pos: &[u8],
    f_exiled: u128,
    e_cur: &[u8],
) -> bool {
    let base = &root.base;
    let board_reset =
        (!base.post_reset_same_turn && s1.post_reset_same_turn) || s1.scores != base.scores;
    if s1.winner != 0 || board_reset {
        return true;
    }
    let nf = root.friends.len();
    for fi in 0..nf {
        match q.dest[fi] {
            DestCommit::At(want_c) => {
                if has(f_exiled, fi as u8) || f_pos[fi] != want_c {
                    return false;
                }
            }
            DestCommit::Exiled => {
                if !has(f_exiled, fi as u8) {
                    return false;
                }
            }
            DestCommit::Open => {}
        }
    }
    let ne = root.enemies.len();
    let opp = (1 - base.side) as usize;
    let mut min_uns = [0u8; NUM_BUYABLE];
    let mut max_uns = [0u8; NUM_BUYABLE];
    for ei in 0..ne {
        let ec = e_cur[ei];
        let alive = s1.piece_at(ec).is_some_and(|(sd, _)| sd != base.side);
        match q.fate[ei] {
            Fate::Stay => {
                if !alive {
                    return false;
                }
            }
            Fate::Kill => {
                if alive {
                    return false;
                }
            }
            Fate::Unsummon => {
                if alive {
                    return false;
                }
                if let Some(slot) = root.enemies[ei].unit.reinforcement_slot() {
                    min_uns[slot] = min_uns[slot].saturating_add(1);
                    max_uns[slot] = max_uns[slot].saturating_add(1);
                }
            }
            Fate::Open => {
                if !alive {
                    if let Some(slot) = root.enemies[ei].unit.reinforcement_slot() {
                        max_uns[slot] = max_uns[slot].saturating_add(1);
                    }
                }
            }
        }
    }
    for slot in 0..NUM_BUYABLE {
        let got = s1.reinforcements[opp][slot].saturating_sub(base.reinforcements[opp][slot]);
        if got < min_uns[slot] || got > max_uns[slot] {
            return false;
        }
    }
    true
}

/// Wave-6 Tier-3 2-Epoch Existential Displacement Witness Search (`#1602 §2.1`, `#1618 M2.1, M2.2`):
/// enumerates candidate `(enemy e at h1, h' in B_r(e))` (including `Fate::Stay` choke/aura
/// unblockers!), executes Epoch 1 (chip -> Cat 2a displacement `h1 -> h'`) and Epoch 2
/// (remaining kills/unsummons/moves), and returns a replay-verified `Plan` with `EnemyDisp`
/// recorded in `spec.spells.disps` for surviving `Stay` displacements!
fn disp_tier3_search(root: &Root, q: &Query) -> Option<Plan> {
    disp_tier3_search_inner(root, q, false)
}

fn disp_tier3_search_inner(root: &Root, q: &Query, skip_zero_disp: bool) -> Option<Plan> {
    if !root.has_disp_spells {
        return None;
    }
    let ne = root.enemies.len();
    let nf = root.friends.len();
    #[cfg(test)]
    let memo_enabled = !DISP_T3_MEMO_DISABLED.with(Cell::get)
        && ne <= DISP_MEMO_MAX_UNITS
        && nf <= DISP_MEMO_MAX_UNITS;
    #[cfg(not(test))]
    let memo_enabled = ne <= DISP_MEMO_MAX_UNITS && nf <= DISP_MEMO_MAX_UNITS;

    let ne_u8 = ne as u8;
    let nf_u8 = nf as u8;
    let mut memo_key = (0u64, 0u64);
    let mut set_base = 0usize;
    let mut q_fate = [0u8; DISP_MEMO_MAX_UNITS];
    let mut q_dest = [0u8; DISP_MEMO_MAX_UNITS];
    let mut board_key_opt: Option<Rc<DispBoardKey>> = None;
    if memo_enabled {
        let ((r1, r2), board_key) = root.disp_root_key();
        memo_key = encode_disp_query_key(r1, r2, q, &mut q_fate, &mut q_dest);
        set_base = ((memo_key.0 as usize) & (DISP_T3_MEMO_SETS - 1)) * DISP_T3_MEMO_WAYS;
        let cached: Option<Option<(Vec<MinionsMove>, [EnemyDisp; 4], u8)>> =
            DISP_T3_MEMO.with(|cell| {
                let mut tbl = cell.borrow_mut();
                if tbl.is_empty() {
                    return None;
                }
                for w in 0..DISP_T3_MEMO_WAYS {
                    let idx = set_base + w;
                    let entry = &tbl[idx];
                    if entry.valid
                        && entry.k1 == memo_key.0
                        && entry.k2 == memo_key.1
                        && entry.ne == ne_u8
                        && entry.nf == nf_u8
                        && entry.q_fate[..ne] == q_fate[..ne]
                        && entry.q_dest[..nf] == q_dest[..nf]
                        && entry
                            .board
                            .as_ref()
                            .is_some_and(|eb| Rc::ptr_eq(eb, &board_key) || **eb == *board_key)
                    {
                        let hit = entry.hit.clone();
                        if w > 0 {
                            tbl.swap(set_base, idx);
                        }
                        return Some(hit);
                    }
                }
                None
            });
        if let Some(hit) = cached {
            match hit {
                None => return None,
                Some((acts, disps, n_disp)) => {
                    if let Some(plan) =
                        verify_and_build_plan(root, q, acts, &disps[..usize::from(n_disp)])
                    {
                        return Some(plan);
                    }
                }
            }
        }
        board_key_opt = Some(board_key);
    }

    let res = disp_tier3_search_uncached_pooled(root, q, skip_zero_disp);

    if memo_enabled {
        let hit_store = res.as_ref().map(|plan| {
            let mut darr = [EnemyDisp::new(0, 0); 4];
            let sl = plan.spec.spells.disps_slice();
            let nd = sl.len().min(4);
            darr[..nd].copy_from_slice(&sl[..nd]);
            (plan.actions.clone(), darr, nd as u8)
        });
        DISP_T3_MEMO.with(|cell| {
            let mut tbl = cell.borrow_mut();
            if tbl.is_empty() {
                tbl.resize_with(DISP_T3_MEMO_SLOTS, DispT3MemoEntry::default);
            }
            // Promote new entry to way 0 (O(1) swap avoids cloning `hit` Vec).
            tbl.swap(set_base, set_base + 1);
            tbl[set_base] = DispT3MemoEntry {
                valid: true,
                k1: memo_key.0,
                k2: memo_key.1,
                ne: ne_u8,
                nf: nf_u8,
                board: board_key_opt,
                q_fate,
                q_dest,
                hit: hit_store,
            };
        });
    }
    res
}

/// Epoch-1 non-lethal chip helper for [`disp_tier3_search_uncached`]: prefers a stationary
/// non-moving chipper first, then `Minions::choose_doom_chips`, then a bounded move-to-chip
/// search with O(1) distance/non-lethal pre-filters and explicit `budget` charging so 1 tick
/// never explodes into hundreds of `choose_doom_chips::dfs` calls.
/// Returns `Some((moved_fi, moved_dst))` on success (`(None, NO_CELL)` if stationary).
#[allow(clippy::too_many_arguments)]
fn disp_tier3_epoch1_chip(
    s1: &mut MinionsState,
    acts: &mut Vec<MinionsMove>,
    f_pos: &mut [u8; NUM_CELLS],
    nf: usize,
    f_stats: &[UnitStats],
    q: &Query,
    h1: u8,
    forbid_cell: u8,
    s_try_scratch: &mut Option<MinionsState>,
    chip_budget: &mut usize,
) -> Option<(Option<usize>, u8)> {
    let abs_cnt = s1.unit_dur_at(h1).absorb_count();
    let rem_hp = s1.effective_defense_at(h1);
    let h1_pers = s1.effective_persistent_at(h1);
    let rem_crit = s1
        .spells
        .as_deref()
        .map_or(0, |sp| sp.crit_stacks[h1 as usize]);
    let crit_mult = if rem_crit > 0 { 2u16 } else { 1u16 };

    if abs_cnt == 0 {
        for fi in 0..nf {
            let p = f_pos[fi];
            let fst = &f_stats[fi];
            if dist(p, h1) > u32::from(fst.range)
                || matches!(fst.attack, Attack::Damage(0))
                || matches!(q.dest[fi], DestCommit::At(d) if d != p)
            {
                continue;
            }
            if !s1.can_attack_with_stats(p, fst) || !s1.taunt_allows(p, h1) {
                continue;
            }
            let mv = match fst.attack {
                Attack::Damage(0) => None,
                Attack::Damage(_) if fst.flurry && crit_mult < rem_hp => {
                    Some(MinionsMove::AttackSplit {
                        from: p,
                        to: h1,
                        dmg: 1,
                    })
                }
                Attack::Damage(d) => {
                    let deal = u16::from(d).saturating_mul(crit_mult);
                    if deal >= 1 && deal < rem_hp {
                        Some(MinionsMove::Attack { from: p, to: h1 })
                    } else {
                        None
                    }
                }
                Attack::Unsummon(_) if h1_pers && crit_mult < rem_hp => {
                    Some(MinionsMove::Attack { from: p, to: h1 })
                }
                _ => None,
            };
            if let Some(m) = mv {
                if Minions::is_legal(s1, &m) {
                    s1.apply_in_place(&m);
                    acts.push(m);
                    if s1.damage_on(h1) > 0 {
                        return Some((None, NO_CELL));
                    }
                    return None;
                }
            }
        }
    }

    if let Some(chips) = Minions::choose_doom_chips(s1, &[h1]) {
        for mv in chips {
            if !Minions::is_legal(s1, &mv) {
                return None;
            }
            s1.apply_in_place(&mv);
            acts.push(mv);
        }
        return if s1.damage_on(h1) > 0 {
            Some((None, NO_CELL))
        } else {
            None
        };
    }

    // Try moving one ready non-lumbering friend into range of `h1` to chip it, guarded by O(1)
    // distance + non-lethal pre-filters and bounded `chip_attempts` + `budget` charging!
    let forbid_bb = if forbid_cell == NO_CELL {
        0
    } else {
        bit(forbid_cell)
    };
    let mut chip_attempts = 8usize;
    for fi in 0..nf {
        if chip_attempts == 0 || *chip_budget == 0 {
            break;
        }
        let p = f_pos[fi];
        let fst = &f_stats[fi];
        if fst.lumbering
            || matches!(fst.attack, Attack::Damage(0))
            || !s1.can_move_piece(p)
            || !s1.can_attack_with_stats(p, fst)
        {
            continue;
        }
        if dist(p, h1) > u32::from(fst.speed) + u32::from(fst.range) {
            continue;
        }
        if abs_cnt == 0 {
            let can_chip = match fst.attack {
                Attack::Damage(0) => false,
                Attack::Damage(_) if fst.flurry => crit_mult < rem_hp,
                Attack::Damage(d) => {
                    let deal = u16::from(d).saturating_mul(crit_mult);
                    deal >= 1 && deal < rem_hp
                }
                Attack::Unsummon(_) => h1_pers && crit_mult < rem_hp,
            };
            if !can_chip {
                continue;
            }
        }
        let ring = attack_ring(h1, fst.range);
        let cand_m = match q.dest[fi] {
            DestCommit::At(d) if has(ring, d) => bit(d),
            DestCommit::Open => s1.move_reach_raw(p) & ring,
            _ => 0,
        } & s1.empty_bb()
            & !forbid_bb;
        for m in cells(cand_m) {
            if chip_attempts == 0 || *chip_budget == 0 {
                break;
            }
            let mv = MinionsMove::Move { from: p, to: m };
            if !Minions::is_legal(s1, &mv) {
                continue;
            }
            chip_attempts -= 1;
            *chip_budget = chip_budget.saturating_sub(1);
            let s_try = match s_try_scratch {
                Some(st) => {
                    st.clone_from(s1);
                    st
                }
                None => s_try_scratch.insert(s1.clone()),
            };
            s_try.apply_in_place(&mv);
            if let Some(chips) = Minions::choose_doom_chips(s_try, &[h1]) {
                let mut ok_c = true;
                for cmv in &chips {
                    if !Minions::is_legal(s_try, cmv) {
                        ok_c = false;
                        break;
                    }
                    s_try.apply_in_place(cmv);
                }
                if ok_c && s_try.damage_on(h1) > 0 {
                    s1.clone_from(s_try);
                    acts.push(mv);
                    acts.extend(chips);
                    f_pos[fi] = m;
                    return Some((Some(fi), m));
                }
            }
        }
    }
    None
}

#[inline]
fn disp_tier3_search_uncached_pooled(
    root: &Root,
    q: &Query,
    skip_zero_disp: bool,
) -> Option<Plan> {
    DISP_T3_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            disp_tier3_search_uncached(root, q, skip_zero_disp, &mut scratch)
        } else {
            let mut local = DispT3Scratch::new();
            disp_tier3_search_uncached(root, q, skip_zero_disp, &mut local)
        }
    })
}

/// Fast live-hand check (`s1.spells.cold.hands[side][spell] > 0`) before calling `Minions::is_legal`.
#[inline]
fn s1_has_spell(s1: &MinionsState, side: usize, spell: SpellId) -> bool {
    s1.spells.as_deref().is_some_and(|sp| {
        (sp.cold.active_mask & spell.bit()) != 0 && sp.cold.hands[side][spell.index()] > 0
    })
}

fn disp_tier3_search_uncached(
    root: &Root,
    q: &Query,
    skip_zero_disp: bool,
    scratch: &mut DispT3Scratch,
) -> Option<Plan> {
    if root.base.spells_enabled && !root.base.necro_pick_pending[root.base.side as usize] {
        if let Some(sp) = root.base.spells.as_deref() {
            if let Some((oa, ob)) = sp.cold.offered {
                let active = sp.cold.active_mask;
                let touches = |s: SpellId| -> bool {
                    (active & s.bit()) != 0
                        && (s.index() <= 13 || s == SpellId::ManaWell || s == SpellId::Repeat)
                };
                let ta = touches(oa);
                let tb = ob != oa && touches(ob);
                if ta || tb {
                    if ta {
                        let pick_mv = MinionsMove::PickSpell { idx: 0 };
                        let mut s0 = root.base.clone();
                        s0.apply_in_place(&pick_mv);
                        if let Some(p) = disp_tier3_search_uncached_on_base(
                            root,
                            &s0,
                            Some(pick_mv),
                            q,
                            skip_zero_disp,
                            scratch,
                        ) {
                            return Some(p);
                        }
                    }
                    if tb {
                        let pick_mv = MinionsMove::PickSpell { idx: 1 };
                        let mut s1 = root.base.clone();
                        s1.apply_in_place(&pick_mv);
                        if let Some(p) = disp_tier3_search_uncached_on_base(
                            root,
                            &s1,
                            Some(pick_mv),
                            q,
                            skip_zero_disp,
                            scratch,
                        ) {
                            return Some(p);
                        }
                    }
                    return None;
                }
                // W43A-R2: even when `!ta && !tb`, picking `oa` (`idx = 0`) supplies `+1` hand-size
                // collateral for mana-debt displacement casts (e.g. `mana = 0`, `hand = {Trap}`,
                // `offered = (Shield, Terraform)`). `try_verify_plan` tries unpicked replay first
                // before prepending `PickSpell(0)`, so zero spurious picks are emitted otherwise.
                let pick_mv = MinionsMove::PickSpell { idx: 0 };
                let mut s0 = root.base.clone();
                s0.apply_in_place(&pick_mv);
                return disp_tier3_search_uncached_on_base(
                    root,
                    &s0,
                    Some(pick_mv),
                    q,
                    skip_zero_disp,
                    scratch,
                );
            }
        }
    }
    disp_tier3_search_uncached_on_base(root, &root.base, None, q, skip_zero_disp, scratch)
}

fn disp_tier3_search_uncached_on_base(
    root: &Root,
    base: &MinionsState,
    pick_mv: Option<MinionsMove>,
    q: &Query,
    skip_zero_disp: bool,
    scratch: &mut DispT3Scratch,
) -> Option<Plan> {
    let board = &root.board;
    let side = base.side as usize;
    let try_verify_plan = |acts: &[MinionsMove], rec_disps: &[EnemyDisp]| -> Option<Plan> {
        if let Some(plan) = verify_and_build_plan(root, q, acts.to_vec(), rec_disps) {
            return Some(plan);
        }
        if let Some(pmv) = pick_mv {
            let mut with_pick = Vec::with_capacity(acts.len() + 1);
            with_pick.push(pmv);
            with_pick.extend_from_slice(acts);
            return verify_and_build_plan(root, q, with_pick, rec_disps);
        }
        None
    };
    let base_committed = committed_stay_bb(root, q) | stay_bb(root, q);
    let nf = board.friends.len();
    let ne = board.enemies.len();
    let mut budget = 32usize;
    let mut chip_budget = 24usize;

    // Precompute compact index lists and optimistic reach ONCE using precomputed `board.friend_stats`.
    let f_stats: &[UnitStats] = &board.friend_stats;
    let f_chip_pos = &mut scratch.f_chip_pos;
    let mut target_idxs = [0u8; NUM_CELLS];
    let mut num_targets = 0usize;
    let mut target_atk_rings: Bb = 0;
    for ei in 0..ne {
        if matches!(q.fate[ei], Fate::Kill | Fate::Unsummon) {
            target_idxs[num_targets] = ei as u8;
            num_targets += 1;
        }
    }
    let has_any_kill_or_uns = num_targets > 0;
    let mut committed_mover_dsts: Bb = 0;
    let mut mover_path_blockers: Bb = 0;
    let mut max_f_range: u8 = 0;
    let mut cmover_idxs = [0u8; NUM_CELLS];
    let mut n_cmovers = 0usize;
    let mut exile_idxs = [0u8; NUM_CELLS];
    let mut n_exiles = 0usize;
    let mut open_mover_idxs = [0u8; NUM_CELLS];
    let mut n_open_movers = 0usize;
    let mut atk_friend_idxs = [0u8; NUM_CELLS];
    let mut n_atk_friends = 0usize;
    let mut r1_chip_union: Bb = 0;
    let mut all_atk_target_bb: Bb = 0;

    for (fi, fr) in board.friends.iter().enumerate() {
        let fi_info = &board.disp_friends[fi];
        let fst = &f_stats[fi];
        f_chip_pos[fi] = 0;
        if fi_info.range > max_f_range {
            max_f_range = fi_info.range;
        }
        let has_atk = !matches!(fi_info.attack, Attack::Damage(0));
        if has_atk {
            atk_friend_idxs[n_atk_friends] = fi as u8;
            n_atk_friends += 1;
        }
        match q.dest[fi] {
            DestCommit::At(dst) => {
                if dst != fr.cell {
                    cmover_idxs[n_cmovers] = fi as u8;
                    n_cmovers += 1;
                    committed_mover_dsts |= bit(dst);
                    mover_path_blockers |= bit(dst);
                    if let Some(di) = root.dest_index(fi, dst) {
                        for &b in &board.reach[fi][di].blockers {
                            mover_path_blockers |= b;
                        }
                    } else {
                        mover_path_blockers |=
                            REACH_BALL[fr.cell as usize][(fst.speed as usize).min(6)];
                    }
                }
            }
            DestCommit::Open => {
                if !fi_info.lumbering && has_atk {
                    open_mover_idxs[n_open_movers] = fi as u8;
                    n_open_movers += 1;
                    if has_any_kill_or_uns && base.can_move_piece(fr.cell) {
                        mover_path_blockers |= fi_info.unblock_bb;
                    }
                }
            }
            DestCommit::Exiled => {
                exile_idxs[n_exiles] = fi as u8;
                n_exiles += 1;
            }
        }
        if !has_atk || (!fi_info.can_atk && !fi_info.already_atk) {
            continue;
        }
        let cpos = if fi_info.can_atk {
            match q.dest[fi] {
                DestCommit::At(dst) => {
                    let mut b = bit(fr.cell);
                    if !fi_info.lumbering || dst == fr.cell {
                        b |= bit(dst);
                    }
                    b
                }
                DestCommit::Open | DestCommit::Exiled => {
                    if fi_info.lumbering || !base.can_move_piece(fr.cell) {
                        bit(fr.cell)
                    } else {
                        fi_info.open_pos_bb
                    }
                }
            }
        } else {
            bit(fr.cell)
        };
        f_chip_pos[fi] = cpos;
        if fi_info.range == 1 {
            r1_chip_union |= cpos;
        } else if fi_info.range > 1 {
            for p in cells(cpos) {
                all_atk_target_bb |= attack_ring(p, fi_info.range);
            }
        }
    }
    all_atk_target_bb |= dilate(r1_chip_union);

    if has_any_kill_or_uns && max_f_range > 0 {
        for &ei_u8 in &target_idxs[..num_targets] {
            target_atk_rings |= attack_ring(board.enemies[ei_u8 as usize].cell, max_f_range);
        }
    }
    let mut open_blocking_friend_bb: Bb = 0;
    let needed_clear_bb = committed_mover_dsts | target_atk_rings;
    for (fi, fr) in board.friends.iter().enumerate() {
        if matches!(q.dest[fi], DestCommit::Open) && has(needed_clear_bb, fr.cell) {
            open_blocking_friend_bb |= bit(fr.cell);
        }
    }
    let allow_stay_prune = !root.has_combat_spells || num_targets <= 3;

    let mw_opts: &[bool] = if !root.combat_cap.base_inf && root.combat_cap.hand_mw > 0 {
        &[false, true]
    } else {
        &[false]
    };
    let has_dstumble = root.combat_cap.hand_cat2a[1] > 0;
    let has_rep_card = root.combat_cap.hand_rep > 0;
    let has_b1_kill_cards = root.has_combat_spells
        && (root.combat_cap.hand_cat1[SpellId::Fester.index()]
            | root.combat_cap.hand_cat1[SpellId::Dismember.index()]
            | root.combat_cap.hand_cat2a[3]
            | root.combat_cap.hand_cat2a[4])
            > 0;
    let has_b1_uns_cards = root.has_combat_spells
        && (root.combat_cap.hand_cat1[SpellId::Unsummon.index()]
            | root.combat_cap.hand_cat1[SpellId::Fester.index()]
            | root.combat_cap.hand_cat2a[3]
            | root.combat_cap.hand_cat2a[4])
            > 0;

    let mut h_cands = [0u8; NUM_CELLS];
    let mut f_pos = [0u8; NUM_CELLS];
    let mut e_cur = [0u8; NUM_CELLS];
    let mut disp_steps = [EnemyDisp::new(0, 0); 4];

    // Fast 0-disp Epoch-2 probe: skipped ONLY when caller already proved static 0-disp UNSAT
    // (`skip_zero_disp == true`), otherwise probes 0-disp first for strictly cheaper witnesses.
    if !skip_zero_disp {
        for &use_mw in mw_opts {
            let s1 = match &mut scratch.s1 {
                Some(s) => {
                    s.clone_from(base);
                    s
                }
                None => scratch.s1.insert(base.clone()),
            };
            scratch.acts.clear();
            for fi in 0..nf {
                f_pos[fi] = board.friends[fi].cell;
            }
            for ei in 0..ne {
                e_cur[ei] = board.enemies[ei].cell;
            }
            let mut f_exiled: u128 = 0;
            if use_mw {
                let mv = MinionsMove::CastSpell {
                    spell: SpellId::ManaWell,
                    target: NO_CELL,
                };
                if Minions::is_legal(s1, &mv) {
                    s1.apply_in_place(&mv);
                    scratch.acts.push(mv);
                }
            }
            for _round in 0..4 {
                let mut progress = false;
                let mut any_pending_move = false;
                for &fi_u8 in &cmover_idxs[..n_cmovers] {
                    let fi = fi_u8 as usize;
                    if let DestCommit::At(dst) = q.dest[fi] {
                        let p = f_pos[fi];
                        if p != dst {
                            let mv = MinionsMove::Move { from: p, to: dst };
                            if Minions::is_legal(s1, &mv) {
                                s1.apply_in_place(&mv);
                                scratch.acts.push(mv);
                                f_pos[fi] = dst;
                                progress = true;
                            } else {
                                any_pending_move = true;
                            }
                        }
                    }
                }
                let mut any_pending_target = false;
                for &ei_u8 in &target_idxs[..num_targets] {
                    let ei = ei_u8 as usize;
                    let ec = e_cur[ei];
                    if s1.piece_at(ec).is_none_or(|(sd, _)| sd == base.side) {
                        continue;
                    }
                    let want_uns = q.fate[ei] == Fate::Unsummon;
                    for &fi_u8 in &open_mover_idxs[..n_open_movers] {
                        let fi = fi_u8 as usize;
                        let fst = &f_stats[fi];
                        let p = f_pos[fi];
                        if dist(p, ec) <= u32::from(fst.range) || !s1.can_move_piece(p) {
                            continue;
                        }
                        let ring = attack_ring(ec, fst.range);
                        if let Some(m) = cells(s1.move_reach_raw(p) & s1.empty_bb() & ring).next() {
                            let mv = MinionsMove::Move { from: p, to: m };
                            if Minions::is_legal(s1, &mv) {
                                s1.apply_in_place(&mv);
                                scratch.acts.push(mv);
                                f_pos[fi] = m;
                                progress = true;
                                break;
                            }
                        }
                    }
                    for &fi_u8 in &atk_friend_idxs[..n_atk_friends] {
                        if s1.piece_at(ec).is_none_or(|(sd, _)| sd == base.side) {
                            break;
                        }
                        let fi = fi_u8 as usize;
                        let fst = &f_stats[fi];
                        if want_uns && !matches!(fst.attack, Attack::Unsummon(_)) {
                            continue;
                        }
                        let p = f_pos[fi];
                        if dist(p, ec) > u32::from(fst.range) {
                            continue;
                        }
                        if !s1.can_attack_with_stats(p, fst) || !s1.taunt_allows(p, ec) {
                            continue;
                        }
                        let mv = MinionsMove::Attack { from: p, to: ec };
                        if Minions::is_legal(s1, &mv) {
                            s1.apply_in_place(&mv);
                            scratch.acts.push(mv);
                            progress = true;
                        }
                    }
                    if (want_uns && has_b1_uns_cards) || (!want_uns && has_b1_kill_cards) {
                        let b1_fin = if want_uns {
                            [
                                (
                                    SpellId::Unsummon,
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Unsummon,
                                        target: ec,
                                    },
                                ),
                                (
                                    SpellId::WildCard,
                                    MinionsMove::CastSpell2 {
                                        spell: SpellId::WildCard,
                                        target: ec,
                                        target2: WILD_CARD_MODE_UNSUMMON,
                                    },
                                ),
                                (
                                    SpellId::Fester,
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Fester,
                                        target: ec,
                                    },
                                ),
                                (
                                    SpellId::Trap,
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Trap,
                                        target: ec,
                                    },
                                ),
                            ]
                        } else {
                            [
                                (
                                    SpellId::Fester,
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Fester,
                                        target: ec,
                                    },
                                ),
                                (
                                    SpellId::Dismember,
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Dismember,
                                        target: ec,
                                    },
                                ),
                                (
                                    SpellId::WildCard,
                                    MinionsMove::CastSpell2 {
                                        spell: SpellId::WildCard,
                                        target: ec,
                                        target2: WILD_CARD_MODE_DAMAGE,
                                    },
                                ),
                                (
                                    SpellId::Trap,
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Trap,
                                        target: ec,
                                    },
                                ),
                            ]
                        };
                        for _ in 0..3 {
                            if s1.piece_at(ec).is_none_or(|(sd, _)| sd == base.side) {
                                break;
                            }
                            let mut any = false;
                            for (sp_id, mv) in b1_fin {
                                if s1_has_spell(s1, side, sp_id) && Minions::is_legal(s1, &mv) {
                                    s1.apply_in_place(&mv);
                                    scratch.acts.push(mv);
                                    progress = true;
                                    any = true;
                                    break;
                                }
                            }
                            if !any {
                                break;
                            }
                        }
                    }
                    if s1.piece_at(ec).is_some_and(|(sd, _)| sd != base.side) {
                        any_pending_target = true;
                    }
                }
                let board_reset = (!base.post_reset_same_turn && s1.post_reset_same_turn)
                    || s1.scores != base.scores;
                if !progress
                    || s1.winner != 0
                    || board_reset
                    || (!any_pending_move && !any_pending_target)
                {
                    break;
                }
            }
            for &fi_u8 in &exile_idxs[..n_exiles] {
                let fi = fi_u8 as usize;
                let mv = MinionsMove::Exile { at: f_pos[fi] };
                if Minions::is_legal(s1, &mv) {
                    apply_clearing_exile_in_place(s1, f_pos[fi], Some(&mut scratch.acts));
                    if s1.piece_at(f_pos[fi]).is_none_or(|(sd, _)| sd != base.side) {
                        f_exiled |= bit(fi_u8);
                    }
                }
            }
            if s1_passes_verify_precheck(root, q, s1, &f_pos[..nf], f_exiled, &e_cur[..ne]) {
                if let Some(plan) = try_verify_plan(&scratch.acts, &[]) {
                    return Some(plan);
                }
            }
        }
    }

    for (e, en_info) in board.disp_enemies.iter().enumerate() {
        if en_info.necro {
            continue;
        }
        let h1 = en_info.cell;
        let (max_casts_e, max_hexes_e) = root.disp_casts_and_hexes(en_info.ward);
        if max_casts_e == 0 {
            continue;
        }
        // Sound O(1) chip pre-filter using precomputed `DispEnemyInfo`.
        let mut chip_move_ring: Bb = 0;
        if !en_info.already_damaged {
            if en_info.defense <= 1 || en_info.force_backed {
                continue;
            }
            let abs_cnt = en_info.abs_cnt as usize;
            let mut total_strikes = 0usize;
            let mut any_nonlethal = false;
            let ring1 = attack_ring(h1, 1);
            for &fi_u8 in &atk_friend_idxs[..n_atk_friends] {
                let fi = fi_u8 as usize;
                if f_chip_pos[fi] == 0 {
                    continue;
                }
                let fi_info = &board.disp_friends[fi];
                let ring = if fi_info.range == 1 {
                    ring1
                } else {
                    attack_ring(h1, fi_info.range)
                };
                if (f_chip_pos[fi] & ring) == 0 {
                    continue;
                }
                total_strikes += usize::from(board.friend_multi_cap[fi]);
                if !fi_info.lumbering && base.can_move_piece(board.friends[fi].cell) {
                    chip_move_ring |= ring;
                }
                let can_chip = match fi_info.attack {
                    Attack::Damage(0) => false,
                    Attack::Damage(_) if fi_info.flurry => true,
                    Attack::Damage(d) => u16::from(d) < en_info.defense,
                    Attack::Unsummon(_) => en_info.persistent,
                };
                if can_chip {
                    any_nonlethal = true;
                }
            }
            if total_strikes <= abs_cnt || (abs_cnt == 0 && !any_nonlethal) {
                continue;
            }
        }
        let max_r = max_hexes_e.min(2);
        let committed_no_e = base_committed & !bit(h1);
        let enter_bb = en_info.enter_bb;
        let mut b_r =
            (REACH_BALL[h1 as usize][max_r as usize] & !bit(h1)) & enter_bb & !committed_no_e;
        if b_r == 0 {
            continue;
        }

        // Sound relevance filter for undamaged/damaged `Stay`/`Open` enemies.
        let is_target = matches!(q.fate[e], Fate::Kill | Fate::Unsummon);
        let has_aura = en_info.has_taunt_or_sticky;
        let unblocks = has(mover_path_blockers, h1);
        if allow_stay_prune && !is_target && !has_aura && !unblocks {
            b_r &= open_blocking_friend_bb;
            if b_r == 0 {
                continue;
            }
        }

        // Sort candidate `h'` on stack with O(1) `all_atk_target_bb` lookup for targets.
        let mut nh = 0usize;
        for hp in cells(b_r) {
            h_cands[nh] = hp;
            nh += 1;
        }
        if nh > 1 {
            if is_target {
                h_cands[..nh].sort_unstable_by_key(|&hp| {
                    (
                        !has(all_atk_target_bb, hp),
                        dist(h1, hp),
                        has(mover_path_blockers, hp),
                        hp,
                    )
                });
            } else {
                h_cands[..nh]
                    .sort_unstable_by_key(|&hp| (has(mover_path_blockers, hp), dist(h1, hp), hp));
            }
        }

        let mut tried_clean_d1 = false;
        let mut tried_clean_d2 = false;
        let clean_forbid_bb = mover_path_blockers | chip_move_ring | target_atk_rings;
        // Hoisted Epoch-1 chip cache per `(e, use_mw)` for `hp_empty == true` candidates:
        // `0 = uncomputed`, `1 = impossible (even without forbidding any h')`, `2 = ready`.
        let mut hoisted_status = [0u8; 2];
        let mut hoisted_chip_fi: [Option<usize>; 2] = [None, None];
        let mut hoisted_chip_dst = [NO_CELL; 2];

        for &h_prime in &h_cands[..nh] {
            if budget == 0 {
                return None;
            }
            // Pre-filter un-clearable `h_prime` occupants and impossible 2-step chains BEFORE cloning `base`.
            let hp_empty = match base.piece_at(h_prime) {
                Some((sd, _)) => {
                    if sd != base.side || !base.can_move_piece(h_prime) {
                        continue;
                    }
                    let fi_blk = board.friend_at[h_prime as usize] as usize;
                    if !matches!(q.dest[fi_blk], DestCommit::Open)
                        && !matches!(q.dest[fi_blk], DestCommit::At(d) if d != h_prime)
                    {
                        continue;
                    }
                    false
                }
                None => true,
            };
            if hp_empty && mw_opts.iter().all(|&mw| hoisted_status[usize::from(mw)] == 1) {
                continue;
            }
            let d12 = dist(h1, h_prime);
            if d12 == 2
                && !has_dstumble
                && (max_casts_e < 2 || (dilate(bit(h1)) & dilate(bit(h_prime)) & enter_bb) == 0)
            {
                continue;
            }
            // Sound isomorphism collapse for non-target, non-aura `Stay`/`Open` enemies.
            let is_clean_non_target =
                !is_target && !has_aura && hp_empty && !has(clean_forbid_bb, h_prime);
            if is_clean_non_target {
                if d12 == 1 && tried_clean_d1 {
                    continue;
                }
                if d12 == 2 && tried_clean_d2 {
                    continue;
                }
            }
            budget -= 1;

            let mut all_mw_disp_d1 = true;
            let mut all_mw_disp_d2_direct = true;
            for &use_mw in mw_opts {
                let mw_i = usize::from(use_mw);
                if hp_empty && hoisted_status[mw_i] == 1 {
                    all_mw_disp_d1 = false;
                    all_mw_disp_d2_direct = false;
                    continue;
                }
                let mut f_exiled: u128 = 0;

                // Lazily compute hoisted Epoch-1 chip prefix ONCE per `(e, use_mw)` for empty `h'`.
                if hp_empty && hoisted_status[mw_i] == 0 {
                    let sh = match &mut scratch.hoisted_s[mw_i] {
                        Some(s) => {
                            s.clone_from(base);
                            s
                        }
                        None => scratch.hoisted_s[mw_i].insert(base.clone()),
                    };
                    let hacts = &mut scratch.hoisted_acts[mw_i];
                    hacts.clear();
                    for fi in 0..nf {
                        f_pos[fi] = board.friends[fi].cell;
                    }
                    let mut mw_ok = true;
                    if use_mw {
                        let mv = MinionsMove::CastSpell {
                            spell: SpellId::ManaWell,
                            target: NO_CELL,
                        };
                        if Minions::is_legal(sh, &mv) {
                            sh.apply_in_place(&mv);
                            hacts.push(mv);
                        } else {
                            mw_ok = false;
                        }
                    }
                    if !mw_ok {
                        hoisted_status[mw_i] = 1;
                        all_mw_disp_d1 = false;
                        all_mw_disp_d2_direct = false;
                        continue;
                    }
                    let mut c_fi: Option<usize> = None;
                    let mut c_dst = NO_CELL;
                    let ok = if sh.damage_on(h1) == 0 {
                        match disp_tier3_epoch1_chip(
                            sh,
                            hacts,
                            &mut f_pos,
                            nf,
                            f_stats,
                            q,
                            h1,
                            NO_CELL,
                            &mut scratch.s_try,
                            &mut chip_budget,
                        ) {
                            Some((mfi, mdst)) => {
                                c_fi = mfi;
                                c_dst = mdst;
                                sh.piece_at(h1).is_some_and(|(sd, _)| sd != base.side)
                                    && sh.damage_on(h1) > 0
                            }
                            None => false,
                        }
                    } else {
                        sh.piece_at(h1).is_some_and(|(sd, _)| sd != base.side)
                    };
                    if ok {
                        hoisted_status[mw_i] = 2;
                        hoisted_chip_fi[mw_i] = c_fi;
                        hoisted_chip_dst[mw_i] = c_dst;
                    } else {
                        hoisted_status[mw_i] = 1;
                        all_mw_disp_d1 = false;
                        all_mw_disp_d2_direct = false;
                        continue;
                    }
                }

                let s1 = if hp_empty
                    && hoisted_status[mw_i] == 2
                    && hoisted_chip_dst[mw_i] != h_prime
                {
                    let sh = scratch.hoisted_s[mw_i].as_ref().expect("hoisted_s ready");
                    let s1 = match &mut scratch.s1 {
                        Some(s) => {
                            s.clone_from(sh);
                            s
                        }
                        None => scratch.s1.insert(sh.clone()),
                    };
                    scratch.acts.clear();
                    scratch.acts.extend_from_slice(&scratch.hoisted_acts[mw_i]);
                    for fi in 0..nf {
                        f_pos[fi] = board.friends[fi].cell;
                    }
                    if let Some(cfi) = hoisted_chip_fi[mw_i] {
                        f_pos[cfi] = hoisted_chip_dst[mw_i];
                    }
                    s1
                } else {
                    let s1 = match &mut scratch.s1 {
                        Some(s) => {
                            s.clone_from(base);
                            s
                        }
                        None => scratch.s1.insert(base.clone()),
                    };
                    scratch.acts.clear();
                    for fi in 0..nf {
                        f_pos[fi] = board.friends[fi].cell;
                    }
                    if use_mw {
                        let mv = MinionsMove::CastSpell {
                            spell: SpellId::ManaWell,
                            target: NO_CELL,
                        };
                        if Minions::is_legal(s1, &mv) {
                            s1.apply_in_place(&mv);
                            scratch.acts.push(mv);
                        } else {
                            all_mw_disp_d1 = false;
                            all_mw_disp_d2_direct = false;
                            continue;
                        }
                    }
                    // Clear `h_prime` if a movable friendly unit currently stands on `h_prime`.
                    if let Some((sd, _)) = s1.piece_at(h_prime) {
                        if sd != base.side {
                            all_mw_disp_d1 = false;
                            all_mw_disp_d2_direct = false;
                            continue;
                        }
                        let fi_blk = board.friend_at[h_prime as usize] as usize;
                        let dst_opt = match q.dest[fi_blk] {
                            DestCommit::At(d) if d != h_prime => Some(d),
                            DestCommit::Open => {
                                let reach_bb =
                                    s1.move_reach_raw(h_prime) & s1.empty_bb() & !bit(h1);
                                cells(reach_bb).next()
                            }
                            _ => None,
                        };
                        let Some(d_clr) = dst_opt else {
                            all_mw_disp_d1 = false;
                            all_mw_disp_d2_direct = false;
                            continue;
                        };
                        let mv = MinionsMove::Move {
                            from: h_prime,
                            to: d_clr,
                        };
                        if !Minions::is_legal(s1, &mv) {
                            all_mw_disp_d1 = false;
                            all_mw_disp_d2_direct = false;
                            continue;
                        }
                        s1.apply_in_place(&mv);
                        scratch.acts.push(mv);
                        f_pos[fi_blk] = d_clr;
                    }

                    // Epoch 1: ensure `h1` is strictly damaged & alive (`0 < dmg < def`).
                    if s1.damage_on(h1) == 0
                        && disp_tier3_epoch1_chip(
                            s1,
                            &mut scratch.acts,
                            &mut f_pos,
                            nf,
                            f_stats,
                            q,
                            h1,
                            h_prime,
                            &mut scratch.s_try,
                            &mut chip_budget,
                        )
                        .is_none()
                    {
                        all_mw_disp_d1 = false;
                        all_mw_disp_d2_direct = false;
                        continue;
                    }
                    s1
                };
                if s1.piece_at(h1).is_none_or(|(sd, _)| sd == base.side) || s1.damage_on(h1) == 0 {
                    all_mw_disp_d1 = false;
                    all_mw_disp_d2_direct = false;
                    continue;
                }

                // Boundary: cast cheapest legal Cat 2a displacement `h1 -> h_prime`.
                let mut disp_applied = false;
                let mut direct_ds_applied = false;
                let mut n_disp = 0usize;
                if d12 == 1 {
                    let allow_fb = q.fate[e] == Fate::Stay
                        || (root.has_combat_spells
                            && (root.combat_cap.hand_cat1[SpellId::Fester.index()]
                                | root.combat_cap.hand_cat1[SpellId::Dismember.index()]
                                | root.combat_cap.hand_cat1[SpellId::Unsummon.index()]
                                | root.combat_cap.hand_cat2a[3]
                                | root.combat_cap.hand_cat2a[4])
                                > 0);
                    let candidates: &[SpellId] = if allow_fb {
                        &[
                            SpellId::ForceBack,
                            SpellId::Stumble,
                            SpellId::WildCard,
                            SpellId::Trap,
                            SpellId::DoubleStumble,
                        ]
                    } else {
                        &[
                            SpellId::Stumble,
                            SpellId::Trap,
                            SpellId::WildCard,
                            SpellId::DoubleStumble,
                        ]
                    };
                    for &sp in candidates {
                        if !s1_has_spell(s1, side, sp) {
                            continue;
                        }
                        let mv = MinionsMove::CastSpell2 {
                            spell: sp,
                            target: h1,
                            target2: h_prime,
                        };
                        if Minions::is_legal(s1, &mv) {
                            s1.apply_in_place(&mv);
                            scratch.acts.push(mv);
                            disp_steps[n_disp] = EnemyDisp::new(h1, h_prime);
                            n_disp += 1;
                            disp_applied = true;
                            break;
                        }
                    }
                } else if d12 == 2 {
                    let mv_ds = MinionsMove::CastSpell2 {
                        spell: SpellId::DoubleStumble,
                        target: h1,
                        target2: h_prime,
                    };
                    if has_dstumble
                        && s1_has_spell(s1, side, SpellId::DoubleStumble)
                        && Minions::is_legal(s1, &mv_ds)
                    {
                        s1.apply_in_place(&mv_ds);
                        scratch.acts.push(mv_ds);
                        disp_steps[n_disp] = EnemyDisp::new(h1, h_prime);
                        n_disp += 1;
                        disp_applied = true;
                        direct_ds_applied = true;
                    } else if max_casts_e >= 2 {
                        // Try 2-step 1-hex displacement chain `h1 -> h_mid -> h_prime` (with optional `Repeat`).
                        let mids = dilate(bit(h1)) & dilate(bit(h_prime)) & s1.empty_bb() & enter_bb;
                        let rep_opts: &[bool] = if has_rep_card {
                            &[false, true]
                        } else {
                            &[false]
                        };
                        'chain: for h_mid in cells(mids) {
                            let step1_sp = [
                                SpellId::Stumble,
                                SpellId::ForceBack,
                                SpellId::WildCard,
                                SpellId::Trap,
                            ];
                            for &sp1 in &step1_sp {
                                if !s1_has_spell(s1, side, sp1) {
                                    continue;
                                }
                                let mv1 = MinionsMove::CastSpell2 {
                                    spell: sp1,
                                    target: h1,
                                    target2: h_mid,
                                };
                                if !Minions::is_legal(s1, &mv1) {
                                    continue;
                                }
                                for &use_rep in rep_opts {
                                    let s_m = match &mut scratch.sm {
                                        Some(s) => {
                                            s.clone_from(s1);
                                            s
                                        }
                                        None => scratch.sm.insert(s1.clone()),
                                    };
                                    scratch.m_acts.clear();
                                    if use_rep {
                                        let rmv = MinionsMove::CastSpell {
                                            spell: SpellId::Repeat,
                                            target: NO_CELL,
                                        };
                                        if !Minions::is_legal(s_m, &rmv) {
                                            continue;
                                        }
                                        s_m.apply_in_place(&rmv);
                                        scratch.m_acts.push(rmv);
                                    }
                                    if !Minions::is_legal(s_m, &mv1) {
                                        continue;
                                    }
                                    s_m.apply_in_place(&mv1);
                                    scratch.m_acts.push(mv1);
                                    for &sp2 in &step1_sp {
                                        if !s1_has_spell(s_m, side, sp2) {
                                            continue;
                                        }
                                        let mv2 = MinionsMove::CastSpell2 {
                                            spell: sp2,
                                            target: h_mid,
                                            target2: h_prime,
                                        };
                                        if Minions::is_legal(s_m, &mv2) {
                                            s_m.apply_in_place(&mv2);
                                            scratch.m_acts.push(mv2);
                                            s1.clone_from(s_m);
                                            scratch.acts.extend_from_slice(&scratch.m_acts);
                                            disp_steps[n_disp] = EnemyDisp::new(h1, h_mid);
                                            disp_steps[n_disp + 1] = EnemyDisp::new(h_mid, h_prime);
                                            n_disp += 2;
                                            disp_applied = true;
                                            break 'chain;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if !disp_applied {
                    all_mw_disp_d1 = false;
                    all_mw_disp_d2_direct = false;
                    continue;
                }
                if !direct_ds_applied {
                    all_mw_disp_d2_direct = false;
                }

                // Epoch 2 (static `epos' = eh[e := h']`): complete remaining moves, kills, unsummons!
                for ei in 0..ne {
                    e_cur[ei] = board.enemies[ei].cell;
                }
                e_cur[e] = h_prime;
                for _round in 0..4 {
                    let mut progress = false;
                    let mut any_pending_move = false;
                    for &fi_u8 in &cmover_idxs[..n_cmovers] {
                        let fi = fi_u8 as usize;
                        if let DestCommit::At(dst) = q.dest[fi] {
                            let p = f_pos[fi];
                            if p != dst {
                                let mv = MinionsMove::Move { from: p, to: dst };
                                if Minions::is_legal(s1, &mv) {
                                    s1.apply_in_place(&mv);
                                    scratch.acts.push(mv);
                                    f_pos[fi] = dst;
                                    progress = true;
                                } else {
                                    any_pending_move = true;
                                }
                            }
                        }
                    }
                    let mut any_pending_target = false;
                    for &ei_u8 in &target_idxs[..num_targets] {
                        let ei = ei_u8 as usize;
                        let ec = e_cur[ei];
                        if s1.piece_at(ec).is_none_or(|(sd, _)| sd == base.side) {
                            continue;
                        }
                        let want_uns = q.fate[ei] == Fate::Unsummon;
                        for &fi_u8 in &open_mover_idxs[..n_open_movers] {
                            let fi = fi_u8 as usize;
                            let fst = &f_stats[fi];
                            let p = f_pos[fi];
                            if dist(p, ec) <= u32::from(fst.range) || !s1.can_move_piece(p) {
                                continue;
                            }
                            let ring = attack_ring(ec, fst.range);
                            if let Some(m) =
                                cells(s1.move_reach_raw(p) & s1.empty_bb() & ring).next()
                            {
                                let mv = MinionsMove::Move { from: p, to: m };
                                if Minions::is_legal(s1, &mv) {
                                    s1.apply_in_place(&mv);
                                    scratch.acts.push(mv);
                                    f_pos[fi] = m;
                                    progress = true;
                                    break;
                                }
                            }
                        }
                        for &fi_u8 in &atk_friend_idxs[..n_atk_friends] {
                            if s1.piece_at(ec).is_none_or(|(sd, _)| sd == base.side) {
                                break;
                            }
                            let fi = fi_u8 as usize;
                            let fst = &f_stats[fi];
                            if want_uns && !matches!(fst.attack, Attack::Unsummon(_)) {
                                continue;
                            }
                            let p = f_pos[fi];
                            if dist(p, ec) > u32::from(fst.range) {
                                continue;
                            }
                            if !s1.can_attack_with_stats(p, fst) || !s1.taunt_allows(p, ec) {
                                continue;
                            }
                            let mv = MinionsMove::Attack { from: p, to: ec };
                            if Minions::is_legal(s1, &mv) {
                                s1.apply_in_place(&mv);
                                scratch.acts.push(mv);
                                progress = true;
                            }
                        }
                        if (want_uns && has_b1_uns_cards) || (!want_uns && has_b1_kill_cards) {
                            let b1_fin = if want_uns {
                                [
                                    (
                                        SpellId::Unsummon,
                                        MinionsMove::CastSpell {
                                            spell: SpellId::Unsummon,
                                            target: ec,
                                        },
                                    ),
                                    (
                                        SpellId::WildCard,
                                        MinionsMove::CastSpell2 {
                                            spell: SpellId::WildCard,
                                            target: ec,
                                            target2: WILD_CARD_MODE_UNSUMMON,
                                        },
                                    ),
                                    (
                                        SpellId::Fester,
                                        MinionsMove::CastSpell {
                                            spell: SpellId::Fester,
                                            target: ec,
                                        },
                                    ),
                                    (
                                        SpellId::Trap,
                                        MinionsMove::CastSpell {
                                            spell: SpellId::Trap,
                                            target: ec,
                                        },
                                    ),
                                ]
                            } else {
                                [
                                    (
                                        SpellId::Fester,
                                        MinionsMove::CastSpell {
                                            spell: SpellId::Fester,
                                            target: ec,
                                        },
                                    ),
                                    (
                                        SpellId::Dismember,
                                        MinionsMove::CastSpell {
                                            spell: SpellId::Dismember,
                                            target: ec,
                                        },
                                    ),
                                    (
                                        SpellId::WildCard,
                                        MinionsMove::CastSpell2 {
                                            spell: SpellId::WildCard,
                                            target: ec,
                                            target2: WILD_CARD_MODE_DAMAGE,
                                        },
                                    ),
                                    (
                                        SpellId::Trap,
                                        MinionsMove::CastSpell {
                                            spell: SpellId::Trap,
                                            target: ec,
                                        },
                                    ),
                                ]
                            };
                            for _ in 0..3 {
                                if s1.piece_at(ec).is_none_or(|(sd, _)| sd == base.side) {
                                    break;
                                }
                                let mut any = false;
                                for (sp_id, mv) in b1_fin {
                                    if s1_has_spell(s1, side, sp_id) && Minions::is_legal(s1, &mv) {
                                        s1.apply_in_place(&mv);
                                        scratch.acts.push(mv);
                                        progress = true;
                                        any = true;
                                        break;
                                    }
                                }
                                if !any {
                                    break;
                                }
                            }
                        }
                        if s1.piece_at(ec).is_some_and(|(sd, _)| sd != base.side) {
                            any_pending_target = true;
                        }
                    }
                    let board_reset = (!base.post_reset_same_turn && s1.post_reset_same_turn)
                        || s1.scores != base.scores;
                    if !progress
                        || s1.winner != 0
                        || board_reset
                        || (!any_pending_move && !any_pending_target)
                    {
                        break;
                    }
                }
                for &fi_u8 in &exile_idxs[..n_exiles] {
                    let fi = fi_u8 as usize;
                    let mv = MinionsMove::Exile { at: f_pos[fi] };
                    if Minions::is_legal(s1, &mv) {
                        apply_clearing_exile_in_place(s1, f_pos[fi], Some(&mut scratch.acts));
                        if s1.piece_at(f_pos[fi]).is_none_or(|(sd, _)| sd != base.side) {
                            f_exiled |= bit(fi_u8);
                        }
                    }
                }
                if !s1_passes_verify_precheck(root, q, s1, &f_pos[..nf], f_exiled, &e_cur[..ne]) {
                    continue;
                }
                let e_survived = s1.piece_at(h_prime).is_some_and(|(sd, _)| sd != base.side);
                let rec_disps: &[EnemyDisp] = if e_survived {
                    &disp_steps[..n_disp]
                } else {
                    &[]
                };
                if let Some(plan) = try_verify_plan(&scratch.acts, rec_disps) {
                    return Some(plan);
                }
            }
            if is_clean_non_target {
                if d12 == 1 && all_mw_disp_d1 {
                    tried_clean_d1 = true;
                } else if d12 == 2 && all_mw_disp_d2_direct {
                    tried_clean_d2 = true;
                }
            }
        }
    }
    None
}

/// (2026-11-15, user: "no disproof = possible") Every rejection of [`decide`] and none of its construction: `Some`
/// is a proof that no completion exists; `None` is the verdict "possible" without a witness.
pub fn disprove(root: &Root, q: &Query) -> Option<Reason> {
    if root.has_w5_enemy_triggers || root.has_combat_spells || root.has_disp_spells {
        if let Some(r) = disprove_universal_spells(root, q) {
            return Some(r);
        }
        if root.has_w5_enemy_triggers || root.has_combat_spells {
            return None;
        }
        // Pure Wave-6 (no W4 combat spells / W5 triggers): static disproof holds iff Tier-2 pruner rejects!
        let r = disprove_static(root, q)?;
        if disp_tier2_may_help(root, q) {
            return None;
        }
        return Some(r);
    }
    disprove_static(root, q)
}

fn disprove_static(root: &Root, q: &Query) -> Option<Reason> {
    // (2026-11-15) with the enemy necromancer staying (no win to consider), the occupancy fixpoint replaces the
    // layers: its removable set is a subset of theirs (the same removal rule with friends' hexes counted), so its
    // rejections cover Unremovable and MoverUnreachable, and the later stages may count only its enemies as gone
    if occ_on() && root.enemy_necro.is_none_or(|n| q.fate[n] == Fate::Stay) {
        let mut tbuf = [(0usize, Mode::Kill); NUM_CELLS];
        let mut nt = 0usize;
        for e in 0..root.enemies.len() {
            match q.fate[e] {
                Fate::Kill => {
                    tbuf[nt] = (e, Mode::Kill);
                    nt += 1;
                }
                Fate::Unsummon => {
                    tbuf[nt] = (e, Mode::Unsummon);
                    nt += 1;
                }
                _ => {}
            }
        }
        let targets = &tbuf[..nt];
        let has_open = q.fate.contains(&Fate::Open);
        let has_at = q.dest.iter().any(|d| matches!(d, DestCommit::At(_)));
        // Fast path: no enemy targets and no committed destinations (e.g. idle fate queries).
        if targets.is_empty() && !has_at {
            for (f, dst) in q.dest.iter().enumerate() {
                if *dst == DestCommit::Exiled && !has(root.non_necro_mask, f as u8) {
                    return Some(Reason::MoverUnreachable(f));
                }
            }
            return None;
        }
        let o = occ_view(root, q);
        if let Some(r) = occupancy_reject(root, q, targets, &o) {
            return Some(r);
        }
        let all_dead = o.dead;
        // Fast path: no enemy targets and all fates decided (`all_dead == 0`): skip `blocker_assignment` setup.
        if targets.is_empty() && !has_open {
            if blk_on() && !empty_targets_homes_ok(root, q, stay_bb(root, q)) {
                return Some(Reason::NoBlockerAssignment(Vec::new()));
            }
            return None;
        }
        // In Stage::Fates (`!has_at`), `blocker_assignment` discovers path blockers on the fly in `alts`,
        // so skip the expensive O(|blockers| * layers) `implied_targets` pre-pass unless `blk` hits budget.
        let implied;
        let all: &[(usize, Mode)] = if has_open && has_at {
            implied = implied_targets(root, q, targets, all_dead).0;
            &implied
        } else {
            debug_assert!(targets.windows(2).all(|w| w[0].0 < w[1].0));
            targets
        };
        if blk_on() {
            match blocker_assignment_in(root, q, all, all_dead, Some(&o), false, DISPROVE_BLK_BUDGET, 0, None) {
                Some(false) => return Some(Reason::NoBlockerAssignment(all.iter().map(|t| t.0).collect())),
                Some(true) => return None,
                None => {}
            }
        }
        if let Some(r) = deficiency(root, q, targets, all_dead, Some(&o)) {
            return Some(r);
        }
        return implied_reject(root, q, targets, all_dead, Some(&o));
    }
    disprove_layered(root, q)
}

/// [`disprove`] with the removal layers first (needed for necromancer wins).
fn disprove_layered(root: &Root, q: &Query) -> Option<Reason> {
    let stays = stay_bb(root, q);
    let (layer, all_dead) = layers(root, q);
    let necro = root.enemy_necro;
    let has_movers = q.dest.iter().enumerate().any(|(f, d)| d.at().is_some_and(|c| c != root.friends[f].cell));
    let win_layers_opt = (has_movers && necro.is_some_and(|n| matches!(q.fate[n], Fate::Open | Fate::Kill)))
        .then(|| layers_in(root, q, true));
    let (w_layer, w_dead): (&[u8], Bb) = match &win_layers_opt {
        Some((wl, wd)) => (wl.as_slice(), *wd),
        None => (&layer, all_dead),
    };
    if let Some(n) = necro {
        if q.fate[n] == Fate::Kill {
            if w_layer[n] == u8::MAX {
                return Some(Reason::Unremovable(n));
            }
            if let Some(r) = deficiency_in(root, q, &[(n, Mode::Kill)], w_dead, None, true) {
                return Some(r);
            }
            return win_disproved(root, q, n, w_dead).then(|| Reason::NoBlockerAssignment(vec![n]));
        }
    }
    let necro_open = necro.is_some_and(|n| matches!(q.fate[n], Fate::Open | Fate::Kill) && w_layer[n] != u8::MAX);
    if necro_open && !necro.is_some_and(|n| win_disproved(root, q, n, w_dead)) {
        return None;
    }
    let targets = targets_of(root, q);
    for &(e, _) in &targets {
        if layer[e] == u8::MAX {
            return Some(Reason::Unremovable(e));
        }
    }
    for (f, dst) in q.dest.iter().enumerate() {
        if *dst == DestCommit::Exiled && !has(root.non_necro_mask, f as u8) {
            return Some(Reason::MoverUnreachable(f));
        }
        let Some(c) = dst.at() else { continue };
        if c == root.friends[f].cell {
            continue;
        }
        let ok = root.dest_index(f, c).is_some_and(|di| !has(stays, c) && root.reach[f][di].blockers.iter().any(|&b| b & !all_dead == 0));
        if !ok {
            return Some(Reason::MoverUnreachable(f));
        }
    }
    let occ = occ_on().then(|| occ_view(root, q));
    if let Some(r) = occ.as_ref().and_then(|o| occupancy_reject(root, q, &targets, o)) {
        return Some(r);
    }
    let eff_dead = occ.as_ref().map_or(all_dead, |o| o.dead);
    // (2026-11-15) within its budget the blocker-aware assignment on the implied targets is stronger than the flow
    // bounds and the plain assignment on either target set, so those only run when it gives up
    // (2026-11-16) no copy with every fate decided (as in disprove); skip `implied_targets` when `!has_at` (Stage::Fates)
    let has_at = q.dest.iter().any(|d| matches!(d, DestCommit::At(_)));
    let implied;
    let all: &[(usize, Mode)] = if q.fate.contains(&Fate::Open) && has_at {
        implied = implied_targets(root, q, &targets, eff_dead).0;
        &implied
    } else {
        debug_assert!(targets.windows(2).all(|w| w[0].0 < w[1].0));
        &targets
    };
    if blk_on() {
        match blocker_assignment_in(root, q, all, eff_dead, occ.as_ref(), false, DISPROVE_BLK_BUDGET, 0, None) {
            Some(false) => return Some(Reason::NoBlockerAssignment(all.iter().map(|t| t.0).collect())),
            Some(true) => return None,
            None => {}
        }
    }
    if let Some(r) = deficiency(root, q, &targets, eff_dead, occ.as_ref()) {
        return Some(r);
    }
    implied_reject(root, q, &targets, eff_dead, occ.as_ref())
}

/// Replay-verify that a winning (`p.won`) action sequence is 100% legal under `Minions::is_legal`
/// until `s.winner == base.side + 1` or a 2-pt board reset occurs.
fn verify_won_plan(base: &MinionsState, actions: &[MinionsMove]) -> bool {
    let mut s = base.clone();
    let start_post_reset = base.post_reset_same_turn;
    let start_scores = base.scores;
    for &mv in actions {
        if !Minions::is_legal(&s, &mv) {
            return false;
        }
        s.apply_in_place(&mv);
        let board_reset =
            (!start_post_reset && s.post_reset_same_turn) || s.scores != start_scores;
        if s.winner == base.side + 1 || board_reset {
            return true;
        }
    }
    false
}

/// Accept, reject or leave undecided the node `q` (see the module docs).
pub fn decide(root: &Root, q: &Query) -> Verdict {
    decide_inner(root, q, true)
}

/// Same as [`decide`] but skips `disp_tier3_search` when `disp_tier2_may_help` is true (returning
/// `Undecided`), allowing callers that run `direct_spell_dp` next to defer `disp_tier3_search`
/// until the `Escalate`/`RefutedStaticZeroDisp` fallback via [`decide_disp_tier3_only`].
pub(crate) fn decide_without_disp_tier3(root: &Root, q: &Query) -> Verdict {
    decide_inner(root, q, false)
}

/// Run only the deferred `disp_tier3_search` fallback after `direct_spell_dp` returns
/// `Escalate` / `RefutedStaticZeroDisp`.
pub(crate) fn decide_disp_tier3_only(root: &Root, q: &Query) -> Option<Plan> {
    if root.has_disp_spells && disp_tier2_may_help(root, q) {
        disp_tier3_search(root, q)
    } else {
        None
    }
}

/// Same as [`decide_disp_tier3_only`] when the caller has ALREADY verified `disp_tier2_may_help(root, q)`
/// (avoids re-running `disp_tier2_may_help`, and skips the 0-disp probe when `skip_zero_disp` is true).
pub(crate) fn decide_disp_tier3_after_tier2(
    root: &Root,
    q: &Query,
    skip_zero_disp: bool,
) -> Option<Plan> {
    if root.has_disp_spells {
        disp_tier3_search_inner(root, q, skip_zero_disp)
    } else {
        None
    }
}

fn decide_inner(root: &Root, q: &Query, allow_disp_t3: bool) -> Verdict {
    if root.has_w5_enemy_triggers || root.has_combat_spells || root.has_disp_spells {
        if let Some(r) = disprove_universal_spells(root, q) {
            return Verdict::Reject(r);
        }
        // 1. Try 0-spell static-`epos` fast path first (sound-by-replay via `Minions::is_legal`/`sat_verify`).
        if let Verdict::Accept(p) = decide_static(root, q) {
            if (p.won && verify_won_plan(&root.base, &p.actions))
                || (!p.won && sat_verify(&root.base, &p.spec, &p.actions).is_ok())
            {
                return Verdict::Accept(p);
            }
        }
        // 2. Wave-4 Tier-1 FPT lifter (`<= 1` CriticalHit per target, never rejects on miss).
        if root.has_combat_spells {
            if let Some(p) = fpt_spell_lift(root, q) {
                return Verdict::Accept(Box::new(p));
            }
        }
        // 3. Wave-6 Tier-2 O(1) pruner + Tier-3 existential displacement witness.
        if root.has_disp_spells {
            if disp_tier2_may_help(root, q) {
                if allow_disp_t3 {
                    if let Some(p) = disp_tier3_search(root, q) {
                        return Verdict::Accept(Box::new(p));
                    }
                }
                return Verdict::Undecided(Reason::NoPlan("disp_tier3_escalate"));
            }
            if !root.has_w5_enemy_triggers && !root.has_combat_spells {
                return match disprove_static(root, q) {
                    Some(r) => Verdict::Reject(r),
                    None => Verdict::Undecided(Reason::NoPlan("disp_static_undecided")),
                };
            }
        }
        return Verdict::Undecided(Reason::NoPlan("spell_w456_escalate"));
    }
    decide_static(root, q)
}

fn decide_static(root: &Root, q: &Query) -> Verdict {
    let stays = stay_bb(root, q);
    let (layer, all_dead) = layers(root, q);
    // removing the enemy necromancer wins: then nothing else committed has to happen
    let necro = root.enemy_necro;
    let has_movers = q.dest.iter().enumerate().any(|(f, d)| d.at().is_some_and(|c| c != root.friends[f].cell));
    let win_layers_opt = (has_movers && necro.is_some_and(|n| matches!(q.fate[n], Fate::Open | Fate::Kill)))
        .then(|| layers_in(root, q, true));
    let (w_layer, w_dead): (&[u8], Bb) = match &win_layers_opt {
        Some((wl, wd)) => (wl.as_slice(), *wd),
        None => (&layer, all_dead),
    };
    let necro_open = necro.is_some_and(|n| matches!(q.fate[n], Fate::Open | Fate::Kill) && w_layer[n] != u8::MAX);
    if let Some(n) = necro {
        if q.fate[n] == Fate::Kill {
            if w_layer[n] == u8::MAX {
                return Verdict::Reject(Reason::Unremovable(n));
            }
            if let Some(r) = deficiency_in(root, q, &[(n, Mode::Kill)], w_dead, None, true) {
                return Verdict::Reject(r);
            }
            return match construct(root, q, &[(n, Mode::Kill)], w_layer, w_dead, true) {
                Ok(p) => Verdict::Accept(Box::new(p)),
                Err(w) => {
                    if win_disproved(root, q, n, w_dead) {
                        return Verdict::Reject(Reason::NoBlockerAssignment(vec![n]));
                    }
                    Verdict::Undecided(Reason::NoPlan(w))
                }
            };
        }
    }
    let targets = targets_of(root, q);
    if !necro_open {
        for &(e, _) in &targets {
            if layer[e] == u8::MAX {
                return Verdict::Reject(Reason::Unremovable(e));
            }
        }
        for (f, dst) in q.dest.iter().enumerate() {
            if *dst == DestCommit::Exiled && !has(root.non_necro_mask, f as u8) {
                return Verdict::Reject(Reason::MoverUnreachable(f));
            }
            let Some(c) = dst.at() else { continue };
            if c == root.friends[f].cell {
                continue;
            }
            let ok = root
                .dest_index(f, c)
                .is_some_and(|di| !has(stays, c) && root.reach[f][di].blockers.iter().any(|&b| b & !all_dead == 0));
            if !ok {
                return Verdict::Reject(Reason::MoverUnreachable(f));
            }
        }
    }
    // accept first (most nodes are legal); the costlier rejections only when the construction fails
    match construct(root, q, &targets, &layer, all_dead, false) {
        Ok(p) => Verdict::Accept(Box::new(p)),
        Err(w) => {
            if let (true, Some(n)) = (necro_open, necro) {
                if let Ok(p) = construct(root, q, &[(n, Mode::Kill)], w_layer, w_dead, true) {
                    return Verdict::Accept(Box::new(p));
                }
            }
            // (2026-11-15) an open necromancer win that is disproved leaves the ordinary rejections
            if !necro_open || necro.is_some_and(|n| win_disproved(root, q, n, w_dead)) {
                let occ = occ_on().then(|| occ_view(root, q));
                if let Some(r) = occ.as_ref().and_then(|o| occupancy_reject(root, q, &targets, o)) {
                    return Verdict::Reject(r);
                }
                let eff_dead = occ.as_ref().map_or(all_dead, |o| o.dead);
                let has_at = q.dest.iter().any(|d| matches!(d, DestCommit::At(_)));
                let implied;
                let all: &[(usize, Mode)] = if q.fate.contains(&Fate::Open) && has_at {
                    implied = implied_targets(root, q, &targets, eff_dead).0;
                    &implied
                } else {
                    &targets
                };
                if blk_on() {
                    match blocker_assignment(root, q, all, eff_dead, occ.as_ref(), false) {
                        Some(false) => {
                            return Verdict::Reject(Reason::NoBlockerAssignment(all.iter().map(|t| t.0).collect()));
                        }
                        Some(true) => {
                            return Verdict::Undecided(Reason::NoPlan(w));
                        }
                        None => {}
                    }
                }
                if let Some(r) = deficiency(root, q, &targets, eff_dead, occ.as_ref()) {
                    return Verdict::Reject(r);
                }
                if let Some(r) = implied_reject(root, q, &targets, eff_dead, occ.as_ref()) {
                    return Verdict::Reject(r);
                }
            }
            Verdict::Undecided(Reason::NoPlan(w))
        }
    }
}

/// The decisions of `spec` on the enemies `fated` and the friends `moved` (canonical cells) as a [`Query`].
pub fn query_from(root: &Root, spec: &TurnSpec, fated: &[u8], moved: &[u8]) -> Query {
    let mut q = Query::open(root);
    query_fill(&mut q, root, spec, fated, moved);
    q
}

/// (2026-11-16) [`query_from`] into `q` (reset to open first; its vectors reused).
fn query_into(q: &mut Query, root: &Root, spec: &TurnSpec, fated: &[u8], moved: &[u8]) {
    q.fate.clear();
    q.fate.resize(root.enemies.len(), Fate::Open);
    q.dest.clear();
    q.dest.resize(root.friends.len(), DestCommit::Open);
    query_fill(q, root, spec, fated, moved);
}

#[inline]
fn move_commit(c: u8, k: u8) -> DestCommit {
    if k == MOVE_EXILE {
        DestCommit::Exiled
    } else if k == NO_MOVE {
        DestCommit::At(c)
    } else {
        DestCommit::At(move_dest_opt(c as usize, k).map_or(NO_CELL, |d| d as u8))
    }
}

fn query_fill(q: &mut Query, root: &Root, spec: &TurnSpec, fated: &[u8], moved: &[u8]) {
    for &c in fated {
        let e = root.enemy_at[c as usize] as usize;
        q.fate[e] = match spec.targets[c as usize] {
            TARGET_KILL => Fate::Kill,
            TARGET_UNSUMMON => Fate::Unsummon,
            _ => Fate::Stay,
        };
    }
    for &c in moved {
        let f = root.friend_at[c as usize] as usize;
        let k = spec.moves[c as usize];
        q.dest[f] = move_commit(c, k);
    }
}

fn legal_trace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env::var("LEGAL_TRACE").is_ok())
}

#[cfg(test)]
thread_local! {
    static LEGAL_ON_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_legal_test_override(v: Option<bool>) -> Option<bool> {
    LEGAL_ON_OVERRIDE.with(|c| c.replace(v))
}

/// `STEPS_LEGAL`: 0 off; 1 the lattice consults [`check`] where it resolves a pending witness and where a complete
/// declaration's path is missing from the exact cache (in place of the exact search); 2 also on every option the
/// witness swap does not certify (eager: slower under lazy witnesses, which leave those options pending).
fn level() -> u8 {
    static L: OnceLock<u8> = OnceLock::new();
    *L.get_or_init(|| env::var("STEPS_LEGAL").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

pub fn on() -> bool {
    #[cfg(test)]
    if let Some(v) = LEGAL_ON_OVERRIDE.with(Cell::get) {
        return v;
    }
    level() >= 1
}

pub fn eager() -> bool {
    level() >= 2
}

/// [`check`]'s verdicts: accepted, rejected, undecided, accepted by a necromancer kill (passed on as undecided).
pub static LEGAL_STATS: [std::sync::atomic::AtomicU64; crate::tally::LEGAL_N] = [const { std::sync::atomic::AtomicU64::new(0) }; crate::tally::LEGAL_N];

const ROOT_SETS: usize = 32;
const ROOT_WAYS: usize = 4;

struct RootCache {
    last_set: u8,
    sets: Box<[[Option<(u128, Rc<Root>)>; ROOT_WAYS]; ROOT_SETS]>,
}

impl RootCache {
    fn new() -> Self {
        Self {
            last_set: 0,
            sets: Box::new([const { [const { None }; ROOT_WAYS] }; ROOT_SETS]),
        }
    }

    fn get_or_insert(&mut self, base: &MinionsState) -> Rc<Root> {
        // Fast path: check most recently used slot without hashing `base.key()`.
        if let Some((_, root)) = &self.sets[self.last_set as usize][0] {
            if root.base == *base {
                return Rc::clone(root);
            }
        }
        let key = base.key();
        let set_idx = ((key as usize) ^ ((key >> 64) as usize)) & (ROOT_SETS - 1);
        let ways = &mut self.sets[set_idx];
        for w in 0..ROOT_WAYS {
            let Some((k, root)) = &ways[w] else {
                break;
            };
            if *k == key && root.base == *base {
                if w > 0 {
                    ways[..=w].rotate_right(1);
                }
                self.last_set = set_idx as u8;
                return Rc::clone(&ways[0].as_ref().expect("hit").1);
            }
        }
        let root = Rc::new(Root::new(base));
        ways.rotate_right(1);
        ways[0] = Some((key, Rc::clone(&root)));
        self.last_set = set_idx as u8;
        root
    }

    #[cfg(test)]
    fn count(&self) -> usize {
        self.sets
            .iter()
            .flat_map(|ways| ways.iter())
            .filter(|slot| slot.is_some())
            .count()
    }
}

#[cfg(test)]
static BOARD_ROOT_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static BOARD_ROOT_CACHE_MISSES: AtomicU64 = AtomicU64::new(0);

/// Exact board-only key for `BoardRootCache` (strictly zero hidden-hand/deck/mana fields).
/// Verified in-place via `.matches(base)` with zero heap allocations on cache hit, and zero
/// heap allocations on cache miss whenever `!sp.has_any_dur`.
struct BoardSpellExactKey {
    terrains: [u8; NUM_TERRAINS],
    blockades: [Bb; 2],
    has_any_dur: bool,
    force_backed: Bb,
    turn_spawn_grant: Bb,
    dmg_hi: [u16; NUM_CELLS],
    occ_durs: Vec<(u8, UnitDur)>,
}

struct BoardRootExactKey {
    cells: [u8; NUM_CELLS],
    pstate: [u8; NUM_CELLS],
    side: u8,
    water: Bb,
    necros: [NecroSpec; 2],
    roster_hash64: u64,
    spells_enabled: bool,
    spells: Option<BoardSpellExactKey>,
}

impl BoardRootExactKey {
    fn from_state(base: &MinionsState) -> Self {
        let spells = if base.spells_enabled {
            base.spells.as_deref().map(|sp| {
                let mut occ_durs = Vec::new();
                if sp.has_any_dur {
                    for c in cells(base.side_bb(0) | base.side_bb(1)) {
                        let dur = sp.unit_durs[c as usize];
                        if !dur.is_empty() {
                            occ_durs.push((c, dur));
                        }
                    }
                }
                BoardSpellExactKey {
                    terrains: sp.terrains,
                    blockades: sp.blockades,
                    has_any_dur: sp.has_any_dur,
                    force_backed: sp.force_backed,
                    turn_spawn_grant: sp.turn_spawn_grant,
                    dmg_hi: sp.dmg_hi,
                    occ_durs,
                }
            })
        } else {
            None
        };
        Self {
            cells: base.cells,
            pstate: base.pstate,
            side: base.side,
            water: base.water,
            necros: base.necros,
            roster_hash64: base.roster.hash64,
            spells_enabled: base.spells_enabled,
            spells,
        }
    }

    #[inline]
    fn matches(&self, base: &MinionsState) -> bool {
        if self.side != base.side
            || self.spells_enabled != base.spells_enabled
            || self.roster_hash64 != base.roster.hash64
            || self.water != base.water
            || self.necros != base.necros
            || self.cells != base.cells
            || self.pstate != base.pstate
        {
            return false;
        }
        if !self.spells_enabled {
            return true;
        }
        match (&self.spells, base.spells.as_deref()) {
            (None, None) => true,
            (Some(sk), Some(sp)) => {
                if sk.terrains != sp.terrains
                    || sk.blockades != sp.blockades
                    || sk.has_any_dur != sp.has_any_dur
                    || sk.force_backed != sp.force_backed
                    || sk.turn_spawn_grant != sp.turn_spawn_grant
                    || sk.dmg_hi != sp.dmg_hi
                {
                    return false;
                }
                if sk.has_any_dur {
                    let mut idx = 0usize;
                    for c in cells(base.side_bb(0) | base.side_bb(1)) {
                        let dur = sp.unit_durs[c as usize];
                        if !dur.is_empty() {
                            if idx >= sk.occ_durs.len() || sk.occ_durs[idx] != (c, dur) {
                                return false;
                            }
                            idx += 1;
                        }
                    }
                    if idx != sk.occ_durs.len() {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }
}

struct BoardRootCache {
    sets: Box<[[Option<(u128, BoardRootExactKey, Arc<BoardRoot>)>; ROOT_WAYS]; ROOT_SETS]>,
}

impl BoardRootCache {
    fn new() -> Self {
        Self {
            sets: Box::new([const { [const { None }; ROOT_WAYS] }; ROOT_SETS]),
        }
    }

    fn get_or_insert(&mut self, base: &MinionsState) -> Arc<BoardRoot> {
        let key = combat_board_hash(base);
        let set_idx = ((key as usize) ^ ((key >> 64) as usize)) & (ROOT_SETS - 1);
        let ways = &mut self.sets[set_idx];
        for w in 0..ROOT_WAYS {
            let Some((k, exact, _)) = &ways[w] else {
                break;
            };
            if *k == key && exact.matches(base) {
                #[cfg(test)]
                BOARD_ROOT_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
                if w > 0 {
                    ways[..=w].rotate_right(1);
                }
                return Arc::clone(&ways[0].as_ref().expect("hit").2);
            }
        }
        #[cfg(test)]
        BOARD_ROOT_CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
        let board = Arc::new(BoardRoot::new(base));
        let exact = BoardRootExactKey::from_state(base);
        ways.rotate_right(1);
        ways[0] = Some((key, exact, Arc::clone(&board)));
        board
    }
}

thread_local! {
    static ROOT_CACHE: RefCell<Option<RootCache>> = const { RefCell::new(None) };
    static BOARD_ROOT_CACHE: RefCell<Option<BoardRootCache>> = const { RefCell::new(None) };
}

fn board_root_of(base: &MinionsState) -> Arc<BoardRoot> {
    BOARD_ROOT_CACHE.with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            return slot.get_or_insert_with(BoardRootCache::new).get_or_insert(base);
        }
        Arc::new(BoardRoot::new(base))
    })
}

#[cfg(test)]
fn clear_board_root_cache() {
    BOARD_ROOT_CACHE.with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            *slot = None;
        }
    });
}

#[cfg(test)]
fn board_root_cache_stats() -> (u64, u64) {
    (
        BOARD_ROOT_CACHE_HITS.load(Ordering::Relaxed),
        BOARD_ROOT_CACHE_MISSES.load(Ordering::Relaxed),
    )
}

/// The turn start's [`Root`], kept per thread in a 256-slot 4-way set-associative LRU cache
/// (64 sets x 4 ways) with an O(1) last-used fast path.
fn root_of(base: &MinionsState) -> Rc<Root> {
    ROOT_CACHE.with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            return slot.get_or_insert_with(RootCache::new).get_or_insert(base);
        }
        Rc::new(Root::new(base))
    })
}

/// The lattice's entry: the decisions of `spec` on `fated` enemies and `moved` friends at the canonical turn start
/// `base`. `Some(Ok((witness, actions)))`: a complete fates+moves declaration extending them and its attack-phase
/// actions; `Some(Err(reason))`: no completion exists; `None`: undecided. The turn start's [`Root`] is kept per
/// thread.
pub fn check(
    base: &MinionsState,
    spec: &TurnSpec,
    fated: &[u8],
    moved: &[u8],
) -> Option<Result<(TurnSpec, Vec<MinionsMove>), Reason>> {
    check_with_end(base, spec, fated, moved)
        .map(|res| res.map(|(w, actions, _)| (w, actions)))
}

/// True iff `base` carries mid-turn spell state (`repeat_spell`, `force_backed`, `crit_stacks`, or
/// pre-existing enemy `ImpendingDoom`) not encoded by `legal::Root` / `decide`.
#[inline]
fn has_unencoded_midturn_state(base: &MinionsState) -> bool {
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

/// Release-mode soundness guard for [`check_with_end`] and [`construct_only`] on
/// boards with active terrains/blockades or unencoded mid-turn spell state: replays every action
/// in `p.actions` on the real `base` with `Minions::is_legal` and verifies either win/board-reset
/// (`p.won`) or `EndPhase` legality + `sat_verify(base, &p.spec, &p.actions)`.
fn verify_plan_for_release(base: &MinionsState, p: &Plan) -> bool {
    let mut s = base.clone();
    for mv in &p.actions {
        if !Minions::is_legal(&s, mv) {
            return false;
        }
        s.apply_in_place(mv);
    }
    if p.won {
        let board_reset = (!base.post_reset_same_turn && s.post_reset_same_turn)
            || s.scores != base.scores;
        s.winner == base.side + 1 || board_reset
    } else {
        Minions::is_legal(&s, &MinionsMove::EndPhase)
            && sat_verify(base, &p.spec, &p.actions).is_ok()
    }
}

/// [`check`] also returning the pre-`EndPhase` end state (`Some(p.end)` when `!p.won`) so
/// callers can store `ictx` directly without re-running [`decide`] inside [`ctx_of`].
pub(crate) fn check_with_end(
    base: &MinionsState,
    spec: &TurnSpec,
    fated: &[u8],
    moved: &[u8],
) -> Option<Result<(TurnSpec, Vec<MinionsMove>, Option<MinionsState>), Reason>> {
    check_with_end_inner(base, spec, fated, moved, true)
}

/// [`check`] deferring `disp_tier3_search` so `terrain_solve` can run `direct_spell_dp` first
/// and fall back to [`check_disp_t3_only`] on `RefutedStaticZeroDisp`/`Unresolved`.
pub(crate) fn check_no_disp_t3(
    base: &MinionsState,
    spec: &TurnSpec,
    fated: &[u8],
    moved: &[u8],
) -> Option<Result<(TurnSpec, Vec<MinionsMove>), Reason>> {
    check_with_end_inner(base, spec, fated, moved, false)
        .map(|res| res.map(|(w, actions, _)| (w, actions)))
}

/// Deferred `disp_tier3_search` fallback companion to [`check_no_disp_t3`].
pub(crate) fn check_disp_t3_only(
    base: &MinionsState,
    spec: &TurnSpec,
    fated: &[u8],
    moved: &[u8],
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    let root = root_of(base);
    let q = query_from(&root, spec, fated, moved);
    let midturn_unencoded = base.spells_enabled && has_unencoded_midturn_state(base);
    let need_release_verify =
        base.spells_enabled && (base.has_any_terrain_or_blockade() || midturn_unencoded);
    let p = decide_disp_tier3_only(&root, &q)?;
    if need_release_verify && !verify_plan_for_release(base, &p) {
        return None;
    }
    let mut w = p.spec;
    w.spawns = spec.spawns;
    let mut actions = p.actions;
    if !p.won {
        actions.push(MinionsMove::EndPhase);
    }
    Some((w, actions))
}

fn check_with_end_inner(
    base: &MinionsState,
    spec: &TurnSpec,
    fated: &[u8],
    moved: &[u8],
    allow_disp_t3: bool,
) -> Option<Result<(TurnSpec, Vec<MinionsMove>, Option<MinionsState>), Reason>> {
    let root = root_of(base);
    let q = query_from(&root, spec, fated, moved);
    let midturn_unencoded = base.spells_enabled && has_unencoded_midturn_state(base);
    let need_release_verify =
        base.spells_enabled && (base.has_any_terrain_or_blockade() || midturn_unencoded);
    match decide_inner(&root, &q, allow_disp_t3) {
        Verdict::Accept(p) => {
            if need_release_verify && !verify_plan_for_release(base, &p) {
                add(LEGAL + 2, 1);
                return None;
            }
            let mut w = p.spec;
            w.spawns = spec.spawns;
            let mut actions = p.actions;
            let end_opt = if p.won {
                add(LEGAL + 3, 1);
                None
            } else {
                add(LEGAL + 0, 1);
                let is_zero_spell = !base.spells_enabled
                    || actions.iter().all(|m| {
                        !matches!(
                            m,
                            MinionsMove::CastSpell { .. }
                                | MinionsMove::CastSpell2 { .. }
                                | MinionsMove::CastSpell3 { .. }
                        )
                    });
                // `need_release_verify` already verified `sat_verify(base, &p.spec, &actions)`.
                let end_ok = is_zero_spell;
                // the attack-phase path as the exact cache holds them: closed by the `EndPhase` into the spawn phase
                actions.push(MinionsMove::EndPhase);
                end_ok.then_some(p.end)
            };
            debug_assert!({
                let mut s = base.clone();
                actions.iter().all(|mv| {
                    let ok = Minions::is_legal(&s, mv);
                    s.apply_in_place(mv);
                    ok
                })
            });
            Some(Ok((w, actions, end_opt)))
        }
        Verdict::Reject(r) => {
            if midturn_unencoded {
                add(LEGAL + 2, 1);
                None
            } else {
                add(LEGAL + 1, 1);
                Some(Err(r))
            }
        }
        Verdict::Undecided(_) => {
            add(LEGAL + 2, 1);
            None
        }
    }
}

/// Lightweight construction-only entry for complete-declaration verification (e.g. `plan::verify` when
/// DP returned `Impossible` on a combat-exile spec): skips `occ_view`, `deficiency`, `blocker_assignment`,
/// and `implied_reject` completely and uses [`VERIFY_CONSTRUCT_BUDGET`].
pub(crate) fn construct_only(
    base: &MinionsState,
    spec: &TurnSpec,
    fated: &[u8],
    moved: &[u8],
) -> Option<(TurnSpec, Vec<MinionsMove>)> {
    let root = root_of(base);
    let q = query_from(&root, spec, fated, moved);
    let need_release_verify = base.spells_enabled
        && (base.has_any_terrain_or_blockade() || has_unencoded_midturn_state(base));
    let stays = stay_bb(&root, &q);
    let (layer, all_dead) = layers(&root, &q);
    let necro = root.enemy_necro;
    let has_movers = q.dest.iter().enumerate().any(|(f, d)| d.at().is_some_and(|c| c != root.friends[f].cell));
    let win_layers_opt = (has_movers && necro.is_some_and(|n| matches!(q.fate[n], Fate::Open | Fate::Kill)))
        .then(|| layers_in(&root, &q, true));
    let (w_layer, w_dead): (&[u8], Bb) = match &win_layers_opt {
        Some((wl, wd)) => (wl.as_slice(), *wd),
        None => (&layer, all_dead),
    };
    let finish_plan = |p: Plan| -> Option<(TurnSpec, Vec<MinionsMove>)> {
        if need_release_verify && !verify_plan_for_release(base, &p) {
            return None;
        }
        let mut w = p.spec;
        w.spawns = spec.spawns;
        let mut actions = p.actions;
        if !p.won {
            actions.push(MinionsMove::EndPhase);
        }
        Some((w, actions))
    };
    if let Some(n) = necro {
        if q.fate[n] == Fate::Kill {
            if w_layer[n] == u8::MAX {
                return None;
            }
            return construct_budgeted(&root, &q, &[(n, Mode::Kill)], w_layer, w_dead, true, VERIFY_CONSTRUCT_BUDGET)
                .ok()
                .and_then(finish_plan);
        }
    }
    let targets = targets_of(&root, &q);
    let necro_open = necro.is_some_and(|n| matches!(q.fate[n], Fate::Open | Fate::Kill) && w_layer[n] != u8::MAX);
    if !necro_open {
        if targets.iter().any(|&(e, _)| layer[e] == u8::MAX) {
            return None;
        }
        for (f, dst) in q.dest.iter().enumerate() {
            if *dst == DestCommit::Exiled
                && root.base.stats_for(root.base.side, root.friends[f].unit).necromancer
            {
                return None;
            }
            let Some(c) = dst.at() else { continue };
            if c == root.friends[f].cell {
                continue;
            }
            let ok = root
                .dest_index(f, c)
                .is_some_and(|di| !has(stays, c) && root.reach[f][di].blockers.iter().any(|&b| b & !all_dead == 0));
            if !ok {
                return None;
            }
        }
    }
    if let Ok(p) = construct_budgeted(&root, &q, &targets, &layer, all_dead, false, VERIFY_CONSTRUCT_BUDGET) {
        if let Some(res) = finish_plan(p) {
            return Some(res);
        }
    }
    if let (true, Some(n)) = (necro_open, necro) {
        if let Ok(p) = construct_budgeted(&root, &q, &[(n, Mode::Kill)], w_layer, w_dead, true, VERIFY_CONSTRUCT_BUDGET) {
            if let Some(res) = finish_plan(p) {
                return Some(res);
            }
        }
    }
    None
}

/// Summary of a successful `blocker_assignment` where `f_c` attacked some target `e_c`:
/// certifies alternative attack hexes `d` of `f_c` on `e_c` in O(1).
#[derive(Clone, Copy, Debug)]
struct AtkCert {
    other_used_h: Bb,
    other_ex_h: Bb,
    homes_h: Bb,
    used_f: u128,
    fc_ec_ring: Bb,
}

impl AtkCert {
    fn from_chosen(
        root: &Root,
        q_fate: &[Fate],
        cert: BlkCert,
        chosen: &[(u8, u8, u8, bool)],
        f_c: usize,
    ) -> Option<Self> {
        if occ_before_on() {
            return None;
        }
        let mut fc_targets: Vec<usize> = Vec::new();
        let mut other_used_h: Bb = 0;
        let mut other_ex_h: Bb = 0;
        for &(f, h, e, is_ex) in chosen {
            if f as usize == f_c {
                if !fc_targets.contains(&(e as usize)) {
                    fc_targets.push(e as usize);
                }
            } else if is_ex {
                other_ex_h |= bit(h);
            } else {
                other_used_h |= bit(h);
            }
        }
        if fc_targets.is_empty() {
            return None;
        }
        let mut fc_ec_ring: Bb = !0;
        for e_c in fc_targets {
            let m_c = match q_fate[e_c] {
                Fate::Kill => Mode::Kill,
                Fate::Unsummon => Mode::Unsummon,
                _ => return None,
            };
            let mut ring_e: Bb = 0;
            for &sl in &root.eslots[e_c] {
                if sl.f as usize == f_c {
                    let ok = match m_c {
                        Mode::Kill => sl.kd() > 0,
                        Mode::Unsummon => sl.un(),
                        Mode::Either => sl.kd() > 0 || sl.un(),
                    };
                    if ok {
                        ring_e |= bit(sl.h);
                    }
                }
            }
            fc_ec_ring &= ring_e;
            if fc_ec_ring == 0 {
                return None;
            }
        }
        Some(Self {
            other_used_h,
            other_ex_h,
            homes_h: cert.homes_h,
            used_f: cert.used_f,
            fc_ec_ring,
        })
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn accepts(
        &self,
        root: &Root,
        q_dest: &[DestCommit],
        stays: Bb,
        committed_base: Bb,
        f_c: usize,
        c: u8,
        d: u8,
    ) -> bool {
        if (d as usize) >= NUM_CELLS || !has(self.fc_ec_ring, d) {
            return false;
        }
        let other_occ = self.other_used_h | self.other_ex_h | self.homes_h | committed_base;
        if d == c {
            return !has(other_occ, c);
        }
        if has(other_occ | stays, d) || !has(root.free_bb[f_c], d) {
            return false;
        }
        let g = root.friend_at[d as usize];
        g == u8::MAX
            || g as usize == f_c
            || (matches!(q_dest[g as usize], DestCommit::Open | DestCommit::Exiled)
                && !has(self.used_f, g))
    }
}

/// Bitboard of hexes from which `f_c` can contribute to at least one committed target in `targets`
/// (exact under `fast_occ`, filtering each target by its committed `Mode`).
fn compute_fc_atk_hexes(root: &Root, targets: &[(usize, Mode)], f_c: usize) -> Bb {
    let mut bb: Bb = 0;
    for &(e, m) in targets {
        for &sl in &root.eslots[e] {
            if sl.f as usize == f_c {
                let ok = match m {
                    Mode::Kill => sl.kd() > 0,
                    Mode::Unsummon => sl.un(),
                    Mode::Either => sl.kd() > 0 || sl.un(),
                };
                if ok {
                    bb |= bit(sl.h);
                }
            }
        }
    }
    bb
}

/// Check if `DestCommit::At(d)` for an unused friend `f_c ∉ cert.used_f` is certified in O(1) by `cert`.
/// Covers `d == c`, free destinations, and post-kill destinations (`move(f_c)` in-degree 0 in `ordered`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn blk_cert_accepts(
    root: &Root,
    q_dest: &[DestCommit],
    stays: Bb,
    committed_base: Bb,
    cert: BlkCert,
    f_c: usize,
    c: u8,
    d: u8,
) -> bool {
    if (d as usize) >= NUM_CELLS {
        return false;
    }
    let occ_h = cert.used_h | cert.ex_h | committed_base;
    if d == c {
        return !has(occ_h | cert.homes_h, c);
    }
    if has(occ_h | cert.homes_h | stays, d) {
        return false;
    }
    let g = root.friend_at[d as usize];
    let g_open = g == u8::MAX
        || g as usize == f_c
        || matches!(q_dest[g as usize], DestCommit::Open | DestCommit::Exiled);
    if !g_open {
        return false;
    }
    let orig_untouched = !has(occ_h, c);
    if has(root.free_bb[f_c], d) {
        return orig_untouched || g == u8::MAX || g as usize == f_c || !has(cert.used_f, g);
    }
    if !orig_untouched || cert.dead_bb == 0 || occ_before_on() {
        return false;
    }
    root.dest_index(f_c, d)
        .is_some_and(|di| root.reach[f_c][di].blockers.iter().any(|&b| b & !cert.dead_bb == 0))
}

/// Parent-level blocker certificate shared across all undecided friends at a `Stage::Moves` node.
#[derive(Clone, Debug)]
struct ParentCert {
    cert: BlkCert,
    chosen: Vec<(u8, u8, u8, bool)>,
}

/// Node-level amortized `disprove` context for `Stage::Moves` option enumeration (`prep_compute_inner` ->
/// `move_options_sparse`). Builds `Root`, `Query`, `targets`, `stays`, `committed_base`, and one lazily-computed
/// parent `cert_base` once per node and shares them across every undecided friend `c` via [`Self::for_cell`].
pub(crate) struct NodeMoveDisproveCtx {
    root: Rc<Root>,
    q: Query,
    fast_occ: bool,
    targets: Vec<(usize, Mode)>,
    stays: Bb,
    committed_base: Bb,
    parent_cert: Option<ParentCert>,
    parent_rejected: Option<Reason>,
    parent_tried: bool,
    empty_base_checked: bool,
    empty_base_rejected: bool,
}

impl NodeMoveDisproveCtx {
    pub(crate) fn new(
        base: &MinionsState,
        spec: &TurnSpec,
        fated: &[u8],
        decided_before: &[u8],
    ) -> Self {
        let root = root_of(base);
        let q = query_from(&root, spec, fated, decided_before);
        let fast_occ = occ_on()
            && !q.fate.contains(&Fate::Open)
            && root.enemy_necro.is_none_or(|n| q.fate[n] == Fate::Stay);
        let targets = if fast_occ { targets_of(&root, &q) } else { Vec::new() };
        let stays = if fast_occ { stay_bb(&root, &q) } else { 0 };
        let committed_base = if fast_occ { committed_all_bb(&q) } else { 0 };
        Self {
            root,
            q,
            fast_occ,
            targets,
            stays,
            committed_base,
            parent_cert: None,
            parent_rejected: None,
            parent_tried: false,
            empty_base_checked: false,
            empty_base_rejected: false,
        }
    }

    fn ensure_parent_cert(&mut self) {
        if self.parent_tried
            || !self.fast_occ
            || self.targets.is_empty()
            || self.root.has_w5_enemy_triggers
            || self.root.has_combat_spells
            || self.root.has_disp_spells
        {
            return;
        }
        self.parent_tried = true;
        let o = occ_view(&self.root, &self.q);
        if let Some(r) = occupancy_reject(&self.root, &self.q, &self.targets, &o) {
            self.parent_rejected = Some(r);
            return;
        }
        if blk_on() {
            let mut cert = BlkCert { used_f: 0, used_h: 0, ex_h: 0, homes_h: 0, dead_bb: 0 };
            let mut chosen = Vec::new();
            match blocker_assignment_cert(
                &self.root,
                &self.q,
                &self.targets,
                o.dead,
                Some(&o),
                false,
                DISPROVE_BLK_BUDGET,
                0,
                Some(&mut cert),
                Some(&mut chosen),
            ) {
                Some(true) => self.parent_cert = Some(ParentCert { cert, chosen }),
                Some(false) => {
                    self.parent_rejected = Some(Reason::NoBlockerAssignment(
                        self.targets.iter().map(|t| t.0).collect(),
                    ));
                }
                None => {}
            }
        }
    }

    /// Borrow a per-friend disprove cursor for undecided friend on cell `c`. Restores `q.dest[f_c]` on drop.
    pub(crate) fn for_cell(&mut self, c: u8) -> NodeMoveCellCtx<'_> {
        let f_c = self.root.friend_at[c as usize] as usize;
        let saved_dest = self.q.dest[f_c];
        NodeMoveCellCtx {
            node: self,
            f_c,
            c,
            saved_dest,
            fc_atk_hexes: None,
            cert: None,
            atk_cert: None,
            parent_loaded: false,
            must_attack: None,
            no_fc_tried: false,
        }
    }
}

/// Per-friend cursor borrowing [`NodeMoveDisproveCtx`] for one undecided friend `c`.
pub(crate) struct NodeMoveCellCtx<'a> {
    node: &'a mut NodeMoveDisproveCtx,
    f_c: usize,
    c: u8,
    saved_dest: DestCommit,
    fc_atk_hexes: Option<Bb>,
    cert: Option<BlkCert>,
    atk_cert: Option<AtkCert>,
    parent_loaded: bool,
    must_attack: Option<Reason>,
    no_fc_tried: bool,
}

impl Drop for NodeMoveCellCtx<'_> {
    fn drop(&mut self) {
        self.node.q.dest[self.f_c] = self.saved_dest;
    }
}

impl NodeMoveCellCtx<'_> {
    fn fc_atk_hexes(&mut self) -> Bb {
        if let Some(bb) = self.fc_atk_hexes {
            return bb;
        }
        let bb = compute_fc_atk_hexes(&self.node.root, &self.node.targets, self.f_c);
        self.fc_atk_hexes = Some(bb);
        bb
    }

    fn load_parent_cert(&mut self) {
        if self.parent_loaded {
            return;
        }
        self.parent_loaded = true;
        if self.saved_dest != DestCommit::Open {
            return;
        }
        self.node.q.dest[self.f_c] = DestCommit::Open;
        self.node.ensure_parent_cert();
        if let Some(ref p) = self.node.parent_cert {
            if !has(p.cert.used_f, self.f_c as u8) {
                self.cert = Some(p.cert);
            } else {
                self.atk_cert = AtkCert::from_chosen(
                    &self.node.root,
                    &self.node.q.fate,
                    p.cert,
                    &p.chosen,
                    self.f_c,
                );
            }
        }
    }

    fn probe_without_fc(&mut self, saved_commit: DestCommit) {
        self.no_fc_tried = true;
        self.node.q.dest[self.f_c] = DestCommit::Open;
        let o_no = occ_view_excl_atk(&self.node.root, &self.node.q, bit(self.f_c as u8));
        if let Some(r) = occupancy_reject(&self.node.root, &self.node.q, &self.node.targets, &o_no) {
            self.must_attack = Some(r);
        } else if blk_on() {
            let mut c2 = BlkCert { used_f: 0, used_h: 0, ex_h: 0, homes_h: 0, dead_bb: 0 };
            match blocker_assignment_in(
                &self.node.root,
                &self.node.q,
                &self.node.targets,
                o_no.dead,
                Some(&o_no),
                false,
                DISPROVE_BLK_BUDGET,
                bit(self.f_c as u8),
                Some(&mut c2),
            ) {
                Some(true) => self.cert = Some(c2),
                Some(false) => {
                    self.must_attack = Some(Reason::NoBlockerAssignment(
                        self.node.targets.iter().map(|t| t.0).collect(),
                    ));
                }
                None => {}
            }
        }
        self.node.q.dest[self.f_c] = saved_commit;
    }

    pub(crate) fn disprove_move(&mut self, k: u8, has_more_cands: bool) -> Option<Reason> {
        let r = self.disprove_move_inner(k, has_more_cands);
        add(DIS + 0, 1);
        add(DIS + 1, u64::from(r.is_some()));
        r
    }

    fn disprove_move_inner(&mut self, k: u8, has_more_cands: bool) -> Option<Reason> {
        let commit = move_commit(self.c, k);
        if self.node.root.has_w5_enemy_triggers
            || self.node.root.has_combat_spells
            || self.node.root.has_disp_spells
        {
            self.node.q.dest[self.f_c] = commit;
            return disprove(&self.node.root, &self.node.q);
        }
        if !self.node.fast_occ {
            self.node.q.dest[self.f_c] = commit;
            return disprove_layered(&self.node.root, &self.node.q);
        }
        if self.node.targets.is_empty() {
            if !self.node.empty_base_checked {
                self.node.empty_base_checked = true;
                self.node.q.dest[self.f_c] = DestCommit::Open;
                let o0 = occ_view(&self.node.root, &self.node.q);
                self.node.empty_base_rejected =
                    occupancy_reject(&self.node.root, &self.node.q, &[], &o0).is_some();
            }
            if self.node.empty_base_rejected {
                return Some(Reason::OccupiedMover(self.f_c));
            }
            match commit {
                DestCommit::Exiled => {
                    if self
                        .node
                        .root
                        .base
                        .stats_for(self.node.root.base.side, self.node.root.friends[self.f_c].unit)
                        .necromancer
                    {
                        return Some(Reason::MoverUnreachable(self.f_c));
                    }
                    let necro_ok = self.node.root.own_necro.is_none_or(|nf_idx| {
                        nf_idx == self.f_c
                            || self.node.q.dest[nf_idx] != DestCommit::Open
                            || (self.node.root.free_bb[nf_idx]
                                & !(self.node.stays | self.node.committed_base))
                                != 0
                    });
                    if necro_ok {
                        return None;
                    }
                }
                DestCommit::At(d) if (d as usize) < NUM_CELLS => {
                    let g = self.node.root.friend_at[d as usize];
                    if has(self.node.root.free_bb[self.f_c], d)
                        && !has(self.node.stays | self.node.committed_base, d)
                        && (g == u8::MAX
                            || g as usize == self.f_c
                            || matches!(
                                self.node.q.dest[g as usize],
                                DestCommit::Open | DestCommit::Exiled
                            ))
                    {
                        let necro_ok = self.node.root.own_necro.is_none_or(|nf_idx| {
                            nf_idx == self.f_c
                                || self.node.q.dest[nf_idx] != DestCommit::Open
                                || (self.node.root.free_bb[nf_idx]
                                    & !(self.node.stays | self.node.committed_base | bit(d)))
                                    != 0
                        });
                        if necro_ok {
                            return None;
                        }
                    }
                }
                _ => {}
            }
            self.node.q.dest[self.f_c] = commit;
            let o = occ_view(&self.node.root, &self.node.q);
            if let Some(r) = occupancy_reject(&self.node.root, &self.node.q, &[], &o) {
                return Some(r);
            }
            return if blk_on()
                && !empty_targets_homes_ok(&self.node.root, &self.node.q, self.node.stays)
            {
                Some(Reason::NoBlockerAssignment(Vec::new()))
            } else {
                None
            };
        }
        // Non-empty targets: ensure parent base certificate once per node.
        self.load_parent_cert();
        if let Some(ref r) = self.node.parent_rejected {
            return Some(r.clone());
        }
        // Check cached monotonicity rejection (`f_c` must attack some target).
        if self.must_attack.is_some() {
            if let DestCommit::At(d) = commit {
                let atk_bb = self.fc_atk_hexes();
                if (d as usize) >= NUM_CELLS || !has(atk_bb, d) {
                    return self.must_attack.clone();
                }
            }
        }
        // Check O(1) certificates (Exiled, BlkCert for unused `f_c`, AtkCert for attacking `f_c`).
        match commit {
            DestCommit::Exiled => {
                if self
                    .node
                    .root
                    .base
                    .stats_for(self.node.root.base.side, self.node.root.friends[self.f_c].unit)
                    .necromancer
                {
                    return Some(Reason::MoverUnreachable(self.f_c));
                }
                if self.cert.is_some() || self.atk_cert.is_some() {
                    return None;
                }
            }
            DestCommit::At(d) => {
                if let Some(cert) = self.cert {
                    if blk_cert_accepts(
                        &self.node.root,
                        &self.node.q.dest,
                        self.node.stays,
                        self.node.committed_base,
                        cert,
                        self.f_c,
                        self.c,
                        d,
                    ) {
                        return None;
                    }
                }
                if let Some(ac) = self.atk_cert {
                    if ac.accepts(
                        &self.node.root,
                        &self.node.q.dest,
                        self.node.stays,
                        self.node.committed_base,
                        self.f_c,
                        self.c,
                        d,
                    ) {
                        return None;
                    }
                }
            }
            DestCommit::Open => {}
        }
        self.node.q.dest[self.f_c] = commit;
        let o = occ_view(&self.node.root, &self.node.q);
        if let Some(r) = occupancy_reject(&self.node.root, &self.node.q, &self.node.targets, &o) {
            if has_more_cands && !self.no_fc_tried && self.cert.is_none() {
                self.probe_without_fc(commit);
            }
            return Some(r);
        }
        let all_dead = o.dead;
        if blk_on() {
            let mut cert_tmp = BlkCert { used_f: 0, used_h: 0, ex_h: 0, homes_h: 0, dead_bb: 0 };
            let want_cert = self.cert.is_none();
            let want_atk = self.atk_cert.is_none();
            let mut chosen_tmp = Vec::new();
            match blocker_assignment_cert(
                &self.node.root,
                &self.node.q,
                &self.node.targets,
                all_dead,
                Some(&o),
                false,
                DISPROVE_BLK_BUDGET,
                0,
                (want_cert || want_atk).then_some(&mut cert_tmp),
                want_atk.then_some(&mut chosen_tmp),
            ) {
                Some(false) => {
                    if has_more_cands && !self.no_fc_tried && self.cert.is_none() {
                        self.probe_without_fc(commit);
                    }
                    return Some(Reason::NoBlockerAssignment(
                        self.node.targets.iter().map(|t| t.0).collect(),
                    ));
                }
                Some(true) => {
                    if want_cert && !has(cert_tmp.used_f, self.f_c as u8) {
                        self.cert = Some(cert_tmp);
                    } else {
                        if want_atk && has(cert_tmp.used_f, self.f_c as u8) {
                            self.atk_cert = AtkCert::from_chosen(
                                &self.node.root,
                                &self.node.q.fate,
                                cert_tmp,
                                &chosen_tmp,
                                self.f_c,
                            );
                        }
                        if want_cert && has_more_cands && !self.no_fc_tried {
                            self.probe_without_fc(commit);
                        }
                    }
                    return None;
                }
                None => {}
            }
        }
        if let Some(r) = deficiency(&self.node.root, &self.node.q, &self.node.targets, all_dead, Some(&o)) {
            return Some(r);
        }
        implied_reject(&self.node.root, &self.node.q, &self.node.targets, all_dead, Some(&o))
    }
}

/// Per-unit amortized `disprove` context for `Stage::Moves` option enumeration (`move_options_sparse`).
/// Reuses `Root`, `Query`, `targets`, `stays`, and `committed_base` across all candidate offsets `k` of
/// one friend `c`, and caches:
/// - `cert`: an expanded `BlkCert` solution not using `f_c` (certifying `d == c`, free, and post-kill destinations in O(1)),
/// - `atk_cert`: an `AtkCert` solution using `f_c` on `e_c` (certifying alternative attack hexes of `f_c` on `e_c` in O(1)),
/// - `must_attack`: a monotonicity proof (same Lean-proved `occLfp_sound` / `infeasible_of_no_assign`)
///   that `f_c` must attack some target, rejecting non-attack destinations `d ∉ fc_atk_hexes` in O(1).
pub(crate) struct MoveDisproveCtx {
    root: Rc<Root>,
    q: Query,
    f_c: usize,
    c: u8,
    fast_occ: bool,
    targets: Vec<(usize, Mode)>,
    stays: Bb,
    committed_base: Bb,
    fc_atk_hexes: Bb,
    cert: Option<BlkCert>,
    atk_cert: Option<AtkCert>,
    must_attack: Option<Reason>,
    no_fc_tried: bool,
    empty_base_checked: bool,
    empty_base_rejected: bool,
}

impl MoveDisproveCtx {
    pub(crate) fn new(
        base: &MinionsState,
        spec: &TurnSpec,
        fated: &[u8],
        decided_before: &[u8],
        c: u8,
    ) -> Self {
        let root = root_of(base);
        let q = query_from(&root, spec, fated, decided_before);
        let f_c = root.friend_at[c as usize] as usize;
        let fast_occ = occ_on()
            && !q.fate.contains(&Fate::Open)
            && root.enemy_necro.is_none_or(|n| q.fate[n] == Fate::Stay);
        let targets = if fast_occ { targets_of(&root, &q) } else { Vec::new() };
        let stays = if fast_occ { stay_bb(&root, &q) } else { 0 };
        let committed_base = if fast_occ { committed_all_bb(&q) } else { 0 };
        let fc_atk_hexes = if fast_occ && !targets.is_empty() {
            compute_fc_atk_hexes(&root, &targets, f_c)
        } else {
            0
        };
        Self {
            root,
            q,
            f_c,
            c,
            fast_occ,
            targets,
            stays,
            committed_base,
            fc_atk_hexes,
            cert: None,
            atk_cert: None,
            must_attack: None,
            no_fc_tried: false,
            empty_base_checked: false,
            empty_base_rejected: false,
        }
    }

    fn probe_without_fc(&mut self, saved_commit: DestCommit) {
        self.no_fc_tried = true;
        self.q.dest[self.f_c] = DestCommit::Open;
        let o_no = occ_view_excl_atk(&self.root, &self.q, bit(self.f_c as u8));
        if let Some(r) = occupancy_reject(&self.root, &self.q, &self.targets, &o_no) {
            self.must_attack = Some(r);
        } else if blk_on() {
            let mut c2 = BlkCert { used_f: 0, used_h: 0, ex_h: 0, homes_h: 0, dead_bb: 0 };
            match blocker_assignment_in(
                &self.root,
                &self.q,
                &self.targets,
                o_no.dead,
                Some(&o_no),
                false,
                DISPROVE_BLK_BUDGET,
                bit(self.f_c as u8),
                Some(&mut c2),
            ) {
                Some(true) => self.cert = Some(c2),
                Some(false) => {
                    self.must_attack = Some(Reason::NoBlockerAssignment(
                        self.targets.iter().map(|t| t.0).collect(),
                    ));
                }
                None => {}
            }
        }
        self.q.dest[self.f_c] = saved_commit;
    }

    pub(crate) fn disprove_move(&mut self, k: u8, has_more_cands: bool) -> Option<Reason> {
        let r = self.disprove_move_inner(k, has_more_cands);
        add(DIS + 0, 1);
        add(DIS + 1, u64::from(r.is_some()));
        r
    }

    fn disprove_move_inner(&mut self, k: u8, has_more_cands: bool) -> Option<Reason> {
        let commit = move_commit(self.c, k);
        if self.root.has_w5_enemy_triggers
            || self.root.has_combat_spells
            || self.root.has_disp_spells
        {
            self.q.dest[self.f_c] = commit;
            return disprove(&self.root, &self.q);
        }
        if !self.fast_occ {
            self.q.dest[self.f_c] = commit;
            return disprove_layered(&self.root, &self.q);
        }
        if self.targets.is_empty() {
            if !self.empty_base_checked {
                self.empty_base_checked = true;
                self.q.dest[self.f_c] = DestCommit::Open;
                let o0 = occ_view(&self.root, &self.q);
                self.empty_base_rejected = occupancy_reject(&self.root, &self.q, &[], &o0).is_some();
            }
            if self.empty_base_rejected {
                return Some(Reason::OccupiedMover(self.f_c));
            }
            match commit {
                DestCommit::Exiled => {
                    if self
                        .root
                        .base
                        .stats_for(self.root.base.side, self.root.friends[self.f_c].unit)
                        .necromancer
                    {
                        return Some(Reason::MoverUnreachable(self.f_c));
                    }
                    let necro_ok = self.root.own_necro.is_none_or(|nf_idx| {
                        nf_idx == self.f_c
                            || self.q.dest[nf_idx] != DestCommit::Open
                            || (self.root.free_bb[nf_idx] & !(self.stays | self.committed_base)) != 0
                    });
                    if necro_ok {
                        return None;
                    }
                }
                DestCommit::At(d) if (d as usize) < NUM_CELLS => {
                    let g = self.root.friend_at[d as usize];
                    if has(self.root.free_bb[self.f_c], d)
                        && !has(self.stays | self.committed_base, d)
                        && (g == u8::MAX
                            || g as usize == self.f_c
                            || matches!(self.q.dest[g as usize], DestCommit::Open | DestCommit::Exiled))
                    {
                        let necro_ok = self.root.own_necro.is_none_or(|nf_idx| {
                            nf_idx == self.f_c
                                || self.q.dest[nf_idx] != DestCommit::Open
                                || (self.root.free_bb[nf_idx] & !(self.stays | self.committed_base | bit(d))) != 0
                        });
                        if necro_ok {
                            return None;
                        }
                    }
                }
                _ => {}
            }
            self.q.dest[self.f_c] = commit;
            let o = occ_view(&self.root, &self.q);
            if let Some(r) = occupancy_reject(&self.root, &self.q, &[], &o) {
                return Some(r);
            }
            return if blk_on() && !empty_targets_homes_ok(&self.root, &self.q, self.stays) {
                Some(Reason::NoBlockerAssignment(Vec::new()))
            } else {
                None
            };
        }
        // Non-empty targets: check cached monotonicity rejection (`f_c` must attack some target).
        if let Some(ref reason) = self.must_attack {
            if let DestCommit::At(d) = commit {
                if (d as usize) >= NUM_CELLS || !has(self.fc_atk_hexes, d) {
                    return Some(reason.clone());
                }
            }
        }
        // Non-empty targets: check cached certificates (Exiled, BlkCert for unused `f_c`, AtkCert for attacking `f_c`).
        match commit {
            DestCommit::Exiled => {
                if self
                    .root
                    .base
                    .stats_for(self.root.base.side, self.root.friends[self.f_c].unit)
                    .necromancer
                {
                    return Some(Reason::MoverUnreachable(self.f_c));
                }
                if self.cert.is_some() || self.atk_cert.is_some() {
                    return None;
                }
            }
            DestCommit::At(d) => {
                if let Some(cert) = self.cert {
                    if blk_cert_accepts(
                        &self.root,
                        &self.q.dest,
                        self.stays,
                        self.committed_base,
                        cert,
                        self.f_c,
                        self.c,
                        d,
                    ) {
                        return None;
                    }
                }
                if let Some(ac) = self.atk_cert {
                    if ac.accepts(
                        &self.root,
                        &self.q.dest,
                        self.stays,
                        self.committed_base,
                        self.f_c,
                        self.c,
                        d,
                    ) {
                        return None;
                    }
                }
            }
            DestCommit::Open => {}
        }
        self.q.dest[self.f_c] = commit;
        let o = occ_view(&self.root, &self.q);
        if let Some(r) = occupancy_reject(&self.root, &self.q, &self.targets, &o) {
            if has_more_cands && !self.no_fc_tried && self.cert.is_none() {
                self.probe_without_fc(commit);
            }
            return Some(r);
        }
        let all_dead = o.dead;
        if blk_on() {
            let mut cert_tmp = BlkCert { used_f: 0, used_h: 0, ex_h: 0, homes_h: 0, dead_bb: 0 };
            let want_cert = self.cert.is_none();
            let want_atk = self.atk_cert.is_none();
            let mut chosen_tmp = Vec::new();
            match blocker_assignment_cert(
                &self.root,
                &self.q,
                &self.targets,
                all_dead,
                Some(&o),
                false,
                DISPROVE_BLK_BUDGET,
                0,
                (want_cert || want_atk).then_some(&mut cert_tmp),
                want_atk.then_some(&mut chosen_tmp),
            ) {
                Some(false) => {
                    if has_more_cands && !self.no_fc_tried && self.cert.is_none() {
                        self.probe_without_fc(commit);
                    }
                    return Some(Reason::NoBlockerAssignment(self.targets.iter().map(|t| t.0).collect()));
                }
                Some(true) => {
                    if want_cert && !has(cert_tmp.used_f, self.f_c as u8) {
                        self.cert = Some(cert_tmp);
                    } else {
                        if want_atk && has(cert_tmp.used_f, self.f_c as u8) {
                            self.atk_cert = AtkCert::from_chosen(
                                &self.root,
                                &self.q.fate,
                                cert_tmp,
                                &chosen_tmp,
                                self.f_c,
                            );
                        }
                        if want_cert && has_more_cands && !self.no_fc_tried {
                            self.probe_without_fc(commit);
                        }
                    }
                    return None;
                }
                None => {}
            }
        }
        if let Some(r) = deficiency(&self.root, &self.q, &self.targets, all_dead, Some(&o)) {
            return Some(r);
        }
        implied_reject(&self.root, &self.q, &self.targets, all_dead, Some(&o))
    }
}

/// (2026-11-15, user: "disprove only when simple assignments fail") An option the incremental proof ([`move_try`])
/// cannot certify is offered witness-free unless [`disprove`] refutes it (no fast realizer replay, no relaxation);
/// its witness is found when the node is expanded. Exact in practice (bench: 8 of 1935 such options impossible vs
/// 90 of 861 under the relaxation) and -2.6% tier-2 instructions. `STEPS_DISPROVE=0`: the old ladder.
/// (2026-11-17) Unset, it follows [`crate::steps::dp_on`]: a witness-free option is completed only by the exact
/// realizer, so without STEPS_DP_REALIZE some offered options had no completion (random_step_paths_are_legal_turns).
pub fn dis_on() -> bool {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("STEPS_DISPROVE").ok().map(|v| v != "0")).unwrap_or_else(crate::steps::dp_on)
}

/// [`disprove_spec`] calls: (calls, rejected).
pub static DIS_STATS: [std::sync::atomic::AtomicU64; crate::tally::DIS_N] = [const { std::sync::atomic::AtomicU64::new(0) }; crate::tally::DIS_N];

/// [`disprove`] on the decisions of `spec` on `fated` enemies and `moved` friends at the canonical turn start `base`.
pub fn disprove_spec(base: &MinionsState, spec: &TurnSpec, fated: &[u8], moved: &[u8]) -> Option<Reason> {
    let root = root_of(base);
    // (2026-11-16) the query's vectors reused per thread (two allocations per call before)
    thread_local! {
        static Q: RefCell<Option<Query>> = const { RefCell::new(None) };
    }
    let mut q = Q.with(|x| x.borrow_mut().take()).unwrap_or_else(|| Query {
        fate: Vec::new(),
        dest: Vec::new(),
    });
    query_into(&mut q, &root, spec, fated, moved);
    let r = disprove(&root, &q);
    Q.with(|x| *x.borrow_mut() = Some(q));
    add(DIS + 0, 1);
    add(DIS + 1, u64::from(r.is_some()));
    r
}

/// The node of a [`StepState`] (fates and moves decided so far) as a [`Query`].
pub fn query_of(root: &Root, s: &StepState) -> Query {
    let mut q = Query::open(root);
    let (nf, nm) = match s.stage {
        Stage::Fates => (s.idx, 0),
        Stage::Moves => (s.enemies.len(), s.idx),
        Stage::Spawns
        | Stage::Terminal
        | Stage::EndDurations
        | Stage::CardSettlement
        | Stage::PostCombatBoard
        | Stage::CombatSpells => (s.enemies.len(), s.friends.len()),
        Stage::PickNecro => (0, 0),
    };
    for &c in &s.enemies[..nf] {
        let e = root.enemy_at[c as usize] as usize;
        q.fate[e] = match s.spec.targets[c as usize] {
            TARGET_KILL => Fate::Kill,
            TARGET_UNSUMMON => Fate::Unsummon,
            _ => Fate::Stay,
        };
    }
    for &c in &s.friends[..nm] {
        let f = root.friend_at[c as usize] as usize;
        let k = s.spec.moves[c as usize];
        q.dest[f] = move_commit(c, k);
    }
    let _ = TARGET_STAY;
    q
}

// ── Incremental queries (2026-11-12, user: cached context while traversing the tier-2 tree) ──────────────────────
//
// A lattice node's witness is a complete declaration that some legal action list realizes. Its context is where that
// list ends: the position after it, the attack phase not yet closed (who stands where, damage taken, who has moved or
// attacked). A query for one more decision is answered by appending a few actions to the list, each checked by the
// game's own rules, so an accept is sound by construction: the extended list realizes the child's witness. The
// child's context is the new end position, so its own queries are answered the same way. What cannot be reached by
// appending (undoing a removal, moving a friend that already moved or attacked, a necromancer kill) is not decided
// here: the caller falls back to its other checks.

/// `STEPS_INC=1`: the lattice answers option queries from cached contexts first.
pub fn inc_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STEPS_INC").is_ok_and(|v| v == "1"))
}

/// Incremental query counters: context hits, context misses rebuilt by [`decide`], misses not rebuilt, fate accepts,
/// move accepts, fate queries passed on, move queries passed on, fate calls without a context, move calls without one.
pub static INC_STATS: [std::sync::atomic::AtomicU64; crate::tally::INC_N] = [const { std::sync::atomic::AtomicU64::new(0) }; crate::tally::INC_N];

thread_local! {
    // (2026-11-15) states inline under a pass-through hasher (the keys are foldhash values): a SipHash per lookup and
    // a Box per record (~560k records per legal_lattice_bench run) were ~2% of tier 2
    static CTX: std::cell::RefCell<std::collections::HashMap<u64, MinionsState, crate::steps::KeyBuild>> =
        std::cell::RefCell::new(std::collections::HashMap::default());
}
const CTX_CAP: usize = 1 << 12;

const CTX_BASE_SLOTS: usize = 8;

/// Spell-era cache key stored on [`CtxBaseEntry`] when `spells_enabled == true` (`#1617 M2.2`).
#[derive(PartialEq, Eq)]
struct SpellCtxKey {
    unit_durs: [UnitDur; NUM_CELLS],
    dmg_hi: [u16; NUM_CELLS],
    terrains: [u8; 4],
    blockades: [Bb; 2],
    active_mask: u64,
    mana: i8,
    inf_mana: bool,
    hand_combat: [u8; 16],
    hand_size_0: u16,
    repeat_spell: bool,
    crit_stacks: [u8; NUM_CELLS],
    last_attack_target: [u8; NUM_CELLS],
    force_backed: Bb,
}

impl SpellCtxKey {
    #[inline]
    fn from_state(base: &MinionsState) -> Option<Box<Self>> {
        if !base.spells_enabled {
            return None;
        }
        let sp = base.spells.as_deref()?;
        let h0 = &sp.cold.hands[0];
        let mut hand_combat = [0u8; 16];
        hand_combat[..14].copy_from_slice(&h0[..14]);
        hand_combat[14] = h0[44];
        hand_combat[15] = h0[45];
        Some(Box::new(Self {
            unit_durs: sp.unit_durs,
            dmg_hi: sp.dmg_hi,
            terrains: sp.terrains,
            blockades: sp.blockades,
            active_mask: sp.cold.active_mask,
            mana: sp.mana,
            inf_mana: sp.inf_mana,
            hand_combat,
            hand_size_0: sp.cold.hand_size(0),
            repeat_spell: sp.repeat_spell,
            crit_stacks: sp.crit_stacks,
            last_attack_target: sp.last_attack_target,
            force_backed: sp.force_backed,
        }))
    }

    #[inline]
    fn matches(&self, base: &MinionsState) -> bool {
        let Some(sp) = base.spells.as_deref() else {
            return false;
        };
        if !(self.unit_durs == sp.unit_durs
            && self.dmg_hi == sp.dmg_hi
            && self.terrains == sp.terrains
            && self.blockades == sp.blockades
            && self.active_mask == sp.cold.active_mask
            && self.mana == sp.mana
            && self.inf_mana == sp.inf_mana
            && self.hand_size_0 == sp.cold.hand_size(0)
            && self.repeat_spell == sp.repeat_spell
            && self.crit_stacks == sp.crit_stacks
            && self.last_attack_target == sp.last_attack_target
            && self.force_backed == sp.force_backed)
        {
            return false;
        }
        let h0 = &sp.cold.hands[0];
        self.hand_combat[..14] == h0[..14]
            && self.hand_combat[14] == h0[44]
            && self.hand_combat[15] == h0[45]
    }
}

struct CtxBaseEntry {
    key: u128,
    side: u8,
    necros: [NecroSpec; 2],
    adv_necro_sel: bool,
    necros_used: [u8; 2],
    necro_pick_pending: [bool; 2],
    avail: [u32; 2],
    roster_hash: u64,
    graveyards: Bb,
    water: Bb,
    cells: [u8; NUM_CELLS],
    pstate: [u8; NUM_CELLS],
    spells_enabled: bool,
    spell_board: Option<Box<SpellCtxKey>>,
}

impl CtxBaseEntry {
    #[inline]
    fn matches(&self, base: &MinionsState) -> bool {
        if !(self.side == base.side
            && self.necros == base.necros
            && self.adv_necro_sel == base.adv_necro_sel
            && self.necros_used == base.necros_used
            && self.necro_pick_pending == base.necro_pick_pending
            && self.avail == base.avail
            && self.roster_hash == base.roster.hash64
            && self.graveyards == base.graveyards
            && self.water == base.water
            && self.cells == base.cells
            && self.pstate == base.pstate
            && self.spells_enabled == base.spells_enabled)
        {
            return false;
        }
        if !self.spells_enabled {
            return true;
        }
        match (self.spell_board.as_deref(), base.spells.as_deref()) {
            (Some(sk), Some(_)) => sk.matches(base),
            (None, None) => true,
            _ => false,
        }
    }

    #[inline]
    fn from_state(base: &MinionsState, key: u128) -> Self {
        let spell_board = SpellCtxKey::from_state(base);
        Self {
            key,
            side: base.side,
            necros: base.necros,
            adv_necro_sel: base.adv_necro_sel,
            necros_used: base.necros_used,
            necro_pick_pending: base.necro_pick_pending,
            avail: base.avail,
            roster_hash: base.roster.hash64,
            graveyards: base.graveyards,
            water: base.water,
            cells: base.cells,
            pstate: base.pstate,
            spells_enabled: base.spells_enabled,
            spell_board,
        }
    }
}

struct CtxBaseCache {
    len: u8,
    order: [u8; CTX_BASE_SLOTS],
    slots: [Option<CtxBaseEntry>; CTX_BASE_SLOTS],
}

impl CtxBaseCache {
    fn new() -> Self {
        Self {
            len: 0,
            order: [0, 1, 2, 3, 4, 5, 6, 7],
            slots: [const { None }; CTX_BASE_SLOTS],
        }
    }

    fn get_or_insert(&mut self, base: &MinionsState) -> u128 {
        let n = self.len as usize;
        for pos in 0..n {
            let idx = self.order[pos] as usize;
            if let Some(entry) = &self.slots[idx] {
                if entry.matches(base) {
                    let k = entry.key;
                    if pos > 0 {
                        self.order[..=pos].rotate_right(1);
                    }
                    return k;
                }
            }
        }
        let k = base.key();
        let idx = if n < CTX_BASE_SLOTS {
            let idx = n;
            self.len = (n + 1) as u8;
            self.order[..=n].rotate_right(1);
            self.order[0] = idx as u8;
            idx
        } else {
            self.order.rotate_right(1);
            self.order[0] as usize
        };
        self.slots[idx] = Some(CtxBaseEntry::from_state(base, k));
        k
    }
}

thread_local! {
    static CTX_BASE: RefCell<Option<Box<CtxBaseCache>>> = const { RefCell::new(None) };
}

/// The context cache's key: the turn start's key (memoized per thread in an 8-slot LRU cache,
/// reused while the cells, unit states, graveyards, water mask, roster, avail, necros, and side
/// are the same -- what legality reads) and the witness's moves and fates.
fn ctx_key(base: &MinionsState, wit: &TurnSpec) -> u64 {
    let bk = CTX_BASE.with(|b| {
        let mut slot = b.borrow_mut();
        slot.get_or_insert_with(|| Box::new(CtxBaseCache::new()))
            .get_or_insert(base)
    });
    let mut h = FixedState::with_seed(0x6c65_6761_6c63_7478).build_hasher();
    bk.hash(&mut h);
    wit.moves.hash(&mut h);
    wit.targets.hash(&mut h);
    let sp = &wit.spells;
    if sp.combat_cards != [0; 8]
        || sp.cat2a_cards != [0; 5]
        || sp.combat_dooms != 0
        || sp.repeat_spent != 0
        || sp.repeat_bounced_plus1 != [0; 2]
        || sp.use_mana_well != 0
        || !sp.disps_slice().is_empty()
    {
        sp.combat_cards.hash(&mut h);
        sp.cat2a_cards.hash(&mut h);
        sp.combat_dooms.hash(&mut h);
        sp.repeat_spent.hash(&mut h);
        sp.repeat_bounced_plus1.hash(&mut h);
        sp.use_mana_well.hash(&mut h);
        sp.disps_slice().hash(&mut h);
    }
    h.finish()
}

fn ctx_put(key: u64, end: MinionsState) {
    CTX.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() >= CTX_CAP {
            c.clear();
        }
        c.insert(key, end);
    });
}

/// The context of the witness `wit` at the canonical turn start `base`: cached, else rebuilt by [`decide`] on the
/// complete declaration (None when that is not accepted, or `wit` kills the enemy necromancer).
pub fn ctx_of(base: &MinionsState, wit: &TurnSpec) -> Option<MinionsState> {
    let key = ctx_key(base, wit);
    if let Some(e) = CTX.with(|c| c.borrow().get(&key).cloned()) {
        crate::tally::add(crate::tally::INC + 0, 1);
        return Some(e);
    }
    // (2026-11-15) an idle declaration (every enemy stays, every friend keeps its hex: a new turn's starting witness)
    // has no actions, so its plan ends where the turn starts (checked equal to decide's on every such rebuild in
    // legal_lattice_bench: 2404 of 2404); read off the declaration, without the turn start's Root
    let idle = (0..NUM_CELLS as u8).all(|c| match base.piece_at(c) {
        Some((sd, _)) if sd == base.side => matches!(wit.moves[c as usize], 0 | NO_MOVE),
        Some(_) => wit.targets[c as usize] == TARGET_STAY,
        None => true,
    });
    if idle {
        crate::tally::add(crate::tally::INC + 1, 1);
        ctx_put(key, base.clone());
        return Some(base.clone());
    }
    let root = root_of(base);
    let fated: Vec<u8> = root.enemies.iter().map(|e| e.cell).collect();
    let moved: Vec<u8> = root.friends.iter().map(|f| f.cell).collect();
    let q = query_from(&root, wit, &fated, &moved);
    match decide(&root, &q) {
        Verdict::Accept(p) if !p.won => {
            if base.spells_enabled {
                let is_zero_spell = p.actions.iter().all(|m| {
                    !matches!(
                        m,
                        MinionsMove::CastSpell { .. }
                            | MinionsMove::CastSpell2 { .. }
                            | MinionsMove::CastSpell3 { .. }
                    )
                });
                if !is_zero_spell {
                    add(INC + 2, 1);
                    return None;
                }
                if base.has_any_terrain_or_blockade()
                    && sat_verify(base, &p.spec, &p.actions).is_err()
                {
                    add(INC + 2, 1);
                    return None;
                }
            }
            add(INC + 1, 1);
            ctx_put(key, p.end.clone());
            Some(p.end)
        }
        _ => {
            add(INC + 2, 1);
            None
        }
    }
}

/// The move offset from `from` to `to` (`NO_MOVE` beyond reach).
#[inline]
fn offset_to(from: u8, to: u8) -> u8 {
    offset_index(from, to).unwrap_or(NO_MOVE)
}

#[derive(Clone, Copy)]
struct FateMover {
    cell: u8,
    range: u8,
    raw_reach: Bb,
}

#[inline]
fn move_reach_raw_fast(end: &MinionsState, p: u8, enemies: Bb, flying: bool, speed: u8) -> Bb {
    if end.has_any_terrain_or_blockade() {
        return end.move_reach_raw(p);
    }
    if flying {
        flying_reach_ball(p, speed)
    } else {
        let pass = !(enemies | end.water);
        if speed == 1 {
            bit(p) | (attack_ring(p, 1) & pass)
        } else {
            reachable(bit(p), speed, pass)
        }
    }
}

#[inline]
fn dilate_range(area: Bb, range: u8) -> Bb {
    if area == 0 || range == 0 {
        return 0;
    }
    let d1 = dilate(area);
    match range {
        1 => d1,
        2 => d1 | dilate(d1),
        3 => {
            let d2 = d1 | dilate(d1);
            d2 | dilate(d2)
        }
        r => reachable(area, r, FULL),
    }
}

/// Per-node amortized context for [`fate_try`] at `Stage::Fates` nodes (`prep_compute_inner` -> `fate_options`).
/// Precomputes `empty`, `can_atk_here`, actual live `max_friend_range`, per-mover `raw_reach` (invariant across
/// friendly moves), and `any_threat_bb` (1-bit O(1) rejection for unthreatened enemies).
pub(crate) struct FateTryCtx {
    empty: Bb,
    can_atk_here: Bb,
    any_threat_bb: Bb,
    max_friend_range: u8,
    movers: Vec<FateMover>,
}

impl FateTryCtx {
    pub(crate) fn new(wit: &TurnSpec, end: &MinionsState) -> Self {
        let mine = end.side_bb(end.side);
        let enemies = end.side_bb(1 - end.side);
        let empty = end.empty_bb();
        let mut can_atk_here: Bb = 0;
        let mut any_threat_bb: Bb = 0;
        let mut max_friend_range: u8 = 0;
        let mut movers = Vec::new();
        for p in cells(mine) {
            let Some((_, u)) = end.piece_at(p) else { continue };
            if !end.can_attack_piece(p, u) {
                continue;
            }
            can_atk_here |= bit(p);
            let ust = end.effective_stats_at(p);
            let r = ust.range;
            if r > max_friend_range {
                max_friend_range = r;
            }
            any_threat_bb |= attack_ring(p, r);
            if !ust.lumbering && end.can_move_piece(p) && wit.moves[p as usize] != NO_MOVE {
                let raw_reach = move_reach_raw_fast(end, p, enemies, ust.flying, ust.speed);
                any_threat_bb |= dilate_range(raw_reach & !enemies, r);
                movers.push(FateMover { cell: p, range: r, raw_reach });
            }
        }
        Self {
            empty,
            can_atk_here,
            any_threat_bb,
            max_friend_range,
            movers,
        }
    }

    pub(crate) fn fate_try(
        &self,
        wit: &TurnSpec,
        end: &MinionsState,
        c: u8,
        v: u8,
    ) -> Option<(TurnSpec, MinionsState)> {
        let (side, _) = end.piece_at(c)?;
        if side == end.side {
            return None;
        }
        if v == TARGET_STAY {
            let mut w = *wit;
            w.targets[c as usize] = v;
            add(INC + 3, 1);
            return Some((w, end.clone()));
        }
        if end.has_any_enemy_w5_trigger() || end.is_force_backed(c) {
            return None;
        }
        let unsummon = v == TARGET_UNSUMMON;
        let est = end.effective_stats_at(c);
        if est.necromancer || (unsummon && !end.can_enemy_have_unsummon_fate(c)) {
            return None;
        }
        if !has(self.any_threat_bb, c) || self.max_friend_range == 0 {
            return None;
        }
        fate_try_exec(
            wit,
            end,
            c,
            v,
            unsummon,
            self.empty,
            self.can_atk_here,
            self.max_friend_range,
            &self.movers,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn fate_try_exec(
    wit: &TurnSpec,
    end: &MinionsState,
    c: u8,
    v: u8,
    unsummon: bool,
    empty: Bb,
    can_atk_here: Bb,
    max_r: u8,
    movers: &[FateMover],
) -> Option<(TurnSpec, MinionsState)> {
    let est = end.effective_stats_at(c);
    let need_dmg = if unsummon {
        1u32
    } else {
        u32::from(est.defense).saturating_sub(u32::from(end.damage_on(c)))
    };
    let ring_max = attack_ring(c, max_r);
    let ring_by_r: [Bb; 4] = [
        0,
        attack_ring(c, 1),
        if max_r >= 2 { attack_ring(c, 2) } else { 0 },
        if max_r >= 3 { attack_ring(c, 3) } else { 0 },
    ];
    // Friends already in range, strongest first (stack buffer, zero heap allocs).
    let mut here = [(0u32, 0u8); NUM_CELLS];
    let mut n_here = 0usize;
    let mut here_dmg = 0u32;
    let mut here_mask: Bb = 0;
    for h in cells(can_atk_here & ring_max) {
        if end.piece_at(h).is_none() {
            continue;
        }
        let dmg = if unsummon {
            u32::from(can_unsummon(end, h, c))
        } else {
            u32::from(end.remaining_kill_damage_against_cell(h, c))
        };
        if dmg == 0 {
            continue;
        }
        let r = end.effective_stats_at(h).range;
        let in_r = if (r as usize) < 4 {
            has(ring_by_r[r as usize], h)
        } else {
            dist(h, c) <= u32::from(r)
        };
        if in_r {
            here[n_here] = (dmg, h);
            n_here += 1;
            here_dmg += dmg;
            here_mask |= bit(h);
        }
    }
    if n_here > 1 {
        here[..n_here].sort_unstable_by(|a, b| b.cmp(a));
    }
    // Simulate movable attackers BEFORE cloning `end` or mutating `MinionsState`.
    let mut chosen = [(0u8, 0u8, 0u8); NUM_CELLS];
    let mut n_chosen = 0usize;
    if here_dmg < need_dmg {
        let mut rem = need_dmg - here_dmg;
        let mut sim_empty = empty;
        let mut used_movers = here_mask;
        'hexes: for h in attack_hexes(c, max_r) {
            if !has(sim_empty, h) {
                continue;
            }
            for m in movers {
                if has(used_movers, m.cell) || !has(m.raw_reach, h) {
                    continue;
                }
                let in_r = if (m.range as usize) < 4 {
                    has(ring_by_r[m.range as usize], h)
                } else {
                    dist(h, c) <= u32::from(m.range)
                };
                if !in_r {
                    continue;
                }
                let dmg = if unsummon {
                    u32::from(can_unsummon(end, m.cell, c))
                } else {
                    u32::from(end.remaining_kill_damage_against_cell(m.cell, c))
                };
                if dmg == 0 {
                    continue;
                }
                let k = offset_to(m.cell, h);
                if k == NO_MOVE {
                    continue;
                }
                chosen[n_chosen] = (m.cell, h, k);
                n_chosen += 1;
                used_movers |= bit(m.cell);
                sim_empty = (sim_empty & !bit(h)) | bit(m.cell);
                rem = rem.saturating_sub(dmg);
                if rem == 0 {
                    break 'hexes;
                }
                continue 'hexes;
            }
        }
        if rem > 0 {
            return None;
        }
    }
    // Verified feasible: clone `end` once and replay via `Minions::apply` (sound by construction).
    let mut w = *wit;
    w.targets[c as usize] = v;
    let mut s = end.clone();
    for &(_, h) in &here[..n_here] {
        while s.winner == 0 && s.piece_at(c).is_some() {
            let Some((_, u)) = s.piece_at(h) else { break };
            if !s.can_attack_piece(h, u) {
                break;
            }
            s.apply_in_place(&MinionsMove::Attack { from: h, to: c });
        }
        if s.piece_at(c).is_none() || s.winner != 0 {
            break;
        }
    }
    if s.winner == 0 && s.piece_at(c).is_some() {
        for &(p, h, k) in &chosen[..n_chosen] {
            s.apply_in_place(&MinionsMove::Move { from: p, to: h });
            while s.winner == 0 && s.piece_at(c).is_some() {
                let Some((_, u)) = s.piece_at(h) else { break };
                if !s.can_attack_piece(h, u) {
                    break;
                }
                s.apply_in_place(&MinionsMove::Attack { from: h, to: c });
            }
            w.moves[p as usize] = k; // it had not moved, so `p` is its origin
            if s.piece_at(c).is_none() || s.winner != 0 {
                break;
            }
        }
    }
    if s.piece_at(c).is_some() || s.winner != 0 {
        return None;
    }
    add(INC + 3, 1);
    Some((w, s))
}

/// The child of `wit` with enemy `c`'s fate `v`, by appending to the plan ending at `end`: a stay if `c` still stands;
/// a removal by attacks from friends standing next to it, then by friends that have not acted moving next to it and
/// attacking (a non-lumbering one). Returns the child's witness and context.
pub fn fate_try(wit: &TurnSpec, end: &MinionsState, c: u8, v: u8) -> Option<(TurnSpec, MinionsState)> {
    let (side, _) = end.piece_at(c)?;
    if side == end.side {
        return None;
    }
    if v == TARGET_STAY {
        let mut w = *wit;
        w.targets[c as usize] = v;
        add(INC + 3, 1);
        return Some((w, end.clone()));
    }
    if end.has_any_enemy_w5_trigger() || end.is_force_backed(c) {
        return None;
    }
    let unsummon = v == TARGET_UNSUMMON;
    let est = end.effective_stats_at(c);
    if est.necromancer || (unsummon && !end.can_enemy_have_unsummon_fate(c)) {
        return None;
    }
    let mine = end.side_bb(end.side);
    let mut can_atk_here: Bb = 0;
    let mut max_r: u8 = 0;
    let mut cand_movers: Bb = 0;
    for p in cells(mine) {
        let Some((_, u)) = end.piece_at(p) else { continue };
        if !end.can_attack_piece(p, u) {
            continue;
        }
        can_atk_here |= bit(p);
        let ust = end.effective_stats_at(p);
        if ust.range > max_r {
            max_r = ust.range;
        }
        if !ust.lumbering
            && end.can_move_piece(p)
            && wit.moves[p as usize] != NO_MOVE
            && (if unsummon {
                can_unsummon(end, p, c)
            } else {
                end.remaining_kill_damage_against_cell(p, c) > 0
            })
        {
            cand_movers |= bit(p);
        }
    }
    if max_r == 0 {
        return None;
    }
    let empty = end.empty_bb();
    let mut movers_buf = [FateMover { cell: 0, range: 0, raw_reach: 0 }; NUM_CELLS];
    let mut n_movers = 0usize;
    if cand_movers != 0 {
        let enemies = end.side_bb(1 - end.side);
        for p in cells(cand_movers) {
            let ust = end.effective_stats_at(p);
            let raw_reach = move_reach_raw_fast(end, p, enemies, ust.flying, ust.speed);
            movers_buf[n_movers] = FateMover { cell: p, range: ust.range, raw_reach };
            n_movers += 1;
        }
    }
    fate_try_exec(
        wit,
        end,
        c,
        v,
        unsummon,
        empty,
        can_atk_here,
        max_r,
        &movers_buf[..n_movers],
    )
}

/// Where the friend from origin `x` stands at the end of `wit`'s plan, or [`NO_CELL`] if exiled.
#[inline]
pub(crate) fn plan_pos(wit: &TurnSpec, x: u8) -> u8 {
    match wit.moves[x as usize] {
        NO_MOVE | 0 => x,
        MOVE_EXILE => NO_CELL,
        k => move_dest_opt(x as usize, k).map_or(NO_CELL, |d| d as u8),
    }
}

/// Upper bound on all hexes any exiled unit in `wit` could have transiently occupied during `wit`'s plan.
/// Returns `0` in one SIMD check when `wit` contains no exiles.
#[inline]
fn exile_reach_bb(base: &MinionsState, wit: &TurnSpec) -> Bb {
    let ex = byte_mask(&wit.moves, MOVE_EXILE, MOVE_EXILE) & base.side_bb(base.side);
    if ex == 0 {
        return 0;
    }
    let mut area = ex;
    for c in cells(ex) {
        if base.piece_at(c).is_some() && base.can_move_piece(c) {
            let st = base.unsticky_stats_at(c);
            if st.flying {
                area |= flying_reach_ball(c, st.speed);
            } else {
                let pass = FULL & !base.water;
                area |= if st.speed == 1 {
                    bit(c) | (attack_ring(c, 1) & pass)
                } else {
                    reachable(bit(c), st.speed, pass)
                };
            }
        }
    }
    area
}

/// Take back the move of the friend from origin `x` now on `at`, when the rest of the plan does not need it: it has
/// not attacked, nobody ended on `x`, and no exiled unit in `wit` could have transiently occupied `x`.
fn undo_move(s: &mut MinionsState, base: &MinionsState, ex_reach: Bb, x: u8, at: u8) -> bool {
    if has(ex_reach, x)
        || at == NO_CELL
        || (at as usize) >= NUM_CELLS
        || s.pstate[at as usize] & ATTACKED != 0
        || s.piece_at(x).is_some()
    {
        return false;
    }
    s.cells[x as usize] = s.cells[at as usize];
    s.pstate[x as usize] = base.pstate[x as usize];
    s.cells[at as usize] = 0;
    s.pstate[at as usize] = 0;
    if let Some(sp) = s.spells.as_deref_mut() {
        sp.unit_durs[x as usize] = sp.unit_durs[at as usize];
        sp.unit_durs[at as usize] = UnitDur::EMPTY;
        sp.dmg_hi[x as usize] = sp.dmg_hi[at as usize];
        sp.dmg_hi[at as usize] = 0;
    }
    true
}

/// Empty the hex `x` (a friend's origin) by taking back the move of the friend that ended there, and recursively of
/// the friend that ended on that one's origin (at most `depth` deep): only undecided friends that did not attack.
#[allow(clippy::too_many_arguments)]
fn vacate(s: &mut MinionsState, w: &mut Edits, base: &MinionsState, wit: &TurnSpec, ex_reach: Bb, x: u8, decided: Bb, depth: u32) -> bool {
    let Some((sd, _)) = s.piece_at(x) else { return true };
    if sd != s.side || depth == 0 || s.pstate[x as usize] & MOVED == 0 {
        return false;
    }
    // the friend on `x` came from `y`
    let Some(y) = cells(base.side_bb(base.side)).find(|&y| y != x && plan_pos(wit, y) == x) else { return false };
    if has(decided, y) || has(ex_reach, y) || !vacate(s, w, base, wit, ex_reach, y, decided, depth - 1) || !undo_move(s, base, ex_reach, y, x) {
        return false;
    }
    w.set(y, 0);
    true
}

/// (2026-11-16) The `moves` entries a move try writes, in order (at most one per [`vacate`] level and four more): the
/// witness is copied and patched only when the try succeeds (most fail; a 300-byte copy per try before).
#[derive(Clone, Copy)]
pub(crate) struct Edits {
    n: usize,
    e: [(u8, u8); 12],
}

impl Edits {
    pub(crate) fn new() -> Edits {
        Edits { n: 0, e: [(0, 0); 12] }
    }
    #[inline]
    fn set(&mut self, i: u8, v: u8) {
        self.e[self.n] = (i, v);
        self.n += 1;
    }
    pub(crate) fn apply(&self, w: &mut TurnSpec) {
        for &(i, v) in &self.e[..self.n] {
            w.moves[i as usize] = v;
        }
    }
    /// The recorded `(cell, offset)` writes, in order (a later write to a cell wins).
    pub(crate) fn writes(&self) -> &[(u8, u8)] {
        &self.e[..self.n]
    }
    /// (2026-11-16) Exactly the one write `moves[o] = k`.
    pub(crate) fn only(&self, o: u8, k: u8) -> bool {
        self.n == 1 && self.e[0] == (o, k)
    }
}

/// Send the move of the friend from `o` (now on `p`, not having attacked) to `d` instead, at the same moment of the
/// plan: sound when `d` was empty at the turn start and is empty at the end (and no exiled unit could have entered
/// `d`), and `o` reaches `d` through the turn start's position (at the move's moment at most the same enemies stand).
/// Friends never block friends, and nothing later needs the friend on `p`.
fn can_relocate(end: &MinionsState, base: &MinionsState, ex_reach: Bb, o: u8, p: u8, d: u8, base_t: &mut Option<Bb>) -> bool {
    if has(ex_reach, d)
        || p == NO_CELL
        || (p as usize) >= NUM_CELLS
        || end.pstate[p as usize] & ATTACKED != 0
        || end.piece_at(d).is_some()
        || base.piece_at(d).is_some()
    {
        return false;
    }
    // (2026-11-16) `base_t`: `o`'s targets at the turn start, the same for each of its candidates (kept by the caller)
    has(*base_t.get_or_insert_with(|| base.move_target_bb(o)), d)
}

/// The child of `wit` with the friend from `o` ending at offset `k`, from the plan ending at `end`.
pub fn move_try_spec(base: &MinionsState, wit: &TurnSpec, end: &MinionsState, o: u8, k: u8, decided: Bb, fast: Bb) -> Option<TurnSpec> {
    if k == MOVE_EXILE {
        if !base.can_exile_piece(o) {
            return None;
        }
        let p = plan_pos(wit, o);
        if p == NO_CELL || end.can_exile_piece(p) {
            add(INC + 4, 1);
            let mut w = *wit;
            w.moves[o as usize] = MOVE_EXILE;
            return Some(w);
        }
        return None;
    }
    let d = move_dest_opt(o as usize, k)? as u8;
    if has(fast, d) {
        add(INC + 4, 1);
        let mut w = *wit;
        if k != 0 {
            w.moves[o as usize] = k;
        }
        return Some(w);
    }
    let mut e = Edits::new();
    move_try_core::<false>(base, wit, end, o, k, decided, None, None, &mut None, &mut e).map(|_| {
        let mut w = *wit;
        e.apply(&mut w);
        w
    })
}

/// (2026-11-16) [`move_fast_targets`] and, when `o` is home and can move, its unmasked reach at the plan's end
/// ([`MinionsState::move_reach_raw`]; the fast targets are it masked by the empty cells, plus `o`'s hex).
pub fn move_fast_raw(wit: &TurnSpec, end: &MinionsState, o: u8) -> (Bb, Option<Bb>) {
    if plan_pos(wit, o) != o {
        return (0, None);
    }
    if !end.can_move_piece(o) {
        return (bit(o), None);
    }
    let raw = end.move_reach_raw(o);
    let f = bit(o) | raw & end.empty_bb();
    debug_assert_eq!(f, move_fast_targets(wit, end, o));
    (f, Some(raw))
}

/// The hexes [`move_try_spec`] accepts for `o` without a replay: none if the plan moves `o`; else its own hex and the
/// hexes it can move to at the plan's end.
pub fn move_fast_targets(wit: &TurnSpec, end: &MinionsState, o: u8) -> Bb {
    if plan_pos(wit, o) != o {
        return 0;
    }
    bit(o) | if end.can_move_piece(o) { end.move_target_bb(o) } else { 0 }
}

pub fn move_try(base: &MinionsState, wit: &TurnSpec, end: &MinionsState, o: u8, k: u8, decided: Bb) -> Option<(TurnSpec, MinionsState)> {
    let mut e = Edits::new();
    move_try_core::<true>(base, wit, end, o, k, decided, None, None, &mut None, &mut e).map(|s| {
        let mut w = *wit;
        e.apply(&mut w);
        (w, s.expect("state wanted"))
    })
}

/// [`move_try`]'s witness alone, given `fast` = [`move_fast_targets`]`(wit, end, o)` when the caller has it
/// (2026-11-15): while the position is still `end` and the plan leaves `o` home, `o`'s reach there is `fast` (no
/// flood fill); the end position is not built (the node-context path throws it away).
pub fn move_try_f(base: &MinionsState, wit: &TurnSpec, end: &MinionsState, o: u8, k: u8, decided: Bb, fast: Option<Bb>) -> Option<TurnSpec> {
    let mut e = Edits::new();
    move_try_core::<false>(base, wit, end, o, k, decided, fast, None, &mut None, &mut e).map(|_| {
        let mut w = *wit;
        e.apply(&mut w);
        w
    })
}

/// (2026-11-16) [`move_try_f`] pushing its witness onto `out` (built in place there: one copy of the 300-byte
/// witness per try instead of three per success); false (and `out` unchanged) when it fails.
/// (2026-11-16) `raw`: [`move_fast_raw`]'s reach with `fast`; `base_t`: a per-unit cache for [`can_relocate`].
#[allow(clippy::too_many_arguments)]
pub fn move_try_into(base: &MinionsState, wit: &TurnSpec, end: &MinionsState, o: u8, k: u8, decided: Bb, fast: Option<Bb>, raw: Option<Bb>, base_t: &mut Option<Bb>, out: &mut Vec<TurnSpec>) -> bool {
    move_try_sparse(base, wit, end, o, k, decided, fast, raw, base_t, out, false) != 0
}

/// (2026-11-16) [`move_try_into`]'s verdict and its witness as edits of `wit` (`moves` writes), not built.
#[allow(clippy::too_many_arguments)]
pub(crate) fn move_try_edits(base: &MinionsState, wit: &TurnSpec, end: &MinionsState, o: u8, k: u8, decided: Bb, fast: Option<Bb>, raw: Option<Bb>, base_t: &mut Option<Bb>) -> Option<Edits> {
    let mut e = Edits::new();
    move_try_core::<false>(base, wit, end, o, k, decided, fast, raw, base_t, &mut e).map(|_| e)
}

/// (2026-11-16) [`move_try_into`]: 0 failed, 1 witness pushed; with `swap_ok`, 2 when the witness is `wit` with
/// `moves[o] = k` alone (nothing pushed: the caller marks it as the swapped own witness).
#[allow(clippy::too_many_arguments)]
pub fn move_try_sparse(base: &MinionsState, wit: &TurnSpec, end: &MinionsState, o: u8, k: u8, decided: Bb, fast: Option<Bb>, raw: Option<Bb>, base_t: &mut Option<Bb>, out: &mut Vec<TurnSpec>, swap_ok: bool) -> u8 {
    let mut e = Edits::new();
    if move_try_core::<false>(base, wit, end, o, k, decided, fast, raw, base_t, &mut e).is_some() {
        if swap_ok && e.n == 1 && e.e[0] == (o, k) {
            return 2;
        }
        out.push(*wit);
        e.apply(out.last_mut().expect("just pushed"));
        1
    } else {
        0
    }
}

/// [`move_try`] with the end position built only when `STATE` (same verdicts and witnesses either way).
/// (2026-11-16) The witness is `*wit` with the edits recorded in `w` (empty on entry) applied; on `None` they are
/// garbage.
#[allow(clippy::too_many_arguments)]
fn move_try_core<const STATE: bool>(base: &MinionsState, wit: &TurnSpec, end: &MinionsState, o: u8, k: u8, decided: Bb, fast: Option<Bb>, raw: Option<Bb>, base_t: &mut Option<Bb>, w: &mut Edits) -> Option<Option<MinionsState>> {
    if k == MOVE_EXILE {
        if !base.can_exile_piece(o) {
            return None;
        }
        let p = plan_pos(wit, o);
        if p == NO_CELL {
            // Already exiled in `wit`.
            w.set(o, MOVE_EXILE);
            add(INC + 4, 1);
            return Some(STATE.then(|| end.clone()));
        }
        if !end.can_exile_piece(p) {
            return None;
        }
        w.set(o, MOVE_EXILE);
        add(INC + 4, 1);
        return Some(STATE.then(|| apply_clearing_exile(end, p, None)));
    }
    let d = move_dest_opt(o as usize, k)? as u8;
    // (2026-11-15) the end position copied only once the try changes it (most tries fail on read-only checks)
    let mut s: Cow<MinionsState> = Cow::Borrowed(end);
    let p = plan_pos(wit, o);
    if p == NO_CELL {
        add(TALLY_MOVE_PASS + 0, 1);
        return None;
    }
    let mut ex_reach_opt: Option<Bb> = None;
    let get_ex_reach = |cache: &mut Option<Bb>| -> Bb { *cache.get_or_insert_with(|| exile_reach_bb(base, wit)) };
    if p != o {
        if (p as usize) >= NUM_CELLS || end.pstate[p as usize] & ATTACKED != 0 {
            add(TALLY_MOVE_PASS + 0, 1);
            return None;
        }
        let ex_reach = get_ex_reach(&mut ex_reach_opt);
        let mut undone = false;
        if !has(ex_reach, o) {
            let mut s2 = end.clone();
            let mut w2 = *w;
            if vacate(&mut s2, &mut w2, base, wit, ex_reach, o, decided, 4) && undo_move(&mut s2, base, ex_reach, o, p) {
                w2.set(o, 0);
                s = Cow::Owned(s2);
                *w = w2;
                undone = true;
            }
        }
        if !undone {
            if k != 0 && can_relocate(end, base, ex_reach, o, p, d, base_t) {
                // the plan's move goes to `d` instead, at the same moment
                w.set(o, k);
                add(INC + 4, 1);
                return Some(STATE.then(|| {
                    let mut st = end.clone();
                    st.cells[d as usize] = st.cells[p as usize];
                    st.pstate[d as usize] = st.pstate[p as usize];
                    st.cells[p as usize] = 0;
                    st.pstate[p as usize] = 0;
                    if let Some(sp) = st.spells.as_deref_mut() {
                        sp.unit_durs[d as usize] = sp.unit_durs[p as usize];
                        sp.unit_durs[p as usize] = UnitDur::EMPTY;
                        sp.dmg_hi[d as usize] = sp.dmg_hi[p as usize];
                        sp.dmg_hi[p as usize] = 0;
                    }
                    st
                }));
            }
            add(TALLY_MOVE_PASS + 0, 1);
            return None;
        }
    }
    if k == 0 {
        add(INC + 4, 1);
        return Some(STATE.then(|| s.into_owned()));
    }
    if !s.can_move_piece(o) {
        add(TALLY_MOVE_PASS + 1, 1);
        return None;
    }
    // (fast holds o's own hex too, but d != o here: k != 0)
    let reach = match fast {
        Some(f) if p == o => has(f, d),
        _ => has(s.move_target_bb(o), d),
    };
    if !reach {
        match s.piece_at(d) {
            Some((sd, _)) if sd == s.side => {
                // the friend there: its origin (home if it has not moved, else the decided-free origin that ends here)
                let x = if s.pstate[d as usize] & MOVED == 0 {
                    d
                } else {
                    match cells(base.side_bb(base.side)).find(|&x| x != o && plan_pos(wit, x) == d) {
                        Some(x) => x,
                        None => return None,
                    }
                };
                if has(decided, x) {
                    add(TALLY_MOVE_PASS + 2, 1);
                    return None;
                }
                let mut cleared = false;
                if s.pstate[d as usize] & ATTACKED == 0 {
                    if x != d {
                        let ex_reach = get_ex_reach(&mut ex_reach_opt);
                        if !has(ex_reach, x) && s.piece_at(x).is_none() && undo_move(s.to_mut(), base, ex_reach, x, d) {
                            w.set(x, 0);
                            cleared = true;
                        }
                    } else if let Some(t) = cells(if s.can_move_piece(d) { s.move_target_bb(d) } else { 0 }).next() {
                        // it steps aside to an empty hex it can reach
                        s = Cow::Owned(Minions::apply(&s, &MinionsMove::Move { from: d, to: t }));
                        w.set(d, offset_to(d, t));
                        // (2026-11-16) from the plan's end (`o` home): a friend's step leaves `o`'s flood fill as it was
                        // and empties `d`, so `o` reaches `d` iff its unmasked reach there holds it
                        if let (Some(r), Some(_), true) = (raw, fast, p == o) {
                            debug_assert_eq!(has(r, d), has(s.move_target_bb(o), d));
                            if !has(r, d) {
                                add(TALLY_MOVE_PASS + 2, 1);
                                return None;
                            }
                            let s = STATE.then(|| Minions::apply(&s, &MinionsMove::Move { from: o, to: d }));
                            w.set(o, k);
                            add(INC + 4, 1);
                            return Some(s);
                        }
                        cleared = true;
                    } else if s.cycle_ok(&[o, d]) {
                        let s = STATE.then(|| Minions::apply(&s, &MinionsMove::cycle(&[o, d])));
                        let od = offset_to(d, o);
                        w.set(o, k);
                        w.set(d, od);
                        add(INC + 4, 1);
                        return (od != NO_MOVE).then_some(s);
                    }
                }
                if !cleared {
                    // An undecided non-necromancer occupant on `d` (even one that
                    // already attacked!) can be exiled at the end of the witness to vacate `d` for `o`.
                    if s.can_exile_piece(d) {
                        if let (Some(r), Some(_), true) = (raw, fast, p == o) {
                            if !has(r, d) {
                                add(TALLY_MOVE_PASS + 2, 1);
                                return None;
                            }
                            let s = STATE.then(|| {
                                let st = apply_clearing_exile(&s, d, None);
                                Minions::apply(&st, &MinionsMove::Move { from: o, to: d })
                            });
                            w.set(x, MOVE_EXILE);
                            w.set(o, k);
                            add(INC + 4, 1);
                            return Some(s);
                        }
                        s = Cow::Owned(apply_clearing_exile(&s, d, None));
                        w.set(x, MOVE_EXILE);
                    } else {
                        add(TALLY_MOVE_PASS + 2, 1);
                        return None;
                    }
                }
                if !has(s.move_target_bb(o), d) {
                    add(TALLY_MOVE_PASS + 2, 1);
                    return None;
                }
            }
            Some(_) => {
                add(TALLY_MOVE_PASS + 3, 1);
                return None;
            }
            None => {
                add(TALLY_MOVE_PASS + 4, 1);
                return None;
            }
        }
    }
    let s = STATE.then(|| Minions::apply(&s, &MinionsMove::Move { from: o, to: d }));
    w.set(o, k);
    add(INC + 4, 1);
    Some(s)
}

/// Why [`move_try`] passed: the plan moves the friend elsewhere, it attacked, the hex holds a friend at the end, an
/// enemy, or is empty but out of reach there.
pub static MOVE_PASS: [std::sync::atomic::AtomicU64; crate::tally::MOVE_PASS_N] = [const { std::sync::atomic::AtomicU64::new(0) }; crate::tally::MOVE_PASS_N];

/// Record a child's context (its witness at `base`).
pub fn ctx_record(base: &MinionsState, wit: &TurnSpec, end: MinionsState) {
    inc_verify(base, wit);
    ctx_put(ctx_key(base, wit), end);
}

/// `STEPS_INC_VERIFY=1` (tests, benches): every incremental accept re-checked by the exact realizer.
static INC_VERIFY_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Whether `STEPS_INC_VERIFY=1` (then [`inc_verify`] replays each incremental witness).
pub fn inc_verify_on() -> bool {
    *INC_VERIFY_ON.get_or_init(|| std::env::var("STEPS_INC_VERIFY").is_ok_and(|v| v == "1"))
}

pub fn inc_verify(base: &MinionsState, wit: &TurnSpec) {
    if inc_verify_on() {
        use std::sync::atomic::Ordering::Relaxed;
        let ok = crate::steps::attack_part(base, wit).is_some();
        INC_VERIFY[usize::from(!ok)].fetch_add(1, Relaxed);
        if !ok && INC_VERIFY[1].load(Relaxed) <= 3 {
            eprintln!("INC_VERIFY: an incremental witness the exact realizer does not realize\n{}", base.render());
        }
    }
}

/// With `STEPS_INC_VERIFY=1`: incremental accepts the exact realizer confirmed, and those it did not.
pub static INC_VERIFY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sat::{Fix, SatResult, TurnSat};
    use crate::steps::StepState;
    use rand::{Rng, SeedableRng};

    fn fixes(root: &Root, q: &Query) -> Vec<Fix> {
        let mut out = Vec::new();
        for (e, en) in root.enemies.iter().enumerate() {
            let t = match q.fate[e] {
                Fate::Open => continue,
                Fate::Stay => TARGET_STAY,
                Fate::Kill => TARGET_KILL,
                Fate::Unsummon => TARGET_UNSUMMON,
            };
            out.push(Fix::Fate { cell: en.cell, t });
        }
        for (f, fr) in root.friends.iter().enumerate() {
            match q.dest[f] {
                DestCommit::At(c) => {
                    let k = (0..N_OFFSETS as u8).find(|&k| MOVE_DEST[fr.cell as usize][k as usize] == c).unwrap();
                    out.push(Fix::Move { cell: fr.cell, k });
                }
                DestCommit::Exiled => {
                    out.push(Fix::Move { cell: fr.cell, k: MOVE_EXILE });
                }
                DestCommit::Open => {}
            }
        }
        out
    }

    /// Replays an accepted plan from the turn start through the full rules (`Minions::is_legal`) and checks that
    /// the commitments hold at the end.
    fn replay_ok(root: &Root, q: &Query, p: &Plan) -> bool {
        let mut s = root.base.clone();
        for mv in &p.actions {
            if !Minions::is_legal(&s, mv) {
                return false;
            }
            s = Minions::apply(&s, mv);
        }
        if s.winner != 0 {
            return true;
        }
        for (e, en) in root.enemies.iter().enumerate() {
            let alive = s.piece_at(en.cell).is_some_and(|(sd, u)| sd != root.base.side && u == en.unit);
            match q.fate[e] {
                Fate::Stay if !alive => return false,
                Fate::Kill | Fate::Unsummon if alive => return false,
                _ => {}
            }
        }
        for (f, fr) in root.friends.iter().enumerate() {
            if let DestCommit::At(c) = q.dest[f] {
                if s.piece_at(c).is_none_or(|(sd, u)| sd != root.base.side || u != fr.unit) {
                    return false;
                }
            }
        }
        true
    }

    /// (2026-11-12) The new decision against the exact SAT answer, on lattice-like nodes: from each turn start, random
    /// walks over the variables in the lattice's order (fates, then moves); at every step every value of the next
    /// variable is a node. Reports per stage the verdicts, any unsound one (an accept that does not replay, a reject
    /// SAT satisfies), and the time per decision.
    /// `MINIONS_N=10 LEGAL_GAMES=<dir with w*.jsonl> [LEGAL_POS=200 LEGAL_WALKS=2] cargo test --release --features
    /// board10 legal_census -- --ignored --nocapture`; without LEGAL_GAMES, random openings.
    #[test]
    #[ignore]
    fn legal_census() {
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let npos = env("LEGAL_POS", 100);
        let walks = env("LEGAL_WALKS", 2);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(env("LEGAL_SEED", 1) as u64);
        let mut starts: Vec<MinionsState> = Vec::new();
        if let Ok(dir) = std::env::var("LEGAL_GAMES") {
            let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
            files.sort();
            'outer: for p in files {
                if !p.file_name().unwrap().to_string_lossy().starts_with('w') {
                    continue;
                }
                for line in std::fs::read_to_string(&p).unwrap().lines() {
                    let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else { continue };
                    for t in v["turns"].as_array().into_iter().flatten() {
                        let Some(hx) = t["pos"].as_str() else { continue };
                        let b: Vec<u8> = (0..hx.len()).step_by(2).map(|j| u8::from_str_radix(&hx[j..j + 2], 16).unwrap()).collect();
                        if let Ok(st) = Minions::decode_state(&b) {
                            if rng.gen_bool(0.05) {
                                starts.push(st);
                            }
                        }
                        if starts.len() >= npos {
                            break 'outer;
                        }
                    }
                }
            }
        }
        if let Ok(p) = std::env::var("LEGAL_STUCK") {
            for line in std::fs::read_to_string(&p).unwrap().lines() {
                let v: serde_json::Value = serde_json::from_str(line).unwrap();
                let hx = v["base"].as_str().unwrap();
                let b: Vec<u8> = (0..hx.len()).step_by(2).map(|j| u8::from_str_radix(&hx[j..j + 2], 16).unwrap()).collect();
                starts.push(Minions::decode_state(&b).unwrap());
            }
        }
        while starts.len() < npos {
            starts.push(crate::selfplay::random_opening(22, 1.0884, &mut rng).0);
        }
        // [stage][verdict] counts; unsound counts; agreement with SAT for decided ones
        let mut cnt = [[0u64; 3]; 2];
        let mut sat_yes = [[0u64; 3]; 2];
        let mut unsound = 0u64;
        let mut reasons: std::collections::BTreeMap<String, u64> = Default::default();
        let (mut t_new, mut t_sat, mut n_q) = (0.0f64, 0.0f64, 0u64);
        let (mut t_dis, mut dis) = (0.0f64, [0u64; 3]);
        let nosat = std::env::var("LEGAL_NOSAT").is_ok();
        let mut shown = 0;
        let mut shown_u = 0;
        for (pi, real) in starts.iter().enumerate() {
            if real.winner != 0 {
                continue;
            }
            let st0 = StepState::begin(real, pi as u64);
            let base = st0.base.clone();
            let root = Root::new(&base);
            let mut sat = if nosat { None } else { Some(TurnSat::new(&base)) };
            for _ in 0..walks {
                let mut q = Query::open(&root);
                // variables in the lattice's order
                let order: Vec<(bool, u8)> = st0.enemies.iter().map(|&c| (true, c)).chain(st0.friends.iter().map(|&c| (false, c))).collect();
                for &(is_enemy, c) in &order {
                    let stage = usize::from(!is_enemy);
                    let mut feasible_kids: Vec<Query> = Vec::new();
                    let values: Vec<Query> = if is_enemy {
                        let e = root.enemy_at[c as usize] as usize;
                        let mut v = vec![Fate::Stay, Fate::Kill];
                        if !root.base.effective_persistent_at(c) {
                            v.push(Fate::Unsummon);
                        }
                        v.into_iter()
                            .map(|fv| {
                                let mut k = q.clone();
                                k.fate[e] = fv;
                                k
                            })
                            .collect()
                    } else {
                        let f = root.friend_at[c as usize] as usize;
                        let taken: Vec<u8> = q.dest.iter().filter_map(|d| d.at()).collect();
                        let mut vs: Vec<Query> = root.reach[f]
                            .iter()
                            .map(|d| d.cell)
                            .filter(|cc| !taken.contains(cc))
                            .map(|cc| {
                                let mut k = q.clone();
                                k.dest[f] = DestCommit::At(cc);
                                k
                            })
                            .collect();
                        if !root.base.stats_for(root.base.side, root.friends[f].unit).necromancer {
                            let mut k = q.clone();
                            k.dest[f] = DestCommit::Exiled;
                            vs.push(k);
                        }
                        vs
                    };
                    for k in values {
                        let t0 = std::time::Instant::now();
                        let v = decide(&root, &k);
                        t_new += t0.elapsed().as_secs_f64();
                        let t2 = std::time::Instant::now();
                        let dv = disprove(&root, &k);
                        t_dis += t2.elapsed().as_secs_f64();
                        let t1 = std::time::Instant::now();
                        // LEGAL_NOSAT=1: timing only -- no SAT truth (walks follow accepted kids)
                        let sr = if nosat {
                            if matches!(v, Verdict::Accept(_)) {
                                SatResult::Witness(TurnSpec::empty(), Vec::new())
                            } else {
                                SatResult::Unknown
                            }
                        } else {
                            sat.as_mut().unwrap().complete(&fixes(&root, &k))
                        };
                        let truth = matches!(sr, SatResult::Witness(..));
                        // disprove-only: [false possible, wrong reject, rejects]
                        // a necromancer kill realizes any declaration (the game ends); SAT models complete turns only
                        let won = matches!(&v, Verdict::Accept(p) if p.won);
                        dis[0] += u64::from(dv.is_none() && !truth && !nosat && !won);
                        dis[1] += u64::from(dv.is_some() && truth);
                        dis[2] += u64::from(dv.is_some());
                        if dv.is_none() && !truth && !nosat && !won && std::env::var("LEGAL_DISDIFF").is_ok() {
                            let kind = match &v {
                                Verdict::Accept(p) if p.won => "accept-won".to_string(),
                                Verdict::Accept(_) => "accept".to_string(),
                                Verdict::Reject(r) => format!("reject {r:?}"),
                                Verdict::Undecided(r) => format!("undecided {r:?}"),
                            };
                            eprintln!("DISDIFF {kind}");
                        }
                        if dv.is_some() && truth && shown < 5 {
                            shown += 1;
                            eprintln!("UNSOUND disprove {dv:?} at\n{}\nq {:?}", root.base.render(), k);
                        }
                        let empty_order = Vec::new();
                        let order = match &sr {
                            SatResult::Witness(_, o) => Some(o),
                            _ if std::env::var("LEGAL_SHOW_INF").is_ok() => Some(&empty_order),
                            _ => None,
                        };
                        if let (Verdict::Undecided(Reason::NoPlan(w)), Some(order)) = (&v, order) {
                            if std::env::var("LEGAL_SHOW").is_ok_and(|x| w.contains(x.as_str())) && shown_u < env("LEGAL_SHOW_N", 6) {
                                shown_u += 1;
                                let (lay, _) = layers(&root, &k);
                                let fates: Vec<String> = (0..root.enemies.len())
                                    .filter(|&e| k.fate[e] != Fate::Open)
                                    .map(|e| format!("{}{:?}(L{})", root.enemies[e].cell, k.fate[e], lay[e]))
                                    .collect();
                                let dests: Vec<String> = (0..root.friends.len())
                                    .filter_map(|f| match k.dest[f] {
                                        DestCommit::At(c) => Some(format!("{}->{}", root.friends[f].cell, c)),
                                        DestCommit::Exiled => Some(format!("{}->EXILE", root.friends[f].cell)),
                                        DestCommit::Open => None,
                                    })
                                    .collect();
                                let stays = stay_bb(&root, &k);
                                let (_, ad) = layers(&root, &k);
                                let mut sl = Vec::new();
                                let slots_txt: Vec<String> = targets_of(&root, &k)
                                    .iter()
                                    .map(|&(e, m)| {
                                        relaxed_slots(&root, &k, e, m, ad, stays, None, &mut sl);
                                        format!("{}: {:?}", root.enemies[e].cell, sl.iter().map(|s| format!("{}{:?}@{}={}", root.friends[s.0].cell, root.friends[s.0].unit, s.1, s.2)).collect::<Vec<_>>())
                                    })
                                    .collect();
                                // LEGAL_MUS=1: for an infeasible node, a minimal infeasible subset of its commitments (deletion
                                // over the SAT fixes) -- what actually conflicts
                                let mut mus_txt = String::new();
                                if order.is_empty() && std::env::var("LEGAL_MUS").is_ok() {
                                    if let Some(sat) = sat.as_mut() {
                                        let mut core = fixes(&root, &k);
                                        let mut i = 0;
                                        while i < core.len() {
                                            let mut t = core.clone();
                                            t.remove(i);
                                            if matches!(sat.complete(&t), SatResult::Witness(..)) {
                                                i += 1;
                                            } else {
                                                core = t;
                                            }
                                        }
                                        mus_txt = format!("core {core:?}\n");
                                    }
                                }
                                eprintln!("UNDECIDED {w}\n{}fates {fates:?}\ndests {dests:?}\nslots {slots_txt:#?}\nsat order {order:?}\n{mus_txt}", root.base.render());
                            }
                        }
                        t_sat += t1.elapsed().as_secs_f64();
                        n_q += 1;
                        cnt[stage][v.tag() as usize] += 1;
                        sat_yes[stage][v.tag() as usize] += u64::from(truth);
                        let bad = match &v {
                            Verdict::Accept(p) => !nosat && !replay_ok(&root, &k, p),
                            Verdict::Reject(_) => truth,
                            Verdict::Undecided(_) => false,
                        };
                        match &v {
                            Verdict::Reject(r) => *reasons.entry(format!("reject {}", format!("{r:?}").split('(').next().unwrap())).or_default() += 1,
                            Verdict::Undecided(Reason::NoPlan(w)) => *reasons.entry(format!("undecided {w} (sat {truth})")).or_default() += 1,
                            _ => {}
                        }
                        if bad {
                            unsound += 1;
                            if shown < 5 {
                                shown += 1;
                                eprintln!("UNSOUND {:?} (sat {truth}) at\n{}\nq {:?}", v, root.base.render(), k);
                            }
                        }
                        if truth {
                            feasible_kids.push(k);
                        }
                    }
                    if feasible_kids.is_empty() {
                        break;
                    }
                    q = feasible_kids.swap_remove(rng.gen_range(0..feasible_kids.len()));
                }
            }
        }
        eprintln!("{n_q} nodes from {} turn starts; new {:.1} us/node, SAT {:.1} us/node", starts.len(), 1e6 * t_new / n_q as f64, 1e6 * t_sat / n_q as f64);
        for (st, nm) in ["fates", "moves"].iter().enumerate() {
            let c = cnt[st];
            let tot = c.iter().sum::<u64>().max(1);
            eprintln!(
                "  {nm}: {tot} nodes; accept {} ({:.1}%), reject {} ({:.1}%), undecided {} ({:.1}%; SAT-feasible {})",
                c[0], 100.0 * c[0] as f64 / tot as f64, c[1], 100.0 * c[1] as f64 / tot as f64, c[2], 100.0 * c[2] as f64 / tot as f64, sat_yes[st][2]
            );
        }
        for (r, n) in &reasons {
            eprintln!("  {n:8} {r}");
        }
        eprintln!(
            "disprove only: {:.1} us/node; rejects {}; possible but infeasible {} (necromancer wins excluded); wrong rejects {}",
            1e6 * t_dis / n_q as f64,
            dis[2],
            dis[0],
            dis[1]
        );
        eprintln!("unsound verdicts: {unsound}");
        assert_eq!(dis[1], 0);
        assert_eq!(unsound, 0);
    }
}

#[cfg(test)]
mod water_tests {
    use super::{check, ctx_key, ctx_of, decide, DestCommit, Fate, Query, Root, Verdict};
    use crate::bitboard::bit;
    use crate::game::{MinionsState, PHASE_ATTACK};
    use crate::map::{idx, NEIGHBORS, NO_CELL};
    use crate::sat::{Fix, SatResult, TurnSat};
    use crate::turn::{offset_index, realize, TurnSpec, TARGET_KILL};
    use crate::units::{Unit, NUM_UNITS};

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = 1 + u.0 + NUM_UNITS as u8 * side;
    }

    #[test]
    fn water_ctx_key_isolation_and_legal_sat_realize_parity() {
        // Two maps with IDENTICAL `cells` and `pstate` on the same thread, differing only in `water` / `graveyards`.
        let mut map_water = MinionsState::with_bid(0);
        map_water.cells.fill(0);
        map_water.pstate.fill(0);
        map_water.graveyards = 0;
        map_water.turn = 2;
        map_water.side = 0;
        map_water.phase = PHASE_ATTACK;

        let c_n0 = idx(0, 0);
        let c_n1 = idx(6, 6);
        let c_warg = idx(3, 3);
        let c_wall = idx(4, 3);
        let c_enemy_on_water = idx(4, 3);

        put(&mut map_water, c_n0, 0, Unit::NECROMANCER);
        put(&mut map_water, c_n1, 1, Unit::NECROMANCER);
        put(&mut map_water, c_warg, 0, Unit::WARG);
        // Surround Warg with water on all neighbors.
        let mut ring = 0u128;
        for &nb in &NEIGHBORS[c_warg as usize] {
            if nb != NO_CELL {
                ring |= bit(nb);
            }
        }
        map_water.water = ring;

        let mut map_land = map_water.clone();
        map_land.water = 0;

        let mut map_gy = map_land.clone();
        map_gy.graveyards = bit(idx(2, 2));

        let wit = TurnSpec::empty();
        // M2: ctx_key MUST distinguish identical (cells, pstate) across different water & graveyard masks!
        let k_water = ctx_key(&map_water, &wit);
        let k_land = ctx_key(&map_land, &wit);
        let k_gy = ctx_key(&map_gy, &wit);
        assert_ne!(k_water, k_land, "ctx_key must include base.water");
        assert_ne!(k_land, k_gy, "ctx_key must include base.graveyards");

        // `ctx_of` on the same thread must preserve exact `end.water` (no stale cache hit!).
        let ctx_w = ctx_of(&map_water, &wit).expect("water ctx");
        let ctx_l = ctx_of(&map_land, &wit).expect("land ctx");
        assert_eq!(ctx_w.water, map_water.water);
        assert_eq!(ctx_l.water, 0);

        // Warg trying to step onto c_wall: rejected on map_water, accepted on map_land across legal, SAT, and realize!
        let k_step = offset_index(c_warg, c_wall).unwrap();
        let mut move_spec = TurnSpec::empty();
        move_spec.moves[c_warg as usize] = k_step;

        let root_w = Root::new(&map_water);
        let root_l = Root::new(&map_land);
        let fi_w = root_w.friends.iter().position(|f| f.cell == c_warg).unwrap();
        let fi_l = root_l.friends.iter().position(|f| f.cell == c_warg).unwrap();
        let mut q_w = Query::open(&root_w);
        q_w.dest[fi_w] = DestCommit::At(c_wall);
        let mut q_l = Query::open(&root_l);
        q_l.dest[fi_l] = DestCommit::At(c_wall);

        assert!(matches!(decide(&root_w, &q_w), Verdict::Reject(_)));
        assert!(matches!(decide(&root_l, &q_l), Verdict::Accept(_)));
        assert!(check(&map_water, &move_spec, &[], &[c_warg]).is_some_and(|r| r.is_err()));
        assert!(check(&map_land, &move_spec, &[], &[c_warg]).is_some_and(|r| r.is_ok()));

        let sat_w = TurnSat::new(&map_water).complete(&[Fix::Move {
            cell: c_warg,
            k: k_step,
        }]);
        let sat_l = TurnSat::new(&map_land).complete(&[Fix::Move {
            cell: c_warg,
            k: k_step,
        }]);
        assert!(matches!(sat_w, SatResult::Refuted(_)));
        assert!(matches!(sat_l, SatResult::Witness(..)));

        let r_w = realize(&map_water, &move_spec);
        assert_eq!(r_w.fidelity.done_moves, 0);
        let r_l = realize(&map_land, &move_spec);
        assert_eq!(r_l.fidelity.done_moves, 1);

        // Ground unit on land CAN kill an adjacent enemy flyer standing on water across legal, SAT, and realize!
        let mut atk_state = map_water.clone();
        put(&mut atk_state, c_warg, 0, Unit::SERPENT);
        put(&mut atk_state, c_enemy_on_water, 1, Unit::SKELETON);
        let root_a = Root::new(&atk_state);
        let ei = root_a
            .enemies
            .iter()
            .position(|e| e.cell == c_enemy_on_water)
            .unwrap();
        let mut q_a = Query::open(&root_a);
        q_a.fate[ei] = Fate::Kill;
        assert!(matches!(decide(&root_a, &q_a), Verdict::Accept(_)));
        let sat_a = TurnSat::new(&atk_state).complete(&[Fix::Fate {
            cell: c_enemy_on_water,
            t: TARGET_KILL,
        }]);
        assert!(matches!(sat_a, SatResult::Witness(..)));
    }
}

#[cfg(test)]
mod budget_tests {
    use super::{blocker_assignment, blocker_assignment_in, DestCommit, Fate, Mode, Query, Root, DISPROVE_BLK_BUDGET};
    use crate::bitboard::bit;
    use crate::game::{MinionsState, PHASE_ATTACK};
    use crate::map::{dist, idx, NUM_CELLS};
    use crate::units::{Unit, NUM_UNITS};

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = 1 + u.0 + NUM_UNITS as u8 * side;
    }

    #[test]
    fn blocker_assignment_alts_respects_relaxed_budget() {
        // Construct a board where `ordered()` always fails (2-cycle between E_a and E_b),
        // while the last target E_t (enemy Necromancer, def 7) has few `group()` nodes (< RELAXED_BUDGET)
        // but > RELAXED_BUDGET `alts()` combinations across multi-path Wargs crossing a ringed wall
        // of already-targeted blocker Zombies.
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;

        // 2-cycle for `ordered()` in the bottom-left corner: F_a moves onto E_b to kill E_a,
        // F_b moves onto E_a to kill E_b.
        let c_ea = idx(0, 0);
        let c_eb = idx(1, 0);
        let c_fa = idx(2, 0);
        let c_fb = idx(0, 1);
        put(&mut s, c_ea, 1, Unit::ZOMBIE);
        put(&mut s, c_eb, 1, Unit::ZOMBIE);
        put(&mut s, c_fa, 0, Unit::WARG);
        put(&mut s, c_fb, 0, Unit::WARG);

        // Center target E_t surrounded by a Ring-2 water moat with 4 enemy Zombie bridges.
        let c_et = idx(3, 3);
        put(&mut s, c_et, 1, Unit::NECROMANCER);
        let bridges = [idx(1, 5), idx(2, 5), idx(3, 5), idx(4, 4)];
        for &b in &bridges {
            put(&mut s, b, 1, Unit::ZOMBIE);
        }
        let mut water = 0u128;
        for c in 0..NUM_CELLS as u8 {
            if dist(c, c_et) == 2 && !bridges.contains(&c) {
                water |= bit(c);
            }
        }
        s.water = water;

        // Dedicated Necromancers (committed to stay in place) unsummon each bridge Zombie;
        // Wargs/Serpents cannot unsummon, so `group()` barely branches on the bridge targets.
        let killers = [idx(1, 4), idx(2, 6), idx(3, 6), idx(5, 3)];
        for &k in &killers {
            put(&mut s, k, 0, Unit::NECROMANCER);
        }

        // Committed Serpent on Ring 1 (deals 3 of 7 damage to E_t); Wargs on Ring 3 cross the bridges
        // with multiple minimal blocker sets each to supply the remaining 4 damage.
        let c_serp = idx(3, 2);
        put(&mut s, c_serp, 0, Unit::SERPENT);
        let wargs = [
            idx(0, 4),
            idx(0, 5),
            idx(0, 6),
            idx(1, 6),
            idx(4, 6),
            idx(4, 5),
            idx(5, 5),
            idx(5, 4),
            idx(6, 3),
        ];
        for &w in &wargs {
            put(&mut s, w, 0, Unit::WARG);
        }

        let root = Root::new(&s);
        let mut q = Query::open(&root);
        let ea = root.enemy_at[c_ea as usize] as usize;
        let eb = root.enemy_at[c_eb as usize] as usize;
        let et = root.enemy_at[c_et as usize] as usize;
        q.fate[ea] = Fate::Kill;
        q.fate[eb] = Fate::Kill;
        q.fate[et] = Fate::Kill;
        for &b in &bridges {
            q.fate[root.enemy_at[b as usize] as usize] = Fate::Unsummon;
        }
        q.dest[root.friend_at[c_fa as usize] as usize] = DestCommit::At(c_eb);
        q.dest[root.friend_at[c_fb as usize] as usize] = DestCommit::At(c_ea);
        q.dest[root.friend_at[c_serp as usize] as usize] = DestCommit::At(c_serp);
        for &k in &killers {
            q.dest[root.friend_at[k as usize] as usize] = DestCommit::At(k);
        }

        let mut targets = vec![(ea, Mode::Kill), (eb, Mode::Kill), (et, Mode::Kill)];
        let mut all_dead = bit(c_ea) | bit(c_eb) | bit(c_et);
        for &b in &bridges {
            targets.push((root.enemy_at[b as usize] as usize, Mode::Unsummon));
            all_dead |= bit(b);
        }

        // Every leaf fails `ordered()` due to the E_a <-> E_b cycle and `alts()`/`target()` must
        // stop at RELAXED_BUDGET.
        assert_eq!(blocker_assignment(&root, &q, &targets, all_dead, None, false), None);

        // Tighter `DISPROVE_BLK_BUDGET` also stops cleanly and returns `None`.
        assert_eq!(
            blocker_assignment_in(&root, &q, &targets, all_dead, None, false, DISPROVE_BLK_BUDGET, 0, None),
            None
        );
    }
}

#[cfg(test)]
mod exile_tests {
    use playground_core::Game;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::{check, decide, disprove, DestCommit, Fate, Query, Root, Verdict};
    use crate::bitboard::bit;
    use crate::game::{Minions, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, NEIGHBORS, NO_CELL, N};
    use crate::sat::{Fix, SatResult, TurnSat};
    use crate::selfplay::random_opening;
    use crate::turn::{offset_index, TurnSpec, MOVE_EXILE, TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON};
    use crate::units::{Unit, NUM_UNITS};

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = 1 + u.0 + NUM_UNITS as u8 * side;
    }

    #[test]
    fn disprove_zero_false_rejects_with_exile_fuzz() {
        let mut rng = ChaCha8Rng::seed_from_u64(0xE011_E001);
        let mut checked = 0usize;
        let mut disproved = 0usize;
        let mut accepted = 0usize;

        for g in 0..35u64 {
            let (real, _) = random_opening(16, 1.0884, &mut rng);
            let base = real.canonical();
            if Minions::outcome(&base).is_terminal() {
                continue;
            }
            let root = Root::new(&base);
            if root.friends.is_empty() || root.enemies.is_empty() {
                continue;
            }
            let mut ts = TurnSat::new(&base);
            for _ in 0..10 {
                let mut q = Query::open(&root);
                let mut fixes = Vec::new();
                for (ei, en) in root.enemies.iter().enumerate() {
                    if rng.gen_bool(0.30) {
                        let st = base.stats_for(1 - base.side, en.unit);
                        let choices: Vec<(Fate, u8)> = if st.necromancer {
                            vec![(Fate::Stay, TARGET_STAY)]
                        } else if st.persistent {
                            vec![(Fate::Stay, TARGET_STAY), (Fate::Kill, TARGET_KILL)]
                        } else {
                            vec![
                                (Fate::Stay, TARGET_STAY),
                                (Fate::Kill, TARGET_KILL),
                                (Fate::Unsummon, TARGET_UNSUMMON),
                            ]
                        };
                        let (fate, t) = choices[rng.gen_range(0..choices.len())];
                        q.fate[ei] = fate;
                        fixes.push(Fix::Fate { cell: en.cell, t });
                    }
                }
                for (fi, fr) in root.friends.iter().enumerate() {
                    if rng.gen_bool(0.30) {
                        let can_ex = !base.stats_for(base.side, fr.unit).necromancer;
                        if can_ex && rng.gen_bool(0.45) {
                            q.dest[fi] = DestCommit::Exiled;
                            fixes.push(Fix::Move {
                                cell: fr.cell,
                                k: MOVE_EXILE,
                            });
                        } else if !root.reach[fi].is_empty() {
                            let c = root.reach[fi][rng.gen_range(0..root.reach[fi].len())].cell;
                            if let Some(k) = offset_index(fr.cell, c) {
                                q.dest[fi] = DestCommit::At(c);
                                fixes.push(Fix::Move { cell: fr.cell, k });
                            }
                        }
                    }
                }
                checked += 1;
                if let Some(reason) = disprove(&root, &q) {
                    disproved += 1;
                    let sat = ts.complete(&fixes);
                    assert!(
                        !matches!(sat, SatResult::Witness(..)),
                        "FALSE REJECT on game {g}: reason={reason:?}\n{}\nfixes={fixes:?}",
                        base.render()
                    );
                } else if let Verdict::Accept(plan) = decide(&root, &q) {
                    accepted += 1;
                    let mut cur = base.clone();
                    for mv in &plan.actions {
                        assert!(
                            Minions::is_legal(&cur, mv),
                            "illegal action {mv:?} in decide() plan on game {g}"
                        );
                        cur = Minions::apply(&cur, mv);
                    }
                }
            }
        }
        assert!(checked > 100 && disproved > 10 && accepted > 20);
    }

    fn blank_state() -> MinionsState {
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = 0;
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s
    }

    fn verify_plan(base: &MinionsState, v: Verdict) {
        let Verdict::Accept(plan) = v else {
            panic!("expected Verdict::Accept, got {v:?}");
        };
        let mut cur = base.clone();
        for mv in &plan.actions {
            assert!(Minions::is_legal(&cur, mv), "illegal action {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
    }

    #[test]
    fn schedule_reserves_relay_hex_from_non_exiled_mover() {
        // Relay attacker (Warg at (3,2)) must move onto (4,3), kill enemy Zombie at (5,3), and
        // exile, AFTER Skeleton at (4,3) vacates to (4,4) and BEFORE Zombie at (3,3) moves to (4,3).
        let mut s = blank_state();
        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_warg = idx(3, 2);
        let c_skel = idx(4, 3);
        let c_zom = idx(3, 3);
        let c_vac = idx(4, 4);
        let c_en = idx(5, 3);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_warg, 0, Unit::WARG);
        put(&mut s, c_skel, 0, Unit::SKELETON);
        put(&mut s, c_zom, 0, Unit::ZOMBIE);
        put(&mut s, c_en, 1, Unit::ZOMBIE);
        // Box surrounding neighbors of c_en with water so (4,3) is the ONLY attack hex.
        for &(x, y) in &[(5, 2), (6, 2), (6, 3), (5, 4), (4, 4)] {
            if idx(x, y) != c_vac {
                s.water |= 1u128 << idx(x, y);
            }
        }
        let root = Root::new(&s);
        let mut q = Query::open(&root);
        q.fate[root.enemy_at[c_en as usize] as usize] = Fate::Kill;
        q.fate[root.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        q.dest[root.friend_at[c_skel as usize] as usize] = DestCommit::At(c_vac);
        q.dest[root.friend_at[c_zom as usize] as usize] = DestCommit::At(c_skel);
        q.dest[root.friend_at[c_warg as usize] as usize] = DestCommit::Exiled;
        verify_plan(&s, decide(&root, &q));
    }

    #[test]
    fn assign_stayer_exiles_before_mover_partner() {
        // Two exilable friends share the ONLY attack hex (3,3) adjacent to a 2-def enemy Skeleton at (4,3):
        // Zombie (dmg 1) already stands on (3,3) and Warg (dmg 1) starts at (2,3). Zombie must attack &
        // exile from (3,3) first so Warg can step onto (3,3) and deal the finishing blow.
        let mut s = blank_state();
        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_hex = idx(3, 3);
        let c_warg = idx(2, 3);
        let c_en = idx(4, 3);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_hex, 0, Unit::ZOMBIE);
        put(&mut s, c_warg, 0, Unit::WARG);
        put(&mut s, c_en, 1, Unit::SKELETON);
        for &(x, y) in &[(4, 2), (5, 2), (5, 3), (4, 4), (3, 4)] {
            s.water |= 1u128 << idx(x, y);
        }
        let root = Root::new(&s);
        let mut q = Query::open(&root);
        q.fate[root.enemy_at[c_en as usize] as usize] = Fate::Kill;
        q.fate[root.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        verify_plan(&s, decide(&root, &q));
    }

    #[test]
    fn schedule_allows_exiled_relay_in_two_cycle() {
        // Skeleton at (3,3) must swap via 2-cycle with Zombie at (4,3) so Skeleton reaches (4,3),
        // kills enemy Zombie at (5,3), and exiles while Zombie ends on (3,3).
        let mut s = blank_state();
        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_a = idx(3, 3);
        let c_b = idx(4, 3);
        let c_en = idx(5, 3);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_a, 0, Unit::SKELETON);
        put(&mut s, c_b, 0, Unit::ZOMBIE);
        put(&mut s, c_en, 1, Unit::ZOMBIE);
        for &(x, y) in &[(5, 2), (6, 2), (6, 3), (5, 4), (4, 4)] {
            s.water |= 1u128 << idx(x, y);
        }
        let root = Root::new(&s);
        let mut q = Query::open(&root);
        q.fate[root.enemy_at[c_en as usize] as usize] = Fate::Kill;
        q.fate[root.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        q.dest[root.friend_at[c_b as usize] as usize] = DestCommit::At(c_a);
        q.dest[root.friend_at[c_a as usize] as usize] = DestCommit::Exiled;
        verify_plan(&s, decide(&root, &q));
    }

    #[test]
    fn slots_for_skips_committed_cycle_for_relay() {
        // Committed 2-cycle between (4,3) and (4,4) means neither hex is ever empty; an external
        // Warg at (2,3) must attack enemy Zombie at (5,3) from (5,2) instead of deadlocking on (4,3).
        let mut s = blank_state();
        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_a = idx(4, 3);
        let c_b = idx(4, 4);
        let c_warg = idx(3, 2);
        let c_en = idx(5, 3);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_a, 0, Unit::ZOMBIE);
        put(&mut s, c_b, 0, Unit::ZOMBIE);
        put(&mut s, c_warg, 0, Unit::WARG);
        put(&mut s, c_en, 1, Unit::ZOMBIE);
        let root = Root::new(&s);
        let mut q = Query::open(&root);
        q.fate[root.enemy_at[c_en as usize] as usize] = Fate::Kill;
        q.fate[root.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        q.dest[root.friend_at[c_a as usize] as usize] = DestCommit::At(c_b);
        q.dest[root.friend_at[c_b as usize] as usize] = DestCommit::At(c_a);
        verify_plan(&s, decide(&root, &q));
    }

    #[test]
    fn g1_committed_mover_avoids_cyclic_blocker_set() {
        // Committed mover Warg A at (2,3) -> (4,2) has two 2-step routes:
        //   via E1 at (3,3) (only killed by committed mover B moving onto A's origin (2,3) -> cycle!)
        //   via E2 at (3,2) (killed by free Skeleton C at (3,1)).
        // Both E1 and E2 are committed kills; G1 must pick blocker set {E2} instead of cyclic {E1}.
        let mut s = blank_state();
        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_a = idx(2, 3);
        let c_a_dst = idx(4, 2);
        let c_b = idx(1, 3);
        let c_e1 = idx(3, 3);
        let c_e2 = idx(3, 2);
        let c_c = idx(3, 1);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_a, 0, Unit::WARG);
        put(&mut s, c_b, 0, Unit::SKELETON);
        put(&mut s, c_c, 0, Unit::SKELETON);
        put(&mut s, c_e1, 1, Unit::ZOMBIE);
        put(&mut s, c_e2, 1, Unit::ZOMBIE);
        // Flood detours around (3,3)/(3,2) so A only passes through E1@(3,3) or E2@(3,2),
        // and only B@(2,3) can attack E1@(3,3) (B cannot reach (4,3) or (2,4)).
        for &(x, y) in &[(2, 4), (3, 4), (4, 3), (2, 2)] {
            s.water |= bit(idx(x, y));
        }
        let root = Root::new(&s);
        let mut q = Query::open(&root);
        q.fate[root.enemy_at[c_e1 as usize] as usize] = Fate::Kill;
        q.fate[root.enemy_at[c_e2 as usize] as usize] = Fate::Kill;
        q.fate[root.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        q.dest[root.friend_at[c_a as usize] as usize] = DestCommit::At(c_a_dst);
        q.dest[root.friend_at[c_b as usize] as usize] = DestCommit::At(c_a);
        q.dest[root.friend_at[c_c as usize] as usize] = DestCommit::At(c_c);
        verify_plan(&s, decide(&root, &q));
    }

    #[test]
    fn g2_groups_prefers_zero_blocker_exile_relay_over_blocker_pulling() {
        // Enemy Ghost (def 4) at (3,3) has only one land neighbor (2,3) reachable with 0 blockers
        // by two exilable Serpents (3+3>=4 via relay), while another neighbor (4,3) has a blocker
        // enemy behind which attackers sit. G2 ranks 0-blocker exile relays before blocker-pulling groups.
        let mut s = blank_state();
        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_tgt = idx(3, 3);
        let c_h = idx(2, 3);
        let c_blk = idx(4, 3);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_tgt, 1, Unit::GHOST);
        put(&mut s, c_blk, 1, Unit::SKELETON);
        put(&mut s, idx(1, 3), 0, Unit::SERPENT);
        put(&mut s, idx(2, 2), 0, Unit::SERPENT);
        // Blocker-pulling attackers on the far side of c_blk.
        put(&mut s, idx(5, 3), 0, Unit::WARG);
        put(&mut s, idx(5, 2), 0, Unit::WARG);
        for &nb in &NEIGHBORS[c_tgt as usize] {
            if nb != NO_CELL && nb != c_h && nb != c_blk {
                s.water |= bit(nb);
            }
        }
        let root = Root::new(&s);
        let mut q = Query::open(&root);
        q.fate[root.enemy_at[c_tgt as usize] as usize] = Fate::Kill;
        q.fate[root.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        verify_plan(&s, decide(&root, &q));
    }

    #[test]
    fn g3_cross_target_exilable_promotion_and_dual_exile() {
        // Two enemy Zombies at (4,2) and (4,3) share a single land attack hex (3,3); all other neighbors
        // are water. Exilable Skeleton at (2,3) kills (4,2) from (3,3) and must be promoted to exiled so
        // non-exilable Necromancer at (2,4) can then move onto (3,3) and unsummon (4,3).
        let mut s = blank_state();
        let c_n0 = idx(2, 4);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_h = idx(3, 3);
        let c_e1 = idx(4, 2);
        let c_e2 = idx(4, 3);
        let c_skel = idx(2, 3);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_skel, 0, Unit::SKELETON);
        put(&mut s, c_e1, 1, Unit::ZOMBIE);
        put(&mut s, c_e2, 1, Unit::ZOMBIE);
        for &e in &[c_e1, c_e2] {
            for &nb in &NEIGHBORS[e as usize] {
                if nb != NO_CELL && nb != c_h && nb != c_e1 && nb != c_e2 {
                    s.water |= bit(nb);
                }
            }
        }
        let root = Root::new(&s);
        let mut q = Query::open(&root);
        q.fate[root.enemy_at[c_e1 as usize] as usize] = Fate::Kill;
        q.fate[root.enemy_at[c_e2 as usize] as usize] = Fate::Unsummon;
        q.fate[root.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        verify_plan(&s, decide(&root, &q));
    }

    #[test]
    fn g4_must_vacate_and_non_exilable_step_aside_exiles_bystander() {
        // Exiled Skeleton at (2,3) must move onto (3,3) to kill enemy Zombie at (4,3) and exile.
        // Our Necromancer starts on (3,3) (`must_vacate`), and its only non-water escape hex (3,2)
        // holds an uncommitted exilable Zombie surrounded by water. Fix 4a+4c must vacate Necromancer
        // from (3,3) by exiling the flexible Zombie on (3,2).
        let mut s = blank_state();
        let c_n0 = idx(3, 3);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_skel = idx(2, 3);
        let c_esc = idx(3, 2);
        let c_en = idx(4, 3);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_skel, 0, Unit::SKELETON);
        put(&mut s, c_esc, 0, Unit::ZOMBIE);
        put(&mut s, c_en, 1, Unit::ZOMBIE);
        for &nb in &NEIGHBORS[c_en as usize] {
            if nb != NO_CELL && nb != c_n0 {
                s.water |= bit(nb);
            }
        }
        for &nb in &NEIGHBORS[c_n0 as usize] {
            if nb != NO_CELL && nb != c_en && nb != c_skel && nb != c_esc {
                s.water |= bit(nb);
            }
        }
        for &nb in &NEIGHBORS[c_esc as usize] {
            if nb != NO_CELL && nb != c_n0 && nb != c_skel {
                s.water |= bit(nb);
            }
        }
        let root = Root::new(&s);
        let mut q = Query::open(&root);
        q.fate[root.enemy_at[c_en as usize] as usize] = Fate::Kill;
        q.fate[root.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        q.dest[root.friend_at[c_skel as usize] as usize] = DestCommit::Exiled;
        verify_plan(&s, decide(&root, &q));
    }

    #[test]
    fn g5a_committed_cycle_in_committed_stay_bb_rejects_relay() {
        // Enemy Zombie at (4,3) is walled off so its ONLY non-water neighbors are (3,3) and (3,4),
        // which hold two lumbering Zombies committed to a 2-cycle (3,3)<->(3,4). An external Warg
        // cannot relay through either hex because the atomic cycle leaves neither hex empty.
        let mut s = blank_state();
        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_a = idx(3, 3);
        let c_b = idx(3, 4);
        let c_en = idx(4, 3);
        let c_warg = idx(2, 3);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_a, 0, Unit::ZOMBIE);
        put(&mut s, c_b, 0, Unit::ZOMBIE);
        put(&mut s, c_warg, 0, Unit::WARG);
        put(&mut s, c_en, 1, Unit::ZOMBIE);
        for &nb in &NEIGHBORS[c_en as usize] {
            if nb != NO_CELL && nb != c_a && nb != c_b {
                s.water |= bit(nb);
            }
        }
        let root = Root::new(&s);
        let mut q = Query::open(&root);
        q.fate[root.enemy_at[c_en as usize] as usize] = Fate::Kill;
        q.fate[root.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        q.dest[root.friend_at[c_a as usize] as usize] = DestCommit::At(c_b);
        q.dest[root.friend_at[c_b as usize] as usize] = DestCommit::At(c_a);
        assert!(disprove(&root, &q).is_some(), "G5a: disprove must reject relay onto committed cycle");
        assert!(matches!(decide(&root, &q), Verdict::Reject(_)));
    }

    #[test]
    fn g5b_staying_non_exilable_attacker_stay_h_exclusivity() {
        // Non-exilable Necromancer stands at (3,3) and is the ONLY unit able to unsummon enemy
        // Zombie E1 at (4,2); enemy Zombie E2 at (3,4) is non-adjacent to E1 and to Warg@(2,3),
        // with ALL other neighbors of E1 and E2 flooded with water. Warg at (2,3) could reach
        // (3,3) via relay, but because Necromancer attacks E1 from its origin (3,3), (3,3) is never
        // empty -> UNSAT.
        let mut s = blank_state();
        let c_n0 = idx(3, 3);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_e1 = idx(4, 2);
        let c_e2 = idx(3, 4);
        let c_warg = idx(2, 3);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_warg, 0, Unit::WARG);
        put(&mut s, c_e1, 1, Unit::ZOMBIE);
        put(&mut s, c_e2, 1, Unit::ZOMBIE);
        for &e in &[c_e1, c_e2] {
            for &nb in &NEIGHBORS[e as usize] {
                if nb != NO_CELL && nb != c_n0 && nb != c_e1 && nb != c_e2 {
                    s.water |= bit(nb);
                }
            }
        }
        let root = Root::new(&s);
        let mut q = Query::open(&root);
        q.fate[root.enemy_at[c_e1 as usize] as usize] = Fate::Unsummon;
        q.fate[root.enemy_at[c_e2 as usize] as usize] = Fate::Kill;
        q.fate[root.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        // Cross-check ground truth with SAT and assert disprove + decide both reject.
        let mut ts = TurnSat::new(&s);
        let sat = ts.complete(&[
            Fix::Fate { cell: c_e1, t: TARGET_UNSUMMON },
            Fix::Fate { cell: c_e2, t: TARGET_KILL },
            Fix::Fate { cell: c_n1, t: TARGET_STAY },
        ]);
        assert!(matches!(sat, SatResult::Refuted(_)), "ground truth must be UNSAT");
        assert!(disprove(&root, &q).is_some(), "G5b: stay_h must reject relay onto staying non-exilable hex");
        assert!(matches!(decide(&root, &q), Verdict::Reject(_)));
    }

    #[test]
    fn g5c_relay_hard_ordering_cycle_rejected() {
        // Minimal reproduction of gen520#23:
        // - Committed mover A (Skeleton at (1,3) -> (2,3)) is the ONLY attacker of enemy Zombie E1 at (3,2).
        // - Committed mover B (Skeleton at (2,3) -> (3,3)) vacates (2,3) for A and permanently occupies (3,3).
        // - Exilable relay R (Warg at (3,1)) must pass through E1 at (3,2) to reach (3,3), kill E2 at (4,3),
        //   and exile BEFORE B moves to (3,3).
        // Hard cycle: move(B) -> move(R) -> E1 -> move(A) --soft--> move(B) => UNSAT!
        let mut s = blank_state();
        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_a = idx(1, 3);
        let c_b = idx(2, 3);
        let c_h = idx(3, 3);
        let c_e1 = idx(3, 2);
        let c_e2 = idx(4, 3);
        let c_r = idx(3, 1);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_a, 0, Unit::SKELETON);
        put(&mut s, c_b, 0, Unit::SKELETON);
        put(&mut s, c_r, 0, Unit::WARG);
        put(&mut s, c_e1, 1, Unit::ZOMBIE);
        put(&mut s, c_e2, 1, Unit::ZOMBIE);
        // Flood all other neighbors of E1, E2, and R so:
        // - E1 is only adjacent to (2,3), (3,3), (3,1) (R is on (3,1) and must kill E2 from (3,3)!).
        // - E2 is only adjacent to (3,3).
        // - B at (2,3) is committed to (3,3) (cannot kill E1 because B is needed for E2? Wait: B could hit E1
        //   from (3,3) if E1 is adjacent to (3,3); make B a Zombie (lumbering) so B cannot attack after moving!).
        put(&mut s, c_b, 0, Unit::ZOMBIE);
        // Also ensure R cannot reach (3,3) except through E1@(3,2), and only A@(2,3) can kill E1:
        // make E1 a Skeleton (def 2) so Warg R (dmg 1) cannot solo E1, and A (Skeleton, dmg 3) kills E1!
        put(&mut s, c_e1, 1, Unit::SKELETON);
        for &nb in &NEIGHBORS[c_e2 as usize] {
            if nb != NO_CELL && nb != c_h {
                s.water |= bit(nb);
            }
        }
        for &nb in &NEIGHBORS[c_r as usize] {
            if nb != NO_CELL && nb != c_e1 {
                s.water |= bit(nb);
            }
        }
        for &nb in &NEIGHBORS[c_e1 as usize] {
            if nb != NO_CELL && nb != c_b && nb != c_h && nb != c_r {
                s.water |= bit(nb);
            }
        }
        let root = Root::new(&s);
        let mut q = Query::open(&root);
        q.fate[root.enemy_at[c_e1 as usize] as usize] = Fate::Kill;
        q.fate[root.enemy_at[c_e2 as usize] as usize] = Fate::Kill;
        q.fate[root.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        q.dest[root.friend_at[c_a as usize] as usize] = DestCommit::At(c_b);
        q.dest[root.friend_at[c_b as usize] as usize] = DestCommit::At(c_h);
        let mut ts = TurnSat::new(&s);
        let sat = ts.complete(&[
            Fix::Fate { cell: c_e1, t: TARGET_KILL },
            Fix::Fate { cell: c_e2, t: TARGET_KILL },
            Fix::Fate { cell: c_n1, t: TARGET_STAY },
            Fix::Move { cell: c_a, k: offset_index(c_a, c_b).unwrap() },
            Fix::Move { cell: c_b, k: offset_index(c_b, c_h).unwrap() },
        ]);
        assert!(matches!(sat, SatResult::Refuted(_)), "ground truth must be UNSAT");
        assert!(disprove(&root, &q).is_some(), "G5c: relay hard ordering edge must reject 4-cycle");
        assert!(matches!(decide(&root, &q), Verdict::Reject(_)));
    }

    #[test]
    fn g6a_check_accepts_midturn_necro_win_without_endphase() {
        // Skeleton at (3,2) declared to move to (3,1) can attack enemy Necromancer at (3,3) from
        // its origin before moving (with Serpent at (2,3): 3+5=8>=7) to win mid-turn.
        let mut s = blank_state();
        let c_n0 = idx(0, 0);
        let c_n1 = idx(3, 3);
        let c_skel = idx(3, 2);
        let c_skel_dst = idx(3, 1);
        let c_serp = idx(2, 3);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_skel, 0, Unit::SKELETON);
        put(&mut s, c_serp, 0, Unit::SERPENT);
        let mut spec = TurnSpec::empty();
        spec.targets[c_n1 as usize] = TARGET_KILL;
        spec.moves[c_skel as usize] = offset_index(c_skel, c_skel_dst).unwrap();
        let res = check(&s, &spec, &[c_n1], &[c_skel, c_serp, c_n0]);
        let Some(Ok((_, actions))) = res else {
            panic!("check must accept mid-turn necro kill, got {res:?}");
        };
        let mut cur = s.clone();
        for mv in &actions {
            assert!(Minions::is_legal(&cur, mv), "illegal winning action {mv:?}");
            cur = Minions::apply(&cur, mv);
        }
        assert_eq!(cur.winner, 1, "winning actions must end the game with winner=1");
    }
}

#[cfg(test)]
mod arb_tests {
    use super::{
        check, check_with_end, ctx_of, decide, disprove, disprove_spec, fate_try, DestCommit, Fate,
        FateTryCtx, MoveDisproveCtx, NodeMoveDisproveCtx, Plan, Query, Root, Verdict,
    };
    use crate::bitboard::{bit, has};
    use crate::game::{encode_cell, Minions, MinionsMove, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, N, NEIGHBORS, NO_CELL, NUM_CELLS};
    use crate::sat::{verify as sat_verify, Fix, SatResult, TurnSat};
    use crate::steps::{attack_part, dp_realize_log, exact_realize, Exact};
    use crate::turn::{
        move_dest_opt, offset_index, realize_attack, TurnSpec, MOVE_EXILE, TARGET_KILL,
        TARGET_STAY, TARGET_UNSUMMON,
    };
    use crate::units::{
        RosterRef, Unit, UnitDef, UnitTable, CAT_GOBLIN, CAT_HARPY, CAT_LICH, CAT_WITCH,
        CAT_WRAITH,
    };
    use playground_core::Game;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn blank_with_roster(roster: RosterRef) -> MinionsState {
        let mask = roster.all_buyable_mask();
        let mut s = MinionsState::with_bid(0).with_roster(roster, [mask, mask]);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.graveyards = 0;
        s.water = 0;
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s
    }

    fn put(s: &mut MinionsState, cell: u8, side: u8, unit: Unit) {
        s.cells[cell as usize] = encode_cell(side, unit);
    }

    fn fixes_of(root: &Root, q: &Query) -> Vec<Fix> {
        let mut fx = Vec::new();
        for (ei, &f) in q.fate.iter().enumerate() {
            let t = match f {
                Fate::Open => continue,
                Fate::Stay => TARGET_STAY,
                Fate::Kill => TARGET_KILL,
                Fate::Unsummon => TARGET_UNSUMMON,
            };
            fx.push(Fix::Fate {
                cell: root.enemies[ei].cell,
                t,
            });
        }
        for (fi, &d) in q.dest.iter().enumerate() {
            let o = root.friends[fi].cell;
            let k = match d {
                DestCommit::Open => continue,
                DestCommit::Exiled => MOVE_EXILE,
                DestCommit::At(c) => match offset_index(o, c) {
                    Some(k) => k,
                    None => continue,
                },
            };
            fx.push(Fix::Move { cell: o, k });
        }
        fx
    }

    fn verify_accept_matches_query(root: &Root, q: &Query, plan: &Plan) {
        let mut cur = root.base.clone();
        for mv in &plan.actions {
            assert!(
                Minions::is_legal(&cur, mv),
                "illegal action {mv:?} in accepted arb plan"
            );
            cur = Minions::apply(&cur, mv);
        }
        if !plan.won {
            assert_eq!(cur.winner, 0);
            sat_verify(&root.base, &plan.spec, &plan.actions)
                .unwrap_or_else(|e| panic!("plan replay verification failed: {e}"));
            for (ei, &f) in q.fate.iter().enumerate() {
                let c = root.enemies[ei].cell;
                match f {
                    Fate::Open => {}
                    Fate::Stay => assert_eq!(plan.spec.targets[c as usize], TARGET_STAY),
                    Fate::Kill => assert_eq!(plan.spec.targets[c as usize], TARGET_KILL),
                    Fate::Unsummon => assert_eq!(plan.spec.targets[c as usize], TARGET_UNSUMMON),
                }
            }
            for (fi, &d) in q.dest.iter().enumerate() {
                let o = root.friends[fi].cell;
                match d {
                    DestCommit::Open => {}
                    DestCommit::Exiled => assert_eq!(plan.spec.moves[o as usize], MOVE_EXILE),
                    DestCommit::At(dst) => {
                        let k = plan.spec.moves[o as usize];
                        let got = move_dest_opt(o as usize, k).map(|x| x as u8);
                        assert_eq!(got, Some(dst), "friend {o} committed to {dst}, got {got:?}");
                    }
                }
            }
        } else {
            assert_eq!(cur.winner, 1);
        }
    }

    #[test]
    fn arb_range2_and_range3_sat_parity_fuzz() {
        let s3_r3 = UnitDef::new(6, 2, 3, 3, 3, 3, false, false, false, false);
        let lumb_r3 = UnitDef::new(5, 2, 5, 4, 1, 3, true, false, false, false);
        let fly_r3 = UnitDef::new(6, 2, 2, 3, 2, 3, false, true, false, false);
        let roster = UnitTable::from_slice(&[
            CAT_HARPY,
            CAT_GOBLIN,
            CAT_WITCH,
            CAT_LICH,
            CAT_WRAITH,
            s3_r3,
            lumb_r3,
            fly_r3,
        ]);
        let pool = [
            Unit::ZOMBIE,
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
            Unit::slot(5),
            Unit::slot(6),
            Unit::slot(7),
        ];

        let mut rng = ChaCha8Rng::seed_from_u64(0xA4B2_0001);
        let mut checked = 0usize;
        let mut accepted = 0usize;
        let mut rejected = 0usize;
        let mut mdc_checked = 0usize;

        for board_i in 0..32usize {
            let mut s = blank_with_roster(roster);
            let n = N as u8;
            let c_n0 = idx(0, 0);
            let c_n1 = idx(n - 1, n - 1);
            put(&mut s, c_n0, 0, Unit::NECROMANCER);
            put(&mut s, c_n1, 1, Unit::NECROMANCER);

            // Sprinkle water hexes on half the boards.
            if board_i % 2 == 1 {
                for _ in 0..6 {
                    let wc = rng.gen_range(0..NUM_CELLS as u8);
                    if wc != c_n0 && wc != c_n1 {
                        s.water |= bit(wc);
                    }
                }
            }

            // Cluster 3..=5 friends and 2..=4 enemies in a 5x5 central patch so range 2/3 overlaps.
            let x_lo = 1u8;
            let x_hi = (n - 2).min(5);
            let nf = rng.gen_range(3..=5usize);
            let ne = rng.gen_range(2..=4usize);
            for _ in 0..nf {
                for _ in 0..16 {
                    let c = idx(rng.gen_range(x_lo..=x_hi), rng.gen_range(x_lo..=x_hi));
                    if s.cells[c as usize] == 0 {
                        let u = pool[rng.gen_range(0..pool.len())];
                        if !has(s.water, c) || s.stats_for(0, u).flying {
                            put(&mut s, c, 0, u);
                            break;
                        }
                    }
                }
            }
            for _ in 0..ne {
                for _ in 0..16 {
                    let c = idx(rng.gen_range(x_lo..=x_hi), rng.gen_range(x_lo..=x_hi));
                    if s.cells[c as usize] == 0 {
                        let u = pool[rng.gen_range(0..pool.len())];
                        if !has(s.water, c) || s.stats_for(1, u).flying {
                            put(&mut s, c, 1, u);
                            break;
                        }
                    }
                }
            }

            let root = Root::new(&s);
            assert!(root.max_friend_range >= 1);
            let mut ts = TurnSat::new(&s);
            for qi in 0..12usize {
                let mut q = Query::open(&root);
                let all_fates_decided = qi >= 6;
                for ei in 0..root.enemies.len() {
                    let eu = root.enemies[ei].unit;
                    if root.base.stats_for(1 - root.base.side, eu).necromancer {
                        q.fate[ei] = Fate::Stay;
                        continue;
                    }
                    if all_fates_decided {
                        q.fate[ei] = match rng.gen_range(0..4) {
                            0 => Fate::Kill,
                            1 if !root.base.stats_for(1 - root.base.side, eu).persistent => Fate::Unsummon,
                            _ => Fate::Stay,
                        };
                    } else {
                        q.fate[ei] = match rng.gen_range(0..5) {
                            0 => Fate::Kill,
                            1 if !root.base.stats_for(1 - root.base.side, eu).persistent => Fate::Unsummon,
                            2 => Fate::Stay,
                            _ => Fate::Open,
                        };
                    }
                }
                // Commit 0..=2 friend destinations.
                let n_comm = rng.gen_range(0..=2.min(root.friends.len()));
                for _ in 0..n_comm {
                    let fi = rng.gen_range(0..root.friends.len());
                    if rng.gen_bool(0.2)
                        && !root.base.stats_for(root.base.side, root.friends[fi].unit).necromancer
                    {
                        q.dest[fi] = DestCommit::Exiled;
                    } else {
                        let di = rng.gen_range(0..root.reach[fi].len());
                        q.dest[fi] = DestCommit::At(root.reach[fi][di].cell);
                    }
                }

                let fixes = fixes_of(&root, &q);
                let sat = ts.complete(&fixes);
                let dis = disprove(&root, &q);
                let dec = decide(&root, &q);
                checked += 1;

                if let Some(reason) = dis {
                    assert!(
                        !matches!(sat, SatResult::Witness(..)),
                        "WRONG DISPROOF ({reason:?}) on board {board_i} q={qi}"
                    );
                }
                match dec {
                    Verdict::Accept(ref plan) => {
                        verify_accept_matches_query(&root, &q, plan);
                        assert!(
                            !matches!(sat, SatResult::Refuted(_)),
                            "UNSOUND ACCEPT on board {board_i} q={qi}"
                        );
                        accepted += 1;
                    }
                    Verdict::Reject(ref reason) => {
                        assert!(
                            !matches!(sat, SatResult::Witness(..)),
                            "WRONG REJECT ({reason:?}) on board {board_i} q={qi}"
                        );
                        rejected += 1;
                    }
                    Verdict::Undecided(_) => {}
                }

                // Exercise MoveDisproveCtx on all-fates-decided queries!
                if all_fates_decided {
                    let fated: Vec<u8> = root.enemies.iter().map(|e| e.cell).collect();
                    let mut spec = TurnSpec::empty();
                    for (ei, &f) in q.fate.iter().enumerate() {
                        spec.targets[root.enemies[ei].cell as usize] = match f {
                            Fate::Kill => TARGET_KILL,
                            Fate::Unsummon => TARGET_UNSUMMON,
                            _ => TARGET_STAY,
                        };
                    }
                    let mut decided_before = Vec::new();
                    let mut target_f = None;
                    for (fi, &d) in q.dest.iter().enumerate() {
                        let fc = root.friends[fi].cell;
                        match d {
                            DestCommit::Open => {
                                if target_f.is_none() {
                                    target_f = Some(fi);
                                }
                            }
                            DestCommit::Exiled => {
                                spec.moves[fc as usize] = MOVE_EXILE;
                                decided_before.push(fc);
                            }
                            DestCommit::At(dst) => {
                                if let Some(k) = offset_index(fc, dst) {
                                    spec.moves[fc as usize] = k;
                                    decided_before.push(fc);
                                }
                            }
                        }
                    }
                    if let Some(fi) = target_f {
                        let fc = root.friends[fi].cell;
                        let mut ctx = MoveDisproveCtx::new(&s, &spec, &fated, &decided_before, fc);
                        let mut cands: Vec<u8> = root.reach[fi]
                            .iter()
                            .filter_map(|d| offset_index(fc, d.cell))
                            .collect();
                        if !s.stats_for(s.side, root.friends[fi].unit).necromancer {
                            cands.push(MOVE_EXILE);
                        }
                        for (ci, &k) in cands.iter().enumerate() {
                            let more = ci + 1 < cands.len();
                            if let Some(r) = ctx.disprove_move(k, more) {
                                let mut fx2 = fixes.clone();
                                fx2.push(Fix::Move { cell: fc, k });
                                let sat2 = ts.complete(&fx2);
                                assert!(
                                    !matches!(sat2, SatResult::Witness(..)),
                                    "MoveDisproveCtx WRONG REJECT ({r:?}) for cell {fc} k={k}"
                                );
                            }
                            mdc_checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked >= 300);
        assert!(accepted > 20, "expected >=20 accepted ranged queries, got {accepted}");
        assert!(rejected > 20, "expected >=20 rejected ranged queries, got {rejected}");
        assert!(mdc_checked > 100);

        // Also test `fate_try` directly for a range-3 unit killing from distance 3 without moving
        // and moving into distance 3.
        let mut s = blank_with_roster(roster);
        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_arch = idx(1, 2);
        let c_tgt = idx(4, 2); // dist = 3 from (1,2)
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_arch, 0, Unit::slot(5)); // s3_r3 (atk=3, range=3)
        put(&mut s, c_tgt, 1, Unit::ZOMBIE); // def=1
        let idle = TurnSpec::empty();
        let (w2, end2) = fate_try(&idle, &s, c_tgt, TARGET_KILL)
            .expect("fate_try must kill dist-3 enemy with range-3 archer");
        assert_eq!(w2.targets[c_tgt as usize], TARGET_KILL);
        assert!(end2.piece_at(c_tgt).is_none());
    }

    #[test]
    fn arb_multi_unsummon_exilable_and_persistent_parity() {
        let ex_uns = UnitDef::new_unsummon(4, 1, 2, 2, 1, false, false, false, false);
        let rng_uns = UnitDef::new_unsummon(5, 1, 2, 2, 2, false, true, false, false);
        let pers_tank = UnitDef::new(5, 2, 2, 3, 1, 1, false, false, true, false);
        let roster = UnitTable::from_slice(&[ex_uns, rng_uns, pers_tank]);

        // Case 1: Exilable `*` unit moves onto the ONLY dry neighbor of enemy Zombie,
        // unsummons it, and exiles so our Necromancer can claim that exact hex!
        let mut s = blank_with_roster(roster);
        let c_n0 = idx(2, 3);
        let c_h = idx(3, 3);
        let c_en = idx(4, 3);
        let c_u = idx(2, 4); // ex_uns (s2, r1, *) can reach c_h=(3,3) in 2 steps (via (2,3)->(3,3) or (3,4)->(3,3))
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_u, 0, Unit::slot(0));
        put(&mut s, c_en, 1, Unit::ZOMBIE);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        for &nb in &NEIGHBORS[c_en as usize] {
            if nb != NO_CELL && nb != c_h {
                s.water |= bit(nb);
            }
        }
        let root = Root::new(&s);
        let mut q = Query::open(&root);
        q.fate[root.enemy_at[c_en as usize] as usize] = Fate::Unsummon;
        q.fate[root.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        q.dest[root.friend_at[c_n0 as usize] as usize] = DestCommit::At(c_h);
        q.dest[root.friend_at[c_u as usize] as usize] = DestCommit::Exiled;

        let mut ts = TurnSat::new(&s);
        let sat = ts.complete(&fixes_of(&root, &q));
        assert!(matches!(sat, SatResult::Witness(..)), "SAT must accept exilable * relay unsummon");
        let dec = decide(&root, &q);
        let Verdict::Accept(plan) = dec else {
            panic!("legal::decide must accept exilable * relay unsummon, got {dec:?}");
        };
        verify_accept_matches_query(&root, &q, &plan);
        assert!(
            attack_part(&s, &plan.spec).is_some(),
            "steps::attack_part must realize exilable * relay unsummon"
        );
        let r = realize_attack(&s, &plan.spec);
        assert_eq!(r.spec.targets[c_en as usize], TARGET_UNSUMMON);
        assert_eq!(r.next.reinforcements[1][0], s.reinforcements[1][0] + 1);

        // Case 2: 3 `*` units (Necro + ex_uns + rng_uns) vs persistent tank (def=3, needs 3x 1-dmg)
        // plus non-persistent Zombie (needs 1 `*` unsummon):
        // - Killing persistent tank alone (3 `*` units -> 1+1+1 = 3 dmg): ACCEPT!
        // - Killing persistent tank AND unsummoning Zombie simultaneously (needs 4 attacks, only 3 units): REJECT!
        let mut s2 = blank_with_roster(roster);
        let c_tank = idx(3, 3);
        let c_z = idx(3, 4);
        let c_f0 = idx(2, 3); // Necromancer adj to c_tank
        let c_f1 = idx(4, 3); // ex_uns adj to c_tank & c_z
        let c_f2 = idx(2, 5); // rng_uns (range 2, fly) within dist 2 of c_tank & c_z
        put(&mut s2, c_f0, 0, Unit::NECROMANCER);
        put(&mut s2, c_f1, 0, Unit::slot(0));
        put(&mut s2, c_f2, 0, Unit::slot(1));
        put(&mut s2, c_tank, 1, Unit::slot(2));
        put(&mut s2, c_z, 1, Unit::ZOMBIE);
        put(&mut s2, c_n1, 1, Unit::NECROMANCER);

        let root2 = Root::new(&s2);
        let mut ts2 = TurnSat::new(&s2);

        let mut q_ok = Query::open(&root2);
        q_ok.fate[root2.enemy_at[c_tank as usize] as usize] = Fate::Kill;
        q_ok.fate[root2.enemy_at[c_z as usize] as usize] = Fate::Stay;
        q_ok.fate[root2.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        assert!(matches!(ts2.complete(&fixes_of(&root2, &q_ok)), SatResult::Witness(..)));
        let Verdict::Accept(plan_ok) = decide(&root2, &q_ok) else {
            panic!("3 `*` units must kill def-3 persistent tank");
        };
        verify_accept_matches_query(&root2, &q_ok, &plan_ok);
        let mut dp_log = Vec::new();
        assert!(
            dp_realize_log(&s2, &plan_ok.spec, &mut dp_log).is_some(),
            "dp_realize_log must realize 3x `*` kill on persistent def-3 tank"
        );

        let mut q_bad = q_ok.clone();
        q_bad.fate[root2.enemy_at[c_z as usize] as usize] = Fate::Unsummon;
        assert!(matches!(ts2.complete(&fixes_of(&root2, &q_bad)), SatResult::Refuted(_)));
        assert!(disprove(&root2, &q_bad).is_some(), "3 `*` units cannot both deal 3 dmg and unsummon");
        assert!(matches!(decide(&root2, &q_bad), Verdict::Reject(_)));
    }

    #[test]
    fn arb_high_defense_five_bit_damage_parity() {
        let boss = UnitDef::new(12, 6, 2, 20, 1, 1, false, false, true, false);
        let hitter7 = UnitDef::new(6, 2, 7, 3, 2, 2, false, true, false, false);
        let hitter5 = UnitDef::new(5, 2, 5, 3, 2, 2, false, false, false, false);
        let hitter4 = UnitDef::new(4, 2, 4, 3, 2, 3, false, false, false, false);
        let roster = UnitTable::from_slice(&[boss, hitter7, hitter5, hitter4]);

        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_boss = idx(3, 3);

        // 19 damage (7 + 5 + 4 + 3 = impossible when only 7 + 5 + 4 + 1(necro? keep necro far)) -> 7 + 5 + 4 = 16 < 20 -> REJECT!
        // With 7 + 5 + 4 + 4 = 20 damage -> ACCEPT!
        let mut s_16 = blank_with_roster(roster);
        put(&mut s_16, c_n0, 0, Unit::NECROMANCER);
        put(&mut s_16, c_n1, 1, Unit::NECROMANCER);
        put(&mut s_16, c_boss, 1, Unit::slot(0));
        put(&mut s_16, idx(1, 3), 0, Unit::slot(1)); // 7 dmg, r2
        put(&mut s_16, idx(2, 4), 0, Unit::slot(2)); // 5 dmg, r2
        put(&mut s_16, idx(5, 2), 0, Unit::slot(3)); // 4 dmg, r3

        let root_16 = Root::new(&s_16);
        let mut q_16 = Query::open(&root_16);
        q_16.fate[root_16.enemy_at[c_boss as usize] as usize] = Fate::Kill;
        q_16.fate[root_16.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        let mut ts_16 = TurnSat::new(&s_16);
        assert!(matches!(ts_16.complete(&fixes_of(&root_16, &q_16)), SatResult::Refuted(_)));
        assert!(disprove(&root_16, &q_16).is_some());
        assert!(matches!(decide(&root_16, &q_16), Verdict::Reject(_)));

        // Add one more 4-dmg r3 unit -> 7 + 5 + 4 + 4 = 20 >= 20 -> ACCEPT!
        let mut s_20 = s_16.clone();
        put(&mut s_20, idx(5, 3), 0, Unit::slot(3)); // 4 dmg, r3
        let root_20 = Root::new(&s_20);
        let mut q_20 = Query::open(&root_20);
        q_20.fate[root_20.enemy_at[c_boss as usize] as usize] = Fate::Kill;
        q_20.fate[root_20.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        let mut ts_20 = TurnSat::new(&s_20);
        assert!(matches!(ts_20.complete(&fixes_of(&root_20, &q_20)), SatResult::Witness(..)));
        let Verdict::Accept(plan_20) = decide(&root_20, &q_20) else {
            panic!("20 damage must kill def-20 boss");
        };
        verify_accept_matches_query(&root_20, &q_20, &plan_20);
        let mut dp_log = Vec::new();
        assert!(
            dp_realize_log(&s_20, &plan_20.spec, &mut dp_log).is_some(),
            "dp_realize_log must kill def-20 boss via 5-bit damage"
        );
    }

    #[test]
    fn arb_cross_roster_cache_soundness() {
        let weak_r1 = UnitDef::new(3, 1, 1, 2, 1, 1, true, false, false, false);
        let strong_r3 = UnitDef::new(5, 2, 5, 2, 1, 3, true, false, false, false);
        let roster_a = UnitTable::from_slice(&[weak_r1]);
        let roster_b = UnitTable::from_slice(&[strong_r3]);

        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_f = idx(1, 2);
        let c_e = idx(4, 2); // dist = 3 from c_f

        let mut sa = blank_with_roster(roster_a);
        put(&mut sa, c_n0, 0, Unit::NECROMANCER);
        put(&mut sa, c_n1, 1, Unit::NECROMANCER);
        put(&mut sa, c_f, 0, Unit::slot(0));
        put(&mut sa, c_e, 1, Unit::ZOMBIE);

        let mut sb = sa.clone();
        sb.roster = roster_b;
        sb.avail = [roster_b.all_buyable_mask(); 2];
        assert_eq!(sa.cells, sb.cells);
        assert_eq!(sa.pstate, sb.pstate);

        let mut spec = TurnSpec::empty();
        spec.targets[c_e as usize] = TARGET_KILL;
        spec.targets[c_n1 as usize] = TARGET_STAY;

        // Query A (must reject), then B (must accept!), then A again (must reject!).
        assert!(disprove_spec(&sa, &spec, &[c_e, c_n1], &[]).is_some());
        assert!(matches!(check(&sa, &spec, &[c_e, c_n1], &[]), Some(Err(_))));

        assert!(disprove_spec(&sb, &spec, &[c_e, c_n1], &[]).is_none());
        let Some(Ok((wit_b, _))) = check(&sb, &spec, &[c_e, c_n1], &[]) else {
            panic!("roster B (range 3) must accept dist-3 kill even after roster A cached root");
        };
        let end_b = ctx_of(&sb, &wit_b).expect("ctx_of must succeed for roster B");
        assert!(end_b.piece_at(c_e).is_none());
        // `ctx_of` on roster A with the exact same `wit_b` must NOT return roster B's cached end state!
        assert!(
            ctx_of(&sa, &wit_b).is_none(),
            "ctx_of must not leak roster B's cached MinionsState into roster A"
        );
        assert!(matches!(check(&sa, &spec, &[c_e, c_n1], &[]), Some(Err(_))));
    }

    #[test]
    fn node_move_disprove_ctx_and_atk_blk_cert_soundness_parity() {
        // Diverse arb24 roster exercising range 1..=3, flying, lumbering, unsummon, persistent, and water.
        let s3_r3 = UnitDef::new(6, 2, 3, 2, 3, 3, false, false, false, false);
        let fly_r2 = UnitDef::new(5, 2, 2, 2, 3, 2, false, true, false, false);
        let lumb_r2 = UnitDef::new(4, 1, 3, 3, 1, 2, true, false, false, false);
        let uns_fly = UnitDef::new_unsummon(5, 1, 2, 2, 2, false, true, false, false);
        let pers_tank = UnitDef::new(6, 2, 2, 4, 1, 1, false, false, true, false);
        let roster = UnitTable::from_slice(&[s3_r3, fly_r2, lumb_r2, uns_fly, pers_tank]);
        let unit_pool = [
            Unit::ZOMBIE,
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
        ];

        let mut rng = ChaCha8Rng::seed_from_u64(0xC303_D15B_A11Eu64);
        let mut node_checked = 0usize;
        let mut node_rejected = 0usize;
        let mut atk_cert_hits = 0usize;
        let mut blk_cert_hits = 0usize;
        let mut exile_checked = 0usize;
        let mut end_checked = 0usize;

        for pos_idx in 0..32usize {
            let mut s = blank_with_roster(roster);
            let mut used = [false; NUM_CELLS];
            let n0 = idx(0, 0);
            let n1 = idx(N as u8 - 1, N as u8 - 1);
            put(&mut s, n0, 0, Unit::NECROMANCER);
            put(&mut s, n1, 1, Unit::NECROMANCER);
            used[n0 as usize] = true;
            used[n1 as usize] = true;

            // Scatter 2..=4 water cells in the center.
            let mut w_cnt = 0;
            while w_cnt < 2 + (pos_idx % 3) {
                let c = rng.gen_range(0..NUM_CELLS) as u8;
                if !used[c as usize] {
                    s.water |= bit(c);
                    used[c as usize] = true;
                    w_cnt += 1;
                }
            }

            // Place 3..=5 friendly units and 2..=4 enemy units in a tight central cluster so combat/blockers occur.
            let mid = (N / 2) as u8;
            let pick_near = |rng: &mut ChaCha8Rng, used: &mut [bool; NUM_CELLS]| -> u8 {
                for _ in 0..200 {
                    let dx = rng.gen_range(0..5u8);
                    let dy = rng.gen_range(0..5u8);
                    let x = mid.saturating_sub(2).saturating_add(dx).min(N as u8 - 1);
                    let y = mid.saturating_sub(2).saturating_add(dy).min(N as u8 - 1);
                    let c = idx(x, y);
                    if !used[c as usize] {
                        used[c as usize] = true;
                        return c;
                    }
                }
                panic!("failed to pick free cluster cell");
            };

            let nf_extra = 3 + (pos_idx % 3);
            for _ in 0..nf_extra {
                let c = pick_near(&mut rng, &mut used);
                let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                put(&mut s, c, 0, u);
            }
            let ne_extra = 2 + (pos_idx % 3);
            for _ in 0..ne_extra {
                let c = pick_near(&mut rng, &mut used);
                let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                put(&mut s, c, 1, u);
            }

            let root = Root::new(&s);
            let fated: Vec<u8> = root.enemies.iter().map(|e| e.cell).collect();

            let mut ts = TurnSat::new(&s);
            for q_idx in 0..8usize {
                let mut q = Query::open(&root);
                let mut spec = TurnSpec::empty();
                for (ei, en) in root.enemies.iter().enumerate() {
                    let fate = if en.cell == n1 {
                        Fate::Stay
                    } else if q_idx == 0 {
                        // Exercise targets.is_empty() fast path including d == c!
                        Fate::Stay
                    } else {
                        match rng.gen_range(0..4u8) {
                            0 => Fate::Kill,
                            1 if !s.stats_for(1 - s.side, en.unit).persistent => Fate::Unsummon,
                            _ => Fate::Stay,
                        }
                    };
                    q.fate[ei] = fate;
                    spec.targets[en.cell as usize] = match fate {
                        Fate::Kill => TARGET_KILL,
                        Fate::Unsummon => TARGET_UNSUMMON,
                        _ => TARGET_STAY,
                    };
                }
                // Commit 0..=2 friends before running NodeMoveDisproveCtx on all remaining undecided friends.
                let mut decided_before = Vec::new();
                let mut taken_dst = [false; NUM_CELLS];
                let n_pre = rng.gen_range(0..=2usize).min(root.friends.len().saturating_sub(1));
                for fi in 0..n_pre {
                    let fc = root.friends[fi].cell;
                    let di = rng.gen_range(0..root.reach[fi].len());
                    let dst = root.reach[fi][di].cell;
                    if !taken_dst[dst as usize] {
                        if let Some(k) = offset_index(fc, dst) {
                            taken_dst[dst as usize] = true;
                            q.dest[fi] = DestCommit::At(dst);
                            spec.moves[fc as usize] = k;
                            decided_before.push(fc);
                        }
                    }
                }

                // Also verify check_with_end matches decide().
                if let Some(Ok((w_end, acts_end, end_opt))) =
                    check_with_end(&s, &spec, &fated, &decided_before)
                {
                    if let Some(end_st) = end_opt {
                        let mut rep = s.clone();
                        for mv in &acts_end[..acts_end.len() - 1] {
                            assert!(Minions::is_legal(&rep, mv));
                            rep = Minions::apply(&rep, mv);
                        }
                        assert_eq!(rep, end_st);
                        let _ = w_end;
                        end_checked += 1;
                    }
                }

                let base_fixes = fixes_of(&root, &q);
                let mut node_ctx = NodeMoveDisproveCtx::new(&s, &spec, &fated, &decided_before);
                for fi in 0..root.friends.len() {
                    if q.dest[fi] != DestCommit::Open {
                        continue;
                    }
                    let fc = root.friends[fi].cell;
                    let mut cands: Vec<u8> = root.reach[fi]
                        .iter()
                        .filter_map(|d| offset_index(fc, d.cell))
                        .collect();
                    if !s.stats_for(s.side, root.friends[fi].unit).necromancer {
                        cands.push(MOVE_EXILE);
                    }
                    let mut cell_ctx = node_ctx.for_cell(fc);
                    let mut single_ctx =
                        MoveDisproveCtx::new(&s, &spec, &fated, &decided_before, fc);
                    for (ci, &k) in cands.iter().enumerate() {
                        let more = ci + 1 < cands.len();
                        if k == MOVE_EXILE {
                            exile_checked += 1;
                        }
                        let r_node = cell_ctx.disprove_move(k, more);
                        let r_single = single_ctx.disprove_move(k, more);
                        if cell_ctx.atk_cert.is_some() {
                            atk_cert_hits += 1;
                        }
                        if cell_ctx.cert.is_some() {
                            blk_cert_hits += 1;
                        }
                        node_checked += 1;
                        if r_node.is_some() || r_single.is_some() {
                            let mut fx2 = base_fixes.clone();
                            fx2.push(Fix::Move { cell: fc, k });
                            let sat2 = ts.complete(&fx2);
                            if let Some(ref r) = r_node {
                                node_rejected += 1;
                                assert!(
                                    !matches!(sat2, SatResult::Witness(..)),
                                    "NodeMoveDisproveCtx WRONG REJECT ({r:?}) cell={fc} k={k}"
                                );
                            }
                            if let Some(ref r) = r_single {
                                assert!(
                                    !matches!(sat2, SatResult::Witness(..)),
                                    "MoveDisproveCtx WRONG REJECT ({r:?}) cell={fc} k={k}"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(node_checked >= 500, "checked={node_checked}");
        assert!(node_rejected >= 30, "rejected={node_rejected}");
        assert!(atk_cert_hits > 0, "expected AtkCert hits > 0");
        assert!(blk_cert_hits > 0, "expected BlkCert hits > 0");
        assert!(exile_checked > 50, "expected exile checks > 50");
        assert!(end_checked > 20, "expected check_exile_with_end hits > 20");
    }

    #[test]
    fn fate_try_and_fate_try_ctx_parity_and_soundness() {
        let s3_r3 = UnitDef::new(6, 2, 3, 2, 3, 3, false, false, false, false);
        let fly_r2 = UnitDef::new(5, 2, 2, 2, 3, 2, false, true, false, false);
        let lumb_r2 = UnitDef::new(4, 1, 3, 3, 1, 2, true, false, false, false);
        let uns_r2 = UnitDef::new_unsummon(5, 1, 2, 2, 2, false, true, false, false);
        let pers_tank = UnitDef::new(6, 2, 2, 4, 1, 1, false, false, true, false);
        let roster = UnitTable::from_slice(&[s3_r3, fly_r2, lumb_r2, uns_r2, pers_tank]);
        let unit_pool = [
            Unit::ZOMBIE,
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
        ];

        let mut rng = ChaCha8Rng::seed_from_u64(0xFA7E_7841_C701u64);
        let mut total_calls = 0usize;
        let mut total_hits = 0usize;
        let mut kill_hits = 0usize;
        let mut uns_hits = 0usize;

        for pos_idx in 0..48usize {
            let mut s = blank_with_roster(roster);
            let mut used = [false; NUM_CELLS];
            let n0 = idx(0, 0);
            let n1 = idx(N as u8 - 1, N as u8 - 1);
            put(&mut s, n0, 0, Unit::NECROMANCER);
            put(&mut s, n1, 1, Unit::NECROMANCER);
            used[n0 as usize] = true;
            used[n1 as usize] = true;

            for _ in 0..3 {
                let c = rng.gen_range(0..NUM_CELLS) as u8;
                if !used[c as usize] {
                    s.water |= bit(c);
                    used[c as usize] = true;
                }
            }
            let mid = (N / 2) as u8;
            let pick = |rng: &mut ChaCha8Rng, used: &mut [bool; NUM_CELLS]| -> u8 {
                for _ in 0..200 {
                    let x = mid.saturating_sub(3).saturating_add(rng.gen_range(0..7u8)).min(N as u8 - 1);
                    let y = mid.saturating_sub(3).saturating_add(rng.gen_range(0..7u8)).min(N as u8 - 1);
                    let c = idx(x, y);
                    if !used[c as usize] {
                        used[c as usize] = true;
                        return c;
                    }
                }
                panic!("failed to pick free cell");
            };
            let mut friends = Vec::new();
            for _ in 0..(3 + (pos_idx % 4)) {
                let c = pick(&mut rng, &mut used);
                let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                put(&mut s, c, 0, u);
                friends.push(c);
            }
            let mut enemies = Vec::new();
            for _ in 0..(2 + (pos_idx % 4)) {
                let c = pick(&mut rng, &mut used);
                let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                put(&mut s, c, 1, u);
                enemies.push(c);
            }
            let mut wit = TurnSpec::empty();
            for &fc in &friends {
                wit.moves[fc as usize] = 0;
            }
            wit.moves[n0 as usize] = 0;
            for &ec in &enemies {
                wit.targets[ec as usize] = TARGET_STAY;
            }
            wit.targets[n1 as usize] = TARGET_STAY;

            let ctx = FateTryCtx::new(&wit, &s);
            let mut ts = TurnSat::new(&s);

            for &ec in &enemies {
                for &v in &[TARGET_STAY, TARGET_KILL, TARGET_UNSUMMON] {
                    total_calls += 1;
                    let r_standalone = fate_try(&wit, &s, ec, v);
                    let r_ctx = ctx.fate_try(&wit, &s, ec, v);
                    assert_eq!(
                        r_standalone, r_ctx,
                        "fate_try vs FateTryCtx mismatch at pos={pos_idx} ec={ec} v={v}"
                    );
                    if let Some((w2, s2)) = r_ctx {
                        total_hits += 1;
                        assert_eq!(w2.targets[ec as usize], v);
                        assert_eq!(s2.winner, 0);
                        if v == TARGET_STAY {
                            assert!(s2.piece_at(ec).is_some());
                        } else {
                            assert!(s2.piece_at(ec).is_none());
                            if v == TARGET_KILL {
                                kill_hits += 1;
                            } else {
                                uns_hits += 1;
                            }
                            let sat = ts.complete(&[Fix::Fate { cell: ec, t: v }]);
                            assert!(
                                matches!(sat, SatResult::Witness(..)),
                                "fate_try accepted infeasible fate at pos={pos_idx} ec={ec} v={v}"
                            );
                        }
                    }
                }
            }
        }
        assert!(total_calls >= 300);
        assert!(total_hits >= 100);
        assert!(kill_hits >= 25, "kill_hits={kill_hits}");
        assert!(uns_hits >= 5, "uns_hits={uns_hits}");
    }

    #[test]
    fn kw_multi_attack_scripted_edge_cases() {
        let wight = UnitDef::new(4, 1, 5, 3, 2, 2, true, false, false, false).with_keywords(true, false);
        let sorcerer = UnitDef::new_unsummon_k(5, 2, 2, 3, 2, 1, false, false, true, false, true);
        let flurry_blink = UnitDef::new(5, 2, 4, 2, 1, 1, false, false, false, false).with_keywords(true, true);
        let hitter3 = UnitDef::new(4, 1, 3, 2, 2, 1, false, false, false, false);
        let hp5 = UnitDef::new(5, 1, 1, 5, 1, 1, false, false, false, false);
        let hp3 = UnitDef::new(3, 1, 1, 3, 1, 1, false, false, false, false);
        let pers2 = UnitDef::new(4, 2, 5, 2, 1, 1, false, true, true, false);
        let roster = UnitTable::from_slice(&[wight, sorcerer, flurry_blink, hitter3, hp5, hp3, pers2]);

        // 1. Sorcerer (`**`) killing a 2-HP persistent Skeleton via `schedule` (2 Attack moves)
        //    and `fate_try` / `FateTryCtx`!
        let mut s = blank_with_roster(roster);
        let c_n0 = idx(0, 0);
        let c_n1 = idx(N as u8 - 1, N as u8 - 1);
        let c_sorc = idx(2, 2);
        let c_skel = idx(3, 2);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_sorc, 0, Unit::slot(1)); // sorcerer `**`
        put(&mut s, c_skel, 1, Unit::slot(6)); // pers2 (def=2, persistent)
        let root = Root::new(&s);
        let mut q = Query::open(&root);
        q.fate[root.enemy_at[c_skel as usize] as usize] = Fate::Kill;
        q.fate[root.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        let dec = decide(&root, &q);
        let Verdict::Accept(plan) = dec else {
            panic!("Sorcerer `**` must kill 2-HP persistent target in decide(), got {dec:?}");
        };
        verify_accept_matches_query(&root, &q, &plan);
        let atk_cnt = plan
            .actions
            .iter()
            .filter(|m| matches!(m, MinionsMove::Attack { .. }))
            .count();
        assert_eq!(atk_cnt, 2, "Sorcerer `**` vs 2-HP persistent must emit 2 Attack moves");

        // Also verify `fate_try` and `FateTryCtx` emit 2 Attacks and kill `c_skel`,
        // AND after 1 star is spent (`attack_spent == 1`), `fate_try` no longer kills a 2-HP persistent!
        let mut idle = TurnSpec::empty();
        idle.moves[c_n0 as usize] = 0;
        idle.moves[c_sorc as usize] = 0;
        idle.targets[c_skel as usize] = TARGET_STAY;
        idle.targets[c_n1 as usize] = TARGET_STAY;
        let fctx = FateTryCtx::new(&idle, &s);
        let r_ft = fate_try(&idle, &s, c_skel, TARGET_KILL);
        let r_fc = fctx.fate_try(&idle, &s, c_skel, TARGET_KILL);
        assert!(r_ft.is_some());
        assert_eq!(r_ft, r_fc);
        assert!(r_ft.unwrap().1.piece_at(c_skel).is_none());

        // Spend 1 star on another enemy; remaining 1 star cannot kill a fresh 2-HP persistent alone.
        let mut s_spent = s.clone();
        let c_z = idx(2, 3);
        put(&mut s_spent, c_z, 1, Unit::ZOMBIE);
        s_spent = Minions::apply(&s_spent, &MinionsMove::Attack { from: c_sorc, to: c_z });
        assert_eq!(s_spent.remaining_attack_capacity(c_sorc, Unit::slot(1)), 1);
        let fctx_spent = FateTryCtx::new(&idle, &s_spent);
        assert!(
            fate_try(&idle, &s_spent, c_skel, TARGET_KILL).is_none(),
            "partially spent `**` (1 star left) must not claim it can kill 2-HP persistent"
        );
        assert!(fctx_spent.fate_try(&idle, &s_spent, c_skel, TARGET_KILL).is_none());

        // 2. Sorcerer (`**`) bouncing 2 non-persistent enemies (must NOT reject) vs 3 (MUST reject!).
        let mut s2 = blank_with_roster(roster);
        put(&mut s2, c_n0, 0, Unit::NECROMANCER);
        put(&mut s2, c_n1, 1, Unit::NECROMANCER);
        put(&mut s2, idx(3, 3), 0, Unit::slot(1)); // sorcerer `**`
        let e1 = idx(4, 3);
        let e2 = idx(3, 4);
        let e3 = idx(2, 3);
        put(&mut s2, e1, 1, Unit::ZOMBIE);
        put(&mut s2, e2, 1, Unit::ZOMBIE);
        put(&mut s2, e3, 1, Unit::ZOMBIE);
        let root2 = Root::new(&s2);
        let mut q2 = Query::open(&root2);
        q2.fate[root2.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        q2.fate[root2.enemy_at[e1 as usize] as usize] = Fate::Unsummon;
        q2.fate[root2.enemy_at[e2 as usize] as usize] = Fate::Unsummon;
        q2.fate[root2.enemy_at[e3 as usize] as usize] = Fate::Stay;
        let mut ts2 = TurnSat::new(&s2);
        assert!(matches!(ts2.complete(&fixes_of(&root2, &q2)), SatResult::Witness(..)));
        assert!(
            disprove(&root2, &q2).is_none(),
            "Sorcerer `**` bouncing 2 enemies must NOT be rejected by disprove"
        );
        q2.fate[root2.enemy_at[e3 as usize] as usize] = Fate::Unsummon;
        assert!(matches!(ts2.complete(&fixes_of(&root2, &q2)), SatResult::Refuted(..)));
        assert!(
            disprove(&root2, &q2).is_some(),
            "Sorcerer `**` alone trying to bounce 3 enemies MUST be rejected by deficiency_in/disprove"
        );

        // 3. Wight (`flurry 5, lumb`) vs two 3-HP enemies: 5 < 6 MUST be rejected by Hall bound!
        let mut s3 = blank_with_roster(roster);
        put(&mut s3, c_n0, 0, Unit::NECROMANCER);
        put(&mut s3, c_n1, 1, Unit::NECROMANCER);
        put(&mut s3, idx(3, 3), 0, Unit::slot(0)); // wight (flurry 5, lumb, rng 2)
        put(&mut s3, idx(4, 3), 1, Unit::slot(5)); // hp3
        put(&mut s3, idx(3, 4), 1, Unit::slot(5)); // hp3
        let root3 = Root::new(&s3);
        let mut q3 = Query::open(&root3);
        q3.fate[root3.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        q3.fate[root3.enemy_at[idx(4, 3) as usize] as usize] = Fate::Kill;
        q3.fate[root3.enemy_at[idx(3, 4) as usize] as usize] = Fate::Kill;
        let mut ts3 = TurnSat::new(&s3);
        assert!(matches!(ts3.complete(&fixes_of(&root3, &q3)), SatResult::Refuted(..)));
        assert!(
            disprove(&root3, &q3).is_some(),
            "Wight (flurry 5) alone vs two 3-HP enemies (need 6) MUST be rejected"
        );

        // 4. Flurry+blink split relay (`F` flurry 4 on `X` hits E1(hp5) for 2 & E2(hp5) for 2, blinks;
        //    U1(3) moves onto X to finish E1, U2(3) finishes E2): must NOT falsely reject!
        let mut s4 = blank_with_roster(roster);
        put(&mut s4, c_n0, 0, Unit::NECROMANCER);
        put(&mut s4, c_n1, 1, Unit::NECROMANCER);
        let cx = idx(3, 3);
        let ce1 = idx(4, 3);
        let ce2 = idx(3, 4);
        let cy = idx(2, 3);
        let cz = idx(2, 4);
        put(&mut s4, cx, 0, Unit::slot(2)); // flurry_blink (4, blink)
        put(&mut s4, cy, 0, Unit::slot(3)); // hitter3
        put(&mut s4, cz, 0, Unit::slot(3)); // hitter3
        put(&mut s4, ce1, 1, Unit::slot(4)); // hp5
        put(&mut s4, ce2, 1, Unit::slot(4)); // hp5
        let root4 = Root::new(&s4);
        let mut q4 = Query::open(&root4);
        q4.fate[root4.enemy_at[c_n1 as usize] as usize] = Fate::Stay;
        q4.fate[root4.enemy_at[ce1 as usize] as usize] = Fate::Kill;
        q4.fate[root4.enemy_at[ce2 as usize] as usize] = Fate::Kill;
        let mut ts4 = TurnSat::new(&s4);
        assert!(matches!(ts4.complete(&fixes_of(&root4, &q4)), SatResult::Witness(..)));
        assert!(
            disprove(&root4, &q4).is_none(),
            "Flurry+blink 2+2 split relay MUST NOT be rejected by disprove"
        );
    }

    #[test]
    fn kw_differential_500_boards_vs_turnsat() {
        // Track B keyword roster: wight, sorcerer, horror, cerberus, haunt, void, skeleton.
        let wight = UnitDef::new(4, 1, 5, 3, 2, 2, true, false, false, false).with_keywords(true, false);
        let sorcerer = UnitDef::new_unsummon_k(5, 2, 2, 3, 2, 1, false, false, true, false, true);
        let horror = UnitDef::new(3, 0, 10, 6, 1, 1, false, false, false, false).with_keywords(true, true);
        let cerberus = UnitDef::new(5, 3, 2, 3, 3, 1, false, false, true, false).with_keywords(true, false);
        let haunt = UnitDef::new(5, 1, 2, 2, 2, 3, true, false, false, false).with_keywords(false, true);
        let void_u = UnitDef::new_unsummon_k(4, 0, 1, 2, 3, 1, false, false, false, false, true);
        let skel = UnitDef::new(4, 2, 5, 2, 1, 1, false, true, true, false);
        let roster = UnitTable::from_slice(&[wight, sorcerer, horror, cerberus, haunt, void_u, skel]);
        let unit_pool = [
            Unit::ZOMBIE,
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
            Unit::slot(5),
            Unit::slot(6),
        ];

        let mut rng = ChaCha8Rng::seed_from_u64(0x7BAC_B500_D1FFu64);
        let mut accepted = 0usize;
        let mut rejected = 0usize;
        let mut node_checked = 0usize;
        let mut node_rejected = 0usize;

        for pos_idx in 0..500usize {
            let mut s = blank_with_roster(roster);
            let mut used = [false; NUM_CELLS];
            let n0 = idx(0, 0);
            let n1 = idx(N as u8 - 1, N as u8 - 1);
            put(&mut s, n0, 0, Unit::NECROMANCER);
            put(&mut s, n1, 1, Unit::NECROMANCER);
            used[n0 as usize] = true;
            used[n1 as usize] = true;

            for _ in 0..(1 + (pos_idx % 2)) {
                let c = rng.gen_range(0..NUM_CELLS) as u8;
                if !used[c as usize] {
                    s.water |= bit(c);
                    used[c as usize] = true;
                }
            }

            let mid = (N / 2) as u8;
            let pick_near = |rng: &mut ChaCha8Rng, used: &mut [bool; NUM_CELLS]| -> u8 {
                for _ in 0..200 {
                    let dx = rng.gen_range(0..5u8);
                    let dy = rng.gen_range(0..5u8);
                    let x = mid.saturating_sub(2).saturating_add(dx).min(N as u8 - 1);
                    let y = mid.saturating_sub(2).saturating_add(dy).min(N as u8 - 1);
                    let c = idx(x, y);
                    if !used[c as usize] {
                        used[c as usize] = true;
                        return c;
                    }
                }
                panic!("failed to pick free cluster cell");
            };

            let nf_extra = 2 + (pos_idx % 3);
            for _ in 0..nf_extra {
                let c = pick_near(&mut rng, &mut used);
                let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                put(&mut s, c, 0, u);
            }
            let ne_extra = 2 + (pos_idx % 3);
            for _ in 0..ne_extra {
                let c = pick_near(&mut rng, &mut used);
                let u = unit_pool[rng.gen_range(0..unit_pool.len())];
                put(&mut s, c, 1, u);
            }

            let root = Root::new(&s);
            let mut ts = TurnSat::new(&s);

            // Query 1: Stage::Fates partial query (mix of Kill, Unsummon, Stay, Open).
            let mut q_f = Query::open(&root);
            for (ei, en) in root.enemies.iter().enumerate() {
                q_f.fate[ei] = if en.cell == n1 {
                    if pos_idx % 7 == 0 {
                        Fate::Open
                    } else {
                        Fate::Stay
                    }
                } else {
                    match rng.gen_range(0..5u8) {
                        0 => Fate::Kill,
                        1 if !s.stats_for(1 - s.side, en.unit).persistent => Fate::Unsummon,
                        2 => Fate::Stay,
                        _ => Fate::Open,
                    }
                };
            }
            match decide(&root, &q_f) {
                Verdict::Accept(plan) => {
                    verify_accept_matches_query(&root, &q_f, &plan);
                    accepted += 1;
                }
                Verdict::Reject(r) => {
                    let sat = ts.complete(&fixes_of(&root, &q_f));
                    assert!(
                        !matches!(sat, SatResult::Witness(..)),
                        "Fates decide WRONG REJECT ({r:?}) at pos={pos_idx}"
                    );
                    rejected += 1;
                }
                Verdict::Undecided(_) => {}
            }
            if let Some(r) = disprove(&root, &q_f) {
                let sat = ts.complete(&fixes_of(&root, &q_f));
                assert!(
                    !matches!(sat, SatResult::Witness(..)),
                    "Fates disprove WRONG REJECT ({r:?}) at pos={pos_idx}"
                );
            }

            // Query 2: Stage::Moves query (all fates decided, 0..=1 friend pre-committed)
            // + NodeMoveDisproveCtx over an undecided friend.
            let mut q_m = Query::open(&root);
            let mut spec = TurnSpec::empty();
            let fated: Vec<u8> = root.enemies.iter().map(|e| e.cell).collect();
            for (ei, en) in root.enemies.iter().enumerate() {
                let fate = if en.cell == n1 {
                    Fate::Stay
                } else {
                    match rng.gen_range(0..4u8) {
                        0 => Fate::Kill,
                        1 if !s.stats_for(1 - s.side, en.unit).persistent => Fate::Unsummon,
                        _ => Fate::Stay,
                    }
                };
                q_m.fate[ei] = fate;
                spec.targets[en.cell as usize] = match fate {
                    Fate::Kill => TARGET_KILL,
                    Fate::Unsummon => TARGET_UNSUMMON,
                    _ => TARGET_STAY,
                };
            }
            let mut decided_before = Vec::new();
            if root.friends.len() >= 2 && pos_idx % 3 != 0 {
                let fi = 1;
                let fc = root.friends[fi].cell;
                let di = rng.gen_range(0..root.reach[fi].len());
                let dst = root.reach[fi][di].cell;
                if let Some(k) = offset_index(fc, dst) {
                    q_m.dest[fi] = DestCommit::At(dst);
                    spec.moves[fc as usize] = k;
                    decided_before.push(fc);
                }
            }
            match decide(&root, &q_m) {
                Verdict::Accept(plan) => {
                    verify_accept_matches_query(&root, &q_m, &plan);
                    accepted += 1;
                }
                Verdict::Reject(r) => {
                    let sat = ts.complete(&fixes_of(&root, &q_m));
                    assert!(
                        !matches!(sat, SatResult::Witness(..)),
                        "Moves decide WRONG REJECT ({r:?}) at pos={pos_idx}"
                    );
                    rejected += 1;
                }
                Verdict::Undecided(_) => {}
            }
            let base_fixes = fixes_of(&root, &q_m);
            let mut node_ctx = NodeMoveDisproveCtx::new(&s, &spec, &fated, &decided_before);
            for fi in 0..root.friends.len() {
                if q_m.dest[fi] != DestCommit::Open {
                    continue;
                }
                let fc = root.friends[fi].cell;
                let mut cands: Vec<u8> = root.reach[fi]
                    .iter()
                    .filter_map(|d| offset_index(fc, d.cell))
                    .collect();
                if !s.stats_for(s.side, root.friends[fi].unit).necromancer {
                    cands.push(MOVE_EXILE);
                }
                let mut cell_ctx = node_ctx.for_cell(fc);
                for (ci, &k) in cands.iter().enumerate() {
                    let more = ci + 1 < cands.len();
                    let r_node = cell_ctx.disprove_move(k, more);
                    node_checked += 1;
                    if let Some(r) = r_node {
                        node_rejected += 1;
                        let mut fx2 = base_fixes.clone();
                        fx2.push(Fix::Move { cell: fc, k });
                        let sat2 = ts.complete(&fx2);
                        assert!(
                            !matches!(sat2, SatResult::Witness(..)),
                            "NodeMoveDisproveCtx WRONG REJECT ({r:?}) at pos={pos_idx} cell={fc} k={k}"
                        );
                    }
                }
                // Check first undecided non-necro friend per board to keep 500-board test brisk.
                if fi > 0 {
                    break;
                }
            }
        }
        assert!(accepted >= 200, "accepted={accepted}");
        assert!(rejected >= 100, "rejected={rejected}");
        assert!(node_checked >= 1500, "node_checked={node_checked}");
        assert!(node_rejected >= 100, "node_rejected={node_rejected}");
    }

    #[test]
    fn kw_necro_win_flurry_blocker_clear_stage_moves_and_fates() {
        // Reproduces `(s3, sp3)` from `steps::kw_tests::kw_flurry_split_relay_and_shallow_dp_fallthrough`:
        // enemy Necromancer at (4,3) (def 7), enemy Zombie blocker at (3,3) (def 1),
        // friendly Sorcerer `**` at (2,3) -> (3,3) (+2 dmg on Necro),
        // friendly Wight (flurry 5, rng 2) at (4,2) (1 dmg on blocker + 4 dmg on Necro),
        // friendly Zombie at (5,3) (+1 dmg on Necro => 4 + 2 + 1 = 7).
        let sorcerer = UnitDef::new_unsummon_k(5, 2, 2, 3, 2, 1, false, false, true, false, true);
        let wight = UnitDef::new(4, 1, 5, 3, 2, 2, true, false, false, false).with_keywords(true, false);
        let roster = UnitTable::from_slice(&[sorcerer, wight]);

        let c_n0 = idx(0, 0);
        let ne_c = idx(4, 3);
        let blk_c = idx(3, 3);
        let sorc_c = idx(2, 3);
        let hit5_c = idx(4, 2);
        let z_c = idx(5, 3);

        let mut s = blank_with_roster(roster);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, ne_c, 1, Unit::NECROMANCER);
        put(&mut s, blk_c, 1, Unit::ZOMBIE);
        put(&mut s, sorc_c, 0, Unit::slot(0));
        put(&mut s, hit5_c, 0, Unit::slot(1));
        put(&mut s, z_c, 0, Unit::ZOMBIE);

        // (a) Stage::Moves: all enemy fates decided (`fated = [ne_c, blk_c]`), `sorc_c -> blk_c` decided.
        let mut sp = TurnSpec::empty();
        sp.targets[ne_c as usize] = TARGET_KILL;
        sp.targets[blk_c as usize] = TARGET_KILL;
        let sorc_k = offset_index(sorc_c, blk_c).unwrap();
        sp.moves[sorc_c as usize] = sorc_k;

        assert_eq!(
            disprove_spec(&s, &sp, &[ne_c, blk_c], &[sorc_c]),
            None,
            "Stage::Moves Necro-win with flurry blocker-clear must NOT be disproved"
        );
        let mut node_ctx = NodeMoveDisproveCtx::new(&s, &sp, &[ne_c, blk_c], &[]);
        let mut cell_ctx = node_ctx.for_cell(sorc_c);
        assert_eq!(
            cell_ctx.disprove_move(sorc_k, false),
            None,
            "Stage::Moves NodeMoveDisproveCtx must NOT reject sorc_c -> blk_c"
        );
        let chk = check(&s, &sp, &[ne_c, blk_c], &[sorc_c]);
        assert!(
            !matches!(chk, Some(Err(_))),
            "Stage::Moves check must not reject legal Necro-win, got {chk:?}"
        );
        let root_m = Root::new(&s);
        let mut q_m = Query::open(&root_m);
        q_m.fate[root_m.enemy_at[ne_c as usize] as usize] = Fate::Kill;
        q_m.fate[root_m.enemy_at[blk_c as usize] as usize] = Fate::Kill;
        q_m.dest[root_m.friend_at[sorc_c as usize] as usize] = DestCommit::At(blk_c);
        match decide(&root_m, &q_m) {
            Verdict::Accept(plan) => {
                assert!(plan.won, "Stage::Moves plan must win");
                verify_accept_matches_query(&root_m, &q_m, &plan);
            }
            Verdict::Undecided(_) => {
                // `construct` does not split multi-attackers across targets, so it falls back
                // to `exact_realize`, which must realize the winning path.
                let Exact::Found(_, path) =
                    exact_realize(&s, &sp, bit(sorc_c), bit(ne_c) | bit(blk_c), 4000)
                else {
                    panic!("Stage::Moves exact_realize must realize legal Necro-win");
                };
                let mut cur = s.clone();
                for mv in &path {
                    assert!(Minions::is_legal(&cur, mv), "illegal move {mv:?}");
                    cur = Minions::apply(&cur, mv);
                }
                assert_eq!(cur.winner, 1, "Stage::Moves realized path must win");
            }
            Verdict::Reject(r) => panic!("Stage::Moves decide falsely rejected legal Necro-win: {r:?}"),
        }

        // (b) Stage::Fates: `ne_c` Open, `blk_c` Kill + unreachable `far_c` Kill so ONLY the
        // Necro-win branch is legal; water on (3,4) & (3,2) forces `sorc_c` through `blk_c`.
        let far_c = idx(N as u8 - 1, N as u8 - 1);
        let mut s_f = s.clone();
        s_f.water = bit(idx(3, 4)) | bit(idx(3, 2));
        put(&mut s_f, far_c, 1, Unit::ZOMBIE);
        let root_f = Root::new(&s_f);
        let mut q_f = Query::open(&root_f);
        q_f.fate[root_f.enemy_at[ne_c as usize] as usize] = Fate::Open;
        q_f.fate[root_f.enemy_at[blk_c as usize] as usize] = Fate::Kill;
        q_f.fate[root_f.enemy_at[far_c as usize] as usize] = Fate::Kill;
        assert_eq!(
            disprove(&root_f, &q_f),
            None,
            "Stage::Fates Necro-win with decided Kill blocker must NOT be disproved"
        );
        match decide(&root_f, &q_f) {
            Verdict::Accept(plan) => {
                assert!(plan.won, "Stage::Fates plan must win");
                verify_accept_matches_query(&root_f, &q_f, &plan);
            }
            Verdict::Undecided(_) => {
                let mut sp_f = TurnSpec::empty();
                sp_f.targets[blk_c as usize] = TARGET_KILL;
                sp_f.targets[far_c as usize] = TARGET_KILL;
                let Exact::Found(_, path) =
                    exact_realize(&s_f, &sp_f, 0, bit(blk_c) | bit(far_c), 4000)
                else {
                    panic!("Stage::Fates exact_realize must realize legal Necro-win");
                };
                let mut cur = s_f.clone();
                for mv in &path {
                    assert!(Minions::is_legal(&cur, mv), "illegal move {mv:?}");
                    cur = Minions::apply(&cur, mv);
                }
                assert_eq!(cur.winner, 1, "Stage::Fates realized path must win");
            }
            Verdict::Reject(r) => panic!("Stage::Fates decide falsely rejected legal Necro-win: {r:?}"),
        }

        // (c) Actually-impossible Necro-win (remove friendly Zombie at (5,3) => max 4 + 2 = 6 < 7)
        // must still be cleanly rejected in both Stage::Moves and Stage::Fates.
        let mut s_imp = s.clone();
        s_imp.cells[z_c as usize] = 0;
        assert!(
            disprove_spec(&s_imp, &sp, &[ne_c, blk_c], &[sorc_c]).is_some(),
            "impossible Stage::Moves Necro-win must be disproved"
        );
        assert!(
            matches!(check(&s_imp, &sp, &[ne_c, blk_c], &[sorc_c]), Some(Err(_))),
            "impossible Stage::Moves check must reject"
        );
        let root_imp_m = Root::new(&s_imp);
        let mut q_imp_m = Query::open(&root_imp_m);
        q_imp_m.fate[root_imp_m.enemy_at[ne_c as usize] as usize] = Fate::Kill;
        q_imp_m.fate[root_imp_m.enemy_at[blk_c as usize] as usize] = Fate::Kill;
        q_imp_m.dest[root_imp_m.friend_at[sorc_c as usize] as usize] = DestCommit::At(blk_c);
        assert!(
            matches!(decide(&root_imp_m, &q_imp_m), Verdict::Reject(_)),
            "impossible Stage::Moves Necro-win must be rejected by decide"
        );

        let mut s_imp_f = s_f.clone();
        s_imp_f.cells[z_c as usize] = 0;
        let root_imp_f = Root::new(&s_imp_f);
        let mut q_imp_f = Query::open(&root_imp_f);
        q_imp_f.fate[root_imp_f.enemy_at[ne_c as usize] as usize] = Fate::Open;
        q_imp_f.fate[root_imp_f.enemy_at[blk_c as usize] as usize] = Fate::Kill;
        q_imp_f.fate[root_imp_f.enemy_at[far_c as usize] as usize] = Fate::Kill;
        assert!(
            disprove(&root_imp_f, &q_imp_f).is_some(),
            "impossible Stage::Fates Necro-win must be disproved"
        );
        assert!(
            matches!(decide(&root_imp_f, &q_imp_f), Verdict::Reject(_)),
            "impossible Stage::Fates Necro-win must be rejected by decide"
        );
    }
}

#[cfg(test)]
mod necro_variant_tests {
    use super::{ctx_key, ctx_of, decide, DestCommit, Fate, Query, Root, Verdict};
    use crate::bitboard::bit;
    use crate::game::{encode_cell, MinionsState};
    use crate::map::idx;
    use crate::turn::TurnSpec;
    use crate::units::{
        NecroSpec, Unit, NECRO_ARCANE, NECRO_BASIC, NECRO_DEADLY, NECRO_FLURRY, NECRO_MOUNTED,
        NECRO_RANGED, NUM_BUYABLE,
    };

    fn blank_necro(necros: [NecroSpec; 2]) -> MinionsState {
        let mut s = MinionsState::default().with_necros(necros);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.turn = 2;
        s.spawn_locked = false;
        s
    }

    #[test]
    fn legal_decide_all_necro_variants_and_asymmetric_defenses() {
        // 1. Deadly (`Damage(10)`): cannot Unsummon Zombie, CAN Kill 4-HP Ghost solo,
        //    CAN Kill Arcane (def 10) solo, CANNOT Kill Deadly (def 15) solo!
        let mut s_dead = blank_necro([NECRO_DEADLY, NECRO_ARCANE]);
        let n0 = idx(2, 2);
        let z1 = idx(3, 2);
        let g1 = idx(2, 3);
        let n1 = idx(1, 2);
        s_dead.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_dead.cells[z1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_dead.cells[g1 as usize] = encode_cell(1, Unit::GHOST);
        s_dead.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

        let root_d = Root::new(&s_dead);
        let mut q_uns = Query::open(&root_d);
        // Hold enemy Arcane Necro at Stay so Deadly cannot short-circuit by killing it for the win.
        q_uns.fate[root_d.enemy_at[n1 as usize] as usize] = Fate::Stay;
        q_uns.fate[root_d.enemy_at[z1 as usize] as usize] = Fate::Unsummon;
        assert!(
            matches!(decide(&root_d, &q_uns), Verdict::Reject(_)),
            "Deadly Necro cannot unsummon"
        );

        let mut q_kill_g = Query::open(&root_d);
        q_kill_g.fate[root_d.enemy_at[g1 as usize] as usize] = Fate::Kill;
        assert!(matches!(decide(&root_d, &q_kill_g), Verdict::Accept(_)));

        let mut q_kill_n = Query::open(&root_d);
        q_kill_n.fate[root_d.enemy_at[n1 as usize] as usize] = Fate::Kill;
        assert!(
            matches!(decide(&root_d, &q_kill_n), Verdict::Accept(_)),
            "Deadly (10 dmg) must solo-kill enemy Arcane (def=10)"
        );

        let mut s_dead15 = s_dead.clone();
        s_dead15.necros[1] = NECRO_DEADLY;
        let root_d15 = Root::new(&s_dead15);
        let mut q_kill_n15 = Query::open(&root_d15);
        q_kill_n15.fate[root_d15.enemy_at[n1 as usize] as usize] = Fate::Kill;
        assert!(
            matches!(decide(&root_d15, &q_kill_n15), Verdict::Reject(_)),
            "Deadly (10 dmg) cannot solo-kill enemy Deadly (def=15)"
        );

        // 2. Ranged (`rng=2`) on range-1 classic roster hits distance-2 Zombie without moving.
        let mut s_rng = blank_necro([NECRO_RANGED, NECRO_BASIC]);
        let z_d2 = idx(4, 2);
        s_rng.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_rng.cells[z_d2 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_rng.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        let root_r = Root::new(&s_rng);
        let mut q_r = Query::open(&root_r);
        q_r.dest[root_r.friend_at[n0 as usize] as usize] = DestCommit::At(n0);
        q_r.fate[root_r.enemy_at[z_d2 as usize] as usize] = Fate::Unsummon;
        assert!(matches!(decide(&root_r, &q_r), Verdict::Accept(_)));

        // 3. Flurry (`***`, flying) crosses water and unsummons 3 Zombies in one turn.
        let mut s_fl = blank_necro([NECRO_FLURRY, NECRO_BASIC]);
        let w = idx(3, 2);
        let (e1, e2, e3) = (idx(4, 2), idx(3, 3), idx(3, 1));
        s_fl.water = bit(w);
        s_fl.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_fl.cells[e1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_fl.cells[e2 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_fl.cells[e3 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_fl.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        let root_fl = Root::new(&s_fl);
        let mut q_fl = Query::open(&root_fl);
        q_fl.fate[root_fl.enemy_at[e1 as usize] as usize] = Fate::Unsummon;
        q_fl.fate[root_fl.enemy_at[e2 as usize] as usize] = Fate::Unsummon;
        q_fl.fate[root_fl.enemy_at[e3 as usize] as usize] = Fate::Unsummon;
        assert!(matches!(decide(&root_fl, &q_fl), Verdict::Accept(_)));

        // 4. Mounted (`spd=2, lumbering`) can move 2 hexes, CANNOT move+attack.
        let mut s_mt = blank_necro([NECRO_MOUNTED, NECRO_BASIC]);
        let dest = idx(4, 2);
        let e_adj = idx(5, 2);
        s_mt.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_mt.cells[e_adj as usize] = encode_cell(1, Unit::ZOMBIE);
        s_mt.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        let root_mt = Root::new(&s_mt);
        let mut q_mt_mv = Query::open(&root_mt);
        q_mt_mv.dest[root_mt.friend_at[n0 as usize] as usize] = DestCommit::At(dest);
        assert!(matches!(decide(&root_mt, &q_mt_mv), Verdict::Accept(_)));
        let mut q_mt_atk = q_mt_mv.clone();
        q_mt_atk.fate[root_mt.enemy_at[e_adj as usize] as usize] = Fate::Unsummon;
        assert!(matches!(decide(&root_mt, &q_mt_atk), Verdict::Reject(_)));
    }

    #[test]
    fn ctx_key_and_ctx_of_isolate_different_necros_on_identical_boards() {
        let mut s_basic = blank_necro([NECRO_BASIC, NECRO_BASIC]);
        let n0 = idx(2, 2);
        let n1 = idx(5, 5);
        s_basic.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_basic.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);

        let mut s_deadly = s_basic.clone();
        s_deadly.necros = [NECRO_DEADLY, NECRO_RANGED];

        let wit = TurnSpec::empty();
        // Warm BASE TLS cache with s_basic, then immediately query s_deadly (identical cells/pstate/water/roster/avail!).
        let k1 = ctx_key(&s_basic, &wit);
        let k2 = ctx_key(&s_deadly, &wit);
        assert_ne!(k1, k2, "N3: ctx_key MUST include base.necros");

        let e1 = ctx_of(&s_basic, &wit).expect("idle basic ctx");
        let e2 = ctx_of(&s_deadly, &wit).expect("idle deadly ctx");
        assert_eq!(e1.necros, [NECRO_BASIC, NECRO_BASIC]);
        assert_eq!(e2.necros, [NECRO_DEADLY, NECRO_RANGED]);
    }
}

#[cfg(test)]
mod opt4_cpu_cache_tests {
    use std::hash::{BuildHasher, Hash, Hasher};
    use std::rc::Rc;

    use foldhash::quality::FixedState;

    use super::{ctx_key, root_of, Root, CTX_BASE, ROOT_CACHE, ROOT_SETS, ROOT_WAYS};
    use crate::bitboard::bit;
    use crate::game::{encode_cell, MinionsState};
    use crate::map::idx;
    use crate::turn::TurnSpec;
    use crate::units::{
        NecroSpec, Unit, NECRO_ARCANE, NECRO_BASIC, NECRO_DEADLY, NECRO_FLURRY, NECRO_MOUNTED,
        NECRO_RANGED, NUM_BUYABLE,
    };

    fn fresh_state(necros: [NecroSpec; 2], turn: u16) -> MinionsState {
        let mut s = MinionsState::default().with_necros(necros);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.turn = turn;
        s.spawn_locked = false;
        s.cells[idx(2, 2) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        s
    }

    fn expected_ctx_key(base: &MinionsState, wit: &TurnSpec) -> u64 {
        let mut h = FixedState::with_seed(0x6c65_6761_6c63_7478).build_hasher();
        base.key().hash(&mut h);
        wit.moves.hash(&mut h);
        wit.targets.hash(&mut h);
        h.finish()
    }

    #[test]
    fn root_of_256_slot_cache_isolates_necros_and_bounds_memory() {
        ROOT_CACHE.with(|c| *c.borrow_mut() = None);

        // 1. Distinct `necros` on identical boards must NEVER alias.
        let s_basic = fresh_state([NECRO_BASIC, NECRO_BASIC], 2);
        let s_deadly = fresh_state([NECRO_DEADLY, NECRO_BASIC], 2);
        let s_ranged = fresh_state([NECRO_RANGED, NECRO_ARCANE], 2);
        let r_basic = root_of(&s_basic);
        let r_deadly = root_of(&s_deadly);
        let r_ranged = root_of(&s_ranged);
        assert!(!Rc::ptr_eq(&r_basic, &r_deadly));
        assert!(!Rc::ptr_eq(&r_basic, &r_ranged));
        assert!(!Rc::ptr_eq(&r_deadly, &r_ranged));
        assert_eq!(r_basic.base.necros, [NECRO_BASIC, NECRO_BASIC]);
        assert_eq!(r_deadly.base.necros, [NECRO_DEADLY, NECRO_BASIC]);
        assert_eq!(r_ranged.base.necros, [NECRO_RANGED, NECRO_ARCANE]);
        // Fast-path + set-associative revisit hit exact cached `Rc<Root>`.
        assert!(Rc::ptr_eq(&r_ranged, &root_of(&s_ranged)));
        assert!(Rc::ptr_eq(&r_basic, &root_of(&s_basic)));

        // 2. Interleaving `cap / 2` distinct states retains high residency in the 4-way set-associative cache.
        let cap = ROOT_SETS * ROOT_WAYS;
        let sample_n = (cap / 2) as u16;
        let states_sample: Vec<MinionsState> = (0u16..sample_n)
            .map(|t| fresh_state([NECRO_BASIC, NECRO_BASIC], 10 + t))
            .collect();
        let first_rcs: Vec<Rc<Root>> = states_sample.iter().map(root_of).collect();
        let hits = states_sample
            .iter()
            .zip(&first_rcs)
            .filter(|(s, prev)| Rc::ptr_eq(prev, &root_of(s)))
            .count();
        let min_hits = (sample_n as usize * 3) / 4;
        assert!(
            hits >= min_hits,
            "expected >= {min_hits}/{sample_n} cache hits in {cap}-slot 4-way cache, got {hits}/{sample_n}"
        );

        // 3. Inserting 400 distinct states keeps memory strictly bounded to <= `cap` entries.
        for t in 0u16..400 {
            let s = fresh_state([NECRO_FLURRY, NECRO_MOUNTED], 200 + t);
            let _ = root_of(&s);
        }
        let count = ROOT_CACHE.with(|c| c.borrow().as_ref().map_or(0, |cache| cache.count()));
        assert!(
            count <= cap,
            "root cache exceeded bound {cap}: {count}",
        );
        let min_pop = (cap * 3) / 4;
        assert!(
            count >= min_pop,
            "root cache should populate near full capacity after 400 inserts, got {count} (min {min_pop})"
        );
    }

    #[test]
    fn ctx_key_8_slot_lru_isolates_necros_side_and_board_fields() {
        CTX_BASE.with(|c| *c.borrow_mut() = None);
        let wit = TurnSpec::empty();

        // Build 9 distinct states covering necros, side, graveyards, water, and cells.
        let base = fresh_state([NECRO_BASIC, NECRO_BASIC], 4);
        let mut s_necro1 = base.clone();
        s_necro1.necros = [NECRO_DEADLY, NECRO_BASIC];
        let mut s_necro2 = base.clone();
        s_necro2.necros = [NECRO_BASIC, NECRO_RANGED];
        let mut s_necro3 = base.clone();
        s_necro3.necros = [NECRO_FLURRY, NECRO_ARCANE];
        let mut s_side = base.clone();
        s_side.side = 1;
        let mut s_grave = base.clone();
        s_grave.graveyards |= bit(idx(1, 1));
        let mut s_water = base.clone();
        s_water.water |= bit(idx(3, 3));
        let mut s_cell = base.clone();
        s_cell.cells[idx(4, 2) as usize] = encode_cell(0, Unit::ZOMBIE);
        let mut s_extra = base.clone();
        s_extra.necros = [NECRO_MOUNTED, NECRO_DEADLY];

        let states = [
            base, s_necro1, s_necro2, s_necro3, s_side, s_grave, s_water, s_cell, s_extra,
        ];
        // Populate first 8 slots, then interleave queries across all 8 repeatedly.
        for _ in 0..3 {
            for (i, s) in states[..8].iter().enumerate() {
                let got = ctx_key(s, &wit);
                let want = expected_ctx_key(s, &wit);
                assert_eq!(got, want, "slot {i} ctx_key mismatch");
            }
        }
        // All 8 keys must be pairwise distinct.
        for i in 0..8 {
            for j in (i + 1)..8 {
                assert_ne!(
                    ctx_key(&states[i], &wit),
                    ctx_key(&states[j], &wit),
                    "states {i} and {j} aliased in ctx_key"
                );
            }
        }
        // Insert 9th state (evicting LRU) and verify all 9 still compute exact keys.
        assert_eq!(ctx_key(&states[8], &wit), expected_ctx_key(&states[8], &wit));
        for (i, s) in states.iter().enumerate() {
            assert_eq!(
                ctx_key(s, &wit),
                expected_ctx_key(s, &wit),
                "post-eviction state {i} ctx_key mismatch"
            );
        }
    }
}

#[cfg(test)]
mod spell_wave1_legal_tests {
    use super::{ctx_key, decide, fate_try, Fate, Query, Root, Verdict, CTX_BASE};
    use crate::game::{encode_cell, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, NUM_CELLS};
    use crate::spells::{SpellId, WAVE1_SPELL_MASK};
    use crate::turn::{TurnSpec, TARGET_KILL, TARGET_UNSUMMON};
    use crate::units::Unit;

    #[test]
    fn effective_stats_distinguishes_same_type_minions_and_isolates_ctx_cache() {
        CTX_BASE.with(|c| *c.borrow_mut() = None);
        let mut s = MinionsState::with_bid(0).with_spells_empty_hands(WAVE1_SPELL_MASK, false, 42);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.turn = 2;
        s.spawn_locked = false;

        let n0 = idx(0, 0);
        let n1 = idx(6, 6);
        let my_skel = idx(3, 3); // atk 5
        let en_a = idx(3, 4); // Warg (base def 1, non-pers) — gets Shield x3 + Persistent -> def 8, pers
        let en_b = idx(4, 3); // Warg (base def 1, non-pers) — plain!
        let my_necro_adj = idx(1, 0);
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[my_skel as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[en_a as usize] = encode_cell(1, Unit::WARG);
        s.cells[en_b as usize] = encode_cell(1, Unit::WARG);
        s.cells[my_necro_adj as usize] = encode_cell(1, Unit::WARG); // adjacent to my Necro (`*`)

        let s_plain = s.clone();
        // Buff `en_a` with Persistent + 3x Shield (def 8, pers) and `my_necro_adj` with Persistent.
        let warg_base = s.stats_for(1, Unit::WARG);
        {
            let sp = s.spells.as_deref_mut().unwrap();
            for _ in 0..3 {
                sp.unit_durs[en_a as usize].apply_spell(&warg_base, SpellId::Shield);
            }
            sp.unit_durs[en_a as usize].apply_spell(&warg_base, SpellId::Persistent);
            sp.unit_durs[my_necro_adj as usize].apply_spell(&warg_base, SpellId::Persistent);
            sp.has_any_dur = true;
        }
        assert_eq!(s.effective_stats_at(en_a).defense, 8);
        assert_eq!(s.effective_stats_at(en_b).defense, 1);

        // `CtxBaseEntry` cache isolation: identical cells/pstate, different `unit_durs` -> distinct `ctx_key`!
        let wit = TurnSpec::empty();
        assert_ne!(ctx_key(&s_plain, &wit), ctx_key(&s, &wit));

        // `legal::decide`: Skeleton (atk 5) CAN kill plain Warg `en_b`, CANNOT kill shielded Warg `en_a` (def 8)!
        let root = Root::new(&s);
        let mut q_kill_b = Query::open(&root);
        q_kill_b.fate[root.enemy_at[en_b as usize] as usize] = Fate::Kill;
        assert!(matches!(decide(&root, &q_kill_b), Verdict::Accept(_)));

        let mut q_kill_a = Query::open(&root);
        q_kill_a.fate[root.enemy_at[en_a as usize] as usize] = Fate::Kill;
        assert!(matches!(decide(&root, &q_kill_a), Verdict::Reject(_)));

        // Necromancer (`*`) CANNOT unsummon `my_necro_adj` (gained `Persistent` duration!),
        // whereas on `s_plain` it CAN!
        assert!(fate_try(&wit, &s_plain, my_necro_adj, TARGET_UNSUMMON).is_some());
        assert!(fate_try(&wit, &s, my_necro_adj, TARGET_UNSUMMON).is_none());
        assert!(fate_try(&wit, &s, en_b, TARGET_KILL).is_some());
        assert!(fate_try(&wit, &s, en_a, TARGET_KILL).is_none());
    }
}

#[cfg(test)]
mod w456_combat_legal_tests {
    use std::cell::Cell;
    use std::collections::HashSet;
    use std::time::Instant;

    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::{
        apply_clearing_exile, check_with_end, committed_stay_bb, ctx_key, decide,
        decide_static, disp_tier2_may_help, disp_tier3_search, disprove, enemy_can_enter_final_bb,
        fpt_spell_lift, query_from, stay_bb, verify_and_build_plan, verify_plan_for_release,
        verify_won_plan, CombatSpellCap, DestCommit, Fate, MoveDisproveCtx, NodeMoveDisproveCtx,
        Plan, Query, Root, Verdict, CTX_BASE, DISP_T3_MEMO, DISP_T3_MEMO_DISABLED,
        VERIFY_BUILD_PLAN_CALLS,
    };
    use crate::bitboard::{bit, cells, dilate, has, Bb};
    use crate::direct_spell_dp::spell_combat_complete;
    use crate::game::{
        attack_ring, encode_cell, Minions, MinionsMove, MinionsState, ATTACKED, PHASE_ATTACK,
        REACH_BALL,
    };
    use crate::map::{dist, idx, NO_CELL, NUM_CELLS};
    use crate::sat::{has_combat_spells, verify as sat_verify, Fix, SatResult, TurnSat};
    use crate::spells::{
        EnemyDisp, SpellId, FULL_46_SPELL_MASK, WILD_CARD_MODE_DAMAGE, WILD_CARD_MODE_UNSUMMON,
    };
    use crate::turn::{
        offset_index, realize, TurnSpec, MOVE_EXILE, TARGET_KILL, TARGET_STAY, TARGET_UNSUMMON,
    };
    use crate::units::{Attack, RosterRef, TerrainKind, Unit, UnitDef, UnitTable};
    use playground_core::Game;

    fn w6_roster() -> RosterRef {
        let grunt = UnitDef::new(1, 1, 1, 3, 1, 1, false, false, false, false);
        let brute = UnitDef::new(3, 1, 3, 4, 1, 1, false, false, false, false);
        let runner = UnitDef::new(2, 1, 1, 2, 2, 1, false, false, false, false);
        UnitTable::from_slice(&[grunt, brute, runner])
    }

    fn base_state(roster: RosterRef, hand: &[(SpellId, u8)], mana: i8) -> MinionsState {
        let mask = roster.all_buyable_mask();
        let mut s = MinionsState::with_bid(0)
            .with_roster(roster, [mask, mask])
            .with_spells_empty_hands(FULL_46_SPELL_MASK, false, 99);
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

    #[test]
    fn w456_ctx_base_entry_keys_on_hands_mana_and_inf_mana() {
        CTX_BASE.with(|c| *c.borrow_mut() = None);
        let roster = w6_roster();
        let s0 = base_state(roster, &[(SpellId::Fester, 1)], 0);
        let s1 = base_state(roster, &[(SpellId::Fester, 2)], 0);
        let s2 = base_state(roster, &[(SpellId::Fester, 1)], 2);
        let mut s3 = base_state(roster, &[(SpellId::Fester, 1)], 0);
        s3.spells.as_deref_mut().unwrap().inf_mana = true;
        let wit = TurnSpec::empty();
        let k0 = ctx_key(&s0, &wit);
        let k1 = ctx_key(&s1, &wit);
        let k2 = ctx_key(&s2, &wit);
        let k3 = ctx_key(&s3, &wit);
        assert_ne!(k0, k1, "different combat hand must produce distinct ctx_key");
        assert_ne!(k0, k2, "different mana must produce distinct ctx_key");
        assert_ne!(k0, k3, "different inf_mana must produce distinct ctx_key");
    }

    #[test]
    fn w6_tier2_tier3_killing_hprime_and_stay_choke_aura_unblock() {
        let roster = w6_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3, spd 1
        let u_brute = Unit::slot(1); // atk 3, def 4, spd 1
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);

        // 1. Killing-`h'`: Grunt at (2,3) chips Enemy Grunt (def 3) at (3,3) for 1, Stumbles it
        //    to (4,3) into Brute's (at (5,3), spd 1, lumbering/committed stay!) range, Brute finishes!
        let mut s_kill = base_state(roster, &[(SpellId::Stumble, 1)], 1);
        let c_chip = idx(2, 3);
        let c_e = idx(3, 3);
        let c_br = idx(5, 3);
        s_kill.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_kill.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s_kill.cells[c_chip as usize] = encode_cell(0, u_grunt);
        s_kill.cells[c_e as usize] = encode_cell(1, u_grunt); // def 3
        s_kill.cells[c_br as usize] = encode_cell(0, u_brute); // atk 3, committed to stay at (5,3)
        let root_k = Root::new(&s_kill);
        let mut q_k = Query::open(&root_k);
        q_k.fate[root_k.enemy_at[c_e as usize] as usize] = Fate::Kill;
        q_k.dest[root_k.friend_at[c_chip as usize] as usize] = DestCommit::At(c_chip);
        q_k.dest[root_k.friend_at[c_br as usize] as usize] = DestCommit::At(c_br);
        assert!(disp_tier2_may_help(&root_k, &q_k));
        match decide(&root_k, &q_k) {
            Verdict::Accept(p) => {
                let mut sim = s_kill.clone();
                for mv in &p.actions {
                    assert!(Minions::is_legal(&sim, mv), "illegal move {mv:?}");
                    sim = Minions::apply(&sim, mv);
                }
            }
            other => panic!("expected Accept for Stumble killing-h', got {other:?}"),
        }

        // 2. `#1618 M2.1`: Displacing a `Fate::Stay` enemy off a choke hex `h1` so a mover can
        //    step onto `h1`, recording `(h1 -> h')` into `witness.spec.spells.disps`!
        let mut s_choke = base_state(roster, &[(SpellId::Stumble, 1)], 1);
        let c_mover = idx(2, 3);
        let c_chip2 = idx(3, 2); // non-moving chipper adjacent to c_stay=(3,3)
        let c_stay = idx(3, 3);
        s_choke.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_choke.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s_choke.cells[c_mover as usize] = encode_cell(0, u_grunt);
        s_choke.cells[c_chip2 as usize] = encode_cell(0, u_grunt);
        s_choke.cells[c_stay as usize] = encode_cell(1, u_grunt); // def 3, Fate::Stay!
        let root_c = Root::new(&s_choke);
        let mut q_c = Query::open(&root_c);
        q_c.fate[root_c.enemy_at[c_stay as usize] as usize] = Fate::Stay;
        q_c.dest[root_c.friend_at[c_mover as usize] as usize] = DestCommit::At(c_stay);
        assert!(disp_tier2_may_help(&root_c, &q_c));
        match decide(&root_c, &q_c) {
            Verdict::Accept(p) => {
                assert!(
                    !p.spec.spells.disps_slice().is_empty(),
                    "Stay choke displacement must record EnemyDisp in spec.spells.disps"
                );
                assert_eq!(p.spec.spells.disps_slice()[0].src, c_stay);
                let mut sim = s_choke.clone();
                for mv in &p.actions {
                    assert!(Minions::is_legal(&sim, mv), "illegal move {mv:?}");
                    sim = Minions::apply(&sim, mv);
                }
                assert_eq!(sim.piece_at(c_stay), Some((0, u_grunt)));
            }
            other => panic!("expected Accept for Stay choke unblock, got {other:?}"),
        }

        // 3. `#1618 M2.2`: `max_r = 2` for `Repeat + Stumble` (2-cast 1-hex chain) AND
        //    `Sticky` aura holder satisfies Tier 2 unblock even off-path!
        let mut s_aura = base_state(roster, &[(SpellId::Stumble, 1), (SpellId::Repeat, 1)], 2);
        let c_pinned = idx(2, 3);
        let c_sticky = idx(3, 3);
        let c_away = idx(1, 3);
        s_aura.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_aura.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s_aura.cells[c_pinned as usize] = encode_cell(0, u_grunt);
        s_aura.cells[c_sticky as usize] = encode_cell(1, u_grunt);
        {
            let est = s_aura.stats_for(1, u_grunt);
            let sp = s_aura.spells.as_deref_mut().unwrap();
            sp.unit_durs[c_sticky as usize].apply_spell(&est, SpellId::Sticky);
            sp.has_any_dur = true;
        }
        let root_a = Root::new(&s_aura);
        assert_eq!(
            root_a.combat_cap.max_disp_casts_and_hexes(0).1,
            2,
            "Repeat + Stumble must enable max_r = 2 in Tier 2"
        );
        let mut q_a = Query::open(&root_a);
        q_a.fate[root_a.enemy_at[c_sticky as usize] as usize] = Fate::Stay;
        q_a.dest[root_a.friend_at[c_pinned as usize] as usize] = DestCommit::At(c_away);
        assert!(
            disp_tier2_may_help(&root_a, &q_a),
            "Sticky holder must satisfy Tier 2 unblock condition"
        );
    }

    #[test]
    fn w456_regression_b1_b2_b3_b10() {
        let roster = w6_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3, spd 1
        let u_brute = Unit::slot(1); // atk 3, def 4, spd 1
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);

        // B1: `NodeMoveDisproveCtx` & `MoveDisproveCtx` must delegate to spell-aware `disprove`
        // and never falsely reject a W6 Stay-choke move onto `c_stay`!
        {
            let mut s = base_state(roster, &[(SpellId::Stumble, 1)], 1);
            let c_mover = idx(2, 3);
            let c_chip = idx(3, 2);
            let c_stay = idx(3, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_mover as usize] = encode_cell(0, u_grunt);
            s.cells[c_chip as usize] = encode_cell(0, u_grunt);
            s.cells[c_stay as usize] = encode_cell(1, u_grunt);
            let mut spec = TurnSpec::empty();
            spec.targets[c_stay as usize] = TARGET_STAY;
            let fated = [c_stay, n1];
            let k_onto = offset_index(c_mover, c_stay).unwrap();
            let mut node_ctx = NodeMoveDisproveCtx::new(&s, &spec, &fated, &[]);
            assert!(
                node_ctx.for_cell(c_mover).disprove_move(k_onto, false).is_none(),
                "B1: NodeMoveDisproveCtx must not falsely reject W6 Stay-choke move"
            );
            let mut mv_ctx = MoveDisproveCtx::new(&s, &spec, &fated, &[], c_mover);
            assert!(
                mv_ctx.disprove_move(k_onto, false).is_none(),
                "B1: MoveDisproveCtx must not falsely reject W6 Stay-choke move"
            );
        }

        // B2a: `decide` must NOT accept an illegal Taunt-violating Necromancer kill (`p.won`).
        {
            let mut s = base_state(roster, &[(SpellId::Fester, 1)], 0);
            let c_atk = idx(3, 3);
            let c_taunt = idx(3, 4);
            let c_enec = idx(4, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[c_enec as usize] = encode_cell(1, Unit::NECROMANCER);
            s.set_damage_on(c_enec, 7); // 1 HP left on Necro (def 8)
            s.cells[c_atk as usize] = encode_cell(0, u_grunt); // atk 1, adj to both c_taunt & c_enec
            s.cells[c_taunt as usize] = encode_cell(1, u_brute); // def 4 with Taunt!
            {
                let est = s.stats_for(1, u_brute);
                let sp = s.spells.as_deref_mut().unwrap();
                sp.unit_durs[c_taunt as usize].apply_spell(&est, SpellId::Taunt);
                sp.has_any_dur = true;
            }
            let root = Root::new(&s);
            let mut q = Query::open(&root);
            q.fate[root.enemy_at[c_enec as usize] as usize] = Fate::Kill;
            if let Verdict::Accept(p) = decide(&root, &q) {
                assert!(
                    verify_won_plan(&s, &p.actions),
                    "B2a: accepted won plan must pass Minions::is_legal"
                );
                panic!("B2a: Grunt cannot legally bypass Taunt to kill Necro");
            }
        }

        // B2b: `disprove_universal_spells` must subtract `damage_on(necro)` AND allow `d.cell == fr.cell`
        // when `q.dest[fi]` is committed elsewhere on a winning Necromancer kill!
        {
            let mut s = base_state(roster, &[(SpellId::Fester, 1)], 0);
            let c_atk = idx(3, 3);
            let c_away = idx(2, 3);
            let c_enec = idx(4, 3);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[c_enec as usize] = encode_cell(1, Unit::NECROMANCER);
            s.set_damage_on(c_enec, 7); // 1 HP left
            s.cells[c_atk as usize] = encode_cell(0, u_grunt); // atk 1 at c_atk, committed to c_away
            let root = Root::new(&s);
            let mut q = Query::open(&root);
            q.fate[root.enemy_at[c_enec as usize] as usize] = Fate::Kill;
            q.dest[root.friend_at[c_atk as usize] as usize] = DestCommit::At(c_away);
            assert!(
                disprove(&root, &q).is_none(),
                "B2b: winning attack from origin must not be falsely rejected"
            );
        }

        // B3: Friendly `Sticky` + `Earthquake`, `3+`-hex chain, and 2-card `Stay -> Stay` relay.
        {
            // B3.1: Friendly Sticky adj to enemy `h1`, enemy (speed 1 -> wait use speed 2 via Grunt?
            // Actually Earthquake blocks speed == 0, unsticky_stats_at has speed >= 1!).
            let mut s_eq = base_state(roster, &[(SpellId::Stumble, 1)], 1);
            let c_fstick = idx(2, 3);
            let c_e = idx(3, 3);
            let c_eq = idx(4, 3);
            s_eq.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_eq.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_eq.cells[c_fstick as usize] = encode_cell(0, u_grunt);
            s_eq.cells[c_e as usize] = encode_cell(1, u_grunt);
            s_eq.set_damage_on(c_e, 1);
            // Surround `c_e` with water except `c_fstick` (committed stay? no, mover) & `c_eq` (Earthquake).
            for &nb in &[idx(3, 2), idx(4, 2), idx(2, 4), idx(3, 4)] {
                s_eq.water |= bit(nb);
            }
            {
                let est = s_eq.stats_for(0, u_grunt);
                let sp = s_eq.spells.as_deref_mut().unwrap();
                sp.unit_durs[c_fstick as usize].apply_spell(&est, SpellId::Sticky);
                sp.terrains[TerrainKind::Earthquake.index()] = c_eq;
                sp.has_any_dur = true;
            }
            let root_eq = Root::new(&s_eq);
            let mut q_eq = Query::open(&root_eq);
            q_eq.fate[root_eq.enemy_at[c_e as usize] as usize] = Fate::Stay;
            q_eq.dest[root_eq.friend_at[c_fstick as usize] as usize] = DestCommit::At(c_e);
            assert!(
                disp_tier2_may_help(&root_eq, &q_eq),
                "B3.1: friendly Sticky + Earthquake must not prune Tier 2"
            );

            // B3.2: 3x Stumble (`max_hexes >= 3`):
            // - Undamaged unchippable enemy cannot be displaced -> `false` (Wave-28 tightening);
            // - Damaged `Fate::Kill` target with `b_r != 0` -> `true` (3+-hex chain escape hatch).
            let mut s3 = base_state(roster, &[(SpellId::Stumble, 3)], 0);
            s3.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s3.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let c_e3 = idx(3, 3);
            s3.cells[c_e3 as usize] = encode_cell(1, u_grunt);
            let root3_undmg = Root::new(&s3);
            let q3_undmg = Query::open(&root3_undmg);
            assert!(
                !disp_tier2_may_help(&root3_undmg, &q3_undmg),
                "B3.2a: 3x Stumble on undamaged unchippable enemy must return false"
            );
            s3.set_damage_on(c_e3, 1);
            let root3_dmg = Root::new(&s3);
            let mut q3_dmg = Query::open(&root3_dmg);
            q3_dmg.fate[root3_dmg.enemy_at[c_e3 as usize] as usize] = Fate::Kill;
            assert!(
                disp_tier2_may_help(&root3_dmg, &q3_dmg),
                "B3.2b: 3x Stumble on damaged Kill target must return true"
            );
        }

        // N1 & B10: Doomed friendly Exile is LEGAL (plain unit frees hex for relay attacker!),
        // and `ctx_key` isolates `disps`, `combat_dooms`, `cat2a_cards`, `use_mana_well`!
        {
            let mut s = base_state(roster, &[(SpellId::Fester, 1)], 0);
            let c_g = idx(3, 2); // doomed Grunt (atk 1) on sole attack hex `h`
            let c_a = idx(2, 2); // second Grunt (atk 1) committed `At(c_g)`
            let c_e = idx(3, 3); // enemy (def 2 left -> needs G atk + G exile + A step & atk!)
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_g as usize] = encode_cell(0, u_grunt);
            s.cells[c_a as usize] = encode_cell(0, u_grunt);
            s.cells[c_e as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(c_e, 1); // 2 HP left
            // Block all other neighbors of `c_e` with water so `c_g` is the sole attack hex.
            for &nb in &[idx(2, 3), idx(4, 2), idx(4, 3), idx(2, 4), idx(3, 4)] {
                s.water |= bit(nb);
            }
            {
                let est = s.stats_for(0, u_grunt);
                let sp = s.spells.as_deref_mut().unwrap();
                sp.unit_durs[c_g as usize].apply_spell(&est, SpellId::ImpendingDoom);
                sp.has_any_dur = true;
            }
            let root = Root::new(&s);
            let mut q = Query::open(&root);
            q.fate[root.enemy_at[c_e as usize] as usize] = Fate::Kill;
            q.dest[root.friend_at[c_g as usize] as usize] = DestCommit::Exiled;
            q.dest[root.friend_at[c_a as usize] as usize] = DestCommit::At(c_g);
            assert!(
                disprove(&root, &q).is_none(),
                "N1: plain doomed friendly Exile relay must NOT be falsely rejected"
            );

            let mut w1 = TurnSpec::empty();
            let mut w2 = TurnSpec::empty();
            w1.spells.push_disp(EnemyDisp::new(idx(3, 3), idx(4, 3)));
            w2.spells.push_disp(EnemyDisp::new(idx(3, 3), idx(3, 4)));
            assert_ne!(
                ctx_key(&s, &w1),
                ctx_key(&s, &w2),
                "B10: distinct disps must produce distinct ctx_key"
            );
            let mut w3 = TurnSpec::empty();
            w3.spells.combat_dooms = 1;
            let mut w4 = TurnSpec::empty();
            w4.spells.cat2a_cards[4] = 1;
            assert_ne!(ctx_key(&s, &TurnSpec::empty()), ctx_key(&s, &w3));
            assert_ne!(ctx_key(&s, &TurnSpec::empty()), ctx_key(&s, &w4));
        }

        // N4: Non-spell-hand / 0-W5-enemy-banner board where friendly `G` carries `Undying` +
        // enemy-cast `ImpendingDoom`, attacks `E`, exiles twice, and `A` steps onto `c_g` to kill `E`.
        // Must succeed and verify across `legal::decide`, pure `TurnSat::new_with_exile`, and `turn::realize`!
        {
            let u_runner = Unit::slot(2); // def 2, canonical turn-start undamaged
            let mut s = base_state(roster, &[], 0);
            let c_g = idx(3, 2); // doomed Undying Grunt (atk 1) on sole attack hex
            let c_a = idx(2, 2); // second Grunt (atk 1)
            let c_e = idx(3, 3); // enemy Runner (def 2, 0 W5 banners)
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[c_g as usize] = encode_cell(0, u_grunt);
            s.cells[c_a as usize] = encode_cell(0, u_grunt);
            s.cells[c_e as usize] = encode_cell(1, u_runner);
            for &nb in &[idx(2, 3), idx(4, 2), idx(4, 3), idx(2, 4), idx(3, 4)] {
                s.water |= bit(nb);
            }
            {
                let est = s.stats_for(0, u_grunt);
                let sp = s.spells.as_deref_mut().unwrap();
                sp.unit_durs[c_g as usize].apply_spell(&est, SpellId::Undying);
                sp.unit_durs[c_g as usize].apply_spell(&est, SpellId::ImpendingDoom);
                sp.has_any_dur = true;
            }
            let root = Root::new(&s);
            assert!(!root.has_w5_enemy_triggers && !root.has_combat_spells && !root.has_disp_spells);
            let mut q = Query::open(&root);
            q.fate[root.enemy_at[c_e as usize] as usize] = Fate::Kill;
            q.dest[root.friend_at[c_g as usize] as usize] = DestCommit::Exiled;
            q.dest[root.friend_at[c_a as usize] as usize] = DestCommit::At(c_g);
            match decide(&root, &q) {
                Verdict::Accept(p) => {
                    sat_verify(&s, &p.spec, &p.actions)
                        .expect("N4: legal::decide static Accept must pass sat::verify");
                    let ex_cnt = p
                        .actions
                        .iter()
                        .filter(|m| matches!(m, MinionsMove::Exile { .. }))
                        .count();
                    assert_eq!(ex_cnt, 2, "N4: legal::decide must emit 2x Exile for doomed Undying");
                }
                other => panic!("N4: expected Accept from legal::decide, got {other:?}"),
            }

            let mut pure_sat = TurnSat::new(&s);
            let k_step = offset_index(c_a, c_g).unwrap();
            let fixes = [
                Fix::Fate { cell: c_e, t: TARGET_KILL },
                Fix::Move { cell: c_g, k: MOVE_EXILE },
                Fix::Move { cell: c_a, k: k_step },
            ];
            match pure_sat.complete(&fixes) {
                SatResult::Witness(w, order) => {
                    sat_verify(&s, &w, &order)
                        .expect("N4: pure TurnSat::new_with_exile must pass sat::verify");
                    let ex_cnt = order
                        .iter()
                        .filter(|m| matches!(m, MinionsMove::Exile { .. }))
                        .count();
                    assert_eq!(ex_cnt, 2, "N4: pure TurnSat must emit 2x Exile for doomed Undying");
                }
                _ => panic!("N4: pure TurnSat::new_with_exile must find Witness"),
            }

            let mut spec = TurnSpec::empty();
            spec.targets[c_e as usize] = TARGET_KILL;
            spec.moves[c_g as usize] = MOVE_EXILE;
            spec.moves[c_a as usize] = k_step;
            let r = realize(&s, &spec);
            let ex_cnt = r
                .actions
                .iter()
                .filter(|m| matches!(m, MinionsMove::Exile { .. }))
                .count();
            assert_eq!(ex_cnt, 2, "N4: turn::realize must emit 2x Exile for doomed Undying");
            let mut sim = s.clone();
            for mv in &r.actions {
                assert!(Minions::is_legal(&sim, mv), "N4: illegal realize move {mv:?}");
                sim = Minions::apply(&sim, mv);
            }
            assert!(sim.piece_at(c_e).is_none(), "N4: turn::realize must kill E");
        }
    }

    /// Pre-tightening `disp_tier2_may_help` baseline (`#237`) used to measure false-positive drop.
    fn disp_tier2_may_help_legacy(root: &Root, q: &Query) -> bool {
        if !root.has_disp_spells {
            return false;
        }
        let base = &root.base;
        let friend_committed = committed_stay_bb(root, q);
        let stays = stay_bb(root, q);
        let necro_stay_bb = root
            .enemy_necro
            .filter(|&n| q.fate[n] == Fate::Stay)
            .map_or(0, |n| bit(root.enemies[n].cell));
        let base_committed = friend_committed | stays;
        let min_non_necro_ward = root
            .enemies
            .iter()
            .filter(|en| !base.effective_stats_at(en.cell).necromancer)
            .map(|en| base.effective_stats_at(en.cell).ward)
            .min()
            .unwrap_or(0);
        let (max_casts_global, _) = root.combat_cap.max_disp_casts_and_hexes(min_non_necro_ward);
        let has_any_committed_mover = q
            .dest
            .iter()
            .enumerate()
            .any(|(f, d)| d.at().is_some_and(|c| c != root.friends[f].cell));

        for (e, en) in root.enemies.iter().enumerate() {
            let h1 = en.cell;
            let est = base.effective_stats_at(h1);
            if est.necromancer {
                continue;
            }
            let (max_casts_e, max_hexes_e) = root.combat_cap.max_disp_casts_and_hexes(est.ward);
            if max_casts_e == 0 {
                continue;
            }
            if max_hexes_e >= 3 {
                return true;
            }
            let max_r = max_hexes_e.min(2);
            let committed_no_e = if max_casts_global >= 2 {
                friend_committed | necro_stay_bb
            } else {
                base_committed & !bit(h1)
            };
            let enter_bb = enemy_can_enter_final_bb(base, h1);
            let ball = REACH_BALL[h1 as usize][max_r as usize] & !bit(h1);
            let b_r = ball & enter_bb & !committed_no_e;
            if b_r == 0 {
                continue;
            }
            let already_damaged = base.damage_on(h1) > 0;
            let abs_cnt = base.unit_dur_at(h1).absorb_count() as usize;
            let pre_hittable = already_damaged || {
                let mut total_strikes = 0usize;
                for (fi, fr) in root.friends.iter().enumerate() {
                    let fst = base.unsticky_stats_at(fr.cell);
                    if matches!(fst.attack, Attack::Damage(0)) {
                        continue;
                    }
                    let ring = attack_ring(h1, fst.range);
                    let reaches_h1 = root.reach[fi]
                        .iter()
                        .any(|d| has(ring, d.cell) && (!fst.lumbering || d.cell == fr.cell));
                    if reaches_h1 {
                        total_strikes += usize::from(root.friend_multi_cap[fi]);
                    }
                }
                let mut b3_strikes = 0usize;
                if root.has_combat_spells {
                    for s in 4..8usize {
                        if root.combat_cap.hand_cat1[s] > 0 {
                            b3_strikes += usize::from(root.combat_cap.hand_cat1[s]);
                        }
                    }
                    if b3_strikes > 0 {
                        b3_strikes += usize::from(root.combat_cap.hand_rep)
                            + usize::from(root.combat_cap.repeat_armed);
                    }
                    total_strikes += b3_strikes;
                }
                total_strikes > abs_cnt
            };
            if !pre_hittable {
                continue;
            }
            let dur = base.unit_dur_at(h1);
            if dur.has_taunt() || dur.has_sticky() {
                return true;
            }
            let unblocks_path = root.reach.iter().enumerate().any(|(fi, ds)| {
                if let DestCommit::At(dst) = q.dest[fi] {
                    if dst == h1 {
                        return true;
                    }
                    if let Some(di) = root.dest_index(fi, dst) {
                        return ds[di].blockers.iter().any(|&b| has(b, h1));
                    }
                    false
                } else if has_any_committed_mover
                    || q.fate
                        .iter()
                        .any(|&f| matches!(f, Fate::Kill | Fate::Unsummon))
                {
                    ds.iter()
                        .any(|d| d.cell == h1 || d.blockers.iter().any(|&b| has(b, h1)))
                } else {
                    false
                }
            });
            if unblocks_path {
                return true;
            }
            if q.fate[e] != Fate::Stay {
                let mut u_atk: Bb = 0;
                for h_prime in cells(b_r) {
                    u_atk |= attack_ring(h_prime, root.max_friend_range);
                }
                let any_post_reach = root.friends.iter().enumerate().any(|(fi, fr)| {
                    let fst = base.unsticky_stats_at(fr.cell);
                    if matches!(fst.attack, Attack::Damage(0)) {
                        return false;
                    }
                    root.reach[fi]
                        .iter()
                        .any(|d| has(u_atk, d.cell) && (!fst.lumbering || d.cell == fr.cell))
                });
                if any_post_reach || root.has_combat_spells {
                    return true;
                }
            }
        }
        false
    }

    fn query_to_fixes(root: &Root, q: &Query) -> Vec<Fix> {
        let mut fixes = Vec::new();
        for (ei, en) in root.enemies.iter().enumerate() {
            match q.fate[ei] {
                Fate::Open => {}
                Fate::Stay => fixes.push(Fix::Fate {
                    cell: en.cell,
                    t: TARGET_STAY,
                }),
                Fate::Kill => fixes.push(Fix::Fate {
                    cell: en.cell,
                    t: TARGET_KILL,
                }),
                Fate::Unsummon => fixes.push(Fix::Fate {
                    cell: en.cell,
                    t: TARGET_UNSUMMON,
                }),
            }
        }
        for (fi, fr) in root.friends.iter().enumerate() {
            match q.dest[fi] {
                DestCommit::Open => {}
                DestCommit::Exiled => fixes.push(Fix::Move {
                    cell: fr.cell,
                    k: MOVE_EXILE,
                }),
                DestCommit::At(dst) => {
                    if let Some(k) = offset_index(fr.cell, dst) {
                        fixes.push(Fix::Move { cell: fr.cell, k });
                    }
                }
            }
        }
        fixes
    }

    /// Real brute-force atomic `Minions` DFS (over moves, cycles, attacks, exile, combat & disp
    /// spells up to `max_depth`) returning `Some(actions)` iff any legal atomic sequence satisfies
    /// `(root, q)`.
    fn brute_force_combat_dfs(
        root: &Root,
        q: &Query,
        max_depth: usize,
        max_nodes: usize,
    ) -> Option<Vec<MinionsMove>> {
        fn state_fp(s: &MinionsState, rem_depth: usize) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (rem_depth as u64);
            let mix = |h: &mut u64, v: u64| {
                *h ^= v;
                *h = h.wrapping_mul(0x0100_0000_01b3);
            };
            for i in 0..NUM_CELLS {
                if s.cells[i] != 0 || s.pstate[i] != 0 {
                    mix(
                        &mut h,
                        ((i as u64) << 16) | ((s.cells[i] as u64) << 8) | (s.pstate[i] as u64),
                    );
                }
            }
            if let Some(sp) = s.spells.as_deref() {
                mix(&mut h, (sp.mana as u8) as u64);
                mix(&mut h, u64::from(sp.inf_mana));
                mix(&mut h, u64::from(sp.repeat_spell));
                mix(&mut h, sp.force_backed as u64);
                mix(&mut h, (sp.force_backed >> 64) as u64);
                for (si, &cnt) in sp.cold.hands[0].iter().enumerate() {
                    if cnt > 0 {
                        mix(&mut h, ((si as u64) << 8) | u64::from(cnt));
                    }
                }
            }
            h
        }

        fn rec(
            root: &Root,
            q: &Query,
            cur: &MinionsState,
            acts: &mut Vec<MinionsMove>,
            disps: &mut Vec<EnemyDisp>,
            rem_depth: usize,
            nodes: &mut usize,
            max_nodes: usize,
            seen: &mut HashSet<u64>,
        ) -> Option<Vec<MinionsMove>> {
            if verify_and_build_plan(root, q, acts.clone(), disps).is_some() {
                return Some(acts.clone());
            }
            if rem_depth == 0 || *nodes >= max_nodes || cur.winner != 0 || cur.post_reset_same_turn
            {
                return None;
            }
            *nodes += 1;
            let fp = state_fp(cur, rem_depth);
            if !seen.insert(fp) {
                return None;
            }
            let legal = Minions::legal_moves(cur);
            for mv in legal {
                match mv {
                    MinionsMove::Move { .. }
                    | MinionsMove::Cycle { .. }
                    | MinionsMove::Attack { .. }
                    | MinionsMove::AttackSplit { .. }
                    | MinionsMove::Exile { .. }
                    | MinionsMove::CastSpell { .. }
                    | MinionsMove::CastSpell2 { .. } => {}
                    _ => continue,
                }
                let next = Minions::apply(cur, &mv);
                acts.push(mv);
                let pushed_disp = match mv {
                    MinionsMove::CastSpell2 {
                        spell,
                        target,
                        target2,
                    } if spell.is_cat2a_disp() && (target2 as usize) < NUM_CELLS => {
                        disps.push(EnemyDisp::new(target, target2));
                        true
                    }
                    _ => false,
                };
                if let Some(found) = rec(
                    root,
                    q,
                    &next,
                    acts,
                    disps,
                    rem_depth - 1,
                    nodes,
                    max_nodes,
                    seen,
                ) {
                    return Some(found);
                }
                if pushed_disp {
                    disps.pop();
                }
                acts.pop();
            }
            None
        }

        let mut acts = Vec::new();
        let mut disps = Vec::new();
        let mut nodes = 0usize;
        let mut seen = HashSet::new();
        rec(
            root,
            q,
            &root.base,
            &mut acts,
            &mut disps,
            max_depth,
            &mut nodes,
            max_nodes,
            &mut seen,
        )
    }

    #[test]
    fn disp_tier2_5000_diff_soundness_and_fp_drop() {
        let grunt = UnitDef::new(1, 1, 1, 3, 1, 1, false, false, false, false);
        let brute = UnitDef::new(3, 1, 3, 4, 1, 1, false, false, false, false);
        let runner = UnitDef::new(2, 1, 1, 2, 2, 1, false, false, false, false);
        let archer = UnitDef::new(2, 1, 1, 2, 1, 2, false, false, false, false);
        let lumber = UnitDef::new(3, 1, 3, 4, 1, 1, false, true, false, false);
        let wisp = UnitDef::new(1, 1, 1, 1, 1, 1, false, false, false, false);
        let roster = UnitTable::from_slice(&[grunt, brute, runner, archer, lumber, wisp]);
        let units = [
            Unit::slot(0),
            Unit::slot(1),
            Unit::slot(2),
            Unit::slot(3),
            Unit::slot(4),
            Unit::slot(5),
        ];

        // 0. Contested-hex positive sanity test (`#243`):
        // Two friendly Grunts (atk 1, spd 1) at (2,3) and (3,2) both compete for ONE hex (3,3)
        // adjacent to enemy Grunt (def 3, dmg 1 -> 2 HP left) at (4,3); all other neighbors of
        // (4,3) are water EXCEPT (4,4) (where e can be Stumbled so (3,4) opens for the 2nd Grunt?
        // Simpler: (3,3) is the ONLY non-water neighbor of (4,3) reachable by Grunt A at (2,3) and
        // Grunt B at (3,2); displacing e from (4,3) -> (3,4) makes (2,4) a NEW attack hex for A
        // (or (2,3) is already adj to (3,4)!) so A stays at (2,3), B moves to (3,3), both hit!).
        {
            let mut sc = base_state(roster, &[(SpellId::Stumble, 1)], 1);
            let c_a = idx(2, 3);
            let c_b = idx(3, 2);
            let c_e = idx(4, 3);
            let c_hp = idx(3, 4);
            sc.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
            sc.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
            sc.cells[c_a as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1, spd 1
            sc.cells[c_b as usize] = encode_cell(0, Unit::slot(0)); // Grunt atk 1, spd 1
            sc.cells[c_e as usize] = encode_cell(1, Unit::slot(0)); // def 3, dmg 1 -> needs 2 hits
            sc.set_damage_on(c_e, 1);
            // Surround c_e=(4,3) with water except c_shared=(3,3) and c_hp=(3,4) so BOTH A and B
            // only reach c_e from contested hex (3,3)! (dist((2,3),(3,4))=1, dist((3,3),(3,4))=1!)
            for &w in &[
                idx(4, 2),
                idx(5, 2),
                idx(5, 3),
                idx(4, 4),
                idx(2, 2),
                idx(2, 4),
                idx(3, 5),
                idx(4, 5),
            ] {
                sc.water |= bit(w);
            }
            // Note: c_a=(2,3) -> neighbors (1,3),(2,2-w),(3,2-B),(3,3),(2,4-w),(1,4).
            // c_a can reach c_e=(4,3) ONLY via (3,3). c_b=(3,2) can reach c_e ONLY via (3,3).
            // After Stumble (4,3)->(3,4), c_a at (2,3) is NOT adj to (4,3) but IS adj to (3,4)
            // (new attack hex (2,3) in ring((3,4)) \ ring((4,3))!), while c_b moves to (3,3) and hits (3,4)!
            let root_c = Root::new(&sc);
            let mut q_c = Query::open(&root_c);
            q_c.fate[root_c.enemy_at[c_e as usize] as usize] = Fate::Kill;
            q_c.fate[root_c.enemy_at[idx(9, 9) as usize] as usize] = Fate::Stay;
            // Commit `c_a` to stay at `(2,3)` so it cannot exile-relay through `(3,3)` for a
            // 0-disp kill against `c_e` (`def = 3, damage_on = 1 -> need = 2`).
            q_c.dest[root_c.friend_at[c_a as usize] as usize] = DestCommit::At(c_a);
            let fixes_c = query_to_fixes(&root_c, &q_c);
            assert!(
                matches!(
                    spell_combat_complete(&sc, &fixes_c),
                    SatResult::Refuted(_)
                ),
                "contested-hex board must be statically infeasible (0-disp)"
            );
            assert!(
                disp_tier2_may_help(&root_c, &q_c),
                "contested-hex board MUST keep disp_tier2_may_help == true (#243)!"
            );
            assert!(
                brute_force_combat_dfs(&root_c, &q_c, 5, 4000).is_some(),
                "brute-force DFS must find the contested-hex Stumble realization!"
            );
            let _ = c_hp;
        }

        // 1. 5,200 randomized Wave-6 boards: verify ZERO false negatives vs `disp_tier3_search`
        //    and measure exact legacy vs tightened `disp_tier2_may_help == true` FP drop!
        let mut rng = ChaCha8Rng::seed_from_u64(0xD15A_5000);
        let disp_pool = [
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::ForceBack,
            SpellId::WildCard,
            SpellId::Trap,
        ];
        let combat_pool = [
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
            SpellId::CriticalHit,
            SpellId::Cleave,
            SpellId::Sunder,
            SpellId::ManaWell,
            SpellId::Repeat,
        ];

        let mut total_cases = 0usize;
        let mut static_refuted = 0usize;
        let mut tier3_rescued = 0usize;
        let mut old_true_all = 0usize;
        let mut new_true_all = 0usize;
        let mut old_true_refuted = 0usize;
        let mut new_true_refuted = 0usize;

        for case in 0..5200usize {
            let mut hand = vec![(disp_pool[rng.gen_range(0..disp_pool.len())], 1u8)];
            if rng.gen_bool(0.15) {
                let d2 = disp_pool[rng.gen_range(0..disp_pool.len())];
                if let Some(entry) = hand.iter_mut().find(|(s, _)| *s == d2) {
                    entry.1 += 1;
                } else {
                    hand.push((d2, 1));
                }
            }
            // Add 0..=2 combat spells (skewed toward Cat 1a/1b/ManaWell as in real selfplay hands,
            // plus B3/Repeat coverage).
            let n_extra = rng.gen_range(0..=2);
            for _ in 0..n_extra {
                let sp = if rng.gen_bool(0.75) {
                    combat_pool[rng.gen_range(0..4)] // Fester/Dismember/Unsummon/CriticalHit
                } else {
                    combat_pool[rng.gen_range(4..combat_pool.len())] // Cleave/Sunder/ManaWell/Repeat
                };
                if let Some(entry) = hand.iter_mut().find(|(s, _)| *s == sp) {
                    entry.1 += 1;
                } else {
                    hand.push((sp, 1));
                }
            }
            let mana = rng.gen_range(0i8..=3);
            let mut s = base_state(roster, &hand, mana);
            s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
            if rng.gen_bool(0.08) {
                s.spells.as_deref_mut().unwrap().repeat_spell = true;
            }

            let s_has_cs = has_combat_spells(&s);
            let contested_layout = case % 5 == 0;
            let mut friends = Vec::new();
            let mut enemies = Vec::new();
            if contested_layout {
                // Contested-hex cluster on (2..6, 2..6) with random water obstacles.
                let ce = idx(4, 4);
                let eu = units[rng.gen_range(0..units.len())];
                s.cells[ce as usize] = encode_cell(1, eu);
                let def = s.stats_for(1, eu).defense;
                if s_has_cs && def > 1 && rng.gen_bool(0.5) {
                    s.set_damage_on(ce, rng.gen_range(1..def));
                }
                enemies.push(ce);
                for _ in 0..rng.gen_range(2..=4) {
                    let c = idx(rng.gen_range(2..7), rng.gen_range(2..7));
                    if s.cells[c as usize] == 0 {
                        s.water |= bit(c);
                    }
                }
                for _ in 0..rng.gen_range(2..=3) {
                    for _ in 0..16 {
                        let c = idx(rng.gen_range(2..7), rng.gen_range(2..7));
                        if s.cells[c as usize] == 0 && !has(s.water, c) {
                            s.cells[c as usize] =
                                encode_cell(0, units[rng.gen_range(0..units.len())]);
                            friends.push(c);
                            break;
                        }
                    }
                }
            } else {
                for _ in 0..rng.gen_range(2..=4) {
                    for _ in 0..16 {
                        let c = idx(rng.gen_range(1..8), rng.gen_range(1..8));
                        if s.cells[c as usize] == 0 {
                            s.cells[c as usize] =
                                encode_cell(0, units[rng.gen_range(0..units.len())]);
                            friends.push(c);
                            break;
                        }
                    }
                }
                for _ in 0..rng.gen_range(1..=3) {
                    for _ in 0..16 {
                        let c = idx(rng.gen_range(1..8), rng.gen_range(1..8));
                        if s.cells[c as usize] == 0 {
                            let eu = units[rng.gen_range(0..units.len())];
                            s.cells[c as usize] = encode_cell(1, eu);
                            let def = s.stats_for(1, eu).defense;
                            if s_has_cs && def > 1 && rng.gen_bool(0.4) {
                                s.set_damage_on(c, rng.gen_range(1..def));
                            }
                            if rng.gen_bool(0.1) {
                                let est = s.stats_for(1, eu);
                                let sp = s.spells.as_deref_mut().unwrap();
                                let d_sp = match rng.gen_range(0..5) {
                                    0 => SpellId::Taunt,
                                    1 => SpellId::Sticky,
                                    2 => SpellId::Absorb,
                                    3 => SpellId::Undying,
                                    _ => SpellId::SoulCatcher,
                                };
                                sp.unit_durs[c as usize].apply_spell(&est, d_sp);
                                sp.has_any_dur = true;
                            }
                            enemies.push(c);
                            break;
                        }
                    }
                }
            }
            if friends.is_empty() || enemies.is_empty() {
                continue;
            }

            let root = Root::new(&s);
            let mut q = Query::open(&root);
            // Mix partial Stage::Fates, partial Stage::Moves, and complete queries.
            let mode = case % 3;
            for (ei, en) in root.enemies.iter().enumerate() {
                if en.cell == idx(9, 9) {
                    q.fate[ei] = if mode == 0 && rng.gen_bool(0.3) {
                        Fate::Open
                    } else {
                        Fate::Stay
                    };
                    continue;
                }
                q.fate[ei] = if mode == 0 && rng.gen_bool(0.4) {
                    Fate::Open
                } else {
                    match rng.gen_range(0..10) {
                        0..=5 => Fate::Kill,
                        6..=8 => Fate::Stay,
                        _ => Fate::Unsummon,
                    }
                };
            }
            if mode >= 1 {
                for (fi, fr) in root.friends.iter().enumerate() {
                    if fr.cell == idx(0, 0) {
                        if mode == 2 {
                            q.dest[fi] = DestCommit::At(fr.cell);
                        }
                        continue;
                    }
                    if mode == 2 || rng.gen_bool(0.6) {
                        let ds = &root.reach[fi];
                        let pick = ds[rng.gen_range(0..ds.len())].cell;
                        q.dest[fi] = DestCommit::At(pick);
                    }
                }
            }

            let old_res = disp_tier2_may_help_legacy(&root, &q);
            let new_res = disp_tier2_may_help(&root, &q);
            total_cases += 1;
            if old_res {
                old_true_all += 1;
            }
            if new_res {
                new_true_all += 1;
            }

            let is_repeat_armed = s.spells.as_deref().is_some_and(|sp| sp.repeat_spell);
            let fixes = query_to_fixes(&root, &q);
            if !is_repeat_armed
                && matches!(
                    spell_combat_complete(&s, &fixes),
                    SatResult::Refuted(_)
                )
            {
                static_refuted += 1;
                if old_res {
                    old_true_refuted += 1;
                }
                if new_res {
                    new_true_refuted += 1;
                }
                if let Some(plan) = disp_tier3_search(&root, &q) {
                    tier3_rescued += 1;
                    if !new_res {
                        let static_acts: Vec<MinionsMove> = plan
                            .actions
                            .iter()
                            .copied()
                            .filter(|m| !matches!(m, MinionsMove::CastSpell2 { .. }))
                            .collect();
                        let static_ok = verify_and_build_plan(&root, &q, static_acts.clone(), &[]).is_some();
                        let dmgs: Vec<(u8, u16)> = root
                            .enemies
                            .iter()
                            .map(|en| (en.cell, s.damage_on(en.cell)))
                            .collect();
                        let durs: Vec<(u8, _)> = root
                            .enemies
                            .iter()
                            .map(|en| (en.cell, s.unit_dur_at(en.cell)))
                            .collect();
                        panic!(
                            "FALSE NEGATIVE on case={case}: old_res={old_res} static_ok={static_ok} hand={hand:?} mana={mana} dmgs={dmgs:?} durs={durs:?} q.fate={:?} q.dest={:?} enemies={:?} friends={:?} actions={:?}",
                            q.fate, q.dest, root.enemies, root.friends, plan.actions
                        );
                    }
                }
            }
        }

        // 2. Real brute-force atomic `Minions` DFS ground-truth oracle on `>= 420` mini-boards
        //    (including contested-hex boards!) whenever `disp_tier2_may_help == false` & static fails!
        let mut dfs_checked = 0usize;
        let mut dfs_contested_checked = 0usize;
        let mut dfs_case = 0usize;
        while dfs_checked < 420 && dfs_case < 8000 {
            dfs_case += 1;
            let contested = dfs_case % 3 == 0;
            let mut hand = vec![(disp_pool[rng.gen_range(0..disp_pool.len())], 1u8)];
            if rng.gen_bool(0.5) {
                let sp = combat_pool[rng.gen_range(0..4)]; // Fester/Dismember/Unsummon/CriticalHit
                hand.push((sp, 1));
            }
            let mana = rng.gen_range(0i8..=2);
            let mut s = base_state(roster, &hand, mana);
            // Place both Necromancers far away in opposite corners separated by water so DFS focuses
            // 100% on the mini-board combat cluster without wasted necro moves!
            s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
            for &w in &[idx(1, 0), idx(0, 1)] {
                s.water |= bit(w);
            }
            let s_has_cs = has_combat_spells(&s);
            // Mini-board 4x4 patch at (3..7, 3..7).
            let mut enemies = Vec::new();
            let n_en = rng.gen_range(1..=2);
            for _ in 0..n_en {
                for _ in 0..16 {
                    let c = idx(rng.gen_range(3..7), rng.gen_range(3..7));
                    if s.cells[c as usize] == 0 {
                        let eu = units[rng.gen_range(0..units.len())];
                        s.cells[c as usize] = encode_cell(1, eu);
                        let def = s.stats_for(1, eu).defense;
                        if s_has_cs && def > 1 && rng.gen_bool(0.45) {
                            s.set_damage_on(c, rng.gen_range(1..def));
                        }
                        enemies.push(c);
                        break;
                    }
                }
            }
            if contested {
                for _ in 0..rng.gen_range(2..=4) {
                    let c = idx(rng.gen_range(3..7), rng.gen_range(3..7));
                    if s.cells[c as usize] == 0 {
                        s.water |= bit(c);
                    }
                }
            }
            let mut friends = Vec::new();
            let n_fr = rng.gen_range(1..=2);
            for _ in 0..n_fr {
                for _ in 0..16 {
                    let c = idx(rng.gen_range(3..7), rng.gen_range(3..7));
                    if s.cells[c as usize] == 0 && !has(s.water, c) {
                        s.cells[c as usize] = encode_cell(0, units[rng.gen_range(0..units.len())]);
                        friends.push(c);
                        break;
                    }
                }
            }
            if friends.is_empty() || enemies.is_empty() {
                continue;
            }
            let root = Root::new(&s);
            let mut q = Query::open(&root);
            for (ei, en) in root.enemies.iter().enumerate() {
                if en.cell == idx(9, 9) {
                    q.fate[ei] = Fate::Stay;
                    continue;
                }
                q.fate[ei] = match rng.gen_range(0..4) {
                    0..=1 => Fate::Kill,
                    2 => Fate::Stay,
                    _ => Fate::Open,
                };
            }
            for (fi, fr) in root.friends.iter().enumerate() {
                if fr.cell == idx(0, 0) {
                    q.dest[fi] = DestCommit::At(fr.cell);
                    continue;
                }
                if rng.gen_bool(0.55) {
                    let ds = &root.reach[fi];
                    q.dest[fi] = DestCommit::At(ds[rng.gen_range(0..ds.len())].cell);
                }
            }
            if disp_tier2_may_help(&root, &q) {
                continue;
            }
            let fixes = query_to_fixes(&root, &q);
            if !matches!(
                spell_combat_complete(&s, &fixes),
                SatResult::Refuted(_)
            ) {
                continue;
            }
            dfs_checked += 1;
            if contested {
                dfs_contested_checked += 1;
            }
            let found = brute_force_combat_dfs(&root, &q, 5, 3000);
            assert!(
                found.is_none(),
                "BRUTE-FORCE DFS FALSE NEGATIVE on dfs_case={dfs_case} (contested={contested}): disp_tier2_may_help==false & static Refuted, but DFS found {found:?}!"
            );
        }

        let old_rate_all = 100.0 * (old_true_all as f64) / (total_cases.max(1) as f64);
        let new_rate_all = 100.0 * (new_true_all as f64) / (total_cases.max(1) as f64);
        let old_rate_ref = 100.0 * (old_true_refuted as f64) / (static_refuted.max(1) as f64);
        let new_rate_ref = 100.0 * (new_true_refuted as f64) / (static_refuted.max(1) as f64);
        let fp_drop_pct = if old_true_refuted > 0 {
            100.0 * ((old_true_refuted - new_true_refuted) as f64) / (old_true_refuted as f64)
        } else {
            0.0
        };
        eprintln!(
            "[disp_tier2_5000] total={total_cases} static_refuted={static_refuted} tier3_rescued={tier3_rescued} \
             all_true: old={old_true_all} ({old_rate_all:.1}%) -> new={new_true_all} ({new_rate_all:.1}%) | \
             refuted_true: old={old_true_refuted} ({old_rate_ref:.1}%) -> new={new_true_refuted} ({new_rate_ref:.1}%, drop={fp_drop_pct:.1}%) | \
             dfs_oracle={dfs_checked} (contested={dfs_contested_checked}) FN=0"
        );
        assert!(total_cases >= 5000, "expected >= 5000 cases");
        assert!(dfs_checked >= 400, "expected >= 400 brute-force DFS cases, got {dfs_checked}");
        assert!(
            dfs_contested_checked >= 80,
            "expected >= 80 contested-hex DFS cases, got {dfs_contested_checked}"
        );
        assert!(
            new_true_refuted < old_true_refuted,
            "expected tightened disp_tier2_may_help to drop false positives"
        );
    }

    #[test]
    fn check_exile_with_end_release_guard_terrain_and_midturn() {
        let roster = w6_roster();
        let u_grunt = Unit::slot(0); // atk 1, def 3, spd 1
        let u_brute = Unit::slot(1); // atk 3, def 4, spd 1
        let u_runner = Unit::slot(2); // atk 2, def 2, spd 2
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);

        // 1. Unclearable Flood terrain blocking a non-flying Runner from crossing `h_flood`:
        //    `verify_plan_for_release` MUST reject an illegal terrain-crossing `Plan` even in
        //    release semantics, and a valid plan on the same unclearable terrain board passes.
        {
            let mut s = base_state(roster, &[], 0);
            let f_run = idx(3, 3);
            let h_flood = idx(3, 4);
            let h_dst = idx(3, 5);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f_run as usize] = encode_cell(0, u_runner);
            s.spells.as_deref_mut().unwrap().terrains[TerrainKind::Flood.index()] = h_flood;
            assert!(s.has_any_terrain_or_blockade());

            // Construct an illegal terrain-crossing plan (`Move { from: f_run, to: h_flood }`).
            let mut bad_spec = TurnSpec::empty();
            bad_spec.moves[n0 as usize] = 0;
            bad_spec.moves[f_run as usize] = offset_index(f_run, h_flood).unwrap();
            let illegal_plan = Plan {
                actions: vec![MinionsMove::Move {
                    from: f_run,
                    to: h_flood,
                }],
                spec: bad_spec,
                won: false,
                end: s.clone(),
            };
            assert!(
                !verify_plan_for_release(&s, &illegal_plan),
                "Fix 1A: verify_plan_for_release must reject illegal Flood-crossing move"
            );

            // Legal stay/move avoiding the unclearable Flood still accepts via `check_with_end`.
            let mut ok_spec = TurnSpec::empty();
            ok_spec.moves[n0 as usize] = 0;
            ok_spec.moves[f_run as usize] = offset_index(f_run, idx(2, 3)).unwrap();
            let ok_res = check_with_end(&s, &ok_spec, &[n1], &[n0, f_run]);
            match ok_res {
                Some(Ok((_, acts, Some(_)))) => {
                    let mut sim = s.clone();
                    for mv in &acts {
                        assert!(Minions::is_legal(&sim, mv), "illegal move {mv:?}");
                        sim = Minions::apply(&sim, mv);
                    }
                }
                other => panic!("expected legal terrain plan to accept with end_opt, got {other:?}"),
            }

            // Moving directly into unclearable Flood is rejected (not falsely accepted).
            let mut flood_spec = TurnSpec::empty();
            flood_spec.moves[n0 as usize] = 0;
            flood_spec.moves[f_run as usize] = offset_index(f_run, h_flood).unwrap();
            assert!(
                !matches!(check_with_end(&s, &flood_spec, &[n1], &[n0, f_run]), Some(Ok(_))),
                "Fix 1A: check_with_end must never accept moving non-flier onto unclearable Flood"
            );
            let _ = h_dst;
        }

        // 2. Unclearable Blockade + unencoded `force_backed` enemy where `legal::decide` returns
        //    an ILLEGAL `Verdict::Accept(p)` (attacking a force_backed target): `check_with_end`
        //    MUST reject the illegal witness in release mode and return `None` (`Undecided`) without
        //    poisoning `EXACT_CACHE` or tripping `debug_assert!`.
        {
            let mut s = base_state(roster, &[], 0);
            let f_brk = idx(3, 3);
            let e_tgt = idx(3, 4);
            let h_blk = idx(4, 4);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[f_brk as usize] = encode_cell(0, u_brute); // atk 3 kills u_grunt (def 3)
            s.cells[e_tgt as usize] = encode_cell(1, u_grunt);
            {
                let sp = s.spells.as_deref_mut().unwrap();
                sp.blockades[1] |= bit(h_blk); // unclearable opponent blockade
                sp.force_backed |= bit(e_tgt); // unencoded mid-turn attack immunity
            }
            let mut spec = TurnSpec::empty();
            spec.targets[e_tgt as usize] = TARGET_KILL;
            spec.targets[n1 as usize] = TARGET_STAY;
            spec.moves[n0 as usize] = 0;
            spec.moves[f_brk as usize] = 0;

            // Precondition: raw `decide` returns `Verdict::Accept` with an illegal attack on `e_tgt`.
            let root = Root::new(&s);
            let q = query_from(&root, &spec, &[e_tgt, n1], &[n0, f_brk]);
            match decide(&root, &q) {
                Verdict::Accept(p) => {
                    assert!(
                        !verify_plan_for_release(&s, &p),
                        "precondition: raw decide plan must be illegal on force_backed target"
                    );
                }
                other => panic!("precondition: expected raw decide Accept, got {other:?}"),
            }

            // `check_with_end` MUST catch it and return `None` (never `Some(Ok(_))`).
            assert!(
                check_with_end(&s, &spec, &[e_tgt, n1], &[n0, f_brk]).is_none(),
                "Fix 1A: check_with_end must return None when decide produces an illegal witness"
            );
        }

        // 3. Unencoded mid-turn state (`crit_stacks`, `repeat_spell`, enemy `doom_count`):
        //    when `legal::decide` returns `Verdict::Reject(_)`, `check_with_end` MUST return
        //    `None` (`Undecided`, matching `terrain_solve.rs:2702`), NEVER a false `Some(Err(_))`!
        {
            let mut s_crit = base_state(roster, &[], 0);
            let f_g = idx(3, 3);
            let e_g = idx(3, 4);
            s_crit.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s_crit.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s_crit.cells[f_g as usize] = encode_cell(0, u_grunt); // atk 1
            s_crit.cells[e_g as usize] = encode_cell(1, u_grunt); // def 3
            s_crit.spells.as_deref_mut().unwrap().crit_stacks[e_g as usize] = 1;

            let mut spec = TurnSpec::empty();
            spec.targets[e_g as usize] = TARGET_KILL;
            spec.targets[n1 as usize] = TARGET_STAY;
            spec.moves[n0 as usize] = 0;
            spec.moves[f_g as usize] = 0;

            let root = Root::new(&s_crit);
            let q = query_from(&root, &spec, &[e_g, n1], &[n0, f_g]);
            assert!(
                matches!(decide(&root, &q), Verdict::Reject(_)),
                "precondition: raw decide rejects 1-atk vs 3-def even with crit_stacks=1"
            );
            assert!(
                check_with_end(&s_crit, &spec, &[e_g, n1], &[n0, f_g]).is_none(),
                "Fix 1A(ii): check_with_end must suppress Verdict::Reject on crit_stacks"
            );

            // Also verify `repeat_spell = true` suppresses `Verdict::Reject`.
            let mut s_rep = s_crit.clone();
            {
                let sp = s_rep.spells.as_deref_mut().unwrap();
                sp.crit_stacks[e_g as usize] = 0;
                sp.repeat_spell = true;
            }
            let r_rep = Root::new(&s_rep);
            let q_rep = query_from(&r_rep, &spec, &[e_g, n1], &[n0, f_g]);
            assert!(matches!(decide(&r_rep, &q_rep), Verdict::Reject(_)));
            assert!(
                check_with_end(&s_rep, &spec, &[e_g, n1], &[n0, f_g]).is_none(),
                "Fix 1A(ii): check_with_end must suppress Verdict::Reject on repeat_spell"
            );

            // Also verify enemy `doom_count > 0` suppresses `Verdict::Reject`.
            let mut s_doom = s_crit.clone();
            {
                let est = s_doom.effective_stats_at(e_g);
                let sp = s_doom.spells.as_deref_mut().unwrap();
                sp.crit_stacks[e_g as usize] = 0;
                sp.unit_durs[e_g as usize].apply_spell(&est, SpellId::ImpendingDoom);
                sp.has_any_dur = true;
            }
            let r_doom = Root::new(&s_doom);
            let q_doom = query_from(&r_doom, &spec, &[e_g, n1], &[n0, f_g]);
            assert!(matches!(decide(&r_doom, &q_doom), Verdict::Reject(_)));
            assert!(
                check_with_end(&s_doom, &spec, &[e_g, n1], &[n0, f_g]).is_none(),
                "Fix 1A(ii): check_with_end must suppress Verdict::Reject on enemy doom_count"
            );
        }
    }

    /// Wave 27 (`#974`, `#975`): `verify_and_build_plan` must enforce per-cell kill-vs-unsummon
    /// fates (rejecting swapped Kill/Unsummon and `Open`+`Unsummon` swaps on identical units) AND
    /// clear `enemy_cur[c] = NO_CELL` on removal so displacing a surviving enemy onto a killed
    /// enemy's vacated cell still classifies both cells accurately and matches `sat_verify`.
    #[test]
    fn wave27_verify_and_build_plan_per_cell_fates_and_vacated_disp() {
        let roster = w6_roster();
        let u_grunt = Unit::slot(0);
        let n0 = idx(0, 0);
        let n1 = idx(6, 6);
        let e_a = idx(3, 3);
        let e_b = idx(3, 4);

        // 1. Two identical Grunts: `e_a` unsummoned, `e_b` killed.
        {
            let mut s = base_state(
                roster,
                &[(SpellId::Unsummon, 1), (SpellId::Dismember, 1)],
                6,
            );
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[e_a as usize] = encode_cell(1, u_grunt);
            s.cells[e_b as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(e_a, 1);
            s.set_damage_on(e_b, 1);
            let root = Root::new(&s);
            let actions = vec![
                MinionsMove::CastSpell {
                    spell: SpellId::Unsummon,
                    target: e_a,
                },
                MinionsMove::CastSpell {
                    spell: SpellId::Dismember,
                    target: e_b,
                },
            ];

            // Swapped `(e_a: Kill, e_b: Unsummon)` MUST be rejected.
            let mut spec_swap = TurnSpec::empty();
            spec_swap.moves[n0 as usize] = 0;
            spec_swap.targets[n1 as usize] = TARGET_STAY;
            spec_swap.targets[e_a as usize] = TARGET_KILL;
            spec_swap.targets[e_b as usize] = TARGET_UNSUMMON;
            let q_swap = query_from(&root, &spec_swap, &[n1, e_a, e_b], &[n0]);
            assert!(
                verify_and_build_plan(&root, &q_swap, actions.clone(), &[]).is_none(),
                "verify_and_build_plan must reject swapped Kill/Unsummon on identical Grunts"
            );

            // `Open` on `e_a` + `Unsummon` on `e_b` MUST be rejected (`e_b` was killed!).
            let mut spec_open_bad = TurnSpec::empty();
            spec_open_bad.moves[n0 as usize] = 0;
            spec_open_bad.targets[n1 as usize] = TARGET_STAY;
            spec_open_bad.targets[e_b as usize] = TARGET_UNSUMMON;
            let q_open_bad = query_from(&root, &spec_open_bad, &[n1, e_b], &[n0]);
            assert!(
                verify_and_build_plan(&root, &q_open_bad, actions.clone(), &[]).is_none(),
                "verify_and_build_plan must reject Open+Unsummon when the Unsummon target was killed"
            );

            // True `(e_a: Unsummon, e_b: Kill)` and `(e_a: Open, e_b: Kill)` MUST pass and agree with `sat_verify`.
            let mut spec_true = TurnSpec::empty();
            spec_true.moves[n0 as usize] = 0;
            spec_true.targets[n1 as usize] = TARGET_STAY;
            spec_true.targets[e_a as usize] = TARGET_UNSUMMON;
            spec_true.targets[e_b as usize] = TARGET_KILL;
            let q_true = query_from(&root, &spec_true, &[n1, e_a, e_b], &[n0]);
            let plan = verify_and_build_plan(&root, &q_true, actions.clone(), &[])
                .expect("verify_and_build_plan must accept true per-cell fates");
            assert_eq!(plan.spec.targets[e_a as usize], TARGET_UNSUMMON);
            assert_eq!(plan.spec.targets[e_b as usize], TARGET_KILL);
            assert!(sat_verify(&s, &plan.spec, &plan.actions).is_ok());

            let q_open_ok = query_from(&root, &spec_true, &[n1, e_b], &[n0]);
            let plan_open = verify_and_build_plan(&root, &q_open_ok, actions, &[])
                .expect("verify_and_build_plan must classify Open e_a as TARGET_UNSUMMON");
            assert_eq!(plan_open.spec.targets[e_a as usize], TARGET_UNSUMMON);
            assert_eq!(plan_open.spec.targets[e_b as usize], TARGET_KILL);
            assert!(sat_verify(&s, &plan_open.spec, &plan_open.actions).is_ok());
        }

        // 2. Kill `e_a`, then `Stumble` surviving `e_b` onto `e_a`'s vacated cell:
        //    `e_a` must stay classified `TARGET_KILL` (not falsely alive via `e_b`!).
        {
            let mut s = base_state(
                roster,
                &[(SpellId::Dismember, 1), (SpellId::Stumble, 1)],
                6,
            );
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            s.cells[e_a as usize] = encode_cell(1, u_grunt);
            s.cells[e_b as usize] = encode_cell(1, u_grunt);
            s.set_damage_on(e_a, 1);
            s.set_damage_on(e_b, 1);
            let root = Root::new(&s);
            let actions = vec![
                MinionsMove::CastSpell {
                    spell: SpellId::Dismember,
                    target: e_a,
                },
                MinionsMove::CastSpell2 {
                    spell: SpellId::Stumble,
                    target: e_b,
                    target2: e_a,
                },
            ];
            let disps = [EnemyDisp { src: e_b, dst: e_a }];
            let mut spec = TurnSpec::empty();
            spec.moves[n0 as usize] = 0;
            spec.targets[n1 as usize] = TARGET_STAY;
            spec.targets[e_a as usize] = TARGET_KILL;
            spec.targets[e_b as usize] = TARGET_STAY;
            let q = query_from(&root, &spec, &[n1, e_a, e_b], &[n0]);
            let plan = verify_and_build_plan(&root, &q, actions, &disps)
                .expect("verify_and_build_plan must track killed e_a separately from displaced e_b");
            assert_eq!(plan.spec.targets[e_a as usize], TARGET_KILL);
            assert_eq!(plan.spec.targets[e_b as usize], TARGET_STAY);
            assert!(sat_verify(&s, &plan.spec, &plan.actions).is_ok());
        }
    }

    /// Pre-Wave-30 reference `disp_tier3_search` (no `s1` pre-check, no relevance filter, no memo)
    /// used for 2,000+ query witness-regression differential testing and call-reduction benchmarking.
    fn disp_tier3_search_legacy(root: &Root, q: &Query) -> Option<Plan> {
        if !root.has_disp_spells {
            return None;
        }
        let base = &root.base;
        let base_committed = committed_stay_bb(root, q) | stay_bb(root, q);
        let nf = root.friends.len();
        let ne = root.enemies.len();
        let mut budget = 32usize;

        let mut f_range = [0u8; NUM_CELLS];
        let mut f_chip_pos = [0 as Bb; NUM_CELLS];
        for (fi, fr) in root.friends.iter().enumerate() {
            let fst = base.unsticky_stats_at(fr.cell);
            f_range[fi] = fst.range;
            if matches!(fst.attack, Attack::Damage(0)) {
                continue;
            }
            let can_atk = base.can_attack_piece(fr.cell, fr.unit);
            let already_atk = (base.pstate[fr.cell as usize] & ATTACKED) != 0;
            if !can_atk && !already_atk {
                continue;
            }
            f_chip_pos[fi] = if can_atk {
                match q.dest[fi] {
                    DestCommit::At(dst) => {
                        let mut b = bit(fr.cell);
                        if !fst.lumbering || dst == fr.cell {
                            b |= bit(dst);
                        }
                        b
                    }
                    DestCommit::Open | DestCommit::Exiled => {
                        if fst.lumbering || !base.can_move_piece(fr.cell) {
                            bit(fr.cell)
                        } else {
                            let mut rbb = bit(fr.cell);
                            for d in &root.reach[fi] {
                                rbb |= bit(d.cell);
                            }
                            rbb
                        }
                    }
                }
            } else {
                bit(fr.cell)
            };
        }

        let mw_opts: &[bool] = if !root.combat_cap.base_inf && root.combat_cap.hand_mw > 0 {
            &[false, true]
        } else {
            &[false]
        };
        let has_dstumble = root.combat_cap.hand_cat2a[1] > 0;

        let mut s1_scratch: Option<MinionsState> = None;
        let mut sm_scratch: Option<MinionsState> = None;
        let mut acts: Vec<MinionsMove> = Vec::with_capacity(16);
        let mut m_acts: Vec<MinionsMove> = Vec::with_capacity(4);
        let mut h_cands = [0u8; NUM_CELLS];
        let mut f_pos = [0u8; NUM_CELLS];
        let mut e_cur = [0u8; NUM_CELLS];
        let mut disp_steps = [EnemyDisp::new(0, 0); 4];

        for (e, en) in root.enemies.iter().enumerate() {
            let h1 = en.cell;
            let est = base.unsticky_stats_at(h1);
            if est.necromancer || !root.combat_cap.can_afford_any_disp(est.ward) {
                continue;
            }
            if base.damage_on(h1) == 0 {
                if est.defense <= 1 || base.is_force_backed(h1) {
                    continue;
                }
                let any_reach_h1 = (0..nf).any(|fi| {
                    f_chip_pos[fi] != 0 && (f_chip_pos[fi] & attack_ring(h1, f_range[fi])) != 0
                });
                if !any_reach_h1 {
                    continue;
                }
            }
            let max_r = root.combat_cap.max_disp_radius(est.ward);
            let committed_no_e = base_committed & !bit(h1);
            let enter_bb = enemy_can_enter_final_bb(base, h1);
            let b_r =
                (REACH_BALL[h1 as usize][max_r as usize] & !bit(h1)) & enter_bb & !committed_no_e;
            if b_r == 0 {
                continue;
            }

            let mut nh = 0usize;
            for hp in cells(b_r) {
                h_cands[nh] = hp;
                nh += 1;
            }
            h_cands[..nh].sort_unstable_by_key(|&hp| (dist(h1, hp), hp));

            for &h_prime in &h_cands[..nh] {
                if budget == 0 {
                    return None;
                }
                if let Some((sd, _)) = base.piece_at(h_prime) {
                    if sd != base.side || !base.can_move_piece(h_prime) {
                        continue;
                    }
                    let fi_blk = root.friend_at[h_prime as usize] as usize;
                    if !matches!(q.dest[fi_blk], DestCommit::Open)
                        && !matches!(q.dest[fi_blk], DestCommit::At(d) if d != h_prime)
                    {
                        continue;
                    }
                }
                let d12 = dist(h1, h_prime);
                if d12 == 2
                    && !has_dstumble
                    && (dilate(bit(h1)) & dilate(bit(h_prime)) & enter_bb) == 0
                {
                    continue;
                }
                budget -= 1;

                for &use_mw in mw_opts {
                    let s1 = match &mut s1_scratch {
                        Some(s) => {
                            s.clone_from(base);
                            s
                        }
                        None => s1_scratch.insert(base.clone()),
                    };
                    acts.clear();
                    for fi in 0..nf {
                        f_pos[fi] = root.friends[fi].cell;
                    }
                    if use_mw {
                        let mv = MinionsMove::CastSpell {
                            spell: SpellId::ManaWell,
                            target: NO_CELL,
                        };
                        if Minions::is_legal(s1, &mv) {
                            *s1 = Minions::apply(s1, &mv);
                            acts.push(mv);
                        }
                    }
                    if let Some((sd, _)) = s1.piece_at(h_prime) {
                        if sd != base.side {
                            continue;
                        }
                        let fi_blk = root.friend_at[h_prime as usize] as usize;
                        let dst_opt = match q.dest[fi_blk] {
                            DestCommit::At(d) if d != h_prime => Some(d),
                            DestCommit::Open => {
                                let reach_bb =
                                    s1.move_reach_raw(h_prime) & s1.empty_bb() & !bit(h1);
                                cells(reach_bb).next()
                            }
                            _ => None,
                        };
                        let Some(d_clr) = dst_opt else { continue };
                        let mv = MinionsMove::Move {
                            from: h_prime,
                            to: d_clr,
                        };
                        if !Minions::is_legal(s1, &mv) {
                            continue;
                        }
                        *s1 = Minions::apply(s1, &mv);
                        acts.push(mv);
                        f_pos[fi_blk] = d_clr;
                    }
                    if s1.damage_on(h1) == 0 {
                        let mut chipped_safe = false;
                        if s1.unit_dur_at(h1).absorb_count() == 0 {
                            let rem_hp = s1.effective_defense_at(h1);
                            let h1_pers = s1.effective_persistent_at(h1);
                            for fi in 0..nf {
                                let p = f_pos[fi];
                                if matches!(q.dest[fi], DestCommit::At(d) if d != p) {
                                    continue;
                                }
                                let Some((sd, u)) = s1.piece_at(p) else {
                                    continue;
                                };
                                if sd != base.side || !s1.can_attack_piece(p, u) {
                                    continue;
                                }
                                let fst = s1.unsticky_stats_at(p);
                                if dist(p, h1) > u32::from(fst.range) || !s1.taunt_allows(p, h1) {
                                    continue;
                                }
                                let mv = match fst.attack {
                                    Attack::Damage(0) => None,
                                    Attack::Damage(_) if fst.flurry && rem_hp > 1 => {
                                        Some(MinionsMove::AttackSplit {
                                            from: p,
                                            to: h1,
                                            dmg: 1,
                                        })
                                    }
                                    Attack::Damage(d) if u16::from(d) < rem_hp => {
                                        Some(MinionsMove::Attack { from: p, to: h1 })
                                    }
                                    Attack::Unsummon(_) if h1_pers && rem_hp > 1 => {
                                        Some(MinionsMove::Attack { from: p, to: h1 })
                                    }
                                    _ => None,
                                };
                                if let Some(m) = mv {
                                    if Minions::is_legal(s1, &m) {
                                        *s1 = Minions::apply(s1, &m);
                                        acts.push(m);
                                        chipped_safe = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if !chipped_safe {
                            if let Some(chips) = Minions::choose_doom_chips(s1, &[h1]) {
                                let mut ok = true;
                                for mv in chips {
                                    if !Minions::is_legal(s1, &mv) {
                                        ok = false;
                                        break;
                                    }
                                    *s1 = Minions::apply(s1, &mv);
                                    acts.push(mv);
                                }
                                if !ok {
                                    continue;
                                }
                            } else {
                                let mut chipped = false;
                                for fi in 0..nf {
                                    let p = f_pos[fi];
                                    if !s1.can_move_piece(p) {
                                        continue;
                                    }
                                    let fst = s1.unsticky_stats_at(p);
                                    if fst.lumbering || matches!(fst.attack, Attack::Damage(0)) {
                                        continue;
                                    }
                                    let ring = attack_ring(h1, fst.range);
                                    let cand_m = match q.dest[fi] {
                                        DestCommit::At(d) if has(ring, d) => bit(d),
                                        DestCommit::Open => s1.move_reach_raw(p) & ring,
                                        _ => 0,
                                    } & s1.empty_bb()
                                        & !bit(h_prime);
                                    for m in cells(cand_m) {
                                        let mv = MinionsMove::Move { from: p, to: m };
                                        if !Minions::is_legal(s1, &mv) {
                                            continue;
                                        }
                                        let s_try = Minions::apply(s1, &mv);
                                        if let Some(chips) =
                                            Minions::choose_doom_chips(&s_try, &[h1])
                                        {
                                            let mut s_c = s_try;
                                            let mut ok_c = true;
                                            for cmv in &chips {
                                                if !Minions::is_legal(&s_c, cmv) {
                                                    ok_c = false;
                                                    break;
                                                }
                                                s_c = Minions::apply(&s_c, cmv);
                                            }
                                            if ok_c && s_c.damage_on(h1) > 0 {
                                                *s1 = s_c;
                                                acts.push(mv);
                                                acts.extend(chips);
                                                f_pos[fi] = m;
                                                chipped = true;
                                                break;
                                            }
                                        }
                                    }
                                    if chipped {
                                        break;
                                    }
                                }
                                if !chipped {
                                    continue;
                                }
                            }
                        }
                    }
                    if s1.piece_at(h1).is_none_or(|(sd, _)| sd == base.side)
                        || s1.damage_on(h1) == 0
                    {
                        continue;
                    }

                    let mut disp_applied = false;
                    let mut n_disp = 0usize;
                    if d12 == 1 {
                        let allow_fb = q.fate[e] == Fate::Stay
                            || (root.has_combat_spells
                                && (root.combat_cap.hand_cat1[SpellId::Fester.index()]
                                    | root.combat_cap.hand_cat1[SpellId::Dismember.index()]
                                    | root.combat_cap.hand_cat1[SpellId::Unsummon.index()]
                                    | root.combat_cap.hand_cat2a[3]
                                    | root.combat_cap.hand_cat2a[4])
                                    > 0);
                        let candidates: &[SpellId] = if allow_fb {
                            &[
                                SpellId::ForceBack,
                                SpellId::Stumble,
                                SpellId::WildCard,
                                SpellId::Trap,
                                SpellId::DoubleStumble,
                            ]
                        } else {
                            &[
                                SpellId::Stumble,
                                SpellId::Trap,
                                SpellId::WildCard,
                                SpellId::DoubleStumble,
                            ]
                        };
                        for &sp in candidates {
                            let mv = MinionsMove::CastSpell2 {
                                spell: sp,
                                target: h1,
                                target2: h_prime,
                            };
                            if Minions::is_legal(s1, &mv) {
                                *s1 = Minions::apply(s1, &mv);
                                acts.push(mv);
                                disp_steps[n_disp] = EnemyDisp::new(h1, h_prime);
                                n_disp += 1;
                                disp_applied = true;
                                break;
                            }
                        }
                    } else if d12 == 2 {
                        let mv_ds = MinionsMove::CastSpell2 {
                            spell: SpellId::DoubleStumble,
                            target: h1,
                            target2: h_prime,
                        };
                        if Minions::is_legal(s1, &mv_ds) {
                            *s1 = Minions::apply(s1, &mv_ds);
                            acts.push(mv_ds);
                            disp_steps[n_disp] = EnemyDisp::new(h1, h_prime);
                            n_disp += 1;
                            disp_applied = true;
                        } else {
                            let mids =
                                dilate(bit(h1)) & dilate(bit(h_prime)) & s1.empty_bb() & enter_bb;
                            'chain: for h_mid in cells(mids) {
                                let step1_sp = [
                                    SpellId::Stumble,
                                    SpellId::ForceBack,
                                    SpellId::WildCard,
                                    SpellId::Trap,
                                ];
                                for &sp1 in &step1_sp {
                                    let mv1 = MinionsMove::CastSpell2 {
                                        spell: sp1,
                                        target: h1,
                                        target2: h_mid,
                                    };
                                    if !Minions::is_legal(s1, &mv1) {
                                        continue;
                                    }
                                    for use_rep in [false, true] {
                                        let s_m = match &mut sm_scratch {
                                            Some(s) => {
                                                s.clone_from(s1);
                                                s
                                            }
                                            None => sm_scratch.insert(s1.clone()),
                                        };
                                        m_acts.clear();
                                        if use_rep {
                                            let rmv = MinionsMove::CastSpell {
                                                spell: SpellId::Repeat,
                                                target: NO_CELL,
                                            };
                                            if !Minions::is_legal(s_m, &rmv) {
                                                continue;
                                            }
                                            *s_m = Minions::apply(s_m, &rmv);
                                            m_acts.push(rmv);
                                        }
                                        if !Minions::is_legal(s_m, &mv1) {
                                            continue;
                                        }
                                        *s_m = Minions::apply(s_m, &mv1);
                                        m_acts.push(mv1);
                                        for &sp2 in &step1_sp {
                                            let mv2 = MinionsMove::CastSpell2 {
                                                spell: sp2,
                                                target: h_mid,
                                                target2: h_prime,
                                            };
                                            if Minions::is_legal(s_m, &mv2) {
                                                *s_m = Minions::apply(s_m, &mv2);
                                                m_acts.push(mv2);
                                                s1.clone_from(s_m);
                                                acts.extend_from_slice(&m_acts);
                                                disp_steps[n_disp] = EnemyDisp::new(h1, h_mid);
                                                disp_steps[n_disp + 1] =
                                                    EnemyDisp::new(h_mid, h_prime);
                                                n_disp += 2;
                                                disp_applied = true;
                                                break 'chain;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !disp_applied {
                        continue;
                    }

                    for ei in 0..ne {
                        e_cur[ei] = root.enemies[ei].cell;
                    }
                    e_cur[e] = h_prime;
                    for _round in 0..4 {
                        let mut progress = false;
                        for fi in 0..nf {
                            if let DestCommit::At(dst) = q.dest[fi] {
                                let p = f_pos[fi];
                                if p != dst {
                                    let mv = MinionsMove::Move { from: p, to: dst };
                                    if Minions::is_legal(s1, &mv) {
                                        *s1 = Minions::apply(s1, &mv);
                                        acts.push(mv);
                                        f_pos[fi] = dst;
                                        progress = true;
                                    }
                                }
                            }
                        }
                        for ei in 0..ne {
                            let ec = e_cur[ei];
                            if !matches!(q.fate[ei], Fate::Kill | Fate::Unsummon) {
                                continue;
                            }
                            if s1.piece_at(ec).is_none_or(|(sd, _)| sd == base.side) {
                                continue;
                            }
                            let want_uns = q.fate[ei] == Fate::Unsummon;
                            for fi in 0..nf {
                                if !matches!(q.dest[fi], DestCommit::Open) {
                                    continue;
                                }
                                let p = f_pos[fi];
                                if !s1.can_move_piece(p) {
                                    continue;
                                }
                                let fst = s1.unsticky_stats_at(p);
                                if fst.lumbering || matches!(fst.attack, Attack::Damage(0)) {
                                    continue;
                                }
                                if dist(p, ec) <= u32::from(fst.range) {
                                    continue;
                                }
                                let ring = attack_ring(ec, fst.range);
                                if let Some(m) =
                                    cells(s1.move_reach_raw(p) & s1.empty_bb() & ring).next()
                                {
                                    let mv = MinionsMove::Move { from: p, to: m };
                                    if Minions::is_legal(s1, &mv) {
                                        *s1 = Minions::apply(s1, &mv);
                                        acts.push(mv);
                                        f_pos[fi] = m;
                                        progress = true;
                                        break;
                                    }
                                }
                            }
                            for fi in 0..nf {
                                if s1.piece_at(ec).is_none_or(|(sd, _)| sd == base.side) {
                                    break;
                                }
                                let p = f_pos[fi];
                                let Some((sd, u)) = s1.piece_at(p) else {
                                    continue;
                                };
                                if sd != base.side || !s1.can_attack_piece(p, u) {
                                    continue;
                                }
                                let fst = s1.unsticky_stats_at(p);
                                if dist(p, ec) > u32::from(fst.range) || !s1.taunt_allows(p, ec) {
                                    continue;
                                }
                                if want_uns && !matches!(fst.attack, Attack::Unsummon(_)) {
                                    continue;
                                }
                                let mv = MinionsMove::Attack { from: p, to: ec };
                                if Minions::is_legal(s1, &mv) {
                                    *s1 = Minions::apply(s1, &mv);
                                    acts.push(mv);
                                    progress = true;
                                }
                            }
                            let b1_fin = if want_uns {
                                [
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Unsummon,
                                        target: ec,
                                    },
                                    MinionsMove::CastSpell2 {
                                        spell: SpellId::WildCard,
                                        target: ec,
                                        target2: WILD_CARD_MODE_UNSUMMON,
                                    },
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Fester,
                                        target: ec,
                                    },
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Trap,
                                        target: ec,
                                    },
                                ]
                            } else {
                                [
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Fester,
                                        target: ec,
                                    },
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Dismember,
                                        target: ec,
                                    },
                                    MinionsMove::CastSpell2 {
                                        spell: SpellId::WildCard,
                                        target: ec,
                                        target2: WILD_CARD_MODE_DAMAGE,
                                    },
                                    MinionsMove::CastSpell {
                                        spell: SpellId::Trap,
                                        target: ec,
                                    },
                                ]
                            };
                            for _ in 0..3 {
                                if s1.piece_at(ec).is_none_or(|(sd, _)| sd == base.side) {
                                    break;
                                }
                                let mut any = false;
                                for mv in b1_fin {
                                    if Minions::is_legal(s1, &mv) {
                                        *s1 = Minions::apply(s1, &mv);
                                        acts.push(mv);
                                        progress = true;
                                        any = true;
                                        break;
                                    }
                                }
                                if !any {
                                    break;
                                }
                            }
                        }
                        if !progress {
                            break;
                        }
                    }
                    for fi in 0..nf {
                        if q.dest[fi] == DestCommit::Exiled {
                            let mv = MinionsMove::Exile { at: f_pos[fi] };
                            if Minions::is_legal(s1, &mv) {
                                *s1 = apply_clearing_exile(s1, f_pos[fi], Some(&mut acts));
                            }
                        }
                    }
                    let e_survived = s1.piece_at(h_prime).is_some_and(|(sd, _)| sd != base.side);
                    let rec_disps: &[EnemyDisp] =
                        if e_survived { &disp_steps[..n_disp] } else { &[] };
                    if let Some(plan) = verify_and_build_plan(root, q, acts.clone(), rec_disps) {
                        return Some(plan);
                    }
                }
            }
        }
        None
    }

    #[test]
    fn w30_max_disp_casts_zero_alloc_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x30_d159_ca57);
        for _ in 0..5_000 {
            let mut cap = CombatSpellCap::default();
            cap.base_inf = rng.gen_bool(0.15);
            cap.hand_mw = rng.gen_range(0..=2);
            cap.hand_rep = rng.gen_range(0..=3);
            cap.repeat_armed = rng.gen_bool(0.25);
            cap.m0 = rng.gen_range(-2..=6);
            cap.h0 = rng.gen_range(0..=10);
            for slot in &mut cap.hand_cat2a {
                *slot = rng.gen_range(0..=3);
            }
            let ward = rng.gen_range(0..=3u8);
            let got = cap.max_disp_casts_and_hexes(ward);

            // Reference Vec + sort_by_key implementation.
            let w = i32::from(ward);
            let [c_st, c_ds, c_fb, c_wc, c_tr] = cap.hand_cat2a;
            let expected = if (c_st | c_ds | c_fb | c_wc | c_tr) == 0 {
                (0u8, 0u8)
            } else {
                let cheapest_dup = |for_hexes: bool| -> (i32, i32, u8) {
                    if for_hexes && c_ds > 0 {
                        (0, 1 + w, 2)
                    } else if c_fb > 0 {
                        (1, w, 1)
                    } else if c_st > 0 {
                        (0, w, 1)
                    } else if c_ds > 0 {
                        (0, 1 + w, 2)
                    } else {
                        (0, 1 + w, 1)
                    }
                };
                let eval = |for_hexes: bool| -> (u8, u8) {
                    let mut pool: Vec<(i32, i32, i32, u8)> = Vec::new();
                    if cap.repeat_armed {
                        let (cant, mana, hx) = cheapest_dup(for_hexes);
                        pool.push((0, cant, mana, hx));
                    }
                    for _ in 0..cap.hand_rep.min(4) {
                        let (cant, mana, hx) = cheapest_dup(for_hexes);
                        pool.push((1, cant, 1 + mana, hx));
                    }
                    for _ in 0..c_fb.min(4) {
                        pool.push((1, 1, w, 1));
                    }
                    for _ in 0..c_st.min(4) {
                        pool.push((1, 0, w, 1));
                    }
                    for _ in 0..c_ds.min(4) {
                        pool.push((1, 0, 1 + w, 2));
                    }
                    for _ in 0..c_wc.saturating_add(c_tr).min(4) {
                        pool.push((1, 0, 1 + w, 1));
                    }
                    if for_hexes {
                        pool.sort_by_key(|&(nc, cant, mana, hx)| (u8::MAX - hx, mana - cant, nc));
                    } else {
                        pool.sort_by_key(|&(nc, cant, mana, _)| (mana - cant, nc));
                    }
                    let (mut snc, mut sc, mut sm, mut casts, mut hx_sum) = (0, 0, 0, 0u8, 0u8);
                    for &(nc, cant, mana, hx) in &pool {
                        if cap.can_afford(snc + nc, sc + cant, sm + mana) {
                            snc += nc;
                            sc += cant;
                            sm += mana;
                            casts = casts.saturating_add(1);
                            hx_sum = hx_sum.saturating_add(hx);
                        }
                    }
                    (casts, hx_sum)
                };
                let (ca, ha) = eval(false);
                let (cb, hb) = eval(true);
                (ca.max(cb), ha.max(hb))
            };
            assert_eq!(got, expected);
        }
    }

    /// Wave 30 Track 3 differential test + microbench across `>= 2,000` disp-holding queries:
    /// proves 0 witness regressions vs `disp_tier3_search_legacy`, 0 memo-on vs memo-off diffs,
    /// `>= 95%` `verify_and_build_plan` call reduction, and significant wall-clock speedup.
    #[test]
    fn w30_disp_tier3_differential_2k_and_bench() {
        let roster = w6_roster();
        let u_grunt = Unit::slot(0); // 1/3 spd1
        let u_brute = Unit::slot(1); // 3/4 spd1
        let u_runner = Unit::slot(2); // 1/2 spd2
        let disp_spells = [
            SpellId::Stumble,
            SpellId::DoubleStumble,
            SpellId::ForceBack,
            SpellId::WildCard,
            SpellId::Trap,
        ];
        let extra_spells = [
            SpellId::ManaWell,
            SpellId::Repeat,
            SpellId::Fester,
            SpellId::Dismember,
            SpellId::Unsummon,
        ];
        let mut rng = ChaCha8Rng::seed_from_u64(0x30_73_d159_2026);

        let mut cases: Vec<(Root, Query)> = Vec::with_capacity(2_400);
        let mut attempts = 0usize;
        while cases.len() < 2_200 && attempts < 40_000 {
            attempts += 1;
            let mut hand: Vec<(SpellId, u8)> = Vec::new();
            let n_disp_cards = rng.gen_range(1..=3);
            for _ in 0..n_disp_cards {
                hand.push((disp_spells[rng.gen_range(0..disp_spells.len())], rng.gen_range(1..=2)));
            }
            if rng.gen_bool(0.55) {
                hand.push((extra_spells[rng.gen_range(0..extra_spells.len())], 1));
            }
            if rng.gen_bool(0.25) {
                hand.push((SpellId::ManaWell, 1));
            }
            let mana = rng.gen_range(0..=5);
            let mut s = base_state(roster, &hand, mana);
            // Place Necromancers and compact skirmish cluster in center `2..=6` so disp interactions are dense.
            let mut used: Bb = 0;
            let mut pick_cell = |rng: &mut ChaCha8Rng, lo: u8, hi: u8| -> u8 {
                loop {
                    let c = idx(rng.gen_range(lo..=hi), rng.gen_range(lo..=hi));
                    if !has(used, c) {
                        used |= bit(c);
                        return c;
                    }
                }
            };
            let n0 = pick_cell(&mut rng, 1, 7);
            let n1 = pick_cell(&mut rng, 1, 7);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let n_friends = rng.gen_range(2..=4);
            let n_enemies = rng.gen_range(2..=4);
            let units = [u_grunt, u_brute, u_runner];
            for _ in 0..n_friends {
                let c = pick_cell(&mut rng, 2, 6);
                let u = units[rng.gen_range(0..units.len())];
                s.cells[c as usize] = encode_cell(0, u);
            }
            for _ in 0..n_enemies {
                let c = pick_cell(&mut rng, 2, 6);
                let u = units[rng.gen_range(0..units.len())];
                s.cells[c as usize] = encode_cell(1, u);
                if rng.gen_bool(0.5) {
                    s.set_damage_on(c, 1);
                }
                if rng.gen_bool(0.15) {
                    let est = s.unsticky_stats_at(c);
                    let dur_sp = match rng.gen_range(0..3) {
                        0 => SpellId::Taunt,
                        1 => SpellId::Sticky,
                        _ => SpellId::Absorb,
                    };
                    if let Some(sp) = s.spells.as_deref_mut() {
                        sp.unit_durs[c as usize].apply_spell(&est, dur_sp);
                        sp.has_any_dur = true;
                    }
                }
            }
            let root = Root::new(&s);
            if !root.has_disp_spells {
                continue;
            }
            for _q_try in 0..3 {
                if cases.len() >= 2_200 {
                    break;
                }
                let mut q = Query::open(&root);
                for (ei, en) in root.enemies.iter().enumerate() {
                    if en.unit == Unit::NECROMANCER {
                        q.fate[ei] = if rng.gen_bool(0.85) {
                            Fate::Stay
                        } else {
                            Fate::Open
                        };
                    } else {
                        q.fate[ei] = match rng.gen_range(0..10) {
                            0..=3 => Fate::Kill,
                            4 => Fate::Unsummon,
                            5..=7 => Fate::Stay,
                            _ => Fate::Open,
                        };
                    }
                }
                for (fi, fr) in root.friends.iter().enumerate() {
                    q.dest[fi] = match rng.gen_range(0..10) {
                        0..=4 => {
                            let d = &root.reach[fi][rng.gen_range(0..root.reach[fi].len())];
                            DestCommit::At(d.cell)
                        }
                        5 if fr.unit != Unit::NECROMANCER => DestCommit::Exiled,
                        _ => DestCommit::Open,
                    };
                }
                if !disp_tier2_may_help(&root, &q) {
                    continue;
                }
                // Filter to queries that actually reach `disp_tier3_search` in `legal::decide`
                // (neither `decide_static` nor `fpt_spell_lift` already accepted).
                if matches!(decide_static(&root, &q), Verdict::Accept(_)) {
                    continue;
                }
                if root.has_combat_spells && fpt_spell_lift(&root, &q).is_some() {
                    continue;
                }
                cases.push((Root::new(&s), q));
            }
        }
        assert!(
            cases.len() >= 2_000,
            "expected >= 2,000 disp-holding queries, got {}",
            cases.len()
        );

        // Append 15% exact repeats to exercise TLS memo hits!
        let n_unique = cases.len();
        let n_repeats = n_unique / 7;
        for i in 0..n_repeats {
            let src = &cases[i];
            cases.push((Root::new(&src.0.base), src.1.clone()));
        }

        // Clear memo before benchmarking.
        DISP_T3_MEMO.with(|c| c.borrow_mut().clear());

        // 1. Legacy run.
        VERIFY_BUILD_PLAN_CALLS.with(|c| c.set(0));
        let t_leg = Instant::now();
        let mut leg_hits = Vec::with_capacity(cases.len());
        let mut leg_wins = 0usize;
        for (root, q) in &cases {
            let p = disp_tier3_search_legacy(root, q);
            if p.is_some() {
                leg_wins += 1;
            }
            leg_hits.push(p.is_some());
        }
        let leg_elapsed = t_leg.elapsed();
        let leg_verify_calls = VERIFY_BUILD_PLAN_CALLS.with(Cell::get);

        // 2. New `disp_tier3_search` (memo OFF).
        DISP_T3_MEMO_DISABLED.with(|c| c.set(true));
        VERIFY_BUILD_PLAN_CALLS.with(|c| c.set(0));
        let t_nomemo = Instant::now();
        let mut nomemo_hits = Vec::with_capacity(cases.len());
        let mut new_wins = 0usize;
        let mut regressions = 0usize;
        for (idx_case, (root, q)) in cases.iter().enumerate() {
            let p = disp_tier3_search(root, q);
            if let Some(ref plan) = p {
                assert!(
                    verify_and_build_plan(
                        root,
                        q,
                        plan.actions.clone(),
                        plan.spec.spells.disps_slice(),
                    )
                    .is_some(),
                    "new disp_tier3_search returned unverified plan on case {idx_case}"
                );
                // Don't count our own test re-verification against `new_verify_calls`.
                VERIFY_BUILD_PLAN_CALLS.with(|c| c.set(c.get().saturating_sub(1)));
                new_wins += 1;
            }
            if leg_hits[idx_case] && p.is_none() {
                regressions += 1;
            }
            nomemo_hits.push(p.is_some());
        }
        let nomemo_elapsed = t_nomemo.elapsed();
        let nomemo_verify_calls = VERIFY_BUILD_PLAN_CALLS.with(Cell::get);

        // 3. New `disp_tier3_search` (memo ON).
        DISP_T3_MEMO_DISABLED.with(|c| c.set(false));
        DISP_T3_MEMO.with(|c| c.borrow_mut().clear());
        VERIFY_BUILD_PLAN_CALLS.with(|c| c.set(0));
        let t_memo = Instant::now();
        let mut memo_diffs = 0usize;
        for (idx_case, (root, q)) in cases.iter().enumerate() {
            let p = disp_tier3_search(root, q);
            if p.is_some() != nomemo_hits[idx_case] {
                memo_diffs += 1;
            }
            if let Some(ref plan) = p {
                assert!(
                    verify_and_build_plan(
                        root,
                        q,
                        plan.actions.clone(),
                        plan.spec.spells.disps_slice(),
                    )
                    .is_some(),
                    "memoized disp_tier3_search returned unverified plan on case {idx_case}"
                );
                VERIFY_BUILD_PLAN_CALLS.with(|c| c.set(c.get().saturating_sub(1)));
            }
        }
        let memo_elapsed = t_memo.elapsed();
        let memo_verify_calls = VERIFY_BUILD_PLAN_CALLS.with(Cell::get);

        let reduction_pct = if leg_verify_calls > 0 {
            100.0 * (1.0 - (nomemo_verify_calls as f64) / (leg_verify_calls as f64))
        } else {
            100.0
        };
        let speedup_nomemo = leg_elapsed.as_secs_f64() / nomemo_elapsed.as_secs_f64().max(1e-9);
        let speedup_memo = leg_elapsed.as_secs_f64() / memo_elapsed.as_secs_f64().max(1e-9);
        eprintln!(
            "[w30_disp_tier3_2k] queries={} (unique={n_unique}, repeats={n_repeats}) | \
             legacy_hits={leg_wins} new_hits={new_wins} regressions={regressions} memo_diffs={memo_diffs} | \
             verify_calls: legacy={leg_verify_calls} -> new_nomemo={nomemo_verify_calls} (cut={reduction_pct:.2}%), new_memo={memo_verify_calls} | \
             time: legacy={:.1}ms -> nomemo={:.1}ms ({speedup_nomemo:.2}x), memo={:.1}ms ({speedup_memo:.2}x)",
            cases.len(),
            leg_elapsed.as_secs_f64() * 1e3,
            nomemo_elapsed.as_secs_f64() * 1e3,
            memo_elapsed.as_secs_f64() * 1e3,
        );
        assert_eq!(
            regressions, 0,
            "disp_tier3_search must have 0 witness regressions vs legacy"
        );
        assert_eq!(
            memo_diffs, 0,
            "disp_tier3_search memo-on must match memo-off on 100% of queries"
        );
        assert!(
            leg_wins > 0 && new_wins >= leg_wins,
            "expected positive witness hits (legacy={leg_wins}, new={new_wins})"
        );
        assert!(
            reduction_pct >= 95.0,
            "expected >= 95% verify_and_build_plan call reduction, got {reduction_pct:.2}% (legacy={leg_verify_calls}, new={nomemo_verify_calls})"
        );
    }
}

#[cfg(test)]
mod wave31_t3_board_root_tests {
    use std::sync::Arc;
    use std::time::Instant;

    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::{
        board_root_cache_stats, clear_board_root_cache, committed_stay_bb, disp_tier2_may_help,
        enemy_can_enter_final_bb, stay_bb, BoardRoot, DestCommit, Fate, Query, Root,
    };
    use crate::bitboard::{bit, cells, has};
    use crate::game::{
        attack_ring, encode_cell, MinionsState, ATTACKED, PHASE_ATTACK, REACH_BALL,
    };
    use crate::map::{idx, NUM_CELLS};
    use crate::spells::{SpellId, FULL_46_SPELL_MASK};
    use crate::units::{Attack, RosterRef, TerrainKind, Unit, UnitDef, UnitTable, CAT_SORCERER};

    fn w31_roster() -> RosterRef {
        let grunt = UnitDef::new(1, 1, 1, 3, 1, 1, false, false, false, false);
        let brute = UnitDef::new(2, 1, 2, 4, 1, 1, false, false, false, false);
        let tank = UnitDef::new(3, 1, 1, 5, 1, 1, false, false, false, false);
        let flurry4 = UnitDef::new(4, 1, 4, 3, 1, 1, false, false, false, false)
            .with_keywords(true, false);
        let pers4 = UnitDef::new(4, 1, 1, 4, 1, 1, false, false, true, false);
        let runner = UnitDef::new(2, 1, 1, 2, 2, 1, false, false, false, false);
        let lumber = UnitDef::new(3, 1, 3, 4, 1, 1, true, false, false, false);
        let archer = UnitDef::new(2, 1, 1, 2, 1, 2, false, false, false, false);
        let ward_tank = UnitDef::new(3, 1, 1, 5, 1, 1, false, false, false, false).with_ward(true);
        UnitTable::from_slice(&[
            grunt,
            brute,
            tank,
            flurry4,
            pers4,
            CAT_SORCERER,
            runner,
            lumber,
            archer,
            ward_tank,
        ])
    }

    /// Reference unoptimized `disp_tier2_may_help` matching pre-Wave-31 `legal.rs` verbatim.
    fn disp_tier2_may_help_ref(root: &Root, q: &Query) -> bool {
        if !root.has_disp_spells {
            return false;
        }
        let base = &root.base;
        let cap = &root.combat_cap;
        let has_non_necro_b3 =
            root.has_combat_spells && (cap.hand_cat1[4] | cap.hand_cat1[5] | cap.hand_cat1[6]) > 0;
        let has_necro_b3 = root.has_combat_spells && cap.hand_cat1[7] > 0;
        let has_b3 = has_non_necro_b3 || has_necro_b3;
        let hand_trap = cap.hand_cat2a[4];
        let has_multi_trap =
            hand_trap >= 2 || (hand_trap >= 1 && (cap.hand_rep > 0 || cap.repeat_armed));
        let has_any_kill_or_uns = q
            .fate
            .iter()
            .any(|&f| matches!(f, Fate::Kill | Fate::Unsummon));
        let necro_may_die = root.enemy_necro.is_some_and(|ne| q.fate[ne] != Fate::Stay);
        let friend_committed = committed_stay_bb(root, q);
        let stays = stay_bb(root, q);
        let necro_stay_bb = root
            .enemy_necro
            .filter(|&n| q.fate[n] == Fate::Stay)
            .map_or(0, |n| bit(root.enemies[n].cell));
        let base_committed = friend_committed | stays;
        let mut min_non_necro_ward = u8::MAX;
        for en in &root.enemies {
            if !base.unit_def_for(1 - base.side, en.unit).is_necro() {
                let w = base.effective_ward_at(en.cell);
                if w < min_non_necro_ward {
                    min_non_necro_ward = w;
                }
            }
        }
        let min_non_necro_ward = if min_non_necro_ward == u8::MAX {
            0
        } else {
            min_non_necro_ward
        };
        let (max_casts_global, _) = cap.max_disp_casts_and_hexes(min_non_necro_ward);
        let has_any_committed_mover = q
            .dest
            .iter()
            .enumerate()
            .any(|(f, d)| d.at().is_some_and(|c| c != root.friends[f].cell));

        let mut b3_strikes = 0usize;
        if root.has_combat_spells {
            for s in 4..8usize {
                if cap.hand_cat1[s] > 0 {
                    b3_strikes += usize::from(cap.hand_cat1[s]);
                }
            }
            if b3_strikes > 0 {
                b3_strikes += usize::from(cap.hand_rep) + usize::from(cap.repeat_armed);
            }
        }

        let nf = root.friends.len();
        let mut f_atk = [Attack::Damage(0); NUM_CELLS];
        let mut f_range = [0u8; NUM_CELLS];
        let mut f_flurry = [false; NUM_CELLS];
        let mut f_necro = [false; NUM_CELLS];
        let mut f_can_atk = [false; NUM_CELLS];
        let mut f_eff_pos = [0u128; NUM_CELLS];
        let mut f_b3_pos = [0u128; NUM_CELLS];
        for (fi, fr) in root.friends.iter().enumerate() {
            let fst = base.unsticky_stats_at(fr.cell);
            f_atk[fi] = fst.attack;
            f_range[fi] = fst.range;
            f_flurry[fi] = fst.flurry;
            f_necro[fi] = fst.necromancer;
            if matches!(fst.attack, Attack::Damage(0)) {
                continue;
            }
            let can_atk = base.can_attack_piece(fr.cell, fr.unit);
            let already_atk = (base.pstate[fr.cell as usize] & ATTACKED) != 0;
            if !can_atk && !already_atk {
                continue;
            }
            let pos_bb = match q.dest[fi] {
                DestCommit::At(dst) => {
                    let mut b = 0u128;
                    if !fst.lumbering || dst == fr.cell {
                        b |= bit(dst);
                    }
                    if necro_may_die {
                        b |= bit(fr.cell);
                    }
                    b
                }
                DestCommit::Open | DestCommit::Exiled => {
                    if fst.lumbering {
                        bit(fr.cell)
                    } else {
                        let mut rbb = 0u128;
                        for d in &root.reach[fi] {
                            rbb |= bit(d.cell);
                        }
                        rbb
                    }
                }
            };
            if can_atk {
                f_can_atk[fi] = true;
                f_eff_pos[fi] = pos_bb;
                f_b3_pos[fi] = pos_bb;
            } else if already_atk {
                f_b3_pos[fi] = bit(fr.cell);
            }
        }

        for (e, en) in root.enemies.iter().enumerate() {
            let h1 = en.cell;
            let est = base.unsticky_stats_at(h1);
            if est.necromancer {
                continue;
            }
            let (max_casts_e, max_hexes_e) = cap.max_disp_casts_and_hexes(est.ward);
            if max_casts_e == 0 {
                continue;
            }
            let max_r = max_hexes_e.min(2);
            let committed_no_e = if max_casts_global >= 2 {
                friend_committed | necro_stay_bb
            } else {
                base_committed & !bit(h1)
            };
            let enter_bb = enemy_can_enter_final_bb(base, h1);
            let ball = REACH_BALL[h1 as usize][max_r as usize] & !bit(h1);
            let b_r = ball & enter_bb & !committed_no_e;
            if b_r == 0 {
                continue;
            }
            let already_damaged = base.damage_on(h1) > 0;
            if !already_damaged && (est.defense <= 1 || base.is_force_backed(h1)) {
                continue;
            }
            let dur = base.unit_dur_at(h1);
            let abs_cnt = dur.absorb_count() as usize;
            let mut chipper_count = 0usize;
            let mut sole_chipper: Option<usize> = None;
            let mut eff_b3_strikes = 0usize;
            if !already_damaged {
                let mut total_strikes = 0usize;
                let mut non_necro_b3_hit = false;
                let mut necro_b3_hit = false;
                for fi in 0..nf {
                    if !f_can_atk[fi] && f_b3_pos[fi] == 0 {
                        continue;
                    }
                    let ring = attack_ring(h1, f_range[fi]);
                    if f_can_atk[fi] && (f_eff_pos[fi] & ring) != 0 {
                        total_strikes += usize::from(root.friend_multi_cap[fi]);
                        let can_nonlethal_chip = match f_atk[fi] {
                            Attack::Damage(0) => false,
                            Attack::Damage(_) if f_flurry[fi] => true,
                            Attack::Damage(d) => u16::from(d) < est.defense,
                            Attack::Unsummon(_) => est.persistent,
                        };
                        if can_nonlethal_chip {
                            chipper_count += 1;
                            sole_chipper = Some(fi);
                        }
                    }
                    if has_b3 && f_b3_pos[fi] != 0 {
                        if f_necro[fi] {
                            if has_necro_b3
                                && (f_b3_pos[fi] & attack_ring(h1, f_range[fi].min(1))) != 0
                            {
                                necro_b3_hit = true;
                            }
                        } else if has_non_necro_b3 && (f_b3_pos[fi] & ring) != 0 {
                            non_necro_b3_hit = true;
                        }
                    }
                }
                if non_necro_b3_hit || necro_b3_hit {
                    eff_b3_strikes = b3_strikes;
                }
                let b3_can_nonlethal_chip = (non_necro_b3_hit
                    && (cap.hand_cat1[4] > 0
                        || (cap.hand_cat1[5] > 0 && est.defense > 2)
                        || (cap.hand_cat1[6] > 0 && est.persistent)))
                    || necro_b3_hit;
                total_strikes += eff_b3_strikes;
                if total_strikes <= abs_cnt || (chipper_count == 0 && !b3_can_nonlethal_chip) {
                    continue;
                }
            }
            if dur.has_taunt() || dur.has_sticky() {
                return true;
            }
            let unblocks_path = root.reach.iter().enumerate().any(|(fi, ds)| {
                if let DestCommit::At(dst) = q.dest[fi] {
                    if dst == h1 {
                        return true;
                    }
                    if let Some(di) = root.dest_index(fi, dst) {
                        return ds[di].blockers.iter().any(|&b| has(b, h1));
                    }
                    false
                } else if has_any_committed_mover || has_any_kill_or_uns {
                    ds.iter()
                        .any(|d| d.cell == h1 || d.blockers.iter().any(|&b| has(b, h1)))
                } else {
                    false
                }
            });
            if unblocks_path {
                return true;
            }
            match q.fate[e] {
                Fate::Stay => {
                    if has_b3 && has_any_kill_or_uns {
                        return true;
                    }
                    continue;
                }
                Fate::Open => {
                    if has_b3 && has_any_kill_or_uns {
                        return true;
                    }
                    if !root.has_w5_enemy_triggers || !has_any_kill_or_uns {
                        continue;
                    }
                }
                Fate::Kill | Fate::Unsummon => {
                    if has_b3 || has_multi_trap || root.has_w5_enemy_triggers {
                        return true;
                    }
                }
            }
            if max_hexes_e >= 3 {
                return true;
            }
            let skip_sole = if !already_damaged && eff_b3_strikes == 0 && chipper_count == 1 {
                sole_chipper
            } else {
                None
            };
            for fi in 0..nf {
                if skip_sole == Some(fi) || !f_can_atk[fi] {
                    continue;
                }
                let r_fi = f_range[fi];
                let ring_h1 = attack_ring(h1, r_fi);
                let mut u_atk_fi = 0u128;
                for h_prime in cells(b_r) {
                    u_atk_fi |= attack_ring(h_prime, r_fi);
                }
                let new_atk_hexes = u_atk_fi & !ring_h1;
                if new_atk_hexes != 0 && (f_eff_pos[fi] & new_atk_hexes) != 0 {
                    return true;
                }
            }
        }
        false
    }

    #[test]
    fn wave31_t3_board_root_k4_and_disp_tier2_diff_5000() {
        let roster = w31_roster();
        let mask = roster.all_buyable_mask();
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        let mut rng = ChaCha8Rng::seed_from_u64(0x3131_0004);

        const N_BOARDS: usize = 1_300;
        const K_WORLDS: usize = 4;
        clear_board_root_cache();
        let (h0, m0) = board_root_cache_stats();

        let mut ns_root_uncached: u128 = 0;
        let mut ns_root_cached: u128 = 0;
        let mut ns_disp_ref: u128 = 0;
        let mut ns_disp_fast: u128 = 0;
        let mut total_q = 0usize;
        let mut k4_arc_shared = 0usize;
        let mut disp_true = 0usize;

        for bi in 0..N_BOARDS {
            let mut s0 = MinionsState::with_bid(0)
                .with_roster(roster, [mask, mask])
                .with_spells_empty_hands(FULL_46_SPELL_MASK, false, 3131 ^ (bi as u64));
            s0.cells = [0; NUM_CELLS];
            s0.pstate = [0; NUM_CELLS];
            s0.side = 0;
            s0.phase = PHASE_ATTACK;
            s0.turn = 3;
            s0.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s0.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let mut used = bit(n0) | bit(n1);

            for _ in 0..rng.gen_range(0..=3usize) {
                let c = idx(rng.gen_range(1..9), rng.gen_range(1..9));
                if !has(used, c) {
                    s0.water |= bit(c);
                    used |= bit(c);
                }
            }
            if rng.gen_bool(0.3) {
                let c = idx(rng.gen_range(2..8), rng.gen_range(2..8));
                if !has(used, c) {
                    if let Some(sp) = s0.spells.as_deref_mut() {
                        sp.terrains[TerrainKind::Flood.index()] = c;
                    }
                    used |= bit(c);
                }
            }
            if rng.gen_bool(0.25) {
                let c = idx(rng.gen_range(2..8), rng.gen_range(2..8));
                if !has(used, c) {
                    if let Some(sp) = s0.spells.as_deref_mut() {
                        sp.blockades[0] |= bit(c);
                    }
                    used |= bit(c);
                }
            }

            for _ in 0..rng.gen_range(3..=7usize) {
                let c = idx(rng.gen_range(1..9), rng.gen_range(1..9));
                if has(used, c) {
                    continue;
                }
                used |= bit(c);
                s0.cells[c as usize] = encode_cell(0, Unit::slot(rng.gen_range(0..10u8)));
                if rng.gen_bool(0.15) {
                    s0.pstate[c as usize] |= ATTACKED;
                }
            }
            for _ in 0..rng.gen_range(2..=6usize) {
                let c = idx(rng.gen_range(1..9), rng.gen_range(1..9));
                if has(used, c) {
                    continue;
                }
                used |= bit(c);
                let u = Unit::slot(rng.gen_range(0..10u8));
                s0.cells[c as usize] = encode_cell(1, u);
                let def = s0.stats_for(1, u).defense;
                if def > 1 && rng.gen_bool(0.45) {
                    s0.set_damage_on(c, rng.gen_range(1..def));
                }
                if rng.gen_bool(0.2) {
                    let est = s0.stats_for(1, u);
                    if let Some(sp) = s0.spells.as_deref_mut() {
                        let sid = match rng.gen_range(0..4u8) {
                            0 => SpellId::Taunt,
                            1 => SpellId::Sticky,
                            2 => SpellId::Absorb,
                            _ => SpellId::Undying,
                        };
                        sp.unit_durs[c as usize].apply_spell(&est, sid);
                        sp.has_any_dur = true;
                    }
                }
            }

            if let Some(sp) = s0.spells.as_deref_mut() {
                sp.mana = rng.gen_range(0..=3i8);
                let h = &mut sp.cold_mut().hands[0];
                h[SpellId::Stumble.index()] = rng.gen_range(1..=2u8);
                if rng.gen_bool(0.35) {
                    h[SpellId::DoubleStumble.index()] = 1;
                }
                if rng.gen_bool(0.35) {
                    h[SpellId::ForceBack.index()] = 1;
                }
                if rng.gen_bool(0.3) {
                    h[SpellId::Trap.index()] = 1;
                }
                if rng.gen_bool(0.3) {
                    h[SpellId::Cleave.index()] = 1;
                }
                if rng.gen_bool(0.25) {
                    h[SpellId::UnholyMight.index()] = 1;
                }
                if rng.gen_bool(0.25) {
                    h[SpellId::Repeat.index()] = 1;
                }
            }

            let mut board0: Option<Arc<BoardRoot>> = None;
            for wi in 0..K_WORLDS {
                let mut sw = if wi == 0 {
                    s0.clone()
                } else {
                    s0.determinize_for_mover(0x4141_0000 ^ ((bi as u64) << 4) ^ (wi as u64))
                };
                // Also vary mover hand on world 3 (e.g. different disp/combat spell counts) to
                // verify `BoardRoot` is strictly board-only while `Root` spell caps stay per-world!
                if wi == 3 {
                    if let Some(sp) = sw.spells.as_deref_mut() {
                        let h = &mut sp.cold_mut().hands[0];
                        h[SpellId::Stumble.index()] = 0;
                        h[SpellId::DoubleStumble.index()] = 0;
                        h[SpellId::ForceBack.index()] = 0;
                        h[SpellId::Trap.index()] = 0;
                    }
                }

                let t_u = Instant::now();
                let ru = Root::new_uncached(&sw);
                ns_root_uncached += t_u.elapsed().as_nanos();

                let t_c = Instant::now();
                let rc = Root::new(&sw);
                ns_root_cached += t_c.elapsed().as_nanos();

                if wi == 0 {
                    board0 = Some(Arc::clone(&rc.board));
                } else if let Some(ref b0) = board0 {
                    assert!(
                        Arc::ptr_eq(b0, &rc.board),
                        "board {bi} w={wi}: K=4 sibling world must share Arc<BoardRoot>!"
                    );
                    k4_arc_shared += 1;
                }
                // Verify hand-dependent flags stay strictly per-world!
                assert_eq!(rc.has_disp_spells, ru.has_disp_spells);
                assert_eq!(rc.has_combat_spells, ru.has_combat_spells);
                assert_eq!(rc.friends.len(), ru.friends.len());
                for (a, b) in rc.friends.iter().zip(ru.friends.iter()) {
                    assert_eq!((a.cell, a.unit), (b.cell, b.unit));
                }
                assert_eq!(rc.enemies.len(), ru.enemies.len());
                for (a, b) in rc.enemies.iter().zip(ru.enemies.iter()) {
                    assert_eq!((a.cell, a.unit), (b.cell, b.unit));
                }
                assert_eq!(rc.enemy_at, ru.enemy_at);
                assert_eq!(rc.friend_at, ru.friend_at);
                assert_eq!(rc.eslots.len(), ru.eslots.len());

                let mut q = Query::open(&rc);
                for ei in 0..rc.enemies.len() {
                    q.fate[ei] = if rc.enemy_necro == Some(ei) {
                        Fate::Stay
                    } else {
                        match rng.gen_range(0..10u8) {
                            0..=3 => Fate::Kill,
                            4..=6 => Fate::Stay,
                            7 => Fate::Unsummon,
                            _ => Fate::Open,
                        }
                    };
                }
                for fi in 0..rc.friends.len() {
                    if rng.gen_bool(0.45) {
                        let d_idx = rng.gen_range(0..rc.reach[fi].len());
                        q.dest[fi] = DestCommit::At(rc.reach[fi][d_idx].cell);
                    }
                }

                let t_dr = Instant::now();
                let want = disp_tier2_may_help_ref(&ru, &q);
                ns_disp_ref += t_dr.elapsed().as_nanos();

                let t_df = Instant::now();
                let got = disp_tier2_may_help(&rc, &q);
                ns_disp_fast += t_df.elapsed().as_nanos();

                assert_eq!(
                    got, want,
                    "board {bi} w={wi}: disp_tier2_may_help mismatch! got={got} want={want}"
                );
                if got {
                    disp_true += 1;
                }
                total_q += 1;
            }
        }

        let (h1, m1) = board_root_cache_stats();
        let hits = h1 - h0;
        let misses = m1 - m0;
        let root_speedup = ns_root_uncached as f64 / (ns_root_cached.max(1) as f64);
        let disp_speedup = ns_disp_ref as f64 / (ns_disp_fast.max(1) as f64);
        eprintln!(
            "[wave31_t3_board_root_diff_5000] queries={total_q} (K=4 Arc shared={k4_arc_shared}, cache hits={hits} misses={misses}, disp_true={disp_true}) 0 diffs | Root::new uncached={:.2}ms vs BoardRootCache={:.2}ms ({root_speedup:.2}x) | disp_tier2_may_help ref={:.2}ms vs opt={:.2}ms ({disp_speedup:.2}x)",
            ns_root_uncached as f64 / 1e6,
            ns_root_cached as f64 / 1e6,
            ns_disp_ref as f64 / 1e6,
            ns_disp_fast as f64 / 1e6,
        );
        assert_eq!(total_q, N_BOARDS * K_WORLDS);
        assert_eq!(k4_arc_shared, N_BOARDS * (K_WORLDS - 1));
        assert!(hits >= (N_BOARDS * (K_WORLDS - 1)) as u64);
        assert!(disp_true >= 500, "expected >= 500 disp_true cases, got {disp_true}");
        clear_board_root_cache();
    }
}

#[cfg(test)]
mod w37_t3_legal_diff_tests {
    use std::rc::Rc;
    use std::sync::Arc;
    use std::time::Instant;

    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::{
        board_root_of, clear_board_root_cache, committed_stay_bb, decide, disp_tier3_search,
        encode_disp_query_key, removable_in, verify_and_build_plan, BoardRootCache,
        BoardRootExactKey, DestCommit, DispBoardKey, DispT3MemoEntry, Fate, Query, Root, Verdict,
        BOARD_ROOT_CACHE, DISP_MEMO_MAX_UNITS, DISP_T3_MEMO, DISP_T3_MEMO_SETS,
        DISP_T3_MEMO_SLOTS, DISP_T3_MEMO_WAYS,
    };
    use crate::bitboard::{bit, has, Bb};
    use crate::game::{encode_cell, MinionsState, PHASE_ATTACK};
    use crate::map::{idx, NUM_CELLS};
    use crate::sat::combat_board_hash;
    use crate::spells::{SpellId, FULL_46_SPELL_MASK};
    use crate::units::Unit;

    fn committed_stay_bb_ref(root: &Root, q: &Query) -> Bb {
        let mut b: Bb = 0;
        for (f, &d) in q.dest.iter().enumerate() {
            if let DestCommit::At(c) = d {
                if c == root.friends[f].cell {
                    b |= bit(c);
                }
            }
        }
        let nf = root.friends.len();
        for (f, &d) in q.dest.iter().enumerate() {
            let DestCommit::At(mut cur) = d else { continue };
            let start = root.friends[f].cell;
            if cur == start || has(b, start) {
                continue;
            }
            let mut cyc = bit(start);
            for _ in 0..nf {
                if cur == start {
                    b |= cyc;
                    break;
                }
                if (cur as usize) >= NUM_CELLS || has(cyc, cur) {
                    break;
                }
                let next_f = root.friend_at[cur as usize];
                if next_f == u8::MAX {
                    break;
                }
                let DestCommit::At(next_c) = q.dest[next_f as usize] else {
                    break;
                };
                cyc |= bit(cur);
                cur = next_c;
            }
        }
        b
    }

    #[test]
    fn w37_t3_memo_and_board_root_collision_safety() {
        // 1. Verify `DISP_T3_MEMO` rejects forced hash collisions (same k1/k2/ne/nf, different key).
        let mut s_a = MinionsState::with_bid(0).with_spells_empty_hands(FULL_46_SPELL_MASK, false, 701);
        s_a.cells = [0; NUM_CELLS];
        s_a.pstate = [0; NUM_CELLS];
        s_a.side = 0;
        s_a.phase = PHASE_ATTACK;
        let n0 = idx(0, 0);
        let n1 = idx(9, 9);
        let f0 = idx(4, 4);
        let e0 = idx(5, 4);
        s_a.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_a.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s_a.cells[f0 as usize] = encode_cell(0, Unit::ZOMBIE);
        s_a.cells[e0 as usize] = encode_cell(1, Unit::SKELETON);
        s_a.set_damage_on(e0, 1);
        if let Some(sp) = s_a.spells.as_deref_mut() {
            sp.mana = 3;
            let cold = Arc::make_mut(&mut sp.cold);
            cold.hands[0][SpellId::Stumble.index()] = 1;
        }
        let root_a = Root::new(&s_a);
        let mut q_a = Query::open(&root_a);
        let ei0 = root_a.enemy_at[e0 as usize] as usize;
        q_a.fate[ei0] = Fate::Stay;
        let fi0 = root_a.friend_at[f0 as usize] as usize;
        q_a.dest[fi0] = DestCommit::At(e0);

        // Compute the genuine witness first (clearing memo).
        DISP_T3_MEMO.with(|c| c.borrow_mut().clear());
        let expected = disp_tier3_search(&root_a, &q_a);
        assert!(expected.is_some(), "sanity: disp_tier3_search must find witness on s_a");

        // Now poison `DISP_T3_MEMO` with a forced hash collision (identical k1/k2/ne/nf,
        // `hit = None`, but a DIFFERENT `q_fate` byte AND a DIFFERENT `DispBoardKey`)!
        let ((r1, r2), _) = root_a.disp_root_key();
        let mut qf = [0u8; DISP_MEMO_MAX_UNITS];
        let mut qd = [0u8; DISP_MEMO_MAX_UNITS];
        let (k1, k2) = encode_disp_query_key(r1, r2, &q_a, &mut qf, &mut qd);
        let set_base = ((k1 as usize) & (DISP_T3_MEMO_SETS - 1)) * DISP_T3_MEMO_WAYS;

        // 1a. Same board, different query byte (forced query hash collision -> must NOT hit!).
        let mut qf_bad = qf;
        qf_bad[ei0] ^= 1;
        DISP_T3_MEMO.with(|c| {
            let mut tbl = c.borrow_mut();
            tbl.clear();
            tbl.resize_with(DISP_T3_MEMO_SLOTS, DispT3MemoEntry::default);
            tbl[set_base] = DispT3MemoEntry {
                valid: true,
                k1,
                k2,
                ne: root_a.enemies.len() as u8,
                nf: root_a.friends.len() as u8,
                board: Some(root_a.disp_root_key().1),
                q_fate: qf_bad,
                q_dest: qd,
                hit: None,
            };
        });
        assert!(
            disp_tier3_search(&root_a, &q_a).is_some(),
            "DISP_T3_MEMO must reject forced query hash collision!"
        );

        // 1b. Same query bytes, different board snapshot (forced board hash collision -> must NOT hit!).
        let mut s_b = s_a.clone();
        s_b.cells[idx(2, 2) as usize] = encode_cell(0, Unit::ZOMBIE);
        let bad_board_key = Rc::new(DispBoardKey::from_state(&s_b));
        DISP_T3_MEMO.with(|c| {
            let mut tbl = c.borrow_mut();
            tbl.clear();
            tbl.resize_with(DISP_T3_MEMO_SLOTS, DispT3MemoEntry::default);
            tbl[set_base] = DispT3MemoEntry {
                valid: true,
                k1,
                k2,
                ne: root_a.enemies.len() as u8,
                nf: root_a.friends.len() as u8,
                board: Some(bad_board_key),
                q_fate: qf,
                q_dest: qd,
                hit: None,
            };
        });
        assert!(
            disp_tier3_search(&root_a, &q_a).is_some(),
            "DISP_T3_MEMO must reject forced board hash collision!"
        );

        // 2. Verify `BoardRootCache` rejects forced 128-bit `combat_board_hash` collision!
        clear_board_root_cache();
        let key_a = combat_board_hash(&s_a);
        let wrong_board = board_root_of(&s_b);
        let set_idx = ((key_a as usize) ^ ((key_a >> 64) as usize)) & (32 - 1);
        BOARD_ROOT_CACHE.with(|cell| {
            let mut slot = cell.borrow_mut();
            let cache = slot.get_or_insert_with(BoardRootCache::new);
            cache.sets[set_idx][0] = Some((
                key_a,
                BoardRootExactKey::from_state(&s_b),
                Arc::clone(&wrong_board),
            ));
        });
        let got_board = board_root_of(&s_a);
        assert!(
            !Arc::ptr_eq(&got_board, &wrong_board),
            "BoardRootCache must reject forced 128-bit hash collision!"
        );
        assert_eq!(got_board.friends.len(), root_a.friends.len());
        clear_board_root_cache();
    }

    #[test]
    fn w37_t3_legal_core_diff_and_bench() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x37_03_1E6A_1C04);
        let units = [
            Unit::ZOMBIE,
            Unit::SKELETON,
            Unit::SERPENT,
            Unit::WARG,
            Unit::GHOST,
        ];
        let mut cases: Vec<(Root, Query)> = Vec::with_capacity(1_500);
        for bi in 0..300usize {
            let mut s = MinionsState::with_bid(0);
            s.cells = [0; NUM_CELLS];
            s.pstate = [0; NUM_CELLS];
            s.side = 0;
            s.phase = PHASE_ATTACK;
            let mut used: Bb = 0;
            let mut pick = |rng: &mut ChaCha8Rng, lo: u8, hi: u8| -> u8 {
                loop {
                    let c = idx(rng.gen_range(lo..=hi), rng.gen_range(lo..=hi));
                    if !has(used, c) {
                        used |= bit(c);
                        return c;
                    }
                }
            };
            let n0 = pick(&mut rng, 0, 9);
            let n1 = pick(&mut rng, 0, 9);
            s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
            s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
            let nf = rng.gen_range(3..=6);
            let ne = rng.gen_range(2..=5);
            for _ in 0..nf {
                let c = pick(&mut rng, 2, 7);
                s.cells[c as usize] = encode_cell(0, units[rng.gen_range(0..units.len())]);
            }
            for _ in 0..ne {
                let c = pick(&mut rng, 2, 7);
                s.cells[c as usize] = encode_cell(1, units[rng.gen_range(0..units.len())]);
            }
            let root = Root::new(&s);
            for _ in 0..5 {
                let mut q = Query::open(&root);
                for (ei, en) in root.enemies.iter().enumerate() {
                    q.fate[ei] = if en.unit == Unit::NECROMANCER {
                        Fate::Stay
                    } else {
                        match rng.gen_range(0..10) {
                            0..=3 => Fate::Kill,
                            4 => Fate::Unsummon,
                            5..=7 => Fate::Stay,
                            _ => Fate::Open,
                        }
                    };
                }
                for (fi, fr) in root.friends.iter().enumerate() {
                    q.dest[fi] = match rng.gen_range(0..10) {
                        0..=5 => {
                            let d = &root.reach[fi][rng.gen_range(0..root.reach[fi].len())];
                            DestCommit::At(d.cell)
                        }
                        6 if fr.unit != Unit::NECROMANCER => DestCommit::Exiled,
                        _ => DestCommit::Open,
                    };
                }
                // Check `committed_stay_bb` bit-exact parity against reference.
                assert_eq!(
                    committed_stay_bb(&root, &q),
                    committed_stay_bb_ref(&root, &q),
                    "committed_stay_bb mismatch on board {bi}"
                );
                cases.push((Root::new(&s), q));
            }
        }

        let t0 = Instant::now();
        let mut accepts = 0usize;
        let mut rejects = 0usize;
        let mut undec = 0usize;
        for (idx_case, (root, q)) in cases.iter().enumerate() {
            let stay_occ = committed_stay_bb(root, q);
            for e in 0..root.enemies.len() {
                let _ = removable_in(root, q, e, 0, stay_occ, true, false, false);
            }
            match decide(root, q) {
                Verdict::Accept(plan) => {
                    assert!(
                        verify_and_build_plan(root, q, plan.actions.clone(), &[]).is_some(),
                        "decide Accept plan failed replay verification on case {idx_case}"
                    );
                    accepts += 1;
                }
                Verdict::Reject(_) => rejects += 1,
                Verdict::Undecided(_) => undec += 1,
            }
        }
        let dt = t0.elapsed();
        eprintln!(
            "[w37_t3_legal_core] queries={} (Accept={accepts}, Reject={rejects}, Undecided={undec}) \
             total={:.2}ms ({:.1}us/q)",
            cases.len(),
            dt.as_secs_f64() * 1e3,
            dt.as_secs_f64() * 1e6 / (cases.len() as f64),
        );
        assert!(accepts > 0 && rejects > 0);
    }
}
