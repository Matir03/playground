//! Exact SAT check of a turn's attack phase (CaDiCaL, incremental).
//!
//! Is there a legal sequence of moves and attacks that takes every friendly
//! unit to its declared cell and gives every enemy its declared fate (stay,
//! killed, unsummoned)? [`TurnSat::new`] encodes a turn start once;
//! [`TurnSat::complete`] answers for a partial declaration (the decided
//! variables of a lattice node) as assumptions: a witness completing it, or
//! a refutation. No caps or deadlines: the answer is exact.
//!
//! The encoding. Per friend `u`: its final cell (one-hot over its cell and
//! the cells it can reach within its speed) and at most one attack target
//! (an enemy adjacent to its final cell: it attacks after moving, if it
//! moves; a lumbering unit that attacks does not move). Per enemy: its fate,
//! the total damage it takes (a weighted counter; the necromancer's unsummon
//! counts 1 against persistent units and removes the others), so that
//! killed = damage >= defense without an unsummon, stay = below it without
//! one, unsummoned = an unsummon after any other attacks, which stay below
//! defense. Timing: events are each friend's move, its attack and each
//! enemy's removal; every rule is a precedence -- move before attack, attack
//! before its target's removal, a destination held by an enemy (by a friend)
//! only after that enemy's removal (that friend's move), a non-flying path
//! through an enemy's cell only after its removal -- and a sequence exists
//! iff those precedences are acyclic (`before` variables, transitive and
//! antisymmetric). The one exception is the cyclic move: a destination held
//! by a friend may instead be entered *at once* with that friend's move, a
//! `tie` (the two moves unordered with each other and ordered alike against
//! every other event). A tied group is played as its rings, each one
//! [`MinionsMove::Cycle`], and its chains, in order. Overkill is harmless: attacks are not part of the
//! declaration, and one landing on a dead unit is simply not made.
//! [`verify`] replays a witness's schedule through the game rules.

use std::mem::take;

use crate::bitboard::{bit, cells, dilate, has, Bb};
use crate::game::{Minions, MinionsMove, MinionsState, EXHAUSTED};
use crate::steps::{Stage, StepState};
use crate::map::{dist, NO_CELL, NUM_CELLS};
use crate::turn::{
    move_dest_opt, offset_index, TurnSpec, MOVE_DEST, MOVE_EXILE, N_OFFSETS, TARGET_KILL,
    TARGET_STAY, TARGET_UNSUMMON,
};
use crate::units::{Attack, Unit, NUM_BUYABLE};
use cadical::Solver;
use playground_core::Game;

/// A decided variable of a partial declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fix {
    /// The friend on `cell` moves by offset `k` (0: stays).
    Move { cell: u8, k: u8 },
    /// The enemy on `cell` gets `TARGET_*` fate `t`.
    Fate { cell: u8, t: u8 },
    /// (2026-11-12) The friend on `cell` does NOT move by offset `k` (the lattice's follow mode: a choice whose kid is
    /// dead -- taken or exhausted -- so the witness must avoid it).
    NotMove { cell: u8, k: u8 },
    /// The enemy on `cell` does NOT get fate `t`.
    NotFate { cell: u8, t: u8 },
}

pub enum SatResult {
    /// A complete fates + moves declaration extending the fixes (spawns
    /// empty), and the order of its moves and attacks.
    Witness(TurnSpec, Vec<MinionsMove>),
    /// No completion: the fixes whose assumptions the refutation used.
    Refuted(Vec<Fix>),
    /// (2026-11-11) The solver hit its conflict cap ([`sat_conflicts`]) before deciding: neither a witness nor a refutation.
    Unknown,
}

/// Seconds per `complete` call before giving up (`SAT_SECS`, default 10; 0 = no time cap): the conflict cap alone never
/// fired on the late 10x10 calls that hung (25 min without an answer, 2026-11-11).
pub fn sat_secs() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("SAT_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(10.0))
}

/// (2026-11-11) Calls that hit the conflict cap (unknown), process-wide.
pub static SAT_UNKNOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `complete` models dropped for a simultaneous ring longer than [`crate::game::MAX_CYCLE`] (returned as `Unknown`).
pub static SAT_LONG_RING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
thread_local! {
    static LONG_RING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Conflicts per `complete` call before giving up (`SAT_CONFLICTS`, default 50000; 0 = no cap). Uncapped, 10x10 late-game
/// positions from random openings kept CaDiCaL busy for 25+ minutes per call (2026-11-11).
pub fn sat_conflicts() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("SAT_CONFLICTS").ok().and_then(|v| v.parse().ok()).unwrap_or(50_000))
}

struct Friend {
    cell: u8,
    unit: Unit,
    /// Operating-hex candidates and their variables (the origin first).
    dest: Vec<(u8, i32)>,
    /// Final-cell literals `(!exiled && dest == d)` for single-literal `Fix::Move` / `NotMove`.
    final_at: Vec<(u8, i32)>,
    /// Attack candidates: `(enemy index, thermometer variables)`.
    /// Single-attackers and non-persistent unsummon targets have `vars.len() == 1`;
    /// `flurry` damage and `Unsummon(k >= 2)` vs persistent use unary thermometer vars.
    att: Vec<(usize, Vec<i32>)>,
    /// Exile variable (0 for necromancer, which cannot be exiled).
    exiled: i32,
    ev_move: usize,
    ev_att: usize,
    ev_exile: usize,
}

struct Enemy {
    cell: u8,
    #[allow(dead_code)]
    unit: Unit,
    /// Fate variables (stay, kill, unsummon); 0: impossible.
    fate: [i32; 3],
    ev_rem: usize,
}

/// Calls in flight under `SAT_DUMP`: start, their dump line, already dumped.
static INFLIGHT: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<u64, (std::time::Instant, String, bool)>>> =
    std::sync::LazyLock::new(Default::default);

struct InFlight(u64);

impl Drop for InFlight {
    fn drop(&mut self) {
        INFLIGHT.lock().unwrap().remove(&self.0);
    }
}

pub struct TurnSat {
    s: Solver,
    nv: i32,
    base: MinionsState,
    allow_exile: bool,
    friends: Vec<Friend>,
    enemies: Vec<Enemy>,
    /// `before[x * n_ev + y]`: event x happens before event y.
    before: Vec<i32>,
    n_ev: usize,
    /// While encoding: (destination variable, mover friend index, occupant
    /// friend index) -- tied once every friend has its variables.
    pending_vacate: Vec<(i32, usize, usize)>,
    /// Clauses added (for the slow-call dump).
    pub n_clauses: u64,
    /// The `tie` variables of pairs of friends' moves (indices, lower first).
    ties: Vec<(usize, usize, i32)>,
    pub calls: u64,
}

/// Two-tier lazy SAT holder: builds the compact exile-free `TurnSat` (`2*nf + ne`
/// events) first, and only allocates the larger exile-capable `TurnSat` (`3*nf - 1 + ne`
/// events) when `allow_exile` is `true` AND either `fixes` commits a `MOVE_EXILE`
/// or the exile-free solver returns `SatResult::Refuted`.
#[derive(Default)]
pub struct LazyTurnSat {
    no_exile: Option<Box<TurnSat>>,
    exile: Option<Box<TurnSat>>,
}

impl LazyTurnSat {
    /// Drop all allocated solvers and reclaim memory.
    #[inline]
    pub fn clear(&mut self) {
        self.no_exile = None;
        self.exile = None;
    }

    /// Whether any solver is currently allocated.
    #[inline]
    pub fn is_some(&self) -> bool {
        self.no_exile.is_some() || self.exile.is_some()
    }

    /// Total clauses held across allocated solvers.
    #[inline]
    pub fn n_clauses(&self) -> u64 {
        self.no_exile.as_ref().map_or(0, |s| s.n_clauses)
            + self.exile.as_ref().map_or(0, |s| s.n_clauses)
    }

    /// Force-allocate the compact exile-free solver (for tests).
    pub fn ensure_no_exile(&mut self, base: &MinionsState) {
        self.no_exile
            .get_or_insert_with(|| Box::new(TurnSat::new_with_exile(base, false)));
    }

    /// Complete `fixes` on `base`, using the compact exile-free encoding first
    /// whenever possible and escalating to the exile-capable encoding only when
    /// `allow_exile` is `true` and required. Once the exile-capable solver is
    /// built for this board, the exile-free copy is dropped to avoid holding
    /// two solvers or ping-ponging.
    pub fn complete(
        &mut self,
        base: &MinionsState,
        fixes: &[Fix],
        allow_exile: bool,
    ) -> SatResult {
        if allow_exile {
            if let Some(ex) = self.exile.as_mut() {
                return ex.complete(fixes);
            }
        }
        let needs_exile = fixes
            .iter()
            .any(|f| matches!(f, Fix::Move { k, .. } if *k == MOVE_EXILE));
        if needs_exile {
            if !allow_exile {
                let first = fixes
                    .iter()
                    .copied()
                    .find(|f| matches!(f, Fix::Move { k, .. } if *k == MOVE_EXILE))
                    .expect("needs_exile implies a Move(MOVE_EXILE) fix");
                return SatResult::Refuted(vec![first]);
            }
            self.no_exile = None;
            return self
                .exile
                .get_or_insert_with(|| Box::new(TurnSat::new_with_exile(base, true)))
                .complete(fixes);
        }
        let r = self
            .no_exile
            .get_or_insert_with(|| Box::new(TurnSat::new_with_exile(base, false)))
            .complete(fixes);
        match r {
            SatResult::Refuted(_) if allow_exile => {
                self.no_exile = None;
                self.exile
                    .get_or_insert_with(|| Box::new(TurnSat::new_with_exile(base, true)))
                    .complete(fixes)
            }
            other => other,
        }
    }
}

impl TurnSat {
    fn var(&mut self) -> i32 {
        self.nv += 1;
        self.nv
    }

    fn clause(&mut self, c: &[i32]) {
        self.n_clauses += 1;
        self.s.add_clause(c.iter().copied());
    }

    fn b(&self, x: usize, y: usize) -> i32 {
        self.before[x * self.n_ev + y]
    }

    fn amo(&mut self, lits: &[i32]) {
        for i in 0..lits.len() {
            for j in i + 1..lits.len() {
                self.clause(&[-lits[i], -lits[j]]);
            }
        }
    }

    /// Encode the attack phase of the turn starting at `base` (canonical:
    /// the mover is side 0, nothing moved or attacked yet), with exile enabled.
    pub fn new(base: &MinionsState) -> Self {
        Self::new_with_exile(base, true)
    }

    /// Encode the attack phase of the turn starting at `base` (canonical:
    /// the mover is side 0, nothing moved or attacked yet).
    /// When `allow_exile` is `false`, no `ev_exile` events or exile variables are
    /// allocated (`2*nf + ne` events instead of `3*nf - 1 + ne`, ~3x fewer clauses).
    pub fn new_with_exile(base: &MinionsState, allow_exile: bool) -> Self {
        debug_assert_eq!(base.side, 0);
        let mut t = TurnSat {
            s: Solver::new(),
            nv: 0,
            base: base.clone(),
            allow_exile,
            friends: Vec::new(),
            enemies: Vec::new(),
            before: Vec::new(),
            n_ev: 0,
            pending_vacate: Vec::new(),
            n_clauses: 0,
            ties: Vec::new(),
            calls: 0,
        };
        let mut enemy_at = [usize::MAX; NUM_CELLS];
        for c in 0..NUM_CELLS as u8 {
            match base.piece_at(c) {
                Some((0, unit)) => t.friends.push(Friend {
                    cell: c,
                    unit,
                    dest: Vec::new(),
                    final_at: Vec::new(),
                    att: Vec::new(),
                    exiled: 0,
                    ev_move: 0,
                    ev_att: 0,
                    ev_exile: usize::MAX,
                }),
                Some((_, unit)) => {
                    enemy_at[c as usize] = t.enemies.len();
                    t.enemies.push(Enemy {
                        cell: c,
                        unit,
                        fate: [0; 3],
                        ev_rem: 0,
                    });
                }
                None => {}
            }
        }
        // Events.
        let (nf, ne) = (t.friends.len(), t.enemies.len());
        for (i, f) in t.friends.iter_mut().enumerate() {
            f.ev_move = 2 * i;
            f.ev_att = 2 * i + 1;
        }
        for (i, e) in t.enemies.iter_mut().enumerate() {
            e.ev_rem = 2 * nf + i;
        }
        let mut next_ev = 2 * nf + ne;
        if allow_exile {
            for f in t.friends.iter_mut() {
                if !base.stats_for(0, f.unit).necromancer {
                    f.ev_exile = next_ev;
                    next_ev += 1;
                }
            }
        }
        t.n_ev = next_ev;
        let n = t.n_ev;
        t.before = vec![0; n * n];
        for x in 0..n {
            for y in 0..n {
                if x != y {
                    t.before[x * n + y] = t.var();
                }
            }
        }
        for x in 0..n {
            for y in x + 1..n {
                let (a, b) = (t.b(x, y), t.b(y, x));
                t.clause(&[-a, -b]);
            }
        }
        for x in 0..n {
            for y in 0..n {
                for z in 0..n {
                    if x != y && y != z && x != z {
                        let (a, b, c) = (t.b(x, y), t.b(y, z), t.b(x, z));
                        t.clause(&[-a, -b, c]);
                    }
                }
            }
        }
        // Fates.
        for i in 0..ne {
            let st = base.effective_stats_at(t.enemies[i].cell);
            let stay = t.var();
            // The enemy necromancer is never killed in a lattice: a turn that
            // can kill it is terminal and has none.
            let kill = if st.necromancer { 0 } else { t.var() };
            let uns = if st.persistent { 0 } else { t.var() };
            let fs: Vec<i32> = [stay, kill, uns].into_iter().filter(|&v| v != 0).collect();
            t.clause(&fs);
            t.amo(&fs);
            t.enemies[i].fate = [stay, kill, uns];
        }
        // Friends: final cells, paths, attacks.
        let enemies_bb = base.side_bb(1);
        for fi in 0..nf {
            let o = t.friends[fi].cell;
            let st = base.effective_stats_at(o);
            let stay = t.var();
            let exiled = if allow_exile && !st.necromancer {
                t.var()
            } else {
                0
            };
            t.friends[fi].exiled = exiled;
            t.friends[fi].dest.push((o, stay));
            let mut cand: Vec<(u8, Vec<u128>)> = Vec::new();
            for k in 1..N_OFFSETS {
                let d = MOVE_DEST[o as usize][k];
                if d as usize >= NUM_CELLS {
                    continue;
                }
                if !st.flying && has(base.water, d) {
                    continue;
                }
                let sets = blocker_sets(
                    o,
                    d,
                    st.speed,
                    if st.flying { 0 } else { enemies_bb },
                    if st.flying { 0 } else { base.water },
                    &enemy_at,
                );
                if !sets.is_empty() {
                    cand.push((d, sets));
                }
            }
            let mut dvars = vec![stay];
            for (d, sets) in cand {
                let x = t.var();
                dvars.push(x);
                t.friends[fi].dest.push((d, x));
                let ev_m = t.friends[fi].ev_move;
                // The destination's occupant leaves first.
                match base.piece_at(d) {
                    Some((0, _)) => {
                        // That friend may not have its variables yet: tied below.
                        let v = t.friends.iter().position(|f| f.cell == d).unwrap();
                        t.pending_vacate.push((x, fi, v));
                    }
                    Some((_, _)) => {
                        let e = enemy_at[d as usize];
                        let (st_e, ev_r) = (t.enemies[e].fate[0], t.enemies[e].ev_rem);
                        let bb = t.b(ev_r, ev_m);
                        t.clause(&[-x, -st_e]);
                        t.clause(&[-x, bb]);
                    }
                    None => {}
                }
                // A path whose enemies are all removed first.
                if sets.iter().any(|&s| s == 0) {
                    continue;
                }
                let mut alts = vec![-x];
                for s in sets {
                    let p = t.var();
                    alts.push(p);
                    let mut m = s;
                    while m != 0 {
                        let e = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let (st_e, ev_r) = (t.enemies[e].fate[0], t.enemies[e].ev_rem);
                        let bb = t.b(ev_r, ev_m);
                        t.clause(&[-p, -st_e]);
                        t.clause(&[-p, bb]);
                    }
                }
                t.clause(&alts);
            }
            t.clause(&dvars);
            t.amo(&dvars);
            // Single-literal `final_at(fi, d) <-> (!exiled && dest == d)`.
            let dest_snap = t.friends[fi].dest.clone();
            for (d, x) in dest_snap {
                let fv = if exiled == 0 {
                    x
                } else {
                    let fv = t.var();
                    t.clause(&[-fv, -exiled]);
                    t.clause(&[-fv, x]);
                    t.clause(&[fv, exiled, -x]);
                    fv
                };
                t.friends[fi].final_at.push((d, fv));
            }
            // Attacks: an enemy within `st.range` of the operating cell.
            // Single-attackers use 1 var per reachable enemy + pairwise AMO.
            // Flurry damage (`d >= 2`) and multi-unsummon (`k*`, `k >= 2`) use unary
            // thermometer vars per reachable enemy capped by `-counter(&att_terms, budget + 1)`.
            let is_flurry_dmg = st.flurry && matches!(st.attack, Attack::Damage(_));
            let multi_stars = match st.attack {
                Attack::Unsummon(k) if k > 1 => k as usize,
                _ => 0,
            };
            let is_multi = is_flurry_dmg || multi_stars > 0;
            let budget = if is_flurry_dmg {
                match st.attack {
                    Attack::Damage(d) => d as usize,
                    _ => 0,
                }
            } else if multi_stars > 0 {
                multi_stars
            } else {
                1
            };
            let mut first_avars = Vec::new();
            let mut att_terms: Vec<(i32, usize)> = Vec::new();
            if !matches!(st.attack, Attack::Damage(0)) {
                for ei in 0..ne {
                    let ec = t.enemies[ei].cell;
                    let near: Vec<i32> = t.friends[fi]
                        .dest
                        .iter()
                        .filter(|&&(d, _)| d != ec && dist(d, ec) <= u32::from(st.range))
                        .map(|&(_, v)| v)
                        .collect();
                    if near.is_empty() {
                        continue;
                    }
                    let est = base.effective_stats_at(ec);
                    let count = if is_flurry_dmg {
                        budget.min(est.defense as usize)
                    } else if multi_stars > 0 && est.persistent {
                        multi_stars.min(est.defense as usize)
                    } else {
                        1
                    };
                    let mut vars = Vec::with_capacity(count);
                    for _ in 0..count {
                        vars.push(t.var());
                    }
                    for r in 1..count {
                        t.clause(&[-vars[r], vars[r - 1]]);
                    }
                    let a0 = vars[0];
                    first_avars.push(a0);
                    if is_multi {
                        for &v in &vars {
                            att_terms.push((v, 1));
                        }
                    }
                    t.friends[fi].att.push((ei, vars));
                    let mut c = vec![-a0];
                    c.extend(near);
                    t.clause(&c);
                    let (ev_m, ev_a, ev_r) = (
                        t.friends[fi].ev_move,
                        t.friends[fi].ev_att,
                        t.enemies[ei].ev_rem,
                    );
                    if st.lumbering {
                        t.clause(&[-a0, stay]);
                    } else {
                        let bb = t.b(ev_m, ev_a);
                        t.clause(&[-a0, stay, bb]);
                    }
                    let st_e = t.enemies[ei].fate[0];
                    let bb = t.b(ev_a, ev_r);
                    t.clause(&[-a0, st_e, bb]);
                }
            }
            if !is_multi {
                t.amo(&first_avars);
            } else if att_terms.len() > budget {
                let over = t.counter(&att_terms, budget + 1);
                t.clause(&[-over]);
            }
            // Exile timing and dominance: move before exile, attack before exile,
            // and never move-without-attack just to exile elsewhere.
            if exiled != 0 {
                let (ev_m, ev_a, ev_e) = (
                    t.friends[fi].ev_move,
                    t.friends[fi].ev_att,
                    t.friends[fi].ev_exile,
                );
                let b_me = t.b(ev_m, ev_e);
                t.clause(&[-exiled, stay, b_me]);
                let b_ae = t.b(ev_a, ev_e);
                for &a in &first_avars {
                    t.clause(&[-exiled, -a, b_ae]);
                }
                let mut dom = Vec::with_capacity(2 + first_avars.len());
                dom.push(-exiled);
                dom.push(stay);
                dom.extend_from_slice(&first_avars);
                t.clause(&dom);
            }
        }
        // Destinations held by friends: that friend either moves away first
        // (or at once in a tie/cycle), or stays and exiles before `fi` enters.
        for (x, fi, v) in take(&mut t.pending_vacate) {
            let vstay = t.friends[v].dest[0].1;
            let vex = t.friends[v].exiled;
            let ev_m = t.friends[fi].ev_move;
            let ev_v = t.friends[v].ev_move;
            let bb = t.b(ev_v, ev_m);
            let tie = t.tie(fi, v);
            if vex == 0 {
                t.clause(&[-x, -vstay]);
                t.clause(&[-x, bb, tie]);
            } else {
                let b_ex = t.b(t.friends[v].ev_exile, ev_m);
                t.clause(&[-x, -vstay, vex]);
                t.clause(&[-x, -vstay, b_ex]);
                t.clause(&[-x, vstay, bb, tie]);
            }
        }
        // Operating-hex sharing: at most one non-exiling occupant; two movers
        // may share `c` iff the first one exiles at `c` before the second enters.
        // A staying enemy excludes every friend from `c`.
        for c in 0..NUM_CELLS as u8 {
            let users: Vec<(usize, i32)> = t
                .friends
                .iter()
                .enumerate()
                .filter_map(|(fi, f)| {
                    f.dest
                        .iter()
                        .find(|&&(d, _)| d == c)
                        .map(|&(_, v)| (fi, v))
                })
                .collect();
            if enemy_at[c as usize] != usize::MAX {
                let e_stay = t.enemies[enemy_at[c as usize]].fate[0];
                for &(_, v) in &users {
                    t.clause(&[-v, -e_stay]);
                }
            }
            for i in 0..users.len() {
                for j in i + 1..users.len() {
                    let (u, xu) = users[i];
                    let (v, xv) = users[j];
                    if t.friends[u].cell == c || t.friends[v].cell == c {
                        // Already constrained by `pending_vacate`: the initial
                        // occupant must exile at `c` before the mover enters.
                        continue;
                    }
                    let u_ex = t.friends[u].exiled;
                    let v_ex = t.friends[v].exiled;
                    if u_ex == 0 && v_ex == 0 {
                        t.clause(&[-xu, -xv]);
                    } else {
                        let mut cl = vec![-xu, -xv];
                        if u_ex != 0 {
                            let u_first = t.var();
                            let b_uv = t.b(t.friends[u].ev_exile, t.friends[v].ev_move);
                            t.clause(&[-u_first, u_ex]);
                            t.clause(&[-u_first, b_uv]);
                            cl.push(u_first);
                        }
                        if v_ex != 0 {
                            let v_first = t.var();
                            let b_vu = t.b(t.friends[v].ev_exile, t.friends[u].ev_move);
                            t.clause(&[-v_first, v_ex]);
                            t.clause(&[-v_first, b_vu]);
                            cl.push(v_first);
                        }
                        t.clause(&cl);
                    }
                }
            }
        }
        // Damage and fates.
        for ei in 0..ne {
            let est = base.effective_stats_at(t.enemies[ei].cell);
            let def = est.defense as usize;
            let persistent = est.persistent;
            let [stay, kill, uns] = t.enemies[ei].fate;
            let mut dmg: Vec<(i32, usize)> = Vec::new();
            let mut dmg_first: Vec<i32> = Vec::new();
            let mut bounce: Vec<(i32, usize)> = Vec::new();
            for fi in 0..nf {
                let fst = base.effective_stats_at(t.friends[fi].cell);
                for (e, vars) in &t.friends[fi].att {
                    if *e != ei {
                        continue;
                    }
                    match fst.attack {
                        Attack::Damage(0) => {}
                        Attack::Damage(_) if fst.flurry => {
                            dmg_first.push(vars[0]);
                            for &v in vars {
                                dmg.push((v, 1));
                            }
                        }
                        Attack::Damage(d) => {
                            dmg_first.push(vars[0]);
                            dmg.push((vars[0], d as usize));
                        }
                        Attack::Unsummon(_) if persistent => {
                            dmg_first.push(vars[0]);
                            for &v in vars {
                                dmg.push((v, 1));
                            }
                        }
                        Attack::Unsummon(_) => bounce.push((vars[0], fi)),
                    }
                }
            }
            // A spared enemy is untouched (the declarations' convention:
            // damage-only attacks never help, damage is wiped at turn end).
            for &a0 in &dmg_first {
                t.clause(&[-stay, -a0]);
            }
            // `W6`: High-HP `Shield` guard — short-circuit to a single false literal whenever
            // total attacker damage `< def`, preventing `|dmg| * def` clause blowup.
            // Gated on `base.spells_enabled` (`N1`) so spell-less `TurnSat` stays bit-identical.
            let max_dmg: usize = dmg.iter().map(|&(_, w)| w).sum();
            let ge = if base.spells_enabled && max_dmg < def {
                let f = t.var();
                t.clause(&[-f]);
                f
            } else {
                t.counter(&dmg, def)
            };
            for &(b, _) in &bounce {
                t.clause(&[-stay, -b]);
                if kill != 0 {
                    t.clause(&[-kill, -b]);
                }
            }
            t.clause(&[-stay, -ge]);
            if kill != 0 {
                t.clause(&[-kill, ge]);
            }
            if uns != 0 {
                let mut c = vec![-uns];
                c.extend(bounce.iter().map(|&(b, _)| b));
                t.clause(&c);
                t.clause(&[-uns, -ge]);
                // Forbid damage-only attackers from striking an unsummoned enemy
                // (avoids spurious event-order cycles and wasted flurry budget).
                for &a0 in &dmg_first {
                    t.clause(&[-uns, -a0]);
                }
                // At most one unsummon strike lands on a non-persistent `TARGET_UNSUMMON` enemy.
                for i in 0..bounce.len() {
                    for j in i + 1..bounce.len() {
                        t.clause(&[-uns, -bounce[i].0, -bounce[j].0]);
                    }
                }
            }
        }
        t
    }

    /// Whether this encoding includes exile events/variables.
    #[inline]
    pub fn allow_exile(&self) -> bool {
        self.allow_exile
    }

    /// The tie variable of friends `u` and `v`'s moves, made on first use:
    /// neither before the other, and alike against every other event.
    fn tie(&mut self, u: usize, v: usize) -> i32 {
        let (u, v) = (u.min(v), u.max(v));
        if let Some(&(_, _, t)) = self.ties.iter().find(|&&(a, b, _)| a == u && b == v) {
            return t;
        }
        let t = self.var();
        self.ties.push((u, v, t));
        let (mu, mv) = (self.friends[u].ev_move, self.friends[v].ev_move);
        let (a, b) = (self.b(mu, mv), self.b(mv, mu));
        self.clause(&[-t, -a]);
        self.clause(&[-t, -b]);
        for z in 0..self.n_ev {
            if z == mu || z == mv {
                continue;
            }
            for (x, y) in [(mu, mv), (mv, mu)] {
                let (zx, zy) = (self.b(z, x), self.b(z, y));
                self.clause(&[-t, -zx, zy]);
                let (xz, yz) = (self.b(x, z), self.b(y, z));
                self.clause(&[-t, -xz, yz]);
            }
        }
        t
    }

    /// A literal true iff the weighted sum of `terms` reaches `cap`
    /// (sequential counter, both directions).
    fn counter(&mut self, terms: &[(i32, usize)], cap: usize) -> i32 {
        // prev[j - 1]: the sum so far >= j (j = 1..=cap); 0 = false.
        let mut prev = vec![0i32; cap];
        for &(a, w) in terms {
            let mut cur = vec![0i32; cap];
            for j in 1..=cap {
                let s = self.var();
                cur[j - 1] = s;
                let p = prev[j - 1];
                if p != 0 {
                    self.clause(&[-p, s]);
                }
                if j <= w {
                    self.clause(&[-a, s]);
                } else if prev[j - w - 1] != 0 {
                    let q = prev[j - w - 1];
                    self.clause(&[-a, -q, s]);
                }
                // s -> p or (a and sum-so-far >= j - w)
                let mut c = vec![-s, a];
                if p != 0 {
                    c.push(p);
                }
                self.clause(&c);
                if j > w {
                    let q = prev[j - w - 1];
                    let mut c = vec![-s];
                    if p != 0 {
                        c.push(p);
                    }
                    if q != 0 {
                        c.push(q);
                    }
                    self.clause(&c);
                }
            }
            prev = cur;
        }
        match prev[cap - 1] {
            0 => {
                let f = self.var();
                self.clause(&[-f]);
                f
            }
            v => v,
        }
    }

    /// A completion of `fixes`, or a refutation (exact).
    pub fn complete(&mut self, fixes: &[Fix]) -> SatResult {
        self.calls += 1;
        let mut assume: Vec<(i32, Fix)> = Vec::with_capacity(fixes.len());
        for &f in fixes {
            let lit = match f {
                Fix::Move { cell, k } | Fix::NotMove { cell, k } => {
                    if k == MOVE_EXILE {
                        self.friends
                            .iter()
                            .find(|x| x.cell == cell)
                            .and_then(|x| (x.exiled != 0).then_some(x.exiled))
                    } else if let Some(d) = move_dest_opt(cell as usize, k) {
                        self.friends
                            .iter()
                            .find(|x| x.cell == cell)
                            .and_then(|x| {
                                x.final_at
                                    .iter()
                                    .find(|&&(c, _)| c as usize == d)
                                    .map(|&(_, v)| v)
                            })
                    } else {
                        None
                    }
                }
                Fix::Fate { cell, t } | Fix::NotFate { cell, t } => self
                    .enemies
                    .iter()
                    .find(|x| x.cell == cell)
                    .and_then(|x| (x.fate[t as usize] != 0).then_some(x.fate[t as usize])),
            };
            let neg = matches!(f, Fix::NotMove { .. } | Fix::NotFate { .. });
            match lit {
                Some(l) => assume.push((if neg { -l } else { l }, f)),
                // a choice the encoding does not have: excluding it changes nothing, requiring it refutes
                None if neg => {}
                None => return SatResult::Refuted(vec![f]),
            }
        }
        let t0 = std::time::Instant::now();
        let _inflight = self.watch(fixes);
        let cap = sat_conflicts();
        if cap > 0 {
            // per solve call: CaDiCaL resets its limits after each one
            let _ = self.s.set_limit("conflicts", cap);
        }
        let secs = sat_secs();
        if secs > 0.0 {
            // the terminate callback's clock restarts at each solve call
            self.s.set_callbacks(Some(cadical::Timeout::new(secs)));
        }
        match self.s.solve_with(assume.iter().map(|&(l, _)| l)) {
            Some(true) => {
                self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "sat");
                LONG_RING.with(|c| c.set(false));
                let (spec, order) = self.model();
                if LONG_RING.with(|c| c.get()) {
                    // (2026-11-12) the model moves a ring of more than MAX_CYCLE units at once: not an action the
                    // engine takes (gen 20 on 10x10 panicked on a ring of 17). Undecided, not a witness.
                    SAT_LONG_RING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return SatResult::Unknown;
                }
                SatResult::Witness(spec, order)
            }
            None => {
                SAT_UNKNOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "unknown");
                SatResult::Unknown
            }
            Some(false) => {
                self.dump_slow(fixes, t0.elapsed().as_secs_f64(), "unsat");
                SatResult::Refuted(
                    assume
                        .iter()
                        .filter(|&&(l, _)| self.s.failed(l))
                        .map(|&(_, f)| f)
                        .collect(),
                )
            }
        }
    }

    /// (2026-11-11) With `SAT_DUMP`: registers this call so that a watchdog thread dumps it (outcome "running") if it is
    /// still going after `SAT_SLOW_SECS` -- the stalled 10x10 calls never returned, caps or not, so a dump made on return
    /// never saw them. The guard unregisters it.
    fn watch(&self, fixes: &[Fix]) -> Option<InFlight> {
        std::env::var_os("SAT_DUMP")?;
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static STARTED: std::sync::Once = std::sync::Once::new();
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let line = self.dump_line(fixes, 0.0, "running");
        INFLIGHT.lock().unwrap().insert(id, (std::time::Instant::now(), line, false));
        STARTED.call_once(|| {
            std::thread::spawn(|| {
                let path = std::env::var("SAT_DUMP").unwrap();
                let slow: f64 = std::env::var("SAT_SLOW_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(2.0);
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    let mut out = Vec::new();
                    for (_, (t, line, done)) in INFLIGHT.lock().unwrap().iter_mut() {
                        if !*done && t.elapsed().as_secs_f64() >= slow {
                            *done = true;
                            out.push(line.clone());
                        }
                    }
                    if !out.is_empty() {
                        use std::io::Write;
                        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                            for l in out {
                                let _ = writeln!(f, "{l}");
                            }
                        }
                    }
                }
            });
        });
        Some(InFlight(id))
    }

    fn dump_line(&self, fixes: &[Fix], secs: f64, outcome: &str) -> String {
        let fx: Vec<serde_json::Value> = fixes
            .iter()
            .map(|f| match *f {
                Fix::Move { cell, k } => serde_json::json!(["m", cell, k]),
                Fix::Fate { cell, t } => serde_json::json!(["f", cell, t]),
                Fix::NotMove { cell, k } => serde_json::json!(["nm", cell, k]),
                Fix::NotFate { cell, t } => serde_json::json!(["nf", cell, t]),
            })
            .collect();
        serde_json::json!({
            "base": Minions::encode_state(&self.base).iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "fixes": fx,
            "friends": self.friends.len(),
            "enemies": self.enemies.len(),
            "events": self.n_ev,
            "vars": self.nv,
            "clauses": self.n_clauses,
            "ties": self.ties.len(),
            "calls": self.calls,
            "secs": secs,
            "outcome": outcome,
            "cap": sat_conflicts(),
        })
        .to_string()
    }

    /// (2026-11-11) `SAT_DUMP=<file>`: a call slower than `SAT_SLOW_SECS` (default 2) or capped appends a JSON line -- the
    /// turn start (`Minions::encode_state`, hex), the fixes, the encoding's size and the outcome -- for offline replay
    /// ([`tests::sat_replay`]).
    fn dump_slow(&self, fixes: &[Fix], secs: f64, outcome: &str) {
        static PATH: std::sync::OnceLock<Option<(String, f64)>> = std::sync::OnceLock::new();
        let Some((path, slow)) = PATH.get_or_init(|| {
            std::env::var("SAT_DUMP").ok().map(|p| {
                let slow = std::env::var("SAT_SLOW_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(2.0);
                (p, slow)
            })
        }) else {
            return;
        };
        if secs < *slow && outcome != "unknown" {
            return;
        }
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let line = self.dump_line(fixes, secs, outcome);
        let _g = LOCK.lock();
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "{line}");
        }
    }

    fn val(&self, l: i32) -> bool {
        self.s.value(l) == Some(true)
    }

    /// The model's declaration and a schedule for it.
    fn model(&self) -> (TurnSpec, Vec<MinionsMove>) {
        let mut spec = TurnSpec::empty();
        let mut fdest = vec![0u8; self.friends.len()];
        for (i, f) in self.friends.iter().enumerate() {
            let &(d, _) = f
                .dest
                .iter()
                .find(|&&(_, v)| self.val(v))
                .expect("one operating cell");
            fdest[i] = d;
            spec.moves[f.cell as usize] = if f.exiled != 0 && self.val(f.exiled) {
                MOVE_EXILE
            } else {
                offset_index(f.cell, d).expect("an offset")
            };
        }
        for e in &self.enemies {
            let t = (0..3)
                .find(|&k| e.fate[k] != 0 && self.val(e.fate[k]))
                .expect("one fate");
            spec.targets[e.cell as usize] = [TARGET_STAY, TARGET_KILL, TARGET_UNSUMMON][t];
        }
        // Tied moves (union-find over the true ties): one event per group.
        let nf = self.friends.len();
        let mut root: Vec<usize> = (0..nf).collect();
        fn find(r: &mut [usize], mut x: usize) -> usize {
            while r[x] != x {
                r[x] = r[r[x]];
                x = r[x];
            }
            x
        }
        for &(u, v, t) in &self.ties {
            if self.val(t) {
                let (a, b) = (find(&mut root, u), find(&mut root, v));
                root[a] = b;
            }
        }
        // Events that happen, ordered by how many others precede them (a
        // tied group's members all have the same count).
        let mut evs: Vec<(usize, MinionsMove)> = Vec::new();
        for (i, f) in self.friends.iter().enumerate() {
            if fdest[i] == f.cell || find(&mut root, i) != i {
                // A tied group is played from its root, below.
            } else {
                let group: Vec<usize> = (0..nf)
                    .filter(|&j| fdest[j] != self.friends[j].cell && find(&mut root, j) == i)
                    .collect();
                for m in group_moves(
                    &group
                        .iter()
                        .map(|&j| (self.friends[j].cell, fdest[j]))
                        .collect::<Vec<_>>(),
                ) {
                    evs.push((f.ev_move, m));
                }
            }
            let fst = self.base.effective_stats_at(f.cell);
            let is_flurry_dmg = fst.flurry && matches!(fst.attack, Attack::Damage(_));
            for &(e, ref vars) in &f.att {
                let count = vars.iter().filter(|&&v| self.val(v)).count();
                if count == 0 {
                    continue;
                }
                let to = self.enemies[e].cell;
                if is_flurry_dmg {
                    evs.push((
                        f.ev_att,
                        MinionsMove::AttackSplit {
                            from: fdest[i],
                            to,
                            dmg: count as u8,
                        },
                    ));
                } else {
                    for _ in 0..count {
                        evs.push((f.ev_att, MinionsMove::Attack { from: fdest[i], to }));
                    }
                }
            }
            if f.exiled != 0 && self.val(f.exiled) {
                evs.push((f.ev_exile, MinionsMove::Exile { at: fdest[i] }));
            }
        }
        // A group whose root stays: play it from its first mover.
        for i in 0..nf {
            let r = find(&mut root, i);
            if r == i || fdest[r] != self.friends[r].cell || fdest[i] == self.friends[i].cell {
                continue;
            }
            let first = (0..nf)
                .find(|&j| find(&mut root, j) == r && fdest[j] != self.friends[j].cell)
                .expect("a mover");
            if first != i {
                continue;
            }
            let group: Vec<usize> = (0..nf)
                .filter(|&j| fdest[j] != self.friends[j].cell && find(&mut root, j) == r)
                .collect();
            for m in group_moves(
                &group
                    .iter()
                    .map(|&j| (self.friends[j].cell, fdest[j]))
                    .collect::<Vec<_>>(),
            ) {
                evs.push((self.friends[i].ev_move, m));
            }
        }
        let mut keyed: Vec<(usize, MinionsMove)> = evs
            .iter()
            .map(|&(x, m)| {
                let k = (0..self.n_ev)
                    .filter(|&y| y != x && self.val(self.b(y, x)))
                    .count();
                (k, m)
            })
            .collect();
        keyed.sort_by_key(|&(k, _)| k);
        (spec, keyed.into_iter().map(|(_, m)| m).collect())
    }

    pub fn base(&self) -> &MinionsState {
        &self.base
    }
}

/// Simultaneous moves `(origin, destination)` as legal actions: each one
/// whose destination no other member still stands on, in turn, then the
/// rings left as cyclic moves.
fn group_moves(group: &[(u8, u8)]) -> Vec<MinionsMove> {
    let mut left: Vec<(u8, u8)> = group.to_vec();
    let mut out = Vec::with_capacity(left.len());
    loop {
        let Some(i) = left
            .iter()
            .position(|&(_, d)| !left.iter().any(|&(o, _)| o == d))
        else {
            break;
        };
        let (from, to) = left.remove(i);
        out.push(MinionsMove::Move { from, to });
    }
    while let Some(&(o, _)) = left.first() {
        let mut ring = vec![o];
        let mut x = left.iter().find(|&&(a, _)| a == o).unwrap().1;
        while x != o {
            ring.push(x);
            x = left.iter().find(|&&(a, _)| a == x).expect("a ring").1;
        }
        left.retain(|&(a, _)| !ring.contains(&a));
        if ring.len() > crate::game::MAX_CYCLE {
            LONG_RING.with(|c| c.set(true));
            continue;
        }
        out.push(MinionsMove::cycle(&ring));
    }
    out
}

/// The decided variables of a turn under construction (a lattice node):
/// fates of the enemies, then moves of the friends, decided so far.
pub fn fixes_of(s: &StepState) -> Vec<Fix> {
    let (nf, nm) = match s.stage {
        Stage::Fates => (s.idx, 0),
        Stage::Moves => (s.enemies.len(), s.idx),
        Stage::Spawns
        | Stage::Terminal
        | Stage::EndDurations
        | Stage::CardSettlement
        | Stage::PostCombatBoard
        | Stage::CombatSpells => {
            (s.enemies.len(), s.friends.len())
        }
        Stage::PickNecro => (0, 0),
    };
    let mut out = Vec::with_capacity(nf + nm);
    for &e in &s.enemies[..nf] {
        out.push(Fix::Fate {
            cell: e,
            t: s.spec.targets[e as usize],
        });
    }
    for &f in &s.friends[..nm] {
        out.push(Fix::Move {
            cell: f,
            k: s.spec.moves[f as usize],
        });
    }
    out
}

/// The minimal sets of enemies (bit masks of enemy indices) whose removal
/// opens some path of at most `speed` steps from `o` to `d` (empty: none
/// needed; no sets: unreachable). `blockers`: the enemy cells that block
/// (none for flying units). `impassable`: terrain cells (water for ground
/// units) that can never be entered or traversed.
fn blocker_sets(
    o: u8,
    d: u8,
    speed: u8,
    blockers: u128,
    impassable: u128,
    enemy_at: &[usize; NUM_CELLS],
) -> Vec<u128> {
    let mut sets: Vec<u128> = Vec::new();
    fn walk(
        at: u8,
        d: u8,
        left: u8,
        mask: u128,
        seen: u128,
        blockers: u128,
        impassable: u128,
        enemy_at: &[usize; NUM_CELLS],
        out: &mut Vec<u128>,
    ) {
        for n in cells(dilate(bit(at)) & !(seen | impassable)) {
            let m = if has(blockers, n) {
                mask | (1u128 << enemy_at[n as usize])
            } else {
                mask
            };
            if n == d {
                out.push(m);
            } else if left > 1 {
                walk(
                    n,
                    d,
                    left - 1,
                    m,
                    seen | bit(n),
                    blockers,
                    impassable,
                    enemy_at,
                    out,
                );
            }
        }
    }
    walk(o, d, speed, 0, bit(o), blockers, impassable, enemy_at, &mut sets);
    sets.sort_unstable();
    sets.dedup();
    let all = sets.clone();
    sets.retain(|&s| !all.iter().any(|&t| t != s && t & s == t));
    sets
}

/// Replay `order` from `base` through the game rules (skipping attacks on
/// units already gone) and check it realizes `spec`'s moves and fates.
pub fn verify(base: &MinionsState, spec: &TurnSpec, order: &[MinionsMove]) -> Result<(), String> {
    let mut s = base.clone();
    let mut bounced = [0u8; NUM_BUYABLE];
    let mut blinked = [0u8; NUM_BUYABLE];
    let mut origin = [NO_CELL; NUM_CELLS];
    let mut exiled: Bb = 0;
    for c in 0..NUM_CELLS as u8 {
        if let Some((0, _)) = base.piece_at(c) {
            origin[c as usize] = c;
        }
    }
    for &m in order {
        if let MinionsMove::Attack { to, .. } | MinionsMove::AttackSplit { to, .. } = m {
            if s.piece_at(to).is_none_or(|(side, _)| side == 0) {
                continue;
            }
        }
        if !Minions::is_legal(&s, &m) {
            return Err(format!("illegal {m:?}"));
        }
        match m {
            MinionsMove::Move { .. } | MinionsMove::Cycle { .. } => {
                let moved: Vec<(u8, u8)> = m
                    .relocations()
                    .map(|(f, t)| (origin[f as usize], t))
                    .collect();
                for (f, _) in m.relocations() {
                    origin[f as usize] = NO_CELL;
                }
                for (o, t) in moved {
                    origin[t as usize] = o;
                }
            }
            MinionsMove::Exile { at } => {
                let o = origin[at as usize];
                if o == NO_CELL {
                    return Err(format!("exile at {at} has no friendly origin"));
                }
                exiled |= bit(o);
                origin[at as usize] = NO_CELL;
            }
            _ => {}
        }
        s = Minions::apply(&s, &m);
    }
    for c in 0..NUM_CELLS as u8 {
        if let Some((0, u)) = base.piece_at(c) {
            let k = spec.moves[c as usize];
            if k == MOVE_EXILE {
                if !has(exiled, c) {
                    return Err(format!("friend from {c} not exiled"));
                }
                if base.effective_stats_at(c).blink && (base.pstate[c as usize] & EXHAUSTED == 0) {
                    if let Some(slot) = u.reinforcement_slot() {
                        blinked[slot] += 1;
                    }
                }
            } else {
                let d = move_dest_opt(c as usize, k)
                    .ok_or_else(|| format!("bad move {k} from {c}"))? as u8;
                if s.piece_at(d) != Some((0, u)) || origin[d as usize] != c {
                    return Err(format!("friend from {c} not at {d}"));
                }
            }
        }
        if let Some((1, u)) = base.piece_at(c) {
            let gone = s.piece_at(c).is_none_or(|(side, _)| side == 0);
            let want = spec.targets[c as usize];
            if gone != (want != TARGET_STAY) {
                return Err(format!("enemy {u:?} at {c}: fate {want}, gone {gone}"));
            }
            if want == TARGET_UNSUMMON {
                if let Some(k) = u.reinforcement_slot() {
                    bounced[k] += 1;
                }
            }
        }
    }
    // Unsummons and blinked friendly reinforcements, per unit type, exactly as declared.
    for k in 0..NUM_BUYABLE {
        let got_uns = s.reinforcements[1][k] - base.reinforcements[1][k];
        if got_uns != bounced[k] {
            return Err(format!(
                "slot {k}: {got_uns} unsummoned, {} declared",
                bounced[k]
            ));
        }
        let got_blk = s.reinforcements[0][k] - base.reinforcements[0][k];
        if got_blk != blinked[k] {
            return Err(format!(
                "slot {k}: {got_blk} blinked to reinforcements, {} declared",
                blinked[k]
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::encode_cell;
    use crate::map::idx;
    use crate::spells::{SpellId, WAVE1_SPELL_MASK};
    use crate::units::{
        NecroSpec, UnitDef, UnitTable, CAT_SORCERER, CAT_WIGHT, CLASSIC_SKELETON, CLASSIC_WARG,
        NECRO_ARCANE, NECRO_BASIC, NECRO_DEADLY, NECRO_FLURRY, NECRO_MOUNTED, NECRO_RANGED,
        NECRO_ZOMBIE, NUM_BUYABLE,
    };

    /// (2026-11-11) Hunts slow SAT calls on random openings (CPU only): `SAT_HUNT_POS` positions after `SAT_HUNT_TURNS`
    /// random turns (default 40 / 22), each encoded once and asked 6 played declarations and 6 perturbed ones; prints the
    /// encoding size and the slowest calls. With `SAT_DUMP` the slow ones are dumped for [`sat_replay`].
    /// `cargo test --release --features board10 sat_hunt -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn sat_hunt() {
        use rand::seq::SliceRandom;
        let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (npos, turns) = (env("SAT_HUNT_POS", 40), env("SAT_HUNT_TURNS", 22) as u32);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(env("SAT_HUNT_SEED", 5));
        let mut all: Vec<(f64, &str, usize)> = Vec::new();
        // SAT_HUNT_GAMES=<dir>: turn starts from lattice-gen game logs (`games/*.jsonl`, `turns[].pos`) instead, the
        // `npos` with the most units.
        let mut from_logs: Vec<MinionsState> = Vec::new();
        if let Ok(dir) = std::env::var("SAT_HUNT_GAMES") {
            for e in std::fs::read_dir(&dir).unwrap() {
                let p = e.unwrap().path();
                if !p.file_name().unwrap().to_string_lossy().starts_with('w') {
                    continue;
                }
                for line in std::fs::read_to_string(&p).unwrap().lines() {
                    let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else { continue };
                    for t in v["turns"].as_array().into_iter().flatten() {
                        let Some(hx) = t["pos"].as_str() else { continue };
                        let b: Vec<u8> = (0..hx.len()).step_by(2).map(|j| u8::from_str_radix(&hx[j..j + 2], 16).unwrap()).collect();
                        if let Ok(st) = Minions::decode_state(&b) {
                            from_logs.push(st);
                        }
                    }
                }
            }
            let units = |s: &MinionsState| (0..NUM_CELLS as u8).filter(|&c| s.piece_at(c).is_some()).count();
            from_logs.sort_by_key(|s| std::cmp::Reverse(units(s)));
            from_logs.truncate(npos as usize);
            eprintln!("{} turn starts from {dir} (most units first)", from_logs.len());
        }
        let npos = if from_logs.is_empty() { npos } else { from_logs.len() as u64 };
        for g in 0..npos {
            let real = if from_logs.is_empty() {
                crate::selfplay::random_opening(turns, 1.0884, &mut rng).0
            } else {
                from_logs[g as usize].clone()
            };
            let mut base = StepState::begin(&real, g).base;
            if crate::lattice::necro_kill(&StepState::begin(&real, g)).is_ok() {
                continue;
            }
            // SAT_HUNT_FILL=p: each empty cell gets a copy of a random non-necromancer piece already on the board with
            // probability p (both sides alike): denser boards than self-play reaches, for the encoding's scaling.
            let fill: f64 = std::env::var("SAT_HUNT_FILL").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            if fill > 0.0 {
                let base = &mut std::sync::Arc::make_mut(&mut base).state;
                let pieces: Vec<u8> = (0..NUM_CELLS)
                    .filter(|&c| {
                        base.piece_at(c as u8)
                            .is_some_and(|(sd, u)| !base.stats_for(sd, u).necromancer)
                    })
                    .map(|c| base.cells[c])
                    .collect();
                for c in 0..NUM_CELLS {
                    if base.cells[c] == 0 && !pieces.is_empty() && rng.gen_bool(fill) {
                        base.cells[c] = pieces[rng.gen_range(0..pieces.len())];
                    }
                }
            }
            let t = std::time::Instant::now();
            let mut ts = TurnSat::new(&base);
            let enc = t.elapsed().as_secs_f64();
            let mut slow = (0.0f64, "");
            // SAT_HUNT_KILLS=q: instead, fates-only fixes declaring each killable enemy killed with probability q
            // (6 draws), as a fates-first lattice node does: infeasible ones are damage-assignment refutations.
            let kills: f64 = std::env::var("SAT_HUNT_KILLS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            for i in 0..12 {
                if kills > 0.0 {
                    if i >= 6 {
                        break;
                    }
                    // among the enemies killable on their own, a random subset of size frac (i+1)/6 x kills x |K|
                    let cand: Vec<u8> = ts
                        .enemies
                        .iter()
                        .filter(|e| !base.stats_for(1, e.unit).necromancer)
                        .map(|e| e.cell)
                        .collect();
                    let killable: Vec<u8> = cand
                        .into_iter()
                        .filter(|&c| matches!(ts.complete(&[Fix::Fate { cell: c, t: TARGET_KILL }]), SatResult::Witness(..)))
                        .collect();
                    let m = (((i + 1) as f64 / 6.0) * kills * killable.len() as f64).ceil() as usize;
                    let mut pick = killable.clone();
                    pick.shuffle(&mut rng);
                    pick.truncate(m.max(1));
                    let fx: Vec<Fix> = pick.iter().map(|&c| Fix::Fate { cell: c, t: TARGET_KILL }).collect();
                    eprint!("  {} killable;", killable.len());
                    let t = std::time::Instant::now();
                    let r = ts.complete(&fx);
                    let el = t.elapsed().as_secs_f64();
                    let o = match r {
                        SatResult::Witness(..) => "sat",
                        SatResult::Refuted(_) => "unsat",
                        SatResult::Unknown => "unknown",
                    };
                    eprintln!("  {} kills -> {o} in {el:.3}s", fx.len());
                    all.push((el, o, ts.n_ev));
                    if el > slow.0 {
                        slow = (el, o);
                    }
                    continue;
                }
                let Some((spec, _)) = random_turn(&base, &mut rng) else {
                    continue;
                };
                let fx = if i < 6 {
                    let p = rng.gen_range(0.0..1.0);
                    fixes_of(&base, &spec, |_| rng.gen_bool(p)).0
                } else {
                    let mut q = spec;
                    for c in 0..NUM_CELLS as u8 {
                        if rng.gen_bool(0.15) {
                            match base.piece_at(c) {
                                Some((0, _)) => q.moves[c as usize] = rng.gen_range(0..N_OFFSETS as u8),
                                Some((sd, u)) => {
                                    let st = base.stats_for(sd, u);
                                    let ok: Vec<u8> = [TARGET_STAY, TARGET_KILL, TARGET_UNSUMMON]
                                        .into_iter()
                                        .filter(|&t| !(t == TARGET_UNSUMMON && st.persistent) && !(t == TARGET_KILL && st.necromancer))
                                        .collect();
                                    q.targets[c as usize] = ok[rng.gen_range(0..ok.len())];
                                }
                                None => {}
                            }
                        }
                    }
                    let keep: Vec<bool> = (0..NUM_CELLS).map(|_| rng.gen_bool(0.6)).collect();
                    fixes_of(&base, &q, |c| keep[c as usize])
                        .0
                        .into_iter()
                        .filter(|f| !matches!(f, Fix::Move { cell, k } if *k != MOVE_EXILE && move_dest_opt(*cell as usize, *k).is_none()))
                        .collect()
                };
                let t = std::time::Instant::now();
                let r = ts.complete(&fx);
                let el = t.elapsed().as_secs_f64();
                let o = match r {
                    SatResult::Witness(..) => "sat",
                    SatResult::Refuted(_) => "unsat",
                    SatResult::Unknown => "unknown",
                };
                all.push((el, o, ts.n_ev));
                if el > slow.0 {
                    slow = (el, o);
                }
            }
            eprintln!(
                "pos {g}: {} friends, {} enemies, {} events, {} vars, {} clauses, encode {enc:.2}s; slowest call {:.3}s ({})",
                ts.friends.len(),
                ts.enemies.len(),
                ts.n_ev,
                ts.nv,
                ts.n_clauses,
                slow.0,
                slow.1
            );
        }
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        let n = all.len().max(1);
        eprintln!(
            "{} calls; median {:.4}s; slowest {:?}",
            all.len(),
            all[n / 2].0,
            &all[..all.len().min(10)]
        );
    }

    /// (2026-11-11) Replays `SAT_DUMP` lines (`SAT_REPLAY=<file>`, optional `SAT_REPLAY_N` lines): re-encodes each turn start,
    /// re-solves its fixes at the current `SAT_CONFLICTS` and prints the encoding size, the time to encode and to solve.
    /// `cargo test --release sat_replay -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn sat_replay() {
        let Ok(path) = std::env::var("SAT_REPLAY") else {
            eprintln!("set SAT_REPLAY");
            return;
        };
        let n: usize = std::env::var("SAT_REPLAY_N").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
        for (i, line) in std::fs::read_to_string(&path).unwrap().lines().take(n).enumerate() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            let hx = v["base"].as_str().unwrap();
            let bytes: Vec<u8> = (0..hx.len()).step_by(2).map(|j| u8::from_str_radix(&hx[j..j + 2], 16).unwrap()).collect();
            let base = Minions::decode_state(&bytes).unwrap();
            let fixes: Vec<Fix> = v["fixes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| {
                    let (c, x) = (f[1].as_u64().unwrap() as u8, f[2].as_u64().unwrap() as u8);
                    if f[0] == "m" {
                        Fix::Move { cell: c, k: x }
                    } else {
                        Fix::Fate { cell: c, t: x }
                    }
                })
                .collect();
            let t = std::time::Instant::now();
            let mut ts = TurnSat::new(&base);
            let enc = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let r = ts.complete(&fixes);
            let out = match r {
                SatResult::Witness(w, order) => {
                    verify(&base, &w, &order).unwrap();
                    "sat (verified)"
                }
                SatResult::Refuted(_) => "unsat",
                SatResult::Unknown => "unknown (cap)",
            };
            eprintln!(
                "{i}: {} friends, {} enemies, {} events, {} vars, {} clauses, {} fixes; encode {enc:.2}s, solve {:.2}s -> {out} (dumped: {} in {:.1}s)",
                ts.friends.len(),
                ts.enemies.len(),
                ts.n_ev,
                ts.nv,
                ts.n_clauses,
                fixes.len(),
                t.elapsed().as_secs_f64(),
                v["outcome"],
                v["secs"].as_f64().unwrap_or(0.0)
            );
        }
    }
    use crate::steps::{exact_realize, Exact, StepState};
    use rand::{Rng, SeedableRng};

    /// A random attack phase from `base` and the declaration it realizes.
    /// (None: it killed the enemy necromancer -- a terminal turn, which
    /// never has a lattice.)
    fn random_turn(
        base: &MinionsState,
        rng: &mut impl Rng,
    ) -> Option<(TurnSpec, Vec<MinionsMove>)> {
        let mut played = Vec::new();
        let mut removed = [TARGET_STAY; NUM_CELLS];
        let mut s = base.clone();
        // Where each friend that started on a cell is now.
        let mut at: Vec<(u8, u8)> = (0..NUM_CELLS as u8)
            .filter(|&c| matches!(base.piece_at(c), Some((0, _))))
            .map(|c| (c, c))
            .collect();
        for _ in 0..rng.gen_range(0..30) {
            let ms: Vec<MinionsMove> = Minions::legal_moves(&s)
                .into_iter()
                .filter(|m| !matches!(m, MinionsMove::EndPhase | MinionsMove::Buy(_)))
                .collect();
            if ms.is_empty() || s.winner != 0 {
                break;
            }
            let m = ms[rng.gen_range(0..ms.len())];
            // All at once: a cycle's members trade cells.
            let moved: Vec<(usize, u8)> = m
                .relocations()
                .filter_map(|(from, to)| at.iter().position(|x| x.1 == from).map(|i| (i, to)))
                .collect();
            for (i, to) in moved {
                at[i].1 = to;
            }
            played.push(m);
            let mut fate = None;
            if let MinionsMove::Attack { from, to } | MinionsMove::AttackSplit { from, to, .. } = m
            {
                let (asd, au) = s.piece_at(from).unwrap();
                let (tsd, tu) = s.piece_at(to).unwrap();
                fate = Some((
                    to,
                    matches!(s.stats_for(asd, au).attack, Attack::Unsummon(_))
                        && !s.stats_for(tsd, tu).persistent,
                ));
            }
            s = Minions::apply(&s, &m);
            if let Some((to, bounce)) = fate {
                if s.piece_at(to).is_none() {
                    removed[to as usize] = if bounce { TARGET_UNSUMMON } else { TARGET_KILL };
                }
            }
        }
        let mut spec = TurnSpec::empty();
        for &(o, d) in &at {
            spec.moves[o as usize] = offset_index(o, d).unwrap();
        }
        for c in 0..NUM_CELLS {
            spec.targets[c] = removed[c];
        }
        (s.winner == 0).then_some((spec, played))
    }

    fn fixes_of(
        base: &MinionsState,
        spec: &TurnSpec,
        mut keep: impl FnMut(u8) -> bool,
    ) -> (Vec<Fix>, u128, u128) {
        let (mut f, mut dec, mut fat) = (Vec::new(), 0u128, 0u128);
        for c in 0..NUM_CELLS as u8 {
            if !keep(c) {
                continue;
            }
            match base.piece_at(c) {
                Some((0, _)) => {
                    f.push(Fix::Move {
                        cell: c,
                        k: spec.moves[c as usize],
                    });
                    dec |= bit(c);
                }
                Some((_, _)) => {
                    f.push(Fix::Fate {
                        cell: c,
                        t: spec.targets[c as usize],
                    });
                    fat |= bit(c);
                }
                None => {}
            }
        }
        (f, dec, fat)
    }

    /// Cost of encoding a turn and of queries on it (random partial
    /// declarations from played turns, and perturbed ones).
    #[test]
    #[ignore]
    fn sat_speed() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(5);
        let (mut enc, mut q, mut nq, mut worst, mut vars, mut clauses) =
            (0f64, 0f64, 0u32, 0f64, 0f64, 0f64);
        let mut n = 0;
        for g in 0..400u64 {
            let real = crate::selfplay::random_opening(22, 1.0884, &mut rng).0;
            let st = StepState::begin(&real, g);
            if crate::lattice::necro_kill(&st).is_ok() {
                continue;
            }
            let t0 = std::time::Instant::now();
            let mut ts = TurnSat::new(&st.base);
            enc += t0.elapsed().as_secs_f64();
            vars += f64::from(ts.s.num_variables());
            clauses += ts.s.num_clauses() as f64;
            n += 1;
            for _ in 0..10 {
                let Some((spec, _)) = random_turn(&st.base, &mut rng) else {
                    continue;
                };
                let p = rng.gen_range(0.0..1.0);
                let (fx, _, _) = fixes_of(&st.base, &spec, |_| rng.gen_bool(p));
                let mut fx2 = fx.clone();
                for f in fx2.iter_mut() {
                    if let Fix::Fate { t, .. } = f {
                        if rng.gen_bool(0.2) {
                            *t = if *t == TARGET_STAY {
                                TARGET_KILL
                            } else {
                                TARGET_STAY
                            };
                        }
                    }
                }
                for f in [fx, fx2] {
                    let t0 = std::time::Instant::now();
                    let _ = ts.complete(&f);
                    let e = t0.elapsed().as_secs_f64();
                    q += e;
                    worst = worst.max(e);
                    nq += 1;
                }
            }
        }
        eprintln!(
            "{n} turns: encode {:.2} ms ({:.0} vars, {:.0} clauses); {nq} queries {:.3} ms mean, worst {:.1} ms",
            enc / n as f64 * 1e3,
            vars / n as f64,
            clauses / n as f64,
            q / f64::from(nq) * 1e3,
            worst * 1e3
        );
    }

    /// Played declarations (and random subsets of them) are satisfiable and
    /// every witness replays; perturbed ones agree with the exact search
    /// wherever it concludes.
    /// A declared ring of moves completes, as one cyclic move; a unit may
    /// still not enter the cell of a friend who stays.
    #[test]
    fn sat_completes_cyclic_moves() {
        let units = [Unit::ZOMBIE, Unit::WARG, Unit::SERPENT, Unit::GHOST];
        for n in [2, 3, 4] {
            let (mut base, ring) = crate::turn::tests::bare_with_ring(n);
            let mut fixes = Vec::new();
            for i in 0..n {
                base.cells[ring[i] as usize] = 1 + units[i].0;
                let k = offset_index(ring[i], ring[(i + 1) % n]).unwrap();
                fixes.push(Fix::Move { cell: ring[i], k });
            }
            let mut sat = TurnSat::new(&base);
            match sat.complete(&fixes) {
                SatResult::Witness(spec, order) => {
                    verify(&base, &spec, &order).unwrap();
                    assert!(
                        order.iter().any(|m| m.cycle_cells().len() == n),
                        "{order:?}"
                    );
                }
                SatResult::Refuted(f) => panic!("ring of {n} refuted: {f:?}"),
                SatResult::Unknown => panic!("ring of {n}: conflict cap"),
            }
            // The last unit stays instead: nobody can enter its cell.
            let mut stuck = fixes.clone();
            stuck[n - 1] = Fix::Move {
                cell: ring[n - 1],
                k: 0,
            };
            assert!(
                matches!(sat.complete(&stuck), SatResult::Refuted(_)),
                "ring of {n}"
            );
        }
    }

    #[test]
    fn sat_agrees_with_exact_search() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(11);
        let (mut sat_ok, mut agree, mut found, mut impossible, mut unknown) = (0, 0, 0, 0, 0);
        let mut false_refuted = 0;
        let n: u64 = std::env::var("SAT_TEST_POSITIONS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60);
        for g in 0..n {
            let real = crate::selfplay::random_opening(22, 1.0884, &mut rng).0;
            let base = StepState::begin(&real, g).base;
            if crate::lattice::necro_kill(&StepState::begin(&real, g)).is_ok() {
                continue;
            }
            let mut ts = TurnSat::new(&base);
            for _ in 0..6 {
                let Some((spec, played)) = random_turn(&base, &mut rng) else {
                    continue;
                };
                let p = rng.gen_range(0.0..1.0);
                let (fx, _, _) = fixes_of(&base, &spec, |_| rng.gen_bool(p));
                match ts.complete(&fx) {
                    SatResult::Witness(w, order) => {
                        verify(&base, &w, &order).unwrap_or_else(|e| {
                            panic!("bad witness: {e}\n{}\nfixes {fx:?}", base.render())
                        });
                        sat_ok += 1;
                    }
                    SatResult::Refuted(core) => {
                        panic!("a played declaration refuted\n{}\nfixes {fx:?}\nplayed {played:?}\ncore {core:?}", base.render())
                    }
                    SatResult::Unknown => panic!("a played declaration hit the conflict cap\n{}", base.render()),
                }
                // Perturbed: random other choices for a few variables.
                let mut q = spec;
                for c in 0..NUM_CELLS as u8 {
                    if rng.gen_bool(0.15) {
                        match base.piece_at(c) {
                            Some((0, _)) => q.moves[c as usize] = rng.gen_range(0..N_OFFSETS as u8),
                            // Only fates a lattice offers: no unsummon of a
                            // persistent unit, no necromancer kill.
                            Some((sd, u)) => {
                                let st = base.stats_for(sd, u);
                                let ok: Vec<u8> = [TARGET_STAY, TARGET_KILL, TARGET_UNSUMMON]
                                    .into_iter()
                                    .filter(|&t| {
                                        !(t == TARGET_UNSUMMON && st.persistent)
                                            && !(t == TARGET_KILL && st.necromancer)
                                    })
                                    .collect();
                                q.targets[c as usize] = ok[rng.gen_range(0..ok.len())];
                            }
                            None => {}
                        }
                    }
                }
                let keep: Vec<bool> = (0..NUM_CELLS).map(|_| rng.gen_bool(0.6)).collect();
                let (fx, dec, fat) = fixes_of(&base, &q, |c| keep[c as usize]);
                let fx: Vec<Fix> = fx
                    .into_iter()
                    .filter(|f| !matches!(f, Fix::Move { cell, k } if *k != MOVE_EXILE && move_dest_opt(*cell as usize, *k).is_none()))
                    .collect();
                let dec = fx.iter().fold(0u128, |b, f| match f {
                    Fix::Move { cell, .. } => b | bit(*cell),
                    _ => b,
                }) & dec;
                let s = ts.complete(&fx);
                if let SatResult::Witness(w, order) = &s {
                    eprintln!("order {order:?}");
                    verify(&base, w, order).unwrap_or_else(|e| {
                        panic!("bad witness: {e}\n{}\nfixes {fx:?}", base.render())
                    });
                }
                match exact_realize(&base, &q, dec, fat, 2_000_000) {
                    Exact::Found(ew, acts) => {
                        found += 1;
                        if let SatResult::Refuted(core) = &s {
                            panic!(
                                "exact found, SAT refuted\n{}\nfixes {fx:?}\ncore {core:?}\nexact actions {acts:?}\nexact moves {:?}\nexact targets {:?}",
                                base.render(),
                                (0..NUM_CELLS).filter(|&c| ew.moves[c] != 255).map(|c| (c, ew.moves[c], move_dest_opt(c, ew.moves[c]))).collect::<Vec<_>>(),
                                (0..NUM_CELLS).filter(|&c| ew.targets[c] != 0).map(|c| (c, ew.targets[c])).collect::<Vec<_>>()
                            );
                        }
                        agree += 1;
                    }
                    Exact::Impossible => {
                        impossible += 1;
                        if let SatResult::Witness(w, _) = &s {
                            // The witness replays (checked above), so the
                            // search refuted a realizable declaration: its
                            // false refutation, counted.
                            let full = exact_realize(
                                &base,
                                w,
                                base.side_bb(0),
                                base.side_bb(1),
                                5_000_000,
                            );
                            assert!(
                                !matches!(full, Exact::Impossible),
                                "the exact search refutes SAT's verified witness\n{}",
                                base.render()
                            );
                            false_refuted += 1;
                            continue;
                        }
                        agree += 1;
                    }
                    Exact::Unknown => unknown += 1,
                }
            }
        }
        eprintln!(
            "played: {sat_ok} satisfiable; perturbed: {agree} agree ({found} found, {impossible} impossible), {unknown} unknown; exact search's false refutations (SAT witness replays): {false_refuted}"
        );
        assert!(sat_ok > 100 && found > 20 && impossible > 20);
    }

    #[test]
    fn blocker_sets_supports_64_plus_enemies() {
        // Place origin at cell 0 and pick a 2-step destination with all intermediate neighbors
        // occupied by enemies indexed >= 64 (previously panicked/overflowed with u64 shifts).
        let o = 0u8;
        let ring1 = dilate(bit(o)) & !bit(o);
        let ring2 = dilate(ring1) & !(ring1 | bit(o));
        let d = cells(ring2).next().expect("2-step destination");
        let mids: Vec<u8> = cells(ring1 & dilate(bit(d))).collect();
        assert!(!mids.is_empty());

        let mut enemy_at = [usize::MAX; NUM_CELLS];
        let mut blockers = bit(d);
        enemy_at[d as usize] = 64;
        for (idx, &m) in mids.iter().enumerate() {
            enemy_at[m as usize] = 65 + idx;
            blockers |= bit(m);
        }

        let sets = blocker_sets(o, d, 2, blockers, 0, &enemy_at);
        assert_eq!(sets.len(), mids.len());
        for (idx, _) in mids.iter().enumerate() {
            let expected = (1u128 << 64) | (1u128 << (65 + idx));
            assert!(
                sets.contains(&expected),
                "expected high-bit blocker set {expected:#x} in {sets:?}"
            );
        }
    }

    #[test]
    fn exile_free_turn_sat_is_compact_and_lazy_escalates() {
        let base = MinionsState::with_bid(0);
        let nf = base.side_bb(0).count_ones() as usize;
        let ne = base.side_bb(1).count_ones() as usize;

        let mut sat_no_ex = TurnSat::new_with_exile(&base, false);
        let sat_ex = TurnSat::new_with_exile(&base, true);
        assert!(!sat_no_ex.allow_exile());
        assert!(sat_ex.allow_exile());
        assert_eq!(sat_no_ex.n_ev, 2 * nf + ne);
        assert!(
            sat_ex.n_ev > sat_no_ex.n_ev,
            "exile encoding adds ev_exile events"
        );
        assert!(
            sat_no_ex.n_clauses < sat_ex.n_clauses,
            "exile-free TurnSat must have strictly fewer clauses ({} vs {})",
            sat_no_ex.n_clauses,
            sat_ex.n_clauses
        );

        let friend = cells(base.side_bb(0))
            .find(|&c| base.piece_at(c).is_some_and(|(sd, u)| !base.stats_for(sd, u).necromancer))
            .expect("non-necromancer friend");
        let exile_fix = [Fix::Move {
            cell: friend,
            k: MOVE_EXILE,
        }];
        assert!(matches!(
            sat_no_ex.complete(&exile_fix),
            SatResult::Refuted(_)
        ));

        let mut lazy = LazyTurnSat::default();
        assert!(matches!(
            lazy.complete(&base, &[], true),
            SatResult::Witness(_, _)
        ));
        assert!(lazy.no_exile.is_some());
        assert!(
            lazy.exile.is_none(),
            "exile-free satisfiable query must not allocate exile TurnSat"
        );
        assert!(matches!(
            lazy.complete(&base, &exile_fix, false),
            SatResult::Refuted(_)
        ));
        assert!(
            lazy.exile.is_none(),
            "allow_exile=false must never allocate exile TurnSat"
        );
        assert!(matches!(
            lazy.complete(&base, &exile_fix, true),
            SatResult::Witness(_, _)
        ));
        assert!(lazy.exile.is_some());
        assert!(
            lazy.no_exile.is_none(),
            "upgrading to exile TurnSat drops redundant no_exile copy"
        );
    }

    #[test]
    fn turn_sat_solves_and_verifies_flurry_multi_unsummon_and_blink() {
        // 1. Flurry+blink split+blocker-clear counterexample (#1310 §2.B):
        //    F (flurry 4, blink, range 1) on X=(3,3) adjacent to E1=(3,4) (hp 5) and E2=(4,3) (hp 5).
        //    U1 (atk 3, spd 1, range 1) on Y=(2,3) needs X=(3,3) to hit E1=(3,4) (dist((2,3),(3,4))=2, dist((3,3),(3,4))=1).
        //    U2 (atk 3, spd 1, range 1) on Z=(2,2) — wait: let's place U2 on Z=(3,2) (adj to X=(3,3) and E2=(4,3) is dist 2:
        //    actually place E2=(4,2) or U2=(4,4)! Let's check hex neighbors of X=(3,3):
        //    neighbors of (3,3) are (2,3), (4,3), (3,2), (3,4), (4,2), (2,4).
        //    Put E1=(3,4) (def 5), E2=(4,3) (def 5).
        //    Put U1=(2,3) (atk 3, spd 1, r1) -> moves to X=(3,3) to hit E1=(3,4) (dist((2,3),(3,4))=2 > 1).
        //    Put U2=(4,4) (atk 3, spd 1, r1) -> already adjacent to E2=(4,3) (dist 1) AND E1=(3,4) (dist 1).
        //    Even sharper: put U2=(5,3) (atk 3, spd 1, r1) adjacent to E2=(4,3) only!
        //    Then F MUST split 2 onto E1 and 2 onto E2, then blink from X=(3,3) so U1 steps into X=(3,3) and finishes E1!
        let f_def = UnitDef::new(4, 1, 4, 2, 1, 1, false, false, false, false)
            .with_keywords(true, true);
        let u_def = UnitDef::new(3, 1, 3, 2, 1, 1, false, false, false, false);
        let tank_def = UnitDef::new(5, 2, 1, 5, 1, 1, false, false, false, false);
        let roster = UnitTable::from_slice(&[
            f_def,
            u_def,
            tank_def,
            CAT_WIGHT,
            CAT_SORCERER,
            CLASSIC_SKELETON,
            CLASSIC_WARG,
        ]);
        let u_f = Unit::slot(0);
        let u_u = Unit::slot(1);
        let u_tank = Unit::slot(2);
        let u_sorc = Unit::slot(4);
        let u_skel = Unit::slot(5);
        let u_warg = Unit::slot(6);
        let mask = roster.all_buyable_mask();

        let mut base = MinionsState::with_bid(0).with_roster(roster, [mask, mask]);
        base.turn = 2;
        base.side = 0;
        base.cells.fill(0);
        base.pstate.fill(0);
        let c_n0 = idx(0, 0);
        let c_n1 = idx(6, 6);
        let c_x = idx(3, 3);
        let c_e1 = idx(3, 4);
        let c_e2 = idx(4, 3);
        let c_u1 = idx(2, 3);
        let c_u2 = idx(5, 3);
        base.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        base.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        base.cells[c_x as usize] = encode_cell(0, u_f);
        base.cells[c_u1 as usize] = encode_cell(0, u_u);
        base.cells[c_u2 as usize] = encode_cell(0, u_u);
        base.cells[c_e1 as usize] = encode_cell(1, u_tank);
        base.cells[c_e2 as usize] = encode_cell(1, u_tank);
        // Block (2,4) with water so X=(3,3) is the ONLY hex within 1 step of U1=(2,3)
        // adjacent to E1=(3,4): F must split 2+2 from X and blink so U1 steps into X!
        base.water = bit(idx(2, 4));

        let mut sat = TurnSat::new_with_exile(&base, true);
        let fixes = [
            Fix::Fate {
                cell: c_e1,
                t: TARGET_KILL,
            },
            Fix::Fate {
                cell: c_e2,
                t: TARGET_KILL,
            },
            Fix::Move {
                cell: c_x,
                k: MOVE_EXILE,
            },
        ];
        match sat.complete(&fixes) {
            SatResult::Witness(spec, order) => {
                verify(&base, &spec, &order).expect("flurry+blink split witness must verify");
                assert!(order
                    .iter()
                    .any(|m| matches!(m, MinionsMove::AttackSplit { .. })));
                assert!(order.iter().any(|m| matches!(m, MinionsMove::Exile { .. })));
            }
            SatResult::Refuted(r) => panic!("expected SAT flurry+blink witness, refuted: {r:?}"),
            SatResult::Unknown => panic!("unexpected Unknown"),
        }

        // Without exile, U1 cannot reach E1 (dist 2, X blocked by F), so killing both is UNSAT!
        let mut sat_no_ex = TurnSat::new_with_exile(&base, false);
        assert!(matches!(
            sat_no_ex.complete(&[
                Fix::Fate {
                    cell: c_e1,
                    t: TARGET_KILL
                },
                Fix::Fate {
                    cell: c_e2,
                    t: TARGET_KILL
                },
            ]),
            SatResult::Refuted(_)
        ));

        // 2. Sorcerer (`**`, blink): bounces 2 Wargs (SAT + verified), cannot bounce 3 Wargs (UNSAT).
        let mut b_sorc = base.clone();
        b_sorc.cells.fill(0);
        b_sorc.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        b_sorc.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        b_sorc.cells[c_x as usize] = encode_cell(0, u_sorc);
        b_sorc.cells[c_e1 as usize] = encode_cell(1, u_warg);
        b_sorc.cells[c_e2 as usize] = encode_cell(1, u_warg);
        let c_e3 = idx(3, 2);
        b_sorc.cells[c_e3 as usize] = encode_cell(1, u_warg);

        let mut sat_sorc = TurnSat::new_with_exile(&b_sorc, true);
        match sat_sorc.complete(&[
            Fix::Fate {
                cell: c_e1,
                t: TARGET_UNSUMMON,
            },
            Fix::Fate {
                cell: c_e2,
                t: TARGET_UNSUMMON,
            },
            Fix::Move {
                cell: c_x,
                k: MOVE_EXILE,
            },
        ]) {
            SatResult::Witness(spec, order) => {
                verify(&b_sorc, &spec, &order)
                    .expect("sorcerer double-unsummon + blink witness must verify");
            }
            SatResult::Refuted(r) => panic!("expected SAT sorcerer double-unsummon, refuted: {r:?}"),
            SatResult::Unknown => panic!("unexpected Unknown on sorcerer double-unsummon"),
        }
        assert!(matches!(
            sat_sorc.complete(&[
                Fix::Fate {
                    cell: c_e1,
                    t: TARGET_UNSUMMON
                },
                Fix::Fate {
                    cell: c_e2,
                    t: TARGET_UNSUMMON
                },
                Fix::Fate {
                    cell: c_e3,
                    t: TARGET_UNSUMMON
                },
            ]),
            SatResult::Refuted(_)
        ));

        // 3. Sorcerer (`**`) kills 2-HP persistent Skeleton (SAT + verified), cannot kill 3-HP persistent.
        let mut b_pers = base.clone();
        b_pers.cells.fill(0);
        b_pers.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        b_pers.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        b_pers.cells[c_x as usize] = encode_cell(0, u_sorc);
        b_pers.cells[c_e1 as usize] = encode_cell(1, u_skel);
        let mut sat_pers = TurnSat::new_with_exile(&b_pers, true);
        match sat_pers.complete(&[Fix::Fate {
            cell: c_e1,
            t: TARGET_KILL,
        }]) {
            SatResult::Witness(spec, order) => {
                verify(&b_pers, &spec, &order)
                    .expect("sorcerer 2-star persistent kill must verify");
            }
            SatResult::Refuted(r) => panic!("expected SAT sorcerer persistent kill, refuted: {r:?}"),
            SatResult::Unknown => panic!("unexpected Unknown on sorcerer persistent kill"),
        }
    }

    #[test]
    fn turn_sat_all_necro_variants_deadly_ranged_flurry_mounted() {
        let blank = |necros: [NecroSpec; 2]| {
            let mut s = MinionsState::default().with_necros(necros);
            s.cells.fill(0);
            s.pstate.fill(0);
            s.reinforcements = [[0; NUM_BUYABLE]; 2];
            s.turn = 2;
            s.spawn_locked = false;
            s
        };

        // 1. Deadly (`Damage(10)`): cannot unsummon Zombie, CAN kill 4-HP Ghost solo.
        let mut s_dead = blank([NECRO_DEADLY, NECRO_BASIC]);
        let n0 = idx(2, 2);
        let z1 = idx(3, 2);
        let g1 = idx(2, 3);
        s_dead.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_dead.cells[z1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_dead.cells[g1 as usize] = encode_cell(1, Unit::GHOST);
        s_dead.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut ts_dead = TurnSat::new(&s_dead);
        assert!(
            matches!(
                ts_dead.complete(&[Fix::Fate { cell: z1, t: TARGET_UNSUMMON }]),
                SatResult::Refuted(_)
            ),
            "Deadly Necro cannot unsummon"
        );
        assert!(
            matches!(
                ts_dead.complete(&[Fix::Fate { cell: g1, t: TARGET_KILL }]),
                SatResult::Witness(..)
            ),
            "Deadly Necro deals 10 dmg and kills 4-HP Ghost"
        );

        // 2. Ranged (`rng=2`) hits distance-2 Zombie on classic range-1 roster.
        let mut s_rng = blank([NECRO_RANGED, NECRO_ARCANE]);
        let z2 = idx(4, 2);
        s_rng.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_rng.cells[z2 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_rng.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut ts_rng = TurnSat::new(&s_rng);
        assert!(matches!(
            ts_rng.complete(&[
                Fix::Move { cell: n0, k: 0 },
                Fix::Fate { cell: z2, t: TARGET_UNSUMMON },
            ]),
            SatResult::Witness(..)
        ));

        // 3. Flurry (`***`, flying) crosses water and unsummons 3 Zombies in one turn.
        let mut s_fl = blank([NECRO_FLURRY, NECRO_ZOMBIE]);
        let w = idx(3, 2);
        let (e1, e2, e3) = (idx(4, 2), idx(3, 3), idx(3, 1));
        s_fl.water = bit(w);
        s_fl.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_fl.cells[e1 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_fl.cells[e2 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_fl.cells[e3 as usize] = encode_cell(1, Unit::ZOMBIE);
        s_fl.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut ts_fl = TurnSat::new(&s_fl);
        let res = ts_fl.complete(&[
            Fix::Fate { cell: e1, t: TARGET_UNSUMMON },
            Fix::Fate { cell: e2, t: TARGET_UNSUMMON },
            Fix::Fate { cell: e3, t: TARGET_UNSUMMON },
        ]);
        match res {
            SatResult::Witness(_, acts) => {
                let mut cur = s_fl.clone();
                for mv in &acts {
                    assert!(Minions::is_legal(&cur, mv));
                    cur = Minions::apply(&cur, mv);
                }
                assert_eq!(cur.reinforcements[1][0], 3);
            }
            SatResult::Refuted(_) => panic!("expected Flurry 3x unsummon witness, got Refuted"),
            SatResult::Unknown => panic!("expected Flurry 3x unsummon witness, got Unknown"),
        }

        // 4. Mounted (`spd=2, lumbering`) can move 2 hexes, CANNOT move+attack.
        let mut s_mt = blank([NECRO_MOUNTED, NECRO_BASIC]);
        let dest = idx(4, 2);
        let z_adj = idx(5, 2);
        s_mt.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s_mt.cells[z_adj as usize] = encode_cell(1, Unit::ZOMBIE);
        s_mt.cells[idx(5, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut ts_mt = TurnSat::new(&s_mt);
        let k_dest = offset_index(n0, dest).unwrap();
        assert!(matches!(
            ts_mt.complete(&[Fix::Move { cell: n0, k: k_dest }]),
            SatResult::Witness(..)
        ));
        assert!(matches!(
            ts_mt.complete(&[
                Fix::Move { cell: n0, k: k_dest },
                Fix::Fate { cell: z_adj, t: TARGET_UNSUMMON },
            ]),
            SatResult::Refuted(_)
        ));
    }

    #[test]
    fn turn_sat_high_hp_shield_guard_and_same_type_durations() {
        // 1. Stacked Shield high-HP guard (`def = 5 * 2^8 = 1280 > 500`):
        //    TurnSat must refute killing instantaneously via the O(1) sum_dmg < def guard!
        let mut s = MinionsState::with_bid(0).with_spells_empty_hands(WAVE1_SPELL_MASK, false, 7);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.side = 0;
        let (n0, n1) = (idx(0, 0), idx(6, 6));
        let (att, def_hi, def_plain) = (idx(3, 3), idx(3, 4), idx(4, 3));
        s.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[att as usize] = encode_cell(0, Unit::SKELETON); // atk 5
        // Two identical-type enemy Skeletons (base def 2): one stacked with 8 Shields (def 512), one plain (def 2)!
        s.cells[def_hi as usize] = encode_cell(1, Unit::SKELETON);
        s.cells[def_plain as usize] = encode_cell(1, Unit::SKELETON);
        let skel_base = s.stats_for(1, Unit::SKELETON);
        {
            let sp = s.spells.as_deref_mut().unwrap();
            for _ in 0..8 {
                sp.unit_durs[def_hi as usize].apply_spell(&skel_base, SpellId::Shield);
            }
            sp.has_any_dur = true;
        }
        assert_eq!(s.effective_stats_at(def_hi).defense, 512);
        assert_eq!(s.effective_stats_at(def_plain).defense, 2);

        let mut ts = TurnSat::new(&s);
        // Plain Skeleton (def 2) IS killable by our Skeleton (atk 5).
        assert!(matches!(
            ts.complete(&[Fix::Fate { cell: def_plain, t: TARGET_KILL }]),
            SatResult::Witness(..)
        ));
        // Stacked-Shield Skeleton (def 512) is REFUTED immediately by high-HP guard!
        assert!(matches!(
            ts.complete(&[Fix::Fate { cell: def_hi, t: TARGET_KILL }]),
            SatResult::Refuted(_)
        ));

        // 2. FreezeRay reduces attacker to Attack::Damage(0): cannot kill even def-1 enemy.
        let mut s_fr = s.clone();
        s_fr.cells[def_hi as usize] = 0;
        let att_base = s_fr.stats_for(0, Unit::SKELETON);
        {
            let sp = s_fr.spells.as_deref_mut().unwrap();
            sp.unit_durs[att as usize].apply_spell(&att_base, SpellId::FreezeRay);
            sp.has_any_dur = true;
        }
        let mut ts_fr = TurnSat::new(&s_fr);
        assert!(matches!(
            ts_fr.complete(&[Fix::Fate { cell: def_plain, t: TARGET_KILL }]),
            SatResult::Refuted(_)
        ));
    }
}
