//! `rw-bench`: how fast can tier 2 widen with no net at all (user
//! 2026-10-30)? Per position, a prefix trie over the turn's variables in the
//! step tree's fixed order (enemies' fates, friends' moves, spawn cells),
//! every choice uniform among the options not yet exhausted, each option
//! filtered only by the cheap per-variable checks
//! ([`StepState::raw_options`]). A finished path is never repeated: a leaf is
//! marked done, and a node whose options are all done is done itself.
//!
//! Modes:
//! - `unchecked`: leaves are fates+moves declarations, never realized (the
//!   upper bound: what a widening costs before anything checks it);
//! - `check`: each declaration is realized at its leaf (the legality check a
//!   tier-1 visit would make before valuing it); an illegal one is marked
//!   done, legal ones go on to random spawns;
//! - `walk`: as `check`, and after an illegal leaf the path's ancestors are
//!   checked exactly from the bottom up, each infeasible one marked done
//!   (its whole subtree), until a feasible one.
//!
//! Reported per position and pooled: descents, leaves (complete turns),
//! illegal declarations, exact checks, trie size, whether the trie was
//! exhausted (every turn enumerated), and rates.

use crate::steps::{RawStep, Stage, StepState};
use rand::{Rng, SeedableRng};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

const NONE: u32 = u32::MAX;

/// `rw-value --dump` row: u8 bucket (0 fates, 1 moves, 2 spawns, 3 a
/// complete turn), u8 active count, u16 active features [MAX_ACTIVE], f32
/// scalars [N_SCALARS], f32 value (root mover's side; 0 = an illegal
/// declaration).
/// The RW_EXP_DUMP writer (expansion records; see the dump site).
fn exp_dump() -> Option<&'static Mutex<std::io::BufWriter<std::fs::File>>> {
    static W: std::sync::OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> =
        std::sync::OnceLock::new();
    W.get_or_init(|| {
        let p = std::env::var("RW_EXP_DUMP").ok()?;
        Some(Mutex::new(std::io::BufWriter::new(
            std::fs::File::create(p).ok()?,
        )))
    })
    .as_ref()
}

pub const DUMP_ROW: usize = 2 + 2 * crate::steps::MAX_ACTIVE + 4 * crate::steps::N_SCALARS + 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Unchecked,
    Check,
    Walk,
}

pub struct RwCfg {
    pub mode: Mode,
    /// Per position: stop after this long, or this many descents.
    pub secs: f64,
    pub max_descents: u64,
    pub threads: usize,
    pub first: usize,
    pub count: usize,
    pub seed: u64,
}

struct Node {
    /// Options, computed at the first visit (None before).
    opts: Option<Vec<u8>>,
    /// With a guide: each option's child valued (root mover's side).
    vals: Vec<f32>,
    /// With a prior guide: each option's prior logit (PUCT's P).
    pri: Vec<f32>,
    /// Guided PUCT: descents through this node, and the best complete turn
    /// value found below it (max backup; -1 none yet).
    n: u32,
    best: f32,
    kids: Vec<u32>,
    /// Options whose subtree is done.
    n_done: u32,
    done: bool,
}

impl Node {
    fn new() -> Self {
        Node {
            opts: None,
            vals: Vec::new(),
            pri: Vec::new(),
            n: 0,
            best: -1.0,
            kids: Vec::new(),
            n_done: 0,
            done: false,
        }
    }
}

#[derive(Default, Clone, Debug)]
pub struct RwStats {
    pub descents: u64,
    pub leaves: u64,
    pub illegal: u64,
    pub dead_ends: u64,
    pub exact: u64,
    pub exact_dead: u64,
    pub exact_secs: f64,
    pub nodes: u64,
    pub exhausted: bool,
    pub secs: f64,
    pub depth_sum: u64,
    /// Distinct fates+moves declarations reached (legal ones, or every one
    /// unchecked).
    pub decls: u64,
}

/// Mark node `x` (reached by `path`, its ancestors' (node, option index))
/// done and propagate up.
fn finish(trie: &mut [Node], path: &[(u32, usize)], x: u32) {
    if trie[x as usize].done {
        return;
    }
    trie[x as usize].done = true;
    for &(p, _) in path.iter().rev() {
        let nd = &mut trie[p as usize];
        nd.n_done += 1;
        let total = nd.opts.as_ref().map_or(u32::MAX, |o| o.len() as u32);
        if nd.n_done < total {
            return;
        }
        nd.done = true;
    }
}

/// One position's trie, run to the budget.
pub fn run_position(root: &StepState, cfg: &RwCfg, seed: u64) -> RwStats {
    run_position_with(root, cfg, seed, &mut |_| true, None)
}

/// A value-guided walk (user 2026-10-30: a cheap net valuing each option's
/// child in the fixed order, legality left to the leaf): `value(s, opts)`
/// gives each option's child value for the root's mover, computed once per
/// trie node; a descent picks among the live options by softmax(v / tau)
/// (tau 0: the best live one, i.e. best-first enumeration).
pub struct Guide<'a> {
    pub value: &'a dyn Fn(&StepState, &[u8]) -> Vec<f32>,
    pub tau: f32,
    /// > 0: PUCT over the trie instead (the tier-2 search): an option scores
    /// q + c P sqrt(N + 1) / (1 + n), P = softmax(v / tau) over the node's
    /// options, q the best turn found below it (its guide value until a
    /// descent has gone through it), n its descents.
    pub c: f32,
    /// PUCT priors as logits over the node's options (RW_GUIDE_PRIOR: the
    /// tier-2 net's own prior), instead of softmax(v / tau).
    pub prior: Option<&'a dyn Fn(&StepState, &[u8]) -> Vec<f32>>,
}

/// [`run_position`], handing each complete turn's final step state to
/// `on_leaf` (false: stop).
pub fn run_position_with(
    root: &StepState,
    cfg: &RwCfg,
    seed: u64,
    on_leaf: &mut dyn FnMut(StepState) -> bool,
    guide: Option<&Guide>,
) -> RwStats {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let mut trie = vec![Node::new()];
    let mut st = RwStats::default();
    let realize = cfg.mode != Mode::Unchecked;
    let t0 = Instant::now();
    let mut path: Vec<(u32, usize)> = Vec::new();
    let mut live: Vec<usize> = Vec::new();
    let mut stop = false;
    while !stop && !trie[0].done && st.descents < cfg.max_descents {
        if st.descents % 64 == 0 && t0.elapsed().as_secs_f64() >= cfg.secs {
            break;
        }
        st.descents += 1;
        let mut s = root.clone();
        let mut x = 0u32;
        path.clear();
        loop {
            if trie[x as usize].opts.is_none() {
                let o = s.raw_options();
                trie[x as usize].kids = vec![NONE; o.len()];
                if let Some(g) = guide {
                    if !o.is_empty() {
                        trie[x as usize].vals = (g.value)(&s, &o);
                        if let Some(p) = g.prior {
                            trie[x as usize].pri = p(&s, &o);
                        }
                    }
                }
                trie[x as usize].opts = Some(o);
            }
            let nd = &trie[x as usize];
            let opts = nd.opts.as_ref().unwrap();
            if opts.is_empty() {
                st.dead_ends += 1;
                finish(&mut trie, &path, x);
                break;
            }
            live.clear();
            live.extend(
                (0..opts.len()).filter(|&i| nd.kids[i] == NONE || !trie[nd.kids[i] as usize].done),
            );
            debug_assert!(!live.is_empty(), "a node not done has a live option");
            let i = match guide {
                None => live[rng.gen_range(0..live.len())],
                Some(g) if g.c > 0.0 => {
                    let v = &nd.vals;
                    // P: the prior's softmax, or softmax(v / tau)
                    let (pl, tau): (&[f32], f32) = if nd.pri.len() == v.len() {
                        (&nd.pri, 1.0)
                    } else {
                        (v, g.tau.max(1e-3))
                    };
                    let m = pl.iter().copied().fold(f32::MIN, f32::max);
                    let z: f32 = pl.iter().map(|&a| ((a - m) / tau).exp()).sum();
                    let sq = (nd.n as f32 + 1.0).sqrt();
                    let score = |a: usize| {
                        let (n, q) = match nd.kids[a] {
                            NONE => (0, v[a]),
                            c if trie[c as usize].n == 0 => (0, v[a]),
                            c => (trie[c as usize].n, trie[c as usize].best.max(0.0)),
                        };
                        q + g.c * ((pl[a] - m) / tau).exp() / z * sq / (1.0 + n as f32)
                    };
                    *live
                        .iter()
                        .max_by(|&&a, &&b| score(a).total_cmp(&score(b)))
                        .unwrap()
                }
                Some(g) => {
                    let v = &nd.vals;
                    if g.tau <= 0.0 {
                        *live
                            .iter()
                            .max_by(|&&a, &&b| v[a].total_cmp(&v[b]))
                            .unwrap()
                    } else {
                        let m = live.iter().map(|&a| v[a]).fold(f32::MIN, f32::max);
                        let w: Vec<f32> =
                            live.iter().map(|&a| ((v[a] - m) / g.tau).exp()).collect();
                        let mut r = rng.gen::<f32>() * w.iter().sum::<f32>();
                        let mut pick = live[live.len() - 1];
                        for (&a, &wa) in live.iter().zip(&w) {
                            if r < wa {
                                pick = a;
                                break;
                            }
                            r -= wa;
                        }
                        pick
                    }
                }
            };
            let v = opts[i];
            let new = nd.kids[i] == NONE;
            let last_move = s.stage == Stage::Moves && s.idx + 1 == s.friends.len();
            let c = match nd.kids[i] {
                NONE => {
                    trie.push(Node::new());
                    let c = (trie.len() - 1) as u32;
                    trie[x as usize].kids[i] = c;
                    c
                }
                c => c,
            };
            path.push((x, i));
            let r = s.raw_step(v, realize);
            if new && last_move && r != RawStep::Illegal {
                st.decls += 1;
            }
            x = c;
            match r {
                RawStep::More => continue,
                RawStep::Leaf => {
                    st.leaves += 1;
                    st.depth_sum += path.len() as u64;
                    if guide.is_some() {
                        // The turn's value: its last option's guide value.
                        let &(p, k) = path.last().unwrap();
                        let lv = trie[p as usize].vals.get(k).copied().unwrap_or(0.0);
                        for &(q, _) in &path {
                            let nq = &mut trie[q as usize];
                            nq.n += 1;
                            nq.best = nq.best.max(lv);
                        }
                        trie[x as usize].n += 1;
                        trie[x as usize].best = trie[x as usize].best.max(lv);
                    }
                    finish(&mut trie, &path, x);
                    stop = !on_leaf(s);
                    break;
                }
                RawStep::Illegal => {
                    st.illegal += 1;
                    let n = path.len();
                    finish(&mut trie, &path, x);
                    if cfg.mode == Mode::Walk {
                        // The ancestors from the leaf's parent up: replay the
                        // decisions to each prefix and check it exactly.
                        let decisions: Vec<u8> = path
                            .iter()
                            .map(|&(p, i)| trie[p as usize].opts.as_ref().unwrap()[i])
                            .collect();
                        for j in (1..n).rev() {
                            let mut q = root.clone();
                            for &d in &decisions[..j] {
                                q.raw_step(d, false);
                            }
                            if q.stage != Stage::Fates && q.stage != Stage::Moves {
                                break;
                            }
                            let te = Instant::now();
                            let ok = q.prefix_feasible();
                            st.exact += 1;
                            st.exact_secs += te.elapsed().as_secs_f64();
                            if ok {
                                break;
                            }
                            st.exact_dead += 1;
                            // path[j] = (node at depth j, option taken there)
                            let (node_j, _) = path[j];
                            finish(&mut trie, &path[..j], node_j);
                        }
                    }
                    break;
                }
            }
        }
    }
    st.exhausted = trie[0].done;
    st.nodes = trie.len() as u64;
    st.secs = t0.elapsed().as_secs_f64();
    st
}

pub fn bench(positions: &[StepState], cfg: &RwCfg) -> Vec<(usize, RwStats)> {
    let idx: Vec<usize> = (cfg.first..(cfg.first + cfg.count).min(positions.len())).collect();
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..cfg.threads.max(1) {
            sc.spawn(|| loop {
                let j = next.fetch_add(1, Relaxed);
                if j >= idx.len() {
                    return;
                }
                let i = idx[j];
                let root = StepState::begin(&positions[i].real_base(), cfg.seed ^ i as u64);
                if root.is_terminal() {
                    continue;
                }
                let st = run_position(&root, cfg, cfg.seed.wrapping_add(i as u64));
                out.lock().unwrap().push((i, st));
            });
        }
    });
    let mut v = out.into_inner().unwrap();
    v.sort_by_key(|x| x.0);
    v
}

/// `rw-value` (user 2026-10-30: how good are random turns?): per position,
/// walk-mode random turns (distinct by the position they lead to, as tier 1
/// counts them) up to `k`, each valued by the net for the root's mover, in
/// the order found; and the root position's own value. A random sample's
/// best-of-k against tier 2's first k turns (the saved trees) measures what
/// a no-net tier 2 would give tier 1.
pub fn value_turns(
    positions: &[StepState],
    idx: &[usize],
    k: usize,
    secs: f64,
    threads: usize,
    seed: u64,
    eval: &dyn crate::lattice::LatticeEval,
    guide_tau: Option<f32>,
    guide_c: f32,
    dump: Option<&Mutex<std::io::BufWriter<std::fs::File>>>,
    nnue8: Option<&crate::nnue8::Net8>,
    trunk_dump: Option<&Mutex<std::io::BufWriter<std::fs::File>>>,
    nnue8_head: Option<&crate::nnue8::TrunkHead>,
    prior_dump: Option<&Mutex<std::io::BufWriter<std::fs::File>>>,
) -> Vec<(usize, f32, Vec<f32>)> {
    let cfg = RwCfg {
        mode: Mode::Walk,
        secs,
        max_descents: u64::MAX,
        threads: 1,
        first: 0,
        count: 0,
        seed,
    };
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..threads.max(1) {
            sc.spawn(|| loop {
                let j = next.fetch_add(1, Relaxed);
                if j >= idx.len() {
                    return;
                }
                let i = idx[j];
                let root = StepState::begin(&positions[i].real_base(), seed ^ i as u64);
                if root.is_terminal() {
                    continue;
                }
                let mut seen = std::collections::HashSet::new();
                let mut turns: Vec<StepState> = Vec::new();
                // The teacher guide: the tier-2 net's node value of each
                // option's child (its own head on the child's lattice view).
                let trunk = match guide_tau {
                    Some(_) => eval.value1(&root).ok().and_then(|v| v.trunk),
                    None => None,
                };
                // --dump: each position's trunk image once (u32 position,
                // u32 length, f16s) beside the rows, which carry the position
                // (sc[15]) and their expansion within it (sc[14]; sc[13] = 1
                // marks rows with these ids)
                if let (Some(td), Some(t)) = (trunk_dump, trunk.as_ref()) {
                    let mut b = Vec::with_capacity(8 + 2 * t.len());
                    b.extend_from_slice(&(i as u32).to_le_bytes());
                    b.extend_from_slice(&(t.len() as u32).to_le_bytes());
                    for x in t.iter() {
                        b.extend_from_slice(&x.to_bits().to_le_bytes());
                    }
                    use std::io::Write;
                    let _ = td.lock().unwrap().write_all(&b);
                }
                let expansion = std::cell::Cell::new(0u32);
                let calls = std::sync::atomic::AtomicU64::new(0);
                // Each option's child valued as the search would: an inner
                // step state by the tier-2 head (its node value); the last
                // move realized first (RW_GUIDE_RAW: not), illegal = 0; a
                // complete turn by tier 1 (its next position, root mover's
                // side) or its terminal value.
                let raw = std::env::var("RW_GUIDE_RAW").is_ok();
                let flip = std::env::var("RW_GUIDE_FLIP").is_ok();
                // RW_GUIDE_PRIOR: the tier-2 net's prior logits over the next
                // variable's options (the lattice kids (cell, choice)) as PUCT's P
                let teacher_prior = |st: &StepState, opts: &[u8]| -> Vec<f32> {
                    let cell = match st.stage {
                        Stage::Fates => st.enemies.get(st.idx).copied(),
                        Stage::Moves => st.friends.get(st.idx).copied(),
                        Stage::Spawns => st.spawn_cells.get(st.idx).copied(),
                        _ => None,
                    };
                    let Some(cell) = cell else {
                        return vec![0.0; opts.len()];
                    };
                    let slots: Vec<(u8, u8)> = opts.iter().map(|&o| (cell, o)).collect();
                    let req = crate::lattice::ExpandReq { root: &root, node: st, slots: &slots, trunk: trunk.clone() };
                    calls.fetch_add(1, Relaxed);
                    match eval.expand(&[req]) {
                        Ok(mut e) => e.pop().map(|x| x.logits).unwrap_or_else(|| vec![0.0; opts.len()]),
                        Err(e) => {
                            eprintln!("rw-value prior: {e}");
                            vec![0.0; opts.len()]
                        }
                    }
                };
                let use_prior = std::env::var("RW_GUIDE_PRIOR").is_ok();
                // the node's prior logits computed by `value` (teacher, for the
                // dump or RW_GUIDE_PRIOR) or `value8` (an NNUE's energy
                // stacks), handed to `prior` for the same node right after
                let stash: std::cell::RefCell<Option<Vec<f32>>> = std::cell::RefCell::new(None);
                let value = |st: &StepState, opts: &[u8]| -> Vec<f32> {
                    let mut out = vec![0f32; opts.len()];
                    // the teacher's prior over these options (dumped; reused as
                    // PUCT's P under RW_GUIDE_PRIOR)
                    let logits = if prior_dump.is_some() || use_prior { Some(teacher_prior(st, opts)) } else { None };
                    if use_prior {
                        *stash.borrow_mut() = logits.clone();
                    }
                    let mut inner: Vec<(usize, StepState)> = Vec::new();
                    let mut done: Vec<(usize, StepState)> = Vec::new();
                    // --dump: (bucket, child state's features) per option;
                    // buckets 0 fates, 1 moves, 2 spawns, 3 a complete turn.
                    let mut rows: Vec<(u8, StepState)> = Vec::new();
                    for (j, &o) in opts.iter().enumerate() {
                        let mut c = st.clone();
                        let r = c.raw_step(o, !raw);
                        if dump.is_some() {
                            // A declaration's last move: the row is the
                            // unrealized declaration (tier 2 never realizes;
                            // the label is its realized value, 0 if illegal).
                            let last_move = st.stage == Stage::Moves && st.idx + 1 == st.friends.len();
                            if last_move {
                                let mut u = st.clone();
                                u.raw_step(o, false);
                                rows.push((1, u));
                            } else {
                                let b = match (r, c.stage) {
                                    (RawStep::Leaf, _) => 3,
                                    (_, Stage::Fates) => 0,
                                    (_, Stage::Moves) => 1,
                                    _ => 2,
                                };
                                rows.push((b, c.clone()));
                            }
                        }
                        match r {
                            RawStep::More => inner.push((j, c)),
                            RawStep::Illegal => out[j] = 0.0,
                            RawStep::Leaf if raw && c.stage == Stage::Moves => inner.push((j, c)),
                            RawStep::Leaf => done.push((j, c.raw_finish())),
                        }
                    }
                    let slots = [(0u8, 0u8)];
                    let reqs: Vec<crate::lattice::ExpandReq> = inner
                        .iter()
                        .map(|(_, c)| crate::lattice::ExpandReq { root: &root, node: c, slots: &slots, trunk: trunk.clone() })
                        .collect();
                    calls.fetch_add((reqs.len() + done.len()) as u64, Relaxed);
                    if !reqs.is_empty() {
                        match eval.expand(&reqs) {
                            Ok(e) => {
                                for ((j, _), x) in inner.iter().zip(e) {
                                    out[*j] = x.value;
                                }
                            }
                            Err(e) => eprintln!("rw-value guide: {e}"),
                        }
                    }
                    let live: Vec<&StepState> = done.iter().filter(|(_, c)| !c.is_terminal()).map(|(_, c)| c).collect();
                    let vals = if live.is_empty() { Vec::new() } else { eval.value(&live).unwrap_or_default() };
                    let mut vi = vals.into_iter();
                    for (j, c) in &done {
                        let v = if c.is_terminal() { c.terminal_value() } else { vi.next().unwrap_or(0.5) };
                        out[*j] = if c.flipped != root.flipped { 1.0 - v } else { v };
                    }
                    if flip {
                        for v in out.iter_mut() {
                            *v = 1.0 - *v;
                        }
                    }
                    if let Some(d) = dump {
                        let mut buf: Vec<u8> = Vec::with_capacity(rows.len() * DUMP_ROW);
                        for ((b, c), v) in rows.iter().zip(&out) {
                            let mut act = Vec::with_capacity(crate::steps::MAX_ACTIVE);
                            let mut sc = [0f32; crate::steps::N_SCALARS];
                            crate::lview::node_features(c, &mut act, &mut sc);
                            sc[13] = 1.0;
                            sc[14] = expansion.get() as f32;
                            sc[15] = i as f32;
                            act.truncate(crate::steps::MAX_ACTIVE);
                            buf.push(*b);
                            buf.push(act.len() as u8);
                            for k in 0..crate::steps::MAX_ACTIVE {
                                buf.extend_from_slice(&act.get(k).copied().unwrap_or(0).to_le_bytes());
                            }
                            for x in sc {
                                buf.extend_from_slice(&x.to_le_bytes());
                            }
                            buf.extend_from_slice(&v.to_le_bytes());
                        }
                        use std::io::Write;
                        let mut g = d.lock().unwrap();
                        let _ = g.write_all(&buf);
                        // the prior logits, row for row (in the rows' lock: same order)
                        if let (Some(pd), Some(l)) = (prior_dump, logits.as_ref()) {
                            let pb: Vec<u8> = l.iter().flat_map(|x| x.to_le_bytes()).collect();
                            let _ = pd.lock().unwrap().write_all(&pb);
                        }
                        // RW_EXP_DUMP=<path>: per expansion (in the rows' order) u16 n options, u8 stage,
                        // u8 cell, the parent's row (DUMP_ROW bytes, value 0), then its n option bytes
                        // (for a per-node policy/value head over slots)
                        if let Some(ed) = exp_dump() {
                            let stg = match st.stage {
                                crate::steps::Stage::Fates => 0u8,
                                crate::steps::Stage::Moves => 1,
                                _ => 2,
                            };
                            let cell = match st.stage {
                                crate::steps::Stage::Fates => st.enemies.get(st.idx).copied(),
                                crate::steps::Stage::Moves => st.friends.get(st.idx).copied(),
                                _ => st.spawn_cells.get(st.idx).copied(),
                            }
                            .unwrap_or(255);
                            let mut eb: Vec<u8> = Vec::with_capacity(4 + DUMP_ROW + opts.len());
                            eb.extend_from_slice(&(opts.len() as u16).to_le_bytes());
                            eb.push(stg);
                            eb.push(cell);
                            let mut act = Vec::with_capacity(crate::steps::MAX_ACTIVE);
                            let mut sc = [0f32; crate::steps::N_SCALARS];
                            crate::lview::node_features(st, &mut act, &mut sc);
                            sc[13] = 1.0;
                            sc[14] = expansion.get() as f32;
                            sc[15] = i as f32;
                            act.truncate(crate::steps::MAX_ACTIVE);
                            eb.push(0);
                            eb.push(act.len() as u8);
                            for k in 0..crate::steps::MAX_ACTIVE {
                                eb.extend_from_slice(&act.get(k).copied().unwrap_or(0).to_le_bytes());
                            }
                            for x in sc {
                                eb.extend_from_slice(&x.to_le_bytes());
                            }
                            eb.extend_from_slice(&0f32.to_le_bytes());
                            eb.extend_from_slice(opts);
                            let _ = ed.lock().unwrap().write_all(&eb);
                        }
                        drop(g);
                        expansion.set(expansion.get() + 1);
                    }
                    out
                };
                // The cheap tier 2 (user 2026-10-30): the quantized NNUE on
                // each option's child, incrementally from the node's own
                // accumulator; no legality checks (a declaration's last
                // move is valued unrealized, stack 1).
                let n8 = std::cell::RefCell::new(nnue8.map(|n| {
                    (crate::nnue8::Acc::zeros(n.l1), crate::nnue8::Acc::zeros(n.l1), n.scratch(), Vec::new(), Vec::new())
                }));
                let isa = crate::nnue8::detect();
                // a trunk-conditioned NNUE: the root's bias (every walk node
                // is in this turn)
                let n8_bias = match (nnue8_head, trunk.as_ref()) {
                    (Some(h), Some(t)) => Some(h.bias(t)),
                    _ => None,
                };
                let n8_secs = std::cell::Cell::new(0f64);
                let value8 = |st: &StepState, opts: &[u8]| -> Vec<f32> {
                    let net = nnue8.unwrap();
                    let te = Instant::now();
                    let mut g = n8.borrow_mut();
                    let (pa, ca, sc, add, sub) = g.as_mut().unwrap();
                    let pf = crate::nnue8::feats_of(st);
                    net.refresh(&pf, pa);
                    if let Some(b) = &n8_bias {
                        pa.add_i16(b);
                    }
                    let last_move = st.stage == Stage::Moves && st.idx + 1 == st.friends.len();
                    let energy = net.stacks.len() >= 8;
                    let mut en: Vec<f32> = Vec::new();
                    let out = opts
                        .iter()
                        .map(|&o| {
                            let mut c = st.clone();
                            let r = c.raw_step(o, false);
                            let b = match (r, c.stage) {
                                _ if last_move => 1,
                                (RawStep::Leaf, _) => 3,
                                (_, Stage::Fates) => 0,
                                (_, Stage::Moves) => 1,
                                _ => 2,
                            };
                            let cf = crate::nnue8::feats_of(&c);
                            crate::nnue8::diff(&pf, &cf, add, sub);
                            net.update(isa, pa, add, sub, ca);
                            if energy {
                                en.push(net.eval(isa, ca, 4 + b, sc));
                            }
                            1.0 / (1.0 + (-net.eval(isa, ca, b, sc)).exp())
                        })
                        .collect();
                    if energy {
                        *stash.borrow_mut() = Some(en);
                    }
                    calls.fetch_add(opts.len() as u64, Relaxed);
                    n8_secs.set(n8_secs.get() + te.elapsed().as_secs_f64());
                    out
                };
                let prior = |st: &StepState, opts: &[u8]| -> Vec<f32> {
                    stash.borrow_mut().take().unwrap_or_else(|| teacher_prior(st, opts))
                };
                let n8_energy = nnue8.is_some_and(|n| n.stacks.len() >= 8);
                let g = guide_tau.map(|tau| Guide {
                    value: if nnue8.is_some() { &value8 } else { &value },
                    tau,
                    c: guide_c,
                    prior: if (use_prior && nnue8.is_none()) || n8_energy { Some(&prior) } else { None },
                });
                let t0 = Instant::now();
                let st = run_position_with(
                    &root,
                    &cfg,
                    seed.wrapping_add(i as u64),
                    &mut |leaf| {
                        let nx = leaf.raw_finish();
                        if seen.insert(crate::pickbench::state_key(&nx)) {
                            turns.push(nx);
                        }
                        turns.len() < k
                    },
                    g.as_ref(),
                );
                eprintln!(
                    "  position {i}: {} turns in {} descents ({} illegal declarations, {} exact prefix checks, {} dead), {} guide rows, {:.1}s",
                    turns.len(),
                    st.descents,
                    st.illegal,
                    st.exact,
                    st.exact_dead,
                    calls.load(Relaxed),
                    t0.elapsed().as_secs_f64()
                );
                if nnue8.is_some() {
                    eprintln!(
                        "  position {i}: NNUE guide {:.0} rows/s ({:.2}s of {:.2}s)",
                        calls.load(Relaxed) as f64 / n8_secs.get().max(1e-9),
                        n8_secs.get(),
                        t0.elapsed().as_secs_f64()
                    );
                }
                // Values for the root's mover, oriented as the lattice does a
                // sink's (`for_root`): flipped relative to the root, 1 - v.
                let orient = |t: &StepState, v: f32| {
                    if t.flipped != root.flipped {
                        1.0 - v
                    } else {
                        v
                    }
                };
                let same = turns.iter().filter(|t| t.flipped == root.flipped).count();
                let mut vals = vec![0f32; turns.len()];
                let live: Vec<usize> = (0..turns.len())
                    .filter(|&t| !turns[t].is_terminal())
                    .collect();
                for t in 0..turns.len() {
                    if turns[t].is_terminal() {
                        vals[t] = orient(&turns[t], turns[t].terminal_value());
                    }
                }
                for ch in live.chunks(256) {
                    let refs: Vec<&StepState> = ch.iter().map(|&t| &turns[t]).collect();
                    match eval.both(&[], &refs) {
                        Ok((_, vs)) => {
                            for (&t, v) in ch.iter().zip(vs) {
                                vals[t] = orient(&turns[t], v.v);
                            }
                        }
                        Err(e) => {
                            eprintln!("rw-value: eval failed at position {i}: {e}");
                            return;
                        }
                    }
                }
                if same > 0 {
                    eprintln!(
                        "  position {i}: {same} of {} turns in the root's frame",
                        turns.len()
                    );
                }
                let rv = eval
                    .both(&[], &[&root])
                    .map(|x| x.1[0].v)
                    .unwrap_or(f32::NAN);
                eprintln!("  position {i}: {} turns", vals.len());
                out.lock().unwrap().push((i, rv, vals));
            });
        }
    });
    // the expansion records' writer is a static (never dropped): flush its tail
    if let Some(w) = exp_dump() {
        use std::io::Write;
        let _ = w.lock().unwrap().flush();
    }
    let mut v = out.into_inner().unwrap();
    v.sort_by_key(|x| x.0);
    v
}
