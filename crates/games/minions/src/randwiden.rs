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
                let calls = std::sync::atomic::AtomicU64::new(0);
                let value = |st: &StepState, opts: &[u8]| -> Vec<f32> {
                    let kids: Vec<StepState> = opts
                        .iter()
                        .map(|&o| {
                            let mut c = st.clone();
                            c.raw_step(o, false);
                            c
                        })
                        .collect();
                    let slots = [(0u8, 0u8)];
                    let reqs: Vec<crate::lattice::ExpandReq> = kids
                        .iter()
                        .map(|c| crate::lattice::ExpandReq { root: &root, node: c, slots: &slots, trunk: trunk.clone() })
                        .collect();
                    calls.fetch_add(reqs.len() as u64, Relaxed);
                    match eval.expand(&reqs) {
                        Ok(out) => {
                            let flip = std::env::var("RW_GUIDE_FLIP").is_ok();
                            out.iter().map(|e| if flip { 1.0 - e.value } else { e.value }).collect()
                        }
                        Err(e) => {
                            eprintln!("rw-value guide: {e}");
                            vec![0.5; opts.len()]
                        }
                    }
                };
                let g = guide_tau.map(|tau| Guide { value: &value, tau });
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
    let mut v = out.into_inner().unwrap();
    v.sort_by_key(|x| x.0);
    v
}
