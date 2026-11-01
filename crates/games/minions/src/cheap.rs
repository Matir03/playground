//! The cheap two-tier player (2026-10-30, the user's design): tier 2 is a
//! walk over the turn's variables in the step tree's fixed order (enemies'
//! fates, friends' moves), guided by a tiny quantized NNUE ([`crate::nnue8`])
//! called on each child -- no lattice, no legality checks while walking --
//! and tier 1 a PUCT search over complete turns that takes new turns at
//! their NNUE value (no GPU call) and asks the GPU tier-1 net only when it
//! first descends into a turn.
//!
//! Legality is checked when tier 1 adopts a declaration (its widening visit):
//! the declaration is realized; an illegal one is marked dead and its walk
//! ancestors are checked exactly from the bottom up, each infeasible one
//! killed (its whole subtree), until a feasible or already-valid one; a legal
//! one marks all its ancestors valid. Spawns need the realized board, so they
//! are chosen after realization, the NNUE's best child at each spawn step.
//!
//! Walk nodes keep their NNUE accumulator (children are one incremental
//! update away); a walk never yields the same declaration twice (done
//! subtrees are skipped).

use crate::nnue8::{diff, feats_of, Acc, Isa, Net8, Scratch};
use crate::steps::{RawStep, Stage, StepState};
use std::sync::Arc;

const NONE: u32 = u32::MAX;
/// A declaration (a last-move option, no walk node of its own) already
/// yielded or found illegal.
const LEAF_DONE: u32 = u32::MAX - 1;

#[derive(Clone)]
pub struct CheapCfg {
    pub net: Arc<Net8>,
    /// Walk PUCT constant and prior temperature (softmax of child values).
    pub c2: f32,
    pub tau2: f32,
    /// Tier-1 PUCT constant, prior temperature, progressive widening.
    pub c1: f32,
    pub tau1: f32,
    pub pw_c: f32,
    pub pw_alpha: f32,
    /// Walk descents per widening before giving up (illegal / exhausted).
    pub max_tries: u32,
    /// Value every new turn by the GPU's tier-1 net at its widening (one
    /// batched call per node's new turns; the NNUE only proposes), as the
    /// production search does; the widening ends the visit.
    pub gpu_widen: bool,
    /// Equal-time tier 2 (`cheap=<tau1>/<ratio>@`): the widening constant
    /// adapts during the search so that walk time ~= ratio x GPU wait time
    /// (pw_c is only its starting value; the (n+1)^alpha shape stays).
    pub t2_ratio: Option<f32>,
    /// Pool mode (`k=`): each widening runs this many walk descents into the
    /// node's pool of unadopted turns, and tier 1 adopts the pool's best (by
    /// NNUE value): heavy tier-2 exploration, narrow tier 1. With `t2_ratio`
    /// this is the starting value and adapts (pw_c then stays fixed).
    pub pool_k: u32,
    /// `fpu=`: a turn the GPU has not valued enters tier-1 selection at the
    /// parent's value minus this (its NNUE value only sets its prior);
    /// None: at its NNUE value.
    pub fpu: Option<f32>,
    /// The trunk head (n8head.bin beside the net): each tier-1 node's walk
    /// starts from an accumulator biased by its trunk image's projection.
    pub head: Option<Arc<crate::nnue8::TrunkHead>>,
    /// Tier-1 values back into the walks (`fb=`): 1 a turn's first GPU
    /// value replaces its NNUE value in its parent's walk; 2 also every
    /// later backup (the turn's current value).
    pub fb: u8,
    /// `ws=1`: spawns are walk variables too (deferred legality's assumed
    /// post-attack board): a declaration is an inner node, its spawn steps
    /// are chosen by the walk's PUCT, leaves are complete turns. Off: one
    /// greedy spawn completion per declaration.
    pub ws: bool,
    /// Exact necromancer-kill check at a turn's first tier-1 visit (`nk=`,
    /// default on).
    pub necro: bool,
    /// The user's spec (2026-10-31): a walk declaration is not realized;
    /// its post-attack board is assumed (StepState::raw_step_assumed) and
    /// the exact check runs at the turn's first tier-1 visit (illegal: the
    /// turn is dropped, its walk ancestors checked bottom-up). false: the
    /// old realize-at-widening.
    pub defer: bool,
    /// Cheap checks kept in the walk (raw_step_assumed's `lite`).
    pub lite: u8,
}

impl CheapCfg {
    pub fn new(net: Arc<Net8>) -> Self {
        CheapCfg {
            net,
            c2: 1.0,
            tau2: 0.03,
            c1: 1.5,
            tau1: 0.05,
            pw_c: 16.0,
            pw_alpha: 0.5,
            max_tries: 32,
            gpu_widen: false,
            t2_ratio: None,
            pool_k: 0,
            fpu: None,
            head: None,
            fb: 0,
            ws: false,
            necro: true,
            defer: true,
            lite: 1,
        }
    }
}

/// Which layer stack values a child state (n8train.py buckets).
fn bucket(parent: &StepState, r: RawStep, child: &StepState) -> usize {
    let last_move = parent.stage == Stage::Moves && parent.idx + 1 == parent.friends.len();
    match (r, child.stage) {
        _ if last_move => 1,
        (RawStep::Leaf, _) => 3,
        (_, Stage::Fates) => 0,
        (_, Stage::Moves) => 1,
        _ => 2,
    }
}

struct WNode {
    state: StepState,
    feats: Vec<u16>,
    opts: Vec<u8>,
    /// Each option's child value (the walk root's mover).
    vals: Vec<f32>,
    /// The options' energies (prior logits) when the net has energy stacks.
    pri: Vec<f32>,
    kids: Vec<u32>,
    n: u32,
    best: f32,
    n_done: u32,
    done: bool,
    /// Known completable (a legal declaration below it was realized).
    valid: bool,
    /// The last move: its options are declarations (leaves of the walk).
    last_move: bool,
}

/// Per tier-1 node: the walk over its turn's variables.
pub struct Walk {
    nodes: Vec<WNode>,
    /// [`CheapCfg::ws`] and the lite level for declarations' children.
    ws: bool,
    lite_level: u8,
    /// The trunk head's accumulator bias for this turn start.
    bias: Option<Vec<i16>>,
    /// The root's accumulator. Nodes keep none (2 KB each, over half a
    /// node): a descent carries a running one, updated from the stored
    /// feature lists.
    root_acc: Acc,
    pub exhausted: bool,
    pub illegal: u32,
    pub exact: u32,
    /// Cheap (lite) prefix checks.
    pub lite: u32,
}

fn st_bytes(s: &StepState) -> usize {
    let (v, o) = s.heap_bytes();
    std::mem::size_of::<StepState>() + v + o
}

impl Walk {
    /// Approximate heap use (memory diagnostics).
    pub fn bytes(&self) -> usize {
        self.nodes
            .iter()
            .map(|n| {
                std::mem::size_of::<WNode>()
                    + st_bytes(&n.state)
                    + n.feats.capacity() * 2
                    + n.opts.capacity()
                    + (n.vals.capacity() + n.pri.capacity() + n.kids.capacity()) * 4
            })
            .sum()
    }
}

/// Thread scratch for NNUE calls.
pub struct Ctx {
    pub isa: Isa,
    pub sc: Scratch,
    pub tmp: Acc,
    pub add: Vec<u16>,
    pub sub: Vec<u16>,
    pub evals: u64,
    /// Child valuation time split (ns): state step, features, NNUE.
    pub ns: [u64; 3],
}

impl Ctx {
    pub fn new(net: &Net8) -> Ctx {
        Ctx {
            isa: crate::nnue8::detect(),
            sc: net.scratch(),
            tmp: Acc::zeros(net.l1),
            add: Vec::new(),
            sub: Vec::new(),
            evals: 0,
            ns: [0; 3],
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Each option's child value from a node's accumulator.
fn child_values(
    net: &Net8,
    cx: &mut Ctx,
    st: &StepState,
    feats: &[u16],
    acc: &Acc,
    opts: &[u8],
) -> Vec<f32> {
    child_values_e(net, cx, st, feats, acc, opts, None)
}

/// [`child_values`], and each child's energy (the net's energy stacks,
/// 4 + bucket: a prior logit) into `energy` when given.
fn child_values_e(
    net: &Net8,
    cx: &mut Ctx,
    st: &StepState,
    feats: &[u16],
    acc: &Acc,
    opts: &[u8],
    mut energy: Option<&mut Vec<f32>>,
) -> Vec<f32> {
    opts.iter()
        .map(|&o| {
            let t0 = crate::clock::Tick::now();
            let mut c = st.clone();
            let r = c.raw_step(o, false);
            let b = bucket(st, r, &c);
            let t1 = crate::clock::Tick::now();
            let cf = feats_of(&c);
            diff(feats, &cf, &mut cx.add, &mut cx.sub);
            let t2 = crate::clock::Tick::now();
            net.update(cx.isa, acc, &cx.add, &cx.sub, &mut cx.tmp);
            cx.evals += 1;
            let v = sigmoid(net.eval(cx.isa, &cx.tmp, b, &mut cx.sc));
            if let Some(e) = energy.as_deref_mut() {
                e.push(net.eval(cx.isa, &cx.tmp, 4 + b, &mut cx.sc));
            }
            cx.ns[0] += t0.ns() - t1.ns();
            cx.ns[1] += t1.ns() - t2.ns();
            cx.ns[2] += t2.ns();
            v
        })
        .collect()
}

impl Walk {
    pub fn new(
        net: &Net8,
        cx: &mut Ctx,
        root: &StepState,
        bias: Option<Vec<i16>>,
        cfg: &CheapCfg,
    ) -> Walk {
        let mut w = Walk {
            nodes: Vec::new(),
            ws: cfg.ws && cfg.defer,
            lite_level: cfg.lite,
            bias,
            root_acc: Acc::zeros(net.l1),
            exhausted: false,
            illegal: 0,
            exact: 0,
            lite: 0,
        };
        let feats = feats_of(root);
        let mut acc = Acc::zeros(net.l1);
        net.refresh(&feats, &mut acc);
        if let Some(b) = &w.bias {
            acc.add_i16(b);
        }
        w.push(net, cx, root.clone(), feats, &acc);
        w.root_acc = acc;
        w
    }

    fn push(
        &mut self,
        net: &Net8,
        cx: &mut Ctx,
        state: StepState,
        feats: Vec<u16>,
        acc: &Acc,
    ) -> u32 {
        let opts = if matches!(state.stage, Stage::Fates | Stage::Moves)
            || (self.ws && state.stage == Stage::Spawns)
        {
            state.raw_options()
        } else {
            Vec::new()
        };
        let mut pri = Vec::new();
        let energy = net.stacks.len() >= 8;
        let vals = child_values_e(
            net,
            cx,
            &state,
            &feats,
            acc,
            &opts,
            energy.then_some(&mut pri),
        );
        let last_move = state.stage == Stage::Moves && state.idx + 1 == state.friends.len();
        let done = opts.is_empty();
        self.nodes.push(WNode {
            kids: vec![NONE; opts.len()],
            state,
            feats,
            opts,
            vals,
            pri,
            n: 0,
            best: -1.0,
            n_done: 0,
            done,
            valid: false,
            last_move,
        });
        (self.nodes.len() - 1) as u32
    }

    /// Mark `x` done and propagate up `path` ((node, option) pairs to it).
    fn finish(&mut self, path: &[(u32, usize)], x: u32) {
        self.nodes[x as usize].done = true;
        for &(p, _) in path.iter().rev() {
            let nd = &mut self.nodes[p as usize];
            nd.n_done += 1;
            if nd.n_done < nd.opts.len() as u32 {
                return;
            }
            nd.done = true;
        }
    }

    /// One descent to a declaration: the path ((walk node, option) pairs,
    /// the last one choosing the declaration's last move) and its value.
    #[allow(clippy::type_complexity)]
    fn descend(
        &mut self,
        net: &Net8,
        cx: &mut Ctx,
        cfg: &CheapCfg,
    ) -> Option<(Vec<(u32, usize)>, Option<(StepState, RawStep)>)> {
        if self.nodes[0].done {
            self.exhausted = true;
            return None;
        }
        let mut path = Vec::new();
        let mut x = 0u32;
        // the running accumulator (node x's) and a scratch one
        let (mut run, mut nxt) = (self.root_acc.clone(), Acc::zeros(net.l1));
        loop {
            let nd = &self.nodes[x as usize];
            let live: Vec<usize> = (0..nd.opts.len())
                .filter(|&i| {
                    nd.kids[i] == NONE
                        || (nd.kids[i] != LEAF_DONE && !self.nodes[nd.kids[i] as usize].done)
                })
                .collect();
            if live.is_empty() {
                // can happen when a leaf option was finished via its own node
                let p = path.clone();
                self.finish(&p, x);
                return None;
            }
            let v = &nd.vals;
            // P: softmax of the energies, or of the values / tau2
            let (pl, t2): (&[f32], f32) = if nd.pri.len() == v.len() {
                (&nd.pri, 1.0)
            } else {
                (v, cfg.tau2)
            };
            let m = pl.iter().copied().fold(f32::MIN, f32::max);
            let z: f32 = pl.iter().map(|&a| ((a - m) / t2).exp()).sum();
            let sq = (nd.n as f32 + 1.0).sqrt();
            let score = |a: usize| {
                let (n, q) = match nd.kids[a] {
                    NONE => (0, v[a]),
                    c if self.nodes[c as usize].n == 0 => (0, v[a]),
                    c => (
                        self.nodes[c as usize].n,
                        self.nodes[c as usize].best.max(0.0),
                    ),
                };
                q + cfg.c2 * ((pl[a] - m) / t2).exp() / z * sq / (1.0 + n as f32)
            };
            let i = *live
                .iter()
                .max_by(|&&a, &&b| score(a).total_cmp(&score(b)))
                .unwrap();
            path.push((x, i));
            if nd.last_move && !self.ws {
                return Some((path, None));
            }
            x = match nd.kids[i] {
                NONE => {
                    let mut c = nd.state.clone();
                    let o = nd.opts[i];
                    let r = if nd.last_move {
                        // ws: the declaration's assumed post-attack board
                        c.raw_step_assumed(o, self.lite_level)
                    } else {
                        c.raw_step(o, nd.state.stage == Stage::Spawns)
                    };
                    if r != RawStep::More {
                        // a complete turn, or an illegal declaration (lite)
                        return Some((path, Some((c, r))));
                    }
                    let cf = feats_of(&c);
                    diff(&nd.feats, &cf, &mut cx.add, &mut cx.sub);
                    net.update(cx.isa, &run, &cx.add, &cx.sub, &mut nxt);
                    let k = self.push(net, cx, c, cf, &nxt);
                    self.nodes[x as usize].kids[i] = k;
                    k
                }
                k => {
                    diff(
                        &nd.feats,
                        &self.nodes[k as usize].feats,
                        &mut cx.add,
                        &mut cx.sub,
                    );
                    net.update(cx.isa, &run, &cx.add, &cx.sub, &mut nxt);
                    k
                }
            };
            std::mem::swap(&mut run, &mut nxt);
            if self.nodes[x as usize].done {
                // an empty node (no options): a dead end
                let p = path.clone();
                self.finish(&p, x);
                return None;
            }
        }
    }

    /// Back up a declaration's value along its path; the declaration (the
    /// last option) is done either way.
    fn close(&mut self, path: &[(u32, usize)], value: Option<f32>) {
        // a finished leaf's option value is its turn's value (-1: illegal);
        // done leaves are never selected, so `vals` is free to hold it
        let &(p0, i0) = path.last().unwrap();
        self.nodes[p0 as usize].vals[i0] = value.unwrap_or(-1.0);
        if let Some(v) = value {
            for &(q, _) in path {
                let nd = &mut self.nodes[q as usize];
                nd.n += 1;
                nd.best = nd.best.max(v);
            }
        }
        // the declaration leaf has no node of its own: count it done at its parent
        let &(p, i) = path.last().unwrap();
        let nd = &mut self.nodes[p as usize];
        nd.kids[i] = LEAF_DONE;
        nd.n_done += 1;
        if nd.n_done >= nd.opts.len() as u32 {
            let pp = path[..path.len() - 1].to_vec();
            self.finish(&pp, p);
        }
    }

    /// Tier-1 feedback (`fb=`): the turn at the end of `path` is now worth
    /// `v` (the GPU's value, walk root mover's side) instead of its NNUE
    /// value; the max backups along the path are recomputed.
    pub fn feedback(&mut self, path: &[(u32, usize)], v: f32) {
        let Some(&(p, i)) = path.last() else {
            return;
        };
        self.nodes[p as usize].vals[i] = v;
        for &(q, _) in path.iter().rev() {
            let nd = &self.nodes[q as usize];
            let b = nd
                .kids
                .iter()
                .enumerate()
                .map(|(j, &k)| match k {
                    NONE => -1.0,
                    LEAF_DONE => nd.vals[j],
                    k => self.nodes[k as usize].best,
                })
                .fold(-1.0f32, f32::max);
            self.nodes[q as usize].best = b;
        }
    }

    /// A deferred check's outcome for the declaration at the end of `path`:
    /// legal marks its ancestors valid; illegal checks them bottom-up
    /// (exact) and kills each infeasible one, until a feasible / valid one.
    pub fn resolve(&mut self, path: &[(u32, usize)], legal: bool) {
        // ws: the path runs on through the spawn steps; the check is about
        // its declaration (the prefix through the last-move node)
        let path = match path
            .iter()
            .position(|&(q, _)| self.nodes[q as usize].last_move)
        {
            Some(d) => {
                let (p, i) = path[d];
                let k = self.nodes[p as usize].kids[i];
                if !legal && k != NONE && k != LEAF_DONE && !self.nodes[k as usize].done {
                    // every spawn completion of an illegal declaration
                    self.finish(&path[..=d], k);
                }
                &path[..=d]
            }
            None => path,
        };
        if legal {
            for &(q, _) in path {
                self.nodes[q as usize].valid = true;
            }
            return;
        }
        self.illegal += 1;
        for j in (1..path.len()).rev() {
            let (q, _) = path[j];
            if self.nodes[q as usize].valid || self.nodes[q as usize].done {
                break;
            }
            self.exact += 1;
            if self.nodes[q as usize].state.prefix_feasible() {
                self.nodes[q as usize].valid = true;
                break;
            }
            let pp = path[..j].to_vec();
            self.finish(&pp, q);
        }
    }

    /// The next legal complete turn (its next position and the NNUE's value
    /// of it for the walk root's mover), or None when the walk is exhausted
    /// or `cfg.max_tries` descents found nothing legal.
    pub fn next_turn(
        &mut self,
        net: &Net8,
        cx: &mut Ctx,
        cfg: &CheapCfg,
    ) -> Option<(StepState, f32, Vec<(u32, usize)>)> {
        // Nothing to declare (no fates, no moves: the turn starts at its
        // spawns, or is empty): one turn, its spawns by the NNUE.
        if self.nodes[0].opts.is_empty() {
            if self.exhausted {
                return None;
            }
            self.exhausted = true;
            let mut s = self.nodes[0].state.clone();
            let mut v = 0.5;
            if s.stage == Stage::Spawns {
                let mut feats = feats_of(&s);
                let mut acc = Acc::zeros(net.l1);
                net.refresh(&feats, &mut acc);
                if let Some(b) = &self.bias {
                    acc.add_i16(b);
                }
                loop {
                    let opts = s.raw_options();
                    if opts.is_empty() {
                        break;
                    }
                    let vals = child_values(net, cx, &s, &feats, &acc, &opts);
                    let (k, &bv) = vals
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap();
                    v = bv;
                    if s.raw_step(opts[k], true) == RawStep::Leaf {
                        break;
                    }
                    let nf = feats_of(&s);
                    diff(&feats, &nf, &mut cx.add, &mut cx.sub);
                    let a2 = acc.clone();
                    net.update(cx.isa, &a2, &cx.add, &cx.sub, &mut acc);
                    feats = nf;
                }
            }
            return Some((s.raw_finish(), v, Vec::new()));
        }
        for _ in 0..cfg.max_tries {
            let (path, leaf) = self.descend(net, cx, cfg)?;
            let &(p, i) = path.last().unwrap();
            let (mut s, r) = match leaf {
                Some(x) => x,
                None => {
                    let mut s = self.nodes[p as usize].state.clone();
                    let o = self.nodes[p as usize].opts[i];
                    let r = if cfg.defer {
                        s.raw_step_assumed(o, cfg.lite)
                    } else {
                        s.raw_step(o, true)
                    };
                    (s, r)
                }
            };
            if r == RawStep::Illegal && cfg.defer {
                // a cheap check failed (or a real realization of a
                // necromancer kill / opening turn): no exact checks here
                self.illegal += 1;
                self.close(&path, None);
                // ancestors bottom-up by the same cheap test (a necessary
                // condition for prefixes too): kill each failing subtree
                for j in (1..path.len()).rev() {
                    let (q, _) = path[j];
                    if self.nodes[q as usize].valid || self.nodes[q as usize].done {
                        break;
                    }
                    self.lite += 1;
                    if cfg.lite == 0 || self.nodes[q as usize].state.lite_feasible(cfg.lite >= 2) {
                        break;
                    }
                    let pp = path[..j].to_vec();
                    self.finish(&pp, q);
                }
                continue;
            }
            if r == RawStep::Illegal {
                self.illegal += 1;
                self.close(&path, None);
                // ancestors bottom-up: exact checks until a feasible / valid one
                for j in (1..path.len()).rev() {
                    let (q, _) = path[j];
                    if self.nodes[q as usize].valid || self.nodes[q as usize].done {
                        break;
                    }
                    self.exact += 1;
                    if self.nodes[q as usize].state.prefix_feasible() {
                        self.nodes[q as usize].valid = true;
                        break;
                    }
                    let pp = path[..j].to_vec();
                    self.finish(&pp, q);
                }
                continue;
            }
            if !cfg.defer {
                for &(q, _) in &path {
                    self.nodes[q as usize].valid = true;
                }
            }
            // spawns: the NNUE's best child at each step
            let mut v = self.nodes[p as usize].vals[i];
            if r == RawStep::More {
                let mut feats = feats_of(&s);
                let mut acc = Acc::zeros(net.l1);
                net.refresh(&feats, &mut acc);
                if let Some(b) = &self.bias {
                    acc.add_i16(b);
                }
                loop {
                    let opts = s.raw_options();
                    if opts.is_empty() {
                        break;
                    }
                    let vals = child_values(net, cx, &s, &feats, &acc, &opts);
                    let (k, &bv) = vals
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap();
                    v = bv;
                    let r2 = s.raw_step(opts[k], true);
                    if r2 == RawStep::Leaf {
                        break;
                    }
                    let nf = feats_of(&s);
                    diff(&feats, &nf, &mut cx.add, &mut cx.sub);
                    let a2 = acc.clone();
                    net.update(cx.isa, &a2, &cx.add, &cx.sub, &mut acc);
                    feats = nf;
                }
            }
            self.close(&path, Some(v));
            let check = if cfg.defer { path } else { Vec::new() };
            return Some((s.raw_finish(), v, check));
        }
        None
    }
}

struct T1Node {
    state: StepState,
    /// Value for this node's mover: the NNUE's estimate until the GPU's
    /// tier-1 value arrives (first descent), then the max backup.
    q: f32,
    own: Option<f32>,
    /// The NNUE value of the turn that led here (the parent's mover).
    v_in: f32,
    n: u32,
    children: Vec<u32>,
    walk: Option<Walk>,
    /// Its trunk image (from its GPU call; kept only with a trunk head).
    trunk: Option<crate::lattice::Trunk>,
    /// Pool mode: generated turns not yet adopted (turn, NNUE value).
    pool: Vec<(StepState, f32, Vec<(u32, usize)>)>,
    /// Its declaration's walk path in the parent's walk, while its exact
    /// check is pending (deferred legality); empty once checked / none.
    check: Vec<(u32, usize)>,
    /// Its declaration's walk path in the parent's walk (kept, for `fb`).
    wpath: Vec<(u32, usize)>,
    terminal: Option<f32>,
}

/// One turn's search: `n1` tier-1 visits from `start`; returns the chosen
/// child's next position and stats.
pub fn search(
    start: &StepState,
    cfg: &CheapCfg,
    eval: &dyn crate::lattice::LatticeEval,
    n1: u32,
    inflight: usize,
) -> anyhow::Result<(StepState, serde_json::Value)> {
    let net = cfg.net.as_ref();
    let mut cx = Ctx::new(net);
    let t0 = std::time::Instant::now();
    let mut nodes = vec![T1Node {
        state: start.clone(),
        q: 0.5,
        own: None,
        v_in: 0.5,
        n: 0,
        children: Vec::new(),
        walk: None,
        trunk: None,
        pool: Vec::new(),
        check: Vec::new(),
        wpath: Vec::new(),
        terminal: None,
    }];
    let (mut t_walk, mut t_gpu) = (0f64, 0f64);
    let mut pw_c = cfg.pw_c;
    let mut pool_k = cfg.pool_k as f32;
    let mut pooled = 0u64;
    let (mut t_check, mut t1_illegal) = (0f64, 0u64);
    let (mut t_necro, mut necro_wins) = (0f64, 0u64);
    let tg = std::time::Instant::now();
    // tier-1 values, and trunk images when there is a trunk head
    let gpu_vals =
        |states: &[&StepState]| -> anyhow::Result<Vec<(f32, Option<crate::lattice::Trunk>)>> {
            if cfg.head.is_some() {
                Ok(eval
                    .both(&[], states)?
                    .1
                    .into_iter()
                    .map(|o| (o.v, o.trunk))
                    .collect())
            } else {
                Ok(eval.value(states)?.into_iter().map(|v| (v, None)).collect())
            }
        };
    let (own, tr0) = gpu_vals(&[start])?.pop().unwrap();
    nodes[0].trunk = tr0;
    t_gpu += tg.elapsed().as_secs_f64();
    nodes[0].own = Some(own);
    nodes[0].q = own;
    let (mut gpu_calls, mut widens, mut gpu_batches) = (1u64, 0u64, 0u64);
    // Visits in flight (production's batching): each descent adds a virtual
    // visit along its path (so the next ones spread), stops at a turn the GPU
    // has not valued yet (one GPU row) or at a terminal / childless node;
    // the batch's rows go out in one call, then the paths are backed up.
    let inflight = inflight.max(1);
    let mut done = 0u32;
    let backup = |nodes: &mut Vec<T1Node>, path: &[u32]| {
        for &y in path.iter().rev() {
            let nd = &nodes[y as usize];
            // Max backup over the turns the GPU has valued (or terminal ones):
            // NNUE-only turns steer selection but never inflate the max.
            let q = if nd.terminal.is_some() {
                nd.q
            } else {
                nd.children
                    .iter()
                    .filter(|&&c| nodes[c as usize].own.is_some())
                    .map(|&c| 1.0 - nodes[c as usize].q)
                    .fold(f32::MIN, f32::max)
            };
            let q = if q == f32::MIN {
                nd.own.unwrap_or(nd.q)
            } else {
                q
            };
            nodes[y as usize].q = q;
        }
        if cfg.fb >= 2 {
            // each path turn's current value into its parent's walk
            for k in 1..path.len() {
                let (par, y) = (path[k - 1], path[k]);
                if nodes[y as usize].own.is_none() || nodes[y as usize].wpath.is_empty() {
                    continue;
                }
                let v = 1.0 - nodes[y as usize].q;
                let wp = std::mem::take(&mut nodes[y as usize].wpath);
                if let Some(w) = nodes[par as usize].walk.as_mut() {
                    w.feedback(&wp, v);
                }
                nodes[y as usize].wpath = wp;
            }
        }
    };
    while done < n1 {
        let mut rows: Vec<(Vec<u32>, u32)> = Vec::new();
        let mut pending = std::collections::HashSet::new();
        let want = (n1 - done).min(inflight as u32);
        let mut tries = 0;
        while (rows.len() as u32) < want && tries < 2 * want {
            tries += 1;
            let mut path = vec![0u32];
            let mut x = 0u32;
            nodes[0].n += 1;
            let mut gpu = false;
            let mut fresh: Vec<u32> = Vec::new();
            let mut widened = false;
            loop {
                let nd = &nodes[x as usize];
                if nd.terminal.is_some() {
                    break;
                }
                if nd.own.is_none() {
                    gpu = true;
                    break;
                }
                // Widenings are free (NNUE-valued turns, no GPU): fill the node up
                // to its progressive-widening limit, then select; a visit is one
                // GPU call (the first descent into a turn).
                let k = (pw_c * ((nd.n + 1) as f32).powf(cfg.pw_alpha)).ceil() as usize;
                while nodes[x as usize].children.len() < k
                    && (nodes[x as usize]
                        .walk
                        .as_ref()
                        .map_or(true, |w| !w.exhausted)
                        || !nodes[x as usize].pool.is_empty())
                {
                    if nodes[x as usize].walk.is_none() {
                        // the trunk image is needed once (the walk's bias)
                        let bias = match (&cfg.head, nodes[x as usize].trunk.take()) {
                            (Some(h), Some(t)) => Some(h.bias(&t)),
                            _ => None,
                        };
                        let w = Walk::new(net, &mut cx, &nodes[x as usize].state, bias, cfg);
                        nodes[x as usize].walk = Some(w);
                    }
                    let tw = std::time::Instant::now();
                    let nd = &mut nodes[x as usize];
                    let got = if cfg.pool_k == 0 {
                        nd.walk.as_mut().unwrap().next_turn(net, &mut cx, cfg)
                    } else {
                        let w = nd.walk.as_mut().unwrap();
                        for _ in 0..pool_k.round().max(1.0) as u32 {
                            match w.next_turn(net, &mut cx, cfg) {
                                Some(t) => {
                                    nd.pool.push(t);
                                    pooled += 1;
                                }
                                None => break,
                            }
                        }
                        let best = nd
                            .pool
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
                            .map(|(i, _)| i);
                        best.map(|i| nd.pool.swap_remove(i))
                    };
                    t_walk += tw.elapsed().as_secs_f64();
                    match got {
                        Some((s, v, chk)) => {
                            widens += 1;
                            let term = s.is_terminal().then(|| s.terminal_value());
                            let c = nodes.len() as u32;
                            nodes.push(T1Node {
                                q: term.unwrap_or(1.0 - v),
                                own: term,
                                v_in: v,
                                n: 0,
                                children: Vec::new(),
                                walk: None,
                                trunk: None,
                                pool: Vec::new(),
                                wpath: if cfg.fb > 0 { chk.clone() } else { Vec::new() },
                                check: if term.is_some() { Vec::new() } else { chk },
                                terminal: term,
                                state: s,
                            });
                            nodes[x as usize].children.push(c);
                            fresh.push(c);
                        }
                        // exhausted (the walk says so), or max_tries illegal
                        // declarations in a row: no more widening this visit
                        None => break,
                    }
                }
                if cfg.gpu_widen && !fresh.is_empty() {
                    // (deferred legality: the GPU values only legal turns)
                    for &c in &fresh {
                        let chk = std::mem::take(&mut nodes[c as usize].check);
                        if chk.is_empty() {
                            continue;
                        }
                        let legal = nodes[c as usize]
                            .state
                            .turn_realizes_from(&nodes[x as usize].state);
                        if let Some(w) = nodes[x as usize].walk.as_mut() {
                            w.resolve(&chk, legal);
                        }
                        if !legal {
                            t1_illegal += 1;
                            nodes[x as usize].children.retain(|&k| k != c);
                            nodes[c as usize].terminal = Some(0.0);
                            nodes[c as usize].own = Some(0.0);
                        }
                    }
                    let live: Vec<u32> = fresh
                        .iter()
                        .copied()
                        .filter(|&c| nodes[c as usize].own.is_none())
                        .collect();
                    if !live.is_empty() {
                        let states: Vec<&StepState> =
                            live.iter().map(|&c| &nodes[c as usize].state).collect();
                        let tg = std::time::Instant::now();
                        let vals = gpu_vals(&states)?;
                        t_gpu += tg.elapsed().as_secs_f64();
                        gpu_calls += live.len() as u64;
                        gpu_batches += 1;
                        for (&c, (v, tr)) in live.iter().zip(vals) {
                            nodes[c as usize].trunk = tr;
                            nodes[c as usize].own = Some(v);
                            nodes[c as usize].q = v;
                        }
                    }
                    fresh.clear();
                    widened = true;
                    break;
                }
                let nd = &nodes[x as usize];
                if nd.children.is_empty() {
                    break;
                }
                // PUCT, priors from the turns' values (softmax / tau1)
                let vs: Vec<f32> = nd
                    .children
                    .iter()
                    .map(|&c| 1.0 - nodes[c as usize].q)
                    .collect();
                let m = vs.iter().copied().fold(f32::MIN, f32::max);
                let ps: Vec<f32> = vs.iter().map(|&v| ((v - m) / cfg.tau1).exp()).collect();
                // selection values: GPU-valued (or terminal) turns at their
                // value; the rest at their NNUE value, or at the FPU
                let vs: Vec<f32> = match cfg.fpu {
                    None => vs,
                    Some(d) => nd
                        .children
                        .iter()
                        .zip(&vs)
                        .map(|(&c, &v)| {
                            if nodes[c as usize].own.is_some() {
                                v
                            } else {
                                nd.q - d
                            }
                        })
                        .collect(),
                };
                let z: f32 = ps.iter().sum();
                let sq = (nd.n as f32 + 1.0).sqrt();
                let (bi, _) = nd
                    .children
                    .iter()
                    .enumerate()
                    .map(|(j, &c)| {
                        (
                            j,
                            vs[j] + cfg.c1 * ps[j] / z * sq / (1.0 + nodes[c as usize].n as f32),
                        )
                    })
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                x = nd.children[bi];
                path.push(x);
                nodes[x as usize].n += 1;
            }
            let _ = widened;
            if gpu && !nodes[x as usize].check.is_empty() {
                // the deferred exact check, at the turn's first tier-1 visit
                let par = path[path.len() - 2];
                let chk = std::mem::take(&mut nodes[x as usize].check);
                let tc = std::time::Instant::now();
                let legal = nodes[x as usize]
                    .state
                    .turn_realizes_from(&nodes[par as usize].state);
                if let Some(w) = nodes[par as usize].walk.as_mut() {
                    w.resolve(&chk, legal);
                }
                t_check += tc.elapsed().as_secs_f64();
                if !legal {
                    // dropped; this descent does not count as a visit
                    t1_illegal += 1;
                    nodes[par as usize].children.retain(|&c| c != x);
                    for &y in &path {
                        nodes[y as usize].n -= 1;
                    }
                    if t1_illegal < 100_000 {
                        tries -= 1;
                    }
                    continue;
                }
            }
            if gpu && cfg.necro && !pending.contains(&x) {
                // the turn's mover (the opponent here) kills the enemy
                // necromancer at once: a terminal win for it, no GPU call
                // (the value net under-prices necromancer exposure)
                let tn = std::time::Instant::now();
                let killed = crate::lattice::necro_kill(&nodes[x as usize].state).is_ok();
                t_necro += tn.elapsed().as_secs_f64();
                if killed {
                    necro_wins += 1;
                    let nd = &mut nodes[x as usize];
                    nd.terminal = Some(1.0);
                    nd.own = Some(1.0);
                    nd.q = 1.0;
                    gpu = false;
                }
            }
            if gpu {
                if !pending.insert(x) {
                    // collision with a row already in this batch: undo
                    for &y in &path {
                        nodes[y as usize].n -= 1;
                    }
                    continue;
                }
                rows.push((path, x));
            } else {
                backup(&mut nodes, &path);
                done += 1;
            }
        }
        if rows.is_empty() {
            if tries >= 2 * want {
                done += want;
            }
            continue;
        }
        let states: Vec<&StepState> = rows
            .iter()
            .map(|(_, x)| &nodes[*x as usize].state)
            .collect();
        let tg = std::time::Instant::now();
        let vals = gpu_vals(&states)?;
        t_gpu += tg.elapsed().as_secs_f64();
        gpu_calls += rows.len() as u64;
        gpu_batches += 1;
        if let Some(r) = cfg.t2_ratio {
            // steer the widening constant toward walk time = r x GPU time
            let f = ((r as f64 * t_gpu) / t_walk.max(1e-6))
                .sqrt()
                .clamp(0.5, 2.0);
            if cfg.pool_k > 0 {
                pool_k = (pool_k * f as f32).clamp(1.0, 4096.0);
            } else {
                pw_c = (pw_c * f as f32).clamp(1.0, 1e5);
            }
        }
        for ((path, x), (v, tr)) in rows.iter().zip(vals) {
            if cfg.fb == 1 && path.len() >= 2 && !nodes[*x as usize].wpath.is_empty() {
                let par = path[path.len() - 2];
                let wp = std::mem::take(&mut nodes[*x as usize].wpath);
                if let Some(w) = nodes[par as usize].walk.as_mut() {
                    w.feedback(&wp, 1.0 - v);
                }
                nodes[*x as usize].wpath = wp;
            }
            let nd = &mut nodes[*x as usize];
            nd.own = Some(v);
            nd.trunk = tr;
            if nd.children.is_empty() {
                nd.q = v;
            }
            backup(&mut nodes, path);
        }
        done += rows.len() as u32;
    }
    // the most visited (then best) root turn; one never visited is still
    // unchecked: checked now, dropped if illegal
    let mut order = nodes[0].children.clone();
    order.sort_by(|&a, &c| {
        let (na, nc) = (&nodes[a as usize], &nodes[c as usize]);
        nc.n.cmp(&na.n).then((1.0 - nc.q).total_cmp(&(1.0 - na.q)))
    });
    let b = order.into_iter().find(|&c| {
        nodes[c as usize].check.is_empty()
            || nodes[c as usize].state.turn_realizes_from(&nodes[0].state)
    });
    let b = b.ok_or_else(|| anyhow::anyhow!("cheap search: no legal turn found"))?;
    let root = &nodes[0];
    let w = root.walk.as_ref();
    let log = serde_json::json!({
        "visits": root.n,
        "kids": root.children.len(),
        // root turns the GPU valued, and visits that went deeper than them
        "kids_valued": root.children.iter().filter(|&&c| nodes[c as usize].own.is_some()).count(),
        "deep_visits": root.children.iter().map(|&c| nodes[c as usize].n.saturating_sub(1)).sum::<u32>(),
        "t1_nodes": nodes.len(),
        "walk_nodes": nodes.iter().filter_map(|t| t.walk.as_ref()).map(|w| w.nodes.len()).sum::<usize>(),
        "walk_bytes": nodes.iter().filter_map(|t| t.walk.as_ref()).map(Walk::bytes).sum::<usize>(),
        "t1_bytes": nodes.iter().map(|t| std::mem::size_of::<T1Node>() + st_bytes(&t.state)
            + t.pool.iter().map(|p| std::mem::size_of_val(p) + st_bytes(&p.0)).sum::<usize>()).sum::<usize>(),
        "value": root.q,
        "secs": t0.elapsed().as_secs_f64(),
        "gpu_calls": gpu_calls,
        "gpu_batches": gpu_batches,
        "widens": widens,
        "t1_illegal": t1_illegal,
        "necro_wins": necro_wins,
        "t_necro": t_necro,
        "t_check": t_check,
        "t_walk": t_walk,
        "t_gpu": t_gpu,
        "pw_c": pw_c,
        "pool_k": pool_k,
        "pooled": pooled,
        "nnue_evals": cx.evals,
        "ns_step": cx.ns[0],
        "ns_feats": cx.ns[1],
        "ns_nnue": cx.ns[2],
        "root_illegal": w.map_or(0, |w| w.illegal),
        "root_exact": w.map_or(0, |w| w.exact),
        "picked_n": nodes[b as usize].n,
        "picked_q": 1.0 - nodes[b as usize].q,
        "picked_nnue": nodes[b as usize].v_in,
        "played": crate::lattice_ui::turn_label(start, &nodes[b as usize].state),
    });
    let mut next = nodes[b as usize].state.clone();
    if cfg.defer {
        next.fix_assumed_ply(start);
    }
    Ok((next, log))
}
