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
    acc: Acc,
    opts: Vec<u8>,
    /// Each option's child value (the walk root's mover).
    vals: Vec<f32>,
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
    pub exhausted: bool,
    pub illegal: u32,
    pub exact: u32,
}

/// Thread scratch for NNUE calls.
pub struct Ctx {
    pub isa: Isa,
    pub sc: Scratch,
    pub tmp: Acc,
    pub add: Vec<u16>,
    pub sub: Vec<u16>,
    pub evals: u64,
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
    opts.iter()
        .map(|&o| {
            let mut c = st.clone();
            let r = c.raw_step(o, false);
            let b = bucket(st, r, &c);
            let cf = feats_of(&c);
            diff(feats, &cf, &mut cx.add, &mut cx.sub);
            net.update(cx.isa, acc, &cx.add, &cx.sub, &mut cx.tmp);
            cx.evals += 1;
            sigmoid(net.eval(cx.isa, &cx.tmp, b, &mut cx.sc))
        })
        .collect()
}

impl Walk {
    pub fn new(net: &Net8, cx: &mut Ctx, root: &StepState) -> Walk {
        let mut w = Walk {
            nodes: Vec::new(),
            exhausted: false,
            illegal: 0,
            exact: 0,
        };
        let feats = feats_of(root);
        let mut acc = Acc::zeros(net.l1);
        net.refresh(&feats, &mut acc);
        w.push(net, cx, root.clone(), feats, acc);
        w
    }

    fn push(
        &mut self,
        net: &Net8,
        cx: &mut Ctx,
        state: StepState,
        feats: Vec<u16>,
        acc: Acc,
    ) -> u32 {
        let opts = if matches!(state.stage, Stage::Fates | Stage::Moves) {
            state.raw_options()
        } else {
            Vec::new()
        };
        let vals = child_values(net, cx, &state, &feats, &acc, &opts);
        let last_move = state.stage == Stage::Moves && state.idx + 1 == state.friends.len();
        let done = opts.is_empty();
        self.nodes.push(WNode {
            kids: vec![NONE; opts.len()],
            state,
            feats,
            acc,
            opts,
            vals,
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
    fn descend(&mut self, net: &Net8, cx: &mut Ctx, cfg: &CheapCfg) -> Option<Vec<(u32, usize)>> {
        if self.nodes[0].done {
            self.exhausted = true;
            return None;
        }
        let mut path = Vec::new();
        let mut x = 0u32;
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
            let m = v.iter().copied().fold(f32::MIN, f32::max);
            let z: f32 = v.iter().map(|&a| ((a - m) / cfg.tau2).exp()).sum();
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
                q + cfg.c2 * ((v[a] - m) / cfg.tau2).exp() / z * sq / (1.0 + n as f32)
            };
            let i = *live
                .iter()
                .max_by(|&&a, &&b| score(a).total_cmp(&score(b)))
                .unwrap();
            path.push((x, i));
            if nd.last_move {
                return Some(path);
            }
            x = match nd.kids[i] {
                NONE => {
                    let mut c = nd.state.clone();
                    c.raw_step(nd.opts[i], false);
                    let cf = feats_of(&c);
                    let (pf, pa) = (nd.feats.clone(), nd.acc.clone());
                    diff(&pf, &cf, &mut cx.add, &mut cx.sub);
                    let mut acc = Acc::zeros(net.l1);
                    net.update(cx.isa, &pa, &cx.add, &cx.sub, &mut acc);
                    let k = self.push(net, cx, c, cf, acc);
                    self.nodes[x as usize].kids[i] = k;
                    k
                }
                k => k,
            };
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

    /// The next legal complete turn (its next position and the NNUE's value
    /// of it for the walk root's mover), or None when the walk is exhausted
    /// or `cfg.max_tries` descents found nothing legal.
    pub fn next_turn(
        &mut self,
        net: &Net8,
        cx: &mut Ctx,
        cfg: &CheapCfg,
    ) -> Option<(StepState, f32)> {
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
            return Some((s.raw_finish(), v));
        }
        for _ in 0..cfg.max_tries {
            let path = self.descend(net, cx, cfg)?;
            let &(p, i) = path.last().unwrap();
            let mut s = self.nodes[p as usize].state.clone();
            let r = s.raw_step(self.nodes[p as usize].opts[i], true);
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
            for &(q, _) in &path {
                self.nodes[q as usize].valid = true;
            }
            // spawns: the NNUE's best child at each step
            let mut v = self.nodes[p as usize].vals[i];
            if r == RawStep::More {
                let mut feats = feats_of(&s);
                let mut acc = Acc::zeros(net.l1);
                net.refresh(&feats, &mut acc);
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
            return Some((s.raw_finish(), v));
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
        terminal: None,
    }];
    let own = eval.value(&[start])?[0];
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
                let k = (cfg.pw_c * ((nd.n + 1) as f32).powf(cfg.pw_alpha)).ceil() as usize;
                while nodes[x as usize].children.len() < k
                    && nodes[x as usize]
                        .walk
                        .as_ref()
                        .map_or(true, |w| !w.exhausted)
                {
                    if nodes[x as usize].walk.is_none() {
                        let w = Walk::new(net, &mut cx, &nodes[x as usize].state);
                        nodes[x as usize].walk = Some(w);
                    }
                    match nodes[x as usize]
                        .walk
                        .as_mut()
                        .unwrap()
                        .next_turn(net, &mut cx, cfg)
                    {
                        Some((s, v)) => {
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
                    let live: Vec<u32> = fresh
                        .iter()
                        .copied()
                        .filter(|&c| nodes[c as usize].own.is_none())
                        .collect();
                    if !live.is_empty() {
                        let states: Vec<&StepState> =
                            live.iter().map(|&c| &nodes[c as usize].state).collect();
                        let vals = eval.value(&states)?;
                        gpu_calls += live.len() as u64;
                        gpu_batches += 1;
                        for (&c, v) in live.iter().zip(vals) {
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
        let vals = eval.value(&states)?;
        gpu_calls += rows.len() as u64;
        gpu_batches += 1;
        for ((path, x), v) in rows.iter().zip(vals) {
            let nd = &mut nodes[*x as usize];
            nd.own = Some(v);
            if nd.children.is_empty() {
                nd.q = v;
            }
            backup(&mut nodes, path);
        }
        done += rows.len() as u32;
    }
    let root = &nodes[0];
    anyhow::ensure!(
        !root.children.is_empty(),
        "cheap search: no legal turn found"
    );
    let &b = root
        .children
        .iter()
        .max_by(|&&a, &&c| {
            let (na, nc) = (&nodes[a as usize], &nodes[c as usize]);
            na.n.cmp(&nc.n).then((1.0 - na.q).total_cmp(&(1.0 - nc.q)))
        })
        .unwrap();
    let w = root.walk.as_ref();
    let log = serde_json::json!({
        "visits": root.n,
        "kids": root.children.len(),
        "value": root.q,
        "secs": t0.elapsed().as_secs_f64(),
        "gpu_calls": gpu_calls,
        "gpu_batches": gpu_batches,
        "widens": widens,
        "nnue_evals": cx.evals,
        "root_illegal": w.map_or(0, |w| w.illegal),
        "root_exact": w.map_or(0, |w| w.exact),
        "picked_n": nodes[b as usize].n,
        "picked_q": 1.0 - nodes[b as usize].q,
        "picked_nnue": nodes[b as usize].v_in,
        "played": crate::lattice_ui::turn_label(start, &nodes[b as usize].state),
    });
    Ok((nodes[b as usize].state.clone(), log))
}
