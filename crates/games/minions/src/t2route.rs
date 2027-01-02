//! Tier-2 routing between the NNUE (CPU) and the GPU net (2026-11-04, the user: "now that the GPU is the limiting
//! factor, try NNUE + GPU hybrids"). Self-play is GPU-bound on tier-2 expansion rows; the routed stages' expansions
//! are computed on the worker thread by the quantized NNUE (`nnue8`, energy stacks for the prior logits, value
//! stacks for the kid and node values) and never reach the GPU. The spawn stage is the natural first route: ~73% of
//! expansions in deep trees, and search follows its top prior choice almost always.
//!
//! `LATTICE_NNUE=<n8.bin>` turns it on; `LATTICE_NNUE_STAGES` lists the routed stages (`f`ates, `m`oves, `s`pawns;
//! default `s`). Routing changes only priors and values, never legality, so the in-process flip harness can A/B it
//! (`LATTICE_FLIP_WHAT=nnue`: arm 1 routes).

use crate::lattice::{ExpandOut, LatticeEval};
use crate::nnue8::{diff, feats_of, step_delta, Acc, Isa, Net8, Scratch};
use crate::steps::{RawStep, Stage, StepState};
use std::cell::RefCell;

pub struct T2Route {
    net: Net8,
    isa: Isa,
    stages: [bool; 3],
    /// A slot head on `net`'s accumulator: one forward per variable instead of one per child (~10x cheaper; the
    /// per-child path costs ~3.8 us per kid and spawn nodes have ~30 kids).
    slot: Option<crate::nnue8::SlotHead>,
}

struct Cx {
    sc: Scratch,
    acc: Acc,
    tmp: Acc,
    add: Vec<u16>,
    sub: Vec<u16>,
    /// The walk's last variable-parent: its features and accumulator (`acc` holds it after [`T2Route::child_values`]),
    /// so the next step updates incrementally instead of refreshing.
    last: Option<Vec<u16>>,
    acc2: Acc,
}

/// NNUE walk counters: child_values calls, children valued, nanoseconds, refreshes.
pub static WALK_EVAL_STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

thread_local! {
    static CX: RefCell<Option<Cx>> = const { RefCell::new(None) };
}

impl Cx {
    fn new(net: &Net8) -> Cx {
        Cx {
            sc: net.scratch(),
            acc: Acc::zeros(net.l1),
            tmp: Acc::zeros(net.l1),
            add: Vec::new(),
            sub: Vec::new(),
            last: None,
            acc2: Acc::zeros(net.l1),
        }
    }
}

/// Routed expansions and their CPU nanoseconds.
pub static ROUTE_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Which layer stack values a child state (n8train.py buckets; as `cheap::bucket`).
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

/// The node's own value stack (its stage).
fn own_bucket(s: &StepState) -> usize {
    match s.stage {
        Stage::Fates => 0,
        Stage::Moves => 1,
        Stage::Spawns => 2,
        Stage::Terminal
        | Stage::PickNecro
        | Stage::EndDurations
        | Stage::CardSettlement
        | Stage::PostCombatBoard
        | Stage::PostMoves
        | Stage::PostPortal
        | Stage::CombatSpells => 3,
    }
}

static GLOBAL: std::sync::OnceLock<Option<T2Route>> = std::sync::OnceLock::new();

static T1_GLOBAL: std::sync::OnceLock<Option<T2Route>> = std::sync::OnceLock::new();

/// The tier-1 leaf-value NNUE (`LATTICE_T1_NNUE`: an n8 net whose stack 3 is distilled from the tier-1 value of
/// complete turns), loaded once; panics on a bad file.
pub fn t1_global() -> Option<&'static T2Route> {
    T1_GLOBAL
        .get_or_init(|| {
            let path = std::env::var("LATTICE_T1_NNUE").ok()?;
            let net = Net8::load(std::path::Path::new(&path)).expect("LATTICE_T1_NNUE");
            Some(T2Route {
                net,
                isa: crate::nnue8::detect(),
                stages: [false; 3],
                slot: None,
            })
        })
        .as_ref()
}

/// The process's router (from the environment, loaded once; panics on a bad `LATTICE_NNUE` file).
pub fn global() -> Option<&'static T2Route> {
    GLOBAL
        .get_or_init(|| T2Route::from_env().expect("LATTICE_NNUE"))
        .as_ref()
}

impl T2Route {
    /// From `LATTICE_NNUE` (None when unset).
    pub fn from_env() -> anyhow::Result<Option<T2Route>> {
        let Ok(path) = std::env::var("LATTICE_NNUE") else {
            return Ok(None);
        };
        let net = Net8::load(std::path::Path::new(&path))?;
        anyhow::ensure!(
            net.stacks.len() >= 8,
            "{path}: the router needs energy stacks (4..7)"
        );
        let spec = std::env::var("LATTICE_NNUE_STAGES").unwrap_or_else(|_| "s".into());
        let stages = [spec.contains('f'), spec.contains('m'), spec.contains('s')];
        let slot = match std::env::var("LATTICE_NNUE_SLOT") {
            Ok(p) => Some(crate::nnue8::SlotHead::load(std::path::Path::new(&p))?),
            Err(_) => None,
        };
        Ok(Some(T2Route {
            net,
            isa: crate::nnue8::detect(),
            stages,
            slot,
        }))
    }

    /// Whether this node's expansion goes to the NNUE (and the flip harness's arm allows it).
    pub fn routes(&self, node: &StepState) -> bool {
        let on = match node.stage {
            Stage::Fates => self.stages[0],
            Stage::Moves => self.stages[1],
            Stage::Spawns => self.stages[2],
            Stage::Terminal
            | Stage::PickNecro
            | Stage::EndDurations
            | Stage::CardSettlement
            | Stage::PostCombatBoard
            | Stage::PostMoves
            | Stage::PostPortal
            | Stage::CombatSpells => {
                false
            }
        };
        on && !(crate::lattice::flip_applies("nnue") && crate::lattice::flip_arm() == 0)
    }

    /// The expansion of `node` over `slots` ((cell, choice) per kid, grouped by variable as the lattice offers
    /// them): prior logits from the energy stacks, kid values and the node's own value from the value stacks.
    pub fn expand(&self, node: &StepState, slots: &[(u8, u8)]) -> ExpandOut {
        let t0 = std::time::Instant::now();
        let net = &self.net;
        let out = CX.with(|c| {
            let mut c = c.borrow_mut();
            let cx = c.get_or_insert_with(|| Cx::new(net));
            cx.last = None;
            // the node's own value
            let nf = feats_of(node);
            net.refresh(&nf, &mut cx.acc);
            let value = sigmoid(net.eval(self.isa, &cx.acc, own_bucket(node), &mut cx.sc));
            let mut logits = Vec::with_capacity(slots.len());
            let mut values = Vec::with_capacity(slots.len());
            let mut i = 0;
            while i < slots.len() {
                let cell = slots[i].0;
                let j = i + slots[i..].iter().take_while(|s| s.0 == cell).count();
                // the parent with this variable next, then each choice as a step from it
                let p = node.with_next(cell);
                let pf = feats_of(&p);
                if let Some(sh) = &self.slot {
                    // one forward for the variable: the node's accumulator plus the next-variable change
                    diff(&nf, &pf, &mut cx.add, &mut cx.sub);
                    net.update(self.isa, &cx.acc, &cx.add, &cx.sub, &mut cx.tmp);
                    let (stage, c) = crate::nnue8::SlotHead::var_of(&p);
                    let opts: Vec<u8> = slots[i..j].iter().map(|s| s.1).collect();
                    let (mut pri, mut mean) = (Vec::new(), Vec::new());
                    sh.outputs(&cx.tmp, stage, c, &opts, &mut pri, &mut mean);
                    logits.extend_from_slice(&pri);
                    values.extend(mean.iter().map(|&m| sigmoid(m)));
                    i = j;
                    continue;
                }
                net.refresh(&pf, &mut cx.acc);
                for &(_, choice) in &slots[i..j] {
                    let mut ch = p.clone();
                    let r = ch.raw_step(choice, false);
                    let b = bucket(&p, r, &ch);
                    if !step_delta(&p, &pf, &ch, &mut cx.add, &mut cx.sub) {
                        let cf = feats_of(&ch);
                        diff(&pf, &cf, &mut cx.add, &mut cx.sub);
                    }
                    net.update(self.isa, &cx.acc, &cx.add, &cx.sub, &mut cx.tmp);
                    values.push(sigmoid(net.eval(self.isa, &cx.tmp, b, &mut cx.sc)));
                    logits.push(net.eval(self.isa, &cx.tmp, 4 + b, &mut cx.sc));
                }
                i = j;
            }
            ExpandOut {
                logits,
                values,
                value,
                energy: f32::NAN,
                trunk: None,
            }
        });
        use std::sync::atomic::Ordering::Relaxed;
        ROUTE_STATS[0].fetch_add(1, Relaxed);
        ROUTE_STATS[1].fetch_add(slots.len() as u64, Relaxed);
        ROUTE_STATS[2].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        out
    }
}

impl T2Route {
    /// The NNUE walk's step (2026-11-04, the user's design): the values (for the lattice's mover) of `node` with
    /// variable `cell` set to each of `choices`. The variable-parent's accumulator is updated from the previous
    /// call's when their features are close (successive walk steps), else refreshed.
    pub fn child_values(&self, node: &StepState, cell: u8, choices: &[u8], out: &mut Vec<f32>) {
        let t0 = std::time::Instant::now();
        let net = &self.net;
        out.clear();
        CX.with(|c| {
            let mut c = c.borrow_mut();
            let cx = c.get_or_insert_with(|| Cx::new(net));
            let p = node.with_next(cell);
            let pf = feats_of(&p);
            let mut refreshed = true;
            if let Some(lf) = &cx.last {
                diff(lf, &pf, &mut cx.add, &mut cx.sub);
                if cx.add.len() + cx.sub.len() <= 48 {
                    net.update(self.isa, &cx.acc, &cx.add, &cx.sub, &mut cx.acc2);
                    std::mem::swap(&mut cx.acc, &mut cx.acc2);
                    refreshed = false;
                }
            }
            if refreshed {
                net.refresh(&pf, &mut cx.acc);
            }
            for &choice in choices {
                let mut ch = p.clone();
                let r = ch.raw_step(choice, false);
                let b = bucket(&p, r, &ch);
                if !step_delta(&p, &pf, &ch, &mut cx.add, &mut cx.sub) {
                    let cf = feats_of(&ch);
                    diff(&pf, &cf, &mut cx.add, &mut cx.sub);
                }
                net.update(self.isa, &cx.acc, &cx.add, &cx.sub, &mut cx.tmp);
                out.push(sigmoid(net.eval(self.isa, &cx.tmp, b, &mut cx.sc)));
            }
            cx.last = Some(pf);
            use std::sync::atomic::Ordering::Relaxed;
            WALK_EVAL_STATS[3].fetch_add(u64::from(refreshed), Relaxed);
        });
        use std::sync::atomic::Ordering::Relaxed;
        WALK_EVAL_STATS[0].fetch_add(1, Relaxed);
        WALK_EVAL_STATS[1].fetch_add(choices.len() as u64, Relaxed);
        WALK_EVAL_STATS[2].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }

    /// The value of `node` from layer stack `b` (3: a complete turn -- a lattice sink, which is the next turn's
    /// start, so [`Self::own_value`] would read the fates stack).
    pub fn stack_value(&self, node: &StepState, b: usize) -> f32 {
        let net = &self.net;
        CX.with(|c| {
            let mut c = c.borrow_mut();
            let cx = c.get_or_insert_with(|| Cx::new(net));
            cx.last = None;
            let nf = feats_of(node);
            net.refresh(&nf, &mut cx.acc);
            sigmoid(net.eval(self.isa, &cx.acc, b, &mut cx.sc))
        })
    }

    /// The NNUE's value of `node` itself (its own stage's value stack).
    pub fn own_value(&self, node: &StepState) -> f32 {
        let net = &self.net;
        CX.with(|c| {
            let mut c = c.borrow_mut();
            let cx = c.get_or_insert_with(|| Cx::new(net));
            cx.last = None;
            let nf = feats_of(node);
            net.refresh(&nf, &mut cx.acc);
            sigmoid(net.eval(self.isa, &cx.acc, own_bucket(node), &mut cx.sc))
        })
    }

    /// A router for one player (`t2r=<stages>@<n8.bin>:` in a match spec).
    /// `stages` may end in `,slot=<slot.bin>` (a slot head on this net's accumulator).
    pub fn new(path: &std::path::Path, stages: &str) -> anyhow::Result<T2Route> {
        let (stages, slot) = match stages.split_once(",slot=") {
            Some((st, f)) => (
                st,
                Some(crate::nnue8::SlotHead::load(std::path::Path::new(f))?),
            ),
            None => (stages, None),
        };
        let net = Net8::load(path)?;
        anyhow::ensure!(
            slot.is_some() || net.stacks.len() >= 8,
            "{}: the router needs energy stacks (4..7) or a slot head",
            path.display()
        );
        Ok(T2Route {
            net,
            isa: crate::nnue8::detect(),
            stages: [
                stages.contains('f'),
                stages.contains('m'),
                stages.contains('s'),
            ],
            slot,
        })
    }
}

/// An evaluator that sends the routed stages' expansions to the NNUE and everything else (other expansions,
/// energy rows, values) to the GPU evaluator, outputs in request order.
pub struct RoutedEval {
    pub gpu: std::sync::Arc<dyn crate::lattice::LatticeEval>,
    pub route: std::sync::Arc<T2Route>,
}

impl RoutedEval {
    /// The CPU outputs (by request index) and the requests left for the GPU.
    fn split<'a>(
        &self,
        reqs: &[crate::lattice::ExpandReq<'a>],
    ) -> (Vec<Option<ExpandOut>>, Vec<crate::lattice::ExpandReq<'a>>) {
        let mut outs = Vec::with_capacity(reqs.len());
        let mut gpu = Vec::new();
        for r in reqs {
            if !r.slots.is_empty() && self.route.routes(r.node) {
                let o = self.route.expand(r.node, r.slots);
                if cmp_left() {
                    if let Ok(g) = self.gpu.expand(std::slice::from_ref(r)) {
                        compare(r.slots, &o, &g[0]);
                    }
                }
                outs.push(Some(o));
            } else {
                outs.push(None);
                gpu.push(crate::lattice::ExpandReq {
                    root: r.root,
                    node: r.node,
                    slots: r.slots,
                    trunk: r.trunk.clone(),
                });
            }
        }
        (outs, gpu)
    }
}

/// `T2ROUTE_CMP=<n>`: the first n routed expansions also go to the GPU; every 500 the running agreement prints
/// (per variable: same top prior choice; the kids' value gap; the node value gap).
static CMP: [std::sync::atomic::AtomicI64; 1] =
    [const { std::sync::atomic::AtomicI64::new(-1) }; 1];
static CMP_STATS: std::sync::Mutex<[f64; 6]> = std::sync::Mutex::new([0.0; 6]);

fn cmp_left() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if CMP[0].load(Relaxed) == -1 {
        let n = std::env::var("T2ROUTE_CMP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let _ = CMP[0].compare_exchange(-1, n, Relaxed, Relaxed);
    }
    CMP[0].fetch_sub(1, Relaxed) > 0
}

fn compare(slots: &[(u8, u8)], a: &ExpandOut, g: &ExpandOut) {
    let mut st = CMP_STATS.lock().unwrap();
    // [vars, same top, kids, sum |kid value diff|, nodes, sum |node value diff|]
    let mut i = 0;
    while i < slots.len() {
        let j = i + slots[i..].iter().take_while(|s| s.0 == slots[i].0).count();
        let am = (i..j)
            .max_by(|&x, &y| a.logits[x].total_cmp(&a.logits[y]))
            .unwrap();
        let gm = (i..j)
            .max_by(|&x, &y| g.logits[x].total_cmp(&g.logits[y]))
            .unwrap();
        if j - i > 1 {
            st[0] += 1.0;
            st[1] += f64::from(u8::from(am == gm));
        }
        for k in i..j {
            st[2] += 1.0;
            st[3] += f64::from((a.values[k] - g.values[k]).abs());
        }
        i = j;
    }
    st[4] += 1.0;
    st[5] += f64::from((a.value - g.value).abs());
    if st[4] as u64 % 500 == 0 {
        eprintln!(
            "t2route cmp: {} nodes, top-1 agree {:.3} over {} variables, kid value |diff| {:.4}, node value |diff| {:.4}",
            st[4],
            st[1] / st[0].max(1.0),
            st[0],
            st[3] / st[2].max(1.0),
            st[5] / st[4]
        );
    }
}

fn merge(outs: Vec<Option<ExpandOut>>, gpu: Vec<ExpandOut>) -> Vec<ExpandOut> {
    let mut g = gpu.into_iter();
    outs.into_iter()
        .map(|o| o.unwrap_or_else(|| g.next().expect("a GPU output")))
        .collect()
}

impl LatticeEval for RoutedEval {
    fn use_match_equity_wrapper(&self) -> bool {
        self.gpu.use_match_equity_wrapper()
    }

    fn lv_slots(&self) -> usize {
        self.gpu.lv_slots()
    }

    fn both(
        &self,
        reqs: &[crate::lattice::ExpandReq],
        states: &[&StepState],
    ) -> anyhow::Result<(Vec<ExpandOut>, Vec<crate::lattice::ValueOut>)> {
        let (outs, gpu) = self.split(reqs);
        let (g, vals) = self.gpu.both(&gpu, states)?;
        Ok((merge(outs, g), vals))
    }

    fn submit(
        &self,
        reqs: &[crate::lattice::ExpandReq],
        states: &[&StepState],
    ) -> anyhow::Result<crate::lattice::Pending> {
        let (outs, gpu) = self.split(reqs);
        let p = self.gpu.submit(&gpu, states)?;
        Ok(p.map(move |r| {
            let (g, vals) = r?;
            Ok((merge(outs, g), vals))
        }))
    }
}
