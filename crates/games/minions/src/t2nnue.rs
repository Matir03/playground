//! Tier 2 on the CPU (2026-10-30, the user's idea): an NNUE-size net that
//! gives each lattice child the best value below it, priors derived from
//! those values (softmax of v / tau, as `t2vp`). Trained by
//! scripts/minions/lattice537/nnue/t2nnue.py: the node's lattice-view
//! features (`lview::node_features`) summed into an accumulator, plus one
//! learned vector per child choice (cell, net slot[, unit on the cell]) --
//! the incremental update of committing it -- then clipped ReLU and a small
//! MLP to a value logit. Tier-1 values still go to the GPU evaluator.
//!
//! File (`t2nnue_export.py`): magic `T2NN`, u32 hidden, l1, flags (1: kid
//! vectors per unit on the cell, 2: trunk), n_feat, n_scal, n_kid; then f32
//! arrays in order: feat [n_feat x H], scal_w [H x n_scal], scal_b [H], kid
//! [n_kid x H], (trunk: tpool [H x C] + [H]), k1 [l1 x (H (+ C))] + [l1], k2
//! [l1 x l1] + [l1], k3 [l1] + [1], n1 [l1 x H] + [l1], n2 [l1] + [1].
//!
//! Trunk models (`--trunk`) read the turn start's tier-1 trunk image (C x 7 x
//! 7, the GPU's, once per turn): its per-channel mean projected into the
//! accumulator, and its C-vector at the kid's cell appended to the kid head's
//! input.

use crate::lattice::{ExpandOut, ExpandReq, LatticeEval, Pending, ValueOut};
use crate::lview::{net_slot, NET_SLOTS, NET_SLOTS_V46};
use crate::steps::{StepState, N_SCALARS, N_SCALARS_S16};
use anyhow::{bail, Result};
use std::sync::Arc;

const CELLS: usize = crate::map::NUM_CELLS;
const UNIT_CODES: usize = 13;
const TRUNK_C: usize = 96;

pub struct T2Nnue {
    h: usize,
    l1: usize,
    kid_unit: bool,
    /// Trunk channels (0: no trunk input).
    tc: usize,
    tpool_w: Vec<f32>,
    tpool_b: Vec<f32>,
    n_feat: usize,
    n_scal: usize,
    lv_slots: usize,
    feat: Vec<f32>,
    scal_w: Vec<f32>,
    scal_b: Vec<f32>,
    kid: Vec<f32>,
    k1w: Vec<f32>,
    k1b: Vec<f32>,
    k2w: Vec<f32>,
    k2b: Vec<f32>,
    k3w: Vec<f32>,
    k3b: f32,
    n1w: Vec<f32>,
    n1b: Vec<f32>,
    n2w: Vec<f32>,
    n2b: f32,
}

fn dense(w: &[f32], b: &[f32], x: &[f32], out: &mut [f32], relu: bool) {
    let n = x.len();
    for (o, y) in out.iter_mut().enumerate() {
        let row = &w[o * n..(o + 1) * n];
        let mut s = b[o];
        for i in 0..n {
            s += row[i] * x[i];
        }
        *y = if relu { s.max(0.0) } else { s };
    }
}

fn dot(w: &[f32], x: &[f32]) -> f32 {
    w.iter().zip(x).map(|(a, b)| a * b).sum()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl T2Nnue {
    pub fn load(path: &std::path::Path) -> Result<Self> {
        let b = std::fs::read(path)?;
        if b.len() < 28 || &b[..4] != b"T2NN" {
            bail!("{}: not a T2NN file", path.display());
        }
        let u = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let (h, l1, flags, n_feat, n_scal, n_kid) = (u(0), u(1), u(2), u(3), u(4), u(5));
        let kid_unit = flags & 1 != 0;
        let tc = if flags & 2 != 0 { TRUNK_C } else { 0 };
        if n_scal != N_SCALARS_S16 && n_scal != N_SCALARS {
            bail!(
                "{}: {n_scal} scalars, want {N_SCALARS_S16} or {N_SCALARS}",
                path.display()
            );
        }
        let unit_mul = if kid_unit { UNIT_CODES } else { 1 };
        let want_46 = CELLS * NET_SLOTS_V46 * unit_mul;
        let want_47 = CELLS * NET_SLOTS * unit_mul;
        let lv_slots = if n_kid == want_46 {
            NET_SLOTS_V46
        } else if n_kid == want_47 {
            NET_SLOTS
        } else {
            bail!(
                "{}: {n_kid} kid vectors, want {want_46} or {want_47}",
                path.display()
            );
        };
        let mut at = 28;
        let mut take = |n: usize| -> Result<Vec<f32>> {
            let end = at + 4 * n;
            if end > b.len() {
                bail!("{}: truncated", path.display());
            }
            let v = b[at..end]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            at = end;
            Ok(v)
        };
        let feat = take(n_feat * h)?;
        let scal_w = take(h * n_scal)?;
        let scal_b = take(h)?;
        let kid = take(n_kid * h)?;
        let tpool_w = take(h * tc)?;
        let tpool_b = if tc > 0 { take(h)? } else { Vec::new() };
        let net = T2Nnue {
            h,
            l1,
            kid_unit,
            tc,
            tpool_w,
            tpool_b,
            n_feat,
            n_scal,
            lv_slots,
            feat,
            scal_w,
            scal_b,
            kid,
            k1w: take(l1 * (h + tc))?,
            k1b: take(l1)?,
            k2w: take(l1 * l1)?,
            k2b: take(l1)?,
            k3w: take(l1)?,
            k3b: take(1)?[0],
            n1w: take(l1 * h)?,
            n1b: take(l1)?,
            n2w: take(l1)?,
            n2b: take(1)?[0],
        };
        if at != b.len() {
            bail!("{}: {} trailing bytes", path.display(), b.len() - at);
        }
        Ok(net)
    }

    /// Per child (`req.slots`) its value for the node's mover, and the
    /// node's own value.
    pub fn needs_trunk(&self) -> bool {
        self.tc > 0
    }

    pub fn lv_slots(&self) -> usize {
        self.lv_slots
    }

    /// `trunk`: the turn start's trunk image (required by trunk models).
    pub fn expand(&self, req: &ExpandReq, trunk: Option<&[half::f16]>) -> (Vec<f32>, f32) {
        let mut act = Vec::with_capacity(crate::steps::MAX_ACTIVE);
        let mut sc = [0f32; N_SCALARS];
        crate::lview::node_features(req.node, &mut act, &mut sc);
        let stage = req.node.stage;
        let kids: Vec<(u8, u8)> = req
            .slots
            .iter()
            .map(|&(c, ch)| (c, net_slot(stage, ch)))
            .collect();
        let t: Option<Vec<f32>> = trunk.map(|t| t.iter().map(|x| x.to_f32()).collect());
        self.eval_features(&act, &sc, &kids, t.as_deref())
    }

    /// [`Self::expand`] on a node's features, children as (cell, net slot).
    pub fn eval_features(
        &self,
        act: &[u16],
        sc: &[f32; N_SCALARS],
        kids: &[(u8, u8)],
        trunk: Option<&[f32]>,
    ) -> (Vec<f32>, f32) {
        let h = self.h;
        let tc = self.tc;
        let mut acc = self.scal_b.clone();
        let ns = self.n_scal;
        for (o, a) in acc.iter_mut().enumerate() {
            *a += dot(&self.scal_w[o * ns..(o + 1) * ns], &sc[..ns]);
        }
        let trunk = if tc > 0 {
            let t = trunk.expect("a trunk model needs the trunk image");
            assert_eq!(t.len(), tc * CELLS);
            let pooled: Vec<f32> = (0..tc)
                .map(|c| t[c * CELLS..(c + 1) * CELLS].iter().sum::<f32>() / CELLS as f32)
                .collect();
            for (o, a) in acc.iter_mut().enumerate() {
                *a += self.tpool_b[o] + dot(&self.tpool_w[o * tc..(o + 1) * tc], &pooled);
            }
            Some(t)
        } else {
            None
        };
        let mut units = [0usize; CELLS];
        for &f in act {
            let f = f as usize;
            if f < self.n_feat {
                let row = &self.feat[f * h..(f + 1) * h];
                for (a, w) in acc.iter_mut().zip(row) {
                    *a += w;
                }
            }
            if f < 12 * CELLS {
                units[f % CELLS] = f / CELLS + 1;
            }
        }
        let mut x = vec![0f32; h + tc];
        let mut y1 = vec![0f32; self.l1];
        let mut y2 = vec![0f32; self.l1];
        for (xi, a) in x.iter_mut().zip(&acc) {
            *xi = a.clamp(0.0, 1.0);
        }
        dense(&self.n1w, &self.n1b, &x[..h], &mut y1, true);
        let value = sigmoid(self.n2b + dot(&self.n2w, &y1));
        let values = kids
            .iter()
            .map(|&(cell, slot)| {
                assert!(
                    (slot as usize) < self.lv_slots,
                    "t2nnue slot {slot} >= lv_slots {}",
                    self.lv_slots
                );
                let flat = cell as usize * self.lv_slots + slot as usize;
                let k = if self.kid_unit {
                    flat * UNIT_CODES + units[cell as usize]
                } else {
                    flat
                };
                let row = &self.kid[k * h..(k + 1) * h];
                for ((xi, a), w) in x.iter_mut().zip(&acc).zip(row) {
                    *xi = (a + w).clamp(0.0, 1.0);
                }
                if let Some(t) = trunk {
                    for c in 0..tc {
                        x[h + c] = t[c * CELLS + cell as usize];
                    }
                }
                dense(&self.k1w, &self.k1b, &x, &mut y1, true);
                dense(&self.k2w, &self.k2b, &y1, &mut y2, true);
                sigmoid(self.k3b + dot(&self.k3w, &y2))
            })
            .collect();
        (values, value)
    }
}

/// Tier 2 from the CPU NNUE, tier 1 from `gpu`. Priors: values / `tau`.
pub struct NnueSplit {
    pub gpu: Arc<dyn LatticeEval>,
    pub nnue: Arc<T2Nnue>,
    pub tau: f32,
}

impl NnueSplit {
    fn expansions(&self, reqs: &[ExpandReq]) -> Vec<ExpandOut> {
        reqs.iter()
            .map(|r| {
                let fetched;
                let t = match (&r.trunk, self.nnue.needs_trunk()) {
                    (_, false) => None,
                    (Some(t), true) => Some(&t[..]),
                    (None, true) => {
                        fetched = self.gpu.value1(r.root).ok().and_then(|v| v.trunk);
                        fetched.as_deref()
                    }
                };
                let (values, value) = if self.nnue.needs_trunk() && t.is_none() {
                    (vec![0.5; r.slots.len()], 0.5)
                } else {
                    self.nnue.expand(r, t)
                };
                ExpandOut {
                    logits: values.iter().map(|v| v / self.tau).collect(),
                    values,
                    value,
                    energy: f32::NAN,
                    trunk: None,
                }
            })
            .collect()
    }
}

/// T2NNUE_DEBUG=<n>: the first n expansions also go to the GPU net, and
/// both nets' kid values are printed (stage, node values, kid value pairs).
static DEBUG_LEFT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(-1);

impl NnueSplit {
    fn debug(&self, reqs: &[ExpandReq], ex: &[ExpandOut]) {
        use std::sync::atomic::Ordering::Relaxed;
        if DEBUG_LEFT.load(Relaxed) == -1 {
            let n = std::env::var("T2NNUE_DEBUG")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let _ = DEBUG_LEFT.compare_exchange(-1, n, Relaxed, Relaxed);
        }
        if DEBUG_LEFT.load(Relaxed) <= 0 || reqs.is_empty() {
            return;
        }
        let Ok(g) = self.gpu.expand(reqs) else { return };
        for (i, (a, b)) in ex.iter().zip(&g).enumerate() {
            if DEBUG_LEFT.fetch_sub(1, Relaxed) <= 0 {
                return;
            }
            let pairs: Vec<String> = a
                .values
                .iter()
                .zip(&b.values)
                .map(|(x, y)| format!("{x:.3}/{y:.3}"))
                .collect();
            eprintln!(
                "t2nnue debug: stage {:?} node {:.3}/{:.3} kids {}",
                reqs[i].node.stage,
                a.value,
                b.value,
                pairs.join(" ")
            );
        }
    }
}

impl LatticeEval for NnueSplit {
    fn use_match_equity_wrapper(&self) -> bool {
        self.gpu.use_match_equity_wrapper()
    }

    fn lv_slots(&self) -> usize {
        self.nnue.lv_slots()
    }

    fn both(
        &self,
        reqs: &[ExpandReq],
        states: &[&StepState],
    ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
        let ex = self.expansions(reqs);
        self.debug(reqs, &ex);
        let vals = if states.is_empty() {
            Vec::new()
        } else {
            self.gpu.both(&[], states)?.1
        };
        Ok((ex, vals))
    }

    fn submit(&self, reqs: &[ExpandReq], states: &[&StepState]) -> Result<Pending> {
        let ex = self.expansions(reqs);
        self.debug(reqs, &ex);
        if states.is_empty() {
            return Ok(Pending::ready(Ok((ex, Vec::new()))));
        }
        let p = self.gpu.submit(&[], states)?;
        Ok(p.map(move |r| Ok((ex, r?.1))))
    }
}
