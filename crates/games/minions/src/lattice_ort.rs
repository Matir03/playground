//! The turn-lattice nets under ONNX Runtime (TensorRT), from
//! `python/minions_lattice_learner.py`: `tier1.onnx` maps a turn start to
//! its tier-1 value and trunk image (fp16), `tier2.onnx` maps a trunk image,
//! a lattice node and the node's children (`cell * 37 + slot`) to the
//! children's prior logits and values and the node's value. The trunk runs
//! once per turn start: callers cache its image ([`crate::lattice::Trunk`])
//! and hand it back with every expansion of that turn's lattice; a request
//! without one gets its turn start run through tier 1 first, in the same
//! call.
//!
//! Workers queue their rows; `runners` threads, each with its own pair of
//! sessions, merge everything queued into one tier-1 and one tier-2 call.
//! A call costs ~1 ms of host overhead however small, so a runner can wait
//! for more rows (`LATTICE_MIN_ROWS`, `LATTICE_WAIT_US`).

use std::cell::Cell;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::{Arc, Mutex};
use std::thread::{spawn, JoinHandle};

use anyhow::{anyhow, Result};
use half::f16;
use ort::session::Session;
use serde_json::{from_str, Value};

use crate::latgen::t2_view;
use crate::lattice::{ExpandOut, ExpandReq, LatticeEval, Pending, Trunk, ValueOut};
use crate::lview::{net_slot, node_features_ver, NET_SLOTS};
use crate::map::N as MAPN;
use crate::ort_net::{build as build_ort, build_trt_profile};
use crate::steps::{StepState, View, MAX_ACTIVE, N_SCALARS, SPARSE_DIM};

pub const SLOTS: usize = 37;
/// The TensorRT profiles' limits: rows per call and children per row.
pub const MAX_ROWS: usize = 4096;
pub const MAX_KIDS: usize = 512;
/// Children over a whole tier-2 call (flattened).
pub const MAX_TOTAL_KIDS: usize = 1 << 19;
const CELLS: usize = crate::map::NUM_CELLS;

/// Runner profile (ns, of all runners): merging rows, inside the two
/// `Session::run`s, splitting the outputs; the tier-1 part of the runs;
/// calls; rows; the tier-2 inputs' assembly (kid indices, trunks) and
/// the tier-2 `Session::run` alone.
pub static RUN_PROF: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Runner calls by size: tier-1 rows, tier-2 rows, tier-2 kids (flattened),
/// each in power-of-two buckets (bucket `b` > 0 holds sizes in
/// `[2^(b-1), 2^b)`; bucket 0 is empty calls).
const HIST_B: usize = 21;
pub static CALL_HIST: [[AtomicU64; HIST_B]; 3] =
    [const { [const { AtomicU64::new(0) }; HIST_B] }; 3];

fn hist_add(which: usize, x: usize) {
    let b = (usize::BITS - x.leading_zeros()) as usize;
    CALL_HIST[which][b.min(HIST_B - 1)].fetch_add(1, Relaxed);
}

/// The runner's totals since the process started (2026-11-01, for the cheap player's GPU use): calls/s,
/// rows/call, the runner's busy share of `secs` (wall), its tier-1 session share, and calls by size.
pub fn runner_report(secs: f64) -> String {
    let rp: Vec<f64> = RUN_PROF.iter().map(|x| x.load(Relaxed) as f64).collect();
    if rp[4] == 0.0 {
        return "runner: no calls".into();
    }
    let pf: Vec<u64> = PIPE_FIRES.iter().map(|x| x.load(Relaxed)).collect();
    let pipe = if pipe_on() {
        format!(
            "; pipe fires: gpu-idle {} wave {} cap {} full {}; target {}",
            pf[0],
            pf[1],
            pf[2],
            pf[3],
            match pipe_rows() {
                0 => format!("adaptive (last wave {})", PIPE_WAVE.load(Relaxed)),
                r => r.to_string(),
            }
        )
    } else {
        String::new()
    };
    let ms = |i: usize| 1e-3 * rp[i] / 1e6 * 1e3 / rp[4];
    format!(
        "runner: {:.0} calls/s, {:.0} rows/call, {:.2} ms/call, busy {:.0}% of wall (tier 1 {:.0}%); per call ms: collect {:.3}, tier 1 {:.3}, tier-2 prep {:.3}, tier-2 run {:.3}, tier-2 rest {:.3}, unpack+send {:.3}{}; calls {}",
        rp[4] / secs,
        rp[5] / rp[4],
        1e-6 * rp[1] / rp[4],
        100.0 * rp[1] / (secs * 1e9),
        100.0 * rp[3] / (secs * 1e9),
        ms(0),
        ms(3),
        ms(6),
        ms(7),
        ms(1) - ms(3) - ms(6) - ms(7),
        ms(2),
        {
            let g: Vec<f64> = GRAPH_PROF.iter().map(|x| x.load(Relaxed) as f64).collect();
            let c: Vec<f64> = CG_CALLS.iter().map(|x| x.load(Relaxed) as f64).collect();
            if c[0] + c[1] > 0.0 {
                format!(
                    "{}; graph ms/replay: tier 1 in {:.3} run {:.3} out {:.3}, tier 2 in {:.3} run {:.3} out {:.3}",
                    cg_report(),
                    g[0] / 1e6 / c[0].max(1.0),
                    g[1] / 1e6 / c[0].max(1.0),
                    g[2] / 1e6 / c[0].max(1.0),
                    g[3] / 1e6 / c[1].max(1.0),
                    g[4] / 1e6 / c[1].max(1.0),
                    g[5] / 1e6 / c[1].max(1.0)
                )
            } else {
                cg_report()
            }
        },
        call_hist_report(&[])
    ) + &pipe
}

/// [`CALL_HIST`] now, for [`call_hist_report`]'s baseline.
pub fn call_hist_snapshot() -> Vec<u64> {
    CALL_HIST
        .iter()
        .flat_map(|h| h.iter().map(|x| x.load(Relaxed)))
        .collect()
}

/// Calls by size since `since` (a [`call_hist_snapshot`]): per kind, the
/// share of calls in each bucket, as `<upper bound>:<percent>`.
pub fn call_hist_report(since: &[u64]) -> String {
    let now = call_hist_snapshot();
    let names = ["tier-1 rows", "tier-2 rows", "tier-2 kids"];
    let mut out = Vec::new();
    for (k, name) in names.iter().enumerate() {
        let d: Vec<u64> = (0..HIST_B)
            .map(|b| now[k * HIST_B + b] - since.get(k * HIST_B + b).copied().unwrap_or(0))
            .collect();
        let tot: u64 = d.iter().sum();
        if tot == 0 {
            continue;
        }
        let parts: Vec<String> = d
            .iter()
            .enumerate()
            .filter(|(_, &x)| 100 * x >= tot)
            .map(|(b, &x)| {
                let hi = if b == 0 { 0 } else { (1usize << b) - 1 };
                format!("<={hi}:{:.0}%", 100.0 * x as f64 / tot as f64)
            })
            .collect();
        out.push(format!("{name} {}", parts.join(" ")));
    }
    out.join("; ")
}

fn push_view(v: &View, idx: &mut Vec<i32>, scal: &mut Vec<f32>) {
    let mut act = Vec::with_capacity(MAX_ACTIVE);
    let mut sc = [0f32; N_SCALARS];
    v.features(&mut act, &mut sc);
    push_act(&act, &sc, idx, scal);
}

fn push_act(act: &[u16], sc: &[f32; N_SCALARS], idx: &mut Vec<i32>, scal: &mut Vec<f32>) {
    for i in 0..MAX_ACTIVE {
        idx.push(act.get(i).map_or(SPARSE_DIM as i32, |&x| i32::from(x)));
    }
    scal.extend_from_slice(sc);
}

/// Tier-1 value rows for `states` (the CPU side of a value batch; the GPU-free throughput bench, 2026-11-03).
pub(crate) fn encode_value_rows(
    states: &[&StepState],
    lview: bool,
    idx: &mut Vec<i32>,
    scal: &mut Vec<f32>,
) {
    for s in states {
        if lview {
            push_lview(s, false, idx, scal);
        } else {
            push_view(&s.view(), idx, scal);
        }
    }
}

/// A lattice node's (or turn start's) features in the lattice view.
fn push_lview(s: &StepState, lview_v2: bool, idx: &mut Vec<i32>, scal: &mut Vec<f32>) {
    let mut act = Vec::with_capacity(MAX_ACTIVE);
    let mut sc = [0f32; N_SCALARS];
    node_features_ver(s, lview_v2, &mut act, &mut sc);
    push_act(&act, &sc, idx, scal);
}

/// Where a tier-2 row's trunk image comes from.
enum TrunkSrc {
    Given(Trunk),
    /// Tier-1 row `i` of the same batch.
    Row(usize),
}

#[derive(Default)]
struct Batch {
    /// Tier-1 rows: turn starts.
    ridx: Vec<i32>,
    rscal: Vec<f32>,
    n1: usize,
    /// Tier-2 rows: trunk, node, kids.
    trunk: Vec<TrunkSrc>,
    nidx: Vec<i32>,
    nscal: Vec<f32>,
    kids: Vec<Vec<i32>>,
    /// Output slots per cell (37 for the steps-view nets, `lview::NET_SLOTS`
    /// for lattice-view ones).
    slots: usize,
}

impl Batch {
    fn rows(&self) -> usize {
        self.n1 + self.kids.len()
    }

    fn append(&mut self, o: Batch) {
        let off = self.n1;
        self.ridx.extend(o.ridx);
        self.rscal.extend(o.rscal);
        self.n1 += o.n1;
        self.trunk.extend(o.trunk.into_iter().map(|t| match t {
            TrunkSrc::Row(i) => TrunkSrc::Row(i + off),
            g => g,
        }));
        self.nidx.extend(o.nidx);
        self.nscal.extend(o.nscal);
        self.kids.extend(o.kids);
        if self.slots == 0 {
            self.slots = o.slots;
        }
    }
}

/// Per tier-1 row (value, trunk image); per tier-2 row (logits, values,
/// node value).
#[derive(Default)]
struct Outs {
    v1: Vec<f32>,
    h: Vec<Trunk>,
    logit: Vec<Vec<f32>>,
    value: Vec<Vec<f32>>,
    v2: Vec<f32>,
    /// Per tier-2 row (NaN when the net has no energy output).
    energy: Vec<f32>,
}

struct Job {
    batch: Batch,
    tx: std::sync::mpsc::SyncSender<Result<Outs>>,
}

#[derive(Default)]
struct Queue {
    q: Mutex<std::collections::VecDeque<Job>>,
    cv: std::sync::Condvar,
    closed: std::sync::atomic::AtomicBool,
    /// `LATTICE_PIPE`: calls running now (all sessions).
    busy: std::sync::atomic::AtomicUsize,
    /// `LATTICE_PIPE`: EWMA (x16) of the rows enqueued while one call ran -- the steady-state wave.
    wave16: AtomicU64,
    /// Rows ever enqueued.
    enq_rows: AtomicU64,
    /// Runner sessions sharing the queue.
    sessions: std::sync::atomic::AtomicUsize,
}

/// `LATTICE_PIPE` (default ON since 2026-11-04 03:25: in-process flip vs the old wait-for-1024 policy, adaptive per-session
/// wave +5.0%, fixed 256 +2.8%, 128 +0.4%, A/A 0.999; `LATTICE_PIPE=0` restores the old policy) (2026-11-04, user: batching should never wait beyond the first batches; pick a size successive
/// waves always fill): a session fires as soon as no other call is running (the GPU would otherwise idle); while
/// one is, it gathers up to the steady-state wave (`LATTICE_PIPE_ROWS`, or adaptively the rows that had queued when
/// the GPU last went idle), with `LATTICE_PIPE_CAP_US` (1500) as a safety cap. Off: wait up to `LATTICE_WAIT_US`
/// for `LATTICE_MIN_ROWS`.
fn pipe_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *V.get_or_init(|| std::env::var("LATTICE_PIPE").map_or(true, |v| v != "0"));
    // `LATTICE_FLIP_WHAT=pipe`: the pipeline in arm 1 only
    on && (!crate::lattice::flip_applies("pipe") || crate::lattice::flip_arm() == 1)
}

fn pipe_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LATTICE_PIPE_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

fn pipe_cap() -> std::time::Duration {
    static V: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    let (a, b) = *V.get_or_init(|| {
        let f = |k: &str, d: u64| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let a = f("LATTICE_PIPE_CAP_US", 1500);
        (a, f("LATTICE_PIPE_CAP2_US", a))
    });
    // `LATTICE_FLIP_WHAT=cap`: arm 1 uses LATTICE_PIPE_CAP2_US
    let flip = crate::lattice::flip_applies("cap") && crate::lattice::flip_arm() == 1;
    std::time::Duration::from_micros(if flip { b } else { a })
}

/// `LATTICE_PIPE_SCALE` (1.0): multiplies the adaptive wave target; `LATTICE_FLIP_WHAT=scale` applies
/// `LATTICE_PIPE_SCALE2` in arm 1.
fn pipe_scale() -> f64 {
    static V: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
    let (a, b) = *V.get_or_init(|| {
        let f = |k: &str, d: f64| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let a = f("LATTICE_PIPE_SCALE", 1.0);
        (a, f("LATTICE_PIPE_SCALE2", a))
    });
    if crate::lattice::flip_applies("scale") && crate::lattice::flip_arm() == 1 {
        b
    } else {
        a
    }
}

/// Tier-1 rows by source (2026-11-04): values asked for, trunk rows for expansions without a trunk, expansion
/// requests without a trunk, submits.
pub static T1_SRC: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `LATTICE_PIPE` fires: [GPU idle, wave reached, cap, full].
pub static PIPE_FIRES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The adaptive wave (rows), for the report.
pub static PIPE_WAVE: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static PROBE_LVIEW_V2: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_probe_lview_v2(v: bool) {
    PROBE_LVIEW_V2.with(|c| c.set(Some(v)));
}

/// Probe whether `eval` uses `lview_v2` features (from `LATTICE_LVIEW_V2=1`/`0`
/// env override, or `OrtLatticeEval`'s per-model `meta.json` / `lattice.json`).
/// Returns `None` if an evaluator wrapper swallowed the zero-row probe.
pub fn eval_lview_v2_opt(eval: &dyn LatticeEval) -> Option<bool> {
    if let Ok(v) = env::var("LATTICE_LVIEW_V2") {
        return Some(v == "1" || v.eq_ignore_ascii_case("true"));
    }
    PROBE_LVIEW_V2.with(|c| c.set(None));
    let _ = eval.submit(&[], &[]);
    PROBE_LVIEW_V2.with(|c| c.take())
}

/// Whether `eval` uses `lview_v2` features (defaults to `false` if unanswered).
pub fn eval_lview_v2(eval: &dyn LatticeEval) -> bool {
    eval_lview_v2_opt(eval).unwrap_or(false)
}

pub struct OrtLatticeEval {
    queue: Arc<Queue>,
    runners: Vec<JoinHandle<()>>,
    /// If positive (lattice.json `value_prior_tau`), the children's prior
    /// logits are their values over this temperature: the prior head is not
    /// used.
    value_prior_tau: f32,
    /// lattice.json `prior_temp` (default 1): the prior logits are divided
    /// by it (> 1 flattens the search's priors).
    prior_temp: f32,
    /// lattice.json `lview`: the net reads [`crate::lview`] features and has
    /// `lview::NET_SLOTS` output slots per cell.
    lview: bool,
    /// `meta.json` / `lattice.json` `lview_v2` (default `false`): per-model
    /// V2 lattice-view encoding so V1 champions and V2 candidates coexist in
    /// the same gate match process.
    lview_v2: bool,
    cache: Option<Arc<T2Cache>>,
}

impl Drop for OrtLatticeEval {
    fn drop(&mut self) {
        self.queue
            .closed
            .store(true, std::sync::atomic::Ordering::Release);
        self.queue.cv.notify_all();
        for h in self.runners.drain(..) {
            let _ = h.join();
        }
    }
}

/// `gather`: `tier2.onnx` takes the call's distinct trunk images (`hs`) and
/// each row's index into them (`hidx`) rather than an image per row (`h`;
/// nets exported before 2026-10-05).
fn run_batch(
    s1: &mut Session,
    s2: &mut Session,
    mut g: Option<&mut Graphs>,
    c: usize,
    gather: bool,
    b: Batch,
) -> Result<Outs> {
    use ort::value::Tensor;
    let e = |e: ort::Error| anyhow::anyhow!("{e}");
    let hw = c * CELLS;
    let mut out = Outs::default();
    let t0 = std::time::Instant::now();
    if b.n1 > 0 {
        anyhow::ensure!(b.n1 <= MAX_ROWS, "tier-1 batch {} over the profile", b.n1);
        let graphed = match g.as_mut() {
            Some(gr) => gr.tier1(b.n1, &b.ridx, &b.rscal)?,
            None => None,
        };
        if let Some((v1, h)) = graphed {
            CG_CALLS[0].fetch_add(1, Relaxed);
            out.v1 = v1;
            out.h = h.chunks(hw).map(Trunk::from).collect();
        } else {
            if g.is_some() {
                CG_CALLS[2].fetch_add(1, Relaxed);
            }
            let n1 = b.n1 as i64;
            let outs = s1
            .run(ort::inputs![
                "ridx" => Tensor::from_array((vec![n1, MAX_ACTIVE as i64], b.ridx)).map_err(e)?,
                "rscal" => Tensor::from_array((vec![n1, N_SCALARS as i64], b.rscal)).map_err(e)?,
            ])
            .map_err(e)?;
            let (_, v1) = outs["v1"].try_extract_tensor::<f32>().map_err(e)?;
            let (_, h) = outs["h"].try_extract_tensor::<f16>().map_err(e)?;
            anyhow::ensure!(
                h.len() == b.n1 * hw,
                "tier1 h has {} values, expected {}",
                h.len(),
                b.n1 * hw
            );
            out.v1 = v1.to_vec();
            out.h = h.chunks(hw).map(Trunk::from).collect();
        }
    }
    RUN_PROF[3].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    let n2 = b.kids.len();
    if n2 > 0 {
        let t_prep = std::time::Instant::now();
        // Children flattened over the batch: row * 49*37 + cell * 37 + slot.
        let per_row = (CELLS * if b.slots > 0 { b.slots } else { SLOTS }) as i32;
        let kid: Vec<i32> = b
            .kids
            .iter()
            .enumerate()
            .flat_map(|(i, ks)| ks.iter().map(move |&x| i as i32 * per_row + x))
            .collect();
        anyhow::ensure!(
            n2 <= MAX_ROWS && kid.len() <= MAX_TOTAL_KIDS,
            "tier-2 batch {n2} rows, {} kids over the profile",
            kid.len()
        );
        let t = kid.len().max(1);
        let kid = if kid.is_empty() { vec![0] } else { kid };
        let (n, a, sc) = (n2 as i64, MAX_ACTIVE as i64, N_SCALARS as i64);
        let mut h = Vec::with_capacity(if gather { 64 * hw } else { n2 * hw });
        let mut hidx: Vec<i32> = Vec::with_capacity(n2);
        if gather {
            // One image per distinct trunk: a given trunk by its allocation
            // (a lattice hands the same one to all its expansions), a
            // computed one by its tier-1 row.
            let mut seen: HashMap<(bool, usize), i32> = HashMap::new();
            for tr in &b.trunk {
                let (key, img): ((bool, usize), &[f16]) = match tr {
                    TrunkSrc::Given(x) => ((false, x.as_ptr() as usize), x),
                    TrunkSrc::Row(i) => ((true, *i), &out.h[*i]),
                };
                let u = *seen.entry(key).or_insert_with(|| {
                    h.extend_from_slice(img);
                    (h.len() / hw - 1) as i32
                });
                hidx.push(u);
            }
        } else {
            for tr in &b.trunk {
                match tr {
                    TrunkSrc::Given(x) => h.extend_from_slice(x),
                    TrunkSrc::Row(i) => h.extend_from_slice(&out.h[*i]),
                }
            }
        }
        let nh = (h.len() / hw) as i64;
        if gather {
            dump_t2(nh as usize, c, &h, &hidx, &b.nidx, &b.nscal, &kid);
        }
        RUN_PROF[6].fetch_add(t_prep.elapsed().as_nanos() as u64, Relaxed);
        let t_run = std::time::Instant::now();
        let graphed = match g.as_mut() {
            Some(gr) if gather => gr.tier2(n2, &h, &hidx, &b.nidx, &b.nscal, &kid)?,
            _ => None,
        };
        let (logit, value, v2, energy) = if let Some(x) = graphed {
            CG_CALLS[1].fetch_add(1, Relaxed);
            x
        } else {
            if g.is_some() {
                CG_CALLS[3].fetch_add(1, Relaxed);
            }
            let outs = if gather {
                s2.run(ort::inputs![
                    "hs" => Tensor::from_array((vec![nh, c as i64, crate::map::N as i64, crate::map::N as i64], h)).map_err(e)?,
                    "hidx" => Tensor::from_array((vec![n], hidx)).map_err(e)?,
                    "nidx" => Tensor::from_array((vec![n, a], b.nidx)).map_err(e)?,
                    "nscal" => Tensor::from_array((vec![n, sc], b.nscal)).map_err(e)?,
                    "kid" => Tensor::from_array((vec![t as i64], kid)).map_err(e)?,
                ])
            } else {
                s2.run(ort::inputs![
                    "h" => Tensor::from_array((vec![n, c as i64, crate::map::N as i64, crate::map::N as i64], h)).map_err(e)?,
                    "nidx" => Tensor::from_array((vec![n, a], b.nidx)).map_err(e)?,
                    "nscal" => Tensor::from_array((vec![n, sc], b.nscal)).map_err(e)?,
                    "kid" => Tensor::from_array((vec![t as i64], kid)).map_err(e)?,
                ])
            }
            .map_err(e)?;
            let get = |name: &str| -> Result<Vec<f32>> {
                let (_, v) = outs[name].try_extract_tensor::<f32>().map_err(e)?;
                Ok(v.to_vec())
            };
            let (logit, value, v2) = (get("logit")?, get("value")?, get("v2")?);
            let energy = if outs.contains_key("energy") {
                get("energy")?
            } else {
                vec![f32::NAN; v2.len()]
            };
            (logit, value, v2, energy)
        };
        RUN_PROF[7].fetch_add(t_run.elapsed().as_nanos() as u64, Relaxed);
        let per = |x: &[f32]| -> Vec<Vec<f32>> {
            let mut at = 0;
            b.kids
                .iter()
                .map(|ks| {
                    let r = x[at..at + ks.len()].to_vec();
                    at += ks.len();
                    r
                })
                .collect()
        };
        out.energy = energy;
        out.logit = per(&logit);
        out.value = per(&value);
        out.v2 = v2;
    }
    RUN_PROF[1].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    Ok(out)
}

static DUMPED: AtomicU64 = AtomicU64::new(0);

/// `LATTICE_DUMP_T2=dir`: every `LATTICE_DUMP_EVERY`th (default 50) tier-2
/// call's inputs, up to `LATTICE_DUMP_MAX` (default 300) calls, as
/// `dir/call<i>.bin`: u64 [U, C, rows, kids], then hs (f16), hidx (i32),
/// nidx (i32), nscal (f32) and kid (i32), little-endian. For checking a
/// net's numerics (an INT8 engine against fp16) on real calls.
fn dump_t2(u: usize, c: usize, hs: &[f16], hidx: &[i32], nidx: &[i32], nscal: &[f32], kid: &[i32]) {
    let Ok(dir) = std::env::var("LATTICE_DUMP_T2") else {
        return;
    };
    let env = |k: &str, d: u64| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let i = DUMPED.fetch_add(1, Relaxed);
    let every = env("LATTICE_DUMP_EVERY", 50).max(1);
    if i % every != 0 || i / every >= env("LATTICE_DUMP_MAX", 300) {
        return;
    }
    let mut buf: Vec<u8> = Vec::new();
    for x in [u, c, hidx.len(), kid.len()] {
        buf.extend_from_slice(&(x as u64).to_le_bytes());
    }
    buf.extend(hs.iter().flat_map(|x| x.to_bits().to_le_bytes()));
    buf.extend(hidx.iter().flat_map(|x| x.to_le_bytes()));
    buf.extend(nidx.iter().flat_map(|x| x.to_le_bytes()));
    buf.extend(nscal.iter().flat_map(|x| x.to_le_bytes()));
    buf.extend(kid.iter().flat_map(|x| x.to_le_bytes()));
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(Path::new(&dir).join(format!("call{}.bin", i / every)), buf);
}

/// The CUDA runtime entry points the graph path needs, from the `libcudart`
/// ORT already loaded.
struct Cuda {
    _lib: libloading::Library,
    memcpy_async: unsafe extern "C" fn(*mut u8, *const u8, usize, i32, *mut u8) -> i32,
    stream_sync: unsafe extern "C" fn(*mut u8) -> i32,
    /// This runner's non-blocking stream: copies must not serialize against
    /// ORT's streams or the other runners'.
    stream: *mut u8,
    /// Pinned staging (2026-11-01; `LATTICE_PINNED=0` turns it off): copies from pageable `Vec`s are staged by the
    /// driver and ran ~8x slower than t1sweep's under load (tier-1 copy-out 0.52 ms for ~60 rows). Inputs are
    /// memcpy'd into `pin_in` and DMA'd from there; outputs DMA'd into `pin_out` and memcpy'd out at `sync`.
    pin_in: *mut u8,
    pin_out: *mut u8,
    pin_cap: usize,
    in_off: std::cell::Cell<usize>,
    out_off: std::cell::Cell<usize>,
    /// Outputs staged in `pin_out` awaiting `sync`: (destination, offset, bytes).
    pend: std::cell::RefCell<Vec<(usize, usize, usize)>>,
}

// SAFETY: the stream handle is usable from any thread; one runner owns it.
unsafe impl Send for Cuda {}

impl Cuda {
    fn load() -> Result<Self> {
        type StreamCreate = unsafe extern "C" fn(*mut *mut u8, u32) -> i32;
        // SAFETY: loading the CUDA runtime and resolving documented symbols
        // with their documented signatures.
        unsafe {
            let lib = libloading::Library::new("libcudart.so.12")
                .or_else(|_| libloading::Library::new("libcudart.so.13"))?;
            let memcpy_async =
                *lib.get::<unsafe extern "C" fn(*mut u8, *const u8, usize, i32, *mut u8) -> i32>(
                    b"cudaMemcpyAsync\0",
                )?;
            let stream_sync =
                *lib.get::<unsafe extern "C" fn(*mut u8) -> i32>(b"cudaStreamSynchronize\0")?;
            let create = *lib.get::<StreamCreate>(b"cudaStreamCreateWithFlags\0")?;
            let mut stream: *mut u8 = std::ptr::null_mut();
            // cudaStreamNonBlocking = 1
            let rc = create(&mut stream, 1);
            anyhow::ensure!(rc == 0, "cudaStreamCreateWithFlags failed: {rc}");
            let pinned = std::env::var("LATTICE_PINNED").map_or(true, |v| v != "0");
            let (mut pin_in, mut pin_out, mut pin_cap) =
                (std::ptr::null_mut(), std::ptr::null_mut(), 0usize);
            if pinned {
                let host_alloc = *lib
                    .get::<unsafe extern "C" fn(*mut *mut u8, usize, u32) -> i32>(
                        b"cudaHostAlloc\0",
                    )?;
                let cap = 32usize << 20;
                // cudaHostAllocDefault = 0
                if host_alloc(&mut pin_in, cap, 0) == 0 && host_alloc(&mut pin_out, cap, 0) == 0 {
                    pin_cap = cap;
                }
            }
            Ok(Cuda {
                _lib: lib,
                memcpy_async,
                stream_sync,
                stream,
                pin_in,
                pin_out,
                pin_cap,
                in_off: std::cell::Cell::new(0),
                out_off: std::cell::Cell::new(0),
                pend: std::cell::RefCell::new(Vec::new()),
            })
        }
    }

    /// Queue a host -> device copy of `src` to device address `dst`.
    fn h2d<T>(&self, dst: usize, src: &[T]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let n = std::mem::size_of_val(src);
        let off = self.in_off.get();
        let rc = if self.pin_cap > 0 && off + n <= self.pin_cap {
            // SAFETY: `pin_in` holds `pin_cap` bytes; [off, off + n) is unused until `sync` resets the offsets.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, self.pin_in.add(off), n);
                self.in_off.set((off + n + 255) & !255);
                (self.memcpy_async)(dst as *mut u8, self.pin_in.add(off), n, 1, self.stream)
            }
        } else {
            // SAFETY: `dst` is a bound buffer at least this long (the caller
            // checked the bucket), `src` lives until `sync`.
            unsafe {
                (self.memcpy_async)(dst as *mut u8, src.as_ptr() as *const u8, n, 1, self.stream)
            }
        };
        anyhow::ensure!(rc == 0, "cudaMemcpyAsync (to device) failed: {rc}");
        Ok(())
    }

    /// Queue a device -> host copy into `dst` from device address `src`.
    fn d2h<T>(&self, dst: &mut [T], src: usize) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let n = std::mem::size_of_val(dst);
        let off = self.out_off.get();
        let rc = if self.pin_cap > 0 && off + n <= self.pin_cap {
            self.out_off.set((off + n + 255) & !255);
            self.pend
                .borrow_mut()
                .push((dst.as_mut_ptr() as usize, off, n));
            // SAFETY: as `h2d`; `dst` is written at `sync`, before the caller reads it.
            unsafe {
                (self.memcpy_async)(self.pin_out.add(off), src as *const u8, n, 2, self.stream)
            }
        } else {
            // SAFETY: as `h2d`.
            unsafe {
                (self.memcpy_async)(
                    dst.as_mut_ptr() as *mut u8,
                    src as *const u8,
                    n,
                    2,
                    self.stream,
                )
            }
        };
        anyhow::ensure!(rc == 0, "cudaMemcpyAsync (to host) failed: {rc}");
        Ok(())
    }

    /// Wait for this runner's queued copies.
    fn sync(&self) -> Result<()> {
        // SAFETY: our own stream.
        let rc = unsafe { (self.stream_sync)(self.stream) };
        anyhow::ensure!(rc == 0, "cudaStreamSynchronize failed: {rc}");
        for (dst, off, n) in self.pend.borrow_mut().drain(..) {
            // SAFETY: the copy into `pin_out` completed (synchronized above); `dst` is the caller's live buffer
            // passed to `d2h` in this same phase.
            unsafe { std::ptr::copy_nonoverlapping(self.pin_out.add(off), dst as *mut u8, n) };
        }
        self.in_off.set(0);
        self.out_off.set(0);
        Ok(())
    }
}

/// One captured CUDA graph: a session (TensorRT keeps one graph per
/// session) replaying a fixed shape, its inputs and outputs bound at fixed
/// device addresses (`dev`: name -> address).
struct Graph {
    /// Tier 1: rows. Tier 2: rows, kids (flattened), distinct trunks.
    rows: usize,
    kids: usize,
    trunks: usize,
    sess: Session,
    bind: ort::session::IoBinding,
    dev: HashMap<&'static str, usize>,
    /// The input tensors (the binding only refers to them).
    _keep: Vec<ort::value::DynValue>,
}

impl Graph {
    fn run(&mut self) -> Result<()> {
        let e = |e: ort::Error| anyhow::anyhow!("{e}");
        drop(self.sess.run_binding(&self.bind).map_err(e)?);
        self.bind.synchronize_outputs().map_err(e)
    }
}

/// `LATTICE_ONE_STREAM=1` (2026-11-04): the graph sessions run on the runner's copy stream, so a call's input
/// copies are ordered before its replay without a host sync (one fewer GPU round trip per tier).
fn one_stream() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LATTICE_ONE_STREAM").is_ok_and(|v| v == "1"))
}

/// CUDA-graph replays for the lattice nets (`LATTICE_CUDA_GRAPH=1`;
/// TensorRT, trunk-gather nets): one graph per row-count bucket and tier.
/// A call goes to the smallest bucket it fits, its real rows copied over
/// the bucket's buffers; the rows past them keep an earlier call's (valid)
/// inputs, and their outputs are not read. Calls no bucket fits use the
/// plain sessions. Replays skip the per-kernel launch cost that dominates
/// small calls (2026-10-14: 16 rows 3.05 -> 1.08 ms, 128 rows 4.42 -> 2.44
/// ms, copies included).
struct Graphs {
    cuda: Cuda,
    g1: Vec<Graph>,
    g2: Vec<Graph>,
    c: usize,
    _alloc: ort::memory::Allocator,
}

/// `LATTICE_CG1` / `LATTICE_CG2`: the buckets' row counts (comma-separated;
/// tier 1 16..256, tier 2 16..1024: self-play's tier-2 calls run to ~1000
/// rows, its tier-1 calls under 64); `LATTICE_CG_KIDS`: tier-2 kids per
/// bucket row (default 48).
fn cg_buckets(var: &str) -> Vec<usize> {
    std::env::var(var)
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| {
            if var == "LATTICE_CG2" {
                vec![16, 32, 64, 128, 256, 512, 1024]
            } else {
                vec![16, 32, 64, 128, 256]
            }
        })
}

fn cg_kids_per_row() -> usize {
    std::env::var("LATTICE_CG_KIDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(48)
}

pub fn cuda_graph_on() -> bool {
    std::env::var("LATTICE_CUDA_GRAPH").is_ok_and(|v| v == "1")
}

/// Tier-2 expansions by what the net reads: the turn start's features (its
/// trunk image), the node's features and the children's output slots. The
/// tier-2 phase searches each turn start more than once, each time in a
/// fresh lattice, so the same nodes come up again; a hit skips the net and
/// returns the same outputs. Two generations per shard, each an arena of
/// floats reused in place (no allocation per entry): lookups read both; when
/// the new one fills, it replaces the old. With priors from the values
/// (`value_prior_tau` > 0) only the values are kept. `LATTICE_T2_CACHE_MB`
/// (lattice-gen `--t2-cache-mb`; 0 or unset: off).
struct T2Cache {
    shards: Vec<Mutex<CacheShard>>,
    /// Floats per shard per generation.
    cap: usize,
}

#[derive(Default)]
struct CacheShard {
    new: CacheGen,
    old: CacheGen,
}

/// Entries at (offset, kids) in `arena`: value, energy, the kids' values,
/// then their logits unless derived from the values.
#[derive(Default)]
struct CacheGen {
    map: HashMap<u128, (u32, u32)>,
    arena: Vec<f32>,
}

/// Whether the cache is in use: lattice-gen turns it on for the tier-2
/// phase only (self-play's lattices never expand a node twice).
pub static T2_CACHE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Cache lookups, hits, inserts, generation turnovers (every [`T2Cache`]).
pub static T2_CACHE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

const CACHE_SHARDS: usize = 64;

impl T2Cache {
    fn from_env() -> Option<Arc<Self>> {
        let mb: usize = std::env::var("LATTICE_T2_CACHE_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        // ~80% of the budget is arenas (two per shard), the rest the maps'
        // slots (~30 bytes an entry, ~1/6 of an entry's floats).
        (mb > 0).then(|| {
            Arc::new(T2Cache {
                shards: (0..CACHE_SHARDS).map(|_| Mutex::default()).collect(),
                cap: ((mb << 20) * 4 / 5 / 4 / 2 / CACHE_SHARDS).min(u32::MAX as usize),
            })
        })
    }

    fn shard(&self, k: u128) -> std::sync::MutexGuard<'_, CacheShard> {
        self.shards[(k as usize) % CACHE_SHARDS]
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// `tau`: the evaluator's `value_prior_tau` (logits are values / tau).
    fn get(&self, k: u128, tau: f32) -> Option<ExpandOut> {
        T2_CACHE[0].fetch_add(1, Relaxed);
        let g = self.shard(k);
        let (gen, &(at, n)) = [&g.new, &g.old]
            .into_iter()
            .find_map(|x| x.map.get(&k).map(|e| (x, e)))?;
        let (at, n) = (at as usize, n as usize);
        let a = &gen.arena;
        let values = a[at + 2..at + 2 + n].to_vec();
        let logits = if tau > 0.0 {
            values.iter().map(|v| v / tau).collect()
        } else {
            a[at + 2 + n..at + 2 + 2 * n].to_vec()
        };
        let o = ExpandOut {
            logits,
            values,
            value: a[at],
            energy: a[at + 1],
            trunk: None,
        };
        drop(g);
        T2_CACHE[1].fetch_add(1, Relaxed);
        Some(o)
    }

    fn put(&self, k: u128, o: &ExpandOut, tau: f32) {
        let n = o.values.len();
        let len = 2 + if tau > 0.0 { n } else { 2 * n };
        if len > self.cap {
            return;
        }
        let mut g = self.shard(k);
        if g.new.map.contains_key(&k) {
            return;
        }
        if g.new.arena.len() + len > self.cap {
            let g = &mut *g;
            std::mem::swap(&mut g.old, &mut g.new);
            g.new.map.clear();
            g.new.arena.clear();
            T2_CACHE[3].fetch_add(1, Relaxed);
        }
        let new = &mut g.new;
        if new.arena.capacity() == 0 {
            new.arena.reserve_exact(self.cap);
        }
        let at = new.arena.len() as u32;
        new.arena.push(o.value);
        new.arena.push(o.energy);
        new.arena.extend_from_slice(&o.values);
        if tau <= 0.0 {
            new.arena.extend_from_slice(&o.logits);
        }
        new.map.insert(k, (at, n as u32));
        T2_CACHE[2].fetch_add(1, Relaxed);
    }

    fn clear(&self) {
        for s in &self.shards {
            let mut g = s.lock().unwrap_or_else(|p| p.into_inner());
            *g = CacheShard::default();
        }
    }
}

/// A cache key: the turn start's (`fp`, from [`root_fp`]), the node's
/// features and the children's net slots.
fn t2_key(fp: u128, act: &[u16], sc: &[f32; N_SCALARS], kids: &[i32]) -> u128 {
    use std::hash::{BuildHasher, Hash, Hasher};
    let mut lo = foldhash::quality::FixedState::with_seed(0x7432_6361_6368_65).build_hasher();
    let mut hi = foldhash::quality::FixedState::with_seed(0x6c61_7474_6963_65).build_hasher();
    for h in [&mut lo, &mut hi] {
        fp.hash(h);
        act.hash(h);
        for x in sc {
            x.to_bits().hash(h);
        }
        kids.hash(h);
    }
    (u128::from(hi.finish()) << 64) | u128::from(lo.finish())
}

/// A turn start's key part: a hash of the features its trunk reads.
fn root_fp(s: &StepState, lview: bool, lview_v2: bool) -> u128 {
    let (act, sc) = node_feats(s, lview, lview_v2, true);
    t2_key(0, &act, &sc, &[])
}

/// A node's features as the net reads them (`root`: as a tier-1 row).
fn node_feats(
    s: &StepState,
    lview: bool,
    lview_v2: bool,
    root: bool,
) -> (Vec<u16>, [f32; N_SCALARS]) {
    let mut act = Vec::with_capacity(MAX_ACTIVE);
    let mut sc = [0f32; N_SCALARS];
    if lview {
        node_features_ver(s, lview_v2, &mut act, &mut sc);
    } else if root {
        s.view().features(&mut act, &mut sc);
    } else {
        t2_view(s).features(&mut act, &mut sc);
    }
    (act, sc)
}

/// The cache's counters since `base` (a [`T2_CACHE`] snapshot), or "" if no
/// lookups.
pub fn t2_cache_report(base: &[u64; 4]) -> String {
    let d: Vec<u64> = T2_CACHE
        .iter()
        .zip(base)
        .map(|(x, b)| x.load(Relaxed) - b)
        .collect();
    if d[0] == 0 {
        return String::new();
    }
    format!(
        "tier-2 cache: {} lookups, {:.1}% hits, {} stored, {} turnovers",
        d[0],
        100.0 * d[1] as f64 / d[0] as f64,
        d[2],
        d[3]
    )
}

pub fn t2_cache_snapshot() -> [u64; 4] {
    std::array::from_fn(|i| T2_CACHE[i].load(Relaxed))
}

impl Graphs {
    /// Build every bucket's session on one engine per tier (profile 1 row
    /// up to the largest bucket, cached beside the plain engine), bind its
    /// buffers, fill them with valid inputs and capture its graph.
    fn build(dir: &Path, fp16: bool, c: usize) -> Result<Self> {
        use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
        use ort::value::Tensor;
        let e = |e: ort::Error| anyhow::anyhow!("{e}");
        let b1 = cg_buckets("LATTICE_CG1");
        let b2 = cg_buckets("LATTICE_CG2");
        let kpr = cg_kids_per_row();
        let m1 = *b1.iter().max().unwrap_or(&16);
        let m2 = *b2.iter().max().unwrap_or(&16);
        let p1 = |b: usize| format!("ridx:{b}x{MAX_ACTIVE},rscal:{b}x{N_SCALARS}");
        let p2 = |b: usize, t: usize| {
            format!("hs:{b}x{c}x{MAPN}x{MAPN},hidx:{b},nidx:{b}x{MAX_ACTIVE},nscal:{b}x{N_SCALARS},kid:{t}")
        };
        let cuda = Cuda::load()?;
        let one = one_stream();
        let st = one.then_some(cuda.stream as usize);
        let mk1 = || {
            let p = dir.join("tier1.onnx");
            let cache = dir
                .join("tier1_cg.trt_cache")
                .to_string_lossy()
                .into_owned();
            crate::ort_net::build_trt_profile_stream(
                &p,
                fp16,
                &cache,
                &p1(1),
                &p1(m1.min(128)),
                &p1(m1),
                true,
                st,
            )
        };
        let mk2 = || {
            let p = dir.join("tier2.onnx");
            let cache = dir
                .join("tier2_cg.trt_cache")
                .to_string_lossy()
                .into_owned();
            crate::ort_net::build_trt_profile_stream(
                &p,
                fp16,
                &cache,
                &p2(1, 1),
                &p2(m2.min(128), m2.min(128) * kpr),
                &p2(m2, m2 * kpr),
                true,
                st,
            )
        };
        let first = mk1()?;
        let mem = MemoryInfo::new(
            AllocationDevice::CUDA,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .map_err(e)?;
        let alloc = Allocator::new(&first, mem).map_err(e)?;
        let hw = c * CELLS;
        let mut first = Some(first);
        let mut g1 = Vec::new();
        for &b in &b1 {
            let sess = match first.take() {
                Some(s) => s,
                None => mk1()?,
            };
            let mut ridx = Tensor::<i32>::new(&alloc, [b, MAX_ACTIVE]).map_err(e)?;
            let mut rscal = Tensor::<f32>::new(&alloc, [b, N_SCALARS]).map_err(e)?;
            let mut v1 = Tensor::<f32>::new(&alloc, [b]).map_err(e)?;
            let mut h = Tensor::<f16>::new(&alloc, [b, c, crate::map::N, crate::map::N]).map_err(e)?;
            let mut dev = HashMap::new();
            dev.insert("ridx", ridx.data_ptr_mut() as usize);
            dev.insert("rscal", rscal.data_ptr_mut() as usize);
            dev.insert("v1", v1.data_ptr_mut() as usize);
            dev.insert("h", h.data_ptr_mut() as usize);
            cuda.h2d(dev["ridx"], &vec![SPARSE_DIM as i32; b * MAX_ACTIVE])?;
            cuda.h2d(dev["rscal"], &vec![0f32; b * N_SCALARS])?;
            cuda.sync()?;
            let mut bind = sess.create_binding().map_err(e)?;
            bind.bind_input("ridx", &ridx).map_err(e)?;
            bind.bind_input("rscal", &rscal).map_err(e)?;
            bind.bind_output("v1", v1).map_err(e)?;
            bind.bind_output("h", h).map_err(e)?;
            let mut g = Graph {
                rows: b,
                kids: 0,
                trunks: 0,
                sess,
                bind,
                dev,
                _keep: vec![ridx.into_dyn(), rscal.into_dyn()],
            };
            // The first runs are regular; capture happens on a later one.
            for _ in 0..3 {
                g.run()?;
            }
            g1.push(g);
        }
        let mut g2 = Vec::new();
        for &b in &b2 {
            let sess = mk2()?;
            let t = b * kpr;
            let has_energy = sess.outputs().iter().any(|o| o.name() == "energy");
            let mut hs = Tensor::<f16>::new(&alloc, [b, c, crate::map::N, crate::map::N]).map_err(e)?;
            let mut hidx = Tensor::<i32>::new(&alloc, [b]).map_err(e)?;
            let mut nidx = Tensor::<i32>::new(&alloc, [b, MAX_ACTIVE]).map_err(e)?;
            let mut nscal = Tensor::<f32>::new(&alloc, [b, N_SCALARS]).map_err(e)?;
            let mut kid = Tensor::<i32>::new(&alloc, [t]).map_err(e)?;
            let mut logit = Tensor::<f32>::new(&alloc, [t]).map_err(e)?;
            let mut value = Tensor::<f32>::new(&alloc, [t]).map_err(e)?;
            let mut v2 = Tensor::<f32>::new(&alloc, [b]).map_err(e)?;
            let mut dev = HashMap::new();
            dev.insert("hs", hs.data_ptr_mut() as usize);
            dev.insert("hidx", hidx.data_ptr_mut() as usize);
            dev.insert("nidx", nidx.data_ptr_mut() as usize);
            dev.insert("nscal", nscal.data_ptr_mut() as usize);
            dev.insert("kid", kid.data_ptr_mut() as usize);
            dev.insert("logit", logit.data_ptr_mut() as usize);
            dev.insert("value", value.data_ptr_mut() as usize);
            dev.insert("v2", v2.data_ptr_mut() as usize);
            cuda.h2d(dev["hs"], &vec![f16::ZERO; b * hw])?;
            cuda.h2d(dev["hidx"], &vec![0i32; b])?;
            cuda.h2d(dev["nidx"], &vec![SPARSE_DIM as i32; b * MAX_ACTIVE])?;
            cuda.h2d(dev["nscal"], &vec![0f32; b * N_SCALARS])?;
            cuda.h2d(dev["kid"], &vec![0i32; t])?;
            cuda.sync()?;
            let mut bind = sess.create_binding().map_err(e)?;
            bind.bind_input("hs", &hs).map_err(e)?;
            bind.bind_input("hidx", &hidx).map_err(e)?;
            bind.bind_input("nidx", &nidx).map_err(e)?;
            bind.bind_input("nscal", &nscal).map_err(e)?;
            bind.bind_input("kid", &kid).map_err(e)?;
            bind.bind_output("logit", logit).map_err(e)?;
            bind.bind_output("value", value).map_err(e)?;
            bind.bind_output("v2", v2).map_err(e)?;
            if has_energy {
                let mut en = Tensor::<f32>::new(&alloc, [b]).map_err(e)?;
                dev.insert("energy", en.data_ptr_mut() as usize);
                bind.bind_output("energy", en).map_err(e)?;
            }
            let mut g = Graph {
                rows: b,
                kids: t,
                trunks: b,
                sess,
                bind,
                dev,
                _keep: vec![
                    hs.into_dyn(),
                    hidx.into_dyn(),
                    nidx.into_dyn(),
                    nscal.into_dyn(),
                    kid.into_dyn(),
                ],
            };
            for _ in 0..3 {
                g.run()?;
            }
            g2.push(g);
        }
        g1.sort_by_key(|g| g.rows);
        g2.sort_by_key(|g| g.rows);
        Ok(Graphs {
            cuda,
            g1,
            g2,
            c,
            _alloc: alloc,
        })
    }

    /// Tier 1 on the smallest bucket with room for `n1` rows, if any:
    /// (values, trunk images).
    fn tier1(
        &mut self,
        n1: usize,
        ridx: &[i32],
        rscal: &[f32],
    ) -> Result<Option<(Vec<f32>, Vec<f16>)>> {
        let Some(g) = self.g1.iter_mut().find(|g| g.rows >= n1) else {
            return Ok(None);
        };
        let hw = self.c * CELLS;
        let ta = std::time::Instant::now();
        self.cuda.h2d(g.dev["ridx"], ridx)?;
        self.cuda.h2d(g.dev["rscal"], rscal)?;
        if !one_stream() {
            self.cuda.sync()?;
        }
        let tb = std::time::Instant::now();
        g.run()?;
        let tc = std::time::Instant::now();
        let mut v1 = vec![0f32; n1];
        let mut h = vec![f16::ZERO; n1 * hw];
        self.cuda.d2h(&mut v1, g.dev["v1"])?;
        self.cuda.d2h(&mut h, g.dev["h"])?;
        self.cuda.sync()?;
        GRAPH_PROF[0].fetch_add((tb - ta).as_nanos() as u64, Relaxed);
        GRAPH_PROF[1].fetch_add((tc - tb).as_nanos() as u64, Relaxed);
        GRAPH_PROF[2].fetch_add(tc.elapsed().as_nanos() as u64, Relaxed);
        Ok(Some((v1, h)))
    }

    /// Tier 2 on the smallest bucket with room, if any: (logits, values,
    /// node values, energies or NaN).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn tier2(
        &mut self,
        n2: usize,
        hs: &[f16],
        hidx: &[i32],
        nidx: &[i32],
        nscal: &[f32],
        kid: &[i32],
    ) -> Result<Option<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)>> {
        let hw = self.c * CELLS;
        let nh = hs.len() / hw;
        let t = kid.len();
        let Some(g) = self
            .g2
            .iter_mut()
            .find(|g| g.rows >= n2 && g.kids >= t && g.trunks >= nh)
        else {
            return Ok(None);
        };
        let cu = &self.cuda;
        let ta = std::time::Instant::now();
        cu.h2d(g.dev["hs"], hs)?;
        cu.h2d(g.dev["hidx"], hidx)?;
        cu.h2d(g.dev["nidx"], nidx)?;
        cu.h2d(g.dev["nscal"], nscal)?;
        cu.h2d(g.dev["kid"], kid)?;
        if !one_stream() {
            cu.sync()?;
        }
        let tb = std::time::Instant::now();
        g.run()?;
        let tc = std::time::Instant::now();
        let mut logit = vec![0f32; t];
        let mut value = vec![0f32; t];
        let mut v2 = vec![0f32; n2];
        cu.d2h(&mut logit, g.dev["logit"])?;
        cu.d2h(&mut value, g.dev["value"])?;
        cu.d2h(&mut v2, g.dev["v2"])?;
        let energy = match g.dev.get("energy") {
            Some(&p) => {
                let mut en = vec![0f32; n2];
                cu.d2h(&mut en, p)?;
                en
            }
            None => vec![f32::NAN; n2],
        };
        cu.sync()?;
        GRAPH_PROF[3].fetch_add((tb - ta).as_nanos() as u64, Relaxed);
        GRAPH_PROF[4].fetch_add((tc - tb).as_nanos() as u64, Relaxed);
        GRAPH_PROF[5].fetch_add(tc.elapsed().as_nanos() as u64, Relaxed);
        Ok(Some((logit, value, v2, energy)))
    }
}

/// Graph replay phases (ns): tier 1 copy-in+sync, replay (run+sync), copy-out+sync; tier 2 the same.
pub static GRAPH_PROF: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Graph replays served (tier 1, tier 2) and calls that fell back to the
/// plain sessions (tier 1, tier 2).
pub static CG_CALLS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`CG_CALLS`] so far, for status lines (empty with graphs off).
pub fn cg_report() -> String {
    let c: Vec<u64> = CG_CALLS.iter().map(|x| x.load(Relaxed)).collect();
    if c.iter().all(|&x| x == 0) {
        return String::new();
    }
    format!(
        "; CUDA graphs: tier 1 {} replays + {} plain, tier 2 {} + {}",
        c[0], c[2], c[1], c[3]
    )
}

/// Rows a call waits for (`LATTICE_MIN_ROWS`, default 1024) and the
/// longest it waits (`LATTICE_WAIT_US`, default 1500).
fn min_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LATTICE_MIN_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024)
    })
}

fn batch_wait() -> std::time::Duration {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_micros(*V.get_or_init(|| {
        std::env::var("LATTICE_WAIT_US")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1500)
    }))
}

fn runner(
    mut s1: Session,
    mut s2: Session,
    mut graphs: Option<Graphs>,
    c: usize,
    gather: bool,
    q: &Queue,
) {
    loop {
        let mut jobs = Vec::new();
        {
            let mut g = q.q.lock().unwrap_or_else(|p| p.into_inner());
            while g.is_empty() {
                if q.closed.load(std::sync::atomic::Ordering::Acquire) {
                    // TensorRT sessions can abort the process at teardown
                    // (see `ort_net::OrtNet`'s drop): leak the graphs'.
                    std::mem::forget(graphs.take());
                    return;
                }
                g = q.cv.wait(g).unwrap_or_else(|p| p.into_inner());
            }
            let pipe = pipe_on();
            let deadline = std::time::Instant::now() + if pipe { pipe_cap() } else { batch_wait() };
            loop {
                let queued: usize = g.iter().map(|j| j.batch.rows()).sum();
                let now = std::time::Instant::now();
                if pipe {
                    let busy = q.busy.load(std::sync::atomic::Ordering::Acquire);
                    let target = match pipe_rows() {
                        // the rows arriving during one call are shared by the sessions
                        0 => {
                            let per = (q.wave16.load(Relaxed) / 16) as usize
                                / q.sessions.load(Relaxed).max(1);
                            ((per as f64 * pipe_scale()) as usize).max(16)
                        }
                        r => r,
                    };
                    let why = if busy == 0 {
                        // the GPU is idle: fire whatever is here
                        Some(0)
                    } else if queued >= MAX_ROWS {
                        Some(3)
                    } else if queued >= target {
                        Some(1)
                    } else if now >= deadline {
                        Some(2)
                    } else {
                        None
                    };
                    if let Some(i) = why {
                        PIPE_FIRES[i].fetch_add(1, Relaxed);
                        break;
                    }
                } else if queued >= min_rows() || now >= deadline {
                    break;
                }
                g =
                    q.cv.wait_timeout(g, deadline - now)
                        .unwrap_or_else(|p| p.into_inner())
                        .0;
            }
            let (mut t1, mut t2) = (0, 0);
            while let Some(j) = g.front() {
                if !jobs.is_empty()
                    && (t1 + j.batch.n1 > MAX_ROWS || t2 + j.batch.kids.len() > MAX_ROWS)
                {
                    break;
                }
                t1 += j.batch.n1;
                t2 += j.batch.kids.len();
                jobs.push(g.pop_front().expect("front"));
            }
            q.busy.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        let enq0 = q.enq_rows.load(Relaxed);
        let t0 = std::time::Instant::now();
        let sizes: Vec<(usize, usize)> = jobs
            .iter()
            .map(|j| (j.batch.n1, j.batch.kids.len()))
            .collect();
        let mut txs = Vec::with_capacity(jobs.len());
        let mut all = Batch::default();
        for j in jobs {
            txs.push(j.tx);
            all.append(j.batch);
        }
        let rows = all.rows();
        hist_add(0, all.n1);
        hist_add(1, all.kids.len());
        hist_add(2, all.kids.iter().map(Vec::len).sum());
        RUN_PROF[0].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        match run_batch(&mut s1, &mut s2, graphs.as_mut(), c, gather, all) {
            Ok(o) => {
                let t2 = std::time::Instant::now();
                RUN_PROF[4].fetch_add(1, Relaxed);
                RUN_PROF[5].fetch_add(rows as u64, Relaxed);
                let mut v1 = o.v1.into_iter();
                let mut h = o.h.into_iter();
                let mut lg = o.logit.into_iter();
                let mut va = o.value.into_iter();
                let mut v2 = o.v2.into_iter();
                let mut en = o.energy.into_iter();
                for (tx, &(m1, m2)) in txs.iter().zip(&sizes) {
                    let part = Outs {
                        v1: v1.by_ref().take(m1).collect(),
                        h: h.by_ref().take(m1).collect(),
                        logit: lg.by_ref().take(m2).collect(),
                        value: va.by_ref().take(m2).collect(),
                        v2: v2.by_ref().take(m2).collect(),
                        energy: en.by_ref().take(m2).collect(),
                    };
                    let _ = tx.send(Ok(part));
                }
                RUN_PROF[2].fetch_add(t2.elapsed().as_nanos() as u64, Relaxed);
            }
            Err(err) => {
                for tx in txs {
                    let _ = tx.send(Err(anyhow::anyhow!("{err}")));
                }
            }
        }
        // the call is done: a session waiting on a busy GPU may fire now; the rows that arrived during it are the wave
        let wave = q.enq_rows.load(Relaxed).saturating_sub(enq0);
        let w = q.wave16.load(Relaxed);
        let nw = if w == 0 {
            16 * wave
        } else {
            (15 * w + 16 * wave) / 16
        };
        q.wave16.store(nw, Relaxed);
        PIPE_WAVE.store(nw / 16, Relaxed);
        q.busy.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        if pipe_on() {
            q.cv.notify_all();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ModelMeta {
    c_trunk: usize,
    gather: bool,
    value_prior_tau: f32,
    prior_temp: f32,
    lview: bool,
    lview_v2: bool,
}

fn parse_model_meta(dir: &Path) -> Result<ModelMeta> {
    let meta: Value = from_str(&fs::read_to_string(dir.join("lattice.json"))?)?;
    let c_trunk = meta["c_trunk"]
        .as_u64()
        .ok_or_else(|| anyhow!("lattice.json has no c_trunk"))? as usize;
    let gather = meta["trunk_gather"].as_bool().unwrap_or(false);
    let value_prior_tau = meta["value_prior_tau"].as_f64().unwrap_or(0.0) as f32;
    let prior_temp = meta["prior_temp"].as_f64().unwrap_or(1.0) as f32;
    let full_meta: Option<Value> = fs::read_to_string(dir.join("meta.json"))
        .ok()
        .and_then(|s| from_str(&s).ok());
    let lview_v2 = full_meta
        .as_ref()
        .and_then(|m| m["lview_v2"].as_bool())
        .or_else(|| meta["lview_v2"].as_bool())
        .unwrap_or(false);
    let lview = meta["lview"].as_bool().unwrap_or(false)
        || full_meta
            .as_ref()
            .and_then(|m| m["lview"].as_bool())
            .unwrap_or(false)
        || lview_v2;
    Ok(ModelMeta {
        c_trunk,
        gather,
        value_prior_tau,
        prior_temp,
        lview,
        lview_v2,
    })
}

struct PreparedBatch {
    batch: Batch,
    live: Vec<usize>,
    hits: Vec<Option<ExpandOut>>,
    keys: Vec<Option<u128>>,
    computed: Vec<Option<usize>>,
}

fn prepare_batch(
    reqs: &[ExpandReq],
    states: &[&StepState],
    lv: bool,
    lv2: bool,
    value_prior_tau: f32,
    cache: Option<&T2Cache>,
) -> PreparedBatch {
    let mut b = Batch::default();
    b.slots = if lv { NET_SLOTS } else { SLOTS };
    // Tier-1 rows: the values asked for, then each turn start an
    // expansion needs a trunk for (once per turn start).
    let live: Vec<usize> = (0..states.len())
        .filter(|&i| !states[i].is_terminal())
        .collect();
    for &i in &live {
        if lv {
            push_lview(states[i], lv2, &mut b.ridx, &mut b.rscal);
        } else {
            push_view(&states[i].view(), &mut b.ridx, &mut b.rscal);
        }
        b.n1 += 1;
    }
    T1_SRC[0].fetch_add(b.n1 as u64, Relaxed);
    T1_SRC[3].fetch_add(1, Relaxed);
    let mut root_row: HashMap<*const StepState, usize> = HashMap::new();
    let mut root_key: HashMap<*const StepState, u128> = HashMap::new();
    // Per request a cache hit, or None: its row is in the batch (`keys`
    // parallel to the rows: what to store it under).
    let mut hits: Vec<Option<ExpandOut>> = Vec::with_capacity(reqs.len());
    let mut keys: Vec<Option<u128>> = Vec::new();
    let mut computed = Vec::with_capacity(reqs.len());
    for r in reqs {
        let (act, sc) = node_feats(r.node, lv, lv2, false);
        let kids: Vec<i32> = if lv {
            let st = r.node.stage;
            let ns = NET_SLOTS as i32;
            r.slots
                .iter()
                .map(|&(c, s)| c as i32 * ns + i32::from(net_slot(st, s)))
                .collect()
        } else {
            r.slots
                .iter()
                .map(|&(c, s)| c as i32 * SLOTS as i32 + i32::from(s))
                .collect()
        };
        // Only requests with a trunk: the others want it back.
        let key = match (cache, &r.trunk) {
            (Some(c), Some(_)) => {
                let fp = *root_key
                    .entry(r.root as *const StepState)
                    .or_insert_with(|| root_fp(r.root, lv, lv2));
                let k = t2_key(fp, &act, &sc, &kids);
                if let Some(h) = c.get(k, value_prior_tau) {
                    hits.push(Some(h));
                    continue;
                }
                Some(k)
            }
            _ => None,
        };
        hits.push(None);
        keys.push(key);
        let src = match &r.trunk {
            Some(t) => {
                computed.push(None);
                TrunkSrc::Given(t.clone())
            }
            None => {
                T1_SRC[2].fetch_add(1, Relaxed);
                let row = *root_row
                    .entry(r.root as *const StepState)
                    .or_insert_with(|| {
                        T1_SRC[1].fetch_add(1, Relaxed);
                        if lv {
                            push_lview(r.root, lv2, &mut b.ridx, &mut b.rscal);
                        } else {
                            push_view(&r.root.view(), &mut b.ridx, &mut b.rscal);
                        }
                        b.n1 += 1;
                        b.n1 - 1
                    });
                computed.push(Some(row));
                TrunkSrc::Row(row)
            }
        };
        b.trunk.push(src);
        push_act(&act, &sc, &mut b.nidx, &mut b.nscal);
        b.kids.push(kids);
    }
    PreparedBatch {
        batch: b,
        live,
        hits,
        keys,
        computed,
    }
}

impl OrtLatticeEval {
    /// Whether this loaded model uses `lview_v2` feature encoding.
    pub fn lview_v2(&self) -> bool {
        self.lview_v2
    }

    /// Override lattice.json's tier-2 prior settings: `temp` divides the
    /// prior head's logits (infinite: uniform priors within each variable),
    /// `value_tau` > 0 takes the kids' values over it instead.
    pub fn set_t2_prior(&mut self, temp: Option<f32>, value_tau: Option<f32>) {
        if let Some(t) = temp {
            self.prior_temp = t;
        }
        if let Some(v) = value_tau {
            self.value_prior_tau = v;
        }
        // Cached logits are after the old settings.
        if let Some(c) = &self.cache {
            c.clear();
        }
    }

    /// `dir` holds `tier1.onnx`, `tier2.onnx` and `lattice.json` (plus optional `meta.json`).
    pub fn load(dir: &Path, ep: &str, fp16: bool, runners: usize) -> Result<Self> {
        let ModelMeta {
            c_trunk: c,
            gather,
            value_prior_tau,
            prior_temp,
            lview,
            lview_v2,
        } = parse_model_meta(dir)?;
        let slots = if lview { NET_SLOTS } else { SLOTS };
        let p1 = |b: usize| format!("ridx:{b}x{MAX_ACTIVE},rscal:{b}x{N_SCALARS}");
        // `u`: distinct trunk images (gather nets).
        let p2 = |b: usize, t: usize, u: usize| {
            let h = if gather {
                format!("hs:{u}x{c}x{MAPN}x{MAPN},hidx:{b}")
            } else {
                format!("h:{b}x{c}x{MAPN}x{MAPN}")
            };
            let _ = slots;
            format!("{h},nidx:{b}x{MAX_ACTIVE},nscal:{b}x{N_SCALARS},kid:{t}")
        };
        let build = |name: &str, min: String, opt: String, max: String| -> Result<Session> {
            let p = dir.join(name);
            let cache = p.with_extension("trt_cache").to_string_lossy().into_owned();
            if ep == "trt" {
                // One engine for every shape. The CUDA EP returned wrong
                // values (NaN, or another row's) for some shapes of the
                // one-graph export whose inputs were fine on the CPU EP.
                build_trt_profile(&p, fp16, &cache, &min, &opt, &max)
            } else {
                build_ort(&p, ep, fp16, &cache)
            }
        };
        let queue = Arc::new(Queue::default());
        let mut hs = Vec::new();
        queue.sessions.store(runners.max(1), Relaxed);
        for _ in 0..runners.max(1) {
            let s1 = build("tier1.onnx", p1(1), p1(128), p1(MAX_ROWS))?;
            let s2 = build(
                "tier2.onnx",
                p2(1, 1, 1),
                p2(1024, 32 * 1024, 64),
                p2(MAX_ROWS, MAX_TOTAL_KIDS, MAX_ROWS),
            )?;
            let graphs = if ep == "trt" && gather && cuda_graph_on() {
                Some(Graphs::build(dir, fp16, c)?)
            } else {
                None
            };
            let q = queue.clone();
            hs.push(spawn(move || runner(s1, s2, graphs, c, gather, &q)));
        }
        Ok(OrtLatticeEval {
            queue,
            runners: hs,
            value_prior_tau,
            prior_temp,
            lview,
            lview_v2,
            cache: T2Cache::from_env(),
        })
    }

    /// Queue `batch` for a runner; its results arrive on the receiver.
    fn enqueue(&self, batch: Batch) -> Receiver<Result<Outs>> {
        let (tx, rx) = sync_channel(1);
        {
            let mut g = self.queue.q.lock().unwrap_or_else(|p| p.into_inner());
            self.queue.enq_rows.fetch_add(batch.rows() as u64, Relaxed);
            g.push_back(Job { batch, tx });
        }
        self.queue.cv.notify_all();
        rx
    }
}

impl LatticeEval for OrtLatticeEval {
    fn both(
        &self,
        reqs: &[ExpandReq],
        states: &[&StepState],
    ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
        self.submit(reqs, states)?.wait()
    }

    fn submit(&self, reqs: &[ExpandReq], states: &[&StepState]) -> Result<Pending> {
        PROBE_LVIEW_V2.with(|c| c.set(Some(self.lview_v2)));
        if reqs.is_empty() && states.is_empty() {
            return Ok(Pending::ready(Ok((Vec::new(), Vec::new()))));
        }
        let cache = self.cache.clone().filter(|_| T2_CACHE_ON.load(Relaxed));
        let PreparedBatch {
            batch: b,
            live,
            hits,
            keys,
            computed,
        } = prepare_batch(
            reqs,
            states,
            self.lview,
            self.lview_v2,
            self.value_prior_tau,
            cache.as_deref(),
        );
        let rx = (b.rows() > 0).then(|| self.enqueue(b));
        let n_reqs = keys.len();
        let tau = self.value_prior_tau;
        let temp = self.prior_temp;
        let terminal: Vec<f32> = states.iter().map(|s| s.terminal_value()).collect();
        // (2026-11-09, continuous batching) The receiver is shared with a readiness probe (try_recv), which keeps
        // what it takes for the wait.
        type Slot = (Option<std::sync::mpsc::Receiver<Result<Outs>>>, Option<Result<Outs>>);
        let slot: std::sync::Arc<std::sync::Mutex<Slot>> = std::sync::Arc::new(std::sync::Mutex::new((rx, None)));
        let probe_slot = slot.clone();
        let probe = move || {
            let mut g = probe_slot.lock().unwrap_or_else(|p| p.into_inner());
            if g.1.is_some() {
                return true;
            }
            let got = match &g.0 {
                None => return true,
                Some(rx) => rx.try_recv(),
            };
            match got {
                Ok(o) => {
                    g.1 = Some(o);
                    true
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => false,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => true,
            }
        };
        Ok(Pending::with_probe(move || {
            let (rx, got) = {
                let mut g = slot.lock().unwrap_or_else(|p| p.into_inner());
                (g.0.take(), g.1.take())
            };
            let o = match (got, rx) {
                (Some(r), _) => r?,
                (None, Some(rx)) => rx
                    .recv()
                    .map_err(|_| anyhow::anyhow!("lattice runner gone"))??,
                (None, None) => Outs::default(),
            };
            let (outs, vals) = unpack(o, n_reqs, &computed, &terminal, &live, tau, temp);
            if let Some(c) = &cache {
                for (k, o) in keys.iter().zip(&outs) {
                    if let Some(k) = k {
                        c.put(*k, o, tau);
                    }
                }
            }
            let mut outs = outs.into_iter();
            let all = hits
                .into_iter()
                .map(|h| h.unwrap_or_else(|| outs.next().expect("row")))
                .collect();
            Ok((all, vals))
        }, probe))
    }
}

/// A call's outputs as per-request results.
fn unpack(
    o: Outs,
    n_reqs: usize,
    computed: &[Option<usize>],
    terminal: &[f32],
    live: &[usize],
    value_prior_tau: f32,
    prior_temp: f32,
) -> (Vec<ExpandOut>, Vec<ValueOut>) {
    {
        let reqs_len = n_reqs;
        let mut lg = o.logit.into_iter();
        let mut va = o.value.into_iter();
        let out = (0..reqs_len)
            .map(|i| {
                let logits = lg.next().expect("row");
                let values: Vec<f32> = va.next().expect("row");
                ExpandOut {
                    logits: if value_prior_tau > 0.0 {
                        values.iter().map(|v| v / value_prior_tau).collect()
                    } else if prior_temp != 1.0 {
                        logits.iter().map(|l| l / prior_temp).collect()
                    } else {
                        logits
                    },
                    values,
                    value: o.v2[i],
                    energy: o.energy.get(i).copied().unwrap_or(f32::NAN),
                    trunk: computed[i].map(|r| o.h[r].clone()),
                }
            })
            .collect();
        let mut vals: Vec<ValueOut> = terminal
            .iter()
            .map(|&v| ValueOut { v, trunk: None })
            .collect();
        for (j, &i) in live.iter().enumerate() {
            vals[i] = ValueOut {
                v: o.v1[j],
                trunk: Some(o.h[j].clone()),
            };
        }
        (out, vals)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::MinionsState;
    use crate::lview::LV_SPAWN_SKIP;
    use crate::steps::Stage;
    use std::process;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// Tier-2 net cost by rows and by kids per row (plain TRT sessions, median of 30): where the tier-2 GPU time goes
    /// (2026-11-04). `LATTICE_DIR` names the nets.
    #[test]
    #[ignore]
    fn t2_cost_curve() {
        let Ok(dir) = std::env::var("LATTICE_DIR") else {
            eprintln!("set LATTICE_DIR");
            return;
        };
        let dir = Path::new(&dir);
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("lattice.json")).unwrap())
                .unwrap();
        let c = meta["c_trunk"].as_u64().unwrap() as usize;
        let gather = meta["trunk_gather"].as_bool().unwrap_or(false);
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new("ort=warn"))
            .try_init();
        let p1 = |b: usize| format!("ridx:{b}x{MAX_ACTIVE},rscal:{b}x{N_SCALARS}");
        let p2 = |b: usize, t: usize, u: usize| {
            let h = if gather {
                format!("hs:{u}x{c}x{MAPN}x{MAPN},hidx:{b}")
            } else {
                format!("h:{b}x{c}x{MAPN}x{MAPN}")
            };
            format!("{h},nidx:{b}x{MAX_ACTIVE},nscal:{b}x{N_SCALARS},kid:{t}")
        };
        let build = |name: &str, min: String, opt: String, max: String| {
            let p = dir.join(name);
            let cache = p.with_extension("trt_cache").to_string_lossy().into_owned();
            crate::ort_net::build_trt_profile(&p, true, &cache, &min, &opt, &max).unwrap()
        };
        let mut s1 = build("tier1.onnx", p1(1), p1(128), p1(MAX_ROWS));
        let mut s2 = build(
            "tier2.onnx",
            p2(1, 1, 1),
            p2(1024, 32 * 1024, 64),
            p2(MAX_ROWS, MAX_TOTAL_KIDS, MAX_ROWS),
        );
        // trunks shared by 8 rows each, as self-play's in-flight widenings share their tier-1 node's trunk
        let trunks: Vec<Trunk> = (0..128)
            .map(|i| vec![half::f16::from_f32(0.01 * i as f32); c * CELLS].into())
            .collect();
        let batch = |n2: usize, k: usize| Batch {
            ridx: Vec::new(),
            rscal: Vec::new(),
            n1: 0,
            trunk: (0..n2)
                .map(|i| TrunkSrc::Given(trunks[(i / 8) % trunks.len()].clone()))
                .collect(),
            nidx: vec![SPARSE_DIM as i32; n2 * MAX_ACTIVE],
            nscal: vec![0.0; n2 * N_SCALARS],
            kids: (0..n2).map(|_| (0..k as i32).collect()).collect(),
            slots: SLOTS,
        };
        // tier 1 alone (turn starts: trunk + value), by rows
        for n1 in [8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            let mut t = Vec::new();
            for round in 0..32 {
                let b = Batch {
                    ridx: vec![SPARSE_DIM as i32; n1 * MAX_ACTIVE],
                    rscal: vec![0.0; n1 * N_SCALARS],
                    n1,
                    trunk: Vec::new(),
                    nidx: Vec::new(),
                    nscal: Vec::new(),
                    kids: Vec::new(),
                    slots: SLOTS,
                };
                let t0 = std::time::Instant::now();
                run_batch(&mut s1, &mut s2, None, c, gather, b).unwrap();
                if round >= 2 {
                    t.push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            t.sort_by(|a, b| a.total_cmp(b));
            let ms = t[t.len() / 2];
            eprintln!(
                "tier1 rows {n1:5}: {ms:7.3} ms = {:6.2} us/row",
                1e3 * ms / n1 as f64
            );
        }
        let mut shapes: Vec<(usize, usize)> = Vec::new();
        for n in [16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096] {
            shapes.push((n, 25));
        }
        for k in [1, 4, 8, 16, 48, 64] {
            shapes.push((256, k));
        }
        for &(n2, k) in &shapes {
            let mut t = Vec::new();
            for round in 0..32 {
                let t0 = std::time::Instant::now();
                run_batch(&mut s1, &mut s2, None, c, gather, batch(n2, k)).unwrap();
                if round >= 2 {
                    t.push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            t.sort_by(|a, b| a.total_cmp(b));
            let ms = t[t.len() / 2];
            eprintln!(
                "tier2 rows {n2:5} kids/row {k:3}: {ms:7.3} ms = {:6.2} us/row, {:6.3} us/kid",
                1e3 * ms / n2 as f64,
                1e3 * ms / (n2 * k) as f64
            );
        }
    }

    /// `LATTICE_DIR`'s tier-1 value matches `STEPS_ONNX` (the dense steps
    /// net its trunk came from) on turn starts; expansions are finite and
    /// the same with a cached trunk as with one computed in the call, alone
    /// or batched.
    /// Runner call cost by shape, interleaved as in self-play (synthetic
    /// inputs, trunks given). `LATTICE_DIR` names the nets.
    ///
    /// Measured 2026-10-04 on gen-6 nets (res:64x6 trunk), with the cycle
    /// running beside it: ~1.3-1.9 ms per graph call whatever the size up to
    /// ~256 rows; the same shapes back to back, or each on its own session,
    /// 0.8-1.2 ms -- a shape change costs ~0.6 ms. Padding to x2 size
    /// buckets, one session each, lost that back on mid-size calls (250
    /// tier-1 rows padded to 512: 2.5 ms vs 1.8 ms), so it was dropped.
    /// The GPU clock does not matter here: holding P0 (1.3-1.9 GHz) instead
    /// of P8 (315 MHz) left calls at ~5 ms in lattice-gen.
    #[test]
    #[ignore]
    fn runner_call_cost() {
        let Ok(dir) = std::env::var("LATTICE_DIR") else {
            eprintln!("set LATTICE_DIR");
            return;
        };
        let dir = Path::new(&dir);
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("lattice.json")).unwrap())
                .unwrap();
        let c = meta["c_trunk"].as_u64().unwrap() as usize;
        let gather = meta["trunk_gather"].as_bool().unwrap_or(false);
        // Provider registration failures are tracing warnings: without a
        // subscriber a CPU fallback would pass silently (2026-09-18).
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new("ort=warn"))
            .try_init();
        let p1 = |b: usize| format!("ridx:{b}x{MAX_ACTIVE},rscal:{b}x{N_SCALARS}");
        let p2 = |b: usize, t: usize, u: usize| {
            let h = if gather {
                format!("hs:{u}x{c}x{MAPN}x{MAPN},hidx:{b}")
            } else {
                format!("h:{b}x{c}x{MAPN}x{MAPN}")
            };
            format!("{h},nidx:{b}x{MAX_ACTIVE},nscal:{b}x{N_SCALARS},kid:{t}")
        };
        let build = |name: &str, min: String, opt: String, max: String| {
            let p = dir.join(name);
            let cache = p.with_extension("trt_cache").to_string_lossy().into_owned();
            crate::ort_net::build_trt_profile(&p, true, &cache, &min, &opt, &max).unwrap()
        };
        let mut s1 = build("tier1.onnx", p1(1), p1(128), p1(MAX_ROWS));
        let mut s2 = build(
            "tier2.onnx",
            p2(1, 1, 1),
            p2(1024, 32 * 1024, 64),
            p2(MAX_ROWS, MAX_TOTAL_KIDS, MAX_ROWS),
        );
        let trunk: Trunk = vec![half::f16::from_f32(0.1); c * CELLS].into();
        let batch = |n1: usize, n2: usize, k: usize| Batch {
            ridx: vec![SPARSE_DIM as i32; n1 * MAX_ACTIVE],
            rscal: vec![0.0; n1 * N_SCALARS],
            n1,
            trunk: (0..n2).map(|_| TrunkSrc::Given(trunk.clone())).collect(),
            nidx: vec![SPARSE_DIM as i32; n2 * MAX_ACTIVE],
            nscal: vec![0.0; n2 * N_SCALARS],
            kids: (0..n2).map(|_| (0..k as i32).collect()).collect(),
            slots: SLOTS,
        };
        let shapes: Vec<(usize, usize, usize)> = vec![
            (0, 60, 27),
            (0, 250, 27),
            (0, 1000, 27),
            (6, 0, 0),
            (60, 0, 0),
            (250, 0, 0),
            (40, 300, 27),
        ];
        let mut times: Vec<Vec<f64>> = vec![Vec::new(); shapes.len()];
        for round in 0..32 {
            for (i, &(n1, n2, k)) in shapes.iter().enumerate() {
                let t0 = std::time::Instant::now();
                run_batch(&mut s1, &mut s2, None, c, gather, batch(n1, n2, k)).unwrap();
                if round >= 2 {
                    times[i].push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        for (&(n1, n2, k), t) in shapes.iter().zip(&mut times) {
            t.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "tier1 rows {n1:4} tier2 rows {n2:4} kids/row {k:3}: {:6.2} ms",
                t[t.len() / 2]
            );
        }
    }

    /// The runner's CUDA-graph path against the plain sessions on random
    /// batches shaped like self-play's (tier-1 rows, tier-2 rows on given
    /// trunks shared between rows and on the batch's own tier-1 rows,
    /// 1..64 kids per row), timing both. `LATTICE_DIR` names the nets;
    /// `LATTICE_CG1` / `LATTICE_CG2` / `LATTICE_CG_KIDS` the buckets.
    #[test]
    #[ignore]
    fn cuda_graph_runner_parity() {
        let Ok(dir) = std::env::var("LATTICE_DIR") else {
            eprintln!("set LATTICE_DIR");
            return;
        };
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new("ort=warn"))
            .try_init();
        let dir = Path::new(&dir);
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("lattice.json")).unwrap())
                .unwrap();
        let c = meta["c_trunk"].as_u64().unwrap() as usize;
        assert!(meta["trunk_gather"].as_bool().unwrap_or(false));
        let slots = if meta["lview"].as_bool().unwrap_or(false) {
            crate::lview::NET_SLOTS
        } else {
            SLOTS
        };
        let p1 = |b: usize| format!("ridx:{b}x{MAX_ACTIVE},rscal:{b}x{N_SCALARS}");
        let p2 = |b: usize, t: usize, u: usize| {
            format!("hs:{u}x{c}x{MAPN}x{MAPN},hidx:{b},nidx:{b}x{MAX_ACTIVE},nscal:{b}x{N_SCALARS},kid:{t}")
        };
        let build = |name: &str, min: String, opt: String, max: String| {
            let p = dir.join(name);
            let cache = p.with_extension("trt_cache").to_string_lossy().into_owned();
            crate::ort_net::build_trt_profile(&p, true, &cache, &min, &opt, &max).unwrap()
        };
        let mut s1 = build("tier1.onnx", p1(1), p1(128), p1(MAX_ROWS));
        let mut s2 = build(
            "tier2.onnx",
            p2(1, 1, 1),
            p2(1024, 32 * 1024, 64),
            p2(MAX_ROWS, MAX_TOTAL_KIDS, MAX_ROWS),
        );
        let t0 = std::time::Instant::now();
        let mut graphs = Graphs::build(dir, true, c).unwrap();
        eprintln!(
            "graphs built in {:.1}s: tier 1 {:?}, tier 2 {:?}",
            t0.elapsed().as_secs_f64(),
            graphs.g1.iter().map(|g| g.rows).collect::<Vec<_>>(),
            graphs
                .g2
                .iter()
                .map(|g| (g.rows, g.kids))
                .collect::<Vec<_>>()
        );
        let mut rng = 4242u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let trunks: Vec<Trunk> = (0..8)
            .map(|_| {
                (0..c * CELLS)
                    .map(|_| f16::from_f32((next() % 2000) as f32 / 1000.0 - 1.0))
                    .collect::<Vec<_>>()
                    .into()
            })
            .collect();
        // (tier-1 rows, tier-2 rows), some past every bucket.
        let shapes = [
            (5, 0),
            (0, 7),
            (12, 30),
            (40, 100),
            (100, 0),
            (0, 200),
            (130, 250),
            (300, 20),
            (0, 600),
            (3, 3),
        ];
        let mut worst = 0f32;
        let (mut tp, mut tg) = (
            vec![Vec::new(); shapes.len()],
            vec![Vec::new(); shapes.len()],
        );
        for round in 0..12 {
            for (si, &(n1, n2)) in shapes.iter().enumerate() {
                // One batch's contents, built twice (Batch is not Clone).
                let seed = next();
                let mk = |seed: u64| {
                    let mut r = seed | 1;
                    let mut nx = move || {
                        r ^= r << 13;
                        r ^= r >> 7;
                        r ^= r << 17;
                        r
                    };
                    let mut b = Batch {
                        slots,
                        n1,
                        ..Default::default()
                    };
                    for _ in 0..n1 {
                        for i in 0..MAX_ACTIVE {
                            b.ridx.push(if i < 14 {
                                (nx() % SPARSE_DIM as u64) as i32
                            } else {
                                SPARSE_DIM as i32
                            });
                        }
                        for _ in 0..N_SCALARS {
                            b.rscal.push((nx() % 1000) as f32 / 1000.0);
                        }
                    }
                    for _ in 0..n2 {
                        b.trunk.push(if n1 > 0 && nx() % 3 == 0 {
                            TrunkSrc::Row((nx() % n1 as u64) as usize)
                        } else {
                            TrunkSrc::Given(trunks[(nx() % 8) as usize].clone())
                        });
                        for i in 0..MAX_ACTIVE {
                            b.nidx.push(if i < 14 {
                                (nx() % SPARSE_DIM as u64) as i32
                            } else {
                                SPARSE_DIM as i32
                            });
                        }
                        for _ in 0..N_SCALARS {
                            b.nscal.push((nx() % 1000) as f32 / 1000.0);
                        }
                        let k = 1 + (nx() % 64) as usize;
                        b.kids.push(
                            (0..k)
                                .map(|_| (nx() % (CELLS * slots) as u64) as i32)
                                .collect(),
                        );
                    }
                    b
                };
                let t0 = std::time::Instant::now();
                let want = run_batch(&mut s1, &mut s2, None, c, true, mk(seed)).unwrap();
                let t1 = std::time::Instant::now();
                let got =
                    run_batch(&mut s1, &mut s2, Some(&mut graphs), c, true, mk(seed)).unwrap();
                let t2 = std::time::Instant::now();
                if round >= 2 {
                    tp[si].push((t1 - t0).as_secs_f64() * 1e3);
                    tg[si].push((t2 - t1).as_secs_f64() * 1e3);
                }
                let diff = |a: &[f32], b: &[f32]| {
                    assert_eq!(a.len(), b.len());
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| {
                            if x.is_nan() && y.is_nan() {
                                0.0
                            } else {
                                (x - y).abs() / (1.0 + y.abs())
                            }
                        })
                        .fold(0f32, f32::max)
                };
                let flat = |v: &[Vec<f32>]| v.concat();
                let hflat = |v: &[Trunk]| -> Vec<f32> {
                    v.iter()
                        .flat_map(|t| t.iter().map(|x| x.to_f32()))
                        .collect()
                };
                let d = [
                    diff(&got.v1, &want.v1),
                    diff(&hflat(&got.h), &hflat(&want.h)),
                    diff(&flat(&got.logit), &flat(&want.logit)),
                    diff(&flat(&got.value), &flat(&want.value)),
                    diff(&got.v2, &want.v2),
                    diff(&got.energy, &want.energy),
                ];
                let m = d.iter().copied().fold(0f32, f32::max);
                if m > 2e-2 {
                    eprintln!(
                        "round {round} shape ({n1}, {n2}): diffs v1/h/logit/value/v2/energy {d:?}"
                    );
                }
                worst = worst.max(m);
            }
        }
        let med = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        for (i, &(n1, n2)) in shapes.iter().enumerate() {
            eprintln!(
                "tier-1 rows {n1:4}, tier-2 rows {n2:4}: plain {:6.2} ms, graph {:6.2} ms",
                med(&mut tp[i]),
                med(&mut tg[i])
            );
        }
        let cg: Vec<u64> = CG_CALLS.iter().map(|x| x.load(Relaxed)).collect();
        eprintln!(
            "graph calls tier 1 {} / tier 2 {}, fallbacks {} / {}; worst relative diff {worst:.2e}",
            cg[0], cg[1], cg[2], cg[3]
        );
        assert!(cg[0] > 0 && cg[1] > 0, "no graph replays");
        assert!(worst < 5e-2, "graph path disagrees with the plain sessions");
        std::mem::forget(graphs);
    }

    /// CUDA-graph feasibility on the tier-1 net (2026-10-14, after the driver
    /// update to 617.42 / CUDA 13.4 let ONNX Runtime >= 1.27 load). A fixed
    /// batch of `CG_ROWS` (default 128) rows; inputs and outputs live in
    /// device tensors bound once, so the captured graph sees fixed addresses.
    /// Per round: fresh host inputs copied in, a replay, outputs copied out,
    /// checked against a plain session on the same inputs, and both timed.
    /// `LATTICE_DIR` names the nets.
    #[test]
    #[ignore]
    fn cuda_graph_tier1() {
        use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
        use ort::value::Tensor;
        let Ok(dir) = std::env::var("LATTICE_DIR") else {
            eprintln!("set LATTICE_DIR");
            return;
        };
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new("ort=warn"))
            .try_init();
        let dir = Path::new(&dir);
        let b: usize = std::env::var("CG_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let p = dir.join("tier1.onnx");
        let shape = format!("ridx:{b}x{MAX_ACTIVE},rscal:{b}x{N_SCALARS}");
        let cache = |tag: &str| {
            dir.join(format!("tier1_{tag}.trt_cache"))
                .to_string_lossy()
                .into_owned()
        };
        let mut plain = crate::ort_net::build_trt_profile_graph(
            &p,
            true,
            &cache("plain"),
            &shape,
            &shape,
            &shape,
            false,
        )
        .unwrap();
        let mut graph = crate::ort_net::build_trt_profile_graph(
            &p,
            true,
            &cache(if std::env::var("CG_GRAPH").map_or(true, |v| v != "0") {
                "graph"
            } else {
                "bound"
            }),
            &shape,
            &shape,
            &shape,
            std::env::var("CG_GRAPH").map_or(true, |v| v != "0"),
        )
        .unwrap();
        let mem = MemoryInfo::new(
            AllocationDevice::CUDA,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .unwrap();
        let alloc = Allocator::new(&graph, mem).unwrap();
        let mut ridx_d = Tensor::<i32>::new(&alloc, [b, MAX_ACTIVE]).unwrap();
        let mut rscal_d = Tensor::<f32>::new(&alloc, [b, N_SCALARS]).unwrap();
        let v1_d = Tensor::<f32>::new(&alloc, [b]).unwrap();
        let c = {
            let meta: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(dir.join("lattice.json")).unwrap())
                    .unwrap();
            meta["c_trunk"].as_u64().unwrap() as usize
        };
        let h_d = Tensor::<f16>::new(&alloc, [b, c, crate::map::N, crate::map::N]).unwrap();
        // Raw device addresses of the bound buffers, for the cudaMemcpy path.
        let (ridx_p, rscal_p) = (
            ridx_d.data_ptr_mut() as usize,
            rscal_d.data_ptr_mut() as usize,
        );
        let v1_p = v1_d.data_ptr() as usize;
        let lib = unsafe {
            libloading::Library::new("libcudart.so.13")
                .or_else(|_| libloading::Library::new("libcudart.so.12"))
        }
        .expect("the CUDA runtime ORT loaded");
        type Memcpy =
            unsafe extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_void, usize, i32) -> i32;
        let memcpy: libloading::Symbol<Memcpy> = unsafe { lib.get(b"cudaMemcpy") }.unwrap();
        let mut binding = graph.create_binding().unwrap();
        binding.bind_input("ridx", &ridx_d).unwrap();
        binding.bind_input("rscal", &rscal_d).unwrap();
        binding.bind_output("v1", v1_d).unwrap();
        binding.bind_output("h", h_d).unwrap();
        let mut rng = 12345u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let (mut t_plain, mut t_in, mut t_run, mut t_out) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut worst = 0f32;
        let (mut r_in, mut r_run, mut r_out) = (Vec::new(), Vec::new(), Vec::new());
        let mut worst_raw = 0f32;
        for round in 0..40 {
            // Different rows every round: a replay that ignored new inputs
            // (or a stale binding) would repeat the previous round's values.
            let ridx: Vec<i32> = (0..b * MAX_ACTIVE)
                .map(|i| {
                    if i % MAX_ACTIVE < 12 {
                        (next() % SPARSE_DIM as u64) as i32
                    } else {
                        SPARSE_DIM as i32
                    }
                })
                .collect();
            let rscal: Vec<f32> = (0..b * N_SCALARS)
                .map(|_| (next() % 1000) as f32 / 1000.0)
                .collect();
            let t0 = std::time::Instant::now();
            let want = {
                let o = plain
                    .run(ort::inputs![
                        "ridx" => Tensor::from_array((vec![b as i64, MAX_ACTIVE as i64], ridx.clone())).unwrap(),
                        "rscal" => Tensor::from_array((vec![b as i64, N_SCALARS as i64], rscal.clone())).unwrap(),
                    ])
                    .unwrap();
                let (_, v) = o["v1"].try_extract_tensor::<f32>().unwrap();
                v.to_vec()
            };
            let tp = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = std::time::Instant::now();
            Tensor::from_array((vec![b as i64, MAX_ACTIVE as i64], ridx.clone()))
                .unwrap()
                .copy_into(&mut ridx_d)
                .unwrap();
            Tensor::from_array((vec![b as i64, N_SCALARS as i64], rscal.clone()))
                .unwrap()
                .copy_into(&mut rscal_d)
                .unwrap();
            let t2 = std::time::Instant::now();
            let out = graph.run_binding(&binding).unwrap();
            binding.synchronize_outputs().unwrap();
            let t3 = std::time::Instant::now();
            let v1 = out["v1"]
                .downcast_ref::<ort::value::DynTensorValueType>()
                .unwrap();
            let host = v1.to(AllocationDevice::CPU, 0).unwrap();
            let (_, got) = host.try_extract_tensor::<f32>().unwrap();
            let got = got.to_vec();
            let t4 = std::time::Instant::now();
            // The same replay with plain cudaMemcpy in and out (synchronous,
            // so ordered against the session's stream by the host).
            drop(out);
            let u1 = std::time::Instant::now();
            unsafe {
                assert_eq!(
                    memcpy(
                        ridx_p as *mut _,
                        ridx.as_ptr() as *const _,
                        ridx.len() * 4,
                        1
                    ),
                    0
                );
                assert_eq!(
                    memcpy(
                        rscal_p as *mut _,
                        rscal.as_ptr() as *const _,
                        rscal.len() * 4,
                        1
                    ),
                    0
                );
            }
            let u2 = std::time::Instant::now();
            graph.run_binding(&binding).unwrap();
            binding.synchronize_outputs().unwrap();
            let u3 = std::time::Instant::now();
            let mut raw = vec![0f32; b];
            unsafe {
                assert_eq!(
                    memcpy(raw.as_mut_ptr() as *mut _, v1_p as *const _, b * 4, 2),
                    0
                );
            }
            let u4 = std::time::Instant::now();
            let err_raw = raw
                .iter()
                .zip(&want)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            if round >= 4 {
                worst_raw = worst_raw.max(err_raw);
                r_in.push((u2 - u1).as_secs_f64() * 1e3);
                r_run.push((u3 - u2).as_secs_f64() * 1e3);
                r_out.push((u4 - u3).as_secs_f64() * 1e3);
            }
            let err = got
                .iter()
                .zip(&want)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            if round < 3 || err > 1e-2 {
                eprintln!(
                    "round {round}: max |graph - plain| {err:.2e} (v1[0] {} vs {})",
                    got[0], want[0]
                );
            }
            if round >= 4 {
                worst = worst.max(err);
                t_plain.push(tp);
                t_in.push((t2 - t1).as_secs_f64() * 1e3);
                t_run.push((t3 - t2).as_secs_f64() * 1e3);
                t_out.push((t4 - t3).as_secs_f64() * 1e3);
            }
        }
        let med = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        eprintln!(
            "{b} rows: plain {:.3} ms | graph: copy in {:.3} + replay {:.3} + copy out {:.3} ms; worst |diff| {worst:.2e}",
            med(&mut t_plain),
            med(&mut t_in),
            med(&mut t_run),
            med(&mut t_out)
        );
        eprintln!(
            "{b} rows, cudaMemcpy: copy in {:.3} + replay {:.3} + copy out {:.3} ms; worst |diff| {worst_raw:.2e}",
            med(&mut r_in),
            med(&mut r_run),
            med(&mut r_out)
        );
        assert!(
            worst_raw < 1e-2,
            "cudaMemcpy replay disagrees with the plain session"
        );
        assert!(
            worst < 1e-2,
            "graph replay disagrees with the plain session"
        );
    }

    /// Several CUDA graphs in one session: the production tier-1 engine
    /// (dynamic profile 1..MAX_ROWS, as `load` builds it), one captured graph
    /// per batch size selected by the `gpu_graph_id` run option, each with its
    /// own device buffers. Sizes interleave round-robin; every result is
    /// checked against a plain session on the same inputs (replaying the
    /// wrong graph would give another size's values). `LATTICE_DIR`.
    #[test]
    #[ignore]
    fn cuda_graph_ids_tier1() {
        use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
        use ort::session::RunOptions;
        use ort::value::Tensor;
        let Ok(dir) = std::env::var("LATTICE_DIR") else {
            eprintln!("set LATTICE_DIR");
            return;
        };
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new("ort=warn"))
            .try_init();
        let dir = Path::new(&dir);
        let c = {
            let meta: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(dir.join("lattice.json")).unwrap())
                    .unwrap();
            meta["c_trunk"].as_u64().unwrap() as usize
        };
        let p = dir.join("tier1.onnx");
        let p1 = |b: usize| format!("ridx:{b}x{MAX_ACTIVE},rscal:{b}x{N_SCALARS}");
        let cache = p.with_extension("trt_cache").to_string_lossy().into_owned();
        let mut plain = crate::ort_net::build_trt_profile_graph(
            &p,
            true,
            &cache,
            &p1(1),
            &p1(128),
            &p1(MAX_ROWS),
            false,
        )
        .unwrap();
        // TensorRT keeps one captured graph per session (it ignores
        // `gpu_graph_id`: measured 2026-10-14 on ORT 1.26 and 1.31), so
        // CG_PER_SIZE=1 gives each size its own session on the same engine.
        let per_size = std::env::var("CG_PER_SIZE").is_ok_and(|v| v == "1");
        let mk = || {
            crate::ort_net::build_trt_profile_graph(
                &p,
                true,
                &cache,
                &p1(1),
                &p1(128),
                &p1(MAX_ROWS),
                true,
            )
            .unwrap()
        };
        let mut sessions: Vec<Session> = vec![mk()];
        let mem = MemoryInfo::new(
            AllocationDevice::CUDA,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .unwrap();
        let alloc = Allocator::new(&sessions[0], mem).unwrap();
        let lib = unsafe {
            libloading::Library::new("libcudart.so.13")
                .or_else(|_| libloading::Library::new("libcudart.so.12"))
        }
        .unwrap();
        type Memcpy =
            unsafe extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_void, usize, i32) -> i32;
        let memcpy: libloading::Symbol<Memcpy> = unsafe { lib.get(b"cudaMemcpy") }.unwrap();
        let sizes: Vec<usize> = std::env::var("CG_SIZES")
            .ok()
            .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())
            .unwrap_or(vec![16, 64, 128, 256]);
        // Per size: (ridx, rscal, v1) device addresses, the binding, run options.
        let mut slots = Vec::new();
        for (i, &b) in sizes.iter().enumerate() {
            let mut ridx_d = Tensor::<i32>::new(&alloc, [b, MAX_ACTIVE]).unwrap();
            let mut rscal_d = Tensor::<f32>::new(&alloc, [b, N_SCALARS]).unwrap();
            let v1_d = Tensor::<f32>::new(&alloc, [b]).unwrap();
            let h_d = Tensor::<f16>::new(&alloc, [b, c, crate::map::N, crate::map::N]).unwrap();
            let ptrs = (
                ridx_d.data_ptr_mut() as usize,
                rscal_d.data_ptr_mut() as usize,
                v1_d.data_ptr() as usize,
            );
            if per_size && i > 0 {
                sessions.push(mk());
            }
            let si = if per_size { i } else { 0 };
            let mut binding = sessions[si].create_binding().unwrap();
            binding.bind_input("ridx", &ridx_d).unwrap();
            binding.bind_input("rscal", &rscal_d).unwrap();
            binding.bind_output("v1", v1_d).unwrap();
            binding.bind_output("h", h_d).unwrap();
            let mut opts = RunOptions::new().unwrap();
            opts.set("gpu_graph_id", (i + 1).to_string()).unwrap();
            slots.push((b, ptrs, binding, opts, ridx_d, rscal_d, si));
        }
        {
            type MemInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;
            let info: libloading::Symbol<MemInfo> = unsafe { lib.get(b"cudaMemGetInfo") }.unwrap();
            let (mut free, mut total) = (0usize, 0usize);
            unsafe { info(&mut free, &mut total) };
            eprintln!(
                "{} sessions: device memory in use {:.0} MiB of {:.0} (all processes)",
                sessions.len(),
                (total - free) as f64 / 1048576.0,
                total as f64 / 1048576.0
            );
        }
        let mut rng = 777u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut times: Vec<(Vec<f64>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); sizes.len()];
        let mut worst = 0f32;
        for round in 0..24 {
            for (k, (b, (rp, sp, vp), binding, opts, _, _, si)) in slots.iter().enumerate() {
                let b = *b;
                let ridx: Vec<i32> = (0..b * MAX_ACTIVE)
                    .map(|i| {
                        if i % MAX_ACTIVE < 12 {
                            (next() % SPARSE_DIM as u64) as i32
                        } else {
                            SPARSE_DIM as i32
                        }
                    })
                    .collect();
                let rscal: Vec<f32> = (0..b * N_SCALARS)
                    .map(|_| (next() % 1000) as f32 / 1000.0)
                    .collect();
                let t0 = std::time::Instant::now();
                let want = {
                    let o = plain
                        .run(ort::inputs![
                            "ridx" => Tensor::from_array((vec![b as i64, MAX_ACTIVE as i64], ridx.clone())).unwrap(),
                            "rscal" => Tensor::from_array((vec![b as i64, N_SCALARS as i64], rscal.clone())).unwrap(),
                        ])
                        .unwrap();
                    let (_, v) = o["v1"].try_extract_tensor::<f32>().unwrap();
                    v.to_vec()
                };
                let tp = t0.elapsed().as_secs_f64() * 1e3;
                let t1 = std::time::Instant::now();
                let mut got = vec![0f32; b];
                unsafe {
                    assert_eq!(
                        memcpy(*rp as *mut _, ridx.as_ptr() as *const _, ridx.len() * 4, 1),
                        0
                    );
                    assert_eq!(
                        memcpy(
                            *sp as *mut _,
                            rscal.as_ptr() as *const _,
                            rscal.len() * 4,
                            1
                        ),
                        0
                    );
                }
                sessions[*si]
                    .run_binding_with_options(binding, opts)
                    .unwrap();
                binding.synchronize_outputs().unwrap();
                unsafe {
                    assert_eq!(
                        memcpy(got.as_mut_ptr() as *mut _, *vp as *const _, b * 4, 2),
                        0
                    );
                }
                let tg = t1.elapsed().as_secs_f64() * 1e3;
                let err = got
                    .iter()
                    .zip(&want)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                if err > 1e-2 {
                    eprintln!("round {round}, {b} rows: max |graph - plain| {err:.2e}");
                }
                if round >= 3 {
                    worst = worst.max(err);
                    times[k].0.push(tp);
                    times[k].1.push(tg);
                }
            }
        }
        for (&b, (tp, tg)) in sizes.iter().zip(&mut times) {
            tp.sort_by(|a, b| a.total_cmp(b));
            tg.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "{b:4} rows: plain {:.3} ms, graph (copies included) {:.3} ms",
                tp[tp.len() / 2],
                tg[tg.len() / 2]
            );
        }
        eprintln!("worst |graph - plain| {worst:.2e}");
        assert!(
            worst < 1e-2,
            "a graph replay disagrees with the plain session"
        );
    }

    /// Tier-1 search on random openings next to the greedy steps turn:
    /// root children's visits, search values and static values (all for the
    /// root's mover), and the greedy turn's static value.
    #[test]
    #[ignore]
    fn lattice_search_diag() {
        let (Ok(lat), Ok(steps)) = (std::env::var("LATTICE_DIR"), std::env::var("STEPS_ONNX"))
        else {
            eprintln!("set LATTICE_DIR and STEPS_ONNX");
            return;
        };
        use crate::bfs::Evaluator;
        use rand::SeedableRng;
        let le = OrtLatticeEval::load(Path::new(&lat), "trt", true, 1).unwrap();
        let se = crate::bfs::OnnxEval::load(Path::new(&steps), "trt", true, "/tmp/steps_trt", 1)
            .unwrap();
        let sv = |s: &StepState| -> f32 {
            if s.is_terminal() {
                s.terminal_value()
            } else {
                se.eval(&[s.view()]).unwrap()[0]
            }
        };
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(5);
        for g in 0..4 {
            let real = crate::selfplay::random_opening(22, 1.0884, &mut rng).0;
            let start = StepState::begin(&real, g);
            if start.is_terminal() || crate::lattice::necro_kill(&start).is_ok() {
                continue;
            }
            let v0 = sv(&start);
            let mut t = crate::tier1::Tier1::new(start.clone(), Default::default());
            t.run_inflight(&le, 400, 16).unwrap();
            let gr = crate::stepsp::greedy_turn(&real, &se, g).unwrap();
            let gs = StepState::begin(&gr, g);
            let gv = 1.0 - sv(&gs);
            eprintln!(
                "position {g}: static {v0:.3}, search {:.3}, {} root children, {} nodes; greedy turn static {gv:.3}",
                t.root_value(),
                t.nodes[0].children.len(),
                t.nodes.len()
            );
            let mut kids = t.nodes[0].children.clone();
            kids.sort_by_key(|&c| std::cmp::Reverse(t.nodes[c as usize].n));
            for c in kids.iter().take(12) {
                let nd = &t.nodes[*c as usize];
                eprintln!(
                    "  n {:4} q {:.3} static {:.3} kids {}",
                    nd.n,
                    1.0 - nd.q(),
                    1.0 - sv(&nd.state),
                    nd.children.len()
                );
            }
            let best = kids
                .iter()
                .map(|&c| 1.0 - sv(&t.nodes[c as usize].state))
                .fold(f32::MIN, f32::max);
            eprintln!("  best static among root children {best:.3}");
        }
    }

    /// The same weights exported with an image per row (`LATTICE_A`) and as
    /// distinct images plus indices (`LATTICE_B`) give the same outputs, on
    /// expansions mixing cached and computed trunks across lattices.
    #[test]
    #[ignore]
    fn trunk_gather_parity() {
        let (Ok(a), Ok(b)) = (std::env::var("LATTICE_A"), std::env::var("LATTICE_B")) else {
            eprintln!("set LATTICE_A and LATTICE_B");
            return;
        };
        let ea = OrtLatticeEval::load(Path::new(&a), "trt", true, 1).unwrap();
        let eb = OrtLatticeEval::load(Path::new(&b), "trt", true, 1).unwrap();
        let mut lats = Vec::new();
        for seed in 0..6u64 {
            let s = StepState::begin(&crate::game::MinionsState::with_bid(3), seed);
            let mut l = crate::lattice::Lattice::new(s).unwrap();
            l.descend(&ea, crate::lattice::Cursor::at(0, 0.0), 1.5)
                .unwrap();
            lats.push(l);
        }
        let mut slots = Vec::new();
        let mut nodes = Vec::new();
        for l in &mut lats {
            for n in 0..l.nodes.len().min(6) as u32 {
                if l.nodes[n as usize].kind == crate::lattice::Kind::Inner {
                    slots.push(l.request(n).0);
                    nodes.push((nodes.len(), n));
                }
            }
        }
        let mut reqs = Vec::new();
        let mut k = 0;
        for (li, l) in lats.iter().enumerate() {
            for n in 0..l.nodes.len().min(6) as u32 {
                if l.nodes[n as usize].kind != crate::lattice::Kind::Inner {
                    continue;
                }
                reqs.push(ExpandReq {
                    root: &l.start,
                    node: &l.nodes[n as usize].state(),
                    slots: &slots[k],
                    // Odd lattices: computed in the call.
                    trunk: if li % 2 == 0 { l.trunk.clone() } else { None },
                });
                k += 1;
            }
        }
        let (oa, _) = ea.both(&reqs, &[]).unwrap();
        let (ob, _) = eb.both(&reqs, &[]).unwrap();
        let mut worst = 0f32;
        for (x, y) in oa.iter().zip(&ob) {
            worst = worst.max((x.value - y.value).abs());
            for (p, q) in x.logits.iter().zip(&y.logits) {
                worst = worst.max((p - q).abs());
            }
            for (p, q) in x.values.iter().zip(&y.values) {
                worst = worst.max((p - q).abs());
            }
        }
        eprintln!("{} expansions, worst difference {worst}", oa.len());
        assert!(worst < 1e-2, "worst difference {worst}");
    }

    /// Two nets (`LATTICE_A`, `LATTICE_B`; either view) on the same lattice
    /// nodes from random openings: mean per-cell prior total variation,
    /// mean |child value| and |node value| differences, and tier-1 values.
    #[test]
    #[ignore]
    fn view_parity() {
        let (Ok(a), Ok(b)) = (std::env::var("LATTICE_A"), std::env::var("LATTICE_B")) else {
            eprintln!("set LATTICE_A and LATTICE_B");
            return;
        };
        use rand::SeedableRng;
        let ea = OrtLatticeEval::load(Path::new(&a), "trt", true, 1).unwrap();
        let eb = OrtLatticeEval::load(Path::new(&b), "trt", true, 1).unwrap();
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(9);
        let (mut tv, mut ncell, mut dv, mut nk, mut dn, mut nn, mut d1, mut n1) =
            (0f64, 0usize, 0f64, 0usize, 0f64, 0usize, 0f64, 0usize);
        let mut by_stage = [(0f64, 0usize); 3];
        for g in 0..24u64 {
            let real = crate::selfplay::random_opening(22, 1.0884, &mut rng).0;
            let start = StepState::begin(&real, g);
            if start.is_terminal() || crate::lattice::necro_kill(&start).is_ok() {
                continue;
            }
            let mut l = crate::lattice::Lattice::new(start.clone()).unwrap();
            for _ in 0..40 {
                l.descend(&ea, crate::lattice::Cursor::at(0, 0.0), 1.5)
                    .unwrap();
            }
            let (_, va) = ea.both(&[], &[&start]).unwrap();
            let (_, vb) = eb.both(&[], &[&start]).unwrap();
            d1 += f64::from((va[0].v - vb[0].v).abs());
            n1 += 1;
            let ids: Vec<u32> = (0..l.nodes.len() as u32)
                .filter(|&n| l.nodes[n as usize].kind == crate::lattice::Kind::Inner)
                .take(64)
                .collect();
            let slots: Vec<_> = ids.iter().map(|&n| l.request(n).0).collect();
            let reqs: Vec<ExpandReq> = ids
                .iter()
                .zip(&slots)
                .map(|(&n, sl)| ExpandReq {
                    root: &l.start,
                    node: &l.nodes[n as usize].state(),
                    slots: sl,
                    trunk: None,
                })
                .collect();
            let (oa, _) = ea.both(&reqs, &[]).unwrap();
            let (ob, _) = eb.both(&reqs, &[]).unwrap();
            for ((x, y), (sl, r)) in oa.iter().zip(&ob).zip(slots.iter().zip(&reqs)) {
                dn += f64::from((x.value - y.value).abs());
                nn += 1;
                for (p, q) in x.values.iter().zip(&y.values) {
                    dv += f64::from((p - q).abs());
                    nk += 1;
                }
                let mut cells: Vec<u8> = sl.iter().map(|&(c, _)| c).collect();
                cells.sort();
                cells.dedup();
                for c in cells {
                    let ix: Vec<usize> = (0..sl.len()).filter(|&i| sl[i].0 == c).collect();
                    if ix.len() < 2 {
                        continue;
                    }
                    let sm = |lg: &[f32]| {
                        let m = ix.iter().map(|&i| lg[i]).fold(f32::MIN, f32::max);
                        let e: Vec<f64> = ix.iter().map(|&i| f64::from(lg[i] - m).exp()).collect();
                        let z: f64 = e.iter().sum();
                        e.into_iter().map(|v| v / z).collect::<Vec<_>>()
                    };
                    let (pa, pb) = (sm(&x.logits), sm(&y.logits));
                    let t: f64 = pa.iter().zip(&pb).map(|(u, v)| (u - v).abs()).sum::<f64>() / 2.0;
                    tv += t;
                    ncell += 1;
                    let st = match r.node.stage {
                        crate::steps::Stage::Fates => 0,
                        crate::steps::Stage::Moves => 1,
                        _ => 2,
                    };
                    by_stage[st].0 += t;
                    by_stage[st].1 += 1;
                }
            }
        }
        eprintln!(
            "prior TV {:.4} over {ncell} cells (fates {:.4}/{}, moves {:.4}/{}, spawns {:.4}/{}); child value |d| {:.4} over {nk}; node value |d| {:.4} over {nn}; tier-1 value |d| {:.4} over {n1}",
            tv / ncell.max(1) as f64,
            by_stage[0].0 / by_stage[0].1.max(1) as f64, by_stage[0].1,
            by_stage[1].0 / by_stage[1].1.max(1) as f64, by_stage[1].1,
            by_stage[2].0 / by_stage[2].1.max(1) as f64, by_stage[2].1,
            dv / nk.max(1) as f64,
            dn / nn.max(1) as f64,
            d1 / n1.max(1) as f64
        );
    }

    /// Priors vs posteriors at both tiers (`LATTICE_DIR`, `N1`, `POSITIONS`):
    /// tier 1's static value / child values / child priors against its
    /// search; tier 2's head node and kid values against the best complete
    /// turn found below them in the root lattice (static: the turn's tier-1
    /// value; deep: its searched value where searched >= 5 times), and the
    /// per-cell prior against the choice of the best turn found.
    #[test]
    #[ignore]
    fn prior_posterior_diag() {
        let Ok(lat) = std::env::var("LATTICE_DIR") else {
            eprintln!("set LATTICE_DIR");
            return;
        };
        let n1: u32 = std::env::var("N1")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100);
        let npos: usize = std::env::var("POSITIONS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(48);
        use rand::SeedableRng;
        let le = OrtLatticeEval::load(Path::new(&lat), "trt", true, 1).unwrap();
        #[derive(Default)]
        struct Acc {
            x: Vec<f64>,
            y: Vec<f64>,
        }
        impl Acc {
            fn add(&mut self, x: f64, y: f64) {
                self.x.push(x);
                self.y.push(y);
            }
            fn show(&self, name: &str) {
                let n = self.x.len() as f64;
                if n < 2.0 {
                    eprintln!("  {name:44} n {n}");
                    return;
                }
                let mx = self.x.iter().sum::<f64>() / n;
                let my = self.y.iter().sum::<f64>() / n;
                let (mut sxy, mut sxx, mut syy, mut mae) = (0.0, 0.0, 0.0, 0.0);
                for (a, b) in self.x.iter().zip(&self.y) {
                    sxy += (a - mx) * (b - my);
                    sxx += (a - mx) * (a - mx);
                    syy += (b - my) * (b - my);
                    mae += (a - b).abs();
                }
                eprintln!(
                    "  {name:44} n {:6}  MAE {:.3}  bias(prior-post) {:+.3}  corr {:.3}  sd prior {:.3} post {:.3}",
                    n as usize,
                    mae / n,
                    mx - my,
                    sxy / (sxx * syy).sqrt().max(1e-12),
                    (sxx / n).sqrt(),
                    (syy / n).sqrt()
                );
            }
        }
        let mut t1v = Acc::default();
        let mut t1c = Acc::default();
        let (mut t1kl, mut t1top, mut t1n, mut t1pm) = (0f64, 0usize, 0usize, 0f64);
        // Same currency for policy and value: whose top pick is the search's?
        // [prior, static value] x [most visited, best searched (n >= 5)].
        let mut t1pick = [[0usize; 2]; 2];
        let mut t1pick_n = [0usize; 2];
        let (mut rho_p, mut rho_v, mut rho_n) = (0f64, 0f64, 0usize);
        let (mut c2top_v, mut c2top_n) = (0usize, 0usize);
        let mut node_s: [Acc; 3] = Default::default();
        let mut node_d = Acc::default();
        let mut kid_s: [Acc; 3] = Default::default();
        let mut kid_d = Acc::default();
        let (mut cells, mut top, mut mass, mut chance) = (0usize, 0usize, 0f64, 0f64);
        let bucket = |c: usize| {
            if c <= 1 {
                0
            } else if c < 10 {
                1
            } else {
                2
            }
        };
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(17);
        let mut done = 0;
        while done < npos {
            let real = crate::selfplay::random_opening(22, 1.0884, &mut rng).0;
            let start = StepState::begin(&real, done as u64);
            if start.is_terminal() || crate::lattice::necro_kill(&start).is_ok() {
                continue;
            }
            done += 1;
            let (_, v0) = le.both(&[], &[&start]).unwrap();
            let mut t = crate::tier1::Tier1::new(start.clone(), Default::default());
            t.run_inflight(&le, n1, 16).unwrap();
            t1v.add(f64::from(v0[0].v), t.root_value());
            let l = t.lattice(0);
            // Tier 1: children.
            let pri = t.priors(0);
            let ch = &t.nodes[0].children;
            let tot: f64 = ch.iter().map(|&c| f64::from(t.nodes[c as usize].n)).sum();
            let mut deep: HashMap<u32, f64> = HashMap::new();
            let (mut best_p, mut best_n) = (0usize, 0usize);
            for (i, &c) in ch.iter().enumerate() {
                let nd = &t.nodes[c as usize];
                let sv = l.nodes[nd.sink as usize].value.map(f64::from);
                if nd.n >= 5 {
                    deep.insert(nd.sink, 1.0 - nd.q());
                    if let Some(sv) = sv {
                        t1c.add(sv, 1.0 - nd.q());
                    }
                }
                if pri[i] > pri[best_p] {
                    best_p = i;
                }
                if nd.n > t.nodes[ch[best_n] as usize].n {
                    best_n = i;
                }
                let q = f64::from(nd.n) / tot.max(1.0);
                if q > 0.0 {
                    t1kl += q * (q / pri[i].max(1e-12)).ln();
                }
            }
            if !ch.is_empty() {
                t1n += 1;
                t1top += usize::from(best_p == best_n);
                t1pm += pri[best_n];
                let sv: Vec<f64> = ch
                    .iter()
                    .map(|&c| {
                        l.nodes[t.nodes[c as usize].sink as usize]
                            .value
                            .map_or(f64::MIN, f64::from)
                    })
                    .collect();
                let best_v = (0..ch.len())
                    .max_by(|&a, &b| sv[a].total_cmp(&sv[b]))
                    .unwrap();
                t1pick_n[0] += 1;
                t1pick[0][0] += usize::from(best_p == best_n);
                t1pick[1][0] += usize::from(best_v == best_n);
                let srch: Vec<usize> = (0..ch.len())
                    .filter(|&i| t.nodes[ch[i] as usize].n >= 5)
                    .collect();
                if srch.len() >= 2 {
                    let q = |i: usize| 1.0 - t.nodes[ch[i] as usize].q();
                    let best_s = *srch
                        .iter()
                        .max_by(|&&a, &&b| q(a).total_cmp(&q(b)))
                        .unwrap();
                    let bp = *srch
                        .iter()
                        .max_by(|&&a, &&b| pri[a].total_cmp(&pri[b]))
                        .unwrap();
                    let bv = *srch
                        .iter()
                        .max_by(|&&a, &&b| sv[a].total_cmp(&sv[b]))
                        .unwrap();
                    t1pick_n[1] += 1;
                    t1pick[0][1] += usize::from(bp == best_s);
                    t1pick[1][1] += usize::from(bv == best_s);
                    if srch.len() >= 3 {
                        let rank = |f: &dyn Fn(usize) -> f64| {
                            let mut ix = srch.clone();
                            ix.sort_by(|&a, &b| f(a).total_cmp(&f(b)));
                            let mut r = vec![0f64; ch.len()];
                            for (k, &i) in ix.iter().enumerate() {
                                r[i] = k as f64;
                            }
                            r
                        };
                        let rq = rank(&|i| q(i));
                        let rp = rank(&|i| pri[i]);
                        let rv = rank(&|i| sv[i]);
                        let sp = |a: &[f64], b: &[f64]| {
                            let n = srch.len() as f64;
                            let d: f64 = srch.iter().map(|&i| (a[i] - b[i]).powi(2)).sum();
                            1.0 - 6.0 * d / (n * (n * n - 1.0))
                        };
                        rho_p += sp(&rp, &rq);
                        rho_v += sp(&rv, &rq);
                        rho_n += 1;
                    }
                }
            }
            // Tier 2: the root lattice's sinks.
            let sinks: Vec<(crate::lattice::Key, f64, f64)> = l
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| n.kind == crate::lattice::Kind::Sink)
                .filter_map(|(i, n)| {
                    n.value.map(|v| {
                        let v = f64::from(v);
                        (n.key, v, deep.get(&(i as u32)).copied().unwrap_or(v))
                    })
                })
                .collect();
            let best = |k: &crate::lattice::Key| {
                let (mut c, mut bs, mut bd) = (0usize, f64::MIN, f64::MIN);
                for (sk, sv, dv) in &sinks {
                    if sk.includes(k) {
                        c += 1;
                        bs = bs.max(*sv);
                        bd = bd.max(*dv);
                    }
                }
                (c, bs, bd)
            };
            for x in &l.nodes {
                if x.kind != crate::lattice::Kind::Inner || !x.expanded || x.n == 0 {
                    continue;
                }
                let (c, bs, bd) = best(&x.key);
                if c > 0 {
                    let hv = x.w / f64::from(x.n);
                    node_s[bucket(c)].add(hv, bs);
                    if c >= 10 {
                        node_d.add(hv, bd);
                    }
                }
                let mut i = 0;
                while i < x.kids.len() {
                    let var = x.kids[i].var;
                    let j = i + x.kids[i..].iter().take_while(|k| k.var == var).count();
                    let mut post: Vec<(usize, f64)> = Vec::new();
                    for k in i..j {
                        let kd = &x.kids[k];
                        if kd.dead {
                            continue;
                        }
                        let (c, bs, bd) = best(&x.key.with(kd.var as usize, kd.choice));
                        if c > 0 {
                            kid_s[bucket(c)].add(f64::from(kd.v), bs);
                            if c >= 10 {
                                kid_d.add(f64::from(kd.v), bd);
                            }
                            post.push((k, bs));
                        }
                    }
                    if post.len() >= 2 {
                        let pb = post.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
                        let pa = (i..j)
                            .filter(|&k| !x.kids[k].dead)
                            .max_by(|&a, &b| x.kids[a].logp.total_cmp(&x.kids[b].logp))
                            .unwrap();
                        let pv = post
                            .iter()
                            .map(|&(k, _)| k)
                            .max_by(|&a, &b| x.kids[a].v.total_cmp(&x.kids[b].v))
                            .unwrap();
                        c2top_v += usize::from(pv == pb);
                        c2top_n += 1;
                        cells += 1;
                        top += usize::from(pa == pb);
                        mass += f64::from(x.kids[pb].logp).exp();
                        chance += 1.0 / (i..j).filter(|&k| !x.kids[k].dead).count() as f64;
                    }
                    i = j;
                }
            }
        }
        eprintln!("prior vs posterior, {npos} positions, n1 {n1}, net {lat}");
        eprintln!("tier 1 (values for the mover):");
        t1v.show("root: net value vs search value");
        t1c.show("children n>=5: net value vs searched");
        eprintln!(
            "  children policy: KL(visits || prior) {:.3}, prior top = most visited {:.3}, prior mass on most visited {:.3} ({t1n} roots)",
            t1kl / t1n.max(1) as f64,
            t1top as f64 / t1n.max(1) as f64,
            t1pm / t1n.max(1) as f64
        );
        eprintln!(
            "  top pick = most visited ({} roots): prior {:.3}, static value {:.3}; = best searched child (n>=5, {} roots): prior {:.3}, static value {:.3}",
            t1pick_n[0],
            t1pick[0][0] as f64 / t1pick_n[0].max(1) as f64,
            t1pick[1][0] as f64 / t1pick_n[0].max(1) as f64,
            t1pick_n[1],
            t1pick[0][1] as f64 / t1pick_n[1].max(1) as f64,
            t1pick[1][1] as f64 / t1pick_n[1].max(1) as f64
        );
        eprintln!(
            "  Spearman vs searched value over children n>=5 ({rho_n} roots): prior {:.3}, static value {:.3}",
            rho_p / rho_n.max(1) as f64,
            rho_v / rho_n.max(1) as f64
        );
        eprintln!("tier 2, root lattice (posterior = best complete turn found below):");
        for (b, name) in ["1 turn", "2-9 turns", "10+ turns"].iter().enumerate() {
            node_s[b].show(&format!("node value vs best static, {name}"));
        }
        node_d.show("node value vs best deep, 10+ turns");
        for (b, name) in ["1 turn", "2-9 turns", "10+ turns"].iter().enumerate() {
            kid_s[b].show(&format!("kid value vs best static, {name}"));
        }
        kid_d.show("kid value vs best deep, 10+ turns");
        eprintln!(
            "  per-cell top pick = best turn's choice: prior {:.3}, kid value {:.3} (uniform {:.3}), prior mass on it {:.3} ({cells} cells)",
            top as f64 / cells.max(1) as f64,
            c2top_v as f64 / c2top_n.max(1) as f64,
            chance / cells.max(1) as f64,
            mass / cells.max(1) as f64
        );
    }

    #[test]
    #[ignore]
    fn lattice_onnx_parity() {
        let (Ok(lat), Ok(steps)) = (std::env::var("LATTICE_DIR"), std::env::var("STEPS_ONNX"))
        else {
            eprintln!("set LATTICE_DIR and STEPS_ONNX");
            return;
        };
        let le = OrtLatticeEval::load(Path::new(&lat), "trt", true, 1).unwrap();
        let se = crate::bfs::OnnxEval::load(Path::new(&steps), "cuda", false, "/tmp/steps_trt", 1)
            .unwrap();
        let mut s = StepState::begin(&crate::game::MinionsState::with_bid(3), 1);
        let mut states = Vec::new();
        for _ in 0..6 {
            states.push(s.clone());
            let mut l = crate::lattice::Lattice::new(s.clone()).unwrap();
            if l.terminal.is_some() {
                break;
            }
            let (sink, _, _) = l
                .descend(&le, crate::lattice::Cursor::at(0, 0.0), 1.5)
                .unwrap();
            assert!(l.trunk.is_some(), "the descent never got a trunk");
            s = l.nodes[sink as usize].state().clone();
            if s.is_terminal() {
                break;
            }
        }
        let refs: Vec<&StepState> = states.iter().collect();
        let a = le.value(&refs).unwrap();
        let views: Vec<View> = states.iter().map(|s| s.view()).collect();
        use crate::bfs::Evaluator;
        let b = se.eval(&views).unwrap();
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 2e-3, "{a:?} vs {b:?}");
        }
        eprintln!("tier-1 values {a:?} match");
        let mut l = crate::lattice::Lattice::new(states[0].clone()).unwrap();
        let mut cur = crate::lattice::Cursor::at(0, 0.0);
        if let crate::lattice::Need::Expand(n) = l.advance(&mut cur, 1.5).unwrap() {
            let (slots, node) = l.request(n);
            let req = |trunk| ExpandReq {
                root: &l.start,
                node,
                slots: &slots,
                trunk,
            };
            let fresh = le.expand(&[req(None)]).unwrap().pop().unwrap();
            let trunk = fresh.trunk.clone().expect("computed trunk");
            let cached = le
                .expand(&[req(Some(trunk.clone()))])
                .unwrap()
                .pop()
                .unwrap();
            assert!(fresh
                .logits
                .iter()
                .chain(&fresh.values)
                .all(|x| x.is_finite()));
            for (x, y) in fresh.logits.iter().zip(&cached.logits) {
                assert!(
                    (x - y).abs() < 1e-3,
                    "cached trunk differs: {:?} vs {:?}",
                    fresh.logits,
                    cached.logits
                );
            }
            let reqs: Vec<ExpandReq> = (0..5)
                .map(|i| {
                    req(if i % 2 == 0 {
                        None
                    } else {
                        Some(trunk.clone())
                    })
                })
                .collect();
            for bsz in [1usize, 2, 5] {
                let (outs, vals) = le.both(&reqs[..bsz], &refs).unwrap();
                for o in &outs {
                    for (x, y) in o.logits.iter().zip(&fresh.logits) {
                        assert!((x - y).abs() < 1e-3, "batch {bsz} differs");
                    }
                }
                assert!((vals[0].v - a[0]).abs() < 2e-3);
            }
            eprintln!(
                "logits {:?} values {:?} v {}",
                fresh.logits, fresh.values, fresh.value
            );
        }
    }

    #[test]
    fn per_model_lview_v2_meta_and_coexistence_in_same_process() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root_dir = env::temp_dir().join(format!("minions_ort_v2_test_{}_{stamp}", process::id()));
        let v1_dir = root_dir.join("gen1356");
        let v2_dir = root_dir.join("gen1366");
        let v2_lat_only = root_dir.join("v2_lat_only");
        fs::create_dir_all(&v1_dir).unwrap();
        fs::create_dir_all(&v2_dir).unwrap();
        fs::create_dir_all(&v2_lat_only).unwrap();

        fs::write(
            v1_dir.join("lattice.json"),
            r#"{"c_trunk": 96, "trunk_gather": true, "lview": true}"#,
        )
        .unwrap();
        fs::write(v1_dir.join("meta.json"), r#"{"lview": true}"#).unwrap();

        fs::write(
            v2_dir.join("lattice.json"),
            r#"{"c_trunk": 96, "trunk_gather": true, "lview": true}"#,
        )
        .unwrap();
        fs::write(
            v2_dir.join("meta.json"),
            r#"{"lview": true, "lview_v2": true}"#,
        )
        .unwrap();

        fs::write(
            v2_lat_only.join("lattice.json"),
            r#"{"c_trunk": 96, "trunk_gather": true, "lview": true, "lview_v2": true}"#,
        )
        .unwrap();

        let m1 = parse_model_meta(&v1_dir).unwrap();
        let m2 = parse_model_meta(&v2_dir).unwrap();
        let m3 = parse_model_meta(&v2_lat_only).unwrap();
        let _ = fs::remove_dir_all(&root_dir);

        assert!(m1.lview && !m1.lview_v2);
        assert!(m2.lview && m2.lview_v2);
        assert!(m3.lview && m3.lview_v2);

        // Two OrtLatticeEval instances in the same process (champion V1 + candidate V2).
        let eval_v1 = OrtLatticeEval {
            queue: Arc::new(Queue::default()),
            runners: Vec::new(),
            value_prior_tau: 0.0,
            prior_temp: 1.0,
            lview: true,
            lview_v2: false,
            cache: Some(Arc::new(T2Cache {
                shards: (0..CACHE_SHARDS).map(|_| Mutex::default()).collect(),
                cap: 1024,
            })),
        };
        let eval_v2 = OrtLatticeEval {
            queue: Arc::new(Queue::default()),
            runners: Vec::new(),
            value_prior_tau: 0.0,
            prior_temp: 1.0,
            lview: true,
            lview_v2: true,
            cache: Some(Arc::new(T2Cache {
                shards: (0..CACHE_SHARDS).map(|_| Mutex::default()).collect(),
                cap: 1024,
            })),
        };
        assert!(!eval_v1.lview_v2());
        assert!(eval_v2.lview_v2());
        assert!(!eval_lview_v2(&eval_v1));
        assert!(eval_lview_v2(&eval_v2));
        // Interleaved probes never cross-contaminate.
        assert!(!eval_lview_v2(&eval_v1));
        assert!(eval_lview_v2(&eval_v2));

        // Walk to a Stage::Spawns state with a decided spawn=0 cell and verify per-model batch assembly.
        let mut real = MinionsState::with_bid(6);
        real.turn = 1;
        let root_st = StepState::begin(&real, 19);
        let mut cur = root_st.clone();
        while cur.stage != Stage::Spawns {
            let opts = cur.options();
            cur = cur.child(opts[0]);
        }
        let skipped = cur.spawn_cells[cur.idx];
        let node_st = cur.child(0);
        assert_eq!(node_st.stage, Stage::Spawns);
        let trunk: Trunk = vec![f16::ZERO; 96 * CELLS].into();
        let slots = vec![(node_st.spawn_cells[node_st.idx], 0u8)];
        let req = ExpandReq {
            root: &root_st,
            node: &node_st,
            slots: &slots,
            trunk: Some(trunk),
        };

        let reqs = [req];

        let pb1 = prepare_batch(
            &reqs,
            &[&root_st],
            eval_v1.lview,
            eval_v1.lview_v2,
            0.0,
            eval_v1.cache.as_deref(),
        );
        let pb2 = prepare_batch(
            &reqs,
            &[&root_st],
            eval_v2.lview,
            eval_v2.lview_v2,
            0.0,
            eval_v2.cache.as_deref(),
        );

        let skip_idx = (LV_SPAWN_SKIP * CELLS + skipped as usize) as i32;
        assert!(!pb1.batch.nidx.contains(&skip_idx));
        assert!(pb2.batch.nidx.contains(&skip_idx));
        for k in [3, 6, 8, 11, 13, 14, 15] {
            assert_eq!(pb1.batch.nscal[k].to_bits(), 0f32.to_bits());
            assert_eq!(pb1.batch.rscal[k].to_bits(), 0f32.to_bits());
        }
        assert_eq!(pb2.batch.nscal[14], 1.0);
        assert!(pb2.batch.nscal[15] > 0.0);
        assert_ne!(pb2.batch.rscal[3], 0.0);
        assert_ne!(pb1.keys[0], pb2.keys[0]);
    }
}
