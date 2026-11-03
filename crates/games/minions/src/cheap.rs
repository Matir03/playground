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
    /// `pwi=`: the widening constant below the root (pw_c then applies at the root only). Wide interior widening
    /// costs a walk turn per child at every interior node (2026-11-01: pw64 everywhere built up to 15 GB of walks
    /// in one search); None: pw_c everywhere.
    pub pwi: Option<f32>,
    /// `wod=1` (widen on demand, 2026-11-01): a visit reaching a node allowed to widen generates ONE new turn and
    /// descends into it -- the new turn is the visit's GPU leaf (in the wave's batch, with virtual loss) -- instead
    /// of filling the node to its widening limit with NNUE-only children (~2.5 widenings per visit, most never
    /// GPU-valued). Every generated turn is GPU-valued; widenings per visit <= 1.
    pub wod: bool,
    /// `bpp=p` (2026-11-02): visit-weighted power-mean backup over the GPU-valued children,
    /// (sum n_c x_c^p / sum n_c)^(1/p) with x_c = 1 - q_c, instead of the max (None = max). The cheap player LOSES
    /// strength from 2000 to 4000 visits (-0.083 over 3 seeds) while production gains (+0.07): max over many
    /// one-visit children is the suspect.
    pub bpp: Option<f32>,
    /// `vlk=` virtual-loss kind for in-flight tier-1 visits (2026-11-02; the default loss costs ~0.10 at 2000
    /// visits over 3 seeds): 0 loss (pending visits scale the child's value toward 0), 1 visit-only (pending
    /// visits count in the exploration term, value unchanged), 2 none.
    pub vlk: u8,
    /// `sel=` tier-1 selection (2026-11-02, the user's idea: sample instead of virtual loss, so in-flight
    /// descents spread on their own): 0 deterministic PUCT; 1 sample from the regularized policy pi-bar
    /// (Grill et al. 2020: pi_a = lambda p_a / (alpha - q_a), lambda = c1 sqrt(N) / (N + K), alpha by bisection);
    /// 2 Thompson: argmax of q_a + N(0, ts_a / n_a + ts_b) draws (bsn's per-child Gaussians).
    /// 3 / 4: 1 / 2 for a wave's later in-flight descents only (the first stays deterministic).
    pub sel: u8,
    /// `stau=`: the prior temperature for sel's pi-bar (None: tau1). With fpu 0 every unvisited turn ties at the
    /// parent's value, so pi-bar splits them by prior; tau1 1.0 makes that ~uniform over hundreds of children.
    pub stau: Option<f32>,
    /// `sdepth=d`: sel samples only at tree depth < d (1 = the root only); deeper selection stays deterministic.
    /// Sampled descents into fresh subtrees each trigger a full first-visit widening (round 4: 11.7k t1 nodes vs 3.8k).
    pub sdepth: u32,
    /// `inf=k`: this player's own tier-1 visits in flight (overrides --lattice-inflight, which sets BOTH players).
    pub inf: Option<usize>,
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
    /// Tier-1 selection by refutation balance (production's bsn, 2026-11-01 port): each child ~ N(1 - q, ts_a / n
    /// + ts_b); v* = the median of their max; the leader scores P(below v*), the others P(above v*). Unvisited NNUE
    /// turns are one-visit arms (cheap widenings do not visit what they add).
    pub bsn: bool,
    pub ts_a: f32,
    pub ts_b: f32,
    /// > 0 (user 2026-11-01: CDFs on the NNUE's output to save GPU visits; needs a slot head): a descent that would
    /// spend a GPU call on an unvisited turn backs up without one when P(its value > the best GPU-valued sibling)
    /// < scr, from the NNUE value and the slot head's sd (logit scale). Re-checked at every selection.
    pub scr: f32,
    /// With a slot head: option values from its means too (the lazy walk's leaf values included), not per-child
    /// forwards.
    pub slot_values: bool,
    /// The trunk head (n8head.bin beside the net): each tier-1 node's walk
    /// starts from an accumulator biased by its trunk image's projection.
    pub head: Option<Arc<crate::nnue8::TrunkHead>>,
    /// A per-node slot head (`slot=<slot.bin>`, trained on this net's transformer): option values and priors from
    /// one forward per node instead of one per option.
    pub slot: Option<Arc<crate::nnue8::SlotHead>>,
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
    /// `et=1` (the user's design, 2026-10-31): energy tier 1 with partial
    /// visits. A tier-1 visit descends the node's walk (its partial
    /// commitments) by PUCT with the energies as priors; every walk option
    /// keeps the visit count and mean of the tier-1 values backed up through
    /// it (a visit to a turn is a visit to each of its prefixes); a leaf
    /// that is already a tier-1 child goes one turn deeper, a new one is a
    /// widening (no widening schedule). The pick is the most visited turn.
    /// Needs `ws=1` and deferred legality.
    pub et: bool,
    /// et: an unvisited option's Q -- None: its NNUE value; Some(d): the
    /// node's mean minus d (`uq=d`).
    pub uq: Option<f32>,
    /// `rx=` how a deferred check's illegal turn kills its walk ancestors (2026-11-03: the exact bottom-up
    /// prefix checks were ~85% of the check cost, ~390 us per tier-1 visit): 0 exact (prefix_feasible), 1 cheap
    /// (lite_feasible at the walk's lite level), 2 none (only the declaration dies).
    pub rx: u8,
    /// `fc=` forward checking in the walk (2026-11-03: ~7 of every 8 walk descents ended in a declaration the
    /// leaf's lite check rejected, ~25 per tier-1 visit): a new fates/moves node whose prefix fails
    /// lite_feasible (1 kill-reach + Hall, 2 + positional) is cut before it is built. 3: 1 + the exact search once
    /// per complete fate set (the first moves node; a kill set lite allows but no moves achieve otherwise leaves an
    /// exponential moves subtree to cut through), 4: 2 + that. 0 off.
    pub fc: u8,
    /// `fxt=T` (with fc): a fates/moves walk node with T forward cuts below it gets one exact prefix check, killing
    /// its subtree when the prefix cannot realize (the hard tail: lite passes kill sets no moves achieve). 0 off.
    pub fxt: u32,
    /// `wq=1` (the user's rule, 2026-10-31): a walk node's Q is the max of
    /// its live options' Qs -- a child node's Q, a tier-1 turn's Q (et), an
    /// unvisited option's NNUE value -- with exhausted options (dead or
    /// finished subtrees, illegal / already generated turns) left out.
    /// Default on with et (wq=0: the mean of the tier-1 values through
    /// each option); off in the old walk (max of generated turns).
    pub wq: Option<bool>,
    /// et `cal=1`: unvisited options' NNUE values shifted by the walk's mean
    /// (tier-1 first value - NNUE value) over its turns valued so far (the
    /// NNUE runs optimistic against the GPU).
    pub cal: bool,
    /// wq `fr=d`: an unvisited option's Q is its parent's seed minus d (an
    /// FPU reduction; 0 = the user's rule as stated).
    pub fr: f32,
    /// et pick (`pk=`): 0 most visited; 1 best mean among turns with >= 2
    /// visits; 2 best lower bound mean - 0.1/sqrt(n); 3 best first (1-ply)
    /// GPU value.
    pub pick: u8,
    /// et verification (`sh=f`, `shk=k`): the last fraction f of the visits
    /// go to the top k root turns by first (1-ply) GPU value, in sequential
    /// halving rounds by mean; the pick is the best mean among the last
    /// ones (the 1-ply max over many turns is optimistic). 0: off.
    pub sh: f32,
    pub shk: u32,
    /// Diagnostic (`sq=1`): log the root turns in creation order -- (first
    /// GPU value or null, NNUE value), root mover's side.
    pub log_seq: bool,
    /// `lz=1` (needs wq, ws and energy stacks): a new walk node values only
    /// its options' energies (their own values are never read under the seed
    /// rule); its own value (its seed) is one forward at its creation, and a
    /// leaf turn's value one forward when it is reached. Same search, about
    /// half the layer-stack work.
    pub lazy: bool,
    /// `rp=p` (qprp2's rp2 in the walk): with probability p a widening starts
    /// at the declaration-complete walk node of a Thompson-drawn GPU-valued
    /// child (its spawns re-drawn; ws=1): a new turn sharing a long prefix,
    /// a few new walk nodes instead of ~10.
    pub rp: f32,
}

impl CheapCfg {
    /// One `key=value` option of the `cheap=` spec (main.rs; the GPU-free bench).
    pub fn set_opt(&mut self, k: &str, v: &str) -> anyhow::Result<()> {
        if k == "slot" {
            self.slot = Some(Arc::new(crate::nnue8::SlotHead::load(
                std::path::Path::new(v),
            )?));
            return Ok(());
        }
        let x = v.parse::<f32>()?;
        match k {
            "r" => self.t2_ratio = Some(x),
            "k" => self.pool_k = x as u32,
            "c2" => self.c2 = x,
            "t2" => self.tau2 = x,
            "c1" => self.c1 = x,
            "fpu" => self.fpu = Some(x),
            "tries" => self.max_tries = x as u32,
            "defer" => self.defer = x != 0.0,
            "lite" => self.lite = x as u8,
            // diagnostic: GPU-value every widened turn (as cheapg=)
            "gw" => self.gpu_widen = x != 0.0,
            "fb" => self.fb = x as u8,
            "ws" => self.ws = x != 0.0,
            "nk" => self.necro = x != 0.0,
            "et" => self.et = x != 0.0,
            "cal" => self.cal = x != 0.0,
            "fr" => self.fr = x,
            "pk" => self.pick = x as u8,
            "sq" => self.log_seq = x != 0.0,
            "lz" => self.lazy = x != 0.0,
            "rp" => self.rp = x,
            "sh" => self.sh = x,
            "shk" => self.shk = x as u32,
            "wq" => self.wq = Some(x != 0.0),
            "bsn" => self.bsn = x != 0.0,
            "pwi" => self.pwi = Some(x),
            "wod" => self.wod = x != 0.0,
            "bpp" => self.bpp = Some(x),
            "vlk" => self.vlk = x as u8,
            "sel" => self.sel = x as u8,
            "stau" => self.stau = Some(x),
            "sdepth" => self.sdepth = x as u32,
            "inf" => self.inf = Some(x as usize),
            "scr" => self.scr = x,
            "slv" => self.slot_values = x != 0.0,
            "tsa" => self.ts_a = x,
            "tsb" => self.ts_b = x,
            "uq" => self.uq = (x >= 0.0).then_some(x),
            "rx" => self.rx = x as u8,
            "fc" => self.fc = x as u8,
            "fxt" => self.fxt = x as u32,
            _ => anyhow::bail!("cheap option {k}?"),
        }
        Ok(())
    }

    pub fn new(net: Arc<Net8>) -> Self {
        CheapCfg {
            net,
            c2: 1.0,
            tau2: 0.03,
            c1: 1.5,
            tau1: 0.05,
            pw_c: 16.0,
            pwi: None,
            wod: false,
            bpp: None,
            vlk: 0,
            sel: 0,
            stau: None,
            sdepth: u32::MAX,
            inf: None,
            pw_alpha: 0.5,
            max_tries: 32,
            gpu_widen: false,
            t2_ratio: None,
            pool_k: 0,
            fpu: None,
            bsn: false,
            ts_a: 0.0135,
            ts_b: 0.0009,
            scr: 0.0,
            slot_values: false,
            head: None,
            slot: None,
            fb: 0,
            ws: false,
            necro: true,
            defer: true,
            lite: 1,
            et: false,
            uq: None,
            rx: 0,
            fc: 0,
            fxt: 0,
            wq: None,
            cal: false,
            fr: 0.0,
            pick: 0,
            sh: 0.0,
            shk: 8,
            log_seq: false,
            lazy: false,
            rp: 0.0,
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
    /// The options' value sds (logit scale) from the slot head; empty without one.
    sds: Vec<f32>,
    kids: Vec<u32>,
    n: u32,
    best: f32,
    n_done: u32,
    done: bool,
    /// Known completable (a legal declaration below it was realized).
    valid: bool,
    /// The last move: its options are declarations (leaves of the walk).
    last_move: bool,
    /// et: per option, tier-1 visits through it and their value sum (walk
    /// root mover), and the tier-1 child a leaf option became (NONE).
    en: Vec<u32>,
    ew: Vec<f32>,
    t1: Vec<u32>,
    /// wq: the node's Q (max over its live options), and per option the
    /// tier-1 Q of the turn it became (et).
    mq: f32,
    lq: Vec<f32>,
    /// wq: the node's seed -- its initial value (the NNUE's value of it from
    /// its parent; at the walk root the tier-1 node's GPU value): every
    /// unvisited option's Q (the user's rule, 2026-10-31).
    seed: f32,
    seed_nnue: bool,
    /// fxt: forward cuts below this node, and whether it had its exact check.
    cuts: u32,
    xchk: bool,
}

/// Per tier-1 node: the walk over its turn's variables.
pub struct Walk {
    nodes: Vec<WNode>,
    /// [`CheapCfg::ws`] and the lite level for declarations' children.
    ws: bool,
    lite_level: u8,
    /// [`CheapCfg::rx`].
    rx: u8,
    /// [`CheapCfg::fc`], and the nodes it cut.
    fc: u8,
    pub fcut: u32,
    fxt: u32,
    pub fxt_kills: u32,
    /// The trunk head's accumulator bias for this turn start.
    bias: Option<Vec<i16>>,
    /// The root's accumulator. Nodes keep none (2 KB each, over half a
    /// node): a descent carries a running one, updated from the stored
    /// feature lists.
    root_acc: Acc,
    /// [`CheapCfg::et`], and the tier-1 child a descent ended at.
    et: bool,
    wq: bool,
    hit: Option<u32>,
    /// rp: the prefix the next descent starts from (taken by it).
    pub start: Option<Vec<(u32, usize)>>,
    /// [`CheapCfg::lazy`] (in force).
    lazy: bool,
    /// [`CheapCfg::fr`].
    fr: f32,
    /// cal: the NNUE offset (sum of tier-1 minus NNUE, and its count).
    off: (f32, u32),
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
    /// Memory breakdown: (nodes, WNode structs, StepState inline, StepState heap, feats, other vecs).
    pub fn bytes_breakdown(&self) -> [usize; 6] {
        let mut b = [0usize; 6];
        for n in &self.nodes {
            let (v, o) = n.state.heap_bytes();
            b[0] += 1;
            b[1] += std::mem::size_of::<WNode>();
            b[2] += std::mem::size_of::<StepState>();
            b[3] += v + o;
            b[4] += n.feats.capacity() * 2;
            b[5] +=
                n.opts.capacity() + (n.vals.capacity() + n.pri.capacity() + n.kids.capacity()) * 4;
        }
        b
    }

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
    /// Walk-step scratch: the options' prior weights.
    pw: Vec<f32>,
    pub isa: Isa,
    pub sc: Scratch,
    pub tmp: Acc,
    pub add: Vec<u16>,
    pub sub: Vec<u16>,
    pub evals: u64,
    /// Children whose features the incremental delta could not give (recomputed from scratch).
    pub delta_fallbacks: u64,
    /// A reused child state (StepState::assign_light) for child valuation.
    pub scratch: Option<StepState>,
    /// [`CheapCfg::slot`], when set.
    pub slot: Option<Arc<crate::nnue8::SlotHead>>,
    /// Nodes valued by the slot head.
    pub slot_nodes: u64,
    /// The last slot-valued node's option sds (taken by Walk::push).
    pub last_sds: Vec<f32>,
    /// [`CheapCfg::slot_values`].
    pub slot_values: bool,
    /// Child valuation time split (ns): state step, features, NNUE.
    pub ns: [u64; 3],
}

impl Ctx {
    pub fn new(net: &Net8) -> Ctx {
        Ctx {
            pw: Vec::new(),
            isa: crate::nnue8::detect(),
            sc: net.scratch(),
            tmp: Acc::zeros(net.l1),
            add: Vec::new(),
            sub: Vec::new(),
            evals: 0,
            delta_fallbacks: 0,
            scratch: None,
            slot: None,
            slot_nodes: 0,
            last_sds: Vec::new(),
            slot_values: false,
            ns: [0; 3],
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// FEAT_MISMATCH: child_feats results that differed from feats_of (CHEAP_FEATCHK=1 checks every one).
/// A/B switch for benches: full feats_of for new walk nodes (the old path).
pub static FULL_FEATS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static FEAT_MISMATCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bench: thread time in walk options cut by forward checking (clone + step + lite check).
pub static FC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A child's features from its parent's (the incremental step delta, 2026-11-03: a full feats_of per new walk node
/// was most of the walk's feature time), and in `add`/`sub` the accumulator delta; feats_of + diff when the delta
/// does not apply.
fn child_feats(
    parent: &StepState,
    pf: &[u16],
    c: &StepState,
    add: &mut Vec<u16>,
    sub: &mut Vec<u16>,
) -> Vec<u16> {
    if !FULL_FEATS.load(std::sync::atomic::Ordering::Relaxed)
        && crate::nnue8::step_delta(parent, pf, c, add, sub)
    {
        let mut v: Vec<u16> = Vec::with_capacity(pf.len() + add.len());
        v.extend(pf.iter().copied().filter(|f| !sub.contains(f)));
        v.extend_from_slice(add);
        v.sort_unstable();
        static CHK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CHK.get_or_init(|| std::env::var_os("CHEAP_FEATCHK").is_some()) && v != feats_of(c) {
            FEAT_MISMATCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        return v;
    }
    let cf = feats_of(c);
    diff(pf, &cf, add, sub);
    cf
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
    child_values_e(net, cx, st, feats, acc, opts, None, true)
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
    values: bool,
) -> Vec<f32> {
    cx.last_sds.clear();
    if let Some(sh) = cx.slot.clone() {
        if !opts.is_empty() && st.stage != Stage::Terminal {
            let (stage, cell) = crate::nnue8::SlotHead::var_of(st);
            let (mut pri, mut mean, mut sds) = (Vec::new(), Vec::new(), Vec::new());
            // SLOT2: each option's feature delta (its child minus this node), as the per-child path computes it
            let deltas: Option<Vec<(Vec<u16>, Vec<u16>)>> = sh.has_delta().then(|| {
                opts.iter()
                    .map(|&o| {
                        let mut c = cx.scratch.take().unwrap_or_else(|| st.clone());
                        c.assign_light(st);
                        let _ = c.raw_step(o, false);
                        let (mut ad, mut sb) = (Vec::new(), Vec::new());
                        if !crate::nnue8::step_delta(st, feats, &c, &mut ad, &mut sb) {
                            diff(feats, &feats_of(&c), &mut ad, &mut sb);
                        }
                        cx.scratch = Some(c);
                        (ad, sb)
                    })
                    .collect()
            });
            sh.outputs_sd(
                acc,
                stage,
                cell,
                opts,
                &mut pri,
                &mut mean,
                Some(&mut sds),
                deltas.as_deref(),
            );
            cx.last_sds = sds;
            cx.evals += 1;
            cx.slot_nodes += 1;
            if let Some(e) = energy.as_deref_mut() {
                e.extend_from_slice(&pri);
            }
            return if values || cx.slot_values {
                mean.iter().map(|&m| sigmoid(m)).collect()
            } else {
                vec![f32::NAN; opts.len()]
            };
        }
    }
    opts.iter()
        .map(|&o| {
            let t0 = crate::clock::Tick::now();
            let mut c = cx.scratch.take().unwrap_or_else(|| st.clone());
            c.assign_light(st);
            let r = c.raw_step(o, false);
            let b = bucket(st, r, &c);
            let t1 = crate::clock::Tick::now();
            if !crate::nnue8::step_delta(st, feats, &c, &mut cx.add, &mut cx.sub) {
                let cf = feats_of(&c);
                diff(feats, &cf, &mut cx.add, &mut cx.sub);
                cx.delta_fallbacks += 1;
            }
            let t2 = crate::clock::Tick::now();
            net.update(cx.isa, acc, &cx.add, &cx.sub, &mut cx.tmp);
            cx.evals += 1;
            let v = if values {
                sigmoid(net.eval(cx.isa, &cx.tmp, b, &mut cx.sc))
            } else {
                f32::NAN
            };
            if let Some(e) = energy.as_deref_mut() {
                e.push(net.eval(cx.isa, &cx.tmp, 4 + b, &mut cx.sc));
            }
            cx.ns[0] += t0.ns().saturating_sub(t1.ns());
            cx.ns[1] += t1.ns().saturating_sub(t2.ns());
            cx.ns[2] += t2.ns();
            cx.scratch = Some(c);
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
        seed: f32,
    ) -> Walk {
        let mut w = Walk {
            nodes: Vec::new(),
            ws: cfg.ws && cfg.defer,
            lite_level: cfg.lite,
            rx: cfg.rx,
            fc: cfg.fc,
            fcut: 0,
            fxt: cfg.fxt,
            fxt_kills: 0,
            bias,
            root_acc: Acc::zeros(net.l1),
            et: cfg.et,
            wq: cfg.wq.unwrap_or(cfg.et),
            hit: None,
            start: None,
            lazy: cfg.lazy && cfg.ws && cfg.wq.unwrap_or(cfg.et) && net.stacks.len() >= 8,
            fr: cfg.fr,
            off: (0.0, 0),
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
        w.push(net, cx, root.clone(), feats, &acc, seed, false);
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
        seed: f32,
        seed_nnue: bool,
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
            !self.lazy,
        );
        let last_move = state.stage == Stage::Moves && state.idx + 1 == state.friends.len();
        let done = opts.is_empty();
        let m = if self.et { opts.len() } else { 0 };
        self.nodes.push(WNode {
            mq: seed - self.fr + if seed_nnue { self.offset() } else { 0.0 },
            seed,
            seed_nnue,
            lq: vec![0.0; m],
            en: vec![0; m],
            ew: vec![0.0; m],
            t1: vec![NONE; m],
            kids: vec![NONE; opts.len()],
            state,
            feats,
            opts,
            vals,
            pri,
            sds: std::mem::take(&mut cx.last_sds),
            n: 0,
            best: -1.0,
            n_done: 0,
            done,
            valid: false,
            last_move,
            cuts: 0,
            xchk: false,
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
        if let Some(pre) = self.start.take() {
            // rp: start below a prefix (the accumulator carried along it)
            let mut y = 0u32;
            let mut ok = !pre.is_empty();
            for &(q, i) in &pre {
                let k = self.nodes[q as usize].kids[i];
                if q != y || k == NONE || k == LEAF_DONE || self.nodes[k as usize].done {
                    ok = false;
                    break;
                }
                diff(
                    &self.nodes[q as usize].feats,
                    &self.nodes[k as usize].feats,
                    &mut cx.add,
                    &mut cx.sub,
                );
                net.update(cx.isa, &run, &cx.add, &cx.sub, &mut nxt);
                std::mem::swap(&mut run, &mut nxt);
                y = k;
            }
            if ok {
                path = pre;
                x = y;
            } else {
                run = self.root_acc.clone();
            }
        }
        loop {
            let nd = &self.nodes[x as usize];
            let is_live = |i: usize| {
                nd.kids[i] == NONE
                    || (nd.kids[i] != LEAF_DONE && !self.nodes[nd.kids[i] as usize].done)
            };
            if !(0..nd.opts.len()).any(is_live) {
                // can happen when a leaf option was finished via its own node
                let p = path.clone();
                self.finish(&p, x);
                self.refresh_q(&p);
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
            // the prior's unnormalized weights, once per step (they were recomputed twice per comparison)
            let mut ew = std::mem::take(&mut cx.pw);
            ew.clear();
            ew.extend(pl.iter().map(|&a| ((a - m) / t2).exp()));
            let z: f32 = ew.iter().sum();
            let sq = (nd.n as f32 + 1.0).sqrt();
            // et: the node's mean over its visited options (unvisited FPU)
            let (sw, sn) = nd
                .en
                .iter()
                .zip(&nd.ew)
                .fold((0f32, 0u32), |(w, n), (&k, &x)| (w + x, n + k));
            let mean = if sn > 0 { sw / sn as f32 } else { 0.5 };
            let score = |a: usize| {
                if self.et {
                    let (n, q) = match nd.en[a] {
                        _ if self.wq => (nd.en[a], self.opt_q(nd, a)),
                        0 => (0, cfg.uq.map_or(v[a], |d| mean - d)),
                        k => (k, nd.ew[a] / k as f32),
                    };
                    return q + cfg.c2 * ew[a] / z * sq / (1.0 + n as f32);
                }
                let (n, q) = match nd.kids[a] {
                    // wq (the user's rule): an unvisited option is worth the parent's seed
                    NONE if self.wq => (0, self.opt_q(nd, a)),
                    c if self.wq && c != LEAF_DONE && self.nodes[c as usize].n == 0 => (
                        0,
                        nd.seed - self.fr + if nd.seed_nnue { self.offset() } else { 0.0 },
                    ),
                    NONE => (0, v[a]),
                    c if self.nodes[c as usize].n == 0 => (0, v[a]),
                    c if self.wq => (self.nodes[c as usize].n, self.nodes[c as usize].mq),
                    c => (
                        self.nodes[c as usize].n,
                        self.nodes[c as usize].best.max(0.0),
                    ),
                };
                q + cfg.c2 * ew[a] / z * sq / (1.0 + n as f32)
            };
            // the best live option (the last of equal maxima, as max_by)
            let mut i = usize::MAX;
            let mut bs = f32::NEG_INFINITY;
            for a in 0..nd.opts.len() {
                if !is_live(a) {
                    continue;
                }
                let sc = score(a);
                if i == usize::MAX || sc.total_cmp(&bs).is_ge() {
                    i = a;
                    bs = sc;
                }
            }
            cx.pw = ew;
            path.push((x, i));
            if nd.last_move && !self.ws {
                return Some((path, None));
            }
            if self.et && nd.t1[i] != NONE {
                // a turn tier 1 already has: the visit goes on into it
                self.hit = Some(nd.t1[i]);
                return Some((path, None));
            }
            x = match nd.kids[i] {
                NONE => {
                    let tfc = crate::clock::Tick::now();
                    let mut c = nd.state.clone();
                    let o = nd.opts[i];
                    let r = if nd.last_move {
                        // ws: the declaration's assumed post-attack board
                        c.raw_step_assumed(o, self.lite_level)
                    } else {
                        c.raw_step(o, nd.state.stage == Stage::Spawns)
                    };
                    if r != RawStep::More {
                        if r == RawStep::Leaf && self.lazy && nd.vals[i].is_nan() {
                            // lazy: the turn's value, now that it is reached
                            let b = bucket(&nd.state, r, &c);
                            let cf = feats_of(&c);
                            diff(&nd.feats, &cf, &mut cx.add, &mut cx.sub);
                            net.update(cx.isa, &run, &cx.add, &cx.sub, &mut nxt);
                            cx.evals += 1;
                            let v = sigmoid(net.eval(cx.isa, &nxt, b, &mut cx.sc));
                            self.nodes[x as usize].vals[i] = v;
                        }
                        // a complete turn, or an illegal declaration (lite)
                        return Some((path, Some((c, r))));
                    }
                    if self.fc > 0
                        && matches!(c.stage, Stage::Fates | Stage::Moves)
                        && (!c.lite_feasible(self.fc == 2 || self.fc >= 4)
                            || self.fc >= 3
                                && c.stage == Stage::Moves
                                && c.idx == 0
                                && !c.prefix_feasible())
                    {
                        // forward checking: the prefix cannot realize; the option dies here
                        self.fcut += 1;
                        FC_NS.fetch_add(tfc.ns(), std::sync::atomic::Ordering::Relaxed);
                        path.pop();
                        let nd = &mut self.nodes[x as usize];
                        nd.kids[i] = LEAF_DONE;
                        nd.vals[i] = -1.0;
                        nd.n_done += 1;
                        if nd.n_done >= nd.opts.len() as u32 {
                            let p = path.clone();
                            self.finish(&p, x);
                            self.refresh_q(&p);
                            return None;
                        }
                        if self.fxt > 0 {
                            // cuts piling up below a prefix: one exact check of the highest such ancestor
                            self.nodes[x as usize].cuts += 1;
                            for &(q, _) in &path {
                                self.nodes[q as usize].cuts += 1;
                            }
                            let chain: Vec<u32> = path.iter().map(|&(q, _)| q).chain([x]).collect();
                            for (j, &q) in chain.iter().enumerate() {
                                let nq = &self.nodes[q as usize];
                                if q == 0 || nq.xchk || nq.valid || nq.done || nq.cuts < self.fxt {
                                    continue;
                                }
                                if !matches!(nq.state.stage, Stage::Fates | Stage::Moves) {
                                    continue;
                                }
                                self.nodes[q as usize].xchk = true;
                                self.exact += 1;
                                if self.nodes[q as usize].state.prefix_feasible() {
                                    continue;
                                }
                                self.fxt_kills += 1;
                                let pp = path[..j].to_vec();
                                self.finish(&pp, q);
                                self.refresh_q(&pp);
                                return None;
                            }
                        }
                        continue;
                    }
                    let cf = child_feats(&nd.state, &nd.feats, &c, &mut cx.add, &mut cx.sub);
                    let b = bucket(&nd.state, RawStep::More, &c);
                    net.update(cx.isa, &run, &cx.add, &cx.sub, &mut nxt);
                    let sd = if self.lazy && nd.vals[i].is_nan() {
                        // lazy: the node's own value (its seed), one forward (slv: the slot mean instead)
                        cx.evals += 1;
                        sigmoid(net.eval(cx.isa, &nxt, b, &mut cx.sc))
                    } else {
                        nd.vals[i]
                    };
                    let k = self.push(net, cx, c, cf, &nxt, sd, true);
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
                self.refresh_q(&p);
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
        self.refresh_q(path);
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
            if self.rx >= 2 || self.nodes[q as usize].valid || self.nodes[q as usize].done {
                break;
            }
            if self.rx == 1 {
                self.lite += 1;
                if self.lite_level == 0
                    || self.nodes[q as usize]
                        .state
                        .lite_feasible(self.lite_level >= 2)
                {
                    break;
                }
            } else {
                self.exact += 1;
                if self.nodes[q as usize].state.prefix_feasible() {
                    self.nodes[q as usize].valid = true;
                    break;
                }
            }
            let pp = path[..j].to_vec();
            self.finish(&pp, q);
        }
        self.refresh_q(path);
    }

    /// et: one descent to a turn. Old(c): an existing tier-1 child; New: a
    /// complete turn (next position, NNUE value) not yet checked exactly;
    /// None: exhausted, or `max_tries` illegal descents in a row.
    pub fn et_select(&mut self, net: &Net8, cx: &mut Ctx, cfg: &CheapCfg) -> EtSel {
        for _ in 0..cfg.max_tries {
            let Some((path, leaf)) = self.descend(net, cx, cfg) else {
                if self.nodes[0].done {
                    self.exhausted = true;
                    return EtSel::None;
                }
                continue;
            };
            if let Some(c) = self.hit.take() {
                return EtSel::Old(c, path);
            }
            let Some((s, r)) = leaf else {
                return EtSel::None;
            };
            if r == RawStep::Illegal {
                self.illegal += 1;
                self.close(&path, None);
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
                self.refresh_q(&path);
                continue;
            }
            let &(p, i) = path.last().unwrap();
            let v = self.nodes[p as usize].vals[i];
            return EtSel::New(s.raw_finish(), v, path);
        }
        EtSel::None
    }

    /// wq: option `a`'s Q at `nd` (None: exhausted).
    fn opt_q_live(&self, nd: &WNode, a: usize) -> Option<f32> {
        match nd.kids[a] {
            LEAF_DONE => None,
            NONE if self.et && nd.t1[a] != NONE => Some(nd.lq[a]),
            NONE => Some(nd.seed - self.fr + if nd.seed_nnue { self.offset() } else { 0.0 }),
            k if self.nodes[k as usize].done => None,
            k => Some(self.nodes[k as usize].mq),
        }
    }

    /// cal: the mean tier-1 minus NNUE gap so far (0 without cal).
    fn offset(&self) -> f32 {
        match self.off {
            (_, 0) => 0.0,
            (s, n) => s / n as f32,
        }
    }

    /// cal: a turn's first tier-1 value `v` against its NNUE value `nnue`.
    pub fn calibrate(&mut self, v: f32, nnue: f32) {
        self.off.0 += v - nnue;
        self.off.1 += 1;
    }

    fn opt_q(&self, nd: &WNode, a: usize) -> f32 {
        self.opt_q_live(nd, a).unwrap_or(-1.0)
    }

    /// wq: recompute the max Qs bottom-up along `path`.
    pub fn refresh_q(&mut self, path: &[(u32, usize)]) {
        if !self.wq {
            return;
        }
        for &(q, _) in path.iter().rev() {
            let nd = &self.nodes[q as usize];
            let m = (0..nd.opts.len())
                .filter_map(|a| self.opt_q_live(nd, a))
                .fold(-1.0f32, f32::max);
            self.nodes[q as usize].mq = m;
        }
    }

    /// et: the turn at the end of `path` now has tier-1 Q `v` (walk root
    /// mover's side).
    pub fn et_leaf(&mut self, path: &[(u32, usize)], v: f32) {
        if let Some(&(p, i)) = path.last() {
            self.nodes[p as usize].lq[i] = v;
        }
        self.refresh_q(path);
    }

    /// et: the leaf at the end of `path` became tier-1 child `c`.
    pub fn et_attach(&mut self, path: &[(u32, usize)], c: u32) {
        let &(p, i) = path.last().unwrap();
        self.nodes[p as usize].t1[i] = c;
    }

    /// et: a visit through `path` (virtual until its value is added).
    pub fn et_visit(&mut self, path: &[(u32, usize)]) {
        for &(q, i) in path {
            let nd = &mut self.nodes[q as usize];
            nd.n += 1;
            nd.en[i] += 1;
        }
    }

    /// et: a visit's value (walk root mover) through `path`.
    pub fn et_value(&mut self, path: &[(u32, usize)], v: f32) {
        for &(q, i) in path {
            self.nodes[q as usize].ew[i] += v;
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
        // tries: declarations that came out illegal; dead ends (forward checking cut a node's last option, or an
        // empty node) prune the walk as they go, so they get their own, larger budget
        let (mut tries, mut dead) = (0u32, 0u32);
        while tries < cfg.max_tries {
            let Some((path, leaf)) = self.descend(net, cx, cfg) else {
                // only a done root is the end of the walk
                if self.nodes[0].done {
                    self.exhausted = true;
                    return None;
                }
                dead += 1;
                if dead >= 4 * cfg.max_tries {
                    return None;
                }
                continue;
            };
            tries += 1;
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
                self.refresh_q(&path);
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
                self.refresh_q(&path);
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

/// A legal turn when a search found none (see `search`): a fresh walk with exact legality.
fn fallback_turn(
    start: &StepState,
    cfg: &CheapCfg,
    cx: &mut Ctx,
    t0: std::time::Instant,
) -> anyhow::Result<(StepState, serde_json::Value)> {
    let net = cfg.net.as_ref();
    let mut c2 = cfg.clone();
    c2.rx = 0;
    c2.fc = 0;
    c2.defer = false;
    c2.slot = None;
    c2.max_tries = 4096;
    let slot = cx.slot.take();
    let mut w = Walk::new(net, cx, start, None, &c2, 0.5);
    let mut out = None;
    for _ in 0..4096 {
        let Some((s, _, _)) = w.next_turn(net, cx, &c2) else {
            break;
        };
        if s.turn_realizes_from(start) {
            out = Some(s);
            break;
        }
    }
    cx.slot = slot;
    let s =
        out.ok_or_else(|| anyhow::anyhow!("cheap search: no legal turn found (even exactly)"))?;
    Ok((
        s,
        serde_json::json!({"fallback": true, "visits": 0, "secs": t0.elapsed().as_secs_f64()}),
    ))
}

pub enum EtSel {
    Old(u32, Vec<(u32, usize)>),
    New(StepState, f32, Vec<(u32, usize)>),
    None,
}

struct T1Node {
    state: StepState,
    /// et: the sum of its visits' values (its mover's side).
    w: f32,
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
    /// The NNUE value's sd (logit scale) for the turn that led here (slot head), NaN if unknown.
    nsd: f32,
    /// bsn: the cached v* and the visits / children it was computed at (recomputed after either grows by 1/16).
    bs_v: f64,
    bs_n: u32,
    bs_k: u32,
    /// Tier-1 visits in flight through this node (in this wave's GPU batch, not yet backed up): virtual loss, as
    /// production's tier 1 (a pending visit counts as a loss to the parent choosing it).
    vl: u32,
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
    cx.slot = cfg.slot.clone();
    cx.slot_values = cfg.slot_values;
    let t0 = std::time::Instant::now();
    if cfg.et {
        return search_et(start, cfg, eval, n1, inflight);
    }
    let mut nodes = vec![T1Node {
        w: 0.0,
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
        nsd: f32::NAN,
        bs_v: f64::NAN,
        bs_n: 0,
        bs_k: 0,
        vl: 0,
    }];
    let (mut t_walk, mut t_gpu) = (0f64, 0f64);
    let mut pw_c = cfg.pw_c;
    let mut pool_k = cfg.pool_k as f32;
    let mut pooled = 0u64;
    let (mut t_check, mut t1_illegal) = (0f64, 0u64);
    // the check split: realize time (legal / illegal turns) and the walk's resolve after it
    let (mut t_real_ok, mut t_real_bad, mut t_resolve) = (0f64, 0f64, 0f64);
    let mut reuses = 0u64;
    let mut rng = Rng(start.salt | 1);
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
    let mut screened = 0u64;
    // Visits in flight (production's batching): each descent adds a virtual
    // visit along its path (so the next ones spread), stops at a turn the GPU
    // has not valued yet (one GPU row) or at a terminal / childless node;
    // the batch's rows go out in one call, then the paths are backed up.
    let inflight = cfg.inf.unwrap_or(inflight).max(1);
    let mut done = 0u32;
    let backup = |nodes: &mut Vec<T1Node>, path: &[u32]| {
        for &y in path.iter().rev() {
            let nd = &nodes[y as usize];
            // Max backup over the turns the GPU has valued (or terminal ones):
            // NNUE-only turns steer selection but never inflate the max.
            let q = if nd.terminal.is_some() {
                nd.q
            } else if let Some(p) = cfg.bpp {
                let (mut sw, mut sx) = (0f64, 0f64);
                for &c in &nd.children {
                    let ch = &nodes[c as usize];
                    if ch.own.is_some() {
                        let w = ch.n.max(1) as f64;
                        let x = (1.0 - ch.q).clamp(0.0, 1.0) as f64;
                        sw += w;
                        sx += w * x.powf(p as f64);
                    }
                }
                if sw > 0.0 {
                    (sx / sw).powf(1.0 / p as f64) as f32
                } else {
                    f32::MIN
                }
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
                let c = if x == 0 {
                    pw_c
                } else {
                    cfg.pwi.unwrap_or(pw_c)
                };
                let k = (c * ((nd.n + 1) as f32).powf(cfg.pw_alpha)).ceil() as usize;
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
                        let sd = nodes[x as usize].own.unwrap_or(0.5);
                        let w = Walk::new(net, &mut cx, &nodes[x as usize].state, bias, cfg, sd);
                        nodes[x as usize].walk = Some(w);
                    }
                    if cfg.rp > 0.0 && rng.f() < cfg.rp {
                        // Thompson draw over the GPU-valued children with a prefix
                        let mut best: Option<(f32, u32)> = None;
                        for &c in &nodes[x as usize].children {
                            let n = &nodes[c as usize];
                            if n.own.is_none() || n.wpath.is_empty() || n.terminal.is_some() {
                                continue;
                            }
                            let t = (1.0 - n.q) + 0.1 / ((n.n + 1) as f32).sqrt() * rng.gauss();
                            if best.map_or(true, |(b, _)| t > b) {
                                best = Some((t, c));
                            }
                        }
                        if let Some((_, c)) = best {
                            let w = nodes[x as usize].walk.as_ref().unwrap();
                            let wp = &nodes[c as usize].wpath;
                            if let Some(d) =
                                wp.iter().position(|&(q, _)| w.nodes[q as usize].last_move)
                            {
                                let pre = wp[..=d].to_vec();
                                nodes[x as usize].walk.as_mut().unwrap().start = Some(pre);
                                reuses += 1;
                            }
                        }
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
                            // the slot head's sd of the leaf option's value
                            let nsd = match (chk.last(), nodes[x as usize].walk.as_ref()) {
                                (Some(&(wn, wo)), Some(w)) => w
                                    .nodes
                                    .get(wn as usize)
                                    .and_then(|n| n.sds.get(wo).copied())
                                    .unwrap_or(f32::NAN),
                                _ => f32::NAN,
                            };
                            nodes.push(T1Node {
                                w: 0.0,
                                q: term.unwrap_or(1.0 - v),
                                own: term,
                                v_in: v,
                                n: 0,
                                children: Vec::new(),
                                walk: None,
                                trunk: None,
                                pool: Vec::new(),
                                wpath: if cfg.fb > 0 || cfg.rp > 0.0 {
                                    chk.clone()
                                } else {
                                    Vec::new()
                                },
                                check: if term.is_some() { Vec::new() } else { chk },
                                terminal: term,
                                nsd,
                                bs_v: f64::NAN,
                                bs_n: 0,
                                bs_k: 0,
                                vl: 0,
                                state: s,
                            });
                            nodes[x as usize].children.push(c);
                            fresh.push(c);
                            if cfg.wod {
                                break;
                            }
                        }
                        // exhausted (the walk says so), or max_tries illegal
                        // declarations in a row: no more widening this visit
                        None => break,
                    }
                }
                if cfg.wod && !fresh.is_empty() {
                    // widen on demand: this visit descends into its one new turn (the GPU leaf below)
                    let c = fresh[0];
                    fresh.clear();
                    x = c;
                    path.push(c);
                    nodes[c as usize].n += 1;
                    gpu = true;
                    break;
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
                            if cfg.fb > 0 && !nodes[c as usize].wpath.is_empty() {
                                // its GPU value into the walk that proposed it
                                let wp = std::mem::take(&mut nodes[c as usize].wpath);
                                if let Some(w) = nodes[x as usize].walk.as_mut() {
                                    w.feedback(&wp, 1.0 - v);
                                }
                                nodes[c as usize].wpath = wp;
                            }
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
                // virtual loss: each pending visit through a child counts as a loss for the parent
                let vs: Vec<f32> = vs
                    .into_iter()
                    .zip(&nd.children)
                    .map(|(v, &c)| {
                        let cn = &nodes[c as usize];
                        if cn.vl == 0 || cn.n == 0 || cfg.vlk != 0 {
                            v
                        } else if v > 0.0 {
                            v * (cn.n - cn.vl.min(cn.n)) as f32 / cn.n as f32
                        } else {
                            v - cn.vl as f32 / cn.n as f32
                        }
                    })
                    .collect();
                let z: f32 = ps.iter().sum();
                let sq = (nd.n as f32 + 1.0).sqrt();
                let (bi, _) = nd
                    .children
                    .iter()
                    .enumerate()
                    .map(|(j, &c)| {
                        (
                            j,
                            vs[j]
                                + cfg.c1 * ps[j] / z * sq
                                    / (1.0
                                        + nodes[c as usize].n as f32
                                        + if cfg.vlk == 1 {
                                            nodes[c as usize].vl as f32
                                        } else {
                                            0.0
                                        }),
                        )
                    })
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                // sel 3/4: as 1/2 but only for the wave's later descents (the first stays deterministic PUCT)
                let mode = match cfg.sel {
                    _ if path.len() as u32 > cfg.sdepth => 0,
                    3 | 4 if rows.is_empty() => 0,
                    3 => 1,
                    4 => 2,
                    m => m,
                };
                let bi = match mode {
                    1 => {
                        // pi-bar over (selection value, prior)
                        let k = vs.len();
                        let ntot = nd.n.max(1) as f32;
                        let lam = cfg.c1 * ntot.sqrt() / (ntot + k as f32);
                        let pr: Vec<f32> = match cfg.stau {
                            None => ps.iter().map(|&p| p / z).collect(),
                            Some(t) => {
                                // prior from the turns' own values (NNUE or GPU) at temperature t
                                let raw: Vec<f32> = nd
                                    .children
                                    .iter()
                                    .map(|&c| 1.0 - nodes[c as usize].q)
                                    .collect();
                                let m = raw.iter().copied().fold(f32::MIN, f32::max);
                                let e: Vec<f32> =
                                    raw.iter().map(|&v| ((v - m) / t).exp()).collect();
                                let ze: f32 = e.iter().sum();
                                e.into_iter().map(|x| x / ze).collect()
                            }
                        };
                        // with stau: unvisited turns at their own (NNUE) value, not the fpu tie at the parent's
                        let raw_q: Vec<f32> = nd
                            .children
                            .iter()
                            .map(|&c| 1.0 - nodes[c as usize].q)
                            .collect();
                        let vs: &[f32] = if cfg.stau.is_some() { &raw_q } else { &vs };
                        let qmax = vs.iter().copied().fold(f32::MIN, f32::max);
                        let mut lo = vs
                            .iter()
                            .zip(&pr)
                            .map(|(&q, &p)| q + lam * p)
                            .fold(f32::MIN, f32::max);
                        let mut hi = qmax + lam;
                        for _ in 0..40 {
                            let mid = 0.5 * (lo + hi);
                            let sum: f32 = vs
                                .iter()
                                .zip(&pr)
                                .map(|(&q, &p)| lam * p / (mid - q).max(1e-9))
                                .sum();
                            if sum > 1.0 {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        let al = hi;
                        let w: Vec<f32> = vs
                            .iter()
                            .zip(&pr)
                            .map(|(&q, &p)| lam * p / (al - q).max(1e-9))
                            .collect();
                        let tot: f32 = w.iter().sum();
                        let mut u = rng.f() * tot;
                        let mut pick = k - 1;
                        for (j, &x) in w.iter().enumerate() {
                            if u < x {
                                pick = j;
                                break;
                            }
                            u -= x;
                        }
                        pick
                    }
                    2 => {
                        let mut best = (f32::MIN, bi);
                        for (j, &c) in nd.children.iter().enumerate() {
                            let n = nodes[c as usize].n.max(1) as f32;
                            let q = if cfg.stau.is_some() {
                                1.0 - nodes[c as usize].q
                            } else {
                                vs[j]
                            };
                            let t = q + (cfg.ts_a / n + cfg.ts_b).sqrt() * rng.gauss();
                            if t > best.0 {
                                best = (t, j);
                            }
                        }
                        best.1
                    }
                    _ => bi,
                };
                let bi = if cfg.bsn {
                    let arms: Vec<(f64, f64, bool)> = nd
                        .children
                        .iter()
                        .map(|&c| {
                            let cn = &nodes[c as usize];
                            let n = cn.n.max(1) as f64;
                            let pend = f64::from(cn.vl.min(cn.n.max(1)));
                            (
                                (1.0 - f64::from(cn.q)) * (n - pend) / n,
                                (f64::from(cfg.ts_a) / n + f64::from(cfg.ts_b)).sqrt(),
                                cn.terminal.is_some(),
                            )
                        })
                        .collect();
                    let (k, n) = (nd.children.len() as u32, nd.n);
                    let stale = !nd.bs_v.is_finite()
                        || n >= nd.bs_n + (nd.bs_n / 16).max(1)
                        || k >= nd.bs_k + (nd.bs_k / 16).max(1);
                    let vstar = if stale {
                        let v = bsn_vstar(&arms);
                        let ndm = &mut nodes[x as usize];
                        (ndm.bs_v, ndm.bs_n, ndm.bs_k) = (v, n, k);
                        v
                    } else {
                        nd.bs_v
                    };
                    bsn_choose(&arms, vstar).unwrap_or(bi)
                } else {
                    bi
                };
                x = nodes[x as usize].children[bi];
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
                let tr = tc.elapsed().as_secs_f64();
                if legal {
                    t_real_ok += tr;
                } else {
                    t_real_bad += tr;
                }
                if let Some(w) = nodes[par as usize].walk.as_mut() {
                    w.resolve(&chk, legal);
                }
                t_check += tc.elapsed().as_secs_f64();
                t_resolve += tc.elapsed().as_secs_f64() - tr;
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
            if gpu && cfg.scr > 0.0 && nodes[x as usize].nsd.is_finite() && path.len() >= 2 {
                // screen: P(this turn beats the best GPU-valued sibling) from its NNUE value and sd
                let par = path[path.len() - 2];
                let best = nodes[par as usize]
                    .children
                    .iter()
                    .filter(|&&c| nodes[c as usize].own.is_some())
                    .map(|&c| 1.0 - nodes[c as usize].q)
                    .fold(f32::MIN, f32::max);
                if best > f32::MIN {
                    let lg = |p: f32| {
                        (p.clamp(1e-4, 1.0 - 1e-4) / (1.0 - p.clamp(1e-4, 1.0 - 1e-4))).ln()
                    };
                    let v = 1.0 - nodes[x as usize].q;
                    let z = f64::from((lg(best) - lg(v)) / nodes[x as usize].nsd);
                    let p = 0.5 * crate::tier1::libm_erfc(z / std::f64::consts::SQRT_2);
                    if p < f64::from(cfg.scr) {
                        screened += 1;
                        gpu = false;
                    }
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
                for &y in &path[1..] {
                    nodes[y as usize].vl += 1;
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
            for &y in &path[1..] {
                nodes[y as usize].vl -= 1;
            }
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
    let Some(b) = b else {
        // cheap legality (rx >= 1) or a slot head can leave no legal root turn: fall back to a walk with exact
        // legality at every widening (defer off, exact resolve, per-child NNUE)
        return fallback_turn(start, cfg, &mut cx, t0);
    };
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
        "walk_illegal": nodes.iter().filter_map(|t| t.walk.as_ref()).map(|w| w.illegal as u64).sum::<u64>(),
        "walk_lite": nodes.iter().filter_map(|t| t.walk.as_ref()).map(|w| w.lite as u64).sum::<u64>(),
        "walk_exact": nodes.iter().filter_map(|t| t.walk.as_ref()).map(|w| w.exact as u64).sum::<u64>(),
        "walk_fcut": nodes.iter().filter_map(|t| t.walk.as_ref()).map(|w| w.fcut as u64).sum::<u64>(),
        "walk_fxt_kills": nodes.iter().filter_map(|t| t.walk.as_ref()).map(|w| w.fxt_kills as u64).sum::<u64>(),
        "walks": nodes.iter().filter(|t| t.walk.is_some()).count(),
        "walks_exhausted": nodes.iter().filter_map(|t| t.walk.as_ref()).filter(|w| w.exhausted).count(),
        "walk_bytes": nodes.iter().filter_map(|t| t.walk.as_ref()).map(Walk::bytes).sum::<usize>(),
        "t1_bytes": nodes.iter().map(|t| std::mem::size_of::<T1Node>() + st_bytes(&t.state)
            + t.pool.iter().map(|p| std::mem::size_of_val(p) + st_bytes(&p.0)).sum::<usize>()).sum::<usize>(),
        "value": root.q,
        "secs": t0.elapsed().as_secs_f64(),
        "gpu_calls": gpu_calls,
        "gpu_batches": gpu_batches,
        "widens": widens,
        "t1_illegal": t1_illegal,
        "reuses": reuses,
        "screened": screened,
        "necro_wins": necro_wins,
        "t_necro": t_necro,
        "t_check": t_check,
        "t_real_ok": t_real_ok,
        "t_real_bad": t_real_bad,
        "t_resolve": t_resolve,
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
        "best1": nodes[0].children.iter().filter_map(|&c| nodes[c as usize].own).map(|o| 1.0 - o).fold(-1.0f32, f32::max),
        "root_seq": if cfg.log_seq {
            serde_json::json!(nodes[0].children.iter().map(|&c| {
                let n = &nodes[c as usize];
                (n.own.map(|o| 1.0 - o), n.v_in)
            }).collect::<Vec<_>>())
        } else {
            serde_json::Value::Null
        },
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

/// [`CheapCfg::et`]: energy tier 1 with partial visits (see there). Each
/// visit descends walks turn by turn until a turn the GPU has not valued
/// (one row), a terminal or a node without turns; the batch's rows go out
/// in one call, then each value is backed up as a mean through every tier-1
/// node and every walk option (partial commitment) on its path.
fn search_et(
    start: &StepState,
    cfg: &CheapCfg,
    eval: &dyn crate::lattice::LatticeEval,
    n1: u32,
    inflight: usize,
) -> anyhow::Result<(StepState, serde_json::Value)> {
    let net = cfg.net.as_ref();
    let mut cx = Ctx::new(net);
    cx.slot = cfg.slot.clone();
    cx.slot_values = cfg.slot_values;
    let t0 = std::time::Instant::now();
    let fresh = |state: StepState, v_in: f32, wpath: Vec<(u32, usize)>| T1Node {
        state,
        w: 0.0,
        q: 0.5,
        own: None,
        v_in,
        n: 0,
        children: Vec::new(),
        walk: None,
        trunk: None,
        pool: Vec::new(),
        check: Vec::new(),
        wpath,
        terminal: None,
        nsd: f32::NAN,
        bs_v: f64::NAN,
        bs_n: 0,
        bs_k: 0,
        vl: 0,
    };
    let mut nodes = vec![fresh(start.clone(), 0.5, Vec::new())];
    let (mut t_walk, mut t_gpu, mut t_check, mut t_necro) = (0f64, 0f64, 0f64, 0f64);
    let (mut gpu_calls, mut gpu_batches, mut widens) = (0u64, 0u64, 0u64);
    let (mut t1_illegal, mut necro_wins, mut collisions, mut stuck) = (0u64, 0u64, 0u64, 0u64);
    let mut depth_sum = 0u64;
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
    let tg = std::time::Instant::now();
    let (own, tr0) = gpu_vals(&[start])?.pop().unwrap();
    t_gpu += tg.elapsed().as_secs_f64();
    nodes[0].own = Some(own);
    nodes[0].trunk = tr0;
    nodes[0].n = 1;
    nodes[0].w = own;
    gpu_calls += 1;
    // a visit's value `v` (for the mover at the end of `path`) through every
    // tier-1 node and every walk option on the path
    let backup = |nodes: &mut Vec<T1Node>, path: &[u32], mut v: f32| {
        for k in (0..path.len()).rev() {
            let y = path[k] as usize;
            nodes[y].w += v;
            nodes[y].q = nodes[y].w / nodes[y].n.max(1) as f32;
            if k > 0 {
                let par = path[k - 1] as usize;
                let wp = std::mem::take(&mut nodes[y].wpath);
                let qy = 1.0 - nodes[y].q;
                if let Some(w) = nodes[par].walk.as_mut() {
                    w.et_value(&wp, 1.0 - v);
                    w.et_leaf(&wp, qy);
                }
                nodes[y].wpath = wp;
            }
            v = 1.0 - v;
        }
    };
    let inflight = cfg.inf.unwrap_or(inflight).max(1);
    let mut done = 0u32;
    // verification: (candidates, this round's end, visits per round)
    let sh_start = n1 - (cfg.sh.clamp(0.0, 0.9) * n1 as f32) as u32;
    let mut cands: Vec<u32> = Vec::new();
    let (mut round_end, mut per_round) = (n1, 0u32);
    let mut next_cand = 0usize;
    let mean = |nodes: &Vec<T1Node>, c: u32| 1.0 - nodes[c as usize].q;
    while done < n1 {
        if cfg.sh > 0.0 && done >= sh_start {
            if cands.is_empty() {
                let mut v: Vec<u32> = nodes[0]
                    .children
                    .iter()
                    .copied()
                    .filter(|&c| nodes[c as usize].own.is_some())
                    .collect();
                v.sort_by(|&a, &c| {
                    let o = |x: u32| 1.0 - nodes[x as usize].own.unwrap();
                    o(c).total_cmp(&o(a))
                });
                v.truncate(cfg.shk.max(2) as usize);
                let rounds = (v.len() as f32).log2().ceil().max(1.0) as u32;
                per_round = ((n1 - done) / rounds).max(1);
                round_end = done + per_round;
                cands = v;
            } else if done >= round_end && cands.len() > 1 {
                cands.sort_by(|&a, &c| mean(&nodes, c).total_cmp(&mean(&nodes, a)));
                cands.truncate(cands.len().div_ceil(2));
                round_end = done + per_round;
            }
        }
        let mut want = (n1 - done).min(inflight as u32);
        if !cands.is_empty() {
            want = want.min(round_end.saturating_sub(done).max(1));
        }
        let mut rows: Vec<Vec<u32>> = Vec::new();
        let mut known: Vec<(Vec<u32>, f32)> = Vec::new();
        let mut tries = 0;
        while (rows.len() + known.len()) < want as usize && tries < 4 * want {
            tries += 1;
            let mut path = vec![0u32];
            let mut x = 0u32;
            if !cands.is_empty() {
                // verification: the visit starts in a candidate (round robin)
                x = cands[next_cand % cands.len()];
                next_cand += 1;
                path.push(x);
            }
            // None: a GPU row; Some(v): the visit's value is known
            let mut val: Option<f32> = None;
            let mut collided = false;
            let mut illegal_here = 0u32;
            let tw = std::time::Instant::now();
            loop {
                let nd = &nodes[x as usize];
                if let Some(t) = nd.terminal {
                    val = Some(t);
                    break;
                }
                if nd.own.is_none() {
                    // a turn already in this batch
                    collided = true;
                    break;
                }
                if nd.walk.is_none() {
                    let bias = match (&cfg.head, nodes[x as usize].trunk.take()) {
                        (Some(h), Some(t)) => Some(h.bias(&t)),
                        _ => None,
                    };
                    let sd = nodes[x as usize].own.unwrap_or(0.5);
                    let w = Walk::new(net, &mut cx, &nodes[x as usize].state, bias, cfg, sd);
                    nodes[x as usize].walk = Some(w);
                }
                let first = nodes[x as usize].children.first().copied();
                let w = nodes[x as usize].walk.as_mut().unwrap();
                let sel = if w.nodes[0].opts.is_empty() {
                    // nothing to declare: its one turn
                    match first {
                        Some(c) => EtSel::Old(c, Vec::new()),
                        None => match w.next_turn(net, &mut cx, cfg) {
                            Some((s, v, _)) => EtSel::New(s, v, Vec::new()),
                            None => EtSel::None,
                        },
                    }
                } else {
                    w.et_select(net, &mut cx, cfg)
                };
                match sel {
                    EtSel::Old(c, _) => {
                        x = c;
                        path.push(c);
                    }
                    EtSel::New(s, v, wp) => {
                        // the exact check at the turn's first tier-1 visit
                        let tc = std::time::Instant::now();
                        let legal = wp.is_empty() || s.turn_realizes_from(&nodes[x as usize].state);
                        t_check += tc.elapsed().as_secs_f64();
                        let c = nodes.len() as u32;
                        let w = nodes[x as usize].walk.as_mut().unwrap();
                        if !legal {
                            t1_illegal += 1;
                            w.close(&wp, None);
                            w.resolve(&wp, false);
                            illegal_here += 1;
                            if illegal_here >= cfg.max_tries {
                                // nothing legal found this visit: the node at its own value
                                stuck += 1;
                                val = Some(nodes[x as usize].own.unwrap());
                                break;
                            }
                            continue;
                        }
                        if !wp.is_empty() {
                            w.resolve(&wp, true);
                        }
                        widens += 1;
                        if !wp.is_empty() {
                            w.et_attach(&wp, c);
                        }
                        let mut t = fresh(s, v, wp);
                        if t.state.is_terminal() {
                            t.terminal = Some(t.state.terminal_value());
                        } else if cfg.necro {
                            let tn = std::time::Instant::now();
                            if crate::lattice::necro_kill(&t.state).is_ok() {
                                necro_wins += 1;
                                t.terminal = Some(1.0);
                            }
                            t_necro += tn.elapsed().as_secs_f64();
                        }
                        if let Some(tv) = t.terminal {
                            t.own = Some(tv);
                            val = Some(tv);
                        }
                        nodes.push(t);
                        nodes[x as usize].children.push(c);
                        path.push(c);
                        break;
                    }
                    EtSel::None => {
                        // no (legal) turn found: the node at its own value
                        stuck += 1;
                        val = Some(nodes[x as usize].own.unwrap());
                        break;
                    }
                }
            }
            t_walk += tw.elapsed().as_secs_f64();
            if collided {
                collisions += 1;
                continue;
            }
            // the visit counts (virtually, until its value comes back)
            for k in 0..path.len() {
                let y = path[k] as usize;
                nodes[y].n += 1;
                if k > 0 {
                    let par = path[k - 1] as usize;
                    let wp = std::mem::take(&mut nodes[y].wpath);
                    if let Some(w) = nodes[par].walk.as_mut() {
                        w.et_visit(&wp);
                    }
                    nodes[y].wpath = wp;
                }
            }
            depth_sum += path.len() as u64 - 1;
            match val {
                Some(v) => known.push((path, v)),
                None => rows.push(path),
            }
        }
        if rows.is_empty() && known.is_empty() {
            // nothing selectable (collisions only, or nothing legal)
            done += want;
            continue;
        }
        for (path, v) in known.drain(..) {
            backup(&mut nodes, &path, v);
            done += 1;
        }
        if rows.is_empty() {
            continue;
        }
        let states: Vec<&StepState> = rows
            .iter()
            .map(|p| &nodes[*p.last().unwrap() as usize].state)
            .collect();
        let tg = std::time::Instant::now();
        let vals = gpu_vals(&states)?;
        t_gpu += tg.elapsed().as_secs_f64();
        gpu_calls += rows.len() as u64;
        gpu_batches += 1;
        for (path, (v, tr)) in rows.iter().zip(vals) {
            let x = *path.last().unwrap() as usize;
            nodes[x].own = Some(v);
            nodes[x].trunk = tr;
            if cfg.cal && path.len() >= 2 {
                // its value against its NNUE value, both on the parent mover's side
                let par = path[path.len() - 2] as usize;
                let nnue = nodes[x].v_in;
                if let Some(w) = nodes[par].walk.as_mut() {
                    w.calibrate(1.0 - v, nnue);
                }
            }
            backup(&mut nodes, path, v);
            done += 1;
        }
    }
    // the pick (pk=): most visited (then best), best mean (>= 2 visits) or
    // best lower bound; values on the root mover's side
    let kids = &nodes[0].children;
    let val = |c: u32| 1.0 - nodes[c as usize].q;
    let most = kids
        .iter()
        .copied()
        .max_by(|&a, &c| {
            let (na, nc) = (&nodes[a as usize], &nodes[c as usize]);
            na.n.cmp(&nc.n).then(val(a).total_cmp(&val(c)))
        })
        .ok_or_else(|| anyhow::anyhow!("cheap search: no legal turn found"))?;
    let b = match cfg.pick {
        _ if !cands.is_empty() => cands
            .iter()
            .copied()
            .max_by(|&a, &c| val(a).total_cmp(&val(c)))
            .unwrap(),
        1 => kids
            .iter()
            .copied()
            .filter(|&c| nodes[c as usize].n >= 2)
            .max_by(|&a, &c| val(a).total_cmp(&val(c)))
            .unwrap_or(most),
        2 => kids
            .iter()
            .copied()
            .filter(|&c| nodes[c as usize].own.is_some())
            .max_by(|&a, &c| {
                let lb = |x: u32| val(x) - 0.1 / (nodes[x as usize].n.max(1) as f32).sqrt();
                lb(a).total_cmp(&lb(c))
            })
            .unwrap_or(most),
        3 => kids
            .iter()
            .copied()
            .filter(|&c| nodes[c as usize].own.is_some())
            .max_by(|&a, &c| {
                let o = |x: u32| 1.0 - nodes[x as usize].own.unwrap();
                o(a).total_cmp(&o(c))
            })
            .unwrap_or(most),
        _ => most,
    };
    let root = &nodes[0];
    let mut ns: Vec<u32> = root.children.iter().map(|&c| nodes[c as usize].n).collect();
    ns.sort_unstable_by(|a, c| c.cmp(a));
    let log = serde_json::json!({
        "et": true,
        "visits": root.n,
        "kids": root.children.len(),
        "kids_valued": root.children.iter().filter(|&&c| nodes[c as usize].own.is_some()).count(),
        "deep_visits": root.children.iter().map(|&c| nodes[c as usize].n.saturating_sub(1)).sum::<u32>(),
        "top_n": ns.iter().take(5).collect::<Vec<_>>(),
        "mean_depth": depth_sum as f64 / root.n.max(1) as f64,
        "t1_nodes": nodes.len(),
        "walk_nodes": nodes.iter().filter_map(|t| t.walk.as_ref()).map(|w| w.nodes.len()).sum::<usize>(),
        "value": 1.0 - nodes[b as usize].q,
        "root_mean": root.q,
        "secs": t0.elapsed().as_secs_f64(),
        "gpu_calls": gpu_calls,
        "gpu_batches": gpu_batches,
        "widens": widens,
        "collisions": collisions,
        "stuck": stuck,
        "t1_illegal": t1_illegal,
        "necro_wins": necro_wins,
        "t_necro": t_necro,
        "t_check": t_check,
        "t_walk": t_walk,
        "t_gpu": t_gpu,
        "nnue_evals": cx.evals,
        "root_illegal": root.walk.as_ref().map_or(0, |w| w.illegal),
        "picked_n": nodes[b as usize].n,
        "picked_q": 1.0 - nodes[b as usize].q,
        "picked_nnue": nodes[b as usize].v_in,
        "best1": nodes[0].children.iter().filter_map(|&c| nodes[c as usize].own).map(|o| 1.0 - o).fold(-1.0f32, f32::max),
        "most_n": nodes[most as usize].n,
        "most_q": val(most),
        "played": crate::lattice_ui::turn_label(start, &nodes[b as usize].state),
    });
    let mut next = nodes[b as usize].state.clone();
    next.fix_assumed_ply(start);
    Ok((next, log))
}

/// A small xorshift generator (rp's Thompson draws).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn gauss(&mut self) -> f32 {
        let (u, v) = (self.f().max(1e-7), self.f());
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
}

/// [`CheapCfg::bsn`]: the arm (mean, sd, terminal) likeliest to move the max across v*, the median of the max.
fn bsn_pick(arms: &[(f64, f64, bool)]) -> Option<usize> {
    if arms.is_empty() {
        return None;
    }
    bsn_choose(arms, bsn_vstar(arms))
}

/// v*: the median of the max of the arms (bisection; see [`bsn_pick`]).
fn bsn_vstar(arms: &[(f64, f64, bool)]) -> f64 {
    if arms.is_empty() {
        return 0.5;
    }
    let phi = |z: f64| 0.5 * crate::tier1::libm_erfc(-z / std::f64::consts::SQRT_2);
    // v* lies in [max(m - 6 sd), max(m + 6 sd)]; arms entirely below the bracket (m + 6 sd < lo) contribute
    // Phi > 1 - 1e-9 to the max's CDF there, so the bisection uses only the contenders (wide roots: 5000+ arms made
    // this 40 x K erfc per selection, 46 of 56 s per search, 2026-11-01).
    let lo0 = arms
        .iter()
        .map(|&(m, sd, _)| m - 6.0 * sd)
        .fold(f64::MIN, f64::max);
    let hi0 = arms
        .iter()
        .map(|&(m, sd, _)| m + 6.0 * sd)
        .fold(f64::MIN, f64::max);
    let cont: Vec<(f64, f64)> = arms
        .iter()
        .filter(|&&(m, sd, _)| m + 6.0 * sd >= lo0)
        .map(|&(m, sd, _)| (m, sd))
        .collect();
    let cdf_max = |v: f64| {
        cont.iter()
            .map(|&(m, sd)| phi((v - m) / sd))
            .product::<f64>()
    };
    let (mut lo, mut hi) = (lo0 - 1e-9, hi0 + 1e-9);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if cdf_max(mid) < 0.5 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// [`bsn_pick`]'s choice at a given v*.
fn bsn_choose(arms: &[(f64, f64, bool)], vstar: f64) -> Option<usize> {
    let phi = |z: f64| 0.5 * crate::tier1::libm_erfc(-z / std::f64::consts::SQRT_2);
    let lead = (0..arms.len()).max_by(|&i, &j| arms[i].0.total_cmp(&arms[j].0))?;
    let live = arms.iter().any(|a| !a.2);
    (0..arms.len())
        .filter(|&i| !(live && arms[i].2))
        .map(|i| {
            let (m, sd, _) = arms[i];
            let below = phi((vstar - m) / sd);
            (i, if i == lead { below } else { 1.0 - below })
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|x| x.0)
}

#[cfg(test)]
mod bsn_pick_test {
    use super::*;

    /// The pre-2026-11-01 bsn_pick (full product over all arms on [-0.5, 1.5]).
    fn bsn_pick_full(arms: &[(f64, f64, bool)]) -> Option<usize> {
        let phi = |z: f64| 0.5 * crate::tier1::libm_erfc(-z / std::f64::consts::SQRT_2);
        let cdf_max = |v: f64| {
            arms.iter()
                .map(|&(m, sd, _)| phi((v - m) / sd))
                .product::<f64>()
        };
        let (mut lo, mut hi) = (-0.5f64, 1.5f64);
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if cdf_max(mid) < 0.5 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let vstar = 0.5 * (lo + hi);
        let lead = (0..arms.len()).max_by(|&i, &j| arms[i].0.total_cmp(&arms[j].0))?;
        let live = arms.iter().any(|a| !a.2);
        (0..arms.len())
            .filter(|&i| !(live && arms[i].2))
            .map(|i| {
                let (m, sd, _) = arms[i];
                let below = phi((vstar - m) / sd);
                (i, if i == lead { below } else { 1.0 - below })
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|x| x.0)
    }

    #[test]
    fn bsn_pick_matches_full() {
        let mut r = Rng(5);
        let (mut same, mut tot) = (0, 0);
        for t in 0..3000 {
            let k = 1 + (t % 7) * (1 + t % 300);
            let arms: Vec<(f64, f64, bool)> = (0..k)
                .map(|_| {
                    let n = 1 + (r.f() * 60.0) as u32;
                    let m = 0.2 + 0.6 * r.f() as f64;
                    (m, (0.0135 / n as f64 + 0.0009).sqrt(), r.f() < 0.02)
                })
                .collect();
            tot += 1;
            same += (bsn_pick(&arms) == bsn_pick_full(&arms)) as u32;
        }
        assert!(
            same as f64 >= 0.999 * tot as f64,
            "{same} of {tot} picks agree"
        );
    }
}

#[cfg(test)]
mod walk_bench {
    use super::*;

    /// CPU-only walk throughput (2026-11-01, for profiling): CHEAP_NET (an n8.bin), CHEAP_POS (a positions pool, e.g.
    /// lost_pos.bin), CHEAP_N positions x CHEAP_TURNS turns each from one root walk (no GPU: no feedback), the
    /// seed-rule walk's options (tau1 1, lite 2, fpu 0, ws, wq, lz). Prints turns/s, evals/turn, the child-valuation
    /// split and the incremental-feature fallbacks.
    #[test]
    #[ignore]
    fn walk_throughput() {
        let (Ok(netp), Ok(posp)) = (std::env::var("CHEAP_NET"), std::env::var("CHEAP_POS")) else {
            eprintln!("set CHEAP_NET and CHEAP_POS");
            return;
        };
        let n: usize = std::env::var("CHEAP_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(40);
        let turns: usize = std::env::var("CHEAP_TURNS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);
        let net = Arc::new(Net8::load(std::path::Path::new(&netp)).unwrap());
        let pos = crate::latgen::load_pool(std::path::Path::new(&posp)).unwrap();
        let mut cfg = CheapCfg::new(net.clone());
        cfg.tau1 = 1.0;
        cfg.lite = 2;
        cfg.fpu = Some(0.0);
        cfg.ws = true;
        cfg.wq = Some(true);
        cfg.lazy = true;
        let mut cx = Ctx::new(&net);
        if let Ok(sp) = std::env::var("CHEAP_SLOT") {
            cx.slot = Some(Arc::new(
                crate::nnue8::SlotHead::load(std::path::Path::new(&sp)).unwrap(),
            ));
        }
        cx.slot_values = std::env::var_os("CHEAP_SLV").is_some();
        let (mut made, mut walk_bytes) = (0usize, 0usize);
        let mut bd = [0usize; 6];
        let t0 = std::time::Instant::now();
        for (i, p) in pos.iter().take(n).enumerate() {
            let root = StepState::begin(&p.real_base(), 7 ^ i as u64);
            if root.is_terminal() {
                continue;
            }
            let mut w = Walk::new(&net, &mut cx, &root, None, &cfg, 0.5);
            for _ in 0..turns {
                if w.next_turn(&net, &mut cx, &cfg).is_none() {
                    break;
                }
                made += 1;
            }
            walk_bytes += w.bytes();
            let b = w.bytes_breakdown();
            for k in 0..6 {
                bd[k] += b[k];
            }
        }
        eprintln!(
            "walk memory: {} nodes; per node: WNode {} B, StepState inline {} B, StepState heap {:.0} B, feats {:.0} B, other vecs {:.0} B",
            bd[0],
            bd[1] / bd[0].max(1),
            bd[2] / bd[0].max(1),
            bd[3] as f64 / bd[0].max(1) as f64,
            bd[4] as f64 / bd[0].max(1) as f64,
            bd[5] as f64 / bd[0].max(1) as f64
        );
        let el = t0.elapsed().as_secs_f64();
        let ns: Vec<f64> = cx.ns.iter().map(|&x| x as f64 / 1e9).collect();
        eprintln!(
            "{made} turns in {el:.2}s: {:.0} turns/s, {:.0} evals/turn, {:.2} us/eval of wall | child valuation: step {:.2}s, \
             features {:.2}s, NNUE {:.2}s (rest of wall {:.2}s) | delta fallbacks {} of {} evals | walk {:.1} MB/position | slot nodes {}",
            made as f64 / el,
            cx.evals as f64 / made.max(1) as f64,
            el * 1e6 / cx.evals.max(1) as f64,
            ns[0],
            ns[1],
            ns[2],
            el - ns.iter().sum::<f64>(),
            cx.delta_fallbacks,
            cx.evals,
            walk_bytes as f64 / 1e6 / n as f64,
            cx.slot_nodes
        );
    }
}

#[cfg(test)]
mod slot_check {
    use super::*;

    /// Slot head vs per-child NNUE on real walk nodes (CHEAP_NET, CHEAP_POS, CHEAP_SLOT): per node with >= 3 options,
    /// the correlation of the slot priors with the per-child energies and of the slot value means with the per-child
    /// values (logits), by stage; and the softmax top-1 agreement.
    #[test]
    #[ignore]
    fn slot_vs_child() {
        let (Ok(netp), Ok(posp), Ok(sp)) = (
            std::env::var("CHEAP_NET"),
            std::env::var("CHEAP_POS"),
            std::env::var("CHEAP_SLOT"),
        ) else {
            eprintln!("set CHEAP_NET, CHEAP_POS, CHEAP_SLOT");
            return;
        };
        let net = Arc::new(Net8::load(std::path::Path::new(&netp)).unwrap());
        let sh = Arc::new(crate::nnue8::SlotHead::load(std::path::Path::new(&sp)).unwrap());
        let pos = crate::latgen::load_pool(std::path::Path::new(&posp)).unwrap();
        let mut cfg = CheapCfg::new(net.clone());
        cfg.tau1 = 1.0;
        cfg.lite = 2;
        cfg.fpu = Some(0.0);
        cfg.ws = true;
        cfg.wq = Some(true);
        cfg.lazy = true;
        let mut cx = Ctx::new(&net);
        let corr = |a: &[f32], b: &[f32]| {
            let n = a.len() as f64;
            let (ma, mb) = (
                a.iter().map(|&x| x as f64).sum::<f64>() / n,
                b.iter().map(|&x| x as f64).sum::<f64>() / n,
            );
            let (mut c, mut va, mut vb) = (0.0, 0.0, 0.0);
            for (&x, &y) in a.iter().zip(b) {
                c += (x as f64 - ma) * (y as f64 - mb);
                va += (x as f64 - ma).powi(2);
                vb += (y as f64 - mb).powi(2);
            }
            c / (va * vb).sqrt().max(1e-12)
        };
        let mut st = [[0f64; 4]; 3]; // per stage: nodes, prior corr sum, value corr sum, top-1 agree
        for (i, p) in pos.iter().take(60).enumerate() {
            let root = StepState::begin(&p.real_base(), 7 ^ i as u64);
            if root.is_terminal() {
                continue;
            }
            let mut w = Walk::new(&net, &mut cx, &root, None, &cfg, 0.5);
            for _ in 0..64 {
                if w.next_turn(&net, &mut cx, &cfg).is_none() {
                    break;
                }
            }
            // re-value every walk node's options both ways from its own accumulator
            for nd in &w.nodes {
                if nd.opts.len() < 3 || nd.state.stage == Stage::Terminal {
                    continue;
                }
                let mut acc = Acc::zeros(net.l1);
                net.refresh(&nd.feats, &mut acc);
                let mut en = Vec::new();
                let vals = child_values_e(
                    &net,
                    &mut cx,
                    &nd.state,
                    &nd.feats,
                    &acc,
                    &nd.opts,
                    Some(&mut en),
                    true,
                );
                let (s, _) = crate::nnue8::SlotHead::var_of(&nd.state);
                cx.slot = Some(sh.clone());
                cx.slot_values = true;
                let mut pr = Vec::new();
                let sv = child_values_e(
                    &net,
                    &mut cx,
                    &nd.state,
                    &nd.feats,
                    &acc,
                    &nd.opts,
                    Some(&mut pr),
                    true,
                );
                cx.slot = None;
                cx.slot_values = false;
                let mu: Vec<f32> = sv
                    .iter()
                    .map(|&v| (v.clamp(1e-4, 1.0 - 1e-4) / (1.0 - v.clamp(1e-4, 1.0 - 1e-4))).ln())
                    .collect();
                let lv: Vec<f32> = vals
                    .iter()
                    .map(|&v| (v.clamp(1e-4, 1.0 - 1e-4) / (1.0 - v.clamp(1e-4, 1.0 - 1e-4))).ln())
                    .collect();
                let am = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
                let k = s.min(2);
                st[k][0] += 1.0;
                st[k][1] += corr(&pr, &en);
                st[k][2] += corr(&mu, &lv);
                st[k][3] += (am(&pr) == am(&en)) as u8 as f64;
            }
        }
        for (k, name) in ["fates", "moves", "spawns"].iter().enumerate() {
            let n = st[k][0].max(1.0);
            eprintln!(
                "{name}: {} nodes; corr(slot prior, child energy) {:.3}, corr(slot mean, child value logit) {:.3}, top-1 agree {:.3}",
                st[k][0], st[k][1] / n, st[k][2] / n, st[k][3] / n
            );
        }
    }
}

#[cfg(test)]
mod bsn_pick_bench {
    use super::*;

    /// A wide root: 5000 arms, 95% unvisited NNUE turns (one-visit sd) around 0.45 +- 0.08, 5% visited 2..200 times.
    #[test]
    #[ignore]
    fn bsn_pick_speed() {
        let mut r = Rng(9);
        let arms: Vec<(f64, f64, bool)> = (0..5000)
            .map(|i| {
                let n = if i % 20 == 0 {
                    2 + (r.f() * 198.0) as u32
                } else {
                    1
                };
                let m = 0.45 + 0.08 * r.gauss() as f64;
                (m, (0.0135 / n as f64 + 0.0009).sqrt(), false)
            })
            .collect();
        let t = std::time::Instant::now();
        let mut s = 0;
        for _ in 0..200 {
            s += bsn_pick(&arms).unwrap();
        }
        let lo0 = arms
            .iter()
            .map(|&(m, sd, _)| m - 6.0 * sd)
            .fold(f64::MIN, f64::max);
        let cont = arms
            .iter()
            .filter(|&&(m, sd, _)| m + 6.0 * sd >= lo0)
            .count();
        eprintln!(
            "bsn_pick over 5000 arms: {:.1} us/pick, {cont} contenders ({s})",
            t.elapsed().as_secs_f64() * 1e6 / 200.0
        );
    }
}

#[cfg(test)]
mod t1_ceiling {
    use super::*;
    use crate::lattice::{ExpandOut, ExpandReq, LatticeEval, ValueOut};
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
    use std::sync::Mutex;

    /// GPU-free tier-1 values: the NNUE's value of each turn start (its own mover), after encoding the rows exactly as
    /// the ORT evaluator would (the CPU side of a value batch). Times both.
    struct StubEval {
        net: Arc<Net8>,
        lview: bool,
        encode: bool,
        rows: AtomicU64,
        ns_enc: AtomicU64,
        ns_val: AtomicU64,
    }

    thread_local! {
        static SC: RefCell<Option<(Scratch, Acc)>> = const { RefCell::new(None) };
    }

    impl LatticeEval for StubEval {
        fn both(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> anyhow::Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            assert!(reqs.is_empty(), "the cheap tier 1 asks values only");
            let t = std::time::Instant::now();
            if self.encode {
                let live: Vec<&StepState> = states
                    .iter()
                    .copied()
                    .filter(|s| !s.is_terminal())
                    .collect();
                let (mut idx, mut scal) = (Vec::new(), Vec::new());
                crate::lattice_ort::encode_value_rows(&live, self.lview, &mut idx, &mut scal);
                std::hint::black_box((&idx, &scal));
            }
            let t2 = std::time::Instant::now();
            self.ns_enc.fetch_add((t2 - t).as_nanos() as u64, Relaxed);
            let isa = crate::nnue8::detect();
            let out = SC.with(|c| {
                let mut c = c.borrow_mut();
                let (sc, acc) =
                    c.get_or_insert_with(|| (self.net.scratch(), Acc::zeros(self.net.l1)));
                states
                    .iter()
                    .map(|s| {
                        let v = if s.is_terminal() {
                            0.5
                        } else {
                            let f = feats_of(s);
                            self.net.refresh(&f, acc);
                            let b = match s.stage {
                                Stage::Fates => 0,
                                Stage::Moves => 1,
                                _ => 2,
                            };
                            sigmoid(self.net.eval(isa, acc, b, sc))
                        };
                        ValueOut { v, trunk: None }
                    })
                    .collect::<Vec<_>>()
            });
            self.ns_val
                .fetch_add(t2.elapsed().as_nanos() as u64, Relaxed);
            self.rows.fetch_add(states.len() as u64, Relaxed);
            Ok((Vec::new(), out))
        }
    }

    fn cpu_secs() -> f64 {
        // this process's user + system CPU (from /proc/self/stat, clock ticks of 1/100 s)
        let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
        let f: Vec<&str> = s
            .rsplit(')')
            .next()
            .unwrap_or("")
            .split_whitespace()
            .collect();
        let t = |i: usize| f.get(i).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
        (t(11) + t(12)) / 100.0
    }

    /// GPU-free tier-1 throughput ceiling of the cheap player (2026-11-03, the user: show the maximum t1 throughput):
    /// CEIL_THREADS threads each run whole searches (CEIL_N1 visits, CEIL_INF in flight) on positions from CEIL_POS
    /// (CEIL_N of them, spread over the pool), tier-1 values from the NNUE stub. Env: CHEAP_NET, CEIL_POS, CEIL_OPTS
    /// (the cheap= options after tau1, e.g. "1.0,lite=2,fpu=0,ws=1,wq=1,lz=1"), CEIL_LV (lattice-view rows, 1),
    /// CEIL_ENC (encode rows, 1). Prints visits/s and the per-visit split from the searches' own timers.
    #[test]
    #[ignore]
    fn t1_cpu_ceiling() {
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.to_string());
        let (Ok(netp), Ok(posp)) = (std::env::var("CHEAP_NET"), std::env::var("CEIL_POS")) else {
            eprintln!("set CHEAP_NET and CEIL_POS");
            return;
        };
        let threads: usize = env("CEIL_THREADS", "16").parse().unwrap();
        FULL_FEATS.store(env("CEIL_FULLFEATS", "0") == "1", Relaxed);
        let n: usize = env("CEIL_N", "64").parse().unwrap();
        let n1: u32 = env("CEIL_N1", "800").parse().unwrap();
        let inflight: usize = env("CEIL_INF", "16").parse().unwrap();
        let net = Arc::new(Net8::load(std::path::Path::new(&netp)).unwrap());
        let mut cfg = CheapCfg::new(net.clone());
        let opts = env("CEIL_OPTS", "1.0,lite=2,fpu=0,ws=1,wq=1,lz=1");
        let mut it = opts.split(',');
        cfg.tau1 = it.next().unwrap().parse().unwrap();
        for kv in it {
            let (k, v) = kv.split_once('=').unwrap();
            cfg.set_opt(k, v).unwrap();
        }
        let pool = crate::latgen::load_pool(std::path::Path::new(&posp)).unwrap();
        let step = (pool.len() / n.max(1)).max(1);
        let starts: Vec<StepState> = (0..n)
            .filter_map(|i| pool.get(i * step))
            .enumerate()
            .map(|(i, p)| StepState::begin(&p.real_base(), 11 ^ i as u64))
            .enumerate()
            .filter(|(i, s)| {
                !s.is_terminal()
                    && std::env::var("CEIL_ONLY")
                        .map_or(true, |o| o.parse::<usize>().ok() == Some(*i))
            })
            .map(|(_, s)| s)
            .collect();
        let stub = StubEval {
            net: net.clone(),
            lview: env("CEIL_LV", "1") == "1",
            encode: env("CEIL_ENC", "1") == "1",
            rows: AtomicU64::new(0),
            ns_enc: AtomicU64::new(0),
            ns_val: AtomicU64::new(0),
        };
        // CEIL_ONNX=<lattice dir>: the real GPU evaluator (TensorRT, the match runner) instead of the stub
        let ort: Option<Arc<dyn LatticeEval>> = std::env::var("CEIL_ONNX").ok().map(|d| {
            Arc::new(
                crate::lattice_ort::OrtLatticeEval::load(std::path::Path::new(&d), "trt", true, 1)
                    .unwrap(),
            ) as Arc<dyn LatticeEval>
        });
        if let Some(e) = &ort {
            // warm-up (engine load, graphs)
            let _ = search(&starts[0], &cfg, e.as_ref(), 64, inflight);
        }
        let ev: &dyn LatticeEval = match &ort {
            Some(e) => e.as_ref(),
            None => &stub,
        };
        let keys = [
            "visits",
            "secs",
            "t_walk",
            "t_check",
            "t_necro",
            "t_gpu",
            "widens",
            "nnue_evals",
            "ns_step",
            "ns_feats",
            "ns_nnue",
            "t1_nodes",
            "walk_nodes",
            "t1_illegal",
            "gpu_calls",
            "t_real_ok",
            "t_real_bad",
            "t_resolve",
            "walk_illegal",
            "walk_lite",
            "walk_exact",
            "walk_fcut",
            "walk_fxt_kills",
            "kids",
            "walks",
            "walks_exhausted",
        ];
        let tot = Mutex::new(vec![0f64; keys.len()]);
        let per: Mutex<Vec<(f64, usize, f64, f64, f64)>> = Mutex::new(Vec::new());
        let next = AtomicUsize::new(0);
        let (c0, t0) = (cpu_secs(), std::time::Instant::now());
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| loop {
                    let i = next.fetch_add(1, Relaxed);
                    let Some(s) = starts.get(i) else { break };
                    let log = match search(s, &cfg, ev, n1, inflight) {
                        Ok((_, log)) => log,
                        Err(e) => {
                            eprintln!("search {i} failed: {e}");
                            continue;
                        }
                    };
                    let gf = |k: &str| log.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
                    per.lock().unwrap().push((
                        gf("secs"),
                        i,
                        gf("visits"),
                        gf("t_walk"),
                        gf("walk_fcut"),
                    ));
                    let mut t = tot.lock().unwrap();
                    for (k, x) in keys.iter().zip(t.iter_mut()) {
                        *x += log.get(*k).and_then(|v| v.as_f64()).unwrap_or(0.0);
                    }
                });
            }
        });
        let (wall, cpu) = (t0.elapsed().as_secs_f64(), cpu_secs() - c0);
        let mut per = per.into_inner().unwrap();
        per.sort_by(|a, b| b.0.total_cmp(&a.0));
        let all: f64 = per.iter().map(|p| p.0).sum();
        let top: f64 = per.iter().take(per.len() / 20 + 1).map(|p| p.0).sum();
        eprintln!(
            "search secs: total {all:.1}, slowest 5% {:.0}% of it; slowest: {}",
            100.0 * top / all.max(1e-9),
            per.iter()
                .take(6)
                .map(|p| format!(
                    "#{} {:.1}s ({:.0} visits, walk {:.1}s, cuts {:.0})",
                    p.1, p.0, p.2, p.3, p.4
                ))
                .collect::<Vec<_>>()
                .join(", ")
        );
        if ort.is_some() {
            eprintln!("{}", crate::lattice_ort::runner_report(wall));
        }
        let t = tot.into_inner().unwrap();
        let g = |k: &str| t[keys.iter().position(|x| *x == k).unwrap()];
        let v = g("visits").max(1.0);
        let us = |x: f64| x * 1e6 / v;
        eprintln!(
            "t1 ceiling: {} searches x {n1} visits, {threads} threads, in-flight {inflight}, opts {opts}: {:.0} visits in \
             {wall:.1}s = {:.0} visits/s ({:.0}/s per thread); CPU {cpu:.1}s = {:.0} us CPU per visit ({:.1} cores busy)",
            starts.len(),
            v,
            v / wall,
            v / wall / threads as f64,
            cpu * 1e6 / v,
            cpu / wall
        );
        eprintln!(
            "forward-cut time per visit: {:.0} us",
            FC_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e3 / v
        );
        eprintln!(
            "child_feats mismatches: {}",
            FEAT_MISMATCH.load(std::sync::atomic::Ordering::Relaxed)
        );
        eprintln!(
            "check split per visit (us): realize legal {:.0}, realize illegal {:.0}, walk resolve {:.0} | per visit: walk \
             illegal declarations {:.2}, lite checks {:.2}, exact prefix checks {:.2}, forward cuts {:.2}, fxt kills {:.3} | root kids per search {:.0}, walks exhausted {:.3}",
            us(g("t_real_ok")),
            us(g("t_real_bad")),
            us(g("t_resolve")),
            g("walk_illegal") / v,
            g("walk_lite") / v,
            g("walk_exact") / v,
            g("walk_fcut") / v,
            g("walk_fxt_kills") / v,
            g("kids") / starts.len() as f64,
            g("walks_exhausted") / g("walks").max(1.0)
        );
        eprintln!(
            "per visit (thread time, us): search {:.0} = walk {:.0} (NNUE {:.0}, features {:.0}, step {:.0}) + check {:.0} + \
             necro {:.0} + value stub {:.0} (row encode {:.1}, NNUE value {:.1}) + rest; widens {:.2}, NNUE evals {:.0}, \
             walk nodes {:.1}, t1 nodes {:.2}, illegal at t1 {:.4}, value calls {:.3}",
            us(g("secs")),
            us(g("t_walk")),
            g("ns_nnue") / 1e3 / v,
            g("ns_feats") / 1e3 / v,
            g("ns_step") / 1e3 / v,
            us(g("t_check")),
            us(g("t_necro")),
            us(g("t_gpu")),
            stub.ns_enc.load(Relaxed) as f64 / 1e3 / v,
            stub.ns_val.load(Relaxed) as f64 / 1e3 / v,
            g("widens") / v,
            g("nnue_evals") / v,
            g("walk_nodes") / v,
            g("t1_nodes") / v,
            g("t1_illegal") / v,
            g("gpu_calls") / v
        );
    }
}

#[cfg(test)]
mod fc_soundness {
    use super::*;

    /// Forward checking must never cut a legal turn (2026-11-03): random descents from real positions (CEIL_POS,
    /// CEIL_N positions, FC_DESC descents each), realized exactly at the declaration; for every LEGAL declaration,
    /// each fates/moves prefix on its way must pass lite_feasible (false and true). Prints violations per level.
    #[test]
    #[ignore]
    fn forward_check_is_sound() {
        let Ok(posp) = std::env::var("CEIL_POS") else {
            eprintln!("set CEIL_POS");
            return;
        };
        let n: usize = std::env::var("CEIL_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100);
        let desc: usize = std::env::var("FC_DESC")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3000);
        let pool = crate::latgen::load_pool(std::path::Path::new(&posp)).unwrap();
        let step = (pool.len() / n.max(1)).max(1);
        // FC_ONLY=i: only position i (with t1_cpu_ceiling's indexing for CEIL_N = n)
        let only: Option<usize> = std::env::var("FC_ONLY").ok().and_then(|v| v.parse().ok());
        let mut rng = Rng(0x5eed);
        let (mut legal, mut illegal, mut prefixes) = (0u64, 0u64, 0u64);
        let (mut bad1, mut bad2) = (0u64, 0u64);
        for i in 0..n {
            if only.is_some_and(|o| o != i) {
                continue;
            }
            let Some(p) = pool.get(i * step) else { break };
            let root = StepState::begin(
                &p.real_base(),
                if only.is_some() {
                    11 ^ i as u64
                } else {
                    3 ^ i as u64
                },
            );
            if root.is_terminal() {
                continue;
            }
            for _ in 0..desc {
                let mut s = root.clone();
                let mut trail: Vec<StepState> = Vec::new();
                let ok = loop {
                    if !matches!(s.stage, Stage::Fates | Stage::Moves) {
                        break None;
                    }
                    let o = s.raw_options();
                    if o.is_empty() {
                        break Some(false);
                    }
                    let k = o[(rng.next() % o.len() as u64) as usize];
                    match s.raw_step(k, true) {
                        RawStep::Illegal => break Some(false),
                        RawStep::Leaf => break Some(true),
                        RawStep::More => {
                            if matches!(s.stage, Stage::Fates | Stage::Moves) {
                                trail.push(s.clone());
                            } else {
                                // the declaration realized: spawns follow
                                break Some(true);
                            }
                        }
                    }
                };
                match ok {
                    Some(true) => {
                        legal += 1;
                        for t in &trail {
                            prefixes += 1;
                            if !t.lite_feasible(false) {
                                bad1 += 1;
                            }
                            if !t.lite_feasible(true) {
                                bad2 += 1;
                            }
                        }
                    }
                    Some(false) => illegal += 1,
                    None => {}
                }
            }
        }
        eprintln!(
            "fc soundness: {legal} legal / {illegal} illegal random declarations; {prefixes} prefixes of legal ones: \
             lite_feasible(false) rejects {bad1}, lite_feasible(true) rejects {bad2}"
        );
    }
}

#[cfg(test)]
mod fc_debug {
    use super::*;

    /// One position's root walk with and without forward checking (CHEAP_NET, CEIL_POS, CEIL_N, CEIL_ONLY): turns
    /// produced in 64 next_turn calls and the walk's counters.
    #[test]
    #[ignore]
    fn walk_fc_debug() {
        let (Ok(netp), Ok(posp)) = (std::env::var("CHEAP_NET"), std::env::var("CEIL_POS")) else {
            return;
        };
        let n: usize = std::env::var("CEIL_N").unwrap().parse().unwrap();
        let i: usize = std::env::var("CEIL_ONLY").unwrap().parse().unwrap();
        let net = Arc::new(Net8::load(std::path::Path::new(&netp)).unwrap());
        let pool = crate::latgen::load_pool(std::path::Path::new(&posp)).unwrap();
        let step = (pool.len() / n).max(1);
        let root = StepState::begin(&pool[i * step].real_base(), 11 ^ i as u64);
        eprintln!(
            "root stage {:?}, enemies {}, friends {}, root options {:?}",
            root.stage,
            root.enemies.len(),
            root.friends.len(),
            root.raw_options()
        );
        for fc in [0u8, 1, 3] {
            let mut cfg = CheapCfg::new(net.clone());
            for kv in "lite=2,fpu=0,ws=1,wq=1,lz=1,rx=1".split(',') {
                let (k, v) = kv.split_once('=').unwrap();
                cfg.set_opt(k, v).unwrap();
            }
            cfg.tau1 = 1.0;
            cfg.fc = fc;
            let mut cx = Ctx::new(&net);
            let mut w = Walk::new(&net, &mut cx, &root, None, &cfg, 0.5);
            let (mut got, mut legal) = (0, 0);
            for _ in 0..64 {
                match w.next_turn(&net, &mut cx, &cfg) {
                    Some((s, _, _)) => {
                        got += 1;
                        if s.turn_realizes_from(&root) {
                            legal += 1;
                        }
                    }
                    None => break,
                }
            }
            eprintln!(
                "fc {fc}: {got} turns ({legal} legal), walk nodes {}, illegal {}, lite {}, fcut {}, exhausted {}, root done {}",
                w.nodes.len(),
                w.illegal,
                w.lite,
                w.fcut,
                w.exhausted,
                w.nodes[0].done
            );
        }
    }
}
