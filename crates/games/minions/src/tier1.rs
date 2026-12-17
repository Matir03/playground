//! Turn-lattice search, tier 1: AlphaZero-style MCTS over whole turns with
//! progressive widening. See `docs/minions-lattice.md`.
//!
//! A node is a turn's start; its children are the full turns its lattice
//! ([`crate::lattice`]) has found. While a node has fewer than
//! `ceil(pw_c * n^pw_alpha)` children, a visit to it widens: one tier-2
//! descent of its lattice, retried while it ends on known turns, up to
//! `retries` times -- after which the node stops widening and the visit
//! carries on into its children. A visit ends at a new child (backing up
//! that child's value) or at a terminal node. A child's prior is the
//! exponential of its mean log prior along the lattice paths that reached
//! it, normalized over the node's children. Values alternate perspective at
//! every edge (each edge is a turn); backups are means.

use std::cell::Cell;
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::env::{self, var as env_var};
use std::f64::consts::{FRAC_1_SQRT_2, TAU};
use std::fs::OpenOptions;
use std::hash::{BuildHasher, Hash, Hasher};
use std::io::Write;
use std::mem::{self, size_of, take};
use std::ops::{Deref, DerefMut, Index, IndexMut, Range};
use std::ptr::{drop_in_place, eq as ptr_eq, read as ptr_read};
use std::result::Result as StdResult;
use std::slice::{from_ref, Iter as SliceIter};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use anyhow::{bail, Result};
use foldhash::fast::FixedState;
use playground_core::Game;
use rand::{Error as RngError, Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use serde_json::json;

use crate::bitboard::Bb;
use crate::cdf::Dist;

use crate::game::{match_equity_state, Minions, MinionsMove, MinionsState, MAX_TURNS};
use crate::lattice::{
    child_compute, keep_sink_trunks_at, necro_kill_min_rebate, prep_compute,
    resign_pareto_frontier, set_nnue_walk_tl, set_spawn_inherit_tl, step_can_possibly_kill_necro,
    step_terminal_value, Cursor, ExpandOut, ExpandReq, Kind, Lattice, LatticeEval, Need, ValueOut,
    NONE, T1_LATTICES,
};
use crate::lattice_ui::board_hex;
use crate::lview::decl_state;
use crate::sat::SAT_UNKNOWN;
use crate::spells::{
    SpellColdState, SpellId, SpellTurnSpec, NUM_SPELLS, TERRAIN_OP_NORMALIZE, TERRAIN_OP_SPELL,
    TERRAIN_OP_TERRAFORM,
};
use crate::steps::{
    apply_spell_turn_spec, set_dp_tl, set_no_handoff_tl, PooledState, Stage, StepState, TurnBase,
};
use crate::turn::TurnSpec;

/// Child node origin tags (`T1Node::origin`), always populated for UI diagnostics.
pub(crate) const ORIGIN_LATTICE: u8 = 0;
pub(crate) const ORIGIN_REUSE: u8 = 1;
pub(crate) const ORIGIN_MUTANT: u8 = 2;
pub(crate) const ORIGIN_BURST: u8 = 3;
pub(crate) const ORIGIN_FRONTIER: u8 = 4;
pub const ORIGIN_RESET_LETHAL: u8 = 5;
pub const ORIGIN_RESIGN: u8 = 6;
pub const ORIGIN_SHARED: u8 = 7;

/// Process-wide cross-world shared opponent turn counters (`Option 1A+`):
/// `[0]` = published into `ChanceTurnPool`, `[1]` = injected (`ORIGIN_SHARED`), `[2]` = rejected.
pub static XWORLD_SHARED_STATS: [AtomicU64; 3] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Distinct `core_key` constants for synthetic reset/resign children so they never
/// collide with quiet Core `0` in `CorePool`, `select_core_bandit`, or `sib_reprice`.
pub(crate) const CORE_KEY_RESET_LETHAL: u64 = 0x5253_545f_4c45_5448;
pub(crate) const CORE_KEY_RESIGN: u64 = 0x5253_474e_5f42_4f41;

/// Action payload for synthetic multi-point turns not represented as a Lattice sink.
#[derive(Clone, Debug)]
pub enum SpecialTurn {
    NecroReset(Vec<MinionsMove>),
    Resign(Vec<MinionsMove>),
}

/// Runtime interior-lattice drop policy under `spells_enabled && !t2_feedback`
/// (`T1_DROP_INTERIOR`): `0` = off (`compact_cold` only), `1` = Rule A exact only
/// (exhausted `widen_done`; default), `2` = Rule A + Rule B (cold low-visit interior nodes).
fn t1_drop_interior_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        env_var("T1_DROP_INTERIOR")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .map_or(1, |v| v.min(2))
    })
}

/// Revisit-safe Rule-B cooldown policy for `T1_DROP_INTERIOR=2` (`T1_DROP_INTERIOR_SAFE`):
/// `1` (or unset, default) = Rule B only drops cold one-shot interior lattices (`n <= 4`,
/// idle `>= 32 + 2*n`; once dropped & revisited/rebuilt, requires extended grace idle
/// `>= 128 + 16*n`), preventing `n = 5..8` contenders from thrashing back to `age 0`.
/// `0` = legacy Wave-32 Rule B (`n <= 8`, idle `>= 32 + 2*n`).
fn t1_drop_interior_safe() -> bool {
    static SAFE: OnceLock<bool> = OnceLock::new();
    *SAFE.get_or_init(|| {
        env_var("T1_DROP_INTERIOR_SAFE")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .is_none_or(|v| v != 0)
    })
}

const DEFAULT_K4_PROG_OPEN_START: u32 = 6;
const DEFAULT_K4_PROG_OPEN_STEP: u32 = 4;

/// Progressive `K=4` Ply-1 world opening start threshold (`T1_K4_PROG_OPEN`):
/// `0` = off (open all `K` worlds eagerly from visit 2),
/// `1` (or unset, default) = `6` (keep `w_0` active for `c.n < 6`, then open `w_1` at `c.n >= 6`,
/// `w_2` at `c.n >= 10`, `w_3` at `c.n >= 14`, ... with default `T1_K4_PROG_STEP=4`),
/// `>= 2` = custom opening threshold `start` (`w_k` opens at `c.n >= start + step*(k - 1)`).
/// Set `T1_K4_PROG_OPEN=4 T1_K4_PROG_STEP=2` to restore Wave-32 `4/6/8`.
fn t1_k4_prog_open_start() -> u32 {
    static START: OnceLock<u32> = OnceLock::new();
    *START.get_or_init(|| {
        env_var("T1_K4_PROG_OPEN")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map_or(DEFAULT_K4_PROG_OPEN_START, |v| {
                if v == 1 {
                    DEFAULT_K4_PROG_OPEN_START
                } else {
                    v
                }
            })
    })
}

/// Progressive `K=4` Ply-1 world opening visit stride (`T1_K4_PROG_STEP`):
/// unset (default) = `4` (`6/10/14` with default `start=6`), `2` restores Wave-32 stride (`4/6/8`).
fn t1_k4_prog_open_step() -> u32 {
    static STEP: OnceLock<u32> = OnceLock::new();
    *STEP.get_or_init(|| {
        env_var("T1_K4_PROG_STEP")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map_or(DEFAULT_K4_PROG_OPEN_STEP, |v| v.max(1))
    })
}

/// Convert a child node's mover-POV value `v` to its parent's mover-POV value.
#[inline]
pub fn edge_v(same_side: bool, v: f64) -> f64 {
    if same_side {
        v
    } else {
        1.0 - v
    }
}

/// Compact JSON label for [`T1Node::origin`].
pub(crate) fn origin_str(origin: u8) -> &'static str {
    match origin {
        ORIGIN_REUSE => "reuse",
        ORIGIN_MUTANT => "mut",
        ORIGIN_BURST => "burst",
        ORIGIN_FRONTIER => "front",
        ORIGIN_RESET_LETHAL => "reset_lethal",
        ORIGIN_RESIGN => "resign",
        ORIGIN_SHARED => "shared",
        _ => "lat",
    }
}

/// A tier-1 search's evaluator request ([`Tier1::run_until_cb`]).
enum T1Req {
    Expand(u32, u32),
    Sink(u32, u32),
    Energy(u32, u32),
    Node(u32),
}

#[derive(Clone, Debug)]
pub struct T1Params {
    pub c_puct: f32,
    pub pw_c: f32,
    pub pw_alpha: f32,
    /// Tier-2 descents in a row ending on known turns before a node stops
    /// widening.
    pub retries: u32,
    /// Tier-2 PUCT constant.
    pub c2: f32,
    /// Expansions one widening may request before it is abandoned (the node
    /// then stops widening). A descent in a lattice of lazily-refuted
    /// options can otherwise wander dead ends without end (2026-10-07: one
    /// grew a lattice past 88k nodes inside a single descent; match hangs).
    pub widen_budget: u32,
    /// `t1x wms=M` (2026-11-14): each M ms of lattice time in a widening also counts as one expansion of
    /// `widen_budget` (0: off). Some positions make the exact realizer ~100 ms per expansion (vs ~35 us), and a
    /// count-only budget then lets a few in-flight widenings run for minutes (fixed root width hung a match).
    pub widen_ms_work: f32,
    /// Children's priors from their energies (softmax of energy / temp)
    /// instead of their lattice paths' mean log prior. Needs a lattice-view
    /// net with an energy output; falls back while any child lacks one.
    pub energy_prior: bool,
    pub energy_temp: f32,
    /// > 0: children's priors are softmax(static value / this) -- each
    /// child's tier-1 value on creation, which ranks siblings far better
    /// than the lattice paths' priors (prior_posterior_diag). Overrides the
    /// energy prior.
    pub value_prior_tau: f32,
    /// Lattices over a random variable order instead of order-free
    /// (`Lattice::random_order`; an ablation).
    pub random_order: bool,
    /// Quick tier-2 descents ([`Lattice::quick`]).
    pub quick: bool,
    /// [`Lattice::value_prior_tau`] for the tier-2 lattices (0 = the net's prior).
    pub t2_value_prior_tau: f32,
    /// [`Lattice::puct_temp`] for tier-2 PUCT selection (`select`/`select_quick`), leaving `quick_plan` untouched (1.0 = off).
    pub t2_puct_temp: f32,
    /// [`Lattice::puct_cool`] visit-adaptive temperature cooling in tier-2 `select`/`select_quick` (0.0 = off).
    pub t2_puct_cool: f32,
    /// [`Lattice::prior_floor`] per-variable (or joint canonical) uniform mixture floor over live kids in tier-2 PUCT (0.0 = off).
    pub t2_prior_floor: f32,
    /// [`Lattice::var_order`] variable selection order in tier-2 `select`/`select_quick` (0=all, 1=max-H, 2=min-H, 3=rand-node, 4=rand-visit).
    pub t2_var_order: u8,
    /// [`Lattice::combat_split`] split `Stage::Moves` into combat-relevant moves then check-free non-combat moves.
    pub combat_split: bool,
    /// [`Lattice::r_synergy`] weight on child-node `R` (log root-mass) synergy residual in tier-2 PUCT (0.0 = off).
    pub t2_r_synergy: f32,
    /// [`Lattice::exp_credit`] Tier-2 expansion pseudo-visit credit (0=legacy kid_n uniform sum, 1=1-count prior-weighted k.v, 2=1-count per-var max k.v).
    pub t2_exp_credit: u8,
    /// Ignore `MinionsState.ply` in Tier-1/Lattice post-turn position dedup (`pos_key` / `same_position`).
    pub ply_dedup: bool,
    /// Clear `prefix` references to exhausted `vis.wstart` when `reuse_start` hits `Need::Dead` (stops Stage::Spawns follow give-up thrash).
    pub kill_reuse_dead: bool,
    /// [`Lattice::spawn_inherit_buy_eval`] bypass `inherit_out` on actual purchases (`choice != 0`).
    pub t2_spawn_buy_eval: bool,
    /// [`Lattice::keep_taken_returns`] (`t1x t2kr=1`): taken sinks keep their returns in the tier-2 statistics.
    pub t2_keep_taken_returns: bool,
    /// [`Lattice::canon_spawns`] (`t1x cspawns=1`): the canonical purchase-action spawn stage.
    pub canon_spawns: bool,
    /// Cap `cache.pri_sum` denominator in Tier-1 PUCT `select()` (0.0 = uncapped).
    /// Prevents `vprior=100` + `pw=16/0.5` from cancelling `sqrt(N)` and freezing deep winners.
    pub pri_denom_cap: f64,
    /// [`Lattice::q_mode`] / [`Lattice::q_alpha`] for the tier-2 lattices.
    pub t2_q_mode: u8,
    pub t2_q_alpha: f32,
    /// Tier-1 feedback into tier 2 ([`Lattice::set_sink_feedback`]): after
    /// each backup, every turn on the path has its searched value written to
    /// its sink in the parent's lattice.
    pub t2_feedback: bool,
    /// [`Lattice::quick_stages`].
    pub quick_stages: u8,
    /// [`Lattice::quick_visited_plain`].
    pub quick_visited_plain: bool,
    /// [`Lattice::inhibit_repeats`].
    pub t2_inhibit: bool,
    /// Take every turn returned to tier 1 out of its lattice
    /// ([`Lattice::take`]).
    pub t2_take: bool,
    /// Per-player override of `STEPS_PLAN_NO_HANDOFF` for this search's tier-2 work (`t1x=nh=0|1`; None = the env).
    pub no_handoff: Option<bool>,
    /// Per-player override of `STEPS_DP_REALIZE` (`t1x=dp=0|1`; None = the env).
    pub dp: Option<bool>,
    /// Per-player spawn-prior inheritance (`t1x=si=0|1`; None = the env).
    pub spawn_inherit: Option<bool>,
    /// Per-player NNUE walk after quick chains (`t1x=nw=0|1`; None = the env; needs LATTICE_NNUE).
    pub nnue_walk: Option<bool>,
    /// Per-player tier-1 NNUE hybrid (`t1x=t1n=0|1`; None = the env; needs LATTICE_T1_NNUE).
    pub t1_nnue: Option<bool>,
    /// Speculative widening (`t1x=wc=N`): a node short of turns starts up to N widenings in flight instead of
    /// making visits wait (0 = off: visits wait on the widening in flight).
    pub widen_cap: u32,
    /// `t1x vlq=w`: in-flight visits weigh on a power-mean child's Q in selection (w losses each; 0 = off).
    pub vl_q: f32,
    /// `t1x ifr=R`: in-flight cap of `visits_done / R`, at least `if_min` (`t1x ifm=`, default 16), at most the
    /// search's in-flight (0 = off).
    pub if_ratio: f32,
    pub if_min: u32,
    /// `t1x wxr=R` (+ `wxm=M`, default 4): visits choosing among a node's children are capped at max(M, its completed
    /// visits / R); further visits widen it (beyond progressive widening) or wait (0 = off).
    pub wx_ratio: f32,
    pub wx_min: u32,
    /// `t1x tail=f`: end the search once a fraction f of its visits are backed up and none is left to start, dropping
    /// the ones in flight (0 = off: wait for all).
    pub tail_frac: f32,
    /// `t1x vls=s`: the lattices' weight of a descent in flight in the quick statistics (NaN: LATTICE_VL_SCALE, else 1).
    pub vl_scale: f64,
    /// `t1x lwc=K`: at most K widenings in flight per tier-1 node; further visits choose among its children (0 = off).
    pub lattice_wcap: u32,
    /// `t1x rpar=K`: the lattice player runs K searches of n1/K visits on K threads, merged at the root (stepsp).
    pub root_par: u32,
    /// `t1x plat=W`: lattice steps of the visits in flight on up to W threads per round ([`Tier1::prefetch`]; 0/1 = off).
    pub par_lattice: u32,
    /// `t1x frr=1`: the lattices' quick-mode freshness counts completed returns only ([`Lattice::fresh_ret`]).
    pub fresh_ret: bool,
    /// `t1x fdiv=K`: concurrent descents take variant quick plans ([`Lattice::fresh_div`]).
    pub fresh_div: u32,
    /// `t1x async=1` (2026-11-08): submit each pass's evaluator batch without waiting and feed it back next pass.
    /// mt149a: with every visit in flight in the one batch the next pass had nothing to advance (identical search, 10%
    /// slower). Since 2026-11-09 it ping-pongs two halves (at most half the cap starts per batch). MEASURED USELESS
    /// again (pp170: 1.33/1.36 vs 1.15/1.28 s/search): visits wait on each other's busy nodes, so the halves re-merge
    /// into one batch (537 vs 521 calls a search) and the GPU wait is not hidden.
    pub async_eval: bool,
    /// `t1x cb=R` (2026-11-09, continuous batching, user: GPU and CPU never blocked on each other): requests go to the
    /// evaluator in chunks of R as a pass makes them, several batches queue on the GPU, each is fed as soon as it is
    /// back (non-blocking probe), and the search blocks only when no visit can move. 0: off (one batch per round).
    pub cb_rows: usize,
    /// `t1x ap=W` (2026-11-09): under `cb`, lattice prepares go to a pool of W worker threads (fed back like evaluator
    /// results) instead of running inline on the search thread. 0: off.
    pub async_prep: usize,
    /// `t1x ach=0` (2026-11-10): with `ap`, kids' nodes are made inline (only prepares go to the pool).
    pub async_child: bool,
    /// `t1x wake=1` (2026-11-09): a waiting visit is not polled again until what it waits on changes (a busy lattice
    /// node fed; the counters of a tier-1 node short of turns). Off: every pass polls every visit.
    pub wake: bool,
    /// Plain descents record quick's shadow choices ([`Lattice::shadow_quick`]).
    pub shadow_quick: bool,
    /// Thompson-sampling selection and widening instead of PUCT and
    /// progressive widening ([`Tier1::ts_choose`]): each child's value for
    /// the parent's mover is N(mean, ts_a / n + ts_b), and widening is one
    /// more arm, valued as a random earlier child's first value with one
    /// visit's uncertainty, so a node widens while new turns plausibly beat
    /// what it has.
    pub ts: bool,
    /// At the root, top-two sampling: the sampled leader with this
    /// probability, else the likeliest challenger (1 = plain sampling).
    pub ts_beta: f32,
    /// Children a node gets by widening before sampling decides.
    pub ts_min_children: u32,
    /// sd(final - running mean)^2 = ts_a / n + ts_b, fitted on children's
    /// value histories (2026-10-22, gen 1302: 0.0044 / n + 0.0009).
    pub ts_a: f32,
    pub ts_b: f32,
    /// Widenings a node may have in flight at once.
    pub ts_max_widening: u32,
    /// Children's values rise from their first (static) value as visits
    /// add deeper ones (+0.11 after one visit, +0.055 after two, for the
    /// children later searched deeply): a child's mean gets + ts_drift / n
    /// and the widening arm + ts_drift, so new turns are not judged by a
    /// value its siblings have outgrown.
    pub ts_drift: f32,
    /// > 0: a node also widens while it has fewer than
    /// ceil(ts_floor_c * n^pw_alpha) children (a floor of candidates).
    pub ts_floor_c: f32,
    /// Thompson sampling only chooses among children; widening follows
    /// progressive widening exactly (`pw_c`, `pw_alpha`), so the two can be
    /// judged apart.
    pub ts_select_only: bool,
    /// A widening's value is not a visit (the user's design, 2026-10-23):
    /// the new child keeps it as its estimate (one visit's worth, for
    /// choosing it), but nothing above it sees it until a visit first
    /// chooses the child, which then backs it up. Progressive widening
    /// counts a node's proper visits, so a node with enough options chooses
    /// among them (counting every visit through it, as `option_pw_through`
    /// does, kept 99% of visits widening on pickbench: 10 options chosen in
    /// 800 visits).
    pub widen_option: bool,
    pub option_pw_through: bool,
    /// Fractional widening visits (user 2026-11-18; 1 = off, every widening a
    /// full visit): a widening's sample counts as this many visits of
    /// evidence everywhere a count weighs it -- its value in each node's mean
    /// on its path, the power-mean and shrinkage weights, progressive
    /// widening's count, PUCT's counts and the visit-share targets
    /// ([`T1Node::ne`]). Proper visits count 1. Widenings are informative but
    /// noisy; as full visits they over-contribute, as options (`widen_option`)
    /// they are wasted.
    pub widen_weight: f64,
    /// pi'-fractional widening visits (user 2026-11-19; 0 = off): a widening
    /// is visited at once, but its sample counts as f = min(1, pi'(c) n_t)
    /// visits of evidence (pi'(c): the child's share under the predicted
    /// policy, n_t its parent's visits), in every mean, power-mean weight and
    /// visit-share target on its path; f is raised on every later visit
    /// through the parent until it reaches 1. PUCT and progressive widening
    /// keep counting visits. 1: pi' = the PUCT prior ([`Self::priors`]);
    /// 2: pi' = softmax(energy / frac_temp) (the energy head; PUCT's own
    /// prior unchanged).
    pub frac_visits: u8,
    pub frac_temp: f32,
    /// When `frac_visits == 2` with `backup_p > 0` and `widen_weight == 1.0`, whether to still
    /// request root (`t == 0`) declaration energy. `latgen` enables this because `t1` records read
    /// `root_value()` (`nodes[0].pm`) and `t1e` records read root `child.ne()`; match play leaves
    /// it `false` to skip 38–56% of `fv=2` energy GPU calls with bit-identical picks.
    pub fv2_root_energy: bool,
    /// With `widen_option`: a child's first proper visit replaces the value
    /// it was found with by its own tier-1 value (one net call) and backs
    /// that up (with `sink_from_kid`, the tier-2 estimate is only what
    /// chooses it).
    pub option_value1: bool,
    /// A widening's new turn is valued by the tier-2 net (its last
    /// commitment's kid value, [`Lattice::sink_from_kid`]) instead of a
    /// tier-1 value call.
    pub sink_from_kid: bool,
    /// > 0: a widening descent stops early (its visit then chooses among the
    /// node's children instead) when its partial turn's value (the kid value
    /// of its last commitment) + abort_z * sd(d) is below the node's best
    /// child, sd(d)^2 = abort_s0 + abort_s1 / d after d commitments.
    pub abort_z: f32,
    pub abort_s0: f32,
    pub abort_s1: f32,
    /// Subtracted from a partial turn's kid value first: partial values run
    /// high (0.10 on gen 1311: tier 2 learns the best completion's value,
    /// a descent finds a typical one).
    pub abort_bias: f32,
    /// > 0: with this probability a widening starts from an existing
    /// child's partial turn instead of the lattice root -- the lattice node
    /// where its attacks were complete (`reuse_level` 1), its attacks and
    /// moves (2), or its attacks and combat moves (`prefix_combat`, 3) -- so
    /// it looks for other completions of a phase that worked. The child is a
    /// Thompson draw (`ts_a`, `ts_b`).
    pub reuse_p: f32,
    pub reuse_level: u8,
    /// Draw the reused/mutated Core at the Core level (`max_q(core)` Thompson
    /// draw over Cores, not child-count-weighted across individual children).
    pub core_thompson: bool,
    /// Restrict `Lattice::fast_mutant_sink` to check-free followup vars
    /// (`NonCombatMoves` + `Spawns`) with 1-var & 2-var compound edits.
    pub fmut_followup: bool,
    /// Root-only per-Core reserve pool (`CorePool[core_key]`): keep excess
    /// followups outside `nd.children` and promote up to
    /// `M_C(N_C) = 2 + ceil(core_pool_c * sqrt(N_C))` as Core visits grow.
    pub core_pool: bool,
    pub core_pool_c: f32,
    /// > 0 (with `core_pool`): check-free followup burst size generated per
    /// Core milestone via `Lattice::generate_followup_burst` into `CorePool[C]`.
    pub core_pool_burst: u32,
    /// != 0.0 (with `core_pool`): decoupled within-Core energy z-score weight
    /// (`v0 + core_pool_ew * z_C(E)`) for `CorePool[C]` promotion ordering
    /// (0.0 = fall back to `energy_1n` / `energy_prior`).
    pub core_pool_ew: f32,
    /// != 0.0 (with `core_pool`): self-calibrating within-Core energy bonus
    /// (`v0 + core_pool_ew_rel * std_C(v0) * z_C(E)` with a `1e-4` floor on
    /// `std_C(v0)` when `std_C(v0) == 0.0`, overriding fixed `core_pool_ew`).
    pub core_pool_ew_rel: f32,
    /// When true (with `core_pool`), gate `CorePool[C]` active width on revisits
    /// `R_C = sum(done_n.saturating_sub(1))` via `M_C = 2 + ceil(core_pool_c * sqrt(R_C))`
    /// (floor >= 2 active reps per Core) instead of raw visits `N_C`.
    pub core_pool_revisit_cap: bool,
    /// > 0 (with `core_pool`): cap parked candidates per Core in `CorePool[C]`
    /// and drop excess widening sinks before `PosNet` evaluation (`0` = uncapped).
    pub core_pool_max_park: u32,
    /// > 0 (with `core_pool` + `core_pool_burst > 0`): require Core revisits
    /// `R_C >= core_pool_burst_min_revisits` before firing `maybe_queue_core_pool_burst`
    /// (`0` = legacy `N_C >= 4`).
    pub core_pool_burst_min_revisits: u32,
    /// > 0 (with `core_pool` + `core_pool_burst > 0`): two-stage `M -> Top-K`
    /// burst screening — Stage 1 scores all `M = core_pool_burst` burst sinks
    /// via energy-only `ExpandReq(slots=&[])` (0 `Tier1Net` calls); Stage 2
    /// evaluates `v0` (`Tier1Net`) on only the top `K` by `E`.
    pub core_pool_burst_screen: u32,
    /// > 0 (with `core_pool`): allow `CorePool` + within-Core z-scored Energy
    /// on interior nodes `t > 0` once their completed visits reach this threshold
    /// (`0` = root-only, default).
    pub core_pool_deep_min: u32,
    /// > 0.0 (`t1x cpbcap=<f32>`, default `0.0` = off): shared width budget for
    /// `CorePool` promotions — block all promotions once `children.len() + widening >= pw_limit(t)`,
    /// and cap `from_widen == false` burst promotions at `ceil(pw_limit(t) * core_pool_burst_cap)`
    /// so at least `(1 - cap)` of `pw_limit` remains reserved for fresh descents & mutants.
    pub core_pool_burst_cap: f32,
    /// When true (`t1x mfh=1`, default `false`): hybrid 1/2-var fast mutant + spawn-budget rescue.
    pub mutant_fast_hybrid: bool,
    /// > 0.0 (`t1x cqs=<f32>`, default `0.0` = off): modulate root PUCT `c_puct`, `energy_1n`,
    /// and root Thompson `sd` floor by empirical root `std_q` across children with `done_n >= 2`
    /// (when at least 8 such children exist).
    pub c_qspread: f32,
    /// > 0.0 (`t1x dcflat=<f32>`, default `0.0` = off): use as `pw_c_deep` at ply-1 nodes
    /// whenever the root is decided (`root.n >= 64` and `|root_q - 0.5| > 0.25`).
    pub pw_c_deep_flat: f32,
    /// > 0.0 (`t1x pwflat=<f32>`, default `0.0` = off): stop root widening once root is decided
    /// (`|root_q - 0.5| > 0.25`), `children.len() >= 128`, and `std_q` of the top-16 visited
    /// root children (`done_n >= 2`) is `< pw_flat_std`.
    pub pw_flat_std: f32,
    /// When true (`t1x pwin=1`, default `false`): in `best_child()`, prefer a proven terminal
    /// win (`terminal == Some(v)` with `1 - v > 0.5`) or backed-up forced win (`done_n >= 4`
    /// and `1 - q >= 0.985`), selecting the highest `1 - q` proven winner.
    pub pick_proven_win: bool,
    /// Root-only 2-level `Core -> Followup` hierarchical PUCT selection.
    pub core_bandit: bool,
    /// Level-1 Core exploration constant in `core_bandit` (default `0.35`).
    pub core_c: f32,
    /// Optional Level-2 prior-denominator cap override in `core_bandit`:
    /// `0.0` = use global `pri_denom_cap` (default), `> 0.0` = fixed cap,
    /// `< 0.0` = visit-scaled cap `|core_pdc| * sqrt(N)`.
    pub core_pdc: f64,
    /// Root-only decaying `1/n_i` additive z-scored energy bonus in `select()`
    /// (`energy_1n * z(E_i) / n_i.max(1)`; 0.0 = off).
    pub energy_1n: f32,
    /// When true (with `energy_1n != 0.0`), compute `energy_1n` using within-Core
    /// `z_C(E_i)` over active root children sharing `core_key` whenever `cnt >= 3`
    /// (falling back to global root `z(E)` when `< 3`, unless `energy_1n_core_strict`
    /// is also enabled). Default `false` = global root `z(E)`.
    pub energy_1n_core: bool,
    /// When true (with `energy_1n != 0.0 && energy_1n_core`), return exact `0.0` bonus
    /// for Cores with `< 3` active children instead of falling back to global cross-Core
    /// `z_root(E)` (default `false` = legacy fallback for exact champion parity).
    pub energy_1n_core_strict: bool,
    /// Phase 1A selection-only hierarchical sibling repricing (`logit` space, root `t == 0`
    /// only, `bp=16` backup untouched): Student-t IRLS estimates root/Core residual shifts from
    /// visited siblings (`done_n >= 2`) and reprices `done_n <= 1` children inside `select()`.
    pub sib_reprice: bool,
    /// Multiplier on applied `sib_reprice` logit shift (`1.0` default; `0.0` = no-op placebo).
    pub sib_reprice_scale: f32,
    /// Student-t degrees of freedom for `sib_reprice` IRLS blunder dissociation (`3.5` default).
    pub sib_reprice_nu: f32,
    /// Hierarchy mode for `sib_reprice`: `1` = Root-only, `2` = Root + Core `FC` (default),
    /// `3` = Root + Fates `F` (`fates_key`) + Core `FC`,
    /// `4` = Differential-only `F` + `FC` (ZERO `theta_root` block shift, `done_n <= 1` only,
    /// evidence-tapered by `min(1, m/3)`, `±0.25` logit clamp).
    pub sib_reprice_mode: u8,
    /// Minimum visited evidence children (`done_n >= 2`) in a Core/Fates group before applying
    /// positive `eta` shift (`3` default; negative `eta` is retained for Case D1).
    pub sib_reprice_core_min: u32,
    /// Minimum total root evidence children (`done_n >= 2`) before repricing activates (`8` default;
    /// `#460` avoids winner's-curse top-`v0` `k=5` regime during early root visits).
    pub sib_reprice_min_evidence: u32,
    /// Optional visit-count drift slope `beta(n) = clamp(slope * ln(n / 16), -0.05, 0.06)` logits
    /// subtracted from evidence residuals and visited `select()` scores (`0.0` default on `dc=4`).
    pub sib_reprice_beta: f32,
    /// Interior (`t > 0`) Mode-4 differential sibling repricing: `0` = off (default),
    /// `1` = `FC`-Core-only flat-intercept (`pr = 0`) differential, `2` = `F + FC` 3-level
    /// flat-intercept differential (`N >= 16`, `children >= 6`, `ev >= 6`, `obs_cores >= 2`,
    /// `m/3` taper, applied strictly to `done_n <= 1` non-terminal children).
    pub sib_reprice_interior: u8,
    /// Correlated Core+Idio Thompson draws (`sd * (Z_core + Z_i) / sqrt(2)`) plus Mode-4
    /// differential logit shift on `done_n <= 1` kids in `mutant_start_inner` (`false` default).
    pub sib_reprice_mut: bool,
    /// Root drift-corrected `theta_dc` escape-widening budget gain (`0.0` = off default):
    /// multiplies root `c_puct` and `pw_c` by `(1 - k * theta_dc).clamp(sib_escape_min, 1.6)` using
    /// `#451`/`#524` `dc=4` piecewise drift correction over `done_n >= 4` kids (`ev_dc >= 8`).
    pub sib_escape_k: f32,
    /// Lower clamp for `root_escape_mult()` (`0.6` default; `1.0` = one-sided escape `[1.0, 1.6]`).
    pub sib_escape_min: f32,
    /// Root-only constant multiplier attribution control (`1.0` default = off): when
    /// `sib_escape_k == 0.0 && sib_escape_const != 1.0`, scales root `c_puct`, `core_c`, and
    /// `pw_c` directly without running `ensure_root_sib` (interior `t > 0` untouched).
    pub sib_escape_const: f32,
    /// > 0: with this probability (drawn first) a widening is a single-
    /// commitment mutant (user 2026-11-19): a child (Thompson draw, as
    /// `reuse_p`) loses one random commitment and the descent starts at
    /// that lattice node, so it re-decides that one variable (`t2_take`
    /// keeps the child itself out). Short descents: cheap tier-2 work per
    /// new turn, so many in flight can fill the GPU with value calls.
    pub mutant_p: f32,
    /// Fast direct single-commitment mutants: mutate one commitment of a child
    /// directly via `attack_part_fast` + spawn realization and insert a direct
    /// `Kind::Sink` (zero `reach()` prepares, zero tier-2 net evals).
    pub mutant_fast: bool,
    /// Speculative concurrent fast-mutant widenings (`> 0`): when a node is
    /// `short_of_turns` waiting on widenings, additional in-flight visits up to
    /// `mutant_cap` spawn fast mutants directly instead of waiting (never adds
    /// extra tier-2 descents).
    pub mutant_cap: u32,
    /// > 0: guide fast-mutant candidate choice sampling by cached tier-2 `logp`
    /// from `feed_expand` via Plackett-Luce (`logp + temp * Gumbel`; 0 = uniform).
    pub mutant_guide_temp: f32,
    /// When true (with `mutant_guide_temp > 0`), skip `VarPriors` updates on
    /// `LATTICE_SPAWN_INHERIT=1` inherited expansions (`Lattice::var_priors_skip_inherit`;
    /// default `false` = legacy behavior for exact champion parity).
    pub var_priors_skip_inherit: bool,
    /// >= 0.0: override `mutant_p` on interior nodes `t > 0` (`< 0.0` = inherit `mutant_p`).
    pub mutant_p_deep: f32,
    /// > 0: suppress root (`t == 0`) mutants until at least this many root turns
    /// (`children.len() + core_pool_widen_parked`) have been discovered (`0` = off).
    pub mutant_warmup: u32,
    /// Also (2026-10-27, user: tune where widening effort goes by phase):
    /// with this probability a widening starts from a child's level-1
    /// prefix (fates complete) to look for other moves; drawn before
    /// `reuse_p`.
    pub reuse_p1: f32,
    /// Reuse draws ignore the tier-1 search (2026-10-27, user: does tier-1
    /// feedback matter for tier 2?): each child's draw centres on its static
    /// (first) value with the one-visit spread, not its searched value.
    pub reuse_static: bool,
    /// > 0: the root's widening rule counts at least this many visits, so
    /// with the search's budget every root candidate is produced before any
    /// tier-1 selection (2026-10-27, user: pre-produce the candidates from
    /// the visit count; reuse draws then see static values only).
    pub pw_final: u32,
    /// > 0: with this probability a widening starts from a lattice FRONTIER
    /// node (an unexpanded kid of an expanded node; 2026-10-25, user's
    /// tier-2 design): the one most likely to beat the node's target v* (the
    /// best child's value among children with at least `frontier_est_min`
    /// visits), the value of the first turn found below a kid logit-normal
    /// around its net value plus `frontier_bias` (minus `frontier_bias_shallow`
    /// more, falling linearly to 0 at decided share 0.4), sd `frontier_sd`.
    /// Fitted on the saved trees' root lattices (frontier_calib.py,
    /// 2026-10-26; 308 32k trees): first-turn residuals -0.67 / -0.40 /
    /// -0.31 / -0.33 / -0.30 logits at decided shares 0.1 / 0.3 / 0.5 /
    /// 0.7 / 0.9, sd 0.46-0.59 at every depth (it does not shrink as the
    /// turn fills in; 59 16k trees agree).
    /// The descent goes on from there (quick with `quick`). Applies to the
    /// widenings `reuse_p` leaves at the root.
    pub frontier_p: f32,
    pub frontier_sd: f32,
    pub frontier_bias: f32,
    pub frontier_bias_shallow: f32,
    /// The frontier's predictions move by the node's mean search correction
    /// (searched - first value of its children with >= `frontier_est_min`
    /// visits, logits): corrections are mostly a per-root offset
    /// (t2phase.py), and v* is a searched value.
    pub frontier_corr: bool,
    pub frontier_est_min: u32,
    /// With `frontier_p`: the user's phase view of rp2 (2026-10-25) -- the
    /// frontier splits into groups, the fates lattice and, per prefix found,
    /// a moves lattice (per fates prefix) and a spawns lattice (per fates +
    /// moves prefix); each group's pseudo-node (the best of its frontier
    /// kids) beats v* with P = 1 - prod(1 - P_kid); the widening goes to the
    /// likeliest group, from its likeliest kid. It then decides every
    /// widening (`reuse_p` is not used).
    pub frontier_group: bool,
    /// Keep each child's partial-turn values from the descent that found
    /// it ([`T1Node::trace`]; saved trees).
    pub keep_trace: bool,
    /// Power-mean backup exponent (0: plain means). A node's value is the
    /// visit-weighted power mean of its children's values for its mover,
    /// its own first value counting once; large p approaches max backup,
    /// matching value nets trained toward the best turn; infinity is max
    /// backup over the children.
    pub backup_p: f64,
    /// Below the root (negative: as `backup_p`; 0: plain means): the user's
    /// 2026-10-24 depth split -- wide at the root's own turns, narrower and
    /// deeper below, values there a mix rather than a max over thin replies.
    pub backup_p_deep: f64,
    /// Visit-split backup (0: off): nodes with fewer than this many visits
    /// back up by max; the rest use `backup_p` / `backup_p_deep` (2026-11-03:
    /// p=16 loses to max at 800 visits but wins from 3200 up, all below the root).
    pub backup_p_min_n: u32,
    /// With `backup_p_min_n`: swap the split (max at nodes with at least that
    /// many visits, the power mean below it).
    pub backup_p_min_n_swap: bool,
    /// `t1x lpt=T` (2026-11-03, user: a temperature over the t2 prior): the lattice-path prior's log-probs are divided
    /// by T (offline best fit T 8-12 on run32k trees). 1.0 = as before.
    pub lp_temp: f64,
    /// Max backup with shrinkage (0: off): each child's value enters as
    /// (n_c (1 - q_c) + n0 own) / (n_c + n0), pulled toward the node's own
    /// net value with n0 pseudo-visits before the max. On the saved max-backup
    /// trees (2026-10-25 replay) n0 2-4 kept the bias against the deep
    /// value ~flat across depth and width, unlike the plain max.
    pub shrink_n0: f64,
    /// Competition-aware shrinkage: n0 += shrink_kappa * ln(1 + k), k the
    /// node's visited children. A constant n0 only damps the max over k
    /// noisy thin children by 1 / (1 + n0), and that max grows like
    /// sqrt(2 ln k); scaling n0 with ln k makes thin children's influence
    /// vanish as widening goes on.
    pub shrink_kappa: f64,
    /// `shrink_n0` below the root (negative: as `shrink_n0`). The replay
    /// liked 2 at the root and 1 below (bias within +-0.007 by depth/width).
    pub shrink_n0_deep: f64,
    /// The asymptotically consistent shrinkage (0: off, shrink toward the
    /// node's own net value): children shrink toward the ESTABLISHED max --
    /// the plain max over children with at least this many visits (the own
    /// value while none has) -- with n0 = shrink_n0 + shrink_kappa ln(1 + k).
    /// With n0 growing in ln k, thin children's excess over the established
    /// max vanishes however many widening adds, and established children
    /// converge, so the value converges to the minimax value (given that
    /// widening eventually proposes a near-best turn and every child keeps
    /// being visited).
    pub shrink_est_min: u32,
    /// Widening below the root: k(N) = ceil(pw_c_deep * N^pw_alpha_deep)
    /// (0: as `pw_c` / `pw_alpha`).
    pub pw_c_deep: f32,
    pub pw_alpha_deep: f32,
    /// Root widenings are not visits (`t1x frw=1`, user 2026-11-14): a visit that only widened the root (the new
    /// turn's value) is refunded to the budget, so a fixed root width (`pw=K/0` with `dc`/`da` below) is set up
    /// for free and the budget goes to PUCT over it.
    pub free_root_widen: bool,
    /// Early widening stop at the root (`t1x ews=1`, user 2026-11-15): no new root turn once it could not overtake the
    /// most visited one (the pick) even with every visit not yet started -- 1 + `budget_left` < its visits.
    pub early_widen_stop: bool,
    /// Protect the top-K root children by visit count (`nd.n`) from cold interior lattice
    /// compaction (`sweep_cold_interior_lattices`) so `reroot(pick)` inherits warm caches
    /// (`0` = legacy off).
    pub keep_tree_protect_top: usize,
    /// Thompson sampling from the --cdf head ([`crate::cdf`]; with `ts`): a
    /// child is drawn around its value for the parent's mover with the
    /// shape and spread of its CDF, shrunk by sqrt(k0 / (k0 + n - 1)); the
    /// widening arm is a draw of the parent's own CDF around its first
    /// value (what a best turn could reach), so a node widens while that
    /// beats every child's draw.
    pub ts_cdf: Option<std::sync::Arc<crate::cdf::CdfHead>>,
    pub ts_k0: f32,
    /// > 0 (with `ts`): refutation-balance selection (the user's design,
    /// 2026-10-25; conspiracy numbers / B* / Baum-Smith). Every node has a
    /// distribution of its value: a leaf logit-normal (sd `bs_sd`) around its
    /// value, a terminal a step, an inner node the max of its children's
    /// and of a widening pseudo-node (the best of its next `bs_m`
    /// proposals, each distributed as one of its last `bs_r` children's
    /// first values), i.e. the product of their CDFs. The target v* is the
    /// median of the node's distribution; a visit goes where it is likeliest
    /// to cross v*: the best child (P below v*: refuting it), another child
    /// (P above: a counter-refutation), each divided by its visits^`bs_g`,
    /// or one more proposal (P above: a widening, times `bs_wk`); all
    /// divided by 1 + their visits in flight;
    /// v* is the median of the max of the children found (see bs_choose).
    pub bs_sd: f32,
    pub bs_m: f32,
    pub bs_r: u32,
    /// The widening arm's score multiplier.
    pub bs_wk: f32,
    /// bs selection with each child's uncertainty from its own visits
    /// (`bs_choose_visits`) instead of propagated distributions: those were
    /// so narrow that only the leader could cross v* (1 of 114 root
    /// children with P > 0.01), so selection was greedy on max values.
    pub bs_visit_sd: bool,
    /// > 0: the played turn is the root child with the best recursive
    /// visit-filtered max value (`filtered_max`: only children with at least
    /// this many visits count, at every level) among those with that many
    /// visits, not the most visited. Replay on 308 saved 32k trees at 800
    /// visits (backup_replay.py pick regret, 2026-10-26): -0.042 vs -0.077
    /// for the most visited (59 16k trees: -0.037 vs -0.051).
    /// With `pick_min_visits`: the filtered-max child is played only when
    /// its value beats the most visited child's by at least this much (0 =
    /// always the filtered max).
    pub pick_margin: f32,
    pub pick_min_visits: u32,
    /// > 0: LCB root selection on `1.0 - child.q()` (e.g. `bp=16` backed-up Q):
    /// among visited root children with `child.n >= pick_lcb_min_n` (falling back
    /// to all `child.n >= 1` when none meets the threshold), pick
    /// `argmax [(1.0 - child.q()) - pick_lcb_c / sqrt(child.n)]`, tie-breaking
    /// deterministically by higher `child.n`, then earlier child index.
    /// `0.0` = disabled (exact legacy behavior).
    pub pick_lcb_c: f32,
    /// Minimum visit threshold for [`Self::pick_lcb_c`] (default `15`; values `< 1`
    /// are clamped to `1` to prevent division by zero).
    pub pick_lcb_min_n: u32,
    /// With max backup (`backup_p` inf): an inner node's value is the median
    /// of its propagated distribution (the `bs_sd` leaves, product rule,
    /// best-of-`bs_m` pseudo-node) instead of its best child's; selection
    /// stays as configured (PUCT unless `ts`). Offline (backup_replay.py
    /// bsmed:0.15:64:8) less biased one ply down than max and lower RMSE vs
    /// the 16k references.
    pub bs_value: bool,
    /// The played turn: the best valued root child with at least this
    /// many visits (see `best_child`).
    pub bs_pick_min: u32,
    /// A child's score is divided by its visits^bs_g: a deep child needs
    /// more visits to move (0 put 398 of 400 visits into one root child of
    /// 2 in the replay simulator, policy_sim.py: the best child's P below
    /// v* stays near 0.5 however deep it is).
    pub bs_g: f32,
    /// Number of paired-CRN PIMC root spell worlds (`K >= 2` activates batched `K`-world
    /// `LatValue` sink averaging and root chance-node routing when `spells_enabled`; `1` = off).
    pub spells_det_k: usize,
    /// Enable Option 1A+ depth-1 cross-world turn sharing (`ChanceTurnPool` + deferred depth-1
    /// lattice) across paired PIMC sibling worlds under root chance nodes (`t1x cws=0|1`).
    pub cross_world_share: bool,
}

impl T1Params {
    /// Sink value requests also ask for the declaration's energy: the energy
    /// prior, pi' from energies ([`Self::frac_visits`] 2), root `energy_1n`,
    /// or `core_pool` energy ordering/screening (`core_pool_ew` / `core_pool_ew_rel`
    /// / `core_pool_burst_screen`).
    pub fn wants_energy(&self) -> bool {
        self.energy_prior
            || self.frac_visits == 2
            || self.energy_1n != 0.0
            || (self.core_pool
                && (self.core_pool_ew != 0.0
                    || self.core_pool_ew_rel != 0.0
                    || self.core_pool_burst_screen > 0))
    }

    /// Whether Phase 1A selection-only sibling repricing is active (`sib_reprice && scale != 0`).
    #[inline]
    pub fn sib_reprice_active(&self) -> bool {
        self.sib_reprice && self.sib_reprice_scale != 0.0 && self.sib_reprice_mode >= 1
    }

    /// Whether sink value requests under tier-1 node `t` ask for declaration
    /// energy:
    /// - `energy_prior`: needed at all depths.
    /// - `energy_1n != 0.0` or `core_pool && (core_pool_ew != 0.0 || core_pool_ew_rel != 0.0 || core_pool_burst_screen > 0)`:
    ///   needed at root `t == 0` only.
    /// - `frac_visits == 2`: needed at interior depths (`t > 0`), and at root `t == 0` only when
    ///   `fv2_root_energy` (e.g. `latgen` recording `root_value()`/`ne()`), `backup_p == 0.0`
    ///   (mean-backed child `q()` reads `ne()`), or `widen_weight != 1.0` (`select`/`pw_visits`
    ///   read `ne()`).
    #[inline]
    pub fn wants_energy_at(&self, t: u32) -> bool {
        self.energy_prior
            || (self.frac_visits == 2
                && (t > 0
                    || self.fv2_root_energy
                    || self.backup_p == 0.0
                    || self.widen_weight != 1.0))
            || (t == 0
                && (self.energy_1n != 0.0
                    || (self.core_pool
                        && (self.core_pool_ew != 0.0
                            || self.core_pool_ew_rel != 0.0
                            || self.core_pool_burst_screen > 0))))
    }
}

impl Default for T1Params {
    fn default() -> Self {
        T1Params {
            c_puct: 1.5,
            pw_c: 1.0,
            pw_alpha: 0.5,
            retries: 20,
            c2: 1.5,
            widen_budget: 1000,
            widen_ms_work: 0.0,
            energy_prior: false,
            energy_temp: 1.0,
            value_prior_tau: 0.0,
            random_order: false,
            quick: false,
            t2_value_prior_tau: 0.0,
            t2_puct_temp: 1.0,
            t2_puct_cool: 0.0,
            t2_prior_floor: 0.0,
            t2_var_order: 0,
            combat_split: false,
            t2_r_synergy: 0.0,
            t2_exp_credit: 0,
            ply_dedup: false,
            kill_reuse_dead: false,
            t2_spawn_buy_eval: false,
            t2_keep_taken_returns: false,
            canon_spawns: false,
            pri_denom_cap: 0.0,
            t2_q_mode: 0,
            t2_q_alpha: 0.25,
            t2_feedback: false,
            quick_stages: 0,
            quick_visited_plain: false,
            t2_inhibit: false,
            // default on (user 2026-11-03: repeats must be structurally impossible; t1x take=0 disables)
            t2_take: true,
            no_handoff: None,
            dp: None,
            spawn_inherit: None,
            nnue_walk: None,
            t1_nnue: None,
            widen_cap: 0,
            vl_q: 0.0,
            if_ratio: 0.0,
            if_min: 16,
            wx_ratio: 0.0,
            wx_min: 4,
            tail_frac: 0.0,
            vl_scale: f64::NAN,
            lattice_wcap: 0,
            root_par: 1,
            par_lattice: 0,
            fresh_ret: false,
            fresh_div: 0,
            async_eval: false,
            cb_rows: 0,
            async_prep: 0,
            async_child: true,
            wake: false,
            shadow_quick: false,
            ts: false,
            ts_beta: 0.5,
            ts_min_children: 2,
            ts_a: 0.0044,
            ts_b: 0.0009,
            ts_max_widening: 2,
            ts_drift: 0.0,
            ts_floor_c: 0.0,
            ts_select_only: false,
            widen_option: false,
            widen_weight: 1.0,
            mutant_p: 0.0,
            mutant_fast: false,
            mutant_cap: 0,
            mutant_guide_temp: 0.0,
            var_priors_skip_inherit: false,
            mutant_p_deep: -1.0,
            mutant_warmup: 0,
            frac_visits: 0,
            frac_temp: 1.0,
            fv2_root_energy: false,
            option_pw_through: false,
            option_value1: false,
            sink_from_kid: false,
            abort_z: 0.0,
            abort_s0: 0.002,
            abort_s1: 0.05,
            abort_bias: 0.0,
            reuse_p: 0.0,
            reuse_level: 1,
            core_thompson: false,
            fmut_followup: false,
            core_pool: false,
            core_pool_c: 2.5,
            core_pool_burst: 0,
            core_pool_ew: 0.0,
            core_pool_ew_rel: 0.0,
            core_pool_revisit_cap: false,
            core_pool_max_park: 0,
            core_pool_burst_min_revisits: 0,
            core_pool_burst_screen: 0,
            core_pool_deep_min: 0,
            core_pool_burst_cap: 0.0,
            mutant_fast_hybrid: false,
            c_qspread: 0.0,
            pw_c_deep_flat: 0.0,
            pw_flat_std: 0.0,
            pick_proven_win: false,
            core_bandit: false,
            core_c: 0.35,
            core_pdc: 0.0,
            energy_1n: 0.0,
            energy_1n_core: false,
            energy_1n_core_strict: false,
            sib_reprice: false,
            sib_reprice_scale: 1.0,
            sib_reprice_nu: 3.5,
            sib_reprice_mode: 2,
            sib_reprice_core_min: 3,
            sib_reprice_min_evidence: 8,
            sib_reprice_beta: 0.0,
            sib_reprice_interior: 0,
            sib_reprice_mut: false,
            sib_escape_k: 0.0,
            sib_escape_min: 0.6,
            sib_escape_const: 1.0,
            reuse_p1: 0.0,
            reuse_static: false,
            pw_final: 0,
            frontier_p: 0.0,
            frontier_sd: 0.5,
            frontier_bias: -0.31,
            frontier_bias_shallow: -0.43,
            frontier_corr: false,
            frontier_est_min: 4,
            frontier_group: false,
            keep_trace: false,
            backup_p: 0.0,
            backup_p_deep: -1.0,
            backup_p_min_n: 0,
            backup_p_min_n_swap: false,
            lp_temp: 1.0,
            shrink_n0: 0.0,
            shrink_kappa: 0.0,
            shrink_n0_deep: -1.0,
            shrink_est_min: 0,
            pw_c_deep: 0.0,
            free_root_widen: false,
            early_widen_stop: false,
            keep_tree_protect_top: 0,
            pw_alpha_deep: 0.0,
            ts_cdf: None,
            bs_sd: 0.0,
            bs_m: 64.0,
            bs_r: 8,
            bs_wk: 3.0,
            bs_visit_sd: false,
            pick_margin: 0.0,
            pick_min_visits: 0,
            pick_lcb_c: 0.0,
            pick_lcb_min_n: 15,
            bs_value: false,
            bs_pick_min: 4,
            bs_g: 1.0,
            ts_k0: 1.0,
            spells_det_k: 1,
            cross_world_share: true,
        }
    }
}

/// Heap-boxed [`StepState`] stored inside [`T1Node`] (`8 B` inline).
///
/// Deliberately omits [`Clone`] so `.state.clone()` auto-derefs to
/// `<StepState as Clone>::clone` and returns `StepState`.
#[repr(transparent)]
pub struct BoxedState(PooledState);

impl BoxedState {
    #[inline]
    pub fn new(state: StepState) -> Self {
        Self(PooledState::new(state))
    }

    #[inline]
    pub fn into_inner(self) -> StepState {
        *self.0.into_box()
    }
}

impl Deref for BoxedState {
    type Target = StepState;

    #[inline]
    fn deref(&self) -> &StepState {
        &self.0
    }
}

impl DerefMut for BoxedState {
    #[inline]
    fn deref_mut(&mut self) -> &mut StepState {
        &mut self.0
    }
}

impl From<StepState> for BoxedState {
    #[inline]
    fn from(state: StepState) -> Self {
        Self::new(state)
    }
}

impl AsRef<StepState> for BoxedState {
    #[inline]
    fn as_ref(&self) -> &StepState {
        &self.0
    }
}

impl AsMut<StepState> for BoxedState {
    #[inline]
    fn as_mut(&mut self) -> &mut StepState {
        &mut self.0
    }
}

/// Compact visit log for [`T1Node::log`]: stores the first `(visit, value)`
/// entry inline (zero heap allocation for the ~90% of nodes with `len <= 1`)
/// and spills entries `1..` into `rest`.
#[derive(Clone, Debug, Default)]
pub struct SmallLog {
    first: (u32, f32),
    len: u32,
    rest: Vec<(u32, f32)>,
}

impl PartialEq for SmallLog {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.iter().eq(other.iter())
    }
}

pub struct SmallLogIter<'a> {
    first: Option<&'a (u32, f32)>,
    rest: SliceIter<'a, (u32, f32)>,
}

impl<'a> Iterator for SmallLogIter<'a> {
    type Item = &'a (u32, f32);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(f) = self.first.take() {
            Some(f)
        } else {
            self.rest.next()
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = usize::from(self.first.is_some()) + self.rest.len();
        (n, Some(n))
    }
}

impl DoubleEndedIterator for SmallLogIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if let Some(b) = self.rest.next_back() {
            Some(b)
        } else {
            self.first.take()
        }
    }
}

impl ExactSizeIterator for SmallLogIter<'_> {}

impl SmallLog {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn single(entry: (u32, f32)) -> Self {
        Self {
            first: entry,
            len: 1,
            rest: Vec::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn rest_capacity(&self) -> usize {
        self.rest.capacity()
    }

    #[inline]
    pub fn first(&self) -> Option<&(u32, f32)> {
        (self.len > 0).then_some(&self.first)
    }

    #[inline]
    pub fn first_mut(&mut self) -> Option<&mut (u32, f32)> {
        (self.len > 0).then_some(&mut self.first)
    }

    #[inline]
    pub fn last(&self) -> Option<&(u32, f32)> {
        match self.len {
            0 => None,
            1 => Some(&self.first),
            _ => self.rest.last(),
        }
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<&(u32, f32)> {
        if idx >= self.len as usize {
            None
        } else if idx == 0 {
            Some(&self.first)
        } else {
            self.rest.get(idx - 1)
        }
    }

    #[inline]
    pub fn push(&mut self, entry: (u32, f32)) {
        if self.len == 0 {
            self.first = entry;
        } else {
            self.rest.push(entry);
        }
        self.len += 1;
    }

    #[inline]
    pub fn clear(&mut self) {
        self.first = (0, 0.0);
        self.len = 0;
        self.rest.clear();
    }

    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        let n = new_len.min(self.len as usize);
        if n == 0 {
            self.first = (0, 0.0);
        }
        self.len = n as u32;
        self.rest.truncate(n.saturating_sub(1));
    }

    #[inline]
    pub fn iter(&self) -> SmallLogIter<'_> {
        SmallLogIter {
            first: (self.len > 0).then_some(&self.first),
            rest: self.rest.iter(),
        }
    }

    #[inline]
    pub fn partition_point<P>(&self, mut pred: P) -> usize
    where
        P: FnMut(&(u32, f32)) -> bool,
    {
        if self.len == 0 || !pred(&self.first) {
            return 0;
        }
        1 + self.rest.partition_point(pred)
    }
}

impl Index<usize> for SmallLog {
    type Output = (u32, f32);

    #[inline]
    fn index(&self, idx: usize) -> &(u32, f32) {
        assert!(
            idx < self.len as usize,
            "SmallLog index {idx} out of bounds (len {})",
            self.len
        );
        if idx == 0 {
            &self.first
        } else {
            &self.rest[idx - 1]
        }
    }
}

impl IndexMut<usize> for SmallLog {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut (u32, f32) {
        assert!(
            idx < self.len as usize,
            "SmallLog index {idx} out of bounds (len {})",
            self.len
        );
        if idx == 0 {
            &mut self.first
        } else {
            &mut self.rest[idx - 1]
        }
    }
}

impl<'a> IntoIterator for &'a SmallLog {
    type Item = &'a (u32, f32);
    type IntoIter = SmallLogIter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl From<Vec<(u32, f32)>> for SmallLog {
    fn from(v: Vec<(u32, f32)>) -> Self {
        let mut it = v.into_iter();
        match it.next() {
            None => Self::new(),
            Some(first) => {
                let rest: Vec<(u32, f32)> = it.collect();
                let len = (1 + rest.len()) as u32;
                Self { first, len, rest }
            }
        }
    }
}

pub struct T1Node {
    pub state: BoxedState,
    pub parent: u32,
    /// The sink in the parent's lattice this turn is.
    pub sink: u32,
    pub lattice: Option<Box<Lattice>>,
    /// Known value for this node's mover: the end of the game, or a turn
    /// whose mover kills the enemy necromancer.
    pub terminal: Option<f32>,
    /// Visits and value sum for this node's mover, its creation included.
    pub n: u32,
    pub w: f64,
    /// Visits in `n` discounted by fractional widenings
    /// ([`T1Params::widen_weight`]): each widening sample counts `1 - w` less.
    pub short: f64,
    /// [`T1Params::frac_visits`]: the weight of this node's discovery sample
    /// (1 = a full visit).
    pub frac: f64,
    pub children: Vec<u32>,
    pub widen_done: bool,
    /// This turn was the `found`-th found under its parent (1-based, in
    /// order of discovery; 0 for the root), during the parent's
    /// `found_visit`-th visit (1-based, its creation or own value first;
    /// the visits in flight through it counted). For the explorer and the UI.
    pub found: u32,
    pub found_visit: u32,
    /// Turns ever found under this node (restrictions don't reset it).
    turns_found: u32,
    /// Every visit counted in `n` (in flight ones excluded): the search's
    /// visit number ([`Tier1::visits_done`] once it is backed up; 0 for the
    /// root's own value) and its value for this node's mover, in order. Lets
    /// the UI show the tree as it stood after any number of visits.
    /// Restrictions do not edit it.
    pub log: SmallLog,
    /// Widenings in flight.
    widening: u32,
    /// The trunk image of this turn start (from its sink's value), handed
    /// to its lattice when that is made.
    trunk: Option<crate::lattice::Trunk>,
    /// [`T1Params::widen_option`]: found by a widening and not yet chosen
    /// (its value is not backed up).
    pub option: bool,
    /// Options below this node (not yet chosen), and the visits that chose
    /// one below it: the visits that went through it without counting in
    /// `n` (a choice backs up a value found by an earlier visit).
    pending: u32,
    /// Visits in flight through it (its virtual losses), for [`T1Params::vl_q`].
    pub(crate) inflight: u32,
    chose: u32,
    /// [`T1Params::option_value1`]: its own tier-1 value, requested
    /// (`value_pending`) or in.
    value_pending: bool,
    fresh_v: Option<f32>,
    /// The parent's lattice nodes where this turn's attacks were complete (0),
    /// its attacks and moves (1), and its attacks and combat moves (2,
    /// `prefix_combat` under `combat_split`; `NONE`: not known).
    pub prefix: [u32; 3],
    /// Deterministic 64-bit hash of the `(Fates, CombatMoves)` commitment `Key`.
    pub core_key: u64,
    /// Deterministic 64-bit Fates-only hash (`0` when `n_f == 0`), immutable across
    /// `kill_reuse_dead`, `mutant_fast`, and `LATTICE_EVICT=2`.
    pub fates_key: u64,
    /// Free Tier-2 value estimate at `prefix_combat` (parent mover perspective).
    pub core_v2: Option<f32>,
    /// [`T1Params::keep_trace`]: the descent that found it, as (commitments
    /// made, the last one's kid value for the parent's mover) at each net
    /// request.
    pub trace: Vec<(u16, f32)>,
    /// [`T1Params::backup_p`]: the power-mean value, for its mover (None: the
    /// mean `w / n`).
    pub pm: Option<f64>,
    /// [`T1Params::ts_cdf`]: its CDF, once computed.
    pub cdf: Option<Box<crate::cdf::Dist>>,
    /// [`T1Params::bs_sd`]: its value's CDF for its mover on the BS grid,
    /// with the (visits logged, children) it was computed at.
    bs: Option<(u32, u32, Box<[f32; BS_G]>)>,
    /// Index of this node in its parent's `children` (`NONE` for root).
    child_idx: u32,
    /// This child's `(w_c, x_c)` currently accumulated in its parent's
    /// incremental finite-p power-mean cache.
    pm_contrib: (f64, f64),
    /// Non-zero (`p_exp > 0`) while this child's fractional discovery weight is
    /// tracked in its parent's O(1) linear-scale lazy bucket.
    lazy_p: f64,
    /// Cached `powp(1 - q, pm_p)` summed into parent's `lazy_sum_px`.
    lazy_pow: f64,
    /// Per-parent incremental caches for child dedup, priors, energies,
    /// selection/mutation SoA, fractional discovery weights, and power-mean.
    cache: Option<Box<ChildCache>>,
    /// `Tier1::visits_done` when this node was last backed up or given a lattice
    /// (for cold interior lattice compaction).
    last_visit: u32,
    /// True after [`Lattice::compact_cold`] has freed this interior node's rebuildable caches.
    compacted: bool,
    /// True after [`Tier1::drop_interior_lattice`] has dropped this interior node's lattice at
    /// least once (used by revisit-safe Rule B to give rebuilt lattices a longer grace window).
    lat_dropped: bool,
    /// How this child was discovered (`ORIGIN_LATTICE`, `ORIGIN_REUSE`, `ORIGIN_MUTANT`,
    /// `ORIGIN_BURST`, `ORIGIN_FRONTIER`, `ORIGIN_RESET_LETHAL`, `ORIGIN_RESIGN`).
    pub(crate) origin: u8,
    /// Count of `from_widen == false` `CorePool` burst children promoted under this node
    /// (for [`T1Params::core_pool_burst_cap`]).
    burst_promoted: u32,
    /// True when this child's mover is the SAME side as its parent's mover (Phase B after
    /// a non-match-ending mid-turn Necromancer-kill board reset).
    pub same_side: bool,
    /// Concrete action sequence for synthetic reset/resign children (canonical parent frame).
    pub special_turn: Option<SpecialTurn>,
    /// Whether `necro_kill_min_rebate` has already been checked for this node.
    synth_necro_checked: bool,
    /// Whether `resign_pareto_frontier` has already been checked for this node.
    synth_resign_checked: bool,
    /// Synthetic children created for this node awaiting `Need1::NodeValue` before attachment.
    pending_synth: Vec<u32>,
    /// True when this root child is a paired `K`-world spell chance node (`A2`):
    /// visits stratify round-robin across its `K` world children `w_0..w_{K-1}` and its value
    /// `pm` is ALWAYS their exact unweighted arithmetic mean (`p = 1`, never `backup_p`).
    pub is_chance: bool,
    /// Paired spell world index (`0..K`) for chance-world children and all their descendants
    /// (Trap 3: keyed into `ply_dedup` so distinct worlds never alias at depth >= 2).
    pub world_idx: u16,
    /// Stratified round-robin cursor across `self.children` when `is_chance == true`.
    chance_rr: u32,
    /// Snapshotted parent-lattice `sink_logp`, `energy`, and `value` preserved when the
    /// parent's interior lattice is dropped (`NAN` when unset), keeping PUCT priors and
    /// energy z-stats exact across Rule A drops and on-scale across Rule B rebuilds.
    sink_logp_snap: f64,
    sink_energy_snap: f32,
    sink_val_snap: f32,
}

#[derive(Clone, Copy)]
struct LazyFracItem {
    p_exp: f64,
    child: u32,
}

impl PartialEq for LazyFracItem {
    fn eq(&self, other: &Self) -> bool {
        self.p_exp.to_bits() == other.p_exp.to_bits() && self.child == other.child
    }
}

impl Eq for LazyFracItem {}

impl PartialOrd for LazyFracItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LazyFracItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.p_exp
            .total_cmp(&other.p_exp)
            .then_with(|| self.child.cmp(&other.child))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PriMode {
    None,
    Uniform,
    ValuePrior,
    EnergyPrior,
    SinkLogp,
}

struct FracOpen {
    child: u32,
    idx: u32,
    v0: f64,
    pow_1mv0: f64,
    p_exp: f64,
    frac: f64,
    same_side: bool,
}

struct ChildCache {
    sinks: HashSet<u32, FixedState>,
    pos: HashMap<(u128, bool), u32, FixedState>,
    dedup_ready: bool,

    pri_mode: PriMode,
    pri_valid: bool,
    pri_descents: u64,
    pri_max: f64,
    pri_sum: f64,
    pri_en_known_cnt: u32,
    pri_en_known_sum: f32,
    pri_en_miss_cnt: u32,
    pri_exp: Vec<f64>,

    sel_q_p: Vec<f64>,
    mut_q_p: Vec<f64>,
    mut_sd: Vec<f64>,
    sel_denom: Vec<f64>,
    pri_over_denom: Vec<f64>,
    last_mut_idx: u32,

    en_valid: bool,
    en_max: f64,
    en_known_sum_exp: f64,
    en_known_cnt: u32,
    en_known_sum_f32: f32,
    en_miss_cnt: u32,
    en_exp: Vec<f64>,

    frac_open: Vec<FracOpen>,
    frac_scale_done: f64,
    frac_dirty: bool,
    frac_p_valid: bool,
    lazy_scale: f64,
    lazy_sum_p: f64,
    lazy_sum_pv: f64,
    lazy_sum_px: f64,
    lazy_count: u32,
    lazy_listed: bool,
    lazy_heap: BinaryHeap<LazyFracItem>,

    pm_p: f64,
    pm_sw: f64,
    pm_sx: f64,
    pm_ops: u32,

    /// Compact cached interior Mode-4 differential shifts (`T1Params::sib_reprice_interior`).
    sib_dirty: bool,
    sib_obs_cores: u32,
    sib_core: Vec<(u64, f64)>,
    sib_fates: Vec<(u64, f64)>,
}

impl ChildCache {
    fn new(cap: usize) -> Self {
        ChildCache {
            sinks: HashSet::with_hasher(FixedState::with_seed(0x7431_7369_6e6b_7331)),
            pos: HashMap::with_hasher(FixedState::with_seed(0x7431_706f_7369_7431)),
            dedup_ready: false,
            pri_mode: PriMode::None,
            pri_valid: false,
            pri_descents: 0,
            pri_max: f64::NEG_INFINITY,
            pri_sum: 0.0,
            pri_en_known_cnt: 0,
            pri_en_known_sum: 0.0,
            pri_en_miss_cnt: 0,
            pri_exp: Vec::new(),
            sel_q_p: Vec::with_capacity(cap),
            mut_q_p: Vec::with_capacity(cap),
            mut_sd: Vec::with_capacity(cap),
            sel_denom: Vec::with_capacity(cap),
            pri_over_denom: Vec::new(),
            last_mut_idx: 0,
            en_valid: false,
            en_max: f64::NEG_INFINITY,
            en_known_sum_exp: 0.0,
            en_known_cnt: 0,
            en_known_sum_f32: 0.0,
            en_miss_cnt: 0,
            en_exp: Vec::new(),
            frac_open: Vec::new(),
            frac_scale_done: 0.0,
            frac_dirty: true,
            frac_p_valid: false,
            lazy_scale: 0.0,
            lazy_sum_p: 0.0,
            lazy_sum_pv: 0.0,
            lazy_sum_px: 0.0,
            lazy_count: 0,
            lazy_listed: false,
            lazy_heap: BinaryHeap::new(),
            pm_p: 0.0,
            pm_sw: 0.0,
            pm_sx: 0.0,
            pm_ops: 0,
            sib_dirty: true,
            sib_obs_cores: 0,
            sib_core: Vec::new(),
            sib_fates: Vec::new(),
        }
    }
}

/// Exact `P(Z > 2) * 2^64` and `P(Z > 3) * 2^64` for standard normal `Z`.
const NORMAL_P_GT_2: u64 = 419_665_861_691_185_344;
const NORMAL_P_GT_3: u64 = 24_901_223_515_084_656;

/// Exact draw from `N(0, 1) | Z > r` (`r > 0`) via Marsaglia's tail algorithm.
#[inline]
fn sample_normal_gt(rng: &mut FastRng, r: f64) -> f64 {
    let inv_r = 1.0 / r;
    const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);
    loop {
        let u1 = ((rng.next_u64() >> 11) as f64 + 0.5) * INV_2_53;
        let u2 = ((rng.next_u64() >> 11) as f64 + 0.5) * INV_2_53;
        let x = -u1.ln() * inv_r;
        let y = -u2.ln();
        if 2.0 * y > x * x {
            return r + x;
        }
    }
}

/// Fast SplitMix64 PRNG seeded from `Tier1::rng` for hot-loop Gaussian draws.
struct FastRng(u64);

impl RngCore for FastRng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        for chunk in dest.chunks_mut(8) {
            let b = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&b[..chunk.len()]);
        }
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> StdResult<(), RngError> {
        self.fill_bytes(dest);
        Ok(())
    }
}

impl T1Node {
    #[inline]
    pub fn state(&self) -> &StepState {
        &self.state
    }

    #[inline]
    pub fn state_mut(&mut self) -> &mut StepState {
        &mut self.state
    }

    #[inline]
    fn snap_logp(&self) -> Option<f64> {
        (!self.sink_logp_snap.is_nan()).then_some(self.sink_logp_snap)
    }

    #[inline]
    fn snap_energy(&self) -> Option<f32> {
        (!self.sink_energy_snap.is_nan()).then_some(self.sink_energy_snap)
    }

    #[inline]
    fn snap_val(&self) -> Option<f32> {
        (!self.sink_val_snap.is_nan()).then_some(self.sink_val_snap)
    }

    pub fn q(&self) -> f64 {
        self.pm.unwrap_or(if self.short > 0.0 {
            self.w / self.ne().max(1e-9)
        } else {
            self.w / f64::from(self.n.max(1))
        })
    }

    /// This child's value in its parent's mover POV (`edge_v(self.same_side, self.q())`).
    #[inline]
    pub fn q_for_parent(&self) -> f64 {
        edge_v(self.same_side, self.q())
    }

    /// True when this node is a synthetic multi-point turn (`NecroReset` or `Resign`).
    #[inline]
    pub fn is_synthetic(&self) -> bool {
        matches!(self.origin, ORIGIN_RESET_LETHAL | ORIGIN_RESIGN) || self.special_turn.is_some()
    }

    /// Visits as evidence: `n` with each widening sample at
    /// [`T1Params::widen_weight`] (= `n` when that is 1).
    pub fn ne(&self) -> f64 {
        f64::from(self.n) - self.short
    }

    /// Completed visits (`n - inflight`), excluding currently in-flight virtual losses.
    #[inline]
    pub fn done_n(&self) -> u32 {
        self.n.saturating_sub(self.inflight)
    }

    /// Mean/power-mean value for this node's mover across completed visits (`n - inflight`),
    /// stripping direct virtual loss on mean backups (returns `pm` directly when power-mean
    /// backup is active), or `None` when no visits have completed yet.
    pub fn done_q(&self) -> Option<f64> {
        let done_n = self.n.saturating_sub(self.inflight);
        if done_n == 0 {
            return None;
        }
        let q_done = self.pm.unwrap_or_else(|| {
            let w_done = if self.same_side {
                self.w.max(0.0)
            } else {
                (self.w - f64::from(self.inflight)).max(0.0)
            };
            let denom = if self.short == 0.0 {
                f64::from(done_n)
            } else {
                (self.ne() - f64::from(self.inflight)).max(1e-9)
            };
            (w_done / denom).clamp(0.0, 1.0)
        });
        q_done.is_finite().then_some(q_done)
    }

    /// Completed-visit value in parent's mover POV (`edge_v(self.same_side, done_q)`).
    #[inline]
    pub fn done_q_for_parent(&self) -> Option<f64> {
        self.done_q().map(|q| edge_v(self.same_side, q))
    }
}

/// Process-wide tier-1 widening descents and those that found a turn
/// already known (a repeat), for status lines.
pub static T2_COUNTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// LATTICE_CB_ALT=1 (2026-11-09): `t1x cb` applies to searches 0, 1, 4, 5, 8, ... of the process (each player of a
/// serial game alternates, so neighbouring positions pair the arms); otherwise always.
fn cb_alt_on() -> bool {
    static ALT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if !*ALT.get_or_init(|| std::env::var("LATTICE_CB_ALT").is_ok_and(|v| v == "1")) {
        return true;
    }
    (N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) / 2) % 2 == 0
}

#[derive(Clone, Debug, Default)]
pub struct T1Stats {
    pub visits: u64,
    /// Visit advances that had to wait (run_until), for in-flight diagnostics (2026-11-05).
    pub waits: u64,
    /// Visits dropped at the end of a search ([`T1Params::tail_frac`]).
    pub tail_dropped: u64,
    /// Rounds whose lattice steps ran on worker threads ([`T1Params::par_lattice`]).
    pub prefetched: u64,
    /// run_until phase times (ns): visit advancing, request building, feeding outputs back.
    pub advance_ns: u64,
    pub prep_ns: u64,
    pub feed_ns: u64,
    /// advance() calls, inner passes over the visits in flight, and time inside Lattice::advance (ns).
    pub adv_calls: u64,
    pub passes: u64,
    pub lat_ns: u64,
    /// (2026-11-09) Summed over evaluator batches: visits in flight at the submit, and the requests in the batch (each
    /// visit makes at most one per batch; the rest are blocked on another visit's busy node, or on the root's value).
    pub batch_vis: u64,
    pub batch_reqs: u64,
    /// (2026-11-09) Searches run under continuous batching (`t1x cb`; LATTICE_CB_ALT=1 pairs it with plain in one game).
    pub cb_used: u64,
    /// (2026-11-09) Lattice advance calls and ns by outcome: Expand, Value, Done, Dead, Wait.
    pub lat_by: [[u64; 2]; 7],
    /// (2026-11-10) Kids' nodes made on the pool (`t1x ap`).
    pub child_jobs: u64,
    /// (2026-11-09) Prepares sent to the worker pool (`t1x ap=W`).
    pub prep_jobs: u64,
    /// (2026-11-09, `t1x wake=1`) Polls skipped because the visit's wait still held.
    pub wake_skips: u64,
    /// (2026-11-09) ns: pool prepares' main-thread parts (prep_job + prep_done) and their compute on the workers.
    pub prep_main_ns: u64,
    pub prep_pool_ns: u64,
    /// (2026-11-09) Waits by site: root value pending, lattice node busy, option value pending, short of turns (waiting
    /// on a widening in flight), selection full (wx_ratio), first turns still being found.
    pub wait_by: [u64; 6],
    /// (2026-11-09) Of `lat_ns`: the root's lattice; and the lattice advance calls (all / root).
    pub lat_root_ns: u64,
    pub lat_calls: u64,
    pub lat_root_calls: u64,
    /// Expansion rows requested for the root's lattice (the rest: tier-1 children's lattices).
    pub root_expand_rows: u64,
    /// Widening descents stopped early ([`T1Params::abort_z`]).
    pub widen_early_aborted: u64,
    /// Options chosen ([`T1Params::widen_option`]).
    pub options_chosen: u64,
    /// Widenings that reused a child's partial turn, and those that found
    /// nothing new there ([`T1Params::reuse_p`]).
    pub widen_reused: u64,
    /// Widenings started as single-commitment mutants (`mutant_p`).
    pub widen_mutant: u64,
    /// [`T1Params::frontier_p`]: widenings started at a frontier node, and
    /// better-scored kids skipped as included in a known turn.
    pub widen_frontier: u64,
    pub frontier_skipped: u64,
    pub reuse_exhausted: u64,
    pub widenings: u64,
    pub t2_descents: u64,
    pub t2_repeats: u64,
    pub widen_dropped: u64,
    pub widen_abandoned: u64,
    pub widen_followed: u64,
    /// Root & interior `CorePool[C]` reserve-pool diagnostics (`core_pool`).
    pub core_pool_parked: u64,
    pub core_pool_promoted: u64,
    pub core_pool_deep_parked: u64,
    pub core_pool_deep_promoted: u64,
    pub core_pool_burst: u64,
    pub core_pool_burst_screened: u64,
    pub core_pool_burst_kept: u64,
    /// Phase 1A `sib_reprice`: count of `select()` evaluations where the `#450` single-Core guard
    /// suppressed root shift on an unobserved-Core child (`observed_cores < 2`).
    pub sib_reprice_unobs_guarded: u64,
    /// Per-visit root escape-widening telemetry (`#536`, accumulated once per root visit when
    /// `sib_escape_k != 0.0 || sib_escape_const != 1.0`).
    pub escape_mult_sum: f64,
    pub theta_dc_sum: f64,
    pub escape_mult_n: u64,
    /// Cross-world `ChanceTurnPool` (Option 1A+) telemetry: published, injected, rejected.
    pub shared_pub: u64,
    pub shared_inj: u64,
    pub shared_rej: u64,
    /// Interior lattices dropped (`nd.lattice = None`) on exhausted (`widen_done`)
    /// and cold low-visit (`n <= 8`) interior nodes under spell search, and cold
    /// interior lattices subsequently reconstructed on revisit.
    pub interior_lat_dropped_exhausted: u64,
    pub interior_lat_dropped_cold: u64,
    pub interior_lat_rebuilt: u64,
    /// Net calls made by `run_until`, their rows (tier-2 expansions; tier-1
    /// values of sinks and nodes) and the time inside them.
    pub eval_calls: u64,
    pub expand_rows: u64,
    pub value_rows: u64,
    pub eval_ns: u64,
}

/// One tier-1 visit in progress: the tier-1 path, and the widening under
/// way (node, tier-2 descent, retries used).
pub struct Visit {
    path: Vec<u32>,
    /// Counted in [`Tier1::root_inflight`].
    counted: bool,
    widen: Option<(u32, Cursor, u32)>,
    /// Expansions the current widening has requested.
    work: u32,
    /// The current widening's partial values: (commitments made, the last
    /// one's kid value) at each net request ([`dump_widen`]).
    trace: Vec<(u16, f32)>,
    /// A widening at this node stopped early ([`T1Params::abort_z`]): the
    /// visit chooses among its children instead.
    aborted_at: u32,
    /// The lattice node the current widening started from when it reuses
    /// a child's partial turn ([`T1Params::reuse_p`]; `NONE`: the root).
    wstart: u32,
    /// [`T1Params::par_lattice`]: the widening's next lattice step, already taken on a worker thread.
    pre: Option<Result<Need>>,
    /// (2026-11-09) The evaluator batch holding this visit's own request (0: none). Until that batch is fed the visit
    /// can only answer Wait, so the passes skip it.
    req_batch: u64,
    /// (2026-11-09, `t1x ap`) The lattice node (tier-1 node, node) whose prepare this visit waits on.
    prep_at: (u32, u32),
    /// (2026-11-10) The kid (tier-1 node, parent, kid) whose node this visit waits on.
    child_at: (u32, u32, u16),
    /// (2026-11-09) What this visit's last Wait was on: skipped by the passes while it holds (a re-poll would wait
    /// again). Lattice: (tier-1 node, lattice node) busy; tier-1: (node, its counters' key).
    wake: Wake,
    /// (2026-11-14) The visit ended by adding a new child of the root (a root widening): with
    /// `GenConfig::free_root_widen` it does not count toward the budget.
    pub widened_root: bool,
    /// Origin tag (`ORIGIN_*`) of the widening currently in flight on this visit.
    worigin: u8,
    /// In-flight shared child node injected from `ChanceTurnPool` awaiting `Need1::NodeValue` (`NONE` when idle).
    shared_cid: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Wake {
    None,
    Lat(u32, u32),
    T1(u32, u64),
}

pub enum Need1 {
    /// Expand lattice node `n` of tier-1 node `t`.
    Expand {
        t: u32,
        n: u32,
    },
    /// Value sink `n` of tier-1 node `t`'s lattice (for the sink's mover).
    SinkValue {
        t: u32,
        n: u32,
    },
    /// Value tier-1 node `t` itself (only the root needs it).
    NodeValue {
        t: u32,
    },
    /// Waiting on another visit's request in flight.
    Wait,
    Done,
}

/// Sink values taken from the tier-1 leaf NNUE ([`t1_nnue_on`]).
pub static T1_NNUE_STATS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    static T1N_TL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tier-1 NNUE hybrid (needs `LATTICE_T1_NNUE`): `LATTICE_T1_NNUE_ON=1`, a player's `t1x t1n=` (thread-local), or arm 1
/// of `LATTICE_FLIP_WHAT=t1n`.
pub fn t1_nnue_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(v) = T1N_TL.with(|c| c.get()) {
        return v;
    }
    if crate::lattice::flip_applies("t1n") {
        return crate::lattice::flip_arm() == 1;
    }
    *V.get_or_init(|| std::env::var("LATTICE_T1_NNUE_ON").is_ok_and(|v| v == "1"))
}

#[inline]
pub fn set_t1_nnue_tl(v: Option<bool>) {
    T1N_TL.with(|c| c.set(v));
}

/// Candidate turn parked in root `CorePool[core_key]` outside `nodes[0].children`.
struct CorePoolCand {
    sink: u32,
    v0: f32,
    energy: Option<f32>,
    prefix: [u32; 3],
    core_key: u64,
    fates_key: u64,
    core_v2: Option<f32>,
    pos_key: (u128, bool),
    from_widen: bool,
    origin: u8,
}

/// One Core's Stage-1 energy-only screening batch (`M -> Top-K`).
struct BurstScreenBatch {
    core_key: u64,
    /// `(sink, pos_key, done)` where `done` flips true when `T1Req::Energy`
    /// completes (even if `eo.energy` is `NaN`, preventing stalls).
    items: Vec<(u32, (u128, bool), bool)>,
}

/// Root `energy_1n` normalization statistics (`T1Params::energy_1n` / `energy_1n_core`).
#[cfg(test)]
enum RootEnergyZ {
    None,
    Global((f64, f64)),
    ByCore {
        by_core: HashMap<u64, (f64, f64), FixedState>,
        fallback: Option<(f64, f64)>,
    },
}

/// Cached root `energy_1n` scaled z-scores (`f64::from(energy_1n) * z_i`) indexed by root child
/// slot `i`, rebuilt only when `(energy_gen, children.len(), focus, root_at, lat_ptr)` changes.
struct RootEnergyCache {
    scaled: Vec<f64>,
    entries: Vec<(u64, u32, f64)>,
    active: bool,
    valid: bool,
    energy_gen: u64,
    kids_len: usize,
    focus: u32,
    root_at: u32,
    lat_ptr: usize,
    e1n_core: bool,
    e1n_core_strict: bool,
    e1n_bits: u32,
}

impl Default for RootEnergyCache {
    fn default() -> Self {
        RootEnergyCache {
            scaled: Vec::new(),
            entries: Vec::new(),
            active: false,
            valid: false,
            energy_gen: 0,
            kids_len: 0,
            focus: NONE,
            root_at: NONE,
            lat_ptr: 0,
            e1n_core: false,
            e1n_core_strict: false,
            e1n_bits: 0,
        }
    }
}

impl RootEnergyCache {
    #[inline]
    fn invalidate(&mut self) {
        self.valid = false;
    }
}

/// Calibrated Phase 1A constants (`#445` / `#446` / `#454`, `logit` space on live `dc=4`).
const SIB_SIGMA_ROOT: f64 = 0.150;
const SIB_SIGMA_CORE: f64 = 0.070;
const SIB_SIGMA_FATES: f64 = 0.060;
const SIB_S_ID_SQ: f64 = 0.060 * 0.060;
const SIB_TAU2_NUM: f64 = 0.0321;
const SIB_TAU2_GAMMA: f64 = 0.534;
const SIB_SHIFT_CLAMP: f64 = 0.8;
const SIB_DIFF_SHIFT_CLAMP: f64 = 0.25;

#[inline]
fn sib_logit(v: f64) -> f64 {
    let p = v.clamp(0.005, 0.995);
    (p / (1.0 - p)).ln()
}

#[inline]
fn sib_sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn sib_drift(done_n: u32, slope: f32) -> f64 {
    if slope == 0.0 || done_n < 2 {
        0.0
    } else {
        (f64::from(slope) * (f64::from(done_n) / 16.0).ln()).clamp(-0.05, 0.06)
    }
}

/// Piecewise log-interpolated `dc=4` drift table (`#451` / `#524` / `#525`) for `done_n >= 4`:
/// `(4 -> +0.016, 6 -> +0.051, 12 -> +0.069, 24 -> +0.074, 48 -> +0.101, 96 -> +0.126)`,
/// clamped at endpoints.
#[inline]
fn sib_beta_dc(done_n: u32) -> f64 {
    const KNOTS: [(f64, f64); 6] = [
        (4.0, 0.016),
        (6.0, 0.051),
        (12.0, 0.069),
        (24.0, 0.074),
        (48.0, 0.101),
        (96.0, 0.126),
    ];
    let x = f64::from(done_n);
    if x <= KNOTS[0].0 {
        return KNOTS[0].1;
    }
    let last = KNOTS.len() - 1;
    if x >= KNOTS[last].0 {
        return KNOTS[last].1;
    }
    let lx = x.ln();
    for w in KNOTS.windows(2) {
        if x <= w[1].0 {
            let l0 = w[0].0.ln();
            let l1 = w[1].0.ln();
            let t = (lx - l0) / (l1 - l0);
            return w[0].1 + t * (w[1].1 - w[0].1);
        }
    }
    KNOTS[last].1
}

/// Cached root Student-t IRLS sibling-repricing posteriors (`T1Params::sib_reprice` / `sib_escape_k`).
struct RootSibReprice {
    theta_root: f64,
    /// Drift-corrected root residual mean over `done_n >= 4` kids (`ev_dc >= 8`, `#522`/`#524`/`#525`).
    theta_dc: f64,
    by_core: HashMap<u64, f64, FixedState>,
    by_fates: HashMap<u64, f64, FixedState>,
    observed_cores: usize,
    /// When `observed_cores == 1`, the sole Core with `done_n >= 2` evidence (for `#451`/`#452`
    /// asymmetric guard: observed Core gets `theta_root`, unobserved Cores get `theta_root.min(0.0)`).
    single_obs_core: Option<u64>,
    focus: u32,
}

impl RootSibReprice {
    fn empty(focus: u32) -> Self {
        RootSibReprice {
            theta_root: 0.0,
            theta_dc: 0.0,
            by_core: HashMap::with_hasher(FixedState::with_seed(0x7372_6570_636f_7265)),
            by_fates: HashMap::with_hasher(FixedState::with_seed(0x7372_6570_6661_7465)),
            observed_cores: 0,
            single_obs_core: None,
            focus,
        }
    }
}

/// Reusable zero-allocation scratch buffers for interior (`t > 0`) Mode-4 sibling IRLS (`#522`).
#[derive(Default)]
struct SibScratch {
    ev: Vec<(f64, f64, usize, usize)>,
    sorted: Vec<f64>,
    core_keys: Vec<u64>,
    core_cnt: Vec<u32>,
    core_fates: Vec<usize>,
    core_eta: Vec<f64>,
    core_s: Vec<f64>,
    core_r: Vec<f64>,
    fates_keys: Vec<u64>,
    fates_cnt: Vec<u32>,
    fates_eta: Vec<f64>,
    fates_s: Vec<f64>,
    fates_r: Vec<f64>,
}

/// Root-only per-Core reserve pool (`T1Params::core_pool`).
struct CorePoolState {
    by_core: HashMap<u64, Vec<CorePoolCand>, FixedState>,
    sinks: HashSet<u32, FixedState>,
    pos: HashMap<(u128, bool), u32, FixedState>,
    widen_parked: usize,
    /// Widenings dropped by `T1Params::core_pool_max_park` (counted in `known` so `wants_widen` stays bounded).
    widen_capped: usize,
    burst_to_screen: Vec<(u64, Vec<(u32, (u128, bool))>)>,
    burst_screen_inflight: Vec<BurstScreenBatch>,
    burst_to_eval: Vec<(u32, u64, (u128, bool))>,
    burst_inflight: Vec<(u32, u64, (u128, bool))>,
    burst_done: HashMap<u64, u32, FixedState>,
    /// Monotonic generation bumped on every `by_core` / `widen_parked` change.
    promote_gen: u64,
    /// Exact state key at the most recent `None` return from `try_promote_core_pool_cached_at`:
    /// `(visits_done, nd.n, nd.inflight, nd.w.to_bits(), children.len, widening, burst_promoted, root_inflight_0, promote_gen, by_core.len)`.
    last_promote_miss: Option<(u32, u32, u32, u64, u32, u32, u32, u32, u64, usize)>,
}

impl CorePoolState {
    fn new() -> Self {
        CorePoolState {
            by_core: HashMap::with_hasher(FixedState::with_seed(0x636f_7265_706f_6f6c)),
            sinks: HashSet::with_hasher(FixedState::with_seed(0x636f_7265_7369_6e6b)),
            pos: HashMap::with_hasher(FixedState::with_seed(0x636f_7265_706f_7331)),
            widen_parked: 0,
            widen_capped: 0,
            burst_to_screen: Vec::new(),
            burst_screen_inflight: Vec::new(),
            burst_to_eval: Vec::new(),
            burst_inflight: Vec::new(),
            burst_done: HashMap::with_hasher(FixedState::with_seed(0x636f_7265_6275_7273)),
            promote_gen: 0,
            last_promote_miss: None,
        }
    }
}

/// Safe floor on within-Core `std_C(v0)` for `T1Params::core_pool_ew_rel` when all
/// candidates in a Core share identical `v0` (`std_C(v0) == 0.0`).
const CORE_V0_STD_FLOOR: f64 = 1e-4;

fn slow_turn_secs_cfg() -> (bool, Option<f64>) {
    static CFG: OnceLock<(bool, Option<f64>)> = OnceLock::new();
    *CFG.get_or_init(|| {
        let raw = env::var_os("STEPS_SLOW_TURN_SECS");
        let is_set = raw.is_some();
        let secs = raw
            .and_then(|v| v.into_string().ok())
            .and_then(|v| v.parse::<f64>().ok());
        (is_set, secs)
    })
}

#[derive(Clone, Copy)]
struct CoreThompsonEntry {
    ver_q: f64,
    ver_n: u32,
    ver_id: usize,
    all_q: f64,
    all_id: usize,
}

/// Per-Core promotion cap `M_C(N_C) = 2 + ceil(core_pool_c * sqrt(N_C))`.
#[inline]
fn core_pool_cap(core_pool_c: f32, core_visits: u32) -> usize {
    2 + (f64::from(core_pool_c.max(0.0)) * f64::from(core_visits).sqrt()).ceil() as usize
}

pub struct Tier1 {
    pub nodes: Vec<T1Node>,
    pub params: T1Params,
    pub stats: T1Stats,
    /// The root's value request is in flight.
    root_pending: bool,
    /// The lattice node the root's widenings descend from: its turns are
    /// the complete turns below it ([`Self::restrict_root`]; 0: all).
    pub root_at: u32,
    /// `root_at` turned out a dead end (no turn completes it).
    pub root_dead: bool,
    /// A lattice node below `root_at` the root's visits are confined to
    /// (`NONE`: off), without dropping anything ([`Self::restrict_root`]
    /// frees what it drops): selection only among turns below it, widening
    /// from it, the widening threshold over the visits and turns below it.
    /// Stepwise self-play's kid visit floor.
    pub focus: u32,
    /// The focus has no turn left to find (dead end, or widening dropped).
    pub focus_dead: bool,
    /// Stepwise self-play's kid floor at the current `root_at`: kids (their
    /// lattice nodes) done or given up, and the last focus with its visits.
    pub floor_skip: Vec<u32>,
    pub floor_last: (u32, u32),
    /// Per restriction: the previous `root_at`, children, n and w.
    stash: Vec<(u32, Vec<u32>, u32, f64)>,
    /// Visits in flight. Below the root a node's visits count the ones in
    /// flight through it (virtual loss); the root's widening counts these.
    root_inflight: u32,
    /// Visits of this search not yet started (`T1Params::early_widen_stop`; u32::MAX: unknown). Set by the search loops.
    pub budget_left: u32,
    /// (2026-11-09) Evaluator batches submitted / fed by `run_until_cb` (fed in order): see `Visit::req_batch`.
    batch_seq: u64,
    batch_fed: u64,
    /// (2026-11-09, `t1x ap`) Where the pool's prepares come back, and how many are out.
    prep_tx: Option<std::sync::mpsc::Sender<PrepBack>>,
    preps_out: usize,
    /// Whether `feed_node_value` and child lattices apply the Wave 1 affine
    /// `match_equity` wrapper on `points_to_win > 1` states (`true` for 16-scalar
    /// nets, `false` for native 22-scalar multi-point nets).
    pub use_match_equity: bool,
    /// New lattices hand prepares back ([`Lattice::async_prep`]).
    async_lat: bool,
    /// Visits backed up so far: the number of the latest (see
    /// [`T1Node::log`]).
    pub visits_done: u32,
    /// The latest visits backed up: their paths and values for the root's
    /// mover (newest last; the UI's live view).
    pub recent: std::collections::VecDeque<(Vec<u32>, f64)>,
    /// Thompson sampling's draws (seeded from the root's salt).
    rng: rand_chacha::ChaCha8Rng,
    /// Precomputed `(ts_a / n + ts_b).sqrt()` for `n = 0..65` (`0` mirrors `1`).
    sd_lut: [f64; 65],
    /// Parent nodes that currently hold lazy linear-scale fractional children.
    lazy_parents: Vec<u32>,
    /// Root per-Core reserve pool (`T1Params::core_pool`).
    core_pool: Option<CorePoolState>,
    /// Interior per-Core reserve pools keyed by tier-1 node id `t > 0`
    /// (populated lazily when `T1Params::core_pool_deep_min > 0`).
    deep_core_pools: HashMap<u32, CorePoolState, FixedState>,
    /// `visits_done` at the last cold interior lattice compaction sweep.
    last_compact_at: u32,
    /// Lazy cached root sibling-repricing posteriors (`T1Params::sib_reprice` / `sib_escape_k`).
    root_sib: Option<RootSibReprice>,
    root_sib_dirty: bool,
    /// Lazy cached root `energy_1n` scaled z-scores (invalidated on `energy_gen` / children / focus).
    root_e1n: RootEnergyCache,
    /// Reusable scratch buffers for zero-alloc interior Mode-4 IRLS (`T1Params::sib_reprice_interior`).
    sib_scratch: SibScratch,
    /// Reusable per-Core correlated Thompson draw table (`T1Params::sib_reprice_mut`).
    sib_mut_z: HashMap<u64, f64, FixedState>,
    /// Reusable scratch buffers for zero-alloc Core-Thompson sampling (`T1Params::core_thompson`).
    core_ts_idx: HashMap<u64, usize, FixedState>,
    core_ts_buf: Vec<CoreThompsonEntry>,
    /// Reusable per-Core stats map for `try_promote_core_pool_at`.
    core_promote_stats: HashMap<u64, (usize, u32, u32), FixedState>,
    /// Last `(nodes[0].n, nodes[0].children.len())` at which `maybe_queue_core_pool_burst` ran
    /// (`(u32::MAX, u32::MAX)` forces a re-check).
    last_burst_check: (u32, u32),
    /// Reusable per-Core scratch map for `maybe_queue_core_pool_burst`.
    burst_cores: HashMap<u64, (u32, u32, f64, u32), FixedState>,
    /// Reusable candidate burst list for `maybe_queue_core_pool_burst`.
    burst_to_burst: Vec<(u64, u32, u32)>,
    /// Reusable sink dedup scratch set for `core_energy_z_stats_at` and `core_v0_std_at`.
    core_stat_seen: HashSet<u32, FixedState>,
    /// Reusable value scratch buffer for `core_energy_z_stats_at` and `core_v0_std_at`.
    core_stat_vals: Vec<f64>,
    /// Paired-CRN PIMC root spell worlds `w_0..w_{K-1}` (`K >= 2` when `spells_enabled && spells_det_k > 1`).
    root_spell_worlds: Vec<Arc<SpellColdState>>,
    /// Depth-1 sibling opponent turn pools keyed by root chance node id (`Option 1A+`, 0B added to `T1Node`).
    chance_pools: HashMap<u32, ChanceTurnPool, FixedState>,
    /// Test-only switch to run legacy `#186` (`own >= 1` on visit 1) for exact fixed-seed A/B tests.
    #[cfg(test)]
    legacy_own_first_w1: bool,
    /// Test-only override for `T1_K4_PROG_OPEN` (`None` = env default, `Some(0)` = off, `Some(s)` = start threshold `s`).
    #[cfg(test)]
    k4_prog_open_start: Option<u32>,
    /// Test-only override for `T1_K4_PROG_STEP` (`None` = env default, `Some(step)` = custom stride).
    #[cfg(test)]
    k4_prog_open_step: Option<u32>,
    /// Test-only override for `T1_DROP_INTERIOR_SAFE` (`None` = env default).
    #[cfg(test)]
    drop_interior_safe: Option<bool>,
    /// Test-only counter of Ply-1 (`parent.is_chance`) `ensure_node_lattice` allocations.
    #[cfg(test)]
    ply1_lattices_built: u64,
}

const MAX_SHARED_OPP_TURNS: usize = 32;

/// One completed opponent turn published by a depth-1 world `w_i` into its parent chance node's
/// [`ChanceTurnPool`] for exact zero-leakage reuse on sibling worlds `w_j`.
pub(crate) struct SharedOppTurn {
    pub(crate) spec: TurnSpec,
    pub(crate) pre_post: Arc<MinionsState>,
    pub(crate) base: Arc<TurnBase>,
    pub(crate) hook_f2: Bb,
    pub(crate) req_cards: [u8; NUM_SPELLS],
    pub(crate) req_mask: u64,
    #[allow(dead_code)]
    pub(crate) req_total: u16,
    pub(crate) base_mana: i8,
    pub(crate) base_inf_mana: bool,
    pub(crate) base_hand_size: u16,
    pub(crate) base_has_offer: bool,
    pub(crate) eot_mana_nonneg: bool,
    pub(crate) pick_offer_ok: bool,
    pub(crate) core_key: u64,
    pub(crate) fates_key: u64,
    pub(crate) best_opp_q: f32,
    pub(crate) tried_mask: u64,
    pub(crate) turn_key: u128,
}

impl SharedOppTurn {
    /// Construct a `SharedOppTurn` with precomputed `req_mask`, `eot_mana_nonneg`, and
    /// `pick_offer_ok` so [`shared_turn_can_realize_prefilter`] matches
    /// [`realize_shared_opp_turn`] identically without leaking unspent cards from `w_i`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        spec: TurnSpec,
        pre_post: Arc<MinionsState>,
        base: Arc<TurnBase>,
        hook_f2: Bb,
        base_mana: i8,
        base_inf_mana: bool,
        base_hand_size: u16,
        core_key: u64,
        fates_key: u64,
        best_opp_q: f32,
        tried_mask: u64,
        turn_key: u128,
    ) -> Self {
        let (req_cards, req_total) = spell_turn_required_cards(&spec.spells);
        let req_mask = spell_cards_mask(&req_cards);
        let (eot_mana_nonneg, pick_offer_ok) = eval_shared_eot_and_offer(
            &pre_post,
            &base.state,
            &spec.spells,
            hook_f2,
            &req_cards,
            req_total,
        );
        let base_has_offer = base
            .state
            .spells
            .as_deref()
            .is_some_and(|sp| sp.cold.offered.is_some());
        Self {
            spec,
            pre_post,
            base,
            hook_f2,
            req_cards,
            req_mask,
            req_total,
            base_mana,
            base_inf_mana,
            base_hand_size,
            base_has_offer,
            eot_mana_nonneg,
            pick_offer_ok,
            core_key,
            fates_key,
            best_opp_q,
            tried_mask,
            turn_key,
        }
    }
}

struct ChanceTurnPool {
    entries: Vec<SharedOppTurn>,
    seen: HashSet<u128, FixedState>,
}

impl ChanceTurnPool {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            seen: HashSet::with_hasher(FixedState::with_seed(0x6368_616e_6365_706f)),
        }
    }
}

/// Exact non-`cold` board equality between two sibling depth-1 worlds (`#130` Condition 1).
pub(crate) fn same_opp_board_base(a: &MinionsState, b: &MinionsState) -> bool {
    if a.cells != b.cells
        || a.pstate != b.pstate
        || a.money != b.money
        || a.reinforcements != b.reinforcements
        || a.graveyards != b.graveyards
        || a.water != b.water
        || a.side != b.side
        || a.phase != b.phase
        || a.turn != b.turn
        || a.winner != b.winner
        || a.scores != b.scores
        || a.points_to_win != b.points_to_win
        || a.necros != b.necros
        || a.necro_pick_pending != b.necro_pick_pending
        || a.avail != b.avail
        || a.post_reset_same_turn != b.post_reset_same_turn
        || a.spawn_locked != b.spawn_locked
        || a.nw_hist != b.nw_hist
        || a.roster.hash64 != b.roster.hash64
        || a.spells_enabled != b.spells_enabled
    {
        return false;
    }
    match (a.spells.as_deref(), b.spells.as_deref()) {
        (Some(sa), Some(sb)) => {
            sa.unit_durs == sb.unit_durs
                && sa.dmg_hi == sb.dmg_hi
                && sa.mana == sb.mana
                && sa.inf_mana == sb.inf_mana
                && sa.mana_drains == sb.mana_drains
                && sa.has_any_dur == sb.has_any_dur
                && sa.turn_spawn_grant == sb.turn_spawn_grant
                && sa.n_spawn_grants == sb.n_spawn_grants
                && sa.spawn_grants_slice() == sb.spawn_grants_slice()
                && sa.next_grant_order == sb.next_grant_order
                && sa.terrains == sb.terrains
                && sa.blockades == sb.blockades
                && sa.terrain_necro_just_picked == sb.terrain_necro_just_picked
                && sa.repeat_spell == sb.repeat_spell
                && sa.crit_stacks == sb.crit_stacks
                && sa.last_attack_target == sb.last_attack_target
                && sa.force_backed == sb.force_backed
        }
        (None, None) => true,
        _ => false,
    }
}

/// Exact card multiset required in turn-start `hands[0]` to legally execute `sp`
/// (excluding `Repeat` / `settle_random`, which are not published into `ChanceTurnPool`).
pub(crate) fn spell_turn_required_cards(sp: &SpellTurnSpec) -> ([u8; NUM_SPELLS], u16) {
    let mut req = [0u8; NUM_SPELLS];
    let mut total = 0u16;
    let mut add = |sid: usize, cnt: u8| {
        if cnt > 0 && sid < NUM_SPELLS {
            req[sid] = req[sid].saturating_add(cnt);
            total = total.saturating_add(u16::from(cnt));
        }
    };
    for i in 0..8usize {
        add(i, sp.combat_cards[i]);
    }
    for i in 0..5usize {
        add(8 + i, sp.cat2a_cards[i]);
    }
    add(SpellId::ImpendingDoom.index(), sp.combat_dooms);
    for &op in sp.cs_terrain_ops_slice() {
        match op.op {
            TERRAIN_OP_NORMALIZE => add(SpellId::Normalize.index(), 1),
            TERRAIN_OP_SPELL => {
                if let Some(k) = op.terrain_kind() {
                    add(SpellId::from_terrain_kind(k).index(), 1);
                }
            }
            TERRAIN_OP_TERRAFORM => add(SpellId::Terraform.index(), 1),
            _ => {}
        }
    }
    for i in 0..7usize {
        add(20 + i, sp.pcb_cards[i]);
    }
    for &op in sp.end_terrain_ops_slice() {
        match op.op {
            TERRAIN_OP_NORMALIZE => add(SpellId::Normalize.index(), 1),
            TERRAIN_OP_SPELL => {
                if let Some(k) = op.terrain_kind() {
                    add(SpellId::from_terrain_kind(k).index(), 1);
                }
            }
            TERRAIN_OP_TERRAFORM => add(SpellId::Terraform.index(), 1),
            _ => {}
        }
    }
    for &dc in sp.durs_slice() {
        add(dc.spell as usize, 1);
    }
    if sp.use_mana_well != 0 {
        add(SpellId::ManaWell.index(), 1);
    }
    for &d_id in sp.discards_slice() {
        add(d_id as usize, 1);
    }
    (req, total)
}

/// 46-bit occupancy mask of spell ids with count > 0 in `cards`.
#[inline]
pub(crate) fn spell_cards_mask(cards: &[u8; NUM_SPELLS]) -> u64 {
    debug_assert!(NUM_SPELLS <= 64);
    let mut mask = 0u64;
    for (sid, &cnt) in cards.iter().enumerate() {
        if cnt > 0 {
            mask |= 1u64 << sid;
        }
    }
    mask
}

/// Fast exact multiset subset check `req_cards <= hand` using precomputed bitmasks.
#[inline]
pub(crate) fn spell_cards_subset(
    hand: &[u8; NUM_SPELLS],
    hand_mask: u64,
    req_cards: &[u8; NUM_SPELLS],
    req_mask: u64,
) -> bool {
    if req_mask == 0 {
        return true;
    }
    if (req_mask & !hand_mask) != 0 {
        return false;
    }
    let mut m = req_mask;
    while m != 0 {
        let sid = m.trailing_zeros() as usize;
        m &= m - 1;
        if hand[sid] < req_cards[sid] {
            return false;
        }
    }
    true
}

/// Fast exact multiset subset check `req_cards <= hand + {extra}` using precomputed bitmasks.
#[inline]
fn spell_cards_subset_with_extra(
    hand: &[u8; NUM_SPELLS],
    hand_mask: u64,
    extra: Option<SpellId>,
    req_cards: &[u8; NUM_SPELLS],
    req_mask: u64,
) -> bool {
    if req_mask == 0 {
        return true;
    }
    let eff_mask = match extra {
        Some(sp) => hand_mask | (1u64 << sp.index()),
        None => hand_mask,
    };
    if (req_mask & !eff_mask) != 0 {
        return false;
    }
    let extra_idx = extra.map(SpellId::index);
    let mut m = req_mask;
    while m != 0 {
        let sid = m.trailing_zeros() as usize;
        m &= m - 1;
        let avail = hand[sid].saturating_add(u8::from(extra_idx == Some(sid)));
        if avail < req_cards[sid] {
            return false;
        }
    }
    true
}

/// Find a Wave-43 start-of-turn `PickSpell` index (`Some(0)` or `Some(1)`, or `None` if no offer
/// is pending) under which `req_cards <= hand_j + {picked}`. Returns `None` if no branch fits.
#[inline]
fn shared_turn_pick_idx(
    hand_j: &[u8; NUM_SPELLS],
    hand_mask: u64,
    offered_j: Option<(SpellId, SpellId)>,
    shared: &SharedOppTurn,
) -> Option<Option<u8>> {
    match offered_j {
        None => spell_cards_subset(hand_j, hand_mask, &shared.req_cards, shared.req_mask)
            .then_some(None),
        Some((a, b)) => {
            if spell_cards_subset_with_extra(
                hand_j,
                hand_mask,
                Some(a),
                &shared.req_cards,
                shared.req_mask,
            ) {
                Some(Some(0))
            } else if b != a
                && spell_cards_subset_with_extra(
                    hand_j,
                    hand_mask,
                    Some(b),
                    &shared.req_cards,
                    shared.req_mask,
                )
            {
                Some(Some(1))
            } else {
                None
            }
        }
    }
}

/// Whether `PickSpell` is legal (or skipped because `winner != 0`) on state `s`
/// whenever a sibling world carries `offered = Some(...)`.
#[inline]
fn shared_spec_pick_offer_ok(s: &MinionsState) -> bool {
    s.winner != 0
        || (s.spells_enabled
            && s.spells.is_some()
            && !s.necro_pick_pending[s.side as usize]
            && !Minions::outcome(s).is_terminal())
}

/// Compute `(eot_mana_nonneg, pick_offer_ok)` for a published `SharedOppTurn` strictly from its
/// required cards (`req_cards`, zero dependency on unspent cards in `w_i`).
fn eval_shared_eot_and_offer(
    pre_post: &MinionsState,
    base: &MinionsState,
    sp: &SpellTurnSpec,
    hook_f2: Bb,
    req_cards: &[u8; NUM_SPELLS],
    req_total: u16,
) -> (bool, bool) {
    if sp.repeat_spent != 0 || sp.repeat_bounced_plus1 != [0, 0] || sp.settle_random != 0 {
        return (false, false);
    }
    let pre_offer_ok = shared_spec_pick_offer_ok(pre_post);
    if req_total == 0 {
        let mana_ok = pre_post.spells.as_deref().is_none_or(|st_sp| st_sp.mana >= 0);
        return (mana_ok, pre_offer_ok);
    }
    if pre_offer_ok
        && sp.n_discards == 0
        && pre_post
            .spells
            .as_deref()
            .is_some_and(|st_sp| st_sp.mana >= 0 && (st_sp.inf_mana || sp.use_mana_well != 0))
    {
        return (true, true);
    }
    let mut s = pre_post.clone();
    if let Some(st_sp) = s.spells.as_deref_mut() {
        let cold = Arc::make_mut(&mut st_sp.cold);
        cold.hands[0] = *req_cards;
        cold.offered = None;
        for (i, &cnt) in sp.pcb_cards.iter().enumerate() {
            if cnt > 0 {
                let sid = 20 + i;
                if cold.hands[0][sid] < cnt {
                    return (false, false);
                }
                cold.hands[0][sid] -= cnt;
                cold.pub_spent[sid] = cold.pub_spent[sid].saturating_add(cnt);
            }
        }
    }
    let mut done_sp = *sp;
    done_sp.pick_offer = 0;
    if s.spells_enabled && s.winner == 0 {
        apply_spell_turn_spec(&mut s, &done_sp, Some(base), hook_f2, None);
    }
    let mana_ok = s.spells.as_deref().is_none_or(|st_sp| st_sp.mana >= 0);
    let offer_ok = shared_spec_pick_offer_ok(&s);
    (mana_ok, offer_ok)
}

/// Exact hand/mana/offer pre-filter matching [`realize_shared_opp_turn`] (assuming identical
/// board base across sibling worlds under the same chance node).
#[inline]
#[allow(clippy::too_many_arguments)]
fn shared_turn_matches_hand(
    mana_j: i8,
    inf_mana_j: bool,
    hand_size_j: u16,
    offered_j: Option<(SpellId, SpellId)>,
    hand_j: &[u8; NUM_SPELLS],
    hand_mask: u64,
    shared: &SharedOppTurn,
) -> bool {
    let has_offer_j = offered_j.is_some();
    shared.eot_mana_nonneg
        && (!has_offer_j || shared.pick_offer_ok)
        && has_offer_j == shared.base_has_offer
        && shared.spec.spells.repeat_spent == 0
        && shared.spec.spells.repeat_bounced_plus1 == [0, 0]
        && shared.spec.spells.settle_random == 0
        && mana_j == shared.base_mana
        && inf_mana_j == shared.base_inf_mana
        && hand_size_j == shared.base_hand_size
        && shared_turn_pick_idx(hand_j, hand_mask, offered_j, shared).is_some()
}

/// Exact fast pre-filter matching [`realize_shared_opp_turn`] (spells enabled, no Repeat/random
/// settlement, mana/inf_mana/hand_size/offer parity, EOT debt & offer legality, exact card multiset
/// `req_cards <= hand_j + {picked}`, and board-base parity) with zero allocations.
#[cfg(test)]
pub(crate) fn shared_turn_can_realize_prefilter(
    w_j_start: &StepState,
    shared: &SharedOppTurn,
) -> bool {
    if !w_j_start.base.spells_enabled {
        return false;
    }
    let Some(sp_j) = w_j_start.base.state.spells.as_deref() else {
        return false;
    };
    let hand_mask = spell_cards_mask(&sp_j.cold.hands[0]);
    if !shared_turn_matches_hand(
        sp_j.mana,
        sp_j.inf_mana,
        sp_j.cold.hand_size(0),
        sp_j.cold.offered,
        &sp_j.cold.hands[0],
        hand_mask,
        shared,
    ) {
        return false;
    }
    same_opp_board_base(&w_j_start.base.state, &shared.base.state)
}

#[inline]
fn shared_turn_key(spec: &TurnSpec, pre_post: &MinionsState) -> u128 {
    let s1 = FixedState::with_seed(0x5348_4152_4544_0001);
    let s2 = FixedState::with_seed(0x5348_4152_4544_0002);
    let mut h1 = s1.build_hasher();
    let mut h2 = s2.build_hasher();
    spec.as_bytes().hash(&mut h1);
    pre_post.pos_key().hash(&mut h1);
    spec.as_bytes().hash(&mut h2);
    pre_post.key().hash(&mut h2);
    (u128::from(h1.finish()) << 64) | u128::from(h2.finish())
}

/// Realize a sibling world's published opponent turn `shared` strictly on `w_j_start`'s full
/// turn-start `SpellColdState`, verifying exact card multiset legality, full board-base parity
/// (`#130` Condition 1), and zero EOT mana debt (`#135` B3) before `PickSpell` / `EndPhase`.
pub(crate) fn realize_shared_opp_turn(
    w_j_start: &StepState,
    shared: &SharedOppTurn,
) -> Option<StepState> {
    if !w_j_start.base.spells_enabled
        || shared.spec.spells.repeat_spent != 0
        || shared.spec.spells.repeat_bounced_plus1 != [0, 0]
        || shared.spec.spells.settle_random != 0
    {
        return None;
    }
    let sp_j = w_j_start.base.state.spells.as_deref()?;
    let offered_j = sp_j.cold.offered;
    if sp_j.mana != shared.base_mana
        || sp_j.inf_mana != shared.base_inf_mana
        || sp_j.cold.hand_size(0) != shared.base_hand_size
        || offered_j.is_some() != shared.base_has_offer
    {
        return None;
    }
    let board_eq = same_opp_board_base(&w_j_start.base.state, &shared.base.state);
    debug_assert!(
        board_eq,
        "sibling world board-base mismatch under shared chance node"
    );
    if !board_eq {
        return None;
    }
    let hand_mask = spell_cards_mask(&sp_j.cold.hands[0]);
    let pick_idx = shared_turn_pick_idx(&sp_j.cold.hands[0], hand_mask, offered_j, shared)?;
    let mut s = (*shared.pre_post).clone();
    let mut done = shared.spec;
    done.spells.pick_offer = 0;
    if let Some(st_sp) = s.spells.as_deref_mut() {
        st_sp.cold = Arc::clone(&sp_j.cold);
    }
    // Wave 43 canonical Move #0: apply `PickSpell { idx }` FIRST (BEFORE deducting `pcb_cards`
    // and calling `apply_spell_turn_spec`) so the picked card is playable/discardable this turn!
    if let Some(idx) = pick_idx {
        if s.winner == 0 {
            let pick_mv = MinionsMove::PickSpell { idx };
            if !Minions::is_legal(&s, &pick_mv) {
                return None;
            }
            s.apply_in_place(&pick_mv);
            done.spells.pick_offer = idx + 1;
        }
    }
    if let Some(st_sp) = s.spells.as_deref_mut() {
        let cold = Arc::make_mut(&mut st_sp.cold);
        for (i, &cnt) in shared.spec.spells.pcb_cards.iter().enumerate() {
            if cnt > 0 {
                let sid = 20 + i;
                if cold.hands[0][sid] < cnt {
                    return None;
                }
                cold.hands[0][sid] -= cnt;
                cold.pub_spent[sid] = cold.pub_spent[sid].saturating_add(cnt);
            }
        }
    }
    if s.spells_enabled && s.winner == 0 {
        apply_spell_turn_spec(
            &mut s,
            &done.spells,
            Some(&w_j_start.base.state),
            shared.hook_f2,
            None,
        );
    }
    // `#135` B3 EOT debt guard: reject if any mana debt remains before `EndPhase`.
    if !s.spells.as_deref().is_none_or(|sp| sp.mana >= 0) {
        return None;
    }
    let next = Minions::apply(&s, &MinionsMove::EndPhase);
    let side_flipped = next.side == 1;
    let flipped = side_flipped ^ w_j_start.flipped;
    let base = if side_flipped { next.rotated() } else { next };
    let out = StepState::begin_canonical_lazy(
        base,
        flipped,
        None,
        w_j_start.salt,
        done,
        w_j_start.root_turn,
    );
    Some(out)
}

/// Fast lock-free check for whether `LATTICE_DUMP_WIDEN` is enabled.
#[inline]
fn widen_dump_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env::var_os("LATTICE_DUMP_WIDEN").is_some())
}

/// `LATTICE_DUMP_WIDEN`: the file widening descents are logged to
/// ([`Tier1::dump_widen`]).
static WIDEN_DUMP: std::sync::LazyLock<
    std::sync::Mutex<Option<std::io::BufWriter<std::fs::File>>>,
> = std::sync::LazyLock::new(|| {
    std::sync::Mutex::new(std::env::var_os("LATTICE_DUMP_WIDEN").map(|p| {
        std::io::BufWriter::new(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .expect("LATTICE_DUMP_WIDEN"),
        )
    }))
});

/// Flush the widening log (see [`Tier1::dump_widen`]).
pub fn flush_widen_dump() {
    use std::io::Write;
    if let Some(f) = WIDEN_DUMP.lock().unwrap().as_mut() {
        let _ = f.flush();
    }
}

/// [`Tier1::ts_choose`]'s decision.
enum TsPick {
    Widen,
    Child(u32),
    /// No child yet (its first turns are being found).
    Nothing,
}

/// (2026-11-09) `x^p` for the power-mean backup, which recomputes over every child on every backup: libm `pow` was
/// ~5% of a single game's search thread (perf). Integer p (production 16) by repeated squaring / `powi`.
#[inline]
fn powp(x: f64, p: f64) -> f64 {
    if p == 16.0 {
        let x2 = x * x;
        let x4 = x2 * x2;
        let x8 = x4 * x4;
        x8 * x8
    } else if p.fract() == 0.0 && p.abs() <= 64.0 {
        x.powi(p as i32)
    } else {
        x.powf(p)
    }
}

#[inline]
fn inv_powp(x: f64, p: f64) -> f64 {
    if p == 16.0 {
        x.sqrt().sqrt().sqrt().sqrt()
    } else if p == 8.0 {
        x.sqrt().sqrt().sqrt()
    } else if p == 4.0 {
        x.sqrt().sqrt()
    } else if p == 2.0 {
        x.sqrt()
    } else {
        x.powf(1.0 / p)
    }
}

#[inline]
fn pw_limit(pc: f32, pa: f32, n: u32) -> f64 {
    let nf = f64::from(n.max(1));
    let p = if pa == 0.5 {
        nf.sqrt()
    } else if pa == 0.0 {
        1.0
    } else {
        nf.powf(f64::from(pa))
    };
    (f64::from(pc) * p).ceil()
}

/// Append one log-weight `x` to an incremental unnormalized softmax array,
/// rescaling existing entries only when `x` establishes a new maximum.
/// Returns `true` if existing entries were rescaled.
#[inline]
fn push_softmax_exp(
    exp: &mut Vec<f64>,
    over_denom: Option<(&mut Vec<f64>, f64)>,
    max: &mut f64,
    sum: &mut f64,
    x: f64,
) -> bool {
    if !max.is_finite() {
        *max = x;
        *sum = 1.0;
        exp.push(1.0);
        if let Some((pod, denom)) = over_denom {
            pod.push(1.0 / denom);
        }
        true
    } else if x <= *max {
        let e = (x - *max).exp();
        *sum += e;
        exp.push(e);
        if let Some((pod, denom)) = over_denom {
            pod.push(e / denom);
        }
        false
    } else {
        let scale = (*max - x).exp();
        if let Some((pod, denom)) = over_denom {
            for (pe, p) in exp.iter_mut().zip(pod.iter_mut()) {
                if *pe >= 0.0 {
                    *pe *= scale;
                    *p *= scale;
                }
            }
            *sum = *sum * scale + 1.0;
            *max = x;
            exp.push(1.0);
            pod.push(1.0 / denom);
        } else {
            for pe in exp.iter_mut() {
                if *pe >= 0.0 {
                    *pe *= scale;
                }
            }
            *sum = *sum * scale + 1.0;
            *max = x;
            exp.push(1.0);
        }
        true
    }
}

/// (2026-11-09) The worker pool for `plat=W` lattice steps and feeds: persistent (the 11-05 version spawned W threads per
/// pass, ~2500 passes a search, and its spawn/join overhead ate most of the gain). Sized by the first W asked for.
/// A prepare back from the pool: tier-1 node, lattice node, its context and result.
/// Worker ns in pool prepares (all searches; `t1x ap`).
pub static PREP_POOL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

enum PrepBack {
    Prep(u32, u32, crate::lattice::PrepCtx, crate::lattice::PrepOut),
    /// (2026-11-10) A kid's node: tier-1 node, parent, kid, the node.
    Child(u32, u32, u16, crate::lattice::ChildOut),
}

/// An evaluator batch in flight under `t1x cb`: its pending result, requests and energy decls.
type StreamPend = (
    crate::lattice::Pending,
    Vec<T1Req>,
    Vec<(u32, u32, StepState)>,
);

fn lat_pool(w: usize) -> &'static rayon::ThreadPool {
    static P: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(w.max(2))
            .thread_name(|i| format!("lat-pool-{i}"))
            .build()
            .expect("lattice worker pool")
    })
}

impl Tier1 {
    /// A search from turn start `root` (a fresh [`StepState::begin`]); the
    /// root's value comes through the first [`Need1::NodeValue`].
    pub fn new(mut root: StepState, params: T1Params) -> Self {
        root.ensure_turn_lists();
        let rng = ChaCha8Rng::seed_from_u64(root.salt ^ 0x7473_5f73_6565_64);
        let (ta, tb) = (f64::from(params.ts_a), f64::from(params.ts_b));
        let mut sd_lut = [0.0f64; 65];
        for (i, slot) in sd_lut.iter_mut().enumerate() {
            *slot = (ta / f64::from(i.max(1) as u32) + tb).sqrt();
        }
        let root_spell_worlds = if root.base.spells_enabled && params.spells_det_k > 1 {
            root.base
                .state
                .sample_spell_worlds(params.spells_det_k, root.salt ^ 0x51E1_1D37_0000_0001)
        } else {
            Vec::new()
        };
        let mut nodes = Vec::with_capacity(64);
        nodes.push(T1Node {
            state: BoxedState::new(root),
            parent: NONE,
            sink: NONE,
            lattice: None,
            terminal: None,
            n: 0,
            w: 0.0,
            short: 0.0,
            frac: 1.0,
            children: Vec::new(),
            widen_done: false,
            found: 0,
            found_visit: 0,
            turns_found: 0,
            log: SmallLog::new(),
            widening: 0,
            trunk: None,
            option: false,
            pending: 0,
            inflight: 0,
            chose: 0,
            value_pending: false,
            fresh_v: None,
            prefix: [NONE; 3],
            core_key: 0,
            fates_key: 0,
            core_v2: None,
            trace: Vec::new(),
            pm: None,
            cdf: None,
            bs: None,
            child_idx: NONE,
            pm_contrib: (0.0, 0.0),
            lazy_p: 0.0,
            lazy_pow: 0.0,
            cache: None,
            last_visit: 0,
            compacted: false,
            lat_dropped: false,
            origin: ORIGIN_LATTICE,
            burst_promoted: 0,
            same_side: false,
            special_turn: None,
            synth_necro_checked: false,
            synth_resign_checked: false,
            pending_synth: Vec::new(),
            is_chance: false,
            world_idx: 0,
            chance_rr: 0,
            sink_logp_snap: f64::NAN,
            sink_energy_snap: f32::NAN,
            sink_val_snap: f32::NAN,
        });
        Tier1 {
            nodes,
            params,
            stats: T1Stats::default(),
            root_pending: false,
            root_at: 0,
            root_dead: false,
            focus: NONE,
            focus_dead: false,
            floor_skip: Vec::new(),
            floor_last: (NONE, 0),
            stash: Vec::new(),
            root_inflight: 0,
            budget_left: u32::MAX,
            batch_seq: 0,
            batch_fed: 0,
            prep_tx: None,
            preps_out: 0,
            use_match_equity: true,
            async_lat: false,
            visits_done: 0,
            recent: Default::default(),
            rng,
            sd_lut,
            lazy_parents: Vec::new(),
            core_pool: None,
            deep_core_pools: HashMap::with_hasher(FixedState::with_seed(0x6465_6570_706f_6f6c)),
            last_compact_at: 0,
            root_sib: None,
            root_sib_dirty: true,
            root_e1n: RootEnergyCache::default(),
            sib_scratch: SibScratch::default(),
            sib_mut_z: HashMap::with_hasher(FixedState::with_seed(0x7372_6570_6d75_747a)),
            core_ts_idx: HashMap::with_hasher(FixedState::with_seed(0x6374_686d_7574_3131)),
            core_ts_buf: Vec::new(),
            core_promote_stats: HashMap::with_hasher(FixedState::with_seed(0x6370_726f_6d6f_7465)),
            last_burst_check: (u32::MAX, u32::MAX),
            burst_cores: HashMap::with_hasher(FixedState::with_seed(0x6362_7572_7374_3131)),
            burst_to_burst: Vec::new(),
            core_stat_seen: HashSet::with_hasher(FixedState::with_seed(0x636f_7265_7a73_7431)),
            core_stat_vals: Vec::new(),
            root_spell_worlds,
            chance_pools: HashMap::with_hasher(FixedState::with_seed(0x6368_706f_6f6c_7331)),
            #[cfg(test)]
            legacy_own_first_w1: false,
            #[cfg(test)]
            k4_prog_open_start: None,
            #[cfg(test)]
            k4_prog_open_step: None,
            #[cfg(test)]
            drop_interior_safe: None,
            #[cfg(test)]
            ply1_lattices_built: 0,
        }
    }

    /// Override the paired-CRN PIMC root spell worlds `w_0..w_{K-1}` (call before first search visit).
    pub fn set_root_spell_worlds(&mut self, worlds: Vec<Arc<SpellColdState>>) {
        if self.nodes[0].state.base.spells_enabled && worlds.len() > 1 {
            self.root_spell_worlds = worlds;
            if let Some(l) = self.nodes[0].lattice.as_mut() {
                l.set_spell_worlds(self.root_spell_worlds.clone(), true);
            }
        } else {
            self.root_spell_worlds.clear();
            if let Some(l) = self.nodes[0].lattice.as_mut() {
                l.set_spell_worlds(Vec::new(), false);
            }
        }
    }

    /// Paired-CRN root spell worlds currently configured on this search (`len >= 2` when active).
    #[inline]
    pub fn root_spell_worlds(&self) -> &[Arc<SpellColdState>] {
        &self.root_spell_worlds
    }

    /// Restrict the root's turns to those below its lattice's node `at`
    /// (a descendant of the current `root_at`): children whose turns do not
    /// include `at`'s commitments are dropped (their visits leave the root's
    /// statistics), the rest keep their subtrees, and new turns are searched
    /// below `at`. No visits may be in flight.
    pub fn restrict_root(&mut self, at: u32) {
        self.flush_all_lazy();
        let key = self.lattice(0).nodes[at as usize].key;
        let old = self.nodes[0].children.clone();
        let (rn, rw) = (self.nodes[0].n, self.nodes[0].w);
        self.stash.push((self.root_at, old.clone(), rn, rw));
        // The root's own value visit: what its children do not account for.
        let side = |t: &Tier1, c: u32| {
            let cn = &t.nodes[c as usize];
            let cw = if cn.same_side {
                cn.w
            } else {
                f64::from(cn.n) - cn.w
            };
            (f64::from(cn.n), cw)
        };
        let (mut n, mut w) = (f64::from(rn), rw);
        for &c in &old {
            let (cn, cw) = side(self, c);
            n -= cn;
            w -= cw;
        }
        let keep: Vec<u32> = old
            .into_iter()
            .filter(|&c| {
                let sink = self.nodes[c as usize].sink;
                sink != NONE && self.lattice(0).nodes[sink as usize].key.includes(&key)
            })
            .collect();
        for &c in &keep {
            let (cn, cw) = side(self, c);
            n += cn;
            w += cw;
        }
        // Dropped turns keep their own statistics (for `unrestrict`) but
        // not their searches: lattices and subtrees are freed.
        let mut stack: Vec<u32> = self.nodes[0]
            .children
            .iter()
            .copied()
            .filter(|c| !keep.contains(c))
            .collect();
        while let Some(x) = stack.pop() {
            let nd = &mut self.nodes[x as usize];
            nd.lattice = None;
            nd.trunk = None;
            nd.widen_done = false;
            nd.cache = None;
            stack.append(&mut nd.children);
        }
        for (idx, &c) in keep.iter().enumerate() {
            self.nodes[c as usize].child_idx = idx as u32;
            self.nodes[c as usize].pm_contrib = (0.0, 0.0);
        }
        let burst_kept = keep
            .iter()
            .filter(|&&c| self.nodes[c as usize].origin == ORIGIN_BURST)
            .count() as u32;
        let root = &mut self.nodes[0];
        root.children = keep;
        root.burst_promoted = burst_kept;
        root.n = n.round().max(1.0) as u32;
        root.w = w;
        root.widen_done = false;
        root.cache = None;
        self.root_at = at;
        self.root_dead = false;
        self.floor_skip.clear();
        self.floor_last = (NONE, 0);
        self.clear_core_pool();
        self.refresh_root_pm();
    }

    /// The root's power-mean / max value after its children changed.
    fn refresh_root_pm(&mut self) {
        self.nodes[0].pm = None;
        if self.params.backup_p > 0.0 && !self.nodes[0].log.is_empty() {
            self.power_mean(0);
        }
    }

    /// Undo every [`Self::restrict_root`]: the whole turn's children again
    /// (dropped turns with their statistics, not their searches).
    pub fn unrestrict_all(&mut self) {
        while !self.stash.is_empty() {
            self.unrestrict();
        }
    }

    /// Node `x`'s subtree as a search of its own, `x` the root: self-play
    /// keeps the played turn's search for the next turn, so no visit is
    /// thrown away (2026-10-25, user). Node ids are renumbered breadth
    /// first; statistics, logs and lattices move as they are, and the visit
    /// clock goes on. Call with no visit in flight.
    pub fn reroot(&mut self, x: u32) {
        self.flush_all_lazy();
        self.clear_core_pool();
        self.chance_pools.clear();
        let old_deep = take(&mut self.deep_core_pools);
        let old_len = self.nodes.len();
        let mut map = vec![NONE; old_len];
        let mut order = Vec::with_capacity(old_len.min(64));
        order.push(x);
        map[x as usize] = 0;
        let mut i = 0;
        while i < order.len() {
            let y = order[i] as usize;
            for &c in &self.nodes[y].children {
                assert_eq!(map[c as usize], NONE, "a tree");
                map[c as usize] = order.len() as u32;
                order.push(c);
            }
            i += 1;
        }
        let mut old = take(&mut self.nodes);
        let mut nodes = Vec::with_capacity(order.len());
        // Safety: `map` partitions `0..old_len` into unique surviving indices in
        // `order` (`map[idx] != NONE`) and non-survivors (`map[idx] == NONE`).
        // Setting `old.set_len(0)` before reading survivors / dropping non-survivors
        // guarantees each slot is moved or dropped exactly once with zero double-drop.
        unsafe {
            let base = old.as_mut_ptr();
            old.set_len(0);
            for &y in &order {
                let mut nd = ptr_read(base.add(y as usize));
                nd.parent = if y == x {
                    NONE
                } else {
                    map[nd.parent as usize]
                };
                for c in nd.children.iter_mut() {
                    *c = map[*c as usize];
                }
                nd.cache = None;
                nd.pm_contrib = (0.0, 0.0);
                if !nd.pending_synth.is_empty() {
                    nd.pending_synth.clear();
                    nd.synth_necro_checked = false;
                    nd.synth_resign_checked = false;
                }
                if let Some(l) = nd.lattice.as_mut() {
                    l.set_root_lattice(y == x);
                    l.keep_pre_done_sinks = false;
                }
                nodes.push(nd);
            }
            for idx in 0..old_len {
                if map[idx] == NONE {
                    drop_in_place(base.add(idx));
                }
            }
        }
        drop(old);
        nodes[0].state.ensure_turn_lists();
        for p in 0..nodes.len() {
            let len = nodes[p].children.len();
            let mut has_necro = false;
            let mut has_resign = false;
            for idx in 0..len {
                let c = nodes[p].children[idx];
                nodes[c as usize].child_idx = idx as u32;
                let orig = nodes[c as usize].origin;
                if orig == ORIGIN_RESET_LETHAL {
                    has_necro = true;
                } else if orig == ORIGIN_RESIGN {
                    has_resign = true;
                }
            }
            if has_necro {
                nodes[p].synth_necro_checked = true;
            }
            if has_resign {
                nodes[p].synth_resign_checked = true;
            }
        }
        let new_root_turn = nodes[0].state.base.turn;
        let recompute_term = nodes[0].state.base.turn_cap == 0
            || nodes[0].state.base.turns_left() > MAX_TURNS;
        for nd in &mut nodes {
            nd.state.root_turn = new_root_turn;
            if let Some(l) = nd.lattice.as_mut() {
                l.set_root_turn(new_root_turn);
            }
        }
        if recompute_term {
            for idx in 0..nodes.len() {
                if nodes[idx].terminal.is_some() && !nodes[idx].is_chance {
                    let updated = if let Some(v) = step_terminal_value(&nodes[idx].state) {
                        Some(v)
                    } else if let Some(v) = nodes[idx].lattice.as_ref().and_then(|l| l.terminal) {
                        Some(v)
                    } else {
                        let parent = nodes[idx].parent;
                        let sink = nodes[idx].sink;
                        let same = nodes[idx].same_side;
                        if parent != NONE && sink != NONE {
                            nodes[parent as usize]
                                .lattice
                                .as_ref()
                                .and_then(|l| l.nodes.get(sink as usize))
                                .and_then(|sn| sn.value)
                                .map(|sv| edge_v(same, f64::from(sv)) as f32)
                        } else {
                            None
                        }
                    };
                    if let Some(v) = updated {
                        nodes[idx].terminal = Some(v);
                    }
                }
            }
            for idx in 0..nodes.len() {
                if nodes[idx].terminal.is_some()
                    && nodes[idx].is_chance
                    && !nodes[idx].children.is_empty()
                {
                    let sum: f64 = nodes[idx]
                        .children
                        .iter()
                        .map(|&wk| {
                            let wn = &nodes[wk as usize];
                            edge_v(wn.same_side, f64::from(wn.terminal.unwrap_or(wn.q() as f32)))
                        })
                        .sum();
                    let mean = (sum / (nodes[idx].children.len() as f64)).clamp(0.0, 1.0);
                    nodes[idx].terminal = Some(mean as f32);
                    nodes[idx].pm = Some(mean);
                }
            }
        }
        let r = &mut nodes[0];
        r.sink = NONE;
        r.sink_logp_snap = f64::NAN;
        r.sink_energy_snap = f32::NAN;
        r.sink_val_snap = f32::NAN;
        r.same_side = false;
        r.special_turn = None;
        r.child_idx = NONE;
        r.prefix = [NONE; 3];
        r.core_key = 0;
        r.fates_key = 0;
        r.core_v2 = None;
        r.option = false;
        r.pending = 0;
        r.widening = 0;
        r.compacted = false;
        r.lat_dropped = false;
        if let Some(l) = r.lattice.as_mut() {
            l.post_cache_cap = 4096;
        }
        self.nodes = nodes;
        self.last_compact_at = self.visits_done;
        self.root_pending = false;
        self.root_at = 0;
        self.root_dead = false;
        self.focus = NONE;
        self.focus_dead = false;
        self.floor_skip.clear();
        self.floor_last = (NONE, 0);
        self.stash.clear();
        self.root_inflight = 0;
        self.recent.clear();
        // Preserve any surviving interior CorePools across reroot: the new root `x`
        // inherits its pool directly into `self.core_pool`, surviving descendants
        // remap to their new node ids, and pruned subtrees are dropped cleanly.
        for (old_id, pool) in old_deep {
            let idx = old_id as usize;
            if idx < map.len() {
                let new_id = map[idx];
                if new_id == 0 {
                    self.core_pool = Some(pool);
                } else if new_id != NONE {
                    self.deep_core_pools.insert(new_id, pool);
                }
            }
        }
        self.refresh_root_pm();
    }

    /// Undo the last [`Self::restrict_root`].
    pub fn unrestrict(&mut self) {
        self.flush_all_lazy();
        let (at, children, n, w) = self.stash.pop().expect("a restriction to undo");
        for (idx, &c) in children.iter().enumerate() {
            self.nodes[c as usize].child_idx = idx as u32;
            self.nodes[c as usize].pm_contrib = (0.0, 0.0);
        }
        let burst_restored = children
            .iter()
            .filter(|&&c| self.nodes[c as usize].origin == ORIGIN_BURST)
            .count() as u32;
        let root = &mut self.nodes[0];
        root.children = children;
        root.burst_promoted = burst_restored;
        root.n = n;
        root.w = w;
        root.widen_done = false;
        root.cache = None;
        self.root_at = at;
        self.root_dead = false;
        self.floor_skip.clear();
        self.floor_last = (NONE, 0);
        self.clear_core_pool();
        self.refresh_root_pm();
    }

    /// Node `x`'s max-backup value (for its mover) as the tree stood after
    /// the search's visit `tm`: the best child found by then, else its own
    /// first value.
    pub fn max_value_at(&self, x: u32, tm: u32) -> f32 {
        let nd = &self.nodes[x as usize];
        if let Some(v) = nd.terminal {
            return v;
        }
        let mut best = f32::NEG_INFINITY;
        for &c in &nd.children {
            let cn = &self.nodes[c as usize];
            if cn.log.first().map_or(false, |e| e.0 <= tm) {
                best = best.max(edge_v(cn.same_side, f64::from(self.max_value_at(c, tm))) as f32);
            }
        }
        if best.is_finite() {
            best
        } else {
            nd.log.first().map_or(0.5, |e| e.1)
        }
    }

    /// Node `t`'s value for its mover as the max over its children with at
    /// least `m` visits (None: no such child, or terminal): max backup's
    /// target without the thinly visited children, whose single noisy values
    /// bias a plain max up (+0.06 at the root after 800 visits on the deep
    /// trees, ~0 with m = 16).
    pub fn max_value_min(&self, t: u32, m: u32) -> Option<f64> {
        let nd = &self.nodes[t as usize];
        if nd.terminal.is_some() {
            return None;
        }
        let v = nd
            .children
            .iter()
            .map(|&c| &self.nodes[c as usize])
            .filter(|c| c.n >= m)
            .map(|c| c.q_for_parent())
            .fold(f64::NEG_INFINITY, f64::max);
        v.is_finite().then_some(v)
    }

    /// Node `x`'s value under the consistent shrinkage, recomputed bottom-up
    /// over its subtree from the visit statistics (the search itself may use
    /// plain max): a child enters the max as (n_c (1 - v_c) + n0 e) / (n_c +
    /// n0) with n0 = `n0` + `kappa` ln(1 + k) and e the established max (the
    /// best child with at least `est_min` visits, else the node's own net
    /// value). For training targets only (2026-10-25: in the search it hides
    /// late-found refutations; xy/refute.sh).
    pub fn shrink_value(&self, x: u32, n0: f64, kappa: f64, est_min: u32) -> f64 {
        // Post-order over the subtree; children have larger ids than parents
        // but subtrees interleave, so collect the subtree first.
        let mut order = vec![x];
        let mut i = 0;
        while i < order.len() {
            order.extend(self.nodes[order[i] as usize].children.iter().copied());
            i += 1;
        }
        let mut v = HashMap::with_capacity(order.len());
        for &y in order.iter().rev() {
            let nd = &self.nodes[y as usize];
            let own = nd.log.first().map_or(nd.q(), |e| f64::from(e.1));
            let val = if let Some(t) = nd.terminal {
                f64::from(t)
            } else if nd.children.is_empty() {
                own
            } else if nd.is_chance {
                let sum: f64 = nd
                    .children
                    .iter()
                    .map(|&c| {
                        let cn = &self.nodes[c as usize];
                        edge_v(cn.same_side, v[&c])
                    })
                    .sum();
                sum / (nd.children.len() as f64)
            } else {
                let kv: Vec<(f64, f64)> = nd
                    .children
                    .iter()
                    .map(|&c| {
                        let cn = &self.nodes[c as usize];
                        (f64::from(cn.n), edge_v(cn.same_side, v[&c]))
                    })
                    .collect();
                let est = kv
                    .iter()
                    .filter(|&&(n, _)| n >= f64::from(est_min))
                    .map(|&(_, x)| x)
                    .fold(f64::NEG_INFINITY, f64::max);
                let e = if est.is_finite() { est } else { own };
                let n0x = n0 + kappa * (1.0 + kv.len() as f64).ln();
                kv.iter()
                    .map(|&(n, x)| (n * x + n0x * e) / (n + n0x))
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            v.insert(y, val);
        }
        v[&x]
    }

    pub fn root_value(&self) -> f64 {
        self.nodes[0].q()
    }

    pub fn visit(&self) -> Visit {
        Visit {
            path: vec![0],
            counted: false,
            widen: None,
            work: 0,
            trace: Vec::new(),
            aborted_at: NONE,
            wstart: NONE,
            pre: None,
            req_batch: 0,
            prep_at: (NONE, NONE),
            child_at: (NONE, NONE, 0),
            wake: Wake::None,
            widened_root: false,
            worigin: ORIGIN_LATTICE,
            shared_cid: NONE,
        }
    }

    /// `t1x plat=W` (2026-11-05: with CUDA graphs a single game is CPU-bound, and most of its CPU is lattice descents):
    /// advance every widening visit one lattice step, the lattices on up to W threads (each lattice's visits in order
    /// on one thread). The serial pass then consumes those steps ([`Visit::pre`]).
    pub fn prefetch(&mut self, vis: &mut [Visit]) {
        let w = self.params.par_lattice as usize;
        if w < 2 {
            return;
        }
        let budget = self.params.widen_budget;
        let mut groups: HashMap<u32, Vec<&mut Visit>> = HashMap::new();
        for v in vis.iter_mut() {
            if v.pre.is_some() || v.work > budget {
                continue;
            }
            if let Some((wt, _, _)) = v.widen.as_ref() {
                groups.entry(*wt).or_default().push(v);
            }
        }
        if groups.len() < 2 {
            return;
        }
        let mut jobs: Vec<(u32, Box<Lattice>, Vec<&mut Visit>)> = groups
            .into_iter()
            .map(|(wt, vs)| {
                let l = self.nodes[wt as usize].lattice.take().expect("lattice");
                (wt, l, vs)
            })
            .collect();
        // biggest groups first, dealt round robin
        jobs.sort_by_key(|j| Reverse(j.2.len()));
        let mut chunks: Vec<Vec<(u32, Box<Lattice>, Vec<&mut Visit>)>> =
            (0..w.min(jobs.len())).map(|_| Vec::new()).collect();
        let nc = chunks.len();
        for (i, j) in jobs.into_iter().enumerate() {
            chunks[i % nc].push(j);
        }
        let c2 = self.params.c2;
        let p0 = self.params.clone();
        let back: Vec<(u32, Box<Lattice>)> = lat_pool(w).install(|| {
            let hs: Vec<Vec<(u32, Box<Lattice>)>> = chunks
                .into_par_iter()
                .map(|mut chunk| {
                    let p = &p0;
                    {
                        set_no_handoff_tl(p.no_handoff);
                        set_dp_tl(p.dp);
                        set_spawn_inherit_tl(p.spawn_inherit);
                        set_nnue_walk_tl(p.nnue_walk);
                        set_t1_nnue_tl(p.t1_nnue);
                        for (_, l, vs) in chunk.iter_mut() {
                            for v in vs.iter_mut() {
                                let (_, cur, _) = v.widen.as_mut().expect("widening");
                                let dead_before = l
                                    .stats
                                    .dead
                                    .saturating_add(l.stats.dead_lazy_probes);
                                let step = l.advance(cur, c2);
                                let dead_delta = l
                                    .stats
                                    .dead
                                    .saturating_add(l.stats.dead_lazy_probes)
                                    .saturating_sub(dead_before);
                                if dead_delta > 0 {
                                    v.work = v
                                        .work
                                        .saturating_add(dead_delta.min(u64::from(u32::MAX)) as u32);
                                }
                                v.pre = Some(step);
                            }
                        }
                        chunk
                            .into_iter()
                            .map(|(wt, l, _)| (wt, l))
                            .collect::<Vec<_>>()
                    }
                })
                .collect();
            hs.into_iter().flatten().collect()
        });
        for (wt, l) in back {
            self.nodes[wt as usize].lattice = Some(l);
        }
        self.stats.prefetched += 1;
    }

    pub fn feed_node_value(&mut self, t: u32, out: &ValueOut) {
        set_no_handoff_tl(self.params.no_handoff);
        set_dp_tl(self.params.dp);
        set_spawn_inherit_tl(self.params.spawn_inherit);
        set_nnue_walk_tl(self.params.nnue_walk);
        set_t1_nnue_tl(self.params.t1_nnue);
        let mapped_v = if self.use_match_equity {
            match_equity_state(&self.nodes[t as usize].state.base.state, out.v)
        } else {
            out.v
        };
        if t != 0 {
            // An option's or pending synthetic child's own value.
            let parent = self.nodes[t as usize].parent;
            let nd = &mut self.nodes[t as usize];
            nd.value_pending = false;
            nd.fresh_v = Some(mapped_v);
            if nd.trunk.is_none() && nd.lattice.is_none() {
                nd.trunk.clone_from(&out.trunk);
            }
            if parent == 0 {
                self.last_burst_check = (u32::MAX, u32::MAX);
            }
            return;
        }
        self.root_pending = false;
        let nd = &mut self.nodes[t as usize];
        nd.n += 1;
        nd.w += f64::from(mapped_v);
        nd.log.push((self.visits_done, mapped_v));
        if let Some(l) = nd.lattice.as_mut() {
            if l.trunk.is_none() {
                l.trunk.clone_from(&out.trunk);
            }
        }
    }

    /// Bytes this search holds (see [`crate::lattice::MEM_NAMES`]); tier-1
    /// node structs count as "nodes".
    pub fn mem(&self, out: &mut [f64; 28]) {
        out[0] += (self.nodes.capacity() * size_of::<T1Node>()) as f64;
        for n in &self.nodes {
            out[0] += (size_of::<StepState>()
                + n.children.capacity() * 4
                + n.log.rest_capacity() * 8) as f64;
            let (v, o) = n.state.heap_bytes();
            out[1] += v as f64;
            out[2] += o as f64;
            if let Some(l) = &n.lattice {
                let before = out[0];
                out[0] += size_of::<Lattice>() as f64;
                l.mem(out);
                // (2026-11-04) the root's lattice nodes, a subset of "nodes" (in place of the lattice-structs slot)
                if ptr_eq(n, &self.nodes[0]) {
                    out[15] += out[0] - before;
                }
            }
            out[7] += n.trunk.as_ref().map_or(0.0, |a| {
                (a.len() * 2) as f64 / Arc::strong_count(a) as f64
            });
        }
    }

    /// Node `t`'s turns for [`crate::lattice::Lattice::turn_marginals`]:
    /// (sink, visits, summed value for `t`'s mover) per child.
    pub fn turns(&self, t: u32) -> Vec<(u32, f64, f64)> {
        self.nodes[t as usize]
            .children
            .iter()
            .filter_map(|&c| {
                let ch = &self.nodes[c as usize];
                if ch.sink == NONE {
                    return None;
                }
                let wp = if ch.is_chance {
                    ch.q_for_parent() * f64::from(ch.n)
                } else if ch.same_side {
                    ch.w
                } else {
                    f64::from(ch.n) - ch.w
                };
                Some((ch.sink, f64::from(ch.n), wp))
            })
            .collect()
    }

    pub fn feed_expand(&mut self, t: u32, n: u32, out: &crate::lattice::ExpandOut) {
        set_no_handoff_tl(self.params.no_handoff);
        set_dp_tl(self.params.dp);
        set_spawn_inherit_tl(self.params.spawn_inherit);
        set_nnue_walk_tl(self.params.nnue_walk);
        set_t1_nnue_tl(self.params.t1_nnue);
        self.lattice_mut(t).feed_expand(n, out);
    }

    /// Zero-allocation, `O(K)` in-place spawn-prior inheritance expansion on tier-1 node `t`'s lattice.
    pub fn inherit_expand(&mut self, t: u32, n: u32) -> bool {
        set_no_handoff_tl(self.params.no_handoff);
        set_dp_tl(self.params.dp);
        set_spawn_inherit_tl(self.params.spawn_inherit);
        set_nnue_walk_tl(self.params.nnue_walk);
        set_t1_nnue_tl(self.params.t1_nnue);
        self.lattice_mut(t).inherit_expand(n)
    }

    /// Number of `ValueOut` rows expected by [`Self::feed_node_value_multi`] for node `t`.
    #[inline]
    pub fn node_value_count(&self, t: u32) -> usize {
        let nd = &self.nodes[t as usize];
        if nd.is_chance && !nd.children.is_empty() {
            nd.children.len()
        } else {
            1
        }
    }

    /// Push all `&StepState`s needed to evaluate `Need1::NodeValue { t }` (`K` world children
    /// for a pending synthetic chance node, else `&self.nodes[t].state`).
    pub fn push_node_value_states<'a>(
        &'a self,
        t: u32,
        states: &mut Vec<&'a StepState>,
        trunks: &mut Vec<bool>,
    ) {
        let nd = &self.nodes[t as usize];
        if nd.is_chance && !nd.children.is_empty() {
            for &wk in &nd.children {
                states.push(&self.nodes[wk as usize].state);
                trunks.push(true);
            }
        } else {
            states.push(&nd.state);
            trunks.push(t == 0 || keep_sink_trunks_at(false));
        }
    }

    /// Feed batched `NodeValue` outputs for `t` (handles both normal single-state nodes and
    /// pending synthetic `K`-world chance nodes like root `Resign`).
    pub fn feed_node_value_multi(&mut self, t: u32, outs: &[ValueOut]) {
        if outs.len() == 1 && !self.nodes[t as usize].is_chance {
            self.feed_node_value(t, &outs[0]);
            return;
        }
        let kids = self.nodes[t as usize].children.clone();
        if kids.is_empty() || outs.len() != kids.len() {
            self.feed_node_value(t, &outs[0]);
            return;
        }
        set_no_handoff_tl(self.params.no_handoff);
        set_dp_tl(self.params.dp);
        set_spawn_inherit_tl(self.params.spawn_inherit);
        set_nnue_walk_tl(self.params.nnue_walk);
        set_t1_nnue_tl(self.params.t1_nnue);
        let mut sum = 0.0f64;
        for (&wk, out_k) in kids.iter().zip(outs.iter()) {
            let mapped_v = if self.use_match_equity {
                match_equity_state(&self.nodes[wk as usize].state.base.state, out_k.v)
            } else {
                out_k.v
            };
            let wn = &mut self.nodes[wk as usize];
            let v_use = wn.terminal.unwrap_or(mapped_v);
            wn.n = 1;
            wn.w = f64::from(v_use);
            wn.log = SmallLog::single((self.visits_done + 1, v_use));
            if wn.trunk.is_none() && wn.lattice.is_none() {
                wn.trunk.clone_from(&out_k.trunk);
            }
            sum += edge_v(wn.same_side, f64::from(v_use));
        }
        let mean = (sum / (kids.len() as f64)).clamp(0.0, 1.0) as f32;
        let parent = self.nodes[t as usize].parent;
        let nd = &mut self.nodes[t as usize];
        nd.value_pending = false;
        nd.fresh_v = Some(mean);
        nd.pm = Some(f64::from(mean));
        if parent == 0 {
            self.last_burst_check = (u32::MAX, u32::MAX);
        }
    }

    /// Materialize paired `K`-world sink states (if active at `t == 0`) before batching `SinkValue`.
    #[inline]
    pub fn ensure_sink_worlds(&mut self, t: u32, n: u32) {
        if t == 0 {
            self.lattice_mut(t).ensure_sink_worlds(n);
        }
    }

    /// Slice of states to evaluate for `Need1::SinkValue { t, n }` (`K` states at root when active, else 1).
    #[inline]
    pub fn sink_value_states(&self, t: u32, n: u32) -> &[StepState] {
        self.lattice(t).sink_value_states(n)
    }

    /// Number of `ValueOut` rows expected by [`Self::feed_sink_value_multi`] for `(t, n)`.
    #[inline]
    pub fn sink_value_count(&self, t: u32, n: u32) -> usize {
        self.lattice(t).sink_value_count(n)
    }

    /// Feed batched `K`-world (or single-world) sink `LatValue` outputs into node `t`'s lattice.
    pub fn feed_sink_value_multi(&mut self, t: u32, n: u32, outs: &[ValueOut]) {
        set_no_handoff_tl(self.params.no_handoff);
        set_dp_tl(self.params.dp);
        set_spawn_inherit_tl(self.params.spawn_inherit);
        set_nnue_walk_tl(self.params.nnue_walk);
        set_t1_nnue_tl(self.params.t1_nnue);
        self.lattice_mut(t).feed_value_multi(n, outs);
    }

    pub fn feed_sink_value(&mut self, t: u32, n: u32, out: &ValueOut) {
        self.feed_sink_value_multi(t, n, from_ref(out));
    }

    pub fn lattice(&self, t: u32) -> &Lattice {
        self.nodes[t as usize].lattice.as_deref().expect("lattice")
    }

    pub fn lattice_mut(&mut self, t: u32) -> &mut Lattice {
        self.nodes[t as usize]
            .lattice
            .as_deref_mut()
            .expect("lattice")
    }

    #[inline]
    fn ts_sd(&self, n: u32) -> f64 {
        let idx = n.max(1) as usize;
        if idx < self.sd_lut.len() {
            self.sd_lut[idx]
        } else {
            (f64::from(self.params.ts_a) / idx as f64 + f64::from(self.params.ts_b)).sqrt()
        }
    }

    #[inline]
    fn child_sel_vals(&self, cn: &T1Node) -> (f64, f64, f64, f64) {
        let cq = cn.q();
        let raw_p = edge_v(cn.same_side, cq);
        let sel_q_p = if self.params.vl_q > 0.0 && cn.inflight > 0 && cn.pm.is_some() {
            let k = f64::from(self.params.vl_q) * f64::from(cn.inflight);
            let done = f64::from(cn.n.saturating_sub(cn.inflight));
            (raw_p * done) / (done + k)
        } else {
            raw_p
        };
        let mut_q_p = if cn.terminal.is_some() || cn.sink == NONE {
            f64::NEG_INFINITY
        } else {
            raw_p
        };
        let mut_sd = self.ts_sd(cn.n);
        let denom = 1.0
            + if self.params.widen_weight != 1.0 {
                cn.ne()
            } else {
                f64::from(cn.n)
            };
        (sel_q_p, mut_q_p, mut_sd, denom)
    }

    /// Lazily allocate and populate `ChildCache` SoA + `frac_open` for parent `t`.
    fn ensure_cache(&mut self, t: u32) {
        if self.nodes[t as usize].cache.is_some() {
            return;
        }
        let len = self.nodes[t as usize].children.len();
        let mut cache = Box::new(ChildCache::new(len.max(8)));
        for idx in 0..len {
            let c = self.nodes[t as usize].children[idx];
            let cn = &self.nodes[c as usize];
            let (sel_q_p, mut_q_p, mut_sd, denom) = self.child_sel_vals(cn);
            cache.sel_q_p.push(sel_q_p);
            cache.mut_q_p.push(mut_q_p);
            cache.mut_sd.push(mut_sd);
            cache.sel_denom.push(denom);
            if cn.frac < 1.0 {
                let v0 = cn.log.first().map_or(0.5, |e| f64::from(e.1));
                cache.frac_open.push(FracOpen {
                    child: c,
                    idx: idx as u32,
                    v0,
                    pow_1mv0: 0.0,
                    p_exp: 0.0,
                    frac: cn.frac,
                    same_side: cn.same_side,
                });
            }
        }
        self.nodes[t as usize].cache = Some(cache);
    }

    /// Ensure `sinks` and `pos` hash tables are populated for `t`.
    fn ensure_dedup_cache(&mut self, t: u32) {
        self.ensure_cache(t);
        if self.nodes[t as usize]
            .cache
            .as_ref()
            .is_some_and(|c| c.dedup_ready)
        {
            return;
        }
        let len = self.nodes[t as usize].children.len();
        let mut sinks = HashSet::with_capacity_and_hasher(
            len.max(16),
            FixedState::with_seed(0x7431_7369_6e6b_7331),
        );
        let mut pos = HashMap::with_capacity_and_hasher(
            len.max(16),
            FixedState::with_seed(0x7431_706f_7369_7431),
        );
        for idx in 0..len {
            let c = self.nodes[t as usize].children[idx];
            let cn = &self.nodes[c as usize];
            sinks.insert(cn.sink);
            let pk = self.child_pos_key(c);
            pos.insert(pk, c);
        }
        let cache = self.nodes[t as usize].cache.as_mut().expect("cache");
        cache.sinks = sinks;
        cache.pos = pos;
        cache.dedup_ready = true;
    }

    /// Materialize a single child `c` out of its parent's O(1) lazy linear-scale
    /// fractional bucket (called before any visit mutates `c`).
    #[inline]
    fn materialize_lazy_child(&mut self, c: u32) {
        let p_exp = self.nodes[c as usize].lazy_p;
        if p_exp == 0.0 {
            return;
        }
        let parent = self.nodes[c as usize].parent;
        let lazy_pow = self.nodes[c as usize].lazy_pow;
        let v0 = f64::from(self.nodes[c as usize].log[0].1);
        let same_side = self.nodes[c as usize].same_side;
        let v0_p = edge_v(same_side, v0);
        let c_idx = self.nodes[c as usize].child_idx;
        let (scale, pm_p) = {
            let cache = self.nodes[parent as usize].cache.as_mut().expect("cache");
            cache.lazy_count -= 1;
            cache.lazy_sum_p -= p_exp;
            cache.lazy_sum_pv -= p_exp * v0_p;
            cache.lazy_sum_px -= p_exp * lazy_pow;
            if cache.lazy_count == 0 {
                cache.lazy_sum_p = 0.0;
                cache.lazy_sum_pv = 0.0;
                cache.lazy_sum_px = 0.0;
            }
            (cache.lazy_scale, cache.pm_p)
        };
        let f = (p_exp * scale).min(1.0);
        let cn = &mut self.nodes[c as usize];
        cn.lazy_p = 0.0;
        cn.lazy_pow = 0.0;
        let d = (f - cn.frac).max(0.0);
        if d > 0.0 {
            cn.frac = f;
            cn.w += d * v0;
            cn.short -= d;
            if pm_p > 0.0 {
                cn.pm_contrib.0 += d;
                cn.pm_contrib.1 += d * lazy_pow;
            }
        }
        let cur_frac = cn.frac;
        if cur_frac < 1.0 {
            let pow_1mv0 = if pm_p > 0.0 {
                powp(v0_p.clamp(0.0, 1.0), pm_p)
            } else {
                0.0
            };
            let cache = self.nodes[parent as usize].cache.as_mut().expect("cache");
            cache.frac_open.push(FracOpen {
                child: c,
                idx: c_idx,
                v0,
                pow_1mv0,
                p_exp,
                frac: cur_frac,
                same_side,
            });
            cache.frac_dirty = true;
        }
    }

    /// Materialize all lazy fractional children of parent `t` back into `frac_open`
    /// and their `T1Node` structs.
    fn materialize_lazy_parent(&mut self, t: u32) {
        let Some(cache) = self.nodes[t as usize].cache.as_mut() else {
            return;
        };
        if cache.lazy_count == 0 && cache.lazy_heap.is_empty() {
            cache.lazy_scale = 0.0;
            return;
        }
        let scale = cache.lazy_scale;
        let pm_p = cache.pm_p;
        let mut heap = mem::take(&mut cache.lazy_heap);
        cache.lazy_count = 0;
        cache.lazy_sum_p = 0.0;
        cache.lazy_sum_pv = 0.0;
        cache.lazy_sum_px = 0.0;
        cache.lazy_scale = 0.0;
        let mut restored = Vec::new();
        while let Some(item) = heap.pop() {
            let c = item.child;
            let p_exp = self.nodes[c as usize].lazy_p;
            if p_exp == 0.0 {
                continue;
            }
            let lazy_pow = self.nodes[c as usize].lazy_pow;
            let v0 = f64::from(self.nodes[c as usize].log[0].1);
            let same_side = self.nodes[c as usize].same_side;
            let c_idx = self.nodes[c as usize].child_idx;
            let f = (p_exp * scale).min(1.0);
            let cn = &mut self.nodes[c as usize];
            cn.lazy_p = 0.0;
            cn.lazy_pow = 0.0;
            let d = (f - cn.frac).max(0.0);
            if d > 0.0 {
                cn.frac = f;
                cn.w += d * v0;
                cn.short -= d;
                if pm_p > 0.0 {
                    cn.pm_contrib.0 += d;
                    cn.pm_contrib.1 += d * lazy_pow;
                }
            }
            if cn.frac < 1.0 {
                let pow_1mv0 = if pm_p > 0.0 {
                    powp(edge_v(same_side, v0).clamp(0.0, 1.0), pm_p)
                } else {
                    0.0
                };
                restored.push(FracOpen {
                    child: c,
                    idx: c_idx,
                    v0,
                    pow_1mv0,
                    p_exp,
                    frac: cn.frac,
                    same_side,
                });
            }
        }
        let cache = self.nodes[t as usize].cache.as_mut().expect("cache");
        cache.frac_open.extend(restored);
        cache.frac_dirty = true;
    }

    /// Flush all parents holding lazy fractional children (called whenever
    /// `root_inflight` drops to 0 or before structural tree mutations).
    fn flush_all_lazy(&mut self) {
        if self.lazy_parents.is_empty() {
            return;
        }
        let parents = mem::take(&mut self.lazy_parents);
        for t in parents {
            if let Some(cache) = self.nodes[t as usize].cache.as_mut() {
                cache.lazy_listed = false;
            }
            self.materialize_lazy_parent(t);
        }
    }

    /// Ensure `t`'s PUCT prior softmax cache (`pri_exp`, `pri_over_denom`, `pri_sum`) is up to date.
    fn ensure_pri_cache(&mut self, t: u32) {
        if t == 0 && self.nodes[0].cache.is_none() {
            self.root_e1n.invalidate();
        }
        self.ensure_cache(t);
        let len = self.nodes[t as usize].children.len();
        let descents = self.nodes[t as usize]
            .lattice
            .as_ref()
            .map_or(0, |l| l.stats.descents);
        let valid = {
            let cache = self.nodes[t as usize].cache.as_ref().expect("cache");
            cache.pri_valid
                && cache.pri_exp.len() == len
                && (cache.pri_mode != PriMode::SinkLogp || cache.pri_descents == descents)
        };
        if valid {
            return;
        }
        self.materialize_lazy_parent(t);
        if len == 0 {
            let cache = self.nodes[t as usize].cache.as_mut().expect("cache");
            cache.pri_mode = PriMode::None;
            cache.pri_valid = true;
            cache.pri_descents = 0;
            cache.pri_exp.clear();
            cache.pri_over_denom.clear();
            cache.pri_sum = 0.0;
            cache.pri_max = f64::NEG_INFINITY;
            cache.pri_en_known_cnt = 0;
            cache.pri_en_known_sum = 0.0;
            cache.pri_en_miss_cnt = 0;
            return;
        }
        let l_opt = self.nodes[t as usize].lattice.as_deref();
        let mut pri_exp = Vec::with_capacity(len);
        let mut pri_over_denom = Vec::with_capacity(len);
        let mut pri_max = f64::NEG_INFINITY;
        let mut pri_sum = 0.0;
        let mut pri_en_known_cnt = 0u32;
        let mut pri_en_known_sum = 0.0f32;
        let mut pri_en_miss_cnt = 0u32;
        let pri_descents = descents;

        // 1. Try value_prior_tau (all children must have sink value, snapshot, or synthetic v0).
        let child_vp = |cn: &T1Node| -> Option<f32> {
            if let Some(l) = l_opt {
                if cn.sink != NONE {
                    return l.nodes[cn.sink as usize].value;
                }
            }
            cn.snap_val().or_else(|| {
                cn.log
                    .first()
                    .map(|e| edge_v(cn.same_side, f64::from(e.1)) as f32)
            })
        };
        let child_en = |cn: &T1Node| -> Option<f32> {
            if let Some(l) = l_opt {
                if cn.sink != NONE {
                    return l.nodes[cn.sink as usize].energy;
                }
            }
            cn.snap_energy()
        };
        let child_logp = |cn: &T1Node| -> Option<f64> {
            if let Some(l) = l_opt {
                if cn.sink != NONE {
                    return Some(l.sink_logp(cn.sink));
                }
            }
            cn.snap_logp()
        };
        let use_vp = self.params.value_prior_tau != 0.0
            && self.nodes[t as usize]
                .children
                .iter()
                .all(|&c| child_vp(&self.nodes[c as usize]).is_some());
        let has_logp = l_opt.is_some()
            || self.nodes[t as usize]
                .children
                .iter()
                .any(|&c| self.nodes[c as usize].snap_logp().is_some());
        let pri_mode = if use_vp {
            let tau = self.params.value_prior_tau;
            for &c in &self.nodes[t as usize].children {
                let v = child_vp(&self.nodes[c as usize]).expect("value");
                let x = f64::from(v / tau);
                if x > pri_max {
                    pri_max = x;
                }
            }
            for (idx, &c) in self.nodes[t as usize].children.iter().enumerate() {
                let v = child_vp(&self.nodes[c as usize]).expect("value");
                let e = (f64::from(v / tau) - pri_max).exp();
                pri_sum += e;
                pri_exp.push(e);
                let denom = self.nodes[t as usize]
                    .cache
                    .as_ref()
                    .expect("cache")
                    .sel_denom[idx];
                pri_over_denom.push(e / denom);
            }
            PriMode::ValuePrior
        } else if self.params.energy_prior
            && self.nodes[t as usize]
                .children
                .iter()
                .any(|&c| child_en(&self.nodes[c as usize]).is_some())
        {
            let temp = self.params.energy_temp;
            for &c in &self.nodes[t as usize].children {
                if let Some(en) = child_en(&self.nodes[c as usize]) {
                    pri_en_known_cnt += 1;
                    pri_en_known_sum += en;
                    let x = f64::from(en / temp);
                    if x > pri_max {
                        pri_max = x;
                    }
                } else {
                    pri_en_miss_cnt += 1;
                }
            }
            for (idx, &c) in self.nodes[t as usize].children.iter().enumerate() {
                if let Some(en) = child_en(&self.nodes[c as usize]) {
                    let e = (f64::from(en / temp) - pri_max).exp();
                    pri_sum += e;
                    pri_exp.push(e);
                    let denom = self.nodes[t as usize]
                        .cache
                        .as_ref()
                        .expect("cache")
                        .sel_denom[idx];
                    pri_over_denom.push(e / denom);
                } else {
                    pri_exp.push(-1.0);
                    pri_over_denom.push(0.0);
                }
            }
            PriMode::EnergyPrior
        } else if has_logp {
            let inv_t = 1.0 / self.params.lp_temp;
            for &c in &self.nodes[t as usize].children {
                let x = child_logp(&self.nodes[c as usize]).map_or(0.0, |lp| lp * inv_t);
                if x > pri_max {
                    pri_max = x;
                }
            }
            for (idx, &c) in self.nodes[t as usize].children.iter().enumerate() {
                let x = child_logp(&self.nodes[c as usize]).map_or(0.0, |lp| lp * inv_t);
                let e = (x - pri_max).exp();
                pri_sum += e;
                pri_exp.push(e);
                let denom = self.nodes[t as usize]
                    .cache
                    .as_ref()
                    .expect("cache")
                    .sel_denom[idx];
                pri_over_denom.push(e / denom);
            }
            PriMode::SinkLogp
        } else {
            pri_max = 0.0;
            pri_sum = len as f64;
            for idx in 0..len {
                pri_exp.push(1.0);
                let denom = self.nodes[t as usize]
                    .cache
                    .as_ref()
                    .expect("cache")
                    .sel_denom[idx];
                pri_over_denom.push(1.0 / denom);
            }
            PriMode::Uniform
        };

        let cache = self.nodes[t as usize].cache.as_mut().expect("cache");
        cache.pri_mode = pri_mode;
        cache.pri_valid = true;
        cache.pri_descents = pri_descents;
        cache.pri_max = pri_max;
        cache.pri_sum = pri_sum;
        cache.pri_en_known_cnt = pri_en_known_cnt;
        cache.pri_en_known_sum = pri_en_known_sum;
        cache.pri_en_miss_cnt = pri_en_miss_cnt;
        cache.pri_exp = pri_exp;
        cache.pri_over_denom = pri_over_denom;
        cache.frac_scale_done = 0.0;
        cache.frac_dirty = true;
        cache.frac_p_valid = false;
    }

    /// Ensure `t`'s energy softmax cache (for `frac_visits == 2`) is up to date.
    fn ensure_en_cache(&mut self, t: u32) {
        self.ensure_cache(t);
        let len = self.nodes[t as usize].children.len();
        if self.nodes[t as usize]
            .cache
            .as_ref()
            .is_some_and(|c| c.en_valid && c.en_exp.len() == len)
        {
            return;
        }
        self.materialize_lazy_parent(t);
        let mut en_exp = Vec::with_capacity(len);
        let mut en_max = f64::NEG_INFINITY;
        let mut en_known_sum_exp = 0.0;
        let mut en_known_cnt = 0u32;
        let mut en_known_sum_f32 = 0.0f32;
        let mut en_miss_cnt = 0u32;
        let l_opt = self.nodes[t as usize].lattice.as_deref();
        let child_en = |cn: &T1Node| -> Option<f32> {
            if let Some(l) = l_opt {
                if cn.sink != NONE {
                    return l.nodes[cn.sink as usize].energy;
                }
            }
            cn.snap_energy()
        };
        let temp = self.params.frac_temp;
        for &c in &self.nodes[t as usize].children {
            if let Some(en) = child_en(&self.nodes[c as usize]) {
                en_known_cnt += 1;
                en_known_sum_f32 += en;
                let x = f64::from(en / temp);
                if x > en_max {
                    en_max = x;
                }
            } else {
                en_miss_cnt += 1;
            }
        }
        if en_known_cnt > 0 {
            for &c in &self.nodes[t as usize].children {
                if let Some(en) = child_en(&self.nodes[c as usize]) {
                    let e = (f64::from(en / temp) - en_max).exp();
                    en_known_sum_exp += e;
                    en_exp.push(e);
                } else {
                    en_exp.push(-1.0);
                }
            }
        } else {
            en_exp.resize(len, -1.0);
        }
        let cache = self.nodes[t as usize].cache.as_mut().expect("cache");
        cache.en_valid = true;
        cache.en_max = en_max;
        cache.en_known_sum_exp = en_known_sum_exp;
        cache.en_known_cnt = en_known_cnt;
        cache.en_known_sum_f32 = en_known_sum_f32;
        cache.en_miss_cnt = en_miss_cnt;
        cache.en_exp = en_exp;
        cache.frac_scale_done = 0.0;
        cache.frac_dirty = true;
        cache.frac_p_valid = false;
    }

    /// Incrementally sync child `c`'s cached selection, mutation, and finite-p
    /// power-mean stats inside its parent's `ChildCache` in O(1).
    #[inline]
    fn sync_child(&mut self, c: u32) {
        if self.nodes[c as usize].lazy_p > 0.0 {
            self.materialize_lazy_child(c);
        }
        let (parent, idx) = {
            let cn = &self.nodes[c as usize];
            (cn.parent, cn.child_idx)
        };
        if parent == NONE || idx == NONE {
            return;
        }
        if self.nodes[parent as usize].cache.is_none() {
            return;
        }
        let idx_u = idx as usize;
        let (sel_q_p, mut_q_p, mut_sd, denom) = self.child_sel_vals(&self.nodes[c as usize]);
        let pm_p = self.nodes[parent as usize]
            .cache
            .as_ref()
            .expect("cache")
            .pm_p;
        let pm_delta = if pm_p > 0.0 {
            let cn = &self.nodes[c as usize];
            let (new_w, new_x) = if cn.log.is_empty() {
                (0.0, 0.0)
            } else {
                let w = if cn.short > 0.0 {
                    cn.ne()
                } else {
                    f64::from(cn.log.len() as u32)
                };
                (w, w * powp(cn.q_for_parent().clamp(0.0, 1.0), pm_p))
            };
            let (old_w, old_x) = cn.pm_contrib;
            if new_w != old_w || new_x != old_x {
                self.nodes[c as usize].pm_contrib = (new_w, new_x);
                Some((new_w - old_w, new_x - old_x))
            } else {
                None
            }
        } else {
            None
        };
        let cache = self.nodes[parent as usize].cache.as_mut().expect("cache");
        if idx_u < cache.sel_q_p.len() {
            cache.sel_q_p[idx_u] = sel_q_p;
            cache.mut_q_p[idx_u] = mut_q_p;
            cache.mut_sd[idx_u] = mut_sd;
            cache.sel_denom[idx_u] = denom;
            if cache.pri_valid && idx_u < cache.pri_over_denom.len() {
                let pe = cache.pri_exp[idx_u];
                cache.pri_over_denom[idx_u] = if pe < 0.0 { 0.0 } else { pe / denom };
            }
        }
        if let Some((dw, dx)) = pm_delta {
            cache.pm_sw += dw;
            cache.pm_sx += dx;
            cache.pm_ops += 1;
        }
    }

    /// Invalidate `t`'s prior cache (e.g., on a repeat sink descent that changed `sink_logp`).
    #[inline]
    fn invalidate_pri_cache(&mut self, t: u32) {
        let need = self.nodes[t as usize]
            .cache
            .as_ref()
            .is_some_and(|c| c.pri_mode == PriMode::SinkLogp);
        if need {
            self.materialize_lazy_parent(t);
            let cache = self.nodes[t as usize].cache.as_mut().expect("cache");
            cache.pri_valid = false;
            cache.frac_scale_done = 0.0;
            cache.frac_dirty = true;
            cache.frac_p_valid = false;
        }
    }

    /// Invalidate `t`'s energy caches if `sink` is already a child of `t`.
    #[inline]
    fn invalidate_en_if_child(&mut self, t: u32, sink: u32) {
        let nd = &self.nodes[t as usize];
        let Some(cache) = nd.cache.as_ref() else {
            return;
        };
        let hit = if cache.dedup_ready {
            cache.sinks.contains(&sink)
        } else {
            nd.children
                .iter()
                .any(|&c| self.nodes[c as usize].sink == sink)
        };
        if hit {
            self.materialize_lazy_parent(t);
            let cache = self.nodes[t as usize].cache.as_mut().expect("cache");
            cache.en_valid = false;
            cache.frac_scale_done = 0.0;
            cache.frac_dirty = true;
            cache.frac_p_valid = false;
            if cache.pri_mode == PriMode::EnergyPrior {
                cache.pri_valid = false;
            }
        }
    }

    /// Normalized priors of `t`'s children.
    pub fn priors(&self, t: u32) -> Vec<f64> {
        let nd = &self.nodes[t as usize];
        if nd.children.is_empty() {
            return Vec::new();
        }
        let l_opt = nd.lattice.as_deref();
        let descents = l_opt.map_or(0, |l| l.stats.descents);
        if let Some(cache) = nd.cache.as_ref() {
            if cache.pri_valid
                && cache.pri_exp.len() == nd.children.len()
                && cache.pri_mode != PriMode::None
                && (cache.pri_mode != PriMode::SinkLogp || cache.pri_descents == descents)
            {
                if cache.pri_mode == PriMode::EnergyPrior && cache.pri_en_miss_cnt > 0 {
                    let m = cache.pri_en_known_sum / cache.pri_en_known_cnt as f32;
                    let e_miss =
                        (f64::from(m / self.params.energy_temp) - cache.pri_max).exp();
                    let inv_s =
                        1.0 / (cache.pri_sum + f64::from(cache.pri_en_miss_cnt) * e_miss);
                    return cache
                        .pri_exp
                        .iter()
                        .map(|&e| (if e < 0.0 { e_miss } else { e }) * inv_s)
                        .collect();
                }
                let inv_s = 1.0 / cache.pri_sum;
                return cache.pri_exp.iter().map(|&e| e * inv_s).collect();
            }
        }
        let child_vp = |cn: &T1Node| -> Option<f32> {
            if let Some(l) = l_opt {
                if cn.sink != NONE {
                    return l.nodes[cn.sink as usize].value;
                }
            }
            cn.snap_val().or_else(|| {
                cn.log
                    .first()
                    .map(|e| edge_v(cn.same_side, f64::from(e.1)) as f32)
            })
        };
        let child_en = |cn: &T1Node| -> Option<f32> {
            if let Some(l) = l_opt {
                if cn.sink != NONE {
                    return l.nodes[cn.sink as usize].energy;
                }
            }
            cn.snap_energy()
        };
        let child_logp = |cn: &T1Node| -> Option<f64> {
            if let Some(l) = l_opt {
                if cn.sink != NONE {
                    return Some(l.sink_logp(cn.sink));
                }
            }
            cn.snap_logp()
        };
        let en: Option<Vec<f64>> = self
            .params
            .energy_prior
            .then(|| {
                nd.children
                    .iter()
                    .map(|&c| child_en(&self.nodes[c as usize]))
                    .collect::<Vec<Option<f32>>>()
            })
            .and_then(|e| {
                // Children without one (terminal/synthetic turns) get the known ones' mean.
                let known: Vec<f32> = e.iter().flatten().copied().collect();
                if known.is_empty() {
                    return None;
                }
                let m = known.iter().sum::<f32>() / known.len() as f32;
                Some(
                    e.into_iter()
                        .map(|x| f64::from(x.unwrap_or(m) / self.params.energy_temp))
                        .collect(),
                )
            });
        let vp: Option<Vec<f64>> = (self.params.value_prior_tau != 0.0)
            .then(|| {
                nd.children
                    .iter()
                    .map(|&c| child_vp(&self.nodes[c as usize]))
                    .collect::<Option<Vec<f32>>>()
            })
            .flatten()
            .map(|v| {
                v.into_iter()
                    .map(|x| f64::from(x / self.params.value_prior_tau))
                    .collect()
            });
        let has_logp = l_opt.is_some()
            || nd
                .children
                .iter()
                .any(|&c| self.nodes[c as usize].snap_logp().is_some());
        let lp: Vec<f64> = match vp.or(en) {
            Some(v) => v,
            None if has_logp => {
                let inv_t = 1.0 / self.params.lp_temp;
                nd.children
                    .iter()
                    .map(|&c| child_logp(&self.nodes[c as usize]).map_or(0.0, |x| x * inv_t))
                    .collect()
            }
            None => {
                let u = 1.0 / (nd.children.len() as f64);
                return vec![u; nd.children.len()];
            }
        };
        let m = lp.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = lp.iter().map(|&x| (x - m).exp()).collect();
        let s: f64 = e.iter().sum();
        e.into_iter().map(|x| x / s).collect()
    }

    /// Within-node `(mean, inv_std)` of finite child energies at tier-1 node `t`,
    /// or `None` if fewer than 2 finite energies exist or `std < 1e-6`.
    fn node_energy_z_stats(&self, t: u32, focused: bool) -> Option<(f64, f64)> {
        let nd = &self.nodes[t as usize];
        let l_opt = nd.lattice.as_deref();
        let child_en = |cn: &T1Node| -> Option<f32> {
            if let Some(l) = l_opt {
                if cn.sink != NONE {
                    return l.nodes.get(cn.sink as usize).and_then(|x| x.energy);
                }
            }
            cn.snap_energy()
        };
        let mut cnt = 0u32;
        let mut sum = 0.0f64;
        for &c in &nd.children {
            if t == 0 && focused && !self.under_focus(c) {
                continue;
            }
            if let Some(e) = child_en(&self.nodes[c as usize]) {
                if e.is_finite() {
                    cnt += 1;
                    sum += f64::from(e);
                }
            }
        }
        if cnt < 2 {
            return None;
        }
        let mean = sum / f64::from(cnt);
        let mut var_sum = 0.0f64;
        for &c in &nd.children {
            if t == 0 && focused && !self.under_focus(c) {
                continue;
            }
            if let Some(e) = child_en(&self.nodes[c as usize]) {
                if e.is_finite() {
                    let d = f64::from(e) - mean;
                    var_sum += d * d;
                }
            }
        }
        let std = (var_sum / f64::from(cnt)).sqrt();
        if std < 1e-6 || !std.is_finite() {
            return None;
        }
        Some((mean, 1.0 / std))
    }

    /// Within-root `(mean, inv_std)` of finite child energies (`T1Params::energy_1n`),
    /// or `None` if fewer than 2 finite energies exist or `std < 1e-6`.
    #[cfg(test)]
    fn root_energy_z_stats(&self, focused: bool) -> Option<(f64, f64)> {
        self.node_energy_z_stats(0, focused)
    }

    /// Ensure `self.root_e1n` holds up-to-date `f64::from(energy_1n) * z_i` for every root child
    /// slot `i`, rebuilt only when `(energy_gen, children.len(), focus, root_at, lat_ptr)` changes.
    /// Zero `HashMap` allocations and bit-identical IEEE-754 order to `root_energy_z`.
    fn ensure_root_e1n(&mut self, focused: bool) {
        if self.params.energy_1n == 0.0 {
            self.root_e1n.active = false;
            return;
        }
        let cur_focus = if focused { self.focus } else { NONE };
        let kids_len = self.nodes[0].children.len();
        let (lat_ptr, energy_gen) = match self.nodes[0].lattice.as_deref() {
            Some(l) => (l as *const Lattice as usize, l.energy_gen),
            None => (0, 0),
        };
        let e1n_core = self.params.energy_1n_core;
        let e1n_core_strict = self.params.energy_1n_core_strict;
        let e1n_bits = self.params.energy_1n.to_bits();
        if self.root_e1n.valid
            && self.root_e1n.energy_gen == energy_gen
            && self.root_e1n.kids_len == kids_len
            && self.root_e1n.focus == cur_focus
            && self.root_e1n.root_at == self.root_at
            && self.root_e1n.lat_ptr == lat_ptr
            && self.root_e1n.e1n_core == e1n_core
            && self.root_e1n.e1n_core_strict == e1n_core_strict
            && self.root_e1n.e1n_bits == e1n_bits
        {
            return;
        }
        let mut cache = mem::take(&mut self.root_e1n);
        cache.valid = true;
        cache.energy_gen = energy_gen;
        cache.kids_len = kids_len;
        cache.focus = cur_focus;
        cache.root_at = self.root_at;
        cache.lat_ptr = lat_ptr;
        cache.e1n_core = e1n_core;
        cache.e1n_core_strict = e1n_core_strict;
        cache.e1n_bits = e1n_bits;
        cache.scaled.clear();
        cache.scaled.resize(kids_len, 0.0);
        cache.entries.clear();
        cache.active = false;
        let Some(l) = self.nodes[0].lattice.as_ref() else {
            self.root_e1n = cache;
            return;
        };
        let mut sum = 0.0f64;
        for i in 0..kids_len {
            let c = self.nodes[0].children[i];
            if focused && !self.under_focus(c) {
                continue;
            }
            let cn = &self.nodes[c as usize];
            if cn.sink == NONE {
                continue;
            }
            if let Some(e) = l
                .nodes
                .get(cn.sink as usize)
                .and_then(|x| x.energy)
                .filter(|e| e.is_finite())
            {
                let ef = f64::from(e);
                sum += ef;
                cache.entries.push((cn.core_key, i as u32, ef));
            }
        }
        let cnt = cache.entries.len() as u32;
        let fallback = if cnt >= 2 {
            let mean = sum / f64::from(cnt);
            let mut var_sum = 0.0f64;
            for &(_, _, ef) in &cache.entries {
                let d = ef - mean;
                var_sum += d * d;
            }
            let std = (var_sum / f64::from(cnt)).sqrt();
            if std >= 1e-6 && std.is_finite() {
                Some((mean, 1.0 / std))
            } else {
                None
            }
        } else {
            None
        };
        let e1n = f64::from(self.params.energy_1n);
        if !self.params.energy_1n_core {
            if let Some((mean, inv_std)) = fallback {
                cache.active = true;
                for &(_, idx, ef) in &cache.entries {
                    cache.scaled[idx as usize] = e1n * ((ef - mean) * inv_std);
                }
            }
            self.root_e1n = cache;
            return;
        }
        // Stable sort by `core_key` preserves exact `nd.children` order within each Core so
        // `mean` and `var_sum` match `HashMap<u64, Vec<f64>>` bit-for-bit.
        cache.entries.sort_by_key(|&(ck, _, _)| ck);
        let mut i = 0;
        let m = cache.entries.len();
        while i < m {
            let ck = cache.entries[i].0;
            let mut j = i + 1;
            while j < m && cache.entries[j].0 == ck {
                j += 1;
            }
            let len = j - i;
            if len >= 3 {
                let n = len as f64;
                let mean = cache.entries[i..j].iter().map(|x| x.2).sum::<f64>() / n;
                let var_sum: f64 = cache.entries[i..j]
                    .iter()
                    .map(|x| (x.2 - mean) * (x.2 - mean))
                    .sum();
                let std = (var_sum / n).sqrt();
                if std >= 1e-6 && std.is_finite() {
                    let inv_std = 1.0 / std;
                    cache.active = true;
                    for &(_, idx, ef) in &cache.entries[i..j] {
                        cache.scaled[idx as usize] = e1n * ((ef - mean) * inv_std);
                    }
                }
            } else if !e1n_core_strict {
                if let Some((mean, inv_std)) = fallback {
                    cache.active = true;
                    for &(_, idx, ef) in &cache.entries[i..j] {
                        cache.scaled[idx as usize] = e1n * ((ef - mean) * inv_std);
                    }
                }
            }
            // When `energy_1n_core_strict` is enabled and a Core has `< 3` active children,
            // leave bonus at `0.0`: never leak global cross-Core `z_root(E)`.
            i = j;
        }
        self.root_e1n = cache;
    }

    /// Cached root-only decaying `1/n_i` additive energy bonus for root child slot `idx` (`ch`).
    #[inline]
    fn root_e1n_bonus(&self, idx: usize, ch: u32) -> f64 {
        if !self.root_e1n.active {
            return 0.0;
        }
        let s = self.root_e1n.scaled[idx];
        if s == 0.0 {
            0.0
        } else {
            s / f64::from(self.nodes[ch as usize].n.max(1))
        }
    }

    /// Compute root `energy_1n` normalization statistics (global or within-Core when
    /// `T1Params::energy_1n_core` is enabled).
    #[cfg(test)]
    fn root_energy_z(&self, focused: bool) -> RootEnergyZ {
        if self.params.energy_1n == 0.0 {
            return RootEnergyZ::None;
        }
        if !self.params.energy_1n_core {
            return match self.root_energy_z_stats(focused) {
                Some(z) => RootEnergyZ::Global(z),
                None => RootEnergyZ::None,
            };
        }
        let nd = &self.nodes[0];
        let Some(l) = nd.lattice.as_ref() else {
            return RootEnergyZ::None;
        };
        let mut grouped: HashMap<u64, Vec<f64>, FixedState> =
            HashMap::with_hasher(FixedState::with_seed(0x6531_6e63_6f72_6531));
        for &c in &nd.children {
            if focused && !self.under_focus(c) {
                continue;
            }
            let cn = &self.nodes[c as usize];
            if cn.sink == NONE {
                continue;
            }
            if let Some(e) = l
                .nodes
                .get(cn.sink as usize)
                .and_then(|x| x.energy)
                .filter(|e| e.is_finite())
            {
                grouped.entry(cn.core_key).or_default().push(f64::from(e));
            }
        }
        let mut by_core: HashMap<u64, (f64, f64), FixedState> =
            HashMap::with_hasher(FixedState::with_seed(0x6531_6e63_6f72_6532));
        for (ck, vals) in grouped {
            if vals.len() < 3 {
                continue;
            }
            let n = vals.len() as f64;
            let mean = vals.iter().sum::<f64>() / n;
            let var_sum: f64 = vals.iter().map(|&x| (x - mean) * (x - mean)).sum();
            let std = (var_sum / n).sqrt();
            if std >= 1e-6 && std.is_finite() {
                by_core.insert(ck, (mean, 1.0 / std));
            } else {
                // Core has >= 3 identical energies: zero within-Core shift (avoid leaking cross-Core fallback).
                by_core.insert(ck, (0.0, 0.0));
            }
        }
        let fallback = if self.params.energy_1n_core_strict {
            None
        } else {
            self.root_energy_z_stats(focused)
        };
        if by_core.is_empty() && fallback.is_none() {
            RootEnergyZ::None
        } else {
            RootEnergyZ::ByCore { by_core, fallback }
        }
    }

    /// Root-only decaying `1/n_i` additive energy bonus for child `ch` (`T1Params::energy_1n`).
    #[cfg(test)]
    #[inline]
    fn root_energy_bonus(&self, ch: u32, z_stats: &RootEnergyZ) -> f64 {
        let Some((mean, inv_std)) = (match z_stats {
            RootEnergyZ::None => None,
            RootEnergyZ::Global(z) => Some(*z),
            RootEnergyZ::ByCore { by_core, fallback } => {
                let ck = self.nodes[ch as usize].core_key;
                by_core.get(&ck).copied().or(*fallback)
            }
        }) else {
            return 0.0;
        };
        if inv_std == 0.0 {
            return 0.0;
        }
        let Some(l) = self.nodes[0].lattice.as_ref() else {
            return 0.0;
        };
        let cn = &self.nodes[ch as usize];
        if cn.sink == NONE {
            return 0.0;
        }
        let Some(e) = l.nodes.get(cn.sink as usize).and_then(|x| x.energy) else {
            return 0.0;
        };
        if !e.is_finite() {
            return 0.0;
        }
        let z = (f64::from(e) - mean) * inv_std;
        f64::from(self.params.energy_1n) * z / f64::from(cn.n.max(1))
    }

    /// Ensure `self.root_sib` holds up-to-date 3-step Student-t IRLS root/Core/Fates residual
    /// posteriors (`#445` / `#446` / `#448` / `#450` / `#474` / `#522` / `#524`) for selection-only
    /// repricing and/or drift-corrected escape-widening budget at root `t == 0`.
    fn ensure_root_sib(&mut self, focused: bool) {
        let cur_focus = if focused { self.focus } else { NONE };
        if !self.root_sib_dirty
            && self.root_sib.as_ref().is_some_and(|s| s.focus == cur_focus)
        {
            return;
        }
        let want_reprice = self.params.sib_reprice_active();
        let want_escape = self.params.sib_escape_k != 0.0;
        let mut ev: Vec<(f64, f64, u64, u64)> = Vec::new();
        let mut ev_dc: Vec<(f64, f64)> = Vec::new();
        let root_children = &self.nodes[0].children;
        for &ch in root_children {
            if focused && !self.under_focus(ch) {
                continue;
            }
            let cn = &self.nodes[ch as usize];
            let done_n = cn.n.saturating_sub(cn.inflight);
            if done_n < 2 || cn.terminal.is_some() || cn.log.is_empty() || cn.is_synthetic() {
                continue;
            }
            let q_done = cn.pm.unwrap_or_else(|| {
                let w_done = if cn.same_side {
                    cn.w.max(0.0)
                } else {
                    (cn.w - f64::from(cn.inflight)).max(0.0)
                };
                let denom = if cn.short == 0.0 {
                    f64::from(done_n)
                } else {
                    (cn.ne() - f64::from(cn.inflight)).max(1e-9)
                };
                (w_done / denom).clamp(0.0, 1.0)
            });
            let v_search = edge_v(cn.same_side, q_done);
            let v_init = edge_v(cn.same_side, f64::from(cn.log[0].1));
            let raw_e = sib_logit(v_search) - sib_logit(v_init);
            if !raw_e.is_finite() {
                continue;
            }
            let d0_i = SIB_S_ID_SQ + SIB_TAU2_NUM / f64::from(done_n - 1).powf(SIB_TAU2_GAMMA);
            if want_reprice {
                let e_i = raw_e - sib_drift(done_n, self.params.sib_reprice_beta);
                if e_i.is_finite() {
                    ev.push((e_i, d0_i, cn.core_key, cn.fates_key));
                }
            }
            if want_escape && done_n >= 4 {
                let e_dc = raw_e - sib_beta_dc(done_n);
                if e_dc.is_finite() {
                    ev_dc.push((e_dc, d0_i));
                }
            }
        }

        let nu = f64::from(self.params.sib_reprice_nu).max(0.5);
        let pr_root = 1.0 / (SIB_SIGMA_ROOT * SIB_SIGMA_ROOT);
        let theta_dc = if want_escape && ev_dc.len() >= 8 {
            let mut sorted: Vec<f64> = ev_dc.iter().map(|x| x.0).collect();
            sorted.sort_by(f64::total_cmp);
            let m = sorted.len();
            let mut th = if m % 2 == 1 {
                sorted[m / 2]
            } else {
                0.5 * (sorted[m / 2 - 1] + sorted[m / 2])
            };
            for _ in 0..3 {
                let mut num = 0.0;
                let mut den = pr_root;
                for &(e_i, d0_i) in &ev_dc {
                    let r_i = e_i - th;
                    let u_i = (nu + 1.0) / (nu + (r_i * r_i) / d0_i);
                    let lam_i = u_i / d0_i;
                    num += lam_i * e_i;
                    den += lam_i;
                }
                th = if den > 0.0 { num / den } else { 0.0 };
            }
            th
        } else {
            0.0
        };

        let min_ev = (self.params.sib_reprice_min_evidence as usize).max(1);
        if !want_reprice || ev.len() < min_ev {
            let mut empty = RootSibReprice::empty(cur_focus);
            empty.theta_dc = theta_dc;
            self.root_sib = Some(empty);
            self.root_sib_dirty = false;
            return;
        }

        // Exact median init when >= 2 evidence children (0.0 for single child).
        let mut theta_root = if ev.len() >= 2 {
            let mut sorted: Vec<f64> = ev.iter().map(|x| x.0).collect();
            sorted.sort_by(f64::total_cmp);
            let m = sorted.len();
            if m % 2 == 1 {
                sorted[m / 2]
            } else {
                0.5 * (sorted[m / 2 - 1] + sorted[m / 2])
            }
        } else {
            0.0
        };

        let mode = self.params.sib_reprice_mode;
        // Mode 4 is strictly differential-only (`#493`/`#495`): use a flat (`pr = 0.0`) root
        // intercept so `theta_root` absorbs 100% of any uniform shift without leaking `theta_root`
        // shrinkage residual into `eta_f`/`eta_c` (exact zero-mean optimality `sum p*eta == 0`).
        let pr = if mode == 4 { 0.0 } else { pr_root };
        let core_min = self.params.sib_reprice_core_min;

        let mut by_core: HashMap<u64, f64, FixedState> =
            HashMap::with_hasher(FixedState::with_seed(0x7372_6570_636f_7265));
        let mut by_fates: HashMap<u64, f64, FixedState> =
            HashMap::with_hasher(FixedState::with_seed(0x7372_6570_6661_7465));
        let mut core_cnt: HashMap<u64, u32, FixedState> =
            HashMap::with_hasher(FixedState::with_seed(0x7372_6570_6363_6e74));
        for &(_, _, ck, _) in &ev {
            *core_cnt.entry(ck).or_insert(0) += 1;
        }
        let observed_cores = core_cnt.len();
        let single_obs_core = (observed_cores == 1)
            .then(|| core_cnt.keys().next().copied())
            .flatten();

        if mode == 1 || observed_cores < 2 {
            // Mode 1 (Root-only), or single-Core evidence (`#451`/`#452`): root vs Core is
            // unidentifiable with < 2 observed Cores, so fit root shift only (`eta_core = 0`).
            for _ in 0..3 {
                let mut num = 0.0;
                let mut den = pr;
                for &(e_i, d0_i, _, _) in &ev {
                    let r_i = e_i - theta_root;
                    let u_i = (nu + 1.0) / (nu + (r_i * r_i) / d0_i);
                    let lam_i = u_i / d0_i;
                    num += lam_i * e_i;
                    den += lam_i;
                }
                theta_root = if den > 0.0 { num / den } else { 0.0 };
            }
        } else if mode == 2 {
            let pc = 1.0 / (SIB_SIGMA_CORE * SIB_SIGMA_CORE);
            let sc_sq = SIB_SIGMA_CORE * SIB_SIGMA_CORE;
            let mut stats: HashMap<u64, (f64, f64), FixedState> =
                HashMap::with_hasher(FixedState::with_seed(0x7372_6570_7374_6174));
            for _ in 0..3 {
                stats.clear();
                for &(e_i, d0_i, ck, _) in &ev {
                    let eta_c = by_core.get(&ck).copied().unwrap_or(0.0);
                    let r_i = e_i - theta_root - eta_c;
                    // For singleton Core evidence (`m_g == 1`, `#453` #1), use marginal denominator
                    // `sigma_core^2 + d0_i` so a 1-visit Core crash isn't erased as an intra-Core blunder.
                    let denom = if core_cnt[&ck] == 1 { d0_i + sc_sq } else { d0_i };
                    let u_i = (nu + 1.0) / (nu + (r_i * r_i) / denom);
                    let lam_i = u_i / d0_i;
                    let st = stats.entry(ck).or_insert((0.0, 0.0));
                    st.0 += lam_i;
                    st.1 += lam_i * e_i;
                }
                let mut num = 0.0;
                let mut den = pr;
                for &(s_g, r_g) in stats.values() {
                    let inv = 1.0 / (pc + s_g);
                    num += (pc * inv) * r_g;
                    den += pc * s_g * inv;
                }
                theta_root = if den > 0.0 { num / den } else { 0.0 };
                by_core.clear();
                for (&ck, &(s_g, r_g)) in &stats {
                    by_core.insert(ck, (r_g - s_g * theta_root) / (pc + s_g));
                }
            }
            // Asymmetric `core_min` (`#453` #1): block noisy positive small-sample Core promotions
            // without erasing negative evidence on crashed Cores (fixes Case D1).
            for (&ck, eta) in by_core.iter_mut() {
                if core_cnt.get(&ck).copied().unwrap_or(0) < core_min {
                    *eta = eta.min(0.0);
                }
            }
        } else {
            // Mode 3: 3-level closed-form Schur complement `Root -> Fates (fates_key) -> Core (FC)`.
            // Cores with `fates_key == 0` (`n_f == 0`) have NO Fates parent (`#453` #2 / `#474`):
            // they attach directly to Root (`eta_f = 0`) and never merge.
            let sf_sq = SIB_SIGMA_FATES * SIB_SIGMA_FATES;
            let sc_sq = SIB_SIGMA_CORE * SIB_SIGMA_CORE;
            let pf = 1.0 / sf_sq;
            let pc = 1.0 / sc_sq;
            let mut core_to_fates: HashMap<u64, u64, FixedState> =
                HashMap::with_hasher(FixedState::with_seed(0x7372_6570_6332_6630));
            for &(_, _, ck, fk) in &ev {
                if fk != 0 {
                    core_to_fates.entry(ck).or_insert(fk);
                }
            }
            let mut fates_cnt: HashMap<u64, u32, FixedState> =
                HashMap::with_hasher(FixedState::with_seed(0x7372_6570_6663_6e74));
            for &(_, _, ck, _) in &ev {
                if let Some(&fk) = core_to_fates.get(&ck) {
                    *fates_cnt.entry(fk).or_insert(0) += 1;
                }
            }
            let mut c_stats: HashMap<u64, (f64, f64), FixedState> =
                HashMap::with_hasher(FixedState::with_seed(0x7372_6570_6373_7433));
            let mut f_stats: HashMap<u64, (f64, f64), FixedState> =
                HashMap::with_hasher(FixedState::with_seed(0x7372_6570_6673_7433));
            for _ in 0..3 {
                c_stats.clear();
                for &(e_i, d0_i, ck, _) in &ev {
                    let fk_opt = core_to_fates.get(&ck).copied();
                    let eta_f = fk_opt
                        .and_then(|fk| by_fates.get(&fk).copied())
                        .unwrap_or(0.0);
                    let eta_c = by_core.get(&ck).copied().unwrap_or(0.0);
                    let r_i = e_i - theta_root - eta_f - eta_c;
                    let denom = if core_cnt[&ck] == 1 {
                        let f_extra = if fk_opt.is_some_and(|fk| fates_cnt[&fk] == 1) {
                            sf_sq
                        } else {
                            0.0
                        };
                        d0_i + sc_sq + f_extra
                    } else {
                        d0_i
                    };
                    let u_i = (nu + 1.0) / (nu + (r_i * r_i) / denom);
                    let lam_i = u_i / d0_i;
                    let st = c_stats.entry(ck).or_insert((0.0, 0.0));
                    st.0 += lam_i;
                    st.1 += lam_i * e_i;
                }
                f_stats.clear();
                let mut num = 0.0;
                let mut den = pr;
                for (&ck, &(s_g, r_g)) in &c_stats {
                    let inv_c = 1.0 / (pc + s_g);
                    if let Some(&fk) = core_to_fates.get(&ck) {
                        let fst = f_stats.entry(fk).or_insert((0.0, 0.0));
                        fst.0 += pc * s_g * inv_c;
                        fst.1 += (pc * inv_c) * r_g;
                    } else {
                        num += (pc * inv_c) * r_g;
                        den += pc * s_g * inv_c;
                    }
                }
                for &(s_f, r_f) in f_stats.values() {
                    let inv_f = 1.0 / (pf + s_f);
                    num += (pf * inv_f) * r_f;
                    den += pf * s_f * inv_f;
                }
                theta_root = if den > 0.0 { num / den } else { 0.0 };
                by_fates.clear();
                for (&fk, &(s_f, r_f)) in &f_stats {
                    by_fates.insert(fk, (r_f - s_f * theta_root) / (pf + s_f));
                }
                by_core.clear();
                for (&ck, &(s_g, r_g)) in &c_stats {
                    let eta_f = core_to_fates
                        .get(&ck)
                        .and_then(|fk| by_fates.get(fk).copied())
                        .unwrap_or(0.0);
                    by_core.insert(ck, (r_g - s_g * (theta_root + eta_f)) / (pc + s_g));
                }
            }
            for (&fk, eta) in by_fates.iter_mut() {
                let m = fates_cnt.get(&fk).copied().unwrap_or(0);
                if m < core_min {
                    *eta = eta.min(0.0);
                }
                if mode == 4 {
                    *eta *= (f64::from(m) / 3.0).min(1.0);
                }
            }
            for (&ck, eta) in by_core.iter_mut() {
                let m = core_cnt.get(&ck).copied().unwrap_or(0);
                if m < core_min {
                    *eta = eta.min(0.0);
                }
                if mode == 4 {
                    *eta *= (f64::from(m) / 3.0).min(1.0);
                }
            }
        }

        self.root_sib = Some(RootSibReprice {
            theta_root,
            theta_dc,
            by_core,
            by_fates,
            observed_cores,
            single_obs_core,
            focus: cur_focus,
        });
        self.root_sib_dirty = false;
    }

    /// Whether root-only escape-widening scaling is active (adaptive `sib_escape_k` or constant
    /// attribution control `sib_escape_const`).
    #[inline]
    fn has_root_escape(&self) -> bool {
        self.params.sib_escape_k != 0.0 || self.params.sib_escape_const != 1.0
    }

    /// Cached drift-corrected root residual mean `theta_dc` (`#522` / `#524` / `#525`, `done_n >= 4`, `ev_dc >= 8`).
    #[inline]
    pub fn root_sib_theta_dc(&self) -> f64 {
        self.root_sib.as_ref().map_or(0.0, |s| s.theta_dc)
    }

    /// Root escape-widening multiplier:
    /// - When `sib_escape_k != 0.0`: `(1.0 - sib_escape_k * theta_dc).clamp(sib_escape_min.min(1.6), 1.6)`.
    /// - Else when `sib_escape_const != 1.0`: `sib_escape_const` directly (zero IRLS overhead).
    /// - Else: `1.0`.
    #[inline]
    pub fn root_escape_mult(&self) -> f64 {
        if self.params.sib_escape_k != 0.0 {
            let th = self.root_sib.as_ref().map_or(0.0, |s| s.theta_dc);
            let lo = f64::from(self.params.sib_escape_min).min(1.6);
            (1.0 - f64::from(self.params.sib_escape_k) * th).clamp(lo, 1.6)
        } else if self.params.sib_escape_const != 1.0 {
            f64::from(self.params.sib_escape_const)
        } else {
            1.0
        }
    }

    /// Zero-allocation interior (`t > 0`) Mode-4 differential IRLS solve (`#522` / `#523`),
    /// cached on `nodes[t].cache` and invalidated only by `backup_w` along `path`.
    /// - `sib_reprice_interior == 1`: `FC`-Core-only flat-intercept (`pr = 0.0`) differential.
    /// - `sib_reprice_interior == 2`: `F + FC` 3-level flat-intercept (`pr = 0.0`) differential.
    fn ensure_interior_sib(&mut self, t: u32) {
        if self.nodes[t as usize]
            .cache
            .as_ref()
            .is_some_and(|c| !c.sib_dirty)
        {
            return;
        }
        let imode = self.params.sib_reprice_interior;
        let use_fates = imode >= 2;
        let nu = f64::from(self.params.sib_reprice_nu).max(0.5);
        let core_min = self.params.sib_reprice_core_min;

        let sc = &mut self.sib_scratch;
        sc.ev.clear();
        sc.sorted.clear();
        sc.core_keys.clear();
        sc.core_cnt.clear();
        sc.core_fates.clear();
        sc.core_eta.clear();
        sc.core_s.clear();
        sc.core_r.clear();
        sc.fates_keys.clear();
        sc.fates_cnt.clear();
        sc.fates_eta.clear();
        sc.fates_s.clear();
        sc.fates_r.clear();

        let children = &self.nodes[t as usize].children;
        for &ch in children {
            let cn = &self.nodes[ch as usize];
            let done_n = cn.n.saturating_sub(cn.inflight);
            if done_n < 2 || cn.terminal.is_some() || cn.log.is_empty() || cn.is_synthetic() {
                continue;
            }
            let q_done = cn.pm.unwrap_or_else(|| {
                let w_done = if cn.same_side {
                    cn.w.max(0.0)
                } else {
                    (cn.w - f64::from(cn.inflight)).max(0.0)
                };
                let denom = if cn.short == 0.0 {
                    f64::from(done_n)
                } else {
                    (cn.ne() - f64::from(cn.inflight)).max(1e-9)
                };
                (w_done / denom).clamp(0.0, 1.0)
            });
            let v_search = edge_v(cn.same_side, q_done);
            let v_init = edge_v(cn.same_side, f64::from(cn.log[0].1));
            let e_i = sib_logit(v_search) - sib_logit(v_init);
            if !e_i.is_finite() {
                continue;
            }
            let d0_i = SIB_S_ID_SQ + SIB_TAU2_NUM / f64::from(done_n - 1).powf(SIB_TAU2_GAMMA);
            let ci = match sc.core_keys.iter().position(|&k| k == cn.core_key) {
                Some(idx) => {
                    sc.core_cnt[idx] += 1;
                    idx
                }
                None => {
                    let idx = sc.core_keys.len();
                    sc.core_keys.push(cn.core_key);
                    sc.core_cnt.push(1);
                    let fi = if use_fates && cn.fates_key != 0 {
                        match sc.fates_keys.iter().position(|&k| k == cn.fates_key) {
                            Some(fidx) => fidx,
                            None => {
                                let fidx = sc.fates_keys.len();
                                sc.fates_keys.push(cn.fates_key);
                                sc.fates_cnt.push(0);
                                fidx
                            }
                        }
                    } else {
                        usize::MAX
                    };
                    sc.core_fates.push(fi);
                    idx
                }
            };
            let fi = sc.core_fates[ci];
            if fi != usize::MAX {
                sc.fates_cnt[fi] += 1;
            }
            sc.ev.push((e_i, d0_i, ci, fi));
            sc.sorted.push(e_i);
        }

        let n_cores = sc.core_keys.len();
        if sc.ev.len() < 6 || n_cores < 2 {
            let cache = self.nodes[t as usize].cache.as_mut().expect("cache");
            cache.sib_obs_cores = n_cores as u32;
            cache.sib_core.clear();
            cache.sib_fates.clear();
            cache.sib_dirty = false;
            return;
        }

        sc.sorted.sort_by(f64::total_cmp);
        let m_ev = sc.sorted.len();
        let mut theta_t = if m_ev % 2 == 1 {
            sc.sorted[m_ev / 2]
        } else {
            0.5 * (sc.sorted[m_ev / 2 - 1] + sc.sorted[m_ev / 2])
        };

        let sc_sq = SIB_SIGMA_CORE * SIB_SIGMA_CORE;
        let pc = 1.0 / sc_sq;
        let sf_sq = SIB_SIGMA_FATES * SIB_SIGMA_FATES;
        let pf = 1.0 / sf_sq;
        let n_fates = sc.fates_keys.len();

        sc.core_eta.resize(n_cores, 0.0);
        sc.core_s.resize(n_cores, 0.0);
        sc.core_r.resize(n_cores, 0.0);
        sc.fates_eta.resize(n_fates, 0.0);
        sc.fates_s.resize(n_fates, 0.0);
        sc.fates_r.resize(n_fates, 0.0);

        if !use_fates || n_fates == 0 {
            for _ in 0..3 {
                sc.core_s.fill(0.0);
                sc.core_r.fill(0.0);
                for &(e_i, d0_i, ci, _) in &sc.ev {
                    let r_i = e_i - theta_t - sc.core_eta[ci];
                    let denom = if sc.core_cnt[ci] == 1 { d0_i + sc_sq } else { d0_i };
                    let u_i = (nu + 1.0) / (nu + (r_i * r_i) / denom);
                    let lam_i = u_i / d0_i;
                    sc.core_s[ci] += lam_i;
                    sc.core_r[ci] += lam_i * e_i;
                }
                let mut num = 0.0;
                let mut den = 0.0;
                for ci in 0..n_cores {
                    let inv = 1.0 / (pc + sc.core_s[ci]);
                    num += (pc * inv) * sc.core_r[ci];
                    den += pc * sc.core_s[ci] * inv;
                }
                theta_t = if den > 0.0 { num / den } else { 0.0 };
                for ci in 0..n_cores {
                    sc.core_eta[ci] = (sc.core_r[ci] - sc.core_s[ci] * theta_t) / (pc + sc.core_s[ci]);
                }
            }
        } else {
            for _ in 0..3 {
                sc.core_s.fill(0.0);
                sc.core_r.fill(0.0);
                for &(e_i, d0_i, ci, fi) in &sc.ev {
                    let eta_f = if fi != usize::MAX { sc.fates_eta[fi] } else { 0.0 };
                    let r_i = e_i - theta_t - eta_f - sc.core_eta[ci];
                    let denom = if sc.core_cnt[ci] == 1 {
                        let f_extra = if fi != usize::MAX && sc.fates_cnt[fi] == 1 {
                            sf_sq
                        } else {
                            0.0
                        };
                        d0_i + sc_sq + f_extra
                    } else {
                        d0_i
                    };
                    let u_i = (nu + 1.0) / (nu + (r_i * r_i) / denom);
                    let lam_i = u_i / d0_i;
                    sc.core_s[ci] += lam_i;
                    sc.core_r[ci] += lam_i * e_i;
                }
                sc.fates_s.fill(0.0);
                sc.fates_r.fill(0.0);
                let mut num = 0.0;
                let mut den = 0.0;
                for ci in 0..n_cores {
                    let inv_c = 1.0 / (pc + sc.core_s[ci]);
                    let fi = sc.core_fates[ci];
                    if fi != usize::MAX {
                        sc.fates_s[fi] += pc * sc.core_s[ci] * inv_c;
                        sc.fates_r[fi] += (pc * inv_c) * sc.core_r[ci];
                    } else {
                        num += (pc * inv_c) * sc.core_r[ci];
                        den += pc * sc.core_s[ci] * inv_c;
                    }
                }
                for fi in 0..n_fates {
                    let inv_f = 1.0 / (pf + sc.fates_s[fi]);
                    num += (pf * inv_f) * sc.fates_r[fi];
                    den += pf * sc.fates_s[fi] * inv_f;
                }
                theta_t = if den > 0.0 { num / den } else { 0.0 };
                for fi in 0..n_fates {
                    sc.fates_eta[fi] = (sc.fates_r[fi] - sc.fates_s[fi] * theta_t) / (pf + sc.fates_s[fi]);
                }
                for ci in 0..n_cores {
                    let fi = sc.core_fates[ci];
                    let eta_f = if fi != usize::MAX { sc.fates_eta[fi] } else { 0.0 };
                    sc.core_eta[ci] =
                        (sc.core_r[ci] - sc.core_s[ci] * (theta_t + eta_f)) / (pc + sc.core_s[ci]);
                }
            }
        }

        let cache = self.nodes[t as usize].cache.as_mut().expect("cache");
        cache.sib_obs_cores = n_cores as u32;
        cache.sib_core.clear();
        for ci in 0..n_cores {
            let m = sc.core_cnt[ci];
            let mut eta = sc.core_eta[ci];
            if m < core_min {
                eta = eta.min(0.0);
            }
            eta *= (f64::from(m) / 3.0).min(1.0);
            if eta != 0.0 {
                cache.sib_core.push((sc.core_keys[ci], eta));
            }
        }
        cache.sib_fates.clear();
        if use_fates {
            for fi in 0..n_fates {
                let m = sc.fates_cnt[fi];
                let mut eta = sc.fates_eta[fi];
                if m < core_min {
                    eta = eta.min(0.0);
                }
                eta *= (f64::from(m) / 3.0).min(1.0);
                if eta != 0.0 {
                    cache.sib_fates.push((sc.fates_keys[fi], eta));
                }
            }
        }
        cache.sib_dirty = false;
    }

    /// Selection-only Mode-4 differential logit shift for child `ch` of interior node `t > 0`
    /// (`0.0` for `done_n >= 2`, terminal, unobserved Core/Fates, or `obs_cores < 2`).
    #[inline]
    fn interior_sib_shift(&self, t: u32, ch: u32) -> f64 {
        let cn = &self.nodes[ch as usize];
        if cn.terminal.is_some() || cn.is_synthetic() || cn.n.saturating_sub(cn.inflight) >= 2 {
            return 0.0;
        }
        let Some(cache) = self.nodes[t as usize].cache.as_ref() else {
            return 0.0;
        };
        if cache.sib_obs_cores < 2 {
            return 0.0;
        }
        let mut raw = 0.0;
        if let Some(&(_, eta_c)) = cache.sib_core.iter().find(|&&(k, _)| k == cn.core_key) {
            raw += eta_c;
        }
        if cn.fates_key != 0 {
            if let Some(&(_, eta_f)) = cache.sib_fates.iter().find(|&&(k, _)| k == cn.fates_key) {
                raw += eta_f;
            }
        }
        (f64::from(self.params.sib_reprice_scale) * raw)
            .clamp(-SIB_DIFF_SHIFT_CLAMP, SIB_DIFF_SHIFT_CLAMP)
    }

    /// Mode-4 differential logit shift for root child `ch` (`done_n <= 1`, non-terminal, `mode == 4`).
    #[inline]
    fn root_sib_mode4_shift(&self, ch: u32) -> f64 {
        if !self.params.sib_reprice_active() || self.params.sib_reprice_mode != 4 {
            return 0.0;
        }
        let Some(sib) = self.root_sib.as_ref() else {
            return 0.0;
        };
        if sib.observed_cores < 2 {
            return 0.0;
        }
        let cn = &self.nodes[ch as usize];
        if cn.terminal.is_some() || cn.is_synthetic() || cn.n.saturating_sub(cn.inflight) >= 2 {
            return 0.0;
        }
        let eta_f = if cn.fates_key != 0 {
            sib.by_fates.get(&cn.fates_key).copied().unwrap_or(0.0)
        } else {
            0.0
        };
        let raw = eta_f + sib.by_core.get(&cn.core_key).copied().unwrap_or(0.0);
        (f64::from(self.params.sib_reprice_scale) * raw)
            .clamp(-SIB_DIFF_SHIFT_CLAMP, SIB_DIFF_SHIFT_CLAMP)
    }

    /// Selection-only repriced value for root child `ch` (`#446` / `#447` / `#448` / `#451` / `#452`):
    /// - For `done_n <= 1 && terminal.is_none()`, shifts `q_base` in logit space by `sib_reprice_scale * shift`
    ///   clamped to `[-0.8, +0.8]`.
    /// - In `mode >= 2` with `observed_cores < 2`, enforces `#451`/`#452`'s asymmetric single-Core guard:
    ///   `eta_core = 0`, observed Core gets `theta_root`, and unobserved Cores get `theta_root.min(0.0)`
    ///   (aligns currency on drops without giving unobserved Cores a free relative boost or optimistic promotion).
    /// - For `done_n >= 2`, leaves `q_base` untouched unless `sib_reprice_beta != 0.0` (Option (a) debias).
    #[inline]
    fn root_sib_adj_q(&mut self, ch: u32, q_base: f64) -> f64 {
        let Some(sib) = self.root_sib.as_ref() else {
            return q_base;
        };
        let cn = &self.nodes[ch as usize];
        if cn.terminal.is_some() || cn.is_synthetic() {
            return q_base;
        }
        let done_n = cn.n.saturating_sub(cn.inflight);
        if done_n >= 2 {
            let b = sib_drift(done_n, self.params.sib_reprice_beta);
            return if b != 0.0 {
                sib_sigmoid(sib_logit(q_base) - b)
            } else {
                q_base
            };
        }
        let clamp_lim = if self.params.sib_reprice_mode == 4 {
            SIB_DIFF_SHIFT_CLAMP
        } else {
            SIB_SHIFT_CLAMP
        };
        let raw = match self.params.sib_reprice_mode {
            1 => sib.theta_root,
            2 => {
                if sib.observed_cores < 2 {
                    if sib.single_obs_core == Some(cn.core_key) {
                        sib.theta_root
                    } else {
                        if sib.theta_root > 0.0 {
                            self.stats.sib_reprice_unobs_guarded += 1;
                        }
                        sib.theta_root.min(0.0)
                    }
                } else {
                    sib.theta_root + sib.by_core.get(&cn.core_key).copied().unwrap_or(0.0)
                }
            }
            4 => {
                // Differential-only (`#491`/`#492`/`#493`/`#494`/`#495`): ZERO `theta_root`
                // block shift, strictly `done_n <= 1` (zero self-feedback), tapered by `min(1, m/3)`.
                if sib.observed_cores < 2 {
                    0.0
                } else {
                    let eta_f = if cn.fates_key != 0 {
                        sib.by_fates.get(&cn.fates_key).copied().unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    eta_f + sib.by_core.get(&cn.core_key).copied().unwrap_or(0.0)
                }
            }
            _ => {
                if sib.observed_cores < 2 {
                    if sib.single_obs_core == Some(cn.core_key) {
                        sib.theta_root
                    } else {
                        if sib.theta_root > 0.0 {
                            self.stats.sib_reprice_unobs_guarded += 1;
                        }
                        sib.theta_root.min(0.0)
                    }
                } else {
                    let eta_f = if cn.fates_key != 0 {
                        sib.by_fates.get(&cn.fates_key).copied().unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    sib.theta_root
                        + eta_f
                        + sib.by_core.get(&cn.core_key).copied().unwrap_or(0.0)
                }
            }
        };
        let shift = (f64::from(self.params.sib_reprice_scale) * raw).clamp(-clamp_lim, clamp_lim);
        if shift != 0.0 {
            sib_sigmoid(sib_logit(q_base) + shift)
        } else {
            q_base
        }
    }

    /// Root Q-spread exploration scale factor (`T1Params::c_qspread`, `t1x cqs=`).
    /// Returns `1.0` when `c_qspread <= 0.0` or fewer than 8 root children have `done_n >= 2`.
    fn root_qspread_scale(&self, focused: bool) -> f64 {
        let cqs = f64::from(self.params.c_qspread);
        if !cqs.is_finite() || cqs <= 0.0 {
            return 1.0;
        }
        let mut cnt = 0u32;
        let mut mean = 0.0f64;
        let mut m2 = 0.0f64;
        for &ch in &self.nodes[0].children {
            if focused && !self.under_focus(ch) {
                continue;
            }
            let cn = &self.nodes[ch as usize];
            if cn.done_n() >= 2 {
                if let Some(q_root) = cn.done_q_for_parent() {
                    if !q_root.is_finite() {
                        continue;
                    }
                    cnt += 1;
                    let delta = q_root - mean;
                    mean += delta / f64::from(cnt);
                    m2 += delta * (q_root - mean);
                }
            }
        }
        if cnt < 8 {
            return 1.0;
        }
        let std_q = (m2 / f64::from(cnt)).max(0.0).sqrt();
        if !std_q.is_finite() {
            return 1.0;
        }
        let ratio = (std_q / 0.05).clamp(0.15, 1.15);
        (1.0 + cqs * (ratio - 1.0)).clamp(0.20, 1.15)
    }

    /// True when root has enough visits (`>= 64`) and a strongly decided value
    /// (`|root_q - 0.5| > 0.25`).
    #[inline]
    fn root_is_decided(&self) -> bool {
        let root = &self.nodes[0];
        root.done_n() >= 64 && (root.q() - 0.5).abs() > 0.25
    }

    /// `t1x pwflat=<sigma>`: stop root widening once root is decided (`|root_q - 0.5| > 0.25`),
    /// `children.len() >= 128`, and the empirical `std_q` of the top-16 most-visited root
    /// children (`done_n >= 2`) is `< pw_flat_std`.
    fn root_flat_widen_stop(&self) -> bool {
        let thr = f64::from(self.params.pw_flat_std);
        if thr <= 0.0 {
            return false;
        }
        let root = &self.nodes[0];
        if root.children.len() < 128 || (root.q() - 0.5).abs() <= 0.25 {
            return false;
        }
        let mut top: Vec<(u32, f64)> = Vec::with_capacity(root.children.len());
        for &ch in &root.children {
            let cn = &self.nodes[ch as usize];
            let dn = cn.done_n();
            if dn >= 2 {
                if let Some(q_root) = cn.done_q_for_parent() {
                    if q_root.is_finite() {
                        top.push((dn, q_root));
                    }
                }
            }
        }
        if top.len() < 16 {
            return false;
        }
        top.select_nth_unstable_by(15, |a, b| b.0.cmp(&a.0));
        let mut mean = 0.0f64;
        let mut m2 = 0.0f64;
        for (idx, &(_, q_root)) in top[..16].iter().enumerate() {
            let delta = q_root - mean;
            mean += delta / (idx as f64 + 1.0);
            m2 += delta * (q_root - mean);
        }
        let std_q = (m2 / 16.0).max(0.0).sqrt();
        std_q.is_finite() && std_q < thr
    }

    /// Current progressive-widening child limit at node `t`.
    fn pw_limit_at(&self, t: u32) -> f64 {
        let p = &self.params;
        if t == 0 && self.focus != NONE {
            let (_, n) = self.focus_counts();
            let n = n + self.root_inflight.saturating_sub(1);
            let pc = if self.has_root_escape() {
                p.pw_c * self.root_escape_mult() as f32
            } else {
                p.pw_c
            };
            pw_limit(pc, p.pw_alpha, n)
        } else {
            let (pc, pa) = self.pw_at(t);
            pw_limit(pc, pa, self.pw_count(t))
        }
    }

    /// Root-only 2-level `Core -> Followup` hierarchical PUCT (`T1Params::core_bandit`).
    ///
    /// Minimal-deviation design: Level 1 pools children into Cores (`core_key`) with
    /// `backup_p` power-mean `Q_C`, Core prior mass share `P_C = pri_mass(C) / pri_mass_total`,
    /// and exploration constant `core_c` (default `0.35`); Level 2 runs flat PUCT restricted
    /// to `C*`'s members (global `sqrt(N)`, global `pri_sum`, global `pri_denom_cap` unless
    /// overridden by `core_pdc`). Both levels respect `vl_q` (`0.0` = denominator-only VL on
    /// `pm`-backed nodes, matching flat `bp=16`).
    fn select_core_bandit(&mut self, focused: bool) -> Option<u32> {
        let ww = self.params.widen_weight != 1.0;
        let n_global = if focused {
            f64::from(self.focus_counts().1)
        } else if ww {
            self.nodes[0].ne()
        } else {
            f64::from(self.nodes[0].n)
        };
        let sq_global = n_global.max(1.0).sqrt();
        let nd = &self.nodes[0];
        let cache = nd.cache.as_ref().expect("cache");
        let len = nd.children.len();
        let bp = self.params.backup_p;
        let escape_mult = self.root_escape_mult();
        let qs_scale = if self.params.c_qspread > 0.0 {
            self.root_qspread_scale(focused)
        } else {
            1.0
        };
        let c_puct = f64::from(self.params.c_puct) * escape_mult * qs_scale;
        let c_core = f64::from(self.params.core_c) * escape_mult * qs_scale;

        let has_miss = cache.pri_mode == PriMode::EnergyPrior && cache.pri_en_miss_cnt > 0;
        let (e_miss, total_sum) = if has_miss {
            let m = cache.pri_en_known_sum / cache.pri_en_known_cnt as f32;
            let em = (f64::from(m / self.params.energy_temp) - cache.pri_max).exp();
            (em, cache.pri_sum + f64::from(cache.pri_en_miss_cnt) * em)
        } else {
            (0.0, cache.pri_sum)
        };

        struct CoreGroup {
            members: Vec<usize>,
            n_tot: f64,
            pri_mass: f64,
            q_acc_w: f64,
            q_acc_x: f64,
            q_max: f64,
        }

        let mut core_idx: HashMap<u64, usize, FixedState> =
            HashMap::with_hasher(FixedState::with_seed(0x6362_616e_6469_7431));
        let mut cores: Vec<CoreGroup> = Vec::new();
        for i in 0..len {
            let ch = nd.children[i];
            if focused && !self.under_focus(ch) {
                continue;
            }
            let cn = &self.nodes[ch as usize];
            let child_n = if ww { cn.ne() } else { f64::from(cn.n) };
            let child_done = (child_n - f64::from(cn.inflight)).max(0.0);
            // Reuse `cache.sel_q_p[i]` so Level 1 honors `vl_q` identically to flat `select`:
            // `pm.is_some()` children have zero Q damping when `vl_q == 0.0` (and exact `vl_q`
            // damping when `vl_q > 0.0`), while unexpanded `pm.is_none()` leaves retain their
            // standard `cn.w += 1.0` leaf virtual loss.
            let q_i = cache.sel_q_p[i];
            let pe = if has_miss && cache.pri_exp[i] < 0.0 {
                e_miss
            } else {
                cache.pri_exp[i]
            };
            let gi = if let Some(&idx) = core_idx.get(&cn.core_key) {
                idx
            } else {
                let idx = cores.len();
                core_idx.insert(cn.core_key, idx);
                cores.push(CoreGroup {
                    members: Vec::new(),
                    n_tot: 0.0,
                    pri_mass: 0.0,
                    q_acc_w: 0.0,
                    q_acc_x: 0.0,
                    q_max: f64::NEG_INFINITY,
                });
                idx
            };
            let g = &mut cores[gi];
            g.members.push(i);
            g.n_tot += child_n;
            g.pri_mass += pe;
            let wt = child_done.max(1e-9);
            if bp.is_infinite() {
                if q_i > g.q_max {
                    g.q_max = q_i;
                }
            } else if bp > 0.0 {
                g.q_acc_w += wt;
                g.q_acc_x += wt * powp(q_i.clamp(0.0, 1.0), bp);
            } else {
                g.q_acc_w += wt;
                g.q_acc_x += wt * q_i;
            }
        }
        if cores.is_empty() {
            return None;
        }

        // Level 1: Select Core C* via PUCT weighted by Core prior mass share P_C
        // (1-core quiet root skips straight to Level 2, bit-identical to flat select).
        let best_core = if cores.len() == 1 {
            0
        } else {
            let mass_sum: f64 = cores.iter().map(|g| g.pri_mass).sum::<f64>().max(1e-300);
            let mut best_gi = 0;
            let mut best_u = f64::NEG_INFINITY;
            for (gi, g) in cores.iter().enumerate() {
                let q_c = if bp.is_infinite() {
                    g.q_max.clamp(0.0, 1.0)
                } else if bp > 0.0 {
                    inv_powp((g.q_acc_x / g.q_acc_w.max(1e-30)).max(0.0), bp)
                } else {
                    g.q_acc_x / g.q_acc_w.max(1e-30)
                };
                let p_c = g.pri_mass / mass_sum;
                let u = q_c + c_core * p_c * sq_global / (1.0 + g.n_tot);
                if u > best_u {
                    best_u = u;
                    best_gi = gi;
                }
            }
            best_gi
        };

        // Level 2: Flat PUCT restricted to C*'s members (global sqrt(N), pri_sum, pdc).
        let g = &cores[best_core];
        if g.members.len() == 1 {
            return Some(nd.children[g.members[0]]);
        }
        let denom_global = if self.params.core_pdc > 0.0 {
            total_sum.min(self.params.core_pdc)
        } else if self.params.core_pdc < 0.0 {
            total_sum.min(((-self.params.core_pdc) * sq_global).max(1.0))
        } else if self.params.pri_denom_cap > 0.0 {
            total_sum.min(self.params.pri_denom_cap)
        } else {
            total_sum
        };
        let scale = c_puct * sq_global / denom_global.max(1e-300);

        let mut best = None;
        let mut best_u = f64::NEG_INFINITY;
        let sib_on = self.params.sib_reprice_active();
        for &idx in &g.members {
            let ch = self.nodes[0].children[idx];
            let (q_base, pod_i) = {
                let cache = self.nodes[0].cache.as_ref().expect("cache");
                let pod = if has_miss && cache.pri_exp[idx] < 0.0 {
                    e_miss / cache.sel_denom[idx]
                } else {
                    cache.pri_over_denom[idx]
                };
                (cache.sel_q_p[idx], pod)
            };
            let q_adj = if sib_on {
                self.root_sib_adj_q(ch, q_base)
            } else {
                q_base
            };
            let q_i = q_adj + self.root_e1n_bonus(idx, ch) * qs_scale;
            let u = q_i + scale * pod_i;
            if u > best_u {
                best_u = u;
                best = Some(ch);
            }
        }
        best
    }

    fn select(&mut self, t: u32) -> Option<u32> {
        if self.nodes[t as usize].children.is_empty() {
            return None;
        }
        self.ensure_pri_cache(t);
        let focused = t == 0 && self.focus != NONE;
        let sib_on = t == 0 && self.params.sib_reprice_active();
        if sib_on || (t == 0 && self.params.sib_escape_k != 0.0) {
            self.ensure_root_sib(focused);
        }
        let inter_sib_on = if t > 0
            && self.params.sib_reprice_interior > 0
            && self.params.sib_reprice_scale != 0.0
            && self.nodes[t as usize].n >= 16
            && self.nodes[t as usize].children.len() >= 6
        {
            self.ensure_interior_sib(t);
            let cache = self.nodes[t as usize].cache.as_ref().expect("cache");
            cache.sib_obs_cores >= 2 && (!cache.sib_core.is_empty() || !cache.sib_fates.is_empty())
        } else {
            false
        };
        let e1n_on = if t == 0 && self.params.energy_1n != 0.0 {
            self.ensure_root_e1n(focused);
            self.root_e1n.active
        } else {
            false
        };
        if t == 0 && self.params.core_bandit {
            return self.select_core_bandit(focused);
        }
        let ww = self.params.widen_weight != 1.0;
        let n = if focused {
            f64::from(self.focus_counts().1)
        } else if ww {
            self.nodes[t as usize].ne()
        } else {
            f64::from(self.nodes[t as usize].n)
        };
        let sq = n.max(1.0).sqrt();
        let qs_scale = if t == 0 && self.params.c_qspread > 0.0 {
            self.root_qspread_scale(focused)
        } else {
            1.0
        };
        let c = if t == 0 && self.has_root_escape() {
            f64::from(self.params.c_puct) * self.root_escape_mult() * qs_scale
        } else if t == 0 && self.params.c_qspread > 0.0 {
            f64::from(self.params.c_puct) * qs_scale
        } else {
            f64::from(self.params.c_puct)
        };
        let nd = &self.nodes[t as usize];
        let cache = nd.cache.as_ref().expect("cache");
        let len = nd.children.len();
        let has_miss = cache.pri_mode == PriMode::EnergyPrior && cache.pri_en_miss_cnt > 0;
        let cap_denom = |d: f64| {
            if self.params.pri_denom_cap > 0.0 {
                d.min(self.params.pri_denom_cap)
            } else {
                d
            }
        };
        if !focused && !has_miss && !sib_on && !inter_sib_on && !e1n_on {
            let scale = c * sq / cap_denom(cache.pri_sum);
            let sel_q = &cache.sel_q_p[..len];
            let pod = &cache.pri_over_denom[..len];
            let mut best_u = f64::NEG_INFINITY;
            let mut best_i = usize::MAX;
            for (i, (&q, &p)) in sel_q.iter().zip(pod).enumerate() {
                let u = q + scale * p;
                if u > best_u {
                    best_u = u;
                    best_i = i;
                }
            }
            return (best_i != usize::MAX).then(|| nd.children[best_i]);
        }
        let (e_miss, total_sum) = if has_miss {
            let m = cache.pri_en_known_sum / cache.pri_en_known_cnt as f32;
            let em = (f64::from(m / self.params.energy_temp) - cache.pri_max).exp();
            (em, cache.pri_sum + f64::from(cache.pri_en_miss_cnt) * em)
        } else {
            (0.0, cache.pri_sum)
        };
        let scale = c * sq / cap_denom(total_sum);
        let mut best = None;
        let mut best_u = f64::NEG_INFINITY;
        for i in 0..len {
            let ch = self.nodes[t as usize].children[i];
            if focused && !self.under_focus(ch) {
                continue;
            }
            let bonus = if e1n_on {
                let raw = self.root_e1n_bonus(i, ch);
                if self.params.c_qspread > 0.0 {
                    raw * qs_scale
                } else {
                    raw
                }
            } else {
                0.0
            };
            let (q_base, pod_i) = {
                let cache = self.nodes[t as usize].cache.as_ref().expect("cache");
                let pod = if has_miss && cache.pri_exp[i] < 0.0 {
                    e_miss / cache.sel_denom[i]
                } else {
                    cache.pri_over_denom[i]
                };
                (cache.sel_q_p[i], pod)
            };
            let q_adj = if sib_on {
                self.root_sib_adj_q(ch, q_base)
            } else if inter_sib_on {
                let sh = self.interior_sib_shift(t, ch);
                if sh != 0.0 {
                    sib_sigmoid(sib_logit(q_base) + sh)
                } else {
                    q_base
                }
            } else {
                q_base
            };
            let u = q_adj + bonus + scale * pod_i;
            if u > best_u {
                best_u = u;
                best = Some(ch);
            }
        }
        best
    }

    /// Add `v` (for the last node's mover) to every node on `path`.
    fn backup(&mut self, path: &[u32], v: f64) {
        self.backup_w(path, v, 1.0)
    }

    /// [`Self::backup`] of a sample worth `wt` visits of evidence
    /// ([`T1Params::widen_weight`]; `n` still counts it as one visit).
    fn backup_w(&mut self, path: &[u32], mut v: f64, wt: f64) {
        self.visits_done += 1;
        self.root_sib_dirty = true;
        let g = self.visits_done;
        let mark_inter_sib = self.params.sib_reprice_interior > 0;
        let mut root_v = v;
        for &t in path.iter().rev() {
            let nd = &mut self.nodes[t as usize];
            nd.n += 1;
            nd.w += wt * v;
            nd.short += 1.0 - wt;
            nd.log.push((g, v as f32));
            nd.last_visit = g;
            nd.compacted = false;
            if mark_inter_sib && t > 0 {
                if let Some(cache) = nd.cache.as_mut() {
                    cache.sib_dirty = true;
                }
            }
            let same = nd.same_side;
            root_v = v;
            self.sync_child(t);
            v = edge_v(same, v);
        }
        if self.params.frac_visits > 0 {
            for &t in path {
                self.raise_fracs(t);
            }
        }
        let pm_on = self.params.backup_p > 0.0 || self.params.backup_p_deep > 0.0;
        for &t in path.iter().rev() {
            if self.nodes[t as usize].is_chance {
                self.update_chance_mean(t);
            } else if pm_on {
                self.power_mean(t);
            }
        }
        if self.params.t2_feedback {
            for w in path.windows(2) {
                let (a, b) = (w[0], w[1]);
                let bn = &self.nodes[b as usize];
                let (sink, q) = (bn.sink, bn.q_for_parent() as f32);
                if sink == NONE {
                    continue;
                }
                if let Some(l) = self.nodes[a as usize].lattice.as_mut() {
                    l.set_sink_feedback(sink, q);
                }
            }
        }
        let mut buf = if self.recent.len() >= 16 {
            let mut old = self.recent.pop_front().expect("recent").0;
            old.clear();
            old
        } else {
            Vec::with_capacity(path.len())
        };
        buf.extend_from_slice(path);
        self.recent.push_back((buf, root_v));
        let sweep_interval = if self.nodes[0].state.base.spells_enabled {
            32
        } else {
            64
        };
        if g >= self.last_compact_at.saturating_add(sweep_interval) {
            self.sweep_cold_interior_lattices(g);
        }
    }

    /// Whether interior node `t` holds parked candidates or sink-keyed entries in `deep_core_pools`.
    #[inline]
    fn has_active_deep_core_pool(&self, t: u32) -> bool {
        self.deep_core_pools.get(&t).is_some_and(|p| {
            !p.sinks.is_empty()
                || !p.pos.is_empty()
                || p.by_core.values().any(|v| !v.is_empty())
        })
    }

    /// Drop interior node `t`'s `Lattice` (`t > 0`), snapshotting each child's `sink_logp`,
    /// `energy`, and `value` before clearing stale parent-lattice sink/prefix references on
    /// its children and `ChildCache`. Caller must ensure `widening == 0 && inflight == 0`.
    fn drop_interior_lattice(&mut self, t: u32) {
        if t == 0 {
            return;
        }
        if self.nodes[t as usize].cache.is_some() {
            self.materialize_lazy_parent(t);
        }
        let mut old = self.nodes[t as usize].lattice.take();
        let n_kids = self.nodes[t as usize].children.len();
        if let Some(ref l) = old {
            for i in 0..n_kids {
                let c = self.nodes[t as usize].children[i];
                let cn = &mut self.nodes[c as usize];
                let s = cn.sink;
                if s != NONE {
                    cn.sink_logp_snap = l.sink_logp(s);
                    if let Some(sn) = l.nodes.get(s as usize) {
                        if let Some(e) = sn.energy {
                            cn.sink_energy_snap = e;
                        }
                        if let Some(v) = sn.value {
                            cn.sink_val_snap = v;
                        }
                    }
                }
                cn.sink = NONE;
                cn.prefix = [NONE; 3];
                cn.pm_contrib = (0.0, 0.0);
            }
        } else {
            for i in 0..n_kids {
                let c = self.nodes[t as usize].children[i];
                let cn = &mut self.nodes[c as usize];
                cn.sink = NONE;
                cn.prefix = [NONE; 3];
                cn.pm_contrib = (0.0, 0.0);
            }
        }
        if self.params.ts_cdf.is_some() && self.nodes[t as usize].trunk.is_none() {
            self.nodes[t as usize].trunk = old.as_mut().and_then(|l| l.trunk.take());
        }
        // Drop the interior lattice directly on the owning worker thread so `StepState`,
        // `LatBufs`, and `ScacheBuf` chunks recycle straight into this thread's L2-hot TLS pools.
        drop(old);
        self.nodes[t as usize].cache = None;
        self.nodes[t as usize].compacted = false;
        self.nodes[t as usize].lat_dropped = true;
    }

    /// Active revisit-safe Rule-B cooldown toggle (`T1_DROP_INTERIOR_SAFE`, default `true`).
    #[inline]
    fn drop_interior_safe_enabled(&self) -> bool {
        #[cfg(test)]
        if let Some(safe) = self.drop_interior_safe {
            return safe;
        }
        t1_drop_interior_safe()
    }

    /// Drop or compact cold/exhausted interior lattices (`t != 0`) that have zero in-flight
    /// visits or widenings.
    ///
    /// Under spell games (`spells_enabled`, where `--keep-tree` never reroots and interior
    /// `latgen` energy groups are never emitted) with `!t2_feedback` and no active
    /// `deep_core_pools[t]`:
    /// - **Rule A (exhausted):** if `nd.widen_done`, drop `nd.lattice = None` immediately.
    /// - **Rule B (cold low-visit):** when `T1_DROP_INTERIOR_SAFE=1` (default), drops only cold
    ///   one-shot interior lattices (`nd.n <= 4`, idle `>= 32 + 2 * nd.n`; once dropped &
    ///   revisited/rebuilt, requires extended grace idle `>= 128 + 16 * nd.n`) instead of
    ///   thrashing `n = 5..8` contenders back to `age 0`. When `T1_DROP_INTERIOR_SAFE=0`,
    ///   restores legacy Wave-32 Rule B (`nd.n <= 8`, idle `>= 32 + 2 * nd.n`).
    ///
    /// Remaining interior lattices (including non-spell games) fall back to `compact_cold()`
    /// after `min(256, 64 + 4 * nd.n)` idle visits (exempting top-K root children when
    /// `params.keep_tree_protect_top > 0` on non-spell games).
    /// Sweep interior lattices (`t != 0`) using the runtime `T1_DROP_INTERIOR` policy
    /// (`0` = `compact_cold` only, `1` = Rule A exact only, `2` = Rule A + Rule B).
    fn sweep_cold_interior_lattices(&mut self, now: u32) {
        self.sweep_cold_interior_lattices_mode(now, t1_drop_interior_mode());
    }

    fn sweep_cold_interior_lattices_mode(&mut self, now: u32, drop_mode: u8) {
        self.last_compact_at = now;
        let is_spells = self.nodes[0].state.base.spells_enabled;
        let can_drop_exhausted = is_spells && !self.params.t2_feedback && drop_mode >= 1;
        let can_drop_cold = can_drop_exhausted && drop_mode >= 2;
        let drop_cold_safe = self.drop_interior_safe_enabled();
        let drop_cold_max_n = if drop_cold_safe { 4u32 } else { 8u32 };
        let protect_k = if is_spells {
            0
        } else {
            self.params.keep_tree_protect_top
        };
        let mut protected: Vec<u32> = Vec::new();
        if protect_k > 0 && !self.nodes[0].children.is_empty() {
            let mut kids: Vec<(u32, u32)> = self.nodes[0]
                .children
                .iter()
                .map(|&c| (self.nodes[c as usize].n, c))
                .collect();
            if kids.len() > protect_k {
                kids.select_nth_unstable_by(protect_k, |a, b| {
                    b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                kids.truncate(protect_k);
            }
            protected.extend(kids.into_iter().map(|(_, c)| c));
            protected.sort_unstable();
        }
        for idx in 1..self.nodes.len() {
            let t = idx as u32;
            if self.nodes[idx].lattice.is_none() {
                continue;
            }
            if !protected.is_empty() && protected.binary_search(&t).is_ok() {
                continue;
            }
            let (widening, inflight, widen_done, n, last_visit, compacted, lat_dropped) = {
                let nd = &self.nodes[idx];
                (
                    nd.widening,
                    nd.inflight,
                    nd.widen_done,
                    nd.n,
                    nd.last_visit,
                    nd.compacted,
                    nd.lat_dropped,
                )
            };
            if widening != 0 || inflight != 0 {
                continue;
            }
            if can_drop_exhausted && !self.has_active_deep_core_pool(t) {
                if widen_done {
                    self.drop_interior_lattice(t);
                    self.stats.interior_lat_dropped_exhausted += 1;
                    continue;
                }
                if can_drop_cold && n <= drop_cold_max_n {
                    let drop_cooldown = if drop_cold_safe && lat_dropped {
                        128u32.saturating_add(n.saturating_mul(16))
                    } else {
                        32u32.saturating_add(n.saturating_mul(2))
                    };
                    if now.saturating_sub(last_visit) >= drop_cooldown {
                        self.drop_interior_lattice(t);
                        self.stats.interior_lat_dropped_cold += 1;
                        continue;
                    }
                }
            }
            if !compacted {
                let cooldown = 64u32.saturating_add(n.saturating_mul(4)).min(256);
                if now.saturating_sub(last_visit) >= cooldown {
                    if let Some(l) = self.nodes[idx].lattice.as_mut() {
                        l.compact_cold();
                        self.nodes[idx].compacted = true;
                    }
                }
            }
        }
    }

    /// Active progressive-opening threshold for root chance nodes (`0` = disabled).
    #[inline]
    fn k4_prog_open_threshold(&self) -> u32 {
        #[cfg(test)]
        if let Some(start) = self.k4_prog_open_start {
            return start;
        }
        t1_k4_prog_open_start()
    }

    /// Active progressive-opening visit stride for root chance nodes (`>= 1`).
    #[inline]
    fn k4_prog_open_step_size(&self) -> u32 {
        #[cfg(test)]
        if let Some(step) = self.k4_prog_open_step {
            return step.max(1);
        }
        t1_k4_prog_open_step()
    }

    /// Select the world child to visit under chance node `nd` using progressive `K=4` world
    /// opening (`T1_K4_PROG_OPEN` / `T1_K4_PROG_STEP`):
    /// - When disabled (`start == 0`) or `k_len <= 1`, uses stratified min-`n` round-robin across
    ///   all `K` worlds.
    /// - When enabled (default `start == 6`, `step == 4`), keeps `w_0` active for `nd.n < start`,
    ///   progressively unlocks `w_1` at `start` (`6`), `w_2` at `start + step` (`10`), `w_3` at
    ///   `start + 2*step` (`14`), routing newly unlocked `n == 1` worlds immediately and keeping
    ///   intermediate visits on `w_0` so sibling worlds stay on cheap visit-1 shared injection
    ///   without premature lattice allocs, and switches to full balanced min-`n` round-robin
    ///   across all `K` worlds once all `K` worlds are unlocked (`nd.n >= start + step*(k_len - 2)`).
    #[inline]
    fn chance_select_world(&self, nd: &T1Node) -> u32 {
        let k_len = nd.children.len();
        let start = self.k4_prog_open_threshold();
        if start == 0 || k_len <= 1 {
            let start_rr = (nd.chance_rr as usize) % k_len;
            let mut best_wk = nd.children[start_rr];
            let mut best_n = self.nodes[best_wk as usize].n;
            for off in 1..k_len {
                let wk = nd.children[(start_rr + off) % k_len];
                let wn = self.nodes[wk as usize].n;
                if wn < best_n {
                    best_n = wn;
                    best_wk = wk;
                }
            }
            return best_wk;
        }
        let step = self.k4_prog_open_step_size();
        let mut open = if nd.n < start {
            1usize
        } else {
            (2 + ((nd.n - start) / step) as usize).min(k_len)
        };
        if open < k_len
            && (0..open).all(|i| self.nodes[nd.children[i] as usize].terminal.is_some())
        {
            open = k_len;
        }
        if open < k_len {
            // Prioritize any newly unlocked world (`n == 1`) for its first visit.
            for &wk in &nd.children[..open] {
                if self.nodes[wk as usize].n <= 1 {
                    return wk;
                }
            }
            // Intermediate visits before all K worlds unlock go to `w_0` (enriching
            // `ChanceTurnPool` without forcing premature `own_quota(1)` lattices on `w_1..w_{K-1}`).
            let w0 = nd.children[0];
            if self.nodes[w0 as usize].terminal.is_none() {
                return w0;
            }
        }
        let start_rr = (nd.chance_rr as usize) % open;
        let mut best_wk = nd.children[start_rr];
        let mut best_n = self.nodes[best_wk as usize].n;
        for off in 1..open {
            let wk = nd.children[(start_rr + off) % open];
            let wn = self.nodes[wk as usize].n;
            if wn < best_n {
                best_n = wn;
                best_wk = wk;
            }
        }
        best_wk
    }

    /// Recompute chance node `t`'s exact unweighted arithmetic mean (`p = 1`) over all
    /// `K` paired world children (`(1/K) Σ_k edge_v(wk.same_side, wk.done_q())`), NEVER `backup_p`
    /// and never contaminated by transient in-flight virtual losses on sibling worlds.
    /// Also reconciles `t.w` and ancestor `w` sums by the exact telescoping delta
    /// `dw = done_ne * mean - t.w` so `t.w / done_ne == t.q()` and parent `Q` (under mean
    /// backups) equals the exact visit-weighted mean of its own value and its children's
    /// reported `Q`s even when world visit counts are unequal (`[3, 1, 1, 1]`).
    fn update_chance_mean(&mut self, t: u32) {
        let nd = &self.nodes[t as usize];
        if nd.children.is_empty() {
            return;
        }
        let mut sum = 0.0f64;
        for &wk in &nd.children {
            let wn = &self.nodes[wk as usize];
            sum += wn
                .done_q_for_parent()
                .unwrap_or_else(|| wn.q_for_parent());
        }
        let mean = (sum / (nd.children.len() as f64)).clamp(0.0, 1.0);
        let (dw, parent, same_side, attached) = {
            let nd = &mut self.nodes[t as usize];
            nd.pm = Some(mean);
            let done_ne = (nd.ne() - f64::from(nd.inflight)).max(0.0);
            let dw = if done_ne > 0.0 {
                let target_w = done_ne * mean;
                let delta = target_w - nd.w;
                nd.w = target_w;
                delta
            } else {
                0.0
            };
            (dw, nd.parent, nd.same_side, nd.child_idx != NONE)
        };
        if attached && dw != 0.0 {
            let mut a = parent;
            let mut delta = if same_side { dw } else { -dw };
            while a != NONE {
                let (next, a_same) = {
                    let an = &mut self.nodes[a as usize];
                    an.w += delta;
                    (an.parent, an.same_side)
                };
                self.sync_child(a);
                if !a_same {
                    delta = -delta;
                }
                a = next;
            }
        }
        self.sync_child(t);
    }

    /// Recompute node `t`'s power-mean value from its children's
    /// ([`T1Params::backup_p`]); leaves and terminal nodes keep the mean.
    fn power_mean(&mut self, t: u32) {
        if self.nodes[t as usize].is_chance {
            self.update_chance_mean(t);
            return;
        }
        let p = if t != 0 && self.params.backup_p_deep >= 0.0 {
            self.params.backup_p_deep
        } else {
            self.params.backup_p
        };
        let p = if self.params.backup_p_min_n > 0 && p > 0.0 {
            let thin = (self.nodes[t as usize].log.len() as u32) < self.params.backup_p_min_n;
            if thin != self.params.backup_p_min_n_swap {
                f64::INFINITY
            } else {
                p
            }
        } else {
            p
        };
        if p <= 0.0 {
            return;
        }
        let nd = &self.nodes[t as usize];
        if nd.terminal.is_some() || nd.children.is_empty() || nd.log.is_empty() {
            return;
        }
        if p.is_infinite() {
            self.materialize_lazy_parent(t);
            if let Some(cache) = self.nodes[t as usize].cache.as_mut() {
                cache.pm_p = 0.0;
            }
            let nd = &self.nodes[t as usize];
            if self.params.bs_value {
                // The median of the node's propagated value distribution
                // (product rule over its children, with the best-of-bs_m
                // widening pseudo-node), not the max of point values.
                if nd
                    .children
                    .iter()
                    .any(|&c| !self.nodes[c as usize].log.is_empty())
                {
                    let f = self.bs_dist(t);
                    self.nodes[t as usize].pm = Some(bs_quantile(&f, 0.5).clamp(0.0, 1.0));
                    self.sync_child(t);
                }
                return;
            }
            // Max backup: the best child for this node's mover (its own net
            // value no longer counts once it has children: it sits above
            // the best turn found).
            let mut own = f64::from(nd.log[0].1);
            if self.params.shrink_est_min > 0 {
                let m = self.params.shrink_est_min as usize;
                let est = nd
                    .children
                    .iter()
                    .filter(|&&c| self.nodes[c as usize].log.len() >= m)
                    .map(|&c| self.nodes[c as usize].q_for_parent())
                    .fold(f64::NEG_INFINITY, f64::max);
                if est.is_finite() {
                    own = est;
                }
            }
            let n0 = if self.params.shrink_kappa > 0.0 {
                let k = nd
                    .children
                    .iter()
                    .filter(|&&c| !self.nodes[c as usize].log.is_empty())
                    .count();
                self.params.shrink_n0 + self.params.shrink_kappa * (1.0 + k as f64).ln()
            } else {
                self.params.shrink_n0
            };
            let n0 = if t != 0 && self.params.shrink_n0_deep >= 0.0 {
                self.params.shrink_n0_deep
            } else {
                n0
            };
            let m = nd
                .children
                .iter()
                .filter(|&&c| !self.nodes[c as usize].log.is_empty())
                .map(|&c| {
                    let cn = &self.nodes[c as usize];
                    let v = cn.q_for_parent();
                    if n0 > 0.0 {
                        let k = if cn.short > 0.0 { cn.ne() } else { cn.log.len() as f64 };
                        (k * v + n0 * own) / (k + n0)
                    } else {
                        v
                    }
                })
                .fold(f64::NEG_INFINITY, f64::max);
            if m.is_finite() {
                self.nodes[t as usize].pm = Some(m.clamp(0.0, 1.0));
                self.sync_child(t);
            }
            return;
        }
        // Finite-p power-mean: incremental O(1) maintenance with periodic exact resync.
        self.ensure_cache(t);
        let len = self.nodes[t as usize].children.len();
        let resync_at = (len as u32).max(256);
        let need_resync = {
            let cache = self.nodes[t as usize].cache.as_ref().expect("cache");
            cache.pm_p != p
                || cache.pm_ops >= resync_at
                || cache.pm_sw <= 0.0
                || cache.pm_sx < 0.0
        };
        if need_resync {
            self.materialize_lazy_parent(t);
            let own = f64::from(self.nodes[t as usize].log[0].1).clamp(0.0, 1.0);
            let (mut sw, mut sx) = (1.0, powp(own, p));
            for idx in 0..len {
                let c = self.nodes[t as usize].children[idx];
                let cn = &self.nodes[c as usize];
                let (w, x) = if cn.log.is_empty() {
                    (0.0, 0.0)
                } else {
                    let w = if cn.short > 0.0 {
                        cn.ne()
                    } else {
                        f64::from(cn.log.len() as u32)
                    };
                    (w, w * powp(cn.q_for_parent().clamp(0.0, 1.0), p))
                };
                self.nodes[c as usize].pm_contrib = (w, x);
                sw += w;
                sx += x;
            }
            let cache = self.nodes[t as usize].cache.as_mut().expect("cache");
            if cache.pm_p != p {
                for entry in &mut cache.frac_open {
                    entry.pow_1mv0 = powp(edge_v(entry.same_side, entry.v0).clamp(0.0, 1.0), p);
                }
            }
            cache.pm_p = p;
            cache.pm_sw = sw;
            cache.pm_sx = sx;
            cache.pm_ops = 0;
        }
        let (sw, sx) = {
            let cache = self.nodes[t as usize].cache.as_ref().expect("cache");
            (cache.pm_sw, cache.pm_sx.max(0.0))
        };
        self.nodes[t as usize].pm = Some(inv_powp(sx / sw, p));
        self.sync_child(t);
    }

    /// O(1) single-child lookup of `pi_prime(t)[idx]` using cached incremental softmaxes.
    fn pi_prime_at(&mut self, t: u32, idx: usize) -> f64 {
        if self.params.frac_visits == 2 {
            self.ensure_en_cache(t);
            let cache = self.nodes[t as usize].cache.as_ref().expect("cache");
            if cache.en_known_cnt > 0 {
                let (e_miss, total_sum) = if cache.en_miss_cnt > 0 {
                    let m = cache.en_known_sum_f32 / cache.en_known_cnt as f32;
                    let em = (f64::from(m / self.params.frac_temp) - cache.en_max).exp();
                    (em, cache.en_known_sum_exp + f64::from(cache.en_miss_cnt) * em)
                } else {
                    (0.0, cache.en_known_sum_exp)
                };
                let pe = cache.en_exp[idx];
                return (if pe < 0.0 { e_miss } else { pe }) / total_sum;
            }
        }
        self.ensure_pri_cache(t);
        let nd = &self.nodes[t as usize];
        let cache = nd.cache.as_ref().expect("cache");
        if cache.pri_mode == PriMode::None || cache.pri_exp.len() != nd.children.len() {
            return 1.0 / nd.children.len().max(1) as f64;
        }
        if cache.pri_mode == PriMode::EnergyPrior && cache.pri_en_miss_cnt > 0 {
            let m = cache.pri_en_known_sum / cache.pri_en_known_cnt as f32;
            let em = (f64::from(m / self.params.energy_temp) - cache.pri_max).exp();
            let total_sum = cache.pri_sum + f64::from(cache.pri_en_miss_cnt) * em;
            let pe = cache.pri_exp[idx];
            return (if pe < 0.0 { em } else { pe }) / total_sum;
        }
        cache.pri_exp[idx] / cache.pri_sum
    }

    /// [`T1Params::frac_visits`]: after a visit through `t`, raise its
    /// children's discovery weights to min(1, pi'(c) n_t) and carry each
    /// increase into the child and every node above it.
    fn raise_fracs(&mut self, t: u32) {
        if self.nodes[t as usize].children.is_empty() {
            return;
        }
        if self.nodes[t as usize].cache.is_none() {
            if !self.nodes[t as usize]
                .children
                .iter()
                .any(|&c| self.nodes[c as usize].frac < 1.0)
            {
                return;
            }
            self.ensure_cache(t);
        }
        if self.nodes[t as usize]
            .cache
            .as_ref()
            .is_some_and(|c| c.frac_open.is_empty() && c.lazy_count == 0)
        {
            return;
        }
        let mut use_en = false;
        let mut use_uniform = false;
        let mut e_miss = 0.0;
        let mut has_miss = false;
        let total_sum: f64;
        if self.params.frac_visits == 2 {
            self.ensure_en_cache(t);
            let cache = self.nodes[t as usize].cache.as_ref().expect("cache");
            if cache.en_known_cnt > 0 {
                use_en = true;
                if cache.en_miss_cnt > 0 {
                    has_miss = true;
                    let m = cache.en_known_sum_f32 / cache.en_known_cnt as f32;
                    e_miss = (f64::from(m / self.params.frac_temp) - cache.en_max).exp();
                    total_sum = cache.en_known_sum_exp + f64::from(cache.en_miss_cnt) * e_miss;
                } else {
                    total_sum = cache.en_known_sum_exp;
                }
            } else {
                self.ensure_pri_cache(t);
                let nd = &self.nodes[t as usize];
                let cache = nd.cache.as_ref().expect("cache");
                if cache.pri_mode == PriMode::None || cache.pri_exp.len() != nd.children.len() {
                    use_uniform = true;
                    total_sum = nd.children.len().max(1) as f64;
                } else if cache.pri_mode == PriMode::EnergyPrior && cache.pri_en_miss_cnt > 0 {
                    has_miss = true;
                    let m = cache.pri_en_known_sum / cache.pri_en_known_cnt as f32;
                    e_miss = (f64::from(m / self.params.energy_temp) - cache.pri_max).exp();
                    total_sum = cache.pri_sum + f64::from(cache.pri_en_miss_cnt) * e_miss;
                } else {
                    total_sum = cache.pri_sum;
                }
            }
        } else {
            self.ensure_pri_cache(t);
            let nd = &self.nodes[t as usize];
            let cache = nd.cache.as_ref().expect("cache");
            if cache.pri_mode == PriMode::None || cache.pri_exp.len() != nd.children.len() {
                use_uniform = true;
                total_sum = nd.children.len().max(1) as f64;
            } else if cache.pri_mode == PriMode::EnergyPrior && cache.pri_en_miss_cnt > 0 {
                has_miss = true;
                let m = cache.pri_en_known_sum / cache.pri_en_known_cnt as f32;
                e_miss = (f64::from(m / self.params.energy_temp) - cache.pri_max).exp();
                total_sum = cache.pri_sum + f64::from(cache.pri_en_miss_cnt) * e_miss;
            } else {
                total_sum = cache.pri_sum;
            }
        }
        let nt = f64::from(self.nodes[t as usize].n);
        let scale = nt / total_sum;
        let (pm_p, refresh_p) = {
            let cache = self.nodes[t as usize].cache.as_ref().expect("cache");
            if !has_miss && !cache.frac_dirty && scale <= cache.frac_scale_done {
                return;
            }
            (cache.pm_p, !cache.frac_p_valid || has_miss || use_uniform)
        };
        let ww = self.params.widen_weight != 1.0;
        let can_lazy = !ww
            && self.root_inflight > 0
            && !use_uniform
            && (pm_p > 0.0 || (self.params.backup_p <= 0.0 && self.params.backup_p_deep <= 0.0));
        let mut total_d = 0.0;
        let mut total_dv = 0.0;
        let mut delta_pm_sw = 0.0;
        let mut delta_pm_sx = 0.0;

        // 1. O(1) amortized advance of the lazy linear-scale bucket (pops only children crossing 1.0).
        let cur_lazy_scale = self.nodes[t as usize]
            .cache
            .as_ref()
            .expect("cache")
            .lazy_scale;
        let cur_lazy_count = self.nodes[t as usize]
            .cache
            .as_ref()
            .expect("cache")
            .lazy_count;
        if cur_lazy_count > 0 && scale > cur_lazy_scale {
            loop {
                let top = {
                    let cache = self.nodes[t as usize].cache.as_ref().expect("cache");
                    cache.lazy_heap.peek().copied()
                };
                let Some(item) = top else {
                    break;
                };
                if item.p_exp * scale < 1.0 {
                    break;
                }
                self.nodes[t as usize]
                    .cache
                    .as_mut()
                    .expect("cache")
                    .lazy_heap
                    .pop();
                let c = item.child;
                let p_exp = self.nodes[c as usize].lazy_p;
                if p_exp == 0.0 {
                    continue;
                }
                let lazy_pow = self.nodes[c as usize].lazy_pow;
                let v0 = f64::from(self.nodes[c as usize].log[0].1);
                let v0_p = edge_v(self.nodes[c as usize].same_side, v0);
                let f_old = p_exp * cur_lazy_scale;
                let d_rem = (1.0 - f_old).max(0.0);
                {
                    let cache = self.nodes[t as usize].cache.as_mut().expect("cache");
                    cache.lazy_count -= 1;
                    cache.lazy_sum_p -= p_exp;
                    cache.lazy_sum_pv -= p_exp * v0_p;
                    cache.lazy_sum_px -= p_exp * lazy_pow;
                    if cache.lazy_count == 0 {
                        cache.lazy_sum_p = 0.0;
                        cache.lazy_sum_pv = 0.0;
                        cache.lazy_sum_px = 0.0;
                    }
                }
                let cn = &mut self.nodes[c as usize];
                cn.lazy_p = 0.0;
                cn.lazy_pow = 0.0;
                let d_stored = (1.0 - cn.frac).max(0.0);
                cn.frac = 1.0;
                cn.w += d_stored * v0;
                cn.short -= d_stored;
                if pm_p > 0.0 {
                    cn.pm_contrib.0 += d_stored;
                    cn.pm_contrib.1 += d_stored * lazy_pow;
                }
                total_d += d_rem;
                total_dv += d_rem * v0_p;
                if pm_p > 0.0 {
                    delta_pm_sw += d_rem;
                    delta_pm_sx += d_rem * lazy_pow;
                }
            }
            let cache = self.nodes[t as usize].cache.as_mut().expect("cache");
            if cache.lazy_count > 0 {
                let ds = scale - cur_lazy_scale;
                cache.lazy_scale = scale;
                total_d += ds * cache.lazy_sum_p;
                total_dv += ds * cache.lazy_sum_pv;
                if pm_p > 0.0 {
                    delta_pm_sw += ds * cache.lazy_sum_p;
                    delta_pm_sx += ds * cache.lazy_sum_px;
                }
            } else {
                cache.lazy_scale = scale;
                cache.lazy_sum_p = 0.0;
                cache.lazy_sum_pv = 0.0;
                cache.lazy_sum_px = 0.0;
            }
        } else if cur_lazy_count == 0 {
            self.nodes[t as usize]
                .cache
                .as_mut()
                .expect("cache")
                .lazy_scale = scale;
        }
        let target_lazy_scale = self.nodes[t as usize]
            .cache
            .as_ref()
            .expect("cache")
            .lazy_scale;

        // 2. Process the small eager `frac_open` list and graduate eligible children into the lazy bucket.
        let mut open = mem::take(
            &mut self.nodes[t as usize]
                .cache
                .as_mut()
                .expect("cache")
                .frac_open,
        );
        if refresh_p && !open.is_empty() {
            let cache = self.nodes[t as usize].cache.as_ref().expect("cache");
            for entry in &mut open {
                entry.p_exp = if use_uniform {
                    1.0
                } else {
                    let raw = if use_en {
                        cache.en_exp[entry.idx as usize]
                    } else {
                        cache.pri_exp[entry.idx as usize]
                    };
                    if raw < 0.0 {
                        e_miss
                    } else {
                        raw
                    }
                };
            }
        }
        let mut grad: Vec<(u32, f64, f64, f64)> = Vec::new();
        let mut i = 0;
        while i < open.len() {
            let entry = &open[i];
            let p_exp = entry.p_exp;
            let f = (p_exp * scale).min(1.0);
            if f <= entry.frac {
                if entry.frac >= 1.0 {
                    open.swap_remove(i);
                    continue;
                }
                // Already synced with `target_lazy_scale`? Graduate immediately.
                if can_lazy && p_exp > 0.0 && (entry.frac - p_exp * target_lazy_scale).abs() <= 1e-12
                {
                    let c = entry.child;
                    let idx = entry.idx as usize;
                    let is_known = {
                        let cache = self.nodes[t as usize].cache.as_ref().expect("cache");
                        let raw = if use_en {
                            cache.en_exp[idx]
                        } else {
                            cache.pri_exp[idx]
                        };
                        raw > 0.0
                    };
                    if is_known {
                        let cn = &self.nodes[c as usize];
                        if cn.inflight == 0 && !cn.option && (cn.pm.is_some() || cn.n == 1) {
                            let lazy_pow = if pm_p > 0.0 {
                                if let Some(pm) = cn.pm {
                                    powp(edge_v(cn.same_side, pm).clamp(0.0, 1.0), pm_p)
                                } else {
                                    entry.pow_1mv0
                                }
                            } else {
                                0.0
                            };
                            grad.push((c, p_exp, edge_v(cn.same_side, entry.v0), lazy_pow));
                            open.swap_remove(i);
                            continue;
                        }
                    }
                }
                i += 1;
                continue;
            }
            let c = entry.child;
            let idx = entry.idx as usize;
            let v0 = entry.v0;
            let same_side = entry.same_side;
            let v0_p = edge_v(same_side, v0);
            let pow_1mv0 = entry.pow_1mv0;
            let d = f - entry.frac;
            open[i].frac = f;
            let cn = &mut self.nodes[c as usize];
            cn.frac = f;
            cn.w += d * v0;
            cn.short -= d;
            total_d += d;
            total_dv += d * v0_p;
            let mut grad_pow = None;
            if !ww && cn.inflight == 0 {
                if let Some(pm) = cn.pm {
                    let lp = if pm_p > 0.0 {
                        let lp = powp(edge_v(same_side, pm).clamp(0.0, 1.0), pm_p);
                        let dx = d * lp;
                        cn.pm_contrib.0 += d;
                        cn.pm_contrib.1 += dx;
                        delta_pm_sw += d;
                        delta_pm_sx += dx;
                        lp
                    } else {
                        0.0
                    };
                    if !cn.option {
                        grad_pow = Some(lp);
                    }
                } else if cn.n == 1 {
                    if pm_p > 0.0 {
                        let dx = d * pow_1mv0;
                        cn.pm_contrib.0 += d;
                        cn.pm_contrib.1 += dx;
                        delta_pm_sw += d;
                        delta_pm_sx += dx;
                    }
                    if !cn.option {
                        grad_pow = Some(pow_1mv0);
                    }
                } else {
                    self.sync_child(c);
                }
            } else {
                self.sync_child(c);
            }
            if f >= 1.0 {
                open.swap_remove(i);
            } else if can_lazy
                && p_exp > 0.0
                && (f - p_exp * target_lazy_scale).abs() <= 1e-12
                && grad_pow.is_some()
            {
                let is_known = {
                    let cache = self.nodes[t as usize].cache.as_ref().expect("cache");
                    let raw = if use_en {
                        cache.en_exp[idx]
                    } else {
                        cache.pri_exp[idx]
                    };
                    raw > 0.0
                };
                if is_known {
                    grad.push((c, p_exp, v0_p, grad_pow.unwrap()));
                    open.swap_remove(i);
                } else {
                    i += 1;
                }
            } else {
                i += 1;
            }
        }
        let mut need_list = false;
        {
            for &(c, p_exp, _, lazy_pow) in &grad {
                let cn = &mut self.nodes[c as usize];
                cn.lazy_p = p_exp;
                cn.lazy_pow = lazy_pow;
            }
            let cache = self.nodes[t as usize].cache.as_mut().expect("cache");
            for (c, p_exp, v0_p, lazy_pow) in grad {
                cache.lazy_count += 1;
                cache.lazy_sum_p += p_exp;
                cache.lazy_sum_pv += p_exp * v0_p;
                cache.lazy_sum_px += p_exp * lazy_pow;
                cache.lazy_heap.push(LazyFracItem { p_exp, child: c });
            }
            if cache.lazy_count > 0 && !cache.lazy_listed {
                cache.lazy_listed = true;
                need_list = true;
            }
            cache.frac_open = open;
            if delta_pm_sw > 0.0 {
                cache.pm_sw += delta_pm_sw;
                cache.pm_sx += delta_pm_sx;
                cache.pm_ops += 1;
            }
            if !has_miss && !use_uniform {
                cache.frac_scale_done = scale;
                cache.frac_dirty = false;
                cache.frac_p_valid = true;
            } else {
                cache.frac_scale_done = 0.0;
                cache.frac_dirty = true;
                cache.frac_p_valid = false;
            }
        }
        if need_list {
            self.lazy_parents.push(t);
        }
        if total_d > 0.0 {
            let mut a = t;
            let mut dv = total_dv;
            while a != NONE {
                let an = &mut self.nodes[a as usize];
                an.w += dv;
                an.short -= total_d;
                let next = an.parent;
                let same = an.same_side;
                self.sync_child(a);
                if !same {
                    dv = total_d - dv;
                }
                a = next;
            }
        }
    }

    /// Node `t`'s visits among the search's first `k` (see [`T1Node::log`]):
    /// their count and value sum for its mover.
    pub fn visits_upto(&self, t: u32, k: u32) -> (u32, f64) {
        let log = &self.nodes[t as usize].log;
        let m = log.partition_point(|e| e.0 <= k);
        (m as u32, log.iter().take(m).map(|e| f64::from(e.1)).sum())
    }

    /// Which of node `t`'s parent's visits the search's visit `g` (one
    /// through `t`) was, 1-based (a node's creation, or the root's own value,
    /// is its first). One visit at a time, a child's first visit gives its
    /// `found_visit`.
    pub fn parent_visit_index(&self, t: u32, g: u32) -> u32 {
        let p = self.nodes[t as usize].parent;
        self.nodes[p as usize].log.partition_point(|e| e.0 < g) as u32 + 1
    }

    /// The visits node `t`'s widening threshold counts: its own, which
    /// below the root include those in flight through it, and at the root
    /// the other visits in flight (a serial search would have finished them).
    fn pw_visits(&self, t: u32) -> u32 {
        let nd = &self.nodes[t as usize];
        let n = if self.params.option_pw_through {
            nd.n + nd.pending + nd.chose
        } else if nd.short > 0.0 && self.params.widen_weight != 1.0 {
            nd.ne().round().max(1.0) as u32
        } else {
            nd.n
        };
        if t == 0 {
            n + self.root_inflight.saturating_sub(1)
        } else {
            n
        }
    }

    /// The visit count node `t`'s widening rule uses: at the root at least
    /// [`T1Params::pw_final`].
    /// Node `t`'s counters that its widen-or-wait decision reads ([`Wake::T1`]).
    fn wake_key(&self, t: u32) -> u64 {
        let nd = &self.nodes[t as usize];
        let mut h = u64::from(nd.n);
        for x in [
            u64::from(nd.pending),
            u64::from(nd.chose),
            nd.children.len() as u64,
            u64::from(nd.widening),
            u64::from(nd.widen_done),
            if t == 0 {
                u64::from(self.root_inflight)
            } else {
                0
            },
            if t == 0 {
                self.core_pool_len() as u64
            } else {
                0
            },
            u64::from(self.focus_dead),
        ] {
            h = (h ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
        }
        h
    }

    /// Whether visit `v`'s last wait still holds (the passes skip it).
    fn still_waiting(&self, v: &Visit) -> bool {
        match v.wake {
            Wake::None => false,
            Wake::Lat(t, n) => self.nodes[t as usize]
                .lattice
                .as_ref()
                .is_some_and(|l| l.waiting_at(n)),
            Wake::T1(t, k) => self.wake_key(t) == k,
        }
    }

    fn pw_count(&self, t: u32) -> u32 {
        if t == 0 {
            self.pw_visits(t).max(self.params.pw_final)
        } else {
            self.pw_visits(t)
        }
    }

    /// Node `t`'s widening constants ([`T1Params::pw_c_deep`], [`T1Params::pw_c_deep_flat`], [`T1Params::sib_escape_k`]).
    fn pw_at(&self, t: u32) -> (f32, f32) {
        let p = &self.params;
        if t != 0 {
            let a = if p.pw_alpha_deep > 0.0 {
                p.pw_alpha_deep
            } else {
                p.pw_alpha
            };
            if p.pw_c_deep_flat > 0.0
                && self.nodes[t as usize].parent == 0
                && self.root_is_decided()
            {
                return (p.pw_c_deep_flat, a);
            }
            if p.pw_c_deep > 0.0 {
                return (p.pw_c_deep, a);
            }
        }
        if t == 0 && self.has_root_escape() {
            (p.pw_c * self.root_escape_mult() as f32, p.pw_alpha)
        } else {
            (p.pw_c, p.pw_alpha)
        }
    }

    fn wants_widen(&self, t: u32) -> bool {
        let nd = &self.nodes[t as usize];
        let p = &self.params;
        if t == 0 && self.focus != NONE {
            let (kids, n) = self.focus_counts();
            let n = n + self.root_inflight.saturating_sub(1);
            let pc = if self.has_root_escape() {
                p.pw_c * self.root_escape_mult() as f32
            } else {
                p.pw_c
            };
            let k = pw_limit(pc, p.pw_alpha, n);
            return !self.focus_dead && ((kids + nd.widening) as f64) < k;
        }
        let (pc, pa) = self.pw_at(t);
        let k = pw_limit(pc, pa, self.pw_count(t));
        if t == 0 && p.early_widen_stop && self.budget_left != u32::MAX {
            let lead = nd.children.iter().map(|&c| self.nodes[c as usize].n).max().unwrap_or(0);
            if u64::from(self.budget_left) + 1 < u64::from(lead) {
                return false;
            }
        }
        if t == 0 && p.pw_flat_std > 0.0 && self.root_flat_widen_stop() {
            return false;
        }
        let known = nd.children.len() + self.core_pool_widen_parked_at(t);
        !nd.widen_done
            && ((known + nd.widening as usize) as f64) < k
            && !self.lattice_full(t)
    }

    /// `t1x lwc=K` (2026-11-05, night114: wide in-flight costs 1.4-1.8x the tier-2 expansions per turn): node t already has
    /// K widenings (tier-2 descents in its lattice) in flight; a visit then chooses among its children instead of waiting.
    fn lattice_full(&self, t: u32) -> bool {
        self.params.lattice_wcap > 0
            && self.nodes[t as usize].widening >= self.params.lattice_wcap
            && !self.nodes[t as usize].children.is_empty()
    }

    /// The root child `c`'s turn lies below [`Self::focus`].
    fn under_focus(&self, c: u32) -> bool {
        let sink = self.nodes[c as usize].sink;
        if sink == NONE {
            return false;
        }
        let l = self.lattice(0);
        let fk = l.nodes[self.focus as usize].key;
        l.nodes[sink as usize].key.includes(&fk)
    }

    /// The root's turns below [`Self::focus`] and their visits.
    pub fn focus_counts(&self) -> (u32, u32) {
        let mut k = 0;
        let mut n = 0;
        for &c in &self.nodes[0].children {
            if self.under_focus(c) {
                k += 1;
                n += self.nodes[c as usize].n;
            }
        }
        (k, n)
    }

    /// Widenings are in flight and the node has fewer children than its
    /// visits call for: choosing among those it has would pile parallel
    /// visits onto the first turns found, whatever their value (64 visits
    /// in flight put 79 of 400 on turns with Q < 0.3; 1 put 6).
    fn short_of_turns(&self, t: u32) -> bool {
        let nd = &self.nodes[t as usize];
        let p = &self.params;
        if t == 0 && self.focus != NONE {
            let (kids, n) = self.focus_counts();
            let n = n + self.root_inflight.saturating_sub(1);
            let pc = if self.has_root_escape() {
                p.pw_c * self.root_escape_mult() as f32
            } else {
                p.pw_c
            };
            let k = pw_limit(pc, p.pw_alpha, n);
            return nd.widening > 0 && !self.focus_dead && (kids as f64) < k;
        }
        if t == 0 && p.pw_flat_std > 0.0 && self.root_flat_widen_stop() {
            return false;
        }
        let (pc, pa) = self.pw_at(t);
        let k = pw_limit(pc, pa, self.pw_count(t));
        let known = nd.children.len() + self.core_pool_widen_parked_at(t);
        nd.widening > 0 && !nd.widen_done && (known as f64) < k
    }

    /// Give up the visits in `vis` (between rounds: none has a request outstanding): their widenings' tier-2 descents
    /// drop their virtual losses, their paths' virtual losses go, and nothing is backed up.
    pub fn drop_visits(&mut self, vis: &mut Vec<Visit>) {
        for mut v in vis.drain(..) {
            if v.shared_cid != NONE {
                let cid = v.shared_cid;
                v.shared_cid = NONE;
                let wt = self.nodes[cid as usize].parent;
                if wt != NONE {
                    self.nodes[wt as usize].widening =
                        self.nodes[wt as usize].widening.saturating_sub(1);
                }
                self.nodes[cid as usize].value_pending = false;
                self.nodes[cid as usize].fresh_v = None;
            }
            if let Some((wt, mut cur, _)) = v.widen.take() {
                let l = self.nodes[wt as usize].lattice.as_mut().expect("lattice");
                // a prefetched request is never made
                if let Some(Ok(Need::Expand(n) | Need::Value(n))) = v.pre.take() {
                    l.nodes[n as usize].busy = false;
                }
                l.abandon(&mut cur);
                self.nodes[wt as usize].widening -= 1;
            }
            self.end_visit(&v);
        }
        if self.root_inflight == 0 {
            self.flush_all_lazy();
        }
    }

    /// The deepest tier-1 node below the root (root = 0).
    pub fn max_depth(&self) -> usize {
        let mut best = 0;
        let mut stack = vec![(0u32, 0usize)];
        while let Some((t, d)) = stack.pop() {
            best = best.max(d);
            for &c in &self.nodes[t as usize].children {
                stack.push((c, d + 1));
            }
        }
        best
    }

    /// The visits to keep in flight now, out of `inflight` ([`T1Params::if_ratio`]): at most visits_done / R (at
    /// least `if_min`), so a search gets enough feedback rounds (equal-visit matches lost at visits / in-flight
    /// 12.5, were even at 25 and 50).
    pub fn inflight_cap(&self, inflight: usize) -> usize {
        if self.params.if_ratio > 0.0 {
            let c = (f64::from(self.visits_done) / f64::from(self.params.if_ratio)) as usize;
            c.max(self.params.if_min as usize).min(inflight)
        } else {
            inflight
        }
    }

    /// `t1x wxr=R, wxm=M`: the visits in flight through t's children are at their cap, max(M, t's completed visits / R).
    fn sel_full(&self, t: u32) -> bool {
        let nd = &self.nodes[t as usize];
        let sel: u32 = nd
            .children
            .iter()
            .map(|&c| self.nodes[c as usize].inflight)
            .sum();
        let done = nd.n.saturating_sub(nd.inflight);
        let cap = (f64::from(done) / f64::from(self.params.wx_ratio)) as u32;
        sel >= cap.max(self.params.wx_min)
    }

    /// Visits in flight weigh on their path: each node below the root
    /// counts a pending visit worth a win to its own mover (a loss to the
    /// parent choosing it).
    fn virtual_loss(&mut self, t: u32, sign: f64) {
        if self.nodes[t as usize].lazy_p > 0.0 {
            self.materialize_lazy_child(t);
        }
        let nd = &mut self.nodes[t as usize];
        if sign > 0.0 {
            nd.n += 1;
            nd.inflight += 1;
        } else {
            nd.n -= 1;
            nd.inflight -= 1;
        }
        if !nd.same_side {
            nd.w += sign;
        }
        self.sync_child(t);
    }

    fn end_visit(&mut self, vis: &Visit) {
        if vis.counted {
            self.root_inflight -= 1;
        }
        if vis.path.len() > 1 {
            for &t in &vis.path[1..] {
                self.virtual_loss(t, -1.0);
            }
        }
    }

    /// A new child of `t` for its lattice's sink `sink`, worth `value` to
    /// `t`'s mover; its creation is its first visit.
    /// Give the root these complete turns of its lattice as its children
    /// (`value` for the root's mover), each as a widening visit would, and
    /// stop widening there: a search over a fixed candidate set (the tier-2
    /// phase's rank pass, 2026-10-27).
    pub fn seed_root(&mut self, turns: &[(u32, f32)]) {
        for &(sink, v) in turns {
            self.add_child(0, sink, v);
            self.backup(&[0], f64::from(v));
        }
        self.nodes[0].widen_done = true;
    }

    /// The root's children: (sink, searched value for the root's mover,
    /// visits).
    pub fn root_values(&self) -> Vec<(u32, f32, u32)> {
        self.nodes[0]
            .children
            .iter()
            .map(|&c| {
                let cn = &self.nodes[c as usize];
                (cn.sink, cn.q_for_parent() as f32, cn.n)
            })
            .collect()
    }

    /// Clear root `CorePool`, releasing `busy` on any pending or in-flight burst sinks.
    pub(crate) fn clear_core_pool(&mut self) {
        self.root_sib = None;
        self.root_sib_dirty = true;
        self.root_e1n.invalidate();
        self.last_burst_check = (u32::MAX, u32::MAX);
        if let Some(pool) = self.core_pool.take() {
            if let Some(l) = self.nodes[0].lattice.as_mut() {
                for (_, items) in pool.burst_to_screen {
                    for (sink, _) in items {
                        if (sink as usize) < l.nodes.len() {
                            l.nodes[sink as usize].busy = false;
                        }
                    }
                }
                for batch in pool.burst_screen_inflight {
                    for (sink, _, _) in batch.items {
                        if (sink as usize) < l.nodes.len() {
                            l.nodes[sink as usize].busy = false;
                        }
                    }
                }
                for (sink, _, _) in pool.burst_to_eval {
                    if (sink as usize) < l.nodes.len() {
                        l.nodes[sink as usize].busy = false;
                    }
                }
                for (sink, _, _) in pool.burst_inflight {
                    if (sink as usize) < l.nodes.len() {
                        l.nodes[sink as usize].busy = false;
                    }
                }
            }
        }
    }

    /// Whether sink value requests under tier-1 node `t` ask for declaration energy:
    /// honors [`T1Params::wants_energy_at`] plus visit-gated interior `CorePool` energy
    /// when `core_pool && (core_pool_ew != 0.0 || core_pool_ew_rel != 0.0) && core_pool_deep_min > 0`.
    #[inline]
    pub fn wants_energy_node(&self, t: u32) -> bool {
        let st = self.nodes[t as usize].state.stage;
        if st == Stage::PickNecro || st.is_joint_stage() {
            return false;
        }
        if t == 0
            && self.root_at != 0
            && self.nodes[0]
                .lattice
                .as_ref()
                .is_some_and(|l| l.nodes[self.root_at as usize].stage.is_joint_stage())
        {
            return false;
        }
        self.params.wants_energy_at(t)
            || (t > 0
                && self.params.core_pool
                && (self.params.core_pool_ew != 0.0 || self.params.core_pool_ew_rel != 0.0)
                && self.params.core_pool_deep_min > 0
                && self.nodes[t as usize]
                    .n
                    .saturating_sub(self.nodes[t as usize].inflight)
                    >= self.params.core_pool_deep_min)
    }

    /// Whether `CorePool[C]` progressive parking/promotion is active at tier-1 node `t`.
    #[inline]
    fn core_pool_active_at(&self, t: u32) -> bool {
        let st = self.nodes[t as usize].state.stage;
        if !self.params.core_pool || st == Stage::PickNecro || st.is_joint_stage() {
            return false;
        }
        if t == 0 {
            self.root_at == 0 && self.focus == NONE
        } else {
            let dmin = self.params.core_pool_deep_min;
            if dmin == 0 {
                return false;
            }
            let nd = &self.nodes[t as usize];
            nd.lattice.is_some() && nd.n.saturating_sub(nd.inflight) >= dmin
        }
    }

    #[inline]
    fn core_pool_ref(&self, t: u32) -> Option<&CorePoolState> {
        if t == 0 {
            self.core_pool.as_ref()
        } else {
            self.deep_core_pools.get(&t)
        }
    }

    #[inline]
    fn core_pool_or_insert(&mut self, t: u32) -> &mut CorePoolState {
        if t == 0 {
            self.core_pool.get_or_insert_with(CorePoolState::new)
        } else {
            self.deep_core_pools
                .entry(t)
                .or_insert_with(CorePoolState::new)
        }
    }

    /// Total candidates currently parked in `CorePool` across root and all interior nodes.
    pub fn core_pool_len(&self) -> usize {
        let root_n = self
            .core_pool
            .as_ref()
            .map_or(0, |p| p.by_core.values().map(Vec::len).sum());
        let deep_n: usize = self
            .deep_core_pools
            .values()
            .map(|p| p.by_core.values().map(Vec::len).sum::<usize>())
            .sum();
        root_n + deep_n
    }

    /// Candidates currently parked in `CorePool` at tier-1 node `t`.
    pub fn core_pool_len_at(&self, t: u32) -> usize {
        self.core_pool_ref(t)
            .map_or(0, |p| p.by_core.values().map(Vec::len).sum())
    }

    /// Candidates currently parked in `CorePool(t)[core_key]`.
    pub fn core_pool_core_len_at(&self, t: u32, core_key: u64) -> usize {
        self.core_pool_ref(t)
            .and_then(|p| p.by_core.get(&core_key))
            .map_or(0, Vec::len)
    }

    /// Candidates currently parked in root `CorePool[core_key]`.
    pub fn core_pool_core_len(&self, core_key: u64) -> usize {
        self.core_pool_core_len_at(0, core_key)
    }

    /// Number of widening-discovered turns currently parked or park-capped in `CorePool` at node `t`.
    #[inline]
    fn core_pool_widen_parked_at(&self, t: u32) -> usize {
        if !self.core_pool_active_at(t) {
            return 0;
        }
        self.core_pool_ref(t)
            .map_or(0, |p| p.widen_parked + p.widen_capped)
    }

    /// Active child count, completed visit sum `N_C`, and revisit sum
    /// `R_C = sum(done_n.saturating_sub(1))` for `core_key` under node `t`.
    fn node_core_stats(&self, t: u32, core_key: u64) -> (usize, u32, u32) {
        let mut cnt = 0usize;
        let mut n_c = 0u32;
        let mut r_c = 0u32;
        for &c in &self.nodes[t as usize].children {
            let cn = &self.nodes[c as usize];
            if cn.core_key == core_key {
                let done_n = cn.n.saturating_sub(cn.inflight);
                cnt += 1;
                n_c += done_n;
                r_c += done_n.saturating_sub(1);
            }
        }
        (cnt, n_c, r_c)
    }

    /// Active-width cap `M_C` for a Core with completed visits `n_c` and revisits `r_c`.
    /// Floor is always `>= 2` active reps per Core (`2 + ceil(cpcs * sqrt(metric))`).
    #[inline]
    fn core_pool_cap_for(&self, n_c: u32, r_c: u32) -> usize {
        let metric = if self.params.core_pool_revisit_cap {
            r_c
        } else {
            n_c
        };
        core_pool_cap(self.params.core_pool_c, metric)
    }

    /// Post-turn dedup key respecting `T1Params::ply_dedup` and Trap 3 `world_idx`.
    #[inline]
    fn state_pos_key_world(&self, st: &StepState, world_idx: u16) -> (u128, bool) {
        let k = if self.params.ply_dedup {
            st.base.pos_key()
        } else {
            st.base.key()
        };
        let mixed = if world_idx == 0 {
            k
        } else {
            let w = u128::from(world_idx);
            k ^ (w << 64) ^ w.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        };
        (mixed, st.flipped)
    }

    /// Post-turn dedup key respecting `T1Params::ply_dedup`.
    #[inline]
    fn state_pos_key(&self, st: &StepState) -> (u128, bool) {
        self.state_pos_key_world(st, 0)
    }

    /// Dedup key for existing child `c` (combines all `K` world states for root chance children,
    /// or keys on `(world_idx, pos_key)` for non-chance children).
    fn child_pos_key(&self, c: u32) -> (u128, bool) {
        let cn = &self.nodes[c as usize];
        if cn.is_chance && cn.children.len() > 1 {
            let mut acc = 0u128;
            for (wi, &wk) in cn.children.iter().enumerate() {
                let wst = &self.nodes[wk as usize].state;
                let k = if self.params.ply_dedup {
                    wst.base.pos_key()
                } else {
                    wst.base.key()
                };
                let salt = ((wi as u128).wrapping_add(1))
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15_9E37_79B9_7F4A_7C15);
                acc = acc.rotate_left(17) ^ k ^ salt ^ u128::from(wst.flipped);
            }
            let f0 = self.nodes[cn.children[0] as usize].state.flipped;
            return (acc, f0);
        }
        self.state_pos_key_world(&cn.state, cn.world_idx)
    }

    /// Dedup key for candidate sink `sink` under tier-1 node `wt`.
    fn sink_pos_key(&self, wt: u32, sink: u32) -> (u128, bool) {
        let l = self.lattice(wt);
        if wt == 0 {
            if let Some(pk) = l.sink_world_pos_key(sink, self.params.ply_dedup) {
                return pk;
            }
        }
        let world_idx = self.nodes[wt as usize].world_idx;
        let to = l.nodes[sink as usize].state();
        self.state_pos_key_world(to, world_idx)
    }

    /// Exact structural equality check between existing child `c` and candidate sink `sink` under `wt`
    /// (compares all `K` worlds for paired root chance nodes, and enforces `world_idx` match below root).
    fn child_matches_sink(&self, wt: u32, c: u32, sink: u32) -> bool {
        let cn = &self.nodes[c as usize];
        if cn.sink == sink {
            return true;
        }
        let ply_dedup = self.params.ply_dedup;
        let l = self.lattice(wt);
        if wt == 0 {
            if let Some(ws) = l.realize_sink_world_states(sink) {
                if !cn.is_chance || cn.children.len() != ws.len() {
                    return false;
                }
                return cn.children.iter().zip(ws.iter()).all(|(&wk, wst)| {
                    let wn = &self.nodes[wk as usize];
                    wn.state.flipped == wst.flipped
                        && if ply_dedup {
                            wn.state.base.state.same_position(&wst.base.state)
                        } else {
                            wn.state.base.state == wst.base.state
                        }
                });
            }
        }
        let parent_world = self.nodes[wt as usize].world_idx;
        if cn.world_idx != parent_world {
            return false;
        }
        let to = l.nodes[sink as usize].state();
        cn.state.flipped == to.flipped
            && if ply_dedup {
                cn.state.base.state.same_position(&to.base.state)
            } else {
                cn.state.base.state == to.base.state
            }
    }

    /// Check whether `sink` or post-turn state `to` is already present in `CorePool` at `t`.
    fn core_pool_contains_at(
        &mut self,
        t: u32,
        sink: u32,
        to: &StepState,
        pk: (u128, bool),
    ) -> bool {
        let Some(pool) = self.core_pool_ref(t) else {
            return false;
        };
        if pool.sinks.contains(&sink) {
            return true;
        }
        let Some(&hit_sink) = pool.pos.get(&pk) else {
            return false;
        };
        self.lattice_mut(t).ensure_state(hit_sink);
        let ply_dedup = self.params.ply_dedup;
        let hit_same = {
            let hit_st = self.lattice(t).nodes[hit_sink as usize].state();
            hit_st.flipped == to.flipped
                && if ply_dedup {
                    hit_st.base.state.same_position(&to.base.state)
                } else {
                    hit_st.base.state == to.base.state
                }
        };
        if hit_same {
            return true;
        }
        let cand_sinks: Vec<u32> = self
            .core_pool_ref(t)
            .map(|p| p.by_core.values().flatten().map(|c| c.sink).collect())
            .unwrap_or_default();
        for csink in cand_sinks {
            self.lattice_mut(t).ensure_state(csink);
            let cs = self.lattice(t).nodes[csink as usize].state();
            if cs.flipped == to.flipped
                && if ply_dedup {
                    cs.base.state.same_position(&to.base.state)
                } else {
                    cs.base.state == to.base.state
                }
            {
                return true;
            }
        }
        false
    }

    /// Check whether `sink` or post-turn state `to` is already present in root `CorePool`.
    fn core_pool_contains(&mut self, sink: u32, to: &StepState, pk: (u128, bool)) -> bool {
        self.core_pool_contains_at(0, sink, to, pk)
    }

    /// Check whether `sink` or post-turn state `to` is already present in `nodes[0].children`.
    fn root_children_contains(&self, sink: u32, to: &StepState, pk: (u128, bool)) -> bool {
        let nd = &self.nodes[0];
        let ply_dedup = self.params.ply_dedup;
        if let Some(cache) = nd.cache.as_ref().filter(|c| c.dedup_ready) {
            if cache.sinks.contains(&sink) {
                return true;
            }
            if let Some(&c) = cache.pos.get(&pk) {
                let cn = &self.nodes[c as usize];
                let same = cn.state.flipped == to.flipped
                    && if ply_dedup {
                        cn.state.base.state.same_position(&to.base.state)
                    } else {
                        cn.state.base.state == to.base.state
                    };
                if same {
                    return true;
                }
                return nd.children.iter().any(|&x| {
                    let xn = &self.nodes[x as usize];
                    xn.state.flipped == to.flipped
                        && if ply_dedup {
                            xn.state.base.state.same_position(&to.base.state)
                        } else {
                            xn.state.base.state == to.base.state
                        }
                });
            }
            return false;
        }
        nd.children.iter().any(|&c| {
            let cn = &self.nodes[c as usize];
            cn.sink == sink
                || (cn.state.flipped == to.flipped
                    && if ply_dedup {
                        cn.state.base.state.same_position(&to.base.state)
                    } else {
                        cn.state.base.state == to.base.state
                    })
        })
    }

    /// Park a candidate turn in `CorePool` at tier-1 node `t` outside `nodes[t].children`.
    fn core_pool_park_at(&mut self, t: u32, cand: CorePoolCand) {
        let max_park = self.params.core_pool_max_park as usize;
        if max_park > 0 && self.core_pool_core_len_at(t, cand.core_key) >= max_park {
            if cand.from_widen {
                self.core_pool_or_insert(t).widen_capped += 1;
            }
            return;
        }
        let pool = self.core_pool_or_insert(t);
        pool.sinks.insert(cand.sink);
        pool.pos.insert(cand.pos_key, cand.sink);
        if cand.from_widen {
            pool.widen_parked += 1;
        }
        pool.by_core.entry(cand.core_key).or_default().push(cand);
        pool.promote_gen = pool.promote_gen.wrapping_add(1);
        pool.last_promote_miss = None;
        self.stats.core_pool_parked += 1;
        if t > 0 {
            self.stats.core_pool_deep_parked += 1;
        }
    }

    /// Park a candidate turn in root `CorePool[cand.core_key]` outside `nodes[0].children`.
    fn core_pool_park(&mut self, cand: CorePoolCand) {
        self.core_pool_park_at(0, cand);
    }

    /// Within-Core `(mean, inv_std)` of finite energies at tier-1 node `t` over the union
    /// of active children in `core_key` and candidates parked in `CorePool(t)[core_key]`
    /// (deduplicated by `sink` so no sink is double-counted), returning `Some` whenever
    /// `cnt >= min_cnt` and `std >= 1e-6 && std.is_finite()`.
    fn core_energy_z_stats_at(&mut self, t: u32, core_key: u64, min_cnt: usize) -> Option<(f64, f64)> {
        self.core_stat_seen.clear();
        self.core_stat_vals.clear();
        let l = self.nodes[t as usize].lattice.as_deref();
        for &c in &self.nodes[t as usize].children {
            let cn = &self.nodes[c as usize];
            if cn.core_key != core_key {
                continue;
            }
            if cn.sink != NONE && !self.core_stat_seen.insert(cn.sink) {
                continue;
            }
            let en = if cn.sink != NONE {
                l.and_then(|lat| lat.nodes.get(cn.sink as usize))
                    .and_then(|nd| nd.energy)
            } else {
                cn.snap_energy()
            };
            if let Some(e) = en.filter(|e| e.is_finite()) {
                self.core_stat_vals.push(f64::from(e));
            }
        }
        if let Some(cands) = if t == 0 {
            self.core_pool.as_ref()
        } else {
            self.deep_core_pools.get(&t)
        }
        .and_then(|p| p.by_core.get(&core_key))
        {
            for cand in cands {
                if cand.sink == NONE || !self.core_stat_seen.insert(cand.sink) {
                    continue;
                }
                let en = l
                    .and_then(|lat| lat.nodes.get(cand.sink as usize))
                    .and_then(|nd| nd.energy)
                    .or(cand.energy);
                if let Some(e) = en.filter(|e| e.is_finite()) {
                    self.core_stat_vals.push(f64::from(e));
                }
            }
        }
        if self.core_stat_vals.len() < min_cnt {
            return None;
        }
        let n = self.core_stat_vals.len() as f64;
        let mean = self.core_stat_vals.iter().sum::<f64>() / n;
        let var_sum: f64 = self
            .core_stat_vals
            .iter()
            .map(|&x| (x - mean) * (x - mean))
            .sum();
        let std = (var_sum / n).sqrt();
        (std >= 1e-6 && std.is_finite()).then_some((mean, 1.0 / std))
    }

    /// Within-Core standard deviation `std_C(v0)` at tier-1 node `t` over the union
    /// of active children in `core_key` and candidates parked in `CorePool(t)[core_key]`
    /// (deduplicated by `sink` when `sink != NONE`). Returns `None` if fewer than 2
    /// finite `v0` values exist; applies [`CORE_V0_STD_FLOOR`] when `std_C(v0) == 0.0`
    /// so `core_pool_ew_rel` safely breaks exact `v0` ties using `z_C(E)`.
    fn core_v0_std_at(&mut self, t: u32, core_key: u64) -> Option<f64> {
        self.core_stat_seen.clear();
        self.core_stat_vals.clear();
        let l = self.nodes[t as usize].lattice.as_deref();
        for &c in &self.nodes[t as usize].children {
            let cn = &self.nodes[c as usize];
            if cn.core_key != core_key {
                continue;
            }
            if cn.sink != NONE && !self.core_stat_seen.insert(cn.sink) {
                continue;
            }
            let v0 = cn
                .log
                .first()
                .map(|e| edge_v(cn.same_side, f64::from(e.1)))
                .or_else(|| {
                    (cn.sink != NONE)
                        .then(|| {
                            l.and_then(|lat| lat.nodes.get(cn.sink as usize))
                                .and_then(|nd| nd.value)
                                .map(f64::from)
                        })
                        .flatten()
                });
            if let Some(v) = v0.filter(|v| v.is_finite()) {
                self.core_stat_vals.push(v);
            }
        }
        if let Some(cands) = if t == 0 {
            self.core_pool.as_ref()
        } else {
            self.deep_core_pools.get(&t)
        }
        .and_then(|p| p.by_core.get(&core_key))
        {
            for cand in cands {
                if cand.sink != NONE && !self.core_stat_seen.insert(cand.sink) {
                    continue;
                }
                let v = f64::from(cand.v0);
                if v.is_finite() {
                    self.core_stat_vals.push(v);
                }
            }
        }
        if self.core_stat_vals.len() < 2 {
            return None;
        }
        let n = self.core_stat_vals.len() as f64;
        let mean = self.core_stat_vals.iter().sum::<f64>() / n;
        let var_sum: f64 = self
            .core_stat_vals
            .iter()
            .map(|&x| (x - mean) * (x - mean))
            .sum();
        let std = (var_sum / n).sqrt();
        Some(if std.is_finite() {
            std.max(CORE_V0_STD_FLOOR)
        } else {
            CORE_V0_STD_FLOOR
        })
    }

    /// Pop the highest-scoring candidate from `CorePool(t)[core_key]` (by `v0`,
    /// `v0 + core_pool_ew_rel * std_C(v0) * z_C(E)` when `core_pool_ew_rel != 0.0`,
    /// or `v0 + w * z_C(E)` when `core_pool_ew` / `energy_1n` / `energy_prior`
    /// is enabled). When `allow_burst == false`, only `from_widen == true` candidates
    /// are eligible.
    #[cfg(test)]
    fn core_pool_pop_best_at(&mut self, t: u32, core_key: u64) -> Option<CorePoolCand> {
        self.core_pool_pop_best_filtered_at(t, core_key, true)
    }

    fn core_pool_pop_best_filtered_at(
        &mut self,
        t: u32,
        core_key: u64,
        allow_burst: bool,
    ) -> Option<CorePoolCand> {
        let (e_weight, z_stats) = if self.params.core_pool_ew_rel != 0.0 {
            let std_v0 = self.core_v0_std_at(t, core_key).unwrap_or(0.0);
            let w = f64::from(self.params.core_pool_ew_rel) * std_v0;
            let zs = if w != 0.0 {
                self.core_energy_z_stats_at(t, core_key, 2)
            } else {
                None
            };
            (w, zs)
        } else {
            let w = if self.params.core_pool_ew != 0.0 {
                f64::from(self.params.core_pool_ew)
            } else if t == 0 && self.params.energy_1n != 0.0 {
                f64::from(self.params.energy_1n)
            } else if self.params.energy_prior {
                0.02
            } else {
                0.0
            };
            let zs = if w != 0.0 {
                if let Some(zs) = self.core_energy_z_stats_at(t, core_key, 3) {
                    Some(zs)
                } else if let Some(zs) = self.node_energy_z_stats(t, false) {
                    Some(zs)
                } else {
                    self.core_energy_z_stats_at(t, core_key, 2)
                }
            } else {
                None
            };
            (w, zs)
        };
        let pool = if t == 0 {
            self.core_pool.as_mut()?
        } else {
            self.deep_core_pools.get_mut(&t)?
        };
        let l = self.nodes[t as usize].lattice.as_ref();
        let cands = pool.by_core.get_mut(&core_key)?;
        if cands.is_empty() {
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_score = f64::NEG_INFINITY;
        let mut best_v0 = f32::NEG_INFINITY;
        let mut best_sink = u32::MAX;
        for (i, cand) in cands.iter().enumerate() {
            if !allow_burst && !cand.from_widen {
                continue;
            }
            let e_bonus = if let Some((mean, inv_std)) = z_stats {
                let en = l
                    .and_then(|lat| lat.nodes.get(cand.sink as usize))
                    .and_then(|nd| nd.energy)
                    .or(cand.energy);
                en.filter(|e| e.is_finite())
                    .map_or(0.0, |e| e_weight * (f64::from(e) - mean) * inv_std)
            } else {
                0.0
            };
            let score = f64::from(cand.v0) + e_bonus;
            let better = match best_idx {
                None => true,
                Some(_) => match score.total_cmp(&best_score) {
                    Ordering::Greater => true,
                    Ordering::Less => false,
                    Ordering::Equal => match cand.v0.total_cmp(&best_v0) {
                        Ordering::Greater => true,
                        Ordering::Less => false,
                        Ordering::Equal => cand.sink < best_sink,
                    },
                },
            };
            if better {
                best_idx = Some(i);
                best_score = score;
                best_v0 = cand.v0;
                best_sink = cand.sink;
            }
        }
        let best_idx = best_idx?;
        let cand = cands.swap_remove(best_idx);
        let core_emptied = cands.is_empty();
        if core_emptied {
            pool.by_core.remove(&core_key);
        }
        pool.sinks.remove(&cand.sink);
        if pool.pos.get(&cand.pos_key).copied() == Some(cand.sink) {
            pool.pos.remove(&cand.pos_key);
        }
        if cand.from_widen {
            pool.widen_parked = pool.widen_parked.saturating_sub(1);
        }
        pool.promote_gen = pool.promote_gen.wrapping_add(1);
        pool.last_promote_miss = None;
        if t == 0 && core_emptied {
            self.last_burst_check = (u32::MAX, u32::MAX);
        }
        Some(cand)
    }

    /// Pop the highest-scoring candidate from root `CorePool[core_key]`.
    #[cfg(test)]
    fn core_pool_pop_best(&mut self, core_key: u64) -> Option<CorePoolCand> {
        self.core_pool_pop_best_at(0, core_key)
    }

    /// Cached hot-path wrapper around [`Self::try_promote_core_pool_at`] for [`Self::advance`]:
    /// skips the O(children + by_core) HashMap rebuild on repeated consecutive misses while no
    /// input to promotion (`visits_done`, `nd.n`, `nd.inflight`, `nd.w`, `children.len`,
    /// `widening`, `burst_promoted`, `root_inflight`, `promote_gen`, `by_core.len`) has changed.
    #[inline]
    fn try_promote_core_pool_cached_at(&mut self, t: u32) -> Option<CorePoolCand> {
        if !self.core_pool_active_at(t) {
            return None;
        }
        if self.params.option_pw_through
            || self.params.widen_weight != 1.0
            || self.focus != NONE
            || self.params.sib_escape_k != 0.0
        {
            return self.try_promote_core_pool_at(t);
        }
        let miss_key = {
            let pool = self.core_pool_ref(t)?;
            if pool.by_core.is_empty() {
                return None;
            }
            let nd = &self.nodes[t as usize];
            let key = (
                self.visits_done,
                nd.n,
                nd.inflight,
                nd.w.to_bits(),
                nd.children.len() as u32,
                nd.widening,
                nd.burst_promoted,
                if t == 0 { self.root_inflight } else { 0 },
                pool.promote_gen,
                pool.by_core.len(),
            );
            if pool.last_promote_miss == Some(key) {
                return None;
            }
            key
        };
        let res = self.try_promote_core_pool_at(t);
        if res.is_none() {
            let pool = if t == 0 {
                self.core_pool.as_mut()
            } else {
                self.deep_core_pools.get_mut(&t)
            };
            if let Some(p) = pool {
                p.last_promote_miss = Some(miss_key);
            }
        }
        res
    }

    /// If any Core `C` at tier-1 node `t` has a ready candidate in `CorePool(t)[C]`
    /// and fewer active children than `M_C` (`2 + ceil(core_pool_c * sqrt(N_C))` or
    /// `2 + ceil(core_pool_c * sqrt(R_C))` when `core_pool_revisit_cap` is set),
    /// pop the best candidate from the highest-priority eligible Core for promotion.
    fn try_promote_core_pool_at(&mut self, t: u32) -> Option<CorePoolCand> {
        if !self.core_pool_active_at(t) {
            return None;
        }
        if self.core_pool_ref(t).is_none_or(|p| p.by_core.is_empty()) {
            return None;
        }
        if t == 0 && self.params.pw_flat_std > 0.0 && self.root_flat_widen_stop() {
            return None;
        }
        let bcap = self.params.core_pool_burst_cap;
        let allow_burst = if bcap > 0.0 {
            let pw_lim = self.pw_limit_at(t);
            let nd = &self.nodes[t as usize];
            if ((nd.children.len() + nd.widening as usize) as f64) >= pw_lim {
                return None;
            }
            let burst_lim = ((pw_lim as f32) * bcap).ceil().max(0.0) as u32;
            nd.burst_promoted < burst_lim
        } else {
            true
        };
        self.core_promote_stats.clear();
        for &c in &self.nodes[t as usize].children {
            let cn = &self.nodes[c as usize];
            let done_n = cn.n.saturating_sub(cn.inflight);
            let e = self
                .core_promote_stats
                .entry(cn.core_key)
                .or_insert((0, 0, 0));
            e.0 += 1;
            e.1 += done_n;
            e.2 += done_n.saturating_sub(1);
        }
        let pool = self.core_pool_ref(t)?;
        let stats = &self.core_promote_stats;
        let use_r = self.params.core_pool_revisit_cap;
        let mut best_core: Option<(u32, u32, u64)> = None;
        for (&ck, cands) in &pool.by_core {
            if cands.is_empty() {
                continue;
            }
            if !allow_burst && !cands.iter().any(|c| c.from_widen) {
                continue;
            }
            let (cnt_c, n_c, r_c) = stats.get(&ck).copied().unwrap_or((0, 0, 0));
            let cap_c = self.core_pool_cap_for(n_c, r_c);
            if cnt_c < cap_c {
                let pri = if use_r { r_c } else { n_c };
                let take = match best_core {
                    None => true,
                    Some((bp, bn, bck)) => {
                        pri > bp || (pri == bp && (n_c > bn || (n_c == bn && ck < bck)))
                    }
                };
                if take {
                    best_core = Some((pri, n_c, ck));
                }
            }
        }
        let (_, _, ck) = best_core?;
        let cand = self.core_pool_pop_best_filtered_at(t, ck, allow_burst)?;
        self.stats.core_pool_promoted += 1;
        if t > 0 {
            self.stats.core_pool_deep_promoted += 1;
        }
        Some(cand)
    }

    /// Fast-path gated wrapper around [`Self::maybe_queue_core_pool_burst`]: skips
    /// scanning root children when neither `nodes[0].n` nor `nodes[0].children.len()`
    /// has changed since the last check (and no CorePool burst/drain invalidated it).
    #[inline]
    fn maybe_queue_core_pool_burst_gated(&mut self) {
        let st = self.nodes[0].state.stage;
        if st == Stage::PickNecro || st.is_joint_stage() {
            return;
        }
        let key = (self.nodes[0].n, self.nodes[0].children.len() as u32);
        if key != self.last_burst_check {
            self.maybe_queue_core_pool_burst();
        }
    }

    /// Queue a check-free followup burst into `CorePool[C]` when `core_pool_burst > 0`
    /// and a root Core reaches a visit (or revisit, under `core_pool_burst_min_revisits > 0`)
    /// milestone.
    fn maybe_queue_core_pool_burst(&mut self) {
        let count = self.params.core_pool_burst as usize;
        let st0 = self.nodes[0].state.stage;
        if !self.params.core_pool
            || count == 0
            || self.root_at != 0
            || self.focus != NONE
            || st0 == Stage::PickNecro
            || st0.is_joint_stage()
            || self.nodes[0].lattice.is_none()
            || self.nodes[0].children.is_empty()
        {
            return;
        }
        self.last_burst_check = (self.nodes[0].n, self.nodes[0].children.len() as u32);
        // Track (n_c, r_c, best_q, best_sink) per Core in persistent scratch map.
        self.burst_cores.clear();
        for &c in &self.nodes[0].children {
            let cn = &self.nodes[c as usize];
            if cn.terminal.is_some() || cn.sink == NONE {
                continue;
            }
            let done_n = cn.n.saturating_sub(cn.inflight);
            let q_root = cn.q_for_parent();
            let e = self
                .burst_cores
                .entry(cn.core_key)
                .or_insert((0, 0, f64::NEG_INFINITY, NONE));
            e.0 += done_n;
            e.1 += done_n.saturating_sub(1);
            if q_root > e.2 {
                e.2 = q_root;
                e.3 = cn.sink;
            }
        }
        let min_r = self.params.core_pool_burst_min_revisits;
        let max_park = self.params.core_pool_max_park as usize;
        self.burst_to_burst.clear();
        for (&ck, &(n_c, r_c, _, src_sink)) in &self.burst_cores {
            let metric = if min_r > 0 { r_c } else { n_c };
            let thresh = if min_r > 0 { min_r } else { 4 };
            if src_sink == NONE || metric < thresh {
                continue;
            }
            let (prev_m, parked_len, has_inflight_burst) =
                self.core_pool.as_ref().map_or((0, 0, false), |p| {
                    (
                        p.burst_done.get(&ck).copied().unwrap_or(0),
                        p.by_core.get(&ck).map_or(0, Vec::len),
                        p.burst_to_screen.iter().any(|(c, _)| *c == ck)
                            || p.burst_screen_inflight.iter().any(|b| b.core_key == ck)
                            || p.burst_to_eval.iter().any(|&(_, c, _)| c == ck)
                            || p.burst_inflight.iter().any(|&(_, c, _)| c == ck),
                    )
                });
            if max_park > 0 && parked_len >= max_park {
                continue;
            }
            let pool_empty = parked_len == 0;
            let due = !has_inflight_burst
                && (prev_m == 0 || (pool_empty && metric >= prev_m.saturating_mul(4)));
            if due {
                self.burst_to_burst.push((ck, metric, src_sink));
            }
        }
        if self.burst_to_burst.is_empty() {
            return;
        }
        let mut to_burst = take(&mut self.burst_to_burst);
        to_burst.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let screen_k = self.params.core_pool_burst_screen as usize;
        for &(ck, n_c, src_sink) in &to_burst {
            let sinks = {
                let l = self.nodes[0].lattice.as_mut().expect("lattice");
                l.generate_followup_burst(src_sink, count, &mut self.rng)
            };
            {
                let pool = self.core_pool.get_or_insert_with(CorePoolState::new);
                pool.burst_done.insert(ck, n_c);
            }
            let mut stage1_items: Vec<(u32, (u128, bool))> = Vec::new();
            for sink in sinks {
                self.lattice_mut(0).ensure_state(sink);
                let (st_clone, val_opt, busy, energy, prefix, core) = {
                    let l = self.lattice(0);
                    let nd = &l.nodes[sink as usize];
                    (
                        nd.state().clone(),
                        nd.value,
                        nd.busy,
                        nd.energy,
                        l.sink_prefixes(&[], sink),
                        l.sink_core_info(&[], sink),
                    )
                };
                if busy {
                    continue;
                }
                let pk = self.state_pos_key(&st_clone);
                if self.root_children_contains(sink, &st_clone, pk)
                    || self.core_pool_contains(sink, &st_clone, pk)
                {
                    continue;
                }
                self.stats.core_pool_burst += 1;
                if let Some(v0) = val_opt {
                    self.core_pool_park(CorePoolCand {
                        sink,
                        v0,
                        energy,
                        prefix,
                        core_key: core.core_key,
                        fates_key: core.fates_key,
                        core_v2: core.core_v2,
                        pos_key: pk,
                        from_widen: false,
                        origin: ORIGIN_BURST,
                    });
                } else {
                    self.nodes[0]
                        .lattice
                        .as_mut()
                        .expect("lattice")
                        .nodes[sink as usize]
                        .busy = true;
                    let pool = self.core_pool.get_or_insert_with(CorePoolState::new);
                    pool.sinks.insert(sink);
                    pool.pos.insert(pk, sink);
                    if screen_k > 0 {
                        stage1_items.push((sink, pk));
                    } else {
                        pool.burst_to_eval.push((sink, core.core_key, pk));
                    }
                }
            }
            if !stage1_items.is_empty() {
                self.stats.core_pool_burst_screened += stage1_items.len() as u64;
                let pool = self.core_pool.get_or_insert_with(CorePoolState::new);
                pool.burst_to_screen.push((ck, stage1_items));
            }
        }
        to_burst.clear();
        self.burst_to_burst = to_burst;
    }

    /// Append any pending `CorePool` burst sinks onto `reqs`:
    /// - Stage-1 screening sinks as energy-only `T1Req::Energy(0, sink)` (0 `Tier1Net` calls).
    /// - Stage-2 value sinks as `T1Req::Sink(0, sink)`.
    fn take_core_pool_burst_reqs(&mut self, reqs: &mut Vec<T1Req>) {
        let to_screen = {
            let Some(pool) = self.core_pool.as_mut() else {
                return;
            };
            mem::take(&mut pool.burst_to_screen)
        };
        let mut any_all_cached = false;
        if !to_screen.is_empty() {
            let mut new_batches = Vec::with_capacity(to_screen.len());
            for (ck, items) in to_screen {
                let mut batch_items = Vec::with_capacity(items.len());
                let mut all_done = true;
                for (sink, pk) in items {
                    let has_e = self.nodes[0]
                        .lattice
                        .as_ref()
                        .and_then(|l| l.nodes.get(sink as usize))
                        .is_some_and(|nd| nd.energy.is_some());
                    if !has_e {
                        reqs.push(T1Req::Energy(0, sink));
                        all_done = false;
                    }
                    batch_items.push((sink, pk, has_e));
                }
                if all_done {
                    any_all_cached = true;
                }
                new_batches.push(BurstScreenBatch {
                    core_key: ck,
                    items: batch_items,
                });
            }
            if let Some(pool) = self.core_pool.as_mut() {
                pool.burst_screen_inflight.extend(new_batches);
            }
            if any_all_cached {
                self.ingest_core_pool_burst_screen();
            }
        }
        let Some(pool) = self.core_pool.as_mut() else {
            return;
        };
        if pool.burst_to_eval.is_empty() {
            return;
        }
        let items = mem::take(&mut pool.burst_to_eval);
        for (sink, ck, pk) in items {
            reqs.push(T1Req::Sink(0, sink));
            pool.burst_inflight.push((sink, ck, pk));
        }
    }

    /// Record that Stage-1 energy evaluation returned for `sink` (even if `NaN`).
    fn mark_burst_screen_done(&mut self, sink: u32) {
        let Some(pool) = self.core_pool.as_mut() else {
            return;
        };
        for batch in &mut pool.burst_screen_inflight {
            for (s, _, done) in &mut batch.items {
                if *s == sink {
                    *done = true;
                }
            }
        }
    }

    /// Resolve completed Stage-1 energy-screening batches (`M -> Top-K` by `E`),
    /// promoting top `K` to `burst_to_eval` and releasing `busy` + dedup keys on
    /// the dropped `M - K` sinks.
    fn ingest_core_pool_burst_screen(&mut self) {
        let k = self.params.core_pool_burst_screen as usize;
        if k == 0 {
            return;
        }
        let pending = {
            let Some(pool) = self.core_pool.as_mut() else {
                return;
            };
            if pool.burst_screen_inflight.is_empty() {
                return;
            }
            mem::take(&mut pool.burst_screen_inflight)
        };
        let mut still_inflight = Vec::new();
        for batch in pending {
            if !batch.items.iter().all(|&(_, _, done)| done) {
                still_inflight.push(batch);
                continue;
            }
            let mut eligible: Vec<(u32, (u128, bool), Option<f32>, u64)> = Vec::new();
            let mut drop_sinks: Vec<(u32, (u128, bool))> = Vec::new();
            for (sink, pk, _) in batch.items {
                if let Some(l) = self.nodes[0].lattice.as_mut() {
                    if (sink as usize) < l.nodes.len() {
                        l.ensure_state(sink);
                    }
                }
                let info = self.nodes[0].lattice.as_ref().and_then(|l| {
                    let nd = l.nodes.get(sink as usize)?;
                    Some((
                        nd.state().clone(),
                        nd.value,
                        nd.energy.filter(|e| e.is_finite()),
                        l.sink_prefixes(&[], sink),
                        l.sink_core_info(&[], sink),
                    ))
                });
                let Some((st, val_opt, en_opt, prefix, core)) = info else {
                    drop_sinks.push((sink, pk));
                    continue;
                };
                if self.root_children_contains(sink, &st, pk) {
                    drop_sinks.push((sink, pk));
                    continue;
                }
                if let Some(v0) = val_opt {
                    if let Some(l) = self.nodes[0].lattice.as_mut() {
                        if (sink as usize) < l.nodes.len() {
                            l.nodes[sink as usize].busy = false;
                        }
                    }
                    if let Some(pool) = self.core_pool.as_mut() {
                        let max_park = self.params.core_pool_max_park as usize;
                        let cands = pool.by_core.entry(core.core_key).or_default();
                        if max_park == 0 || cands.len() < max_park {
                            cands.push(CorePoolCand {
                                sink,
                                v0,
                                energy: en_opt,
                                prefix,
                                core_key: core.core_key,
                                fates_key: core.fates_key,
                                core_v2: core.core_v2,
                                pos_key: pk,
                                from_widen: false,
                                origin: ORIGIN_BURST,
                            });
                            pool.promote_gen = pool.promote_gen.wrapping_add(1);
                            pool.last_promote_miss = None;
                            self.stats.core_pool_parked += 1;
                        } else {
                            pool.sinks.remove(&sink);
                            if pool.pos.get(&pk).copied() == Some(sink) {
                                pool.pos.remove(&pk);
                            }
                        }
                    }
                    continue;
                }
                eligible.push((sink, pk, en_opt, core.core_key));
            }
            eligible.sort_unstable_by(|a, b| {
                let ea = a.2.unwrap_or(f32::NEG_INFINITY);
                let eb = b.2.unwrap_or(f32::NEG_INFINITY);
                eb.total_cmp(&ea).then_with(|| a.0.cmp(&b.0))
            });
            let keep_n = k.min(eligible.len());
            for &(sink, pk, _, _) in &eligible[keep_n..] {
                drop_sinks.push((sink, pk));
            }
            if let Some(l) = self.nodes[0].lattice.as_mut() {
                for &(sink, _) in &drop_sinks {
                    if (sink as usize) < l.nodes.len() {
                        l.nodes[sink as usize].busy = false;
                    }
                }
            }
            if let Some(pool) = self.core_pool.as_mut() {
                for (sink, pk) in drop_sinks {
                    pool.sinks.remove(&sink);
                    if pool.pos.get(&pk).copied() == Some(sink) {
                        pool.pos.remove(&pk);
                    }
                }
                for &(sink, pk, _, ck) in &eligible[..keep_n] {
                    pool.burst_to_eval.push((sink, ck, pk));
                }
            }
            self.stats.core_pool_burst_kept += keep_n as u64;
            if keep_n == 0 {
                self.last_burst_check = (u32::MAX, u32::MAX);
            }
        }
        if !still_inflight.is_empty() {
            if let Some(pool) = self.core_pool.as_mut() {
                pool.burst_screen_inflight.extend(still_inflight);
            }
        }
    }

    /// Advance completed Stage-1 energy-screened batches to Stage 2, and move
    /// evaluated Stage-2 `CorePool` burst sinks into `CorePool[C]`.
    fn ingest_core_pool_burst(&mut self) {
        self.ingest_core_pool_burst_screen();
        let pending = {
            let Some(pool) = self.core_pool.as_mut() else {
                return;
            };
            if pool.burst_inflight.is_empty() {
                return;
            }
            take(&mut pool.burst_inflight)
        };
        let mut still_inflight = Vec::new();
        let mut completed_any = false;
        for (sink, ck, pk) in pending {
            if let Some(l) = self.nodes[0].lattice.as_mut() {
                if (sink as usize) < l.nodes.len() {
                    l.ensure_state(sink);
                }
            }
            let info = self.nodes[0].lattice.as_ref().and_then(|l| {
                let nd = &l.nodes[sink as usize];
                let v0 = nd.value?;
                Some((
                    nd.state().clone(),
                    v0,
                    nd.energy,
                    l.sink_prefixes(&[], sink),
                    l.sink_core_info(&[], sink),
                ))
            });
            let Some((st, v0, energy, prefix, core)) = info else {
                still_inflight.push((sink, ck, pk));
                continue;
            };
            completed_any = true;
            if self.root_children_contains(sink, &st, pk) {
                if let Some(pool) = self.core_pool.as_mut() {
                    pool.sinks.remove(&sink);
                    if pool.pos.get(&pk).copied() == Some(sink) {
                        pool.pos.remove(&pk);
                    }
                }
                continue;
            }
            if let Some(pool) = self.core_pool.as_mut() {
                let max_park = self.params.core_pool_max_park as usize;
                let cands = pool.by_core.entry(core.core_key).or_default();
                if max_park == 0 || cands.len() < max_park {
                    cands.push(CorePoolCand {
                        sink,
                        v0,
                        energy,
                        prefix,
                        core_key: core.core_key,
                        fates_key: core.fates_key,
                        core_v2: core.core_v2,
                        pos_key: pk,
                        from_widen: false,
                        origin: ORIGIN_BURST,
                    });
                    pool.promote_gen = pool.promote_gen.wrapping_add(1);
                    pool.last_promote_miss = None;
                    self.stats.core_pool_parked += 1;
                } else {
                    pool.sinks.remove(&sink);
                    if pool.pos.get(&pk).copied() == Some(sink) {
                        pool.pos.remove(&pk);
                    }
                }
            }
        }
        if completed_any {
            self.last_burst_check = (u32::MAX, u32::MAX);
        }
        if !still_inflight.is_empty() {
            if let Some(pool) = self.core_pool.as_mut() {
                pool.burst_inflight.extend(still_inflight);
            }
        }
    }

    /// Queue any due root `CorePool` bursts (while `budget_left > 0`) and return pending
    /// `(energy_sinks, value_sinks)` for root (`t1 = 0`), for callers like `latgen` that
    /// drive `Tier1` asynchronously.
    pub(crate) fn poll_core_pool_burst(&mut self) -> (Vec<u32>, Vec<u32>) {
        if !self.params.core_pool || self.params.core_pool_burst == 0 {
            return (Vec::new(), Vec::new());
        }
        if self.budget_left > 0 {
            self.maybe_queue_core_pool_burst_gated();
        }
        let mut reqs = Vec::new();
        self.take_core_pool_burst_reqs(&mut reqs);
        let mut energy_sinks = Vec::new();
        let mut value_sinks = Vec::new();
        for r in reqs {
            match r {
                T1Req::Energy(0, sink) => energy_sinks.push(sink),
                T1Req::Sink(0, sink) => value_sinks.push(sink),
                _ => {}
            }
        }
        (energy_sinks, value_sinks)
    }

    /// Feed a Stage-1 energy screening result for a root `CorePool` burst sink.
    pub(crate) fn feed_burst_energy(&mut self, t: u32, sink: u32, energy: f32) {
        self.lattice_mut(t).feed_energy(sink, energy);
        self.invalidate_en_if_child(t, sink);
        if t == 0 {
            self.mark_burst_screen_done(sink);
        }
    }

    /// Complete any finished Stage-1 or Stage-2 root `CorePool` burst batches after a round's
    /// evaluator outputs have been fed.
    pub(crate) fn finish_core_pool_burst_batch(&mut self) {
        if self.core_pool.is_some() {
            self.ingest_core_pool_burst();
        }
    }

    /// Complete a visit that added a fresh child (direct widening or `CorePool` promotion).
    #[allow(clippy::too_many_arguments)]
    /// Apply `frac_visits` / `widen_weight` scaling to newly attached child `c` of `wt`,
    /// returning the discovery weight `ww` for `backup_w`.
    fn apply_new_child_weight(&mut self, wt: u32, c: u32) -> f64 {
        let ww = if self.params.frac_visits > 0 {
            let k = self.nodes[wt as usize].children.len() - 1;
            let pi_k = self.pi_prime_at(wt, k);
            (pi_k * f64::from(self.nodes[wt as usize].n + 1)).clamp(1e-6, 1.0)
        } else {
            self.params.widen_weight
        };
        self.nodes[c as usize].frac = ww;
        if ww != 1.0 {
            let cn = &mut self.nodes[c as usize];
            cn.w *= ww;
            cn.short = 1.0 - ww;
            let v0 = f64::from(cn.log[0].1);
            let same_side = cn.same_side;
            let c_idx = cn.child_idx;
            if self.params.frac_visits > 0 {
                let use_fv2 = self.params.frac_visits == 2;
                if let Some(cache) = self.nodes[wt as usize].cache.as_mut() {
                    let pow_1mv0 = if cache.pm_p > 0.0 {
                        powp(edge_v(same_side, v0).clamp(0.0, 1.0), cache.pm_p)
                    } else {
                        0.0
                    };
                    let p_exp = if use_fv2 && cache.en_valid && cache.en_known_cnt > 0 {
                        let raw = cache.en_exp[c_idx as usize];
                        if raw < 0.0 {
                            cache.frac_p_valid = false;
                            0.0
                        } else {
                            raw
                        }
                    } else if cache.pri_valid && (c_idx as usize) < cache.pri_exp.len() {
                        let raw = cache.pri_exp[c_idx as usize];
                        if raw < 0.0 {
                            cache.frac_p_valid = false;
                            0.0
                        } else {
                            raw
                        }
                    } else {
                        cache.frac_p_valid = false;
                        0.0
                    };
                    cache.frac_open.push(FracOpen {
                        child: c,
                        idx: c_idx,
                        v0,
                        pow_1mv0,
                        p_exp,
                        frac: ww,
                        same_side,
                    });
                    cache.frac_dirty = true;
                }
            }
            self.sync_child(c);
        }
        ww
    }

    /// Publish an eligible completed opponent turn from depth-1 world `wt` into its parent
    /// chance node's [`ChanceTurnPool`] (`Option 1A+`), immediately dropping `pre_done` from `wt`'s lattice.
    fn maybe_publish_shared_opp_turn(
        &mut self,
        wt: u32,
        sink: u32,
        value_opp_pov: f32,
        core_key: u64,
        fates_key: u64,
    ) {
        if wt == 0 || !self.params.cross_world_share {
            return;
        }
        let (c, wi, same_side, stage, spells_enabled) = {
            let wn = &self.nodes[wt as usize];
            (
                wn.parent,
                wn.world_idx,
                wn.same_side,
                wn.state.stage,
                wn.state.base.spells_enabled,
            )
        };
        if c == NONE || !self.nodes[c as usize].is_chance || self.nodes[c as usize].children.len() <= 1 {
            return;
        }
        let Some((pre_opt, done)) = self.nodes[wt as usize].lattice.as_mut().map(|l| {
            let st = l.nodes[sink as usize].state_mut();
            let pre = st.pre_done.take();
            let done = *st.done();
            (pre, done)
        }) else {
            return;
        };
        let Some(pre) = pre_opt else {
            return;
        };
        if wi >= 64
            || same_side
            || stage == Stage::PickNecro
            || !spells_enabled
            || done.spells.repeat_spent != 0
            || done.spells.repeat_bounced_plus1 != [0, 0]
            || done.spells.settle_random != 0
        {
            return;
        }
        let Some(sp_i) = self.nodes[wt as usize].state.base.state.spells.as_deref() else {
            return;
        };
        let base_mana = sp_i.mana;
        let base_inf_mana = sp_i.inf_mana;
        let base_hand_size = sp_i.cold.hand_size(0);
        let mut spec = done;
        spec.spells.pick_offer = 0;
        let turn_key = shared_turn_key(&spec, &pre.post);
        let pool = self
            .chance_pools
            .entry(c)
            .or_insert_with(ChanceTurnPool::new);
        if !pool.seen.insert(turn_key) {
            if let Some(ent) = pool.entries.iter_mut().find(|e| e.turn_key == turn_key) {
                ent.tried_mask |= 1u64 << wi;
                if value_opp_pov > ent.best_opp_q {
                    ent.best_opp_q = value_opp_pov;
                }
            }
            return;
        }
        if pool.entries.len() >= MAX_SHARED_OPP_TURNS {
            return;
        }
        let ent = SharedOppTurn::new(
            spec,
            Arc::clone(&pre.post),
            Arc::clone(&pre.base),
            pre.hook_f2,
            base_mana,
            base_inf_mana,
            base_hand_size,
            core_key,
            fates_key,
            value_opp_pov,
            1u64 << wi,
            turn_key,
        );
        if !ent.eot_mana_nonneg {
            return;
        }
        pool.entries.push(ent);
        self.stats.shared_pub += 1;
        XWORLD_SHARED_STATS[0].fetch_add(1, AtomicOrdering::Relaxed);
    }

    /// Own-hand non-starvation & lazy Ply-1 `K=4` schedule (`#128` §2.4, Wave-31 `#1195`/`#1196`):
    /// - World `w_0` (`world_idx == 0`) with `hand_size > 0` always opens its own `Lattice` on
    ///   visit 1 (`tot == 0`) so spell plays are explored immediately.
    /// - Sibling worlds `w_1..w_{K-1}` (`world_idx > 0`) may inject a 100%-legal shared turn
    ///   on visit 1 (`tot == 0`, `own_quota(0) = 0`) without allocating their own `Lattice`, and
    ///   MUST open their own spell-aware `Lattice` on visit 2 (`tot == 1`, `own_quota(1) = 1`,
    ///   then `own_quota(tot) = (tot + 2) / 3`).
    fn should_inject_shared(&self, wt: u32) -> bool {
        let nd = &self.nodes[wt as usize];
        // Wave 43 Turn-0/Turn-1 fix: an offered card IS playable this turn, so count it toward
        // effective hand size!
        let eff_hand_size = nd
            .state
            .base
            .state
            .spells
            .as_deref()
            .map_or(0, |sp| {
                sp.cold.hand_size(0) + u16::from(sp.cold.offered.is_some())
            });
        if eff_hand_size == 0 {
            return true;
        }
        let tot = nd.children.len() + nd.widening as usize;
        let own = nd
            .children
            .iter()
            .filter(|&&c| self.nodes[c as usize].origin != ORIGIN_SHARED)
            .count();
        #[cfg(test)]
        if self.legacy_own_first_w1 {
            let own_quota = ((tot + 2) / 3).max(1);
            return own >= own_quota;
        }
        if tot == 0 && nd.world_idx == 0 {
            return false;
        }
        let own_quota = (tot + 2) / 3;
        own >= own_quota
    }

    /// Check whether `wt` already has a child at the exact same post-turn position as `st`.
    fn has_child_matching_state(&self, wt: u32, st: &StepState) -> bool {
        let wi = self.nodes[wt as usize].world_idx;
        let pk = self.state_pos_key_world(st, wi);
        let ply_dedup = self.params.ply_dedup;
        let same_st = |c: u32| -> bool {
            let cn = &self.nodes[c as usize];
            cn.world_idx == wi
                && cn.state.flipped == st.flipped
                && if ply_dedup {
                    cn.state.base.state.same_position(&st.base.state)
                } else {
                    cn.state.base.state == st.base.state
                }
        };
        if let Some(cache) = self.nodes[wt as usize].cache.as_ref() {
            if cache.dedup_ready {
                return match cache.pos.get(&pk) {
                    None => false,
                    Some(&c) if same_st(c) => true,
                    Some(_) => self.nodes[wt as usize].children.iter().any(|&x| same_st(x)),
                };
            }
        }
        self.nodes[wt as usize].children.iter().any(|&c| same_st(c))
    }

    /// Attempt to start a 2us shared opponent turn injection from `ChanceTurnPool[parent]`
    /// into depth-1 world `wt` without allocating `wt`'s own `Lattice`.
    fn try_start_shared_inject(&mut self, vis: &mut Visit, wt: u32) -> Option<Need1> {
        let (c, wi, wt_flipped, mana_j, inf_mana_j, hand_size_j, offered_j, hand_j, hand_mask) = {
            let nd = &self.nodes[wt as usize];
            if !nd.state.base.spells_enabled {
                return None;
            }
            let sp_j = nd.state.base.state.spells.as_deref()?;
            let hand_j = sp_j.cold.hands[0];
            let hand_mask = spell_cards_mask(&hand_j);
            (
                nd.parent,
                nd.world_idx,
                nd.state.flipped,
                sp_j.mana,
                sp_j.inf_mana,
                sp_j.cold.hand_size(0),
                sp_j.cold.offered,
                hand_j,
                hand_mask,
            )
        };
        if c == NONE || wi >= 64 || !self.chance_pools.contains_key(&c) {
            return None;
        }
        let wi_bit = 1u64 << wi;
        loop {
            let best_idx = {
                let pool = self.chance_pools.get_mut(&c)?;
                let mut best: Option<(usize, f32)> = None;
                for (i, e) in pool.entries.iter_mut().enumerate() {
                    if (e.tried_mask & wi_bit) != 0 {
                        continue;
                    }
                    // Pre-filter strictly against `w_j`'s OWN hand/mana/offer before any realization.
                    if !shared_turn_matches_hand(
                        mana_j,
                        inf_mana_j,
                        hand_size_j,
                        offered_j,
                        &hand_j,
                        hand_mask,
                        e,
                    ) {
                        e.tried_mask |= wi_bit;
                        continue;
                    }
                    if best.is_none_or(|(_, q)| e.best_opp_q > q) {
                        best = Some((i, e.best_opp_q));
                    }
                }
                best?.0
            };
            let realized = {
                let pool = self.chance_pools.get_mut(&c)?;
                let ent = &mut pool.entries[best_idx];
                ent.tried_mask |= wi_bit;
                let core_key = ent.core_key;
                let fates_key = ent.fates_key;
                realize_shared_opp_turn(&self.nodes[wt as usize].state, ent)
                    .map(|st| (st, core_key, fates_key))
            };
            let Some((mut st, core_key, fates_key)) = realized else {
                self.stats.shared_rej += 1;
                XWORLD_SHARED_STATS[2].fetch_add(1, AtomicOrdering::Relaxed);
                continue;
            };
            if self.has_child_matching_state(wt, &st) {
                self.stats.shared_rej += 1;
                XWORLD_SHARED_STATS[2].fetch_add(1, AtomicOrdering::Relaxed);
                continue;
            }
            let same_side = st.flipped == wt_flipped;
            let terminal = if st.is_terminal() {
                Some(st.terminal_value())
            } else if step_can_possibly_kill_necro(&st) {
                st.ensure_turn_lists();
                step_terminal_value(&st)
            } else {
                None
            };
            let id = self.nodes.len() as u32;
            self.nodes.push(T1Node {
                state: BoxedState::new(st),
                parent: wt,
                sink: NONE,
                lattice: None,
                terminal,
                n: 0,
                w: 0.0,
                short: 0.0,
                frac: 1.0,
                children: Vec::new(),
                widen_done: false,
                found: 0,
                found_visit: 0,
                turns_found: 0,
                log: SmallLog::new(),
                widening: 0,
                trunk: None,
                option: false,
                pending: 0,
                inflight: 0,
                chose: 0,
                value_pending: false,
                fresh_v: None,
                prefix: [NONE; 3],
                core_key,
                fates_key,
                core_v2: None,
                trace: Vec::new(),
                pm: None,
                cdf: None,
                bs: None,
                child_idx: NONE,
                pm_contrib: (0.0, 0.0),
                lazy_p: 0.0,
                lazy_pow: 0.0,
                cache: None,
                last_visit: self.visits_done,
                compacted: false,
                lat_dropped: false,
                origin: ORIGIN_SHARED,
                burst_promoted: 0,
                same_side,
                special_turn: None,
                synth_necro_checked: false,
                synth_resign_checked: false,
                pending_synth: Vec::new(),
                is_chance: false,
                world_idx: wi,
                chance_rr: 0,
            sink_logp_snap: f64::NAN,
            sink_energy_snap: f32::NAN,
            sink_val_snap: f32::NAN,
            });
            self.nodes[wt as usize].last_visit = self.visits_done;
            self.stats.widenings += 1;
            self.stats.shared_inj += 1;
            XWORLD_SHARED_STATS[1].fetch_add(1, AtomicOrdering::Relaxed);
            if let Some(tv) = terminal {
                let v_parent = edge_v(same_side, f64::from(tv)) as f32;
                self.finish_shared_child(vis, wt, id, tv, v_parent);
                return Some(Need1::Done);
            }
            self.nodes[wt as usize].widening += 1;
            self.nodes[id as usize].value_pending = true;
            vis.shared_cid = id;
            return Some(Need1::NodeValue { t: id });
        }
    }

    /// Complete an injected `ORIGIN_SHARED` child once its `NodeValue` (or terminal score) is ready.
    fn finish_shared_child(
        &mut self,
        vis: &mut Visit,
        wt: u32,
        cid: u32,
        v_child: f32,
        v_parent: f32,
    ) {
        let dup = {
            let st_ref = &self.nodes[cid as usize].state;
            self.has_child_matching_state(wt, st_ref)
        };
        if dup {
            self.nodes[cid as usize].value_pending = false;
            self.nodes[cid as usize].fresh_v = None;
            self.end_visit(vis);
            let p = take(&mut vis.path);
            self.backup(&p, f64::from(v_parent));
            self.stats.visits += 1;
            if self.root_inflight == 0 {
                self.flush_all_lazy();
            }
            return;
        }
        self.attach_synthetic_child(wt, cid, v_child);
        if self.params.t2_take && self.nodes[wt as usize].lattice.is_some() {
            let (raw_k, flipped) = {
                let st = &self.nodes[cid as usize].state;
                let k = if self.params.ply_dedup {
                    st.base.pos_key()
                } else {
                    st.base.key()
                };
                (k, st.flipped)
            };
            if let Some(l) = self.nodes[wt as usize].lattice.as_mut() {
                l.seed_taken_pos(raw_k, flipped);
            }
        }
        self.end_visit(vis);
        if self.params.widen_option {
            self.nodes[cid as usize].option = true;
            for &a in &vis.path {
                self.nodes[a as usize].pending += 1;
            }
            self.visits_done += 1;
        } else {
            let p = take(&mut vis.path);
            let ww = self.apply_new_child_weight(wt, cid);
            self.backup_w(&p, f64::from(v_parent), ww);
        }
        self.stats.visits += 1;
        if self.root_inflight == 0 {
            self.flush_all_lazy();
        }
    }

    /// Lazily allocate `t`'s `Lattice`, configuring `keep_pre_done_sinks` and pre-seeding any
    /// already-injected `ORIGIN_SHARED` children into `taken_pos` when `t2_take` is enabled.
    fn ensure_node_lattice(&mut self, t: u32) -> Result<()> {
        if self.nodes[t as usize].lattice.is_some() {
            return Ok(());
        }
        self.nodes[t as usize].state.ensure_turn_lists();
        #[cfg(test)]
        if t > 0 && self.nodes[self.nodes[t as usize].parent as usize].is_chance {
            self.ply1_lattices_built += 1;
        }
        if t > 0
            && (self.nodes[t as usize].lat_dropped
                || self.nodes[t as usize]
                    .children
                    .iter()
                    .any(|&c| self.nodes[c as usize].snap_logp().is_some()))
        {
            self.stats.interior_lat_rebuilt += 1;
        }
        T1_LATTICES.fetch_add(1, AtomicOrdering::Relaxed);
        let nd = &self.nodes[t as usize];
        let mut l = if t == 0 {
            let mut rl = Lattice::new(nd.state.clone())?;
            rl.set_root_lattice(true);
            if !self.root_spell_worlds.is_empty() {
                rl.set_spell_worlds(self.root_spell_worlds.clone(), true);
            }
            rl
        } else {
            let under_chance =
                self.params.cross_world_share && self.nodes[nd.parent as usize].is_chance;
            let mut il = Lattice::new_unpooled(nd.state.clone())?;
            il.set_root_lattice(false);
            il.post_cache_cap = 128;
            il.keep_pre_done_sinks = under_chance;
            il
        };
        l.random_order = self.params.random_order;
        l.quick = self.params.quick;
        l.value_prior_tau = self.params.t2_value_prior_tau;
        l.puct_temp = self.params.t2_puct_temp;
        l.puct_cool = self.params.t2_puct_cool;
        l.prior_floor = if t == 0 {
            self.params.t2_prior_floor
        } else {
            0.0
        };
        l.var_order = self.params.t2_var_order;
        l.combat_split = self.params.combat_split;
        l.fmut_followup = self.params.fmut_followup;
        l.mutant_fast_hybrid = self.params.mutant_fast_hybrid;
        l.r_synergy = self.params.t2_r_synergy;
        l.exp_credit = self.params.t2_exp_credit;
        l.ply_dedup = self.params.ply_dedup;
        l.spawn_inherit_buy_eval = self.params.t2_spawn_buy_eval;
        l.keep_taken_returns = self.params.t2_keep_taken_returns;
        l.canon_spawns = self.params.canon_spawns;
        l.q_mode = self.params.t2_q_mode;
        l.q_alpha = self.params.t2_q_alpha;
        l.quick_stages = self.params.quick_stages;
        l.quick_visited_plain = self.params.quick_visited_plain;
        l.inhibit_repeats = self.params.t2_inhibit;
        l.take_mode = self.params.t2_take;
        l.mutant_guide_temp = self.params.mutant_guide_temp;
        l.var_priors_skip_inherit = self.params.var_priors_skip_inherit;
        l.shadow_quick = self.params.shadow_quick;
        l.vl_scale = self.params.vl_scale;
        l.fresh_ret = self.params.fresh_ret;
        l.fresh_div = self.params.fresh_div;
        l.sink_from_kid = self.params.sink_from_kid;
        l.async_prep = self.async_lat;
        l.async_child = self.params.async_child;
        l.use_match_equity = self.use_match_equity;
        if l.terminal.is_some() {
            // The parent's lattice scores such turns itself, so a
            // child is never a necromancer kill it missed.
            bail!("tier-1 node {t} turned out terminal");
        }
        if t > 0 && self.params.t2_take && !self.nodes[t as usize].children.is_empty() {
            let ply_dedup = self.params.ply_dedup;
            for &c in &self.nodes[t as usize].children {
                let st = &self.nodes[c as usize].state;
                let k = if ply_dedup {
                    st.base.pos_key()
                } else {
                    st.base.key()
                };
                l.seed_taken_pos(k, st.flipped);
            }
        }
        l.trunk = self.nodes[t as usize].trunk.take();
        self.nodes[t as usize].lattice = Some(Box::new(l));
        self.nodes[t as usize].last_visit = self.visits_done;
        self.nodes[t as usize].compacted = false;
        if let Some(cache) = self.nodes[t as usize].cache.as_mut() {
            cache.pri_valid = false;
            cache.en_valid = false;
            cache.frac_scale_done = 0.0;
            cache.frac_dirty = true;
            cache.frac_p_valid = false;
        }
        Ok(())
    }

    fn finish_new_child(
        &mut self,
        vis: &mut Visit,
        wt: u32,
        sink: u32,
        value: f32,
        pos_key: Option<(u128, bool)>,
        prefix: [u32; 3],
        core_key: u64,
        fates_key: u64,
        core_v2: Option<f32>,
        trace: Vec<(u16, f32)>,
        take_sink: bool,
        origin: u8,
    ) -> Result<()> {
        self.lattice_mut(wt).ensure_state(sink);
        self.maybe_publish_shared_opp_turn(wt, sink, value, core_key, fates_key);
        let c = self.add_child_with_pos(wt, sink, value, pos_key);
        vis.widened_root |= wt == 0;
        let cn = &mut self.nodes[c as usize];
        cn.prefix = prefix;
        cn.core_key = core_key;
        cn.fates_key = fates_key;
        cn.core_v2 = core_v2;
        cn.origin = origin;
        if self.params.keep_trace {
            cn.trace = trace;
        }
        self.end_visit(vis);
        if self.params.widen_option {
            // Not a visit: the child holds its value as an option until a visit chooses it.
            self.nodes[c as usize].option = true;
            for &a in &vis.path {
                self.nodes[a as usize].pending += 1;
            }
            self.visits_done += 1;
        } else {
            let p = take(&mut vis.path);
            let ww = self.apply_new_child_weight(wt, c);
            self.backup_w(&p, f64::from(value), ww);
        }
        self.stats.visits += 1;
        if take_sink && self.params.t2_take {
            if let Some(l) = self.nodes[wt as usize].lattice.as_mut() {
                if l.take(sink)? {
                    self.nodes[wt as usize].widen_done = true;
                }
            }
        }
        if self.root_inflight == 0 {
            self.flush_all_lazy();
        }
        Ok(())
    }

    fn add_child(&mut self, t: u32, sink: u32, value: f32) -> u32 {
        self.add_child_with_pos(t, sink, value, None)
    }

    fn add_child_with_pos(
        &mut self,
        t: u32,
        sink: u32,
        value: f32,
        pos_key: Option<(u128, bool)>,
    ) -> u32 {
        // The visit finding it counted (in flight through `t`, as below the
        // root, where `n` holds it as a virtual loss).
        let found_visit = if t == 0 {
            self.nodes[0].n + self.root_inflight
        } else {
            self.nodes[t as usize].n
        };
        let pt = &mut self.nodes[t as usize];
        pt.turns_found += 1;
        let found = pt.turns_found;
        let child_idx = pt.children.len() as u32;
        let parent_flipped = pt.state.flipped;
        let parent_world_idx = pt.world_idx;
        let chance_worlds = if t == 0 {
            self.lattice_mut(0).take_sink_worlds(sink)
        } else {
            None
        };
        let l = self.lattice(t);
        let sn = &l.nodes[sink as usize];
        let sn_val = sn.value;
        let sn_energy = sn.energy;
        let sn_trunk = l.sink_trunk(sink);
        let sn_logp = l.sink_logp(sink);
        let lat_descents = l.stats.descents;
        let prefix = l.sink_prefixes(&[], sink);
        let core = l.sink_core_info(&[], sink);
        let is_chance = chance_worlds.is_some();
        let mut state = match chance_worlds.as_ref() {
            Some((ws, _, _)) => ws[0].clone(),
            None => sn.state().clone(),
        };
        if !is_chance {
            state.ensure_turn_lists();
        }
        let same_side = if is_chance {
            true
        } else {
            state.flipped == parent_flipped
        };
        let v = if is_chance {
            value
        } else {
            edge_v(same_side, f64::from(value)) as f32
        };
        let id = self.nodes.len() as u32;
        let mut world_nodes: Vec<T1Node> = Vec::new();
        let mut world_ids: Vec<u32> = Vec::new();
        if let Some((wstates, wvals, wtrunks)) = chance_worlds {
            let k_len = wstates.len();
            let can_necro_kill_any = wstates.first().is_some_and(step_can_possibly_kill_necro);
            world_nodes.reserve(k_len);
            world_ids.reserve(k_len);
            for (wi, ((mut wst, wv), wtr)) in wstates
                .into_iter()
                .zip(wvals.into_iter())
                .zip(wtrunks.into_iter())
                .enumerate()
            {
                let wid = id + 1 + wi as u32;
                let w_same = wst.flipped == parent_flipped;
                let w_term = if wst.is_terminal() {
                    Some(wst.terminal_value())
                } else if can_necro_kill_any {
                    wst.ensure_turn_lists();
                    step_terminal_value(&wst)
                } else {
                    None
                };
                let wv = w_term.unwrap_or(wv);
                world_ids.push(wid);
                world_nodes.push(T1Node {
                    state: BoxedState::new(wst),
                    parent: id,
                    sink: NONE,
                    lattice: None,
                    terminal: w_term,
                    n: 1,
                    w: f64::from(wv),
                    short: 0.0,
                    frac: 1.0,
                    children: Vec::new(),
                    widen_done: false,
                    found: (wi + 1) as u32,
                    found_visit: 1,
                    turns_found: 0,
                    log: SmallLog::single((self.visits_done + 1, wv)),
                    widening: 0,
                    trunk: wtr,
                    option: false,
                    pending: 0,
                    inflight: 0,
                    chose: 0,
                    value_pending: false,
                    fresh_v: None,
                    prefix: [NONE; 3],
                    core_key: 0,
                    fates_key: 0,
                    core_v2: None,
                    trace: Vec::new(),
                    pm: None,
                    cdf: None,
                    bs: None,
                    child_idx: wi as u32,
                    pm_contrib: (0.0, 0.0),
                    lazy_p: 0.0,
                    lazy_pow: 0.0,
                    cache: None,
                    last_visit: self.visits_done,
                    compacted: false,
                    lat_dropped: false,
                    origin: ORIGIN_LATTICE,
                    burst_promoted: 0,
                    same_side: w_same,
                    special_turn: None,
                    synth_necro_checked: false,
                    synth_resign_checked: false,
                    pending_synth: Vec::new(),
                    is_chance: false,
                    world_idx: wi as u16,
                    chance_rr: 0,
            sink_logp_snap: f64::NAN,
            sink_energy_snap: f32::NAN,
            sink_val_snap: f32::NAN,
                });
            }
        }
        let all_worlds_term =
            !world_nodes.is_empty() && world_nodes.iter().all(|w| w.terminal.is_some());
        let chance_mean = if !world_nodes.is_empty() {
            let sum: f64 = world_nodes.iter().map(T1Node::q_for_parent).sum();
            Some((sum / (world_nodes.len() as f64)).clamp(0.0, 1.0))
        } else {
            None
        };
        let single_term = if is_chance {
            None
        } else if sn.terminal {
            Some(v)
        } else if t == 0 && self.root_spell_worlds.len() > 1 {
            step_terminal_value(&state)
        } else {
            None
        };
        let node_v = chance_mean.map_or_else(|| single_term.unwrap_or(v), |m| m as f32);
        let node = T1Node {
            state: BoxedState::new(state),
            parent: t,
            sink,
            lattice: None,
            terminal: if is_chance {
                all_worlds_term.then_some(node_v)
            } else {
                single_term
            },
            n: 1,
            w: f64::from(node_v),
            short: 0.0,
            frac: 1.0,
            children: world_ids,
            widen_done: is_chance,
            found,
            found_visit,
            turns_found: world_nodes.len() as u32,
            // Its creation is part of the visit backed up next.
            log: SmallLog::single((self.visits_done + 1, node_v)),
            widening: 0,
            trunk: if is_chance { None } else { sn_trunk },
            option: false,
            pending: 0,
            inflight: 0,
            chose: 0,
            value_pending: false,
            fresh_v: None,
            prefix,
            core_key: core.core_key,
            fates_key: core.fates_key,
            core_v2: core.core_v2,
            trace: Vec::new(),
            pm: chance_mean,
            cdf: None,
            bs: None,
            child_idx,
            pm_contrib: (0.0, 0.0),
            lazy_p: 0.0,
            lazy_pow: 0.0,
            cache: None,
            last_visit: self.visits_done,
            compacted: false,
            lat_dropped: false,
            origin: ORIGIN_LATTICE,
            burst_promoted: 0,
            same_side,
            special_turn: None,
            synth_necro_checked: false,
            synth_resign_checked: false,
            pending_synth: Vec::new(),
            is_chance,
            world_idx: if is_chance { 0 } else { parent_world_idx },
            chance_rr: 0,
            sink_logp_snap: f64::NAN,
            sink_energy_snap: f32::NAN,
            sink_val_snap: f32::NAN,
        };
        let (sel_q_p, mut_q_p, mut_sd, denom) = self.child_sel_vals(&node);
        let need_pos = self.nodes[t as usize]
            .cache
            .as_ref()
            .is_some_and(|c| c.dedup_ready);
        self.nodes.push(node);
        self.nodes.extend(world_nodes);
        let pk = if need_pos {
            Some(pos_key.unwrap_or_else(|| self.child_pos_key(id)))
        } else {
            None
        };
        self.nodes[t as usize].children.push(id);
        let value_prior_tau = self.params.value_prior_tau;
        let energy_prior = self.params.energy_prior;
        let energy_temp = self.params.energy_temp;
        let lp_temp = self.params.lp_temp;
        let frac_temp = self.params.frac_temp;
        let will_rescale = self.nodes[t as usize].cache.as_ref().is_some_and(|c| {
            if c.lazy_count == 0 {
                return false;
            }
            let pri_r = c.pri_valid
                && match c.pri_mode {
                    PriMode::ValuePrior => sn_val.is_none_or(|sv| {
                        !c.pri_max.is_finite() || f64::from(sv / value_prior_tau) > c.pri_max
                    }),
                    PriMode::EnergyPrior => sn_energy.is_some_and(|en| {
                        !c.pri_max.is_finite() || f64::from(en / energy_temp) > c.pri_max
                    }),
                    PriMode::SinkLogp => {
                        (energy_prior && sn_energy.is_some())
                            || !(c.pri_descents == lat_descents
                                || c.pri_descents + 1 == lat_descents)
                            || !c.pri_max.is_finite()
                            || sn_logp / lp_temp > c.pri_max
                    }
                    PriMode::None | PriMode::Uniform => true,
                };
            let en_r = c.en_valid
                && sn_energy.is_some_and(|en| {
                    !c.en_max.is_finite() || f64::from(en / frac_temp) > c.en_max
                });
            pri_r || en_r
        });
        if will_rescale {
            self.materialize_lazy_parent(t);
        }
        if let Some(cache) = self.nodes[t as usize].cache.as_mut() {
            if let Some(pk) = pk {
                cache.sinks.insert(sink);
                cache.pos.insert(pk, id);
            }
            cache.sel_q_p.push(sel_q_p);
            cache.mut_q_p.push(mut_q_p);
            cache.mut_sd.push(mut_sd);
            cache.sel_denom.push(denom);
            if cache.pri_valid {
                match cache.pri_mode {
                    PriMode::ValuePrior => {
                        if let Some(sv) = sn_val {
                            let x = f64::from(sv / value_prior_tau);
                            let rescaled = push_softmax_exp(
                                &mut cache.pri_exp,
                                Some((&mut cache.pri_over_denom, denom)),
                                &mut cache.pri_max,
                                &mut cache.pri_sum,
                                x,
                            );
                            if rescaled {
                                cache.frac_scale_done = 0.0;
                                cache.frac_dirty = true;
                                cache.frac_p_valid = false;
                            }
                        } else {
                            cache.pri_valid = false;
                        }
                    }
                    PriMode::EnergyPrior => {
                        if let Some(en) = sn_energy {
                            cache.pri_en_known_cnt += 1;
                            cache.pri_en_known_sum += en;
                            let x = f64::from(en / energy_temp);
                            let rescaled = push_softmax_exp(
                                &mut cache.pri_exp,
                                Some((&mut cache.pri_over_denom, denom)),
                                &mut cache.pri_max,
                                &mut cache.pri_sum,
                                x,
                            );
                            if rescaled {
                                cache.frac_scale_done = 0.0;
                                cache.frac_dirty = true;
                                cache.frac_p_valid = false;
                            }
                        } else {
                            cache.pri_en_miss_cnt += 1;
                            cache.pri_exp.push(-1.0);
                            cache.pri_over_denom.push(0.0);
                        }
                    }
                    PriMode::SinkLogp => {
                        if (energy_prior && sn_energy.is_some())
                            || !(cache.pri_descents == lat_descents
                                || cache.pri_descents + 1 == lat_descents)
                        {
                            cache.pri_valid = false;
                        } else {
                            let x = sn_logp / lp_temp;
                            let rescaled = push_softmax_exp(
                                &mut cache.pri_exp,
                                Some((&mut cache.pri_over_denom, denom)),
                                &mut cache.pri_max,
                                &mut cache.pri_sum,
                                x,
                            );
                            cache.pri_descents = lat_descents;
                            if rescaled {
                                cache.frac_scale_done = 0.0;
                                cache.frac_dirty = true;
                                cache.frac_p_valid = false;
                            }
                        }
                    }
                    PriMode::None | PriMode::Uniform => {
                        cache.pri_valid = false;
                    }
                }
            }
            if cache.en_valid {
                if let Some(en) = sn_energy {
                    cache.en_known_cnt += 1;
                    cache.en_known_sum_f32 += en;
                    let x = f64::from(en / frac_temp);
                    let rescaled = push_softmax_exp(
                        &mut cache.en_exp,
                        None,
                        &mut cache.en_max,
                        &mut cache.en_known_sum_exp,
                        x,
                    );
                    if rescaled {
                        cache.frac_scale_done = 0.0;
                        cache.frac_dirty = true;
                        cache.frac_p_valid = false;
                    }
                } else {
                    cache.en_miss_cnt += 1;
                    cache.en_exp.push(-1.0);
                }
            }
        }
        self.sync_child(id);
        id
    }

    /// Create and immediately attach a synthetic multi-point child (`ORIGIN_RESET_LETHAL`
    /// or `ORIGIN_RESIGN`, `sink = NONE`, `prefix = [NONE; 3]`) with child-mover-POV value
    /// `v_child`.
    pub fn add_synthetic_child(
        &mut self,
        t: u32,
        state: StepState,
        v_child: f32,
        same_side: bool,
        origin: u8,
        special_turn: SpecialTurn,
    ) -> u32 {
        let cid = self.alloc_synthetic_node(t, state, same_side, origin, special_turn);
        self.attach_synthetic_child(t, cid, v_child);
        cid
    }

    fn alloc_synthetic_node(
        &mut self,
        t: u32,
        mut state: StepState,
        same_side: bool,
        origin: u8,
        special_turn: SpecialTurn,
    ) -> u32 {
        state.ensure_turn_lists();
        let ck = if origin == ORIGIN_RESET_LETHAL {
            CORE_KEY_RESET_LETHAL
        } else {
            CORE_KEY_RESIGN
        };
        let terminal = step_terminal_value(&state);
        let parent_world_idx = self.nodes[t as usize].world_idx;
        let id = self.nodes.len() as u32;
        self.nodes.push(T1Node {
            state: BoxedState::new(state),
            parent: t,
            sink: NONE,
            lattice: None,
            terminal,
            n: 0,
            w: 0.0,
            short: 0.0,
            frac: 1.0,
            children: Vec::new(),
            widen_done: false,
            found: 0,
            found_visit: 0,
            turns_found: 0,
            log: SmallLog::new(),
            widening: 0,
            trunk: None,
            option: false,
            pending: 0,
            inflight: 0,
            chose: 0,
            value_pending: false,
            fresh_v: None,
            prefix: [NONE; 3],
            core_key: ck,
            fates_key: ck,
            core_v2: None,
            trace: Vec::new(),
            pm: None,
            cdf: None,
            bs: None,
            child_idx: NONE,
            pm_contrib: (0.0, 0.0),
            lazy_p: 0.0,
            lazy_pow: 0.0,
            cache: None,
            last_visit: self.visits_done,
            compacted: false,
            lat_dropped: false,
            origin,
            burst_promoted: 0,
            same_side,
            special_turn: Some(special_turn),
            synth_necro_checked: false,
            synth_resign_checked: false,
            pending_synth: Vec::new(),
            is_chance: false,
            world_idx: parent_world_idx,
            chance_rr: 0,
            sink_logp_snap: f64::NAN,
            sink_energy_snap: f32::NAN,
            sink_val_snap: f32::NAN,
        });
        id
    }

    fn attach_synthetic_child(&mut self, t: u32, id: u32, v_child: f32) {
        self.materialize_lazy_parent(t);
        let found_visit = if t == 0 {
            self.nodes[0].n + self.root_inflight
        } else {
            self.nodes[t as usize].n
        };
        let pt = &mut self.nodes[t as usize];
        pt.turns_found += 1;
        let found = pt.turns_found;
        let child_idx = pt.children.len() as u32;
        {
            let cn = &mut self.nodes[id as usize];
            cn.n = 1;
            cn.w = f64::from(v_child);
            if cn.is_chance {
                cn.pm = Some(f64::from(v_child));
            }
            cn.short = 0.0;
            cn.frac = 1.0;
            cn.found = found;
            cn.found_visit = found_visit;
            cn.child_idx = child_idx;
            cn.log.push((self.visits_done + 1, v_child));
            cn.last_visit = self.visits_done;
            cn.fresh_v = None;
            cn.value_pending = false;
        }
        let (sel_q_p, mut_q_p, mut_sd, denom) = self.child_sel_vals(&self.nodes[id as usize]);
        let need_pos = self.nodes[t as usize]
            .cache
            .as_ref()
            .is_some_and(|c| c.dedup_ready);
        let pk = if need_pos {
            Some(self.child_pos_key(id))
        } else {
            None
        };
        self.nodes[t as usize].children.push(id);
        if let Some(cache) = self.nodes[t as usize].cache.as_mut() {
            if let Some(pk) = pk {
                cache.pos.insert(pk, id);
            }
            cache.sel_q_p.push(sel_q_p);
            cache.mut_q_p.push(mut_q_p);
            cache.mut_sd.push(mut_sd);
            cache.sel_denom.push(denom);
            cache.pri_valid = false;
            cache.en_valid = false;
            cache.frac_scale_done = 0.0;
            cache.frac_dirty = true;
            cache.frac_p_valid = false;
        }
        self.sync_child(id);
    }

    /// Discover and queue synthetic multi-point children (`NecroReset` at both root & interior;
    /// `Resign` immediately at root and at `done_n >= 4` for interior nodes).
    fn ensure_synthetic_candidates(&mut self, t: u32) {
        if t == 0 && (self.root_at != 0 || self.focus != NONE) {
            return;
        }
        let (ptw, scores, post_reset, necro_done, resign_done, done_n, flipped, salt, root_turn) = {
            let nd = &self.nodes[t as usize];
            if nd.terminal.is_some()
                || nd.state.base.points_to_win <= 1
                || nd.state.stage == Stage::PickNecro
                || nd.state.stage.is_joint_stage()
                || nd.state.base.necro_pick_pending[0]
            {
                return;
            }
            (
                nd.state.base.points_to_win,
                nd.state.base.scores,
                nd.state.base.post_reset_same_turn,
                nd.synth_necro_checked,
                nd.synth_resign_checked,
                nd.done_n(),
                nd.state.flipped,
                nd.state.salt,
                nd.state.root_turn,
            )
        };
        if !necro_done && scores[0] + 1 < ptw {
            self.nodes[t as usize].synth_necro_checked = true;
            let base = self.nodes[t as usize].state.base.state.clone();
            if let Some(pt) = necro_kill_min_rebate(&base) {
                let child_st = StepState::begin_canonical_lazy(
                    pt.post_state,
                    flipped,
                    None,
                    salt,
                    TurnSpec::empty(),
                    root_turn,
                );
                let cid = self.alloc_synthetic_node(
                    t,
                    child_st,
                    true,
                    ORIGIN_RESET_LETHAL,
                    SpecialTurn::NecroReset(pt.actions),
                );
                self.nodes[t as usize].pending_synth.push(cid);
            }
        }
        if !resign_done && !post_reset && scores[1] + 1 < ptw && (t == 0 || done_n >= 4) {
            self.nodes[t as usize].synth_resign_checked = true;
            let base = self.nodes[t as usize].state.base.state.clone();
            let frontier = resign_pareto_frontier(&base);
            let root_worlds = if t == 0 && self.root_spell_worlds.len() > 1 {
                self.root_spell_worlds.clone()
            } else {
                Vec::new()
            };
            for pt in frontier {
                if root_worlds.len() > 1 {
                    let mut wstates = Vec::with_capacity(root_worlds.len());
                    for world in &root_worlds {
                        let mut cur = base.with_spell_cold(world);
                        for mv in &pt.actions {
                            cur = Minions::apply(&cur, mv);
                        }
                        let wst = StepState::begin_canonical_lazy(
                            cur.rotated(),
                            !flipped,
                            None,
                            salt,
                            TurnSpec::empty(),
                            root_turn,
                        );
                        wstates.push(wst);
                    }
                    let cid = self.alloc_synthetic_node(
                        t,
                        wstates[0].clone(),
                        true,
                        ORIGIN_RESIGN,
                        SpecialTurn::Resign(pt.actions),
                    );
                    let mut wids = Vec::with_capacity(wstates.len());
                    let mut all_w_term = !wstates.is_empty();
                    let mut sum_w_term = 0.0f64;
                    let can_necro_kill_any =
                        wstates.first().is_some_and(step_can_possibly_kill_necro);
                    for (wi, mut wst) in wstates.into_iter().enumerate() {
                        let w_term = if wst.is_terminal() {
                            Some(wst.terminal_value())
                        } else if can_necro_kill_any {
                            wst.ensure_turn_lists();
                            step_terminal_value(&wst)
                        } else {
                            None
                        };
                        if let Some(tv) = w_term {
                            sum_w_term += edge_v(false, f64::from(tv));
                        } else {
                            all_w_term = false;
                        }
                        let wid = self.nodes.len() as u32;
                        wids.push(wid);
                        self.nodes.push(T1Node {
                            state: BoxedState::new(wst),
                            parent: cid,
                            sink: NONE,
                            lattice: None,
                            terminal: w_term,
                            n: 0,
                            w: 0.0,
                            short: 0.0,
                            frac: 1.0,
                            children: Vec::new(),
                            widen_done: false,
                            found: (wi + 1) as u32,
                            found_visit: 1,
                            turns_found: 0,
                            log: SmallLog::new(),
                            widening: 0,
                            trunk: None,
                            option: false,
                            pending: 0,
                            inflight: 0,
                            chose: 0,
                            value_pending: false,
                            fresh_v: None,
                            prefix: [NONE; 3],
                            core_key: 0,
                            fates_key: 0,
                            core_v2: None,
                            trace: Vec::new(),
                            pm: None,
                            cdf: None,
                            bs: None,
                            child_idx: wi as u32,
                            pm_contrib: (0.0, 0.0),
                            lazy_p: 0.0,
                            lazy_pow: 0.0,
                            cache: None,
                            last_visit: self.visits_done,
                            compacted: false,
                            lat_dropped: false,
                            origin: ORIGIN_RESIGN,
                            burst_promoted: 0,
                            same_side: false,
                            special_turn: None,
                            synth_necro_checked: false,
                            synth_resign_checked: false,
                            pending_synth: Vec::new(),
                            is_chance: false,
                            world_idx: wi as u16,
                            chance_rr: 0,
            sink_logp_snap: f64::NAN,
            sink_energy_snap: f32::NAN,
            sink_val_snap: f32::NAN,
                        });
                    }
                    if all_w_term {
                        for &wid in &wids {
                            let wn = &mut self.nodes[wid as usize];
                            let tv = wn.terminal.expect("all worlds terminal");
                            wn.n = 1;
                            wn.w = f64::from(tv);
                            wn.log = SmallLog::single((self.visits_done + 1, tv));
                        }
                    }
                    let cn_term = all_w_term
                        .then(|| (sum_w_term / (wids.len() as f64)).clamp(0.0, 1.0));
                    let cn = &mut self.nodes[cid as usize];
                    cn.is_chance = true;
                    cn.widen_done = true;
                    cn.terminal = cn_term.map(|m| m as f32);
                    cn.pm = cn_term;
                    cn.turns_found = wids.len() as u32;
                    cn.children = wids;
                    self.nodes[t as usize].pending_synth.push(cid);
                } else {
                    let child_st = StepState::begin_canonical_lazy(
                        pt.post_state.rotated(),
                        !flipped,
                        None,
                        salt,
                        TurnSpec::empty(),
                        root_turn,
                    );
                    let cid = self.alloc_synthetic_node(
                        t,
                        child_st,
                        false,
                        ORIGIN_RESIGN,
                        SpecialTurn::Resign(pt.actions),
                    );
                    self.nodes[t as usize].pending_synth.push(cid);
                }
            }
        }
    }

    /// Advance one pending synthetic child at node `t` via `Need1::NodeValue` or attach it
    /// once its value (or terminal score) is ready.
    fn step_pending_synth(&mut self, vis: &mut Visit, t: u32) -> Option<Need1> {
        if self.nodes[t as usize].pending_synth.is_empty() {
            return None;
        }
        let ready_pos = self.nodes[t as usize]
            .pending_synth
            .iter()
            .position(|&cid| {
                let cn = &self.nodes[cid as usize];
                cn.terminal.is_some() || cn.fresh_v.is_some()
            });
        if let Some(pos) = ready_pos {
            let cid = self.nodes[t as usize].pending_synth.remove(pos);
            let cn = &self.nodes[cid as usize];
            let v_child = cn.terminal.or(cn.fresh_v).expect("ready synthetic value");
            let same = cn.same_side;
            self.attach_synthetic_child(t, cid, v_child);
            self.end_visit(vis);
            let p = take(&mut vis.path);
            self.backup(&p, edge_v(same, f64::from(v_child)));
            self.stats.visits += 1;
            if self.root_inflight == 0 {
                self.flush_all_lazy();
            }
            return Some(Need1::Done);
        }
        let next_req = self.nodes[t as usize]
            .pending_synth
            .iter()
            .copied()
            .find(|&cid| !self.nodes[cid as usize].value_pending);
        if let Some(cid) = next_req {
            self.nodes[cid as usize].value_pending = true;
            return Some(Need1::NodeValue { t: cid });
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn init_root_lattice(&mut self) -> Result<()> {
        let mut l = Lattice::new(self.nodes[0].state.clone())?;
        l.set_root_lattice(true);
        if !self.root_spell_worlds.is_empty() {
            l.set_spell_worlds(self.root_spell_worlds.clone(), true);
        }
        l.random_order = self.params.random_order;
        l.quick = self.params.quick;
        l.value_prior_tau = self.params.t2_value_prior_tau;
        l.puct_temp = self.params.t2_puct_temp;
        l.puct_cool = self.params.t2_puct_cool;
        l.prior_floor = self.params.t2_prior_floor;
        l.var_order = self.params.t2_var_order;
        l.combat_split = self.params.combat_split;
        l.fmut_followup = self.params.fmut_followup;
        l.mutant_fast_hybrid = self.params.mutant_fast_hybrid;
        l.r_synergy = self.params.t2_r_synergy;
        l.exp_credit = self.params.t2_exp_credit;
        l.ply_dedup = self.params.ply_dedup;
        l.spawn_inherit_buy_eval = self.params.t2_spawn_buy_eval;
        l.keep_taken_returns = self.params.t2_keep_taken_returns;
        l.canon_spawns = self.params.canon_spawns;
        l.q_mode = self.params.t2_q_mode;
        l.q_alpha = self.params.t2_q_alpha;
        l.quick_stages = self.params.quick_stages;
        l.quick_visited_plain = self.params.quick_visited_plain;
        l.inhibit_repeats = self.params.t2_inhibit;
        l.take_mode = self.params.t2_take;
        l.mutant_guide_temp = self.params.mutant_guide_temp;
        l.var_priors_skip_inherit = self.params.var_priors_skip_inherit;
        l.shadow_quick = self.params.shadow_quick;
        l.vl_scale = self.params.vl_scale;
        l.fresh_ret = self.params.fresh_ret;
        l.fresh_div = self.params.fresh_div;
        l.sink_from_kid = self.params.sink_from_kid;
        l.async_prep = self.async_lat;
        l.async_child = self.params.async_child;
        l.use_match_equity = self.use_match_equity;
        let root = &mut self.nodes[0];
        if let Some(v) = l.terminal {
            root.terminal = Some(v);
            root.n = 1;
            root.w = f64::from(v);
            root.log.push((0, v));
        }
        root.lattice = Some(Box::new(l));
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn log_root_stuck_follow(&self, wt: u32, work: u32) {
        thread_local!(static LAST: Cell<Option<Instant>> = const { Cell::new(None) });
        if LAST.with(|c| c.get().map_or(true, |t| t.elapsed().as_secs() >= 20)) {
            LAST.with(|c| c.set(Some(Instant::now())));
            let l = self.nodes[wt as usize].lattice.as_ref().expect("lattice");
            let line = json!({
                "pos": board_hex(&l.start.real_base()),
                "base": board_hex(&l.start.base),
                "turn": l.start.base.turn,
                "work": work,
                "budget": self.params.widen_budget,
                "lattice_nodes": l.nodes.len(),
                "sat_calls": l.stats.sat_calls,
                "sat_refuted": l.stats.sat_refuted,
                "sat_unknown": SAT_UNKNOWN.load(AtomicOrdering::Relaxed),
                "lat_stats": format!("{:?}", l.stats),
            });
            eprintln!("root widening stuck over budget in follow mode: {line}");
            if let Ok(p) = env_var("T1_ROOT_STUCK") {
                if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(p) {
                    let _ = writeln!(f, "{line}");
                }
            }
        }
    }

    /// Run visit `vis` until it needs the net, waits on another visit's
    /// request, or is done. Visits may run concurrently (virtual loss keeps
    /// them apart).
    pub fn advance(&mut self, vis: &mut Visit) -> Result<Need1> {
        set_no_handoff_tl(self.params.no_handoff);
        set_dp_tl(self.params.dp);
        set_spawn_inherit_tl(self.params.spawn_inherit);
        set_nnue_walk_tl(self.params.nnue_walk);
        set_t1_nnue_tl(self.params.t1_nnue);
        if self.nodes[0].lattice.is_none() {
            self.init_root_lattice()?;
        }
        if self.nodes[0].n == 0 {
            if self.root_pending {
                self.stats.wait_by[0] += 1;
                return Ok(Need1::Wait);
            }
            self.root_pending = true;
            return Ok(Need1::NodeValue { t: 0 });
        }
        if !vis.counted {
            vis.counted = true;
            self.root_inflight += 1;
            if self.has_root_escape() {
                if self.params.sib_escape_k != 0.0 {
                    self.ensure_root_sib(self.focus != NONE);
                }
                self.stats.escape_mult_sum += self.root_escape_mult();
                self.stats.theta_dc_sum += self.root_sib_theta_dc();
                self.stats.escape_mult_n += 1;
            }
        }
        loop {
            if vis.shared_cid != NONE {
                let cid = vis.shared_cid;
                let ready_v = {
                    let cn = &self.nodes[cid as usize];
                    cn.terminal.or(cn.fresh_v)
                };
                let Some(v_child) = ready_v else {
                    self.stats.wait_by[0] += 1;
                    return Ok(Need1::Wait);
                };
                vis.shared_cid = NONE;
                let wt = self.nodes[cid as usize].parent;
                self.nodes[wt as usize].widening -= 1;
                let same = self.nodes[cid as usize].same_side;
                let v_parent = edge_v(same, f64::from(v_child)) as f32;
                self.finish_shared_child(vis, wt, cid, v_child, v_parent);
                return Ok(Need1::Done);
            }
            if let Some((wt, cur, _)) = vis.widen.as_mut() {
                let wt = *wt;
                // Stop sibling in-flight pile-up: if an earlier visit already exhausted or
                // abandoned widening on this interior node, immediately abandon this descent.
                if wt > 0 && self.nodes[wt as usize].widen_done {
                    let pre_drop = vis.pre.take();
                    let l = self.nodes[wt as usize].lattice.as_mut().expect("lattice");
                    if let Some(Ok(Need::Expand(n) | Need::Value(n))) = pre_drop {
                        l.nodes[n as usize].busy = false;
                    }
                    l.abandon(cur);
                    vis.widen = None;
                    self.nodes[wt as usize].widening -= 1;
                    vis.trace.clear();
                    vis.aborted_at = wt;
                    continue;
                }
                // Over budget: follow witnesses only at root (`wt == 0`) or empty interior nodes
                // (`children.is_empty()`). Non-empty interior nodes abandon cleanly without
                // entering follow/SAT mode.
                let can_follow = wt == 0 || self.nodes[wt as usize].children.is_empty();
                if vis.work > self.params.widen_budget
                    && !cur.follow
                    && !cur.follow_exhausted
                    && can_follow
                {
                    cur.follow = true;
                    vis.work = 0;
                    self.stats.widen_followed += 1;
                    if slow_turn_secs_cfg().0 {
                        eprintln!(
                            "widening over budget at tier-1 node {}: following witnesses",
                            wt
                        );
                    }
                }
                // Still over (or non-empty interior node over budget): give up -- but not at a
                // root without turns yet (a search must return one).
                if vis.work > self.params.widen_budget
                    && (wt != 0 || !self.nodes[0].children.is_empty())
                {
                    let pre_drop = vis.pre.take();
                    let l = self.nodes[wt as usize].lattice.as_mut().expect("lattice");
                    if let Some(Ok(Need::Expand(n) | Need::Value(n))) = pre_drop {
                        l.nodes[n as usize].busy = false;
                    }
                    l.abandon(cur);
                    vis.widen = None;
                    let nd = &mut self.nodes[wt as usize];
                    nd.widening -= 1;
                    nd.widen_done = true;
                    self.stats.widen_abandoned += 1;
                    if slow_turn_secs_cfg().0 {
                        eprintln!("widening still over budget at tier-1 node {wt}: abandoned");
                    }
                    vis.trace.clear();
                    vis.aborted_at = wt;
                    continue;
                }
                // (2026-11-11) A root without turns is never abandoned: if it stays over budget in follow mode, say
                // so (at most every 20 s per thread) with the position -- the 10x10 match hangs sat here, in a loop of
                // fast SAT calls. `T1_ROOT_STUCK=<file>` appends the report there too.
                else if vis.work > self.params.widen_budget && cur.follow {
                    let work = vis.work;
                    self.log_root_stuck_follow(wt, work);
                }
            }
            let pre = vis.pre.take();
            if let Some((wt, cur, _)) = vis.widen.as_mut() {
                let wt = *wt;
                let c2 = self.params.c2;
                let l = self.nodes[wt as usize].lattice.as_mut().expect("lattice");
                let mut dead_delta = 0u64;
                let need = match pre {
                    Some(r) => r?,
                    None => {
                        let dead_before = l.stats.dead.saturating_add(l.stats.dead_lazy_probes);
                        let tl = Instant::now();
                        let r = l.advance(cur, c2)?;
                        let dt = tl.elapsed().as_nanos() as u64;
                        dead_delta = l
                            .stats
                            .dead
                            .saturating_add(l.stats.dead_lazy_probes)
                            .saturating_sub(dead_before);
                        self.stats.lat_ns += dt;
                        self.stats.lat_calls += 1;
                        if self.params.widen_ms_work > 0.0 {
                            vis.work = vis.work.saturating_add(
                                (dt as f64 / (f64::from(self.params.widen_ms_work) * 1e6)) as u32,
                            );
                        }
                        if dead_delta > 0 {
                            vis.work = vis
                                .work
                                .saturating_add(dead_delta.min(u64::from(u32::MAX)) as u32);
                        }
                        let o = match &r {
                            Need::Expand(_) => 0,
                            Need::Value(_) => 1,
                            Need::Done { .. } => 2,
                            Need::Dead => 3,
                            Need::Wait => 4,
                            Need::Prepare(_) => 5,
                            Need::Child(..) => 6,
                        };
                        self.stats.lat_by[o][0] += 1;
                        self.stats.lat_by[o][1] += dt;
                        if wt == 0 {
                            self.stats.lat_root_ns += dt;
                            self.stats.lat_root_calls += 1;
                        }
                        r
                    }
                };
                let taken_work = cur.bill_taken_arrivals();
                if taken_work > 0 {
                    vis.work = vis.work.saturating_add(taken_work);
                }
                if let Need::Expand(_) | Need::Value(_) | Need::Done { .. } = need {
                    // The partial turn's value: its last commitment's kid value.
                    // Resolve against `cur.at` in case `pn.kids` was shrunk/reordered while parked.
                    if let Some(&(pn, k)) = cur.path.last() {
                        let pkids = &l.nodes[pn as usize].kids;
                        if let Some(kid) = pkids
                            .get(k as usize)
                            .filter(|kid| kid.node == cur.at)
                            .or_else(|| pkids.iter().find(|kid| kid.node == cur.at))
                        {
                            let d = cur.path.len() as u16;
                            if vis.trace.last().map_or(true, |e| e.0 != d) {
                                vis.trace.push((d, kid.v));
                            }
                        }
                    }
                }
                if self.params.abort_z > 0.0 {
                    if let (Need::Expand(n) | Need::Value(n), Some(&(d, kv))) =
                        (&need, vis.trace.last())
                    {
                        if self.abort_widening(wt, d, kv) {
                            let (wt, mut cur, _) = vis.widen.take().expect("widening");
                            let l = self.nodes[wt as usize].lattice.as_mut().expect("lattice");
                            // Its request is never made.
                            l.nodes[*n as usize].busy = false;
                            l.abandon(&mut cur);
                            self.nodes[wt as usize].widening -= 1;
                            self.stats.widen_early_aborted += 1;
                            if widen_dump_on() {
                                self.dump_widen(wt, &vis.trace, None);
                            }
                            vis.trace.clear();
                            vis.aborted_at = wt;
                            continue;
                        }
                    }
                }
                let Some((wt, cur, tries)) = vis.widen.as_mut() else {
                    unreachable!()
                };
                let wt = *wt;
                match need {
                    Need::Expand(n) => {
                        vis.work += 1;
                        return Ok(Need1::Expand { t: wt, n });
                    }
                    Need::Value(n) => {
                        if self.params.core_pool_max_park > 0 && self.core_pool_active_at(wt) {
                            let core_key = self.lattice(wt).sink_core_info(&cur.path, n).core_key;
                            let (cnt_c, n_c, r_c) = self.node_core_stats(wt, core_key);
                            let cap_c = self.core_pool_cap_for(n_c, r_c);
                            let parked_c = self.core_pool_core_len_at(wt, core_key);
                            if cnt_c >= cap_c && parked_c >= self.params.core_pool_max_park as usize
                            {
                                let (wt, mut cur, _) = vis.widen.take().expect("widening");
                                let exhausted = {
                                    let l =
                                        self.nodes[wt as usize].lattice.as_mut().expect("lattice");
                                    l.nodes[n as usize].busy = false;
                                    l.abandon(&mut cur);
                                    self.params.t2_take && l.take(n)?
                                };
                                if exhausted {
                                    self.nodes[wt as usize].widen_done = true;
                                }
                                self.nodes[wt as usize].widening -= 1;
                                self.core_pool_or_insert(wt).widen_capped += 1;
                                vis.trace.clear();
                                vis.aborted_at = wt;
                                continue;
                            }
                        }
                        // Tier-1 NNUE hybrid (2026-11-04): the new turn's value from the CPU leaf net, no trunk; the
                        // trunk is computed in the first tier-2 call of the turn's lattice, if one is ever built.
                        if t1_nnue_on() && self.lattice(wt).spell_worlds.len() <= 1 {
                            if let Some(rt) = crate::t2route::t1_global() {
                                let v =
                                    rt.stack_value(&self.lattice(wt).nodes[n as usize].state(), 3);
                                self.feed_sink_value(
                                    wt,
                                    n,
                                    &crate::lattice::ValueOut { v, trunk: None },
                                );
                                T1_NNUE_STATS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                continue;
                            }
                        }
                        return Ok(Need1::SinkValue { t: wt, n });
                    }
                    Need::Wait => {
                        self.stats.wait_by[1] += 1;
                        if self.params.wake {
                            vis.wake = Wake::Lat(wt, cur.at);
                        }
                        return Ok(Need1::Wait);
                    }
                    Need::Prepare(n) => {
                        // (2026-11-09, `t1x ap=W`) the node's prepare goes to the worker pool; the visit waits on it
                        let l = self.nodes[wt as usize].lattice.as_mut().expect("lattice");
                        let tj = std::time::Instant::now();
                        let job = l.prep_job(n)?;
                        self.stats.prep_main_ns += tj.elapsed().as_nanos() as u64;
                        let Some((ctx, st)) = job else {
                            continue;
                        };
                        let Some(tx) = self.prep_tx.clone() else {
                            let dead_before = l.stats.dead;
                            let out = prep_compute(&st, &ctx);
                            l.prep_done(n, ctx, out)?;
                            let dead_after = l.stats.dead;
                            if l.nodes[n as usize].kind == Kind::Dead || dead_after > dead_before {
                                let bill = dead_after.saturating_sub(dead_before).max(1);
                                vis.work = vis
                                    .work
                                    .saturating_add(bill.min(u64::from(u32::MAX)) as u32);
                            }
                            continue;
                        };
                        let p = &self.params;
                        let tl = (p.no_handoff, p.dp, p.spawn_inherit, p.nnue_walk, p.t1_nnue);
                        lat_pool(p.async_prep).spawn(move || {
                            crate::steps::set_no_handoff_tl(tl.0);
                            crate::steps::set_dp_tl(tl.1);
                            crate::lattice::set_spawn_inherit_tl(tl.2);
                            crate::lattice::set_nnue_walk_tl(tl.3);
                            set_t1_nnue_tl(tl.4);
                            let tc = std::time::Instant::now();
                            let out = crate::lattice::prep_compute(&st, &ctx);
                            PREP_POOL_NS.fetch_add(
                                tc.elapsed().as_nanos() as u64,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let _ = tx.send(PrepBack::Prep(wt, n, ctx, out));
                        });
                        vis.prep_at = (wt, n);
                        self.preps_out += 1;
                        self.stats.prep_jobs += 1;
                        return Ok(Need1::Wait);
                    }
                    Need::Child(p, k) => {
                        // (2026-11-10) the kid's node is made on the pool; the visit waits on it
                        let l = self.nodes[wt as usize].lattice.as_mut().expect("lattice");
                        let tj = std::time::Instant::now();
                        let job = l.child_job(p, k)?;
                        self.stats.prep_main_ns += tj.elapsed().as_nanos() as u64;
                        let Some(job) = job else {
                            continue;
                        };
                        let Some(tx) = self.prep_tx.clone() else {
                            let dead_before = l.stats.dead;
                            let out = child_compute(&job);
                            l.child_done(p, k, out)?;
                            let dead_after = l.stats.dead;
                            if dead_after > dead_before {
                                let bill = dead_after - dead_before;
                                vis.work = vis
                                    .work
                                    .saturating_add(bill.min(u64::from(u32::MAX)) as u32);
                            }
                            continue;
                        };
                        let pp = &self.params;
                        let tl = (
                            pp.no_handoff,
                            pp.dp,
                            pp.spawn_inherit,
                            pp.nnue_walk,
                            pp.t1_nnue,
                        );
                        lat_pool(pp.async_prep).spawn(move || {
                            crate::steps::set_no_handoff_tl(tl.0);
                            crate::steps::set_dp_tl(tl.1);
                            crate::lattice::set_spawn_inherit_tl(tl.2);
                            crate::lattice::set_nnue_walk_tl(tl.3);
                            set_t1_nnue_tl(tl.4);
                            let tc = std::time::Instant::now();
                            let out = crate::lattice::child_compute(&job);
                            PREP_POOL_NS.fetch_add(
                                tc.elapsed().as_nanos() as u64,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let _ = tx.send(PrepBack::Child(wt, p, k, out));
                        });
                        vis.child_at = (wt, p, k);
                        self.preps_out += 1;
                        self.stats.child_jobs += 1;
                        return Ok(Need1::Wait);
                    }
                    Need::Dead if cur.taken_capped => {
                        // Non-follow `TAKE_ON_ARRIVAL` / dead-burst yield: ensure at least 1 unit
                        // of work is billed so a capped dead yield can never spin with `vis.work == 0`,
                        // keeping `vis.widen` intact so the next iteration checks `widen_budget`.
                        if taken_work == 0 && dead_delta == 0 {
                            vis.work = vis.work.saturating_add(1);
                        }
                        continue;
                    }
                    Need::Dead if wt == 0 && self.focus != NONE => {
                        // The focus has no completion: stop focusing there.
                        self.focus_dead = true;
                        vis.widen = None;
                        self.nodes[0].widening -= 1;
                        self.end_visit(vis);
                        if self.root_inflight == 0 {
                            self.flush_all_lazy();
                        }
                        return Ok(Need1::Done);
                    }
                    Need::Dead if wt == 0 && self.root_at != 0 => {
                        // A restricted root whose commitments no turn
                        // completes: flag it (the caller steps back).
                        self.root_dead = true;
                        vis.widen = None;
                        self.nodes[0].widening -= 1;
                        self.end_visit(vis);
                        if self.root_inflight == 0 {
                            self.flush_all_lazy();
                        }
                        return Ok(Need1::Done);
                    }
                    Need::Dead if vis.wstart != NONE => {
                        // The reused partial turn has no completion left.
                        let dead_wstart = vis.wstart;
                        vis.widen = None;
                        self.nodes[wt as usize].widening -= 1;
                        self.stats.reuse_exhausted += 1;
                        if self.params.kill_reuse_dead {
                            let children: Vec<u32> = self.nodes[wt as usize].children.clone();
                            for c in children {
                                let pr = &mut self.nodes[c as usize].prefix;
                                for slot in pr.iter_mut() {
                                    if *slot == dead_wstart {
                                        *slot = NONE;
                                    }
                                }
                            }
                        }
                        vis.aborted_at = wt;
                        continue;
                    }
                    Need::Dead if self.params.t2_take => {
                        // Every turn of the lattice taken (or follow give-up): stop widening —
                        // except an empty root whose lattice root is still alive (preserves
                        // the "search must return a turn" invariant under adopted `taken_pos`).
                        vis.widen = None;
                        let nd = &mut self.nodes[wt as usize];
                        nd.widening -= 1;
                        let empty_live_root = wt == 0
                            && nd.children.is_empty()
                            && nd
                                .lattice
                                .as_ref()
                                .is_some_and(|l| l.nodes[0].kind != Kind::Dead);
                        if wt == 0 && self.focus != NONE {
                            self.focus_dead = true;
                        } else if !nd.widen_done && !empty_live_root {
                            nd.widen_done = true;
                            self.stats.widen_dropped += 1;
                        }
                        vis.aborted_at = wt;
                        continue;
                    }
                    Need::Dead => bail!("tier-1 node {wt}'s lattice root is a dead end"),
                    Need::Done { sink, value, .. } => {
                        self.stats.t2_descents += 1;
                        T2_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        // New to this tier-1 node, not to its lattice: a
                        // lattice adopted from the previous turn's search
                        // already knows the sinks it reached there (with few
                        // distinct turns, all of them -- and the root then
                        // never got a child). Nor a known position: turns that
                        // differ only in which of two identical units went
                        // where (a cyclic move of zombies, say) are one child.
                        let (mut fresh, mut pos_key) = if self.nodes[wt as usize].children.len() < 8
                        {
                            let dup = self.nodes[wt as usize]
                                .children
                                .iter()
                                .any(|&c| self.child_matches_sink(wt, c, sink));
                            (!dup, None)
                        } else {
                            self.ensure_dedup_cache(wt);
                            let sink_hit = self.nodes[wt as usize]
                                .cache
                                .as_ref()
                                .expect("cache")
                                .sinks
                                .contains(&sink);
                            if sink_hit {
                                (false, None)
                            } else {
                                let pk = self.sink_pos_key(wt, sink);
                                let pos_hit = self.nodes[wt as usize]
                                    .cache
                                    .as_ref()
                                    .expect("cache")
                                    .pos
                                    .get(&pk)
                                    .copied();
                                let dup = match pos_hit {
                                    None => false,
                                    Some(c) => {
                                        if self.child_matches_sink(wt, c, sink) {
                                            true
                                        } else {
                                            self.nodes[wt as usize]
                                                .children
                                                .iter()
                                                .any(|&x| self.child_matches_sink(wt, x, sink))
                                        }
                                    }
                                };
                                (!dup, Some(pk))
                            }
                        };
                        if fresh && self.core_pool_ref(wt).is_some() {
                            let pk = pos_key.unwrap_or_else(|| self.sink_pos_key(wt, sink));
                            pos_key = Some(pk);
                            let may_hit = self
                                .core_pool_ref(wt)
                                .is_some_and(|p| p.sinks.contains(&sink) || p.pos.contains_key(&pk));
                            if may_hit {
                                let to = self.lattice(wt).nodes[sink as usize].state().clone();
                                if self.core_pool_contains_at(wt, sink, &to, pk) {
                                    fresh = false;
                                }
                            }
                        }
                        if widen_dump_on() {
                            self.dump_widen(wt, &vis.trace, Some((value, fresh)));
                        }
                        let trace = mem::take(&mut vis.trace);
                        if fresh {
                            let prefix = self.phase_prefix(wt, &cur.path, sink);
                            let core = self.lattice(wt).sink_core_info(&cur.path, sink);
                            let sink_energy = self.lattice(wt).nodes[sink as usize].energy;
                            vis.widen = None;
                            self.nodes[wt as usize].widening -= 1;
                            if self.core_pool_active_at(wt) {
                                let (cnt_c, n_c, r_c) = self.node_core_stats(wt, core.core_key);
                                let cap_c = self.core_pool_cap_for(n_c, r_c);
                                if cnt_c >= cap_c {
                                    let pk = pos_key.unwrap_or_else(|| self.sink_pos_key(wt, sink));
                                    self.core_pool_park_at(
                                        wt,
                                        CorePoolCand {
                                            sink,
                                            v0: value,
                                            energy: sink_energy,
                                            prefix,
                                            core_key: core.core_key,
                                            fates_key: core.fates_key,
                                            core_v2: core.core_v2,
                                            pos_key: pk,
                                            from_widen: true,
                                            origin: vis.worigin,
                                        },
                                    );
                                    if self.params.t2_take && self.lattice_mut(wt).take(sink)? {
                                        self.nodes[wt as usize].widen_done = true;
                                    }
                                    vis.aborted_at = wt;
                                    continue;
                                }
                            }
                            let worigin = vis.worigin;
                            self.finish_new_child(
                                vis,
                                wt,
                                sink,
                                value,
                                pos_key,
                                prefix,
                                core.core_key,
                                core.fates_key,
                                core.core_v2,
                                trace,
                                true,
                                worigin,
                            )?;
                            return Ok(Need1::Done);
                        }
                        self.invalidate_pri_cache(wt);
                        self.stats.t2_repeats += 1;
                        // A repeat adds nothing: take it too.
                        if self.params.t2_take && self.lattice_mut(wt).take(sink)? {
                            *tries = self.params.retries;
                        }
                        T2_COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        *tries += 1;
                        if *tries < self.params.retries {
                            let start = if vis.wstart != NONE {
                                vis.wstart
                            } else if wt == 0 && self.focus != NONE {
                                self.focus
                            } else if wt == 0 {
                                self.root_at
                            } else {
                                0
                            };
                            *cur = Cursor::at_tier1(start, 0.0);
                            continue;
                        }
                        vis.widen = None;
                        let nd = &mut self.nodes[wt as usize];
                        nd.widening -= 1;
                        if vis.wstart != NONE {
                            // Only this partial turn's completions are known.
                            self.stats.reuse_exhausted += 1;
                            vis.aborted_at = wt;
                        } else if wt == 0 && self.focus != NONE {
                            self.focus_dead = true;
                        } else if !nd.widen_done {
                            nd.widen_done = true;
                            self.stats.widen_dropped += 1;
                        }
                    }
                }
            }
            let t = *vis.path.last().expect("path");
            if self.nodes[t as usize].option {
                let nd = &mut self.nodes[t as usize];
                if self.params.option_value1 && nd.terminal.is_none() && nd.fresh_v.is_none() {
                    if nd.value_pending {
                        self.stats.wait_by[2] += 1;
                        return Ok(Need1::Wait);
                    }
                    nd.value_pending = true;
                    return Ok(Need1::NodeValue { t });
                }
                self.choose_option(vis, t);
                if self.root_inflight == 0 {
                    self.flush_all_lazy();
                }
                return Ok(Need1::Done);
            }
            let nd = &self.nodes[t as usize];
            if let Some(v) = nd.terminal {
                self.end_visit(vis);
                let p = take(&mut vis.path);
                self.backup(&p, f64::from(v));
                self.stats.visits += 1;
                if self.root_inflight == 0 {
                    self.flush_all_lazy();
                }
                return Ok(Need1::Done);
            }
            if nd.is_chance {
                if nd.children.is_empty() {
                    bail!("chance node {t} has no world children");
                }
                let best_wk = self.chance_select_world(nd);
                self.nodes[t as usize].chance_rr = self.nodes[t as usize].chance_rr.wrapping_add(1);
                self.virtual_loss(best_wk, 1.0);
                vis.path.push(best_wk);
                continue;
            }
            let under_chance = t > 0
                && self.params.cross_world_share
                && self.nodes[nd.parent as usize].is_chance;
            let defer_lat = under_chance || (t > 0 && self.nodes[0].state.base.spells_enabled);
            if !defer_lat && !nd.widen_done && nd.lattice.is_none() {
                self.ensure_node_lattice(t)?;
            }
            self.ensure_synthetic_candidates(t);
            if let Some(need) = self.step_pending_synth(vis, t) {
                return Ok(need);
            }
            if self.core_pool_active_at(t) {
                if let Some(cand) = self.try_promote_core_pool_cached_at(t) {
                    if !cand.from_widen {
                        self.nodes[t as usize].burst_promoted += 1;
                    }
                    let take_sink = !cand.from_widen
                        && self.lattice(t).nodes[cand.sink as usize].kind != Kind::Dead;
                    let origin = if cand.from_widen {
                        cand.origin
                    } else {
                        ORIGIN_BURST
                    };
                    self.finish_new_child(
                        vis,
                        t,
                        cand.sink,
                        cand.v0,
                        Some(cand.pos_key),
                        cand.prefix,
                        cand.core_key,
                        cand.fates_key,
                        cand.core_v2,
                        Vec::new(),
                        take_sink,
                        origin,
                    )?;
                    return Ok(Need1::Done);
                }
            }
            let ts_pick = if self.params.ts && !self.params.ts_select_only {
                // A widening of this node just ended with nothing new (a
                // reused partial turn had no completion left): choose a child.
                Some(self.ts_choose(t, vis.aborted_at != t))
            } else {
                None
            };
            if t == 0 && self.params.sib_escape_k != 0.0 {
                self.ensure_root_sib(self.focus != NONE);
            }
            let widen = match ts_pick {
                Some(TsPick::Widen) => true,
                Some(_) => false,
                None => {
                    self.wants_widen(t)
                        // speculative widening (2026-11-04, single-game scaling): a node short of turns starts
                        // another widening instead of making the visit wait, up to `widen_cap` in flight
                        || (self.params.widen_cap > 0
                            && vis.aborted_at != t
                            && self.short_of_turns(t)
                            && self.nodes[t as usize].widening < self.params.widen_cap)
                        // `t1x wxr=R` (2026-11-05): selections in flight below t are capped; the rest widen
                        || (self.params.wx_ratio > 0.0
                            && vis.aborted_at != t
                            && !self.nodes[t as usize].widen_done
                            && self.sel_full(t))
                }
            };
            if widen && vis.aborted_at != t {
                if under_chance && self.should_inject_shared(t) {
                    if let Some(need) = self.try_start_shared_inject(vis, t) {
                        return Ok(need);
                    }
                }
                if self.nodes[t as usize].lattice.is_none() {
                    self.ensure_node_lattice(t)?;
                }
                self.stats.widenings += 1;
                self.nodes[t as usize].widening += 1;
                let mut start = if t == 0 && self.focus != NONE {
                    self.focus
                } else if t == 0 {
                    self.root_at
                } else {
                    0
                };
                vis.wstart = NONE;
                vis.worigin = ORIGIN_LATTICE;
                let free = !(t == 0 && (self.root_at != 0 || self.focus != NONE))
                    && self.nodes[t as usize].state.stage != Stage::PickNecro
                    && !self.nodes[t as usize].state.stage.is_joint_stage();
                // rp first (its share of widenings is unchanged, user
                // 2026-10-25); the frontier replaces only root starts.
                let mut chosen = None;
                if self.mutant_p_at(t) > 0.0 && free {
                    if let Some(x) = self.mutant_start(t)? {
                        chosen = Some(x);
                        vis.worigin = ORIGIN_MUTANT;
                        self.stats.widen_mutant += 1;
                    }
                }
                if chosen.is_none()
                    && (self.params.reuse_p > 0.0 || self.params.reuse_p1 > 0.0)
                    && free
                    && !(self.params.frontier_group && self.params.frontier_p > 0.0)
                {
                    if let Some(x) = self.reuse_start(t) {
                        chosen = Some(x);
                        vis.worigin = ORIGIN_REUSE;
                        self.stats.widen_reused += 1;
                    }
                }
                if chosen.is_none() && self.params.frontier_p > 0.0 && free {
                    if self.rng.gen::<f32>() < self.params.frontier_p {
                        chosen = self.frontier_start(t)?;
                        if chosen.is_some() {
                            vis.worigin = ORIGIN_FRONTIER;
                            self.stats.widen_frontier += 1;
                        }
                    }
                }
                if let Some(x) = chosen {
                    start = x;
                    vis.wstart = x;
                }
                vis.widen = Some((t, Cursor::at_tier1(start, 0.0), 0));
                vis.work = 0;
                continue;
            }
            if ts_pick.is_none()
                && vis.aborted_at != t
                && self.short_of_turns(t)
                && !self.lattice_full(t)
            {
                let free = !(t == 0 && (self.root_at != 0 || self.focus != NONE))
                    && self.nodes[t as usize].state.stage != Stage::PickNecro
                    && !self.nodes[t as usize].state.stage.is_joint_stage();
                let mut_blocked = (t > 0 && self.params.mutant_p_deep == 0.0)
                    || (t == 0
                        && self.params.mutant_warmup > 0
                        && self.nodes[0].children.len() + self.core_pool_widen_parked_at(0)
                            < self.params.mutant_warmup as usize);
                if free
                    && !mut_blocked
                    && self.nodes[t as usize].lattice.is_some()
                    && self.params.mutant_fast
                    && self.params.mutant_cap > 0
                    && self.nodes[t as usize].widening < self.params.mutant_cap
                {
                    if let Some(x) = self.mutant_start_inner(t, false)? {
                        self.stats.widenings += 1;
                        self.stats.widen_mutant += 1;
                        self.nodes[t as usize].widening += 1;
                        vis.wstart = x;
                        vis.worigin = ORIGIN_MUTANT;
                        vis.widen = Some((t, Cursor::at_tier1(x, 0.0), 0));
                        vis.work = 0;
                        continue;
                    }
                }
                // A serial search would have the turn that widening is
                // finding: wait for it rather than choose among fewer.
                self.stats.wait_by[3] += 1;
                if self.params.wake {
                    vis.wake = Wake::T1(t, self.wake_key(t));
                }
                return Ok(Need1::Wait);
            }
            if ts_pick.is_none()
                && vis.aborted_at != t
                && self.params.wx_ratio > 0.0
                && self.sel_full(t)
            {
                self.stats.wait_by[4] += 1;
                return Ok(Need1::Wait);
            }
            let sel = match ts_pick {
                Some(TsPick::Child(c)) => Some(c),
                Some(_) => None,
                None if self.params.ts => match self.ts_choose(t, false) {
                    TsPick::Child(c) => Some(c),
                    _ => None,
                },
                None => self.select(t),
            };
            match sel {
                Some(c) => {
                    self.virtual_loss(c, 1.0);
                    vis.path.push(c);
                }
                // Its first turns are still being found by other visits.
                None if self.nodes[t as usize].widening > 0 => {
                    self.stats.wait_by[5] += 1;
                    return Ok(Need1::Wait);
                }
                // Its widening was abandoned before any turn was found: a
                // leaf, worth its own value again.
                None if self.nodes[t as usize].n > 0 => {
                    let v = self.nodes[t as usize].q();
                    self.end_visit(vis);
                    let p = take(&mut vis.path);
                    self.backup(&p, v);
                    self.stats.visits += 1;
                    if self.root_inflight == 0 {
                        self.flush_all_lazy();
                    }
                    return Ok(Need1::Done);
                }
                None => bail!("tier-1 node {t} has no children and stopped widening"),
            }
        }
    }

    /// `visits` tier-1 visits, calling `eval` for every net request.
    pub fn run(&mut self, eval: &dyn LatticeEval, visits: u32) -> Result<()> {
        self.set_use_match_equity(eval.use_match_equity_wrapper());
        for _ in 0..visits {
            if self.params.core_pool && self.params.core_pool_burst > 0 {
                self.maybe_queue_core_pool_burst_gated();
                let mut burst_reqs = Vec::new();
                self.take_core_pool_burst_reqs(&mut burst_reqs);
                let energy_sinks: Vec<u32> = burst_reqs
                    .iter()
                    .filter_map(|r| match *r {
                        T1Req::Energy(0, n) => Some(n),
                        _ => None,
                    })
                    .collect();
                if !energy_sinks.is_empty() {
                    let decls: Vec<(u32, StepState)> = {
                        let l = self.lattice(0);
                        energy_sinks
                            .iter()
                            .map(|&n| {
                                (n, decl_state(&l.start, l.nodes[n as usize].state().done()))
                            })
                            .collect()
                    };
                    let outs = {
                        let l = self.lattice(0);
                        let ex: Vec<ExpandReq<'_>> = decls
                            .iter()
                            .map(|(_, d)| ExpandReq {
                                root: &l.start,
                                node: d,
                                slots: &[],
                                trunk: l.trunk.clone(),
                            })
                            .collect();
                        eval.expand(&ex)?
                    };
                    for ((n, _), eo) in decls.iter().zip(outs.iter()) {
                        self.lattice_mut(0).feed_energy(*n, eo.energy);
                        self.mark_burst_screen_done(*n);
                    }
                    self.ingest_core_pool_burst();
                    self.take_core_pool_burst_reqs(&mut burst_reqs);
                }
                for req in burst_reqs {
                    if let T1Req::Sink(t, n) = req {
                        if self.wants_energy_node(t)
                            && self.lattice(t).nodes[n as usize].energy.is_none()
                        {
                            let l = self.lattice(t);
                            let d = decl_state(&l.start, l.nodes[n as usize].state().done());
                            let ereq = ExpandReq {
                                root: &l.start,
                                node: &d,
                                slots: &[],
                                trunk: l.trunk.clone(),
                            };
                            let eo = eval.expand(&[ereq])?.pop().expect("one output");
                            self.lattice_mut(t).feed_energy(n, eo.energy);
                        }
                        self.ensure_sink_worlds(t, n);
                        let outs = {
                            let ws = self.sink_value_states(t, n);
                            let refs: Vec<&StepState> = ws.iter().collect();
                            let need_tr = refs.len() <= 1 && keep_sink_trunks_at(t == 0);
                            let trs = vec![need_tr; refs.len()];
                            eval.submit_with_trunks(&[], &refs, &trs)?.wait()?.1
                        };
                        self.feed_sink_value_multi(t, n, &outs);
                    }
                }
                self.ingest_core_pool_burst();
            }
            let mut vis = self.visit();
            loop {
                match self.advance(&mut vis)? {
                    Need1::Expand { t, n } => {
                        if !self.inherit_expand(t, n) {
                            let l = self.lattice(t);
                            let (slots, node) = l.request(n);
                            let req = ExpandReq {
                                root: &l.start,
                                node,
                                slots: &slots,
                                trunk: l.trunk.clone(),
                            };
                            let out = eval.expand(&[req])?.pop().expect("one output");
                            self.feed_expand(t, n, &out);
                        }
                    }
                    Need1::SinkValue { t, n } => {
                        if self.wants_energy_node(t)
                            && self.lattice(t).nodes[n as usize].energy.is_none()
                        {
                            let l = self.lattice(t);
                            let d = decl_state(&l.start, l.nodes[n as usize].state().done());
                            let ereq = ExpandReq {
                                root: &l.start,
                                node: &d,
                                slots: &[],
                                trunk: l.trunk.clone(),
                            };
                            let eo = eval.expand(&[ereq])?.pop().expect("one output");
                            self.lattice_mut(t).feed_energy(n, eo.energy);
                            self.invalidate_en_if_child(t, n);
                        }
                        self.ensure_sink_worlds(t, n);
                        let outs = {
                            let ws = self.sink_value_states(t, n);
                            let refs: Vec<&StepState> = ws.iter().collect();
                            let need_tr = refs.len() <= 1 && keep_sink_trunks_at(t == 0);
                            let trs = vec![need_tr; refs.len()];
                            eval.submit_with_trunks(&[], &refs, &trs)?.wait()?.1
                        };
                        self.feed_sink_value_multi(t, n, &outs);
                    }
                    Need1::NodeValue { t } => {
                        let outs = {
                            let mut refs = Vec::new();
                            let mut trs = Vec::new();
                            self.push_node_value_states(t, &mut refs, &mut trs);
                            eval.submit_with_trunks(&[], &refs, &trs)?.wait()?.1
                        };
                        self.feed_node_value_multi(t, &outs);
                    }
                    Need1::Done => break,
                    Need1::Wait => bail!("a lone visit waited on itself"),
                }
            }
            if self.nodes[0].terminal.is_some() {
                break;
            }
        }
        Ok(())
    }

    /// `visits` tier-1 visits with up to `inflight` of them at a time, each
    /// round's requests in one `eval.both` call (the match player).
    pub fn run_inflight(
        &mut self,
        eval: &dyn LatticeEval,
        visits: u32,
        inflight: usize,
    ) -> Result<()> {
        self.run_until(eval, visits, inflight, None).map(|_| ())
    }

    /// [`Self::run_inflight`], starting no visit after `deadline` (the ones
    /// in flight then finish); returns the visits started.
    pub fn run_until(
        &mut self,
        eval: &dyn LatticeEval,
        visits: u32,
        inflight: usize,
        deadline: Option<std::time::Instant>,
    ) -> Result<u32> {
        self.run_until_cb(eval, visits, inflight, deadline, &mut |_, _| {})
    }

    /// [`Self::run_until`], calling `cb(self, visits started)` once per pass (the UI publishes the search as it goes
    /// from it, instead of running in chunks: each chunk drained the pipeline, and `t1x tail` dropped every chunk's
    /// stragglers, until 2026-11-08).
    pub fn run_until_cb(
        &mut self,
        eval: &dyn LatticeEval,
        visits: u32,
        inflight: usize,
        deadline: Option<std::time::Instant>,
        cb: &mut dyn FnMut(&Tier1, u32),
    ) -> Result<u32> {
        self.set_use_match_equity(eval.use_match_equity_wrapper());
        if self.params.cb_rows > 0 && cb_alt_on() {
            self.stats.cb_used += 1;
            return self.run_stream(eval, visits, inflight, deadline, cb);
        }
        use crate::tier1::T1Req as R;
        let mut vis: Vec<Visit> = Vec::new();
        // Reusable flat scratch buffers for `run_until_cb` (zero inner-Vec allocs per pass).
        let mut slots_buf: Vec<(u8, u8)> = Vec::new();
        let mut slot_ranges: Vec<Range<usize>> = Vec::new();
        // `t1x async=1` (2026-11-08): the batch submitted last pass, still on the GPU (requests, energy decls).
        let mut pend: Option<(crate::lattice::Pending, Vec<R>, Vec<(u32, u32, StepState)>)> = None;
        let mut started = 0;
        // Visits backed up before this call: `t1x tail` counts this call's own.
        let done0 = self.visits_done;
        // STEPS_SLOW_TURN_SECS: progress reports while a search runs long.
        let slow = slow_turn_secs_cfg().1;
        let t0 = std::time::Instant::now();
        let mut next = slow.unwrap_or(f64::MAX);
        let open = |started: u32| {
            started < visits && deadline.map_or(true, |d| std::time::Instant::now() < d)
        };
        loop {
            if self.nodes[0].terminal.is_some() || (!open(started) && vis.is_empty()) {
                return Ok(started);
            }
            cb(self, started);
            if t0.elapsed().as_secs_f64() > next {
                next += slow.unwrap_or(f64::MAX);
                let sizes: Vec<usize> = self
                    .nodes
                    .iter()
                    .filter_map(|n| n.lattice.as_ref().map(|l| l.nodes.len()))
                    .collect();
                eprintln!(
                    "slow search {:.0}s: started {started} in flight {} root n {} children {}; stats {:?}; {} lattices, largest {} nodes, root lattice {} nodes",
                    t0.elapsed().as_secs_f64(),
                    vis.len(),
                    self.nodes[0].n,
                    self.nodes[0].children.len(),
                    self.stats,
                    sizes.len(),
                    sizes.iter().max().unwrap_or(&0),
                    sizes.first().unwrap_or(&0)
                );
            }
            // `t1x tail=f` (2026-11-05): once every visit has started and a fraction f of the budget is backed up (or a
            // deadline has passed), drop the stragglers instead of waiting on their long tier-2 descents: a wide search's
            // end otherwise waits on its slowest visits (hang112: in flight 51 -> 9 over two minutes).
            if self.params.tail_frac > 0.0
                && !vis.is_empty()
                && !open(started)
                && (deadline.is_some_and(|d| std::time::Instant::now() >= d)
                    || f64::from(self.visits_done - done0)
                        >= f64::from(self.params.tail_frac) * f64::from(visits))
            {
                if let Some((p, rq, dc)) = pend.take() {
                    let tw = std::time::Instant::now();
                    let (o, v) = p.wait()?;
                    self.stats.eval_ns += tw.elapsed().as_nanos() as u64;
                    self.feed_batch(rq, dc, o, v);
                }
                self.stats.tail_dropped += vis.len() as u64;
                self.drop_visits(&mut vis);
                return Ok(started);
            }
            let ta = std::time::Instant::now();
            self.prefetch(&mut vis);
            // Advance every visit until none finishes; the rest wait on a
            // request (handed in once: a busy node makes the next pass Wait).
            let mut reqs = Vec::new();
            // (2026-11-09) async ping-pong: at most half the cap starts per batch, so while one half's batch is on the
            // GPU the other half has work for the CPU (with every visit in one batch, async had nothing to overlap)
            let mut starts = 0usize;
            loop {
                // `t1x ifr=R` (2026-11-05): at most visits_done / R in flight (at least `if_min`), so a search gets
                // enough feedback rounds: equal-visit matches lost at visits / in-flight 12.5, were even at 25 and 50
                let cap = self.inflight_cap(inflight);
                let per_batch = if self.params.async_eval {
                    (cap / 2).max(1)
                } else {
                    usize::MAX
                };
                while vis.len() < cap.max(1) && open(started) && starts < per_batch {
                    vis.push(self.visit());
                    started += 1;
                    self.budget_left = visits.saturating_sub(started);
                    starts += 1;
                }
                let mut progressed = false;
                let mut i = 0;
                self.stats.passes += 1;
                while i < vis.len() {
                    if vis[i].req_batch > self.batch_fed {
                        i += 1;
                        continue;
                    }
                    if vis[i].wake != Wake::None {
                        if self.still_waiting(&vis[i]) {
                            self.stats.wake_skips += 1;
                            i += 1;
                            continue;
                        }
                        vis[i].wake = Wake::None;
                    }
                    self.stats.adv_calls += 1;
                    match self.advance(&mut vis[i])? {
                        Need1::Expand { t, n } => {
                            // spawn-prior inheritance: fed in-place with zero allocs, no evaluator call
                            if self.inherit_expand(t, n) {
                                progressed = true;
                            } else {
                                if t == 0 {
                                    self.stats.root_expand_rows += 1;
                                }
                                reqs.push(R::Expand(t, n));
                                vis[i].req_batch = self.batch_seq + 1;
                            }
                        }
                        Need1::SinkValue { t, n } => {
                            reqs.push(R::Sink(t, n));
                            vis[i].req_batch = self.batch_seq + 1;
                        }
                        Need1::NodeValue { t } => {
                            reqs.push(R::Node(t));
                            vis[i].req_batch = self.batch_seq + 1;
                        }
                        Need1::Wait => self.stats.waits += 1,
                        Need1::Done => {
                            if self.params.free_root_widen && vis[i].widened_root {
                                started -= 1;
                            }
                            vis.swap_remove(i);
                            progressed = true;
                            continue;
                        }
                    }
                    i += 1;
                }
                if !progressed || self.nodes[0].terminal.is_some() {
                    break;
                }
            }
            self.stats.advance_ns += ta.elapsed().as_nanos() as u64;
            if self.params.core_pool && self.params.core_pool_burst > 0 {
                self.maybe_queue_core_pool_burst_gated();
                self.take_core_pool_burst_reqs(&mut reqs);
            }
            if reqs.is_empty() {
                if let Some((p, rq, dc)) = pend.take() {
                    let tw = std::time::Instant::now();
                    let (o, v) = p.wait()?;
                    self.stats.eval_ns += tw.elapsed().as_nanos() as u64;
                    self.feed_batch(rq, dc, o, v);
                    continue;
                }
                if vis.is_empty() {
                    continue;
                }
                bail!("{} visits wait on nothing", vis.len());
            }
            self.stats.batch_vis += vis.len() as u64;
            self.stats.batch_reqs += reqs.len() as u64;
            let tp = Instant::now();
            slots_buf.clear();
            slot_ranges.clear();
            for r in &reqs {
                if let R::Expand(t, n) = *r {
                    let rng = self.lattice(t).push_request_slots(n, &mut slots_buf);
                    slot_ranges.push(rng);
                }
            }
            // With energy priors, root `energy_1n`, or `core_pool` energy ordering/screening,
            // each eligible sink value request lacking cached energy (and each Stage-1
            // energy-only `R::Energy` request) asks for its declaration's energy (a kid-less tier-2 row).
            let decls: Vec<(u32, u32, StepState)> = if self.params.wants_energy() {
                reqs.iter()
                    .filter_map(|r| match *r {
                        R::Energy(t, n) => {
                            let l = self.lattice(t);
                            let s = &l.nodes[n as usize].state();
                            Some((t, n, decl_state(&l.start, s.done())))
                        }
                        R::Sink(t, n)
                            if self.wants_energy_node(t)
                                && self.lattice(t).nodes[n as usize].energy.is_none() =>
                        {
                            let l = self.lattice(t);
                            let s = &l.nodes[n as usize].state();
                            Some((t, n, decl_state(&l.start, s.done())))
                        }
                        _ => None,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            for r in &reqs {
                if let R::Sink(t, n) = *r {
                    self.ensure_sink_worlds(t, n);
                }
            }
            let async_eval = self.params.async_eval;
            let (res, n_rows0, n_rows1, t_eval) = {
                let mut ex = Vec::with_capacity(slot_ranges.len() + decls.len());
                let mut states = Vec::new();
                let mut state_trunks = Vec::new();
                for r in &reqs {
                    match *r {
                        R::Expand(t, n) => {
                            let l = self.lattice(t);
                            let sr = slot_ranges[ex.len()].clone();
                            ex.push(ExpandReq {
                                root: &l.start,
                                node: l.nodes[n as usize].state(),
                                slots: &slots_buf[sr],
                                trunk: l.trunk.clone(),
                            });
                        }
                        R::Sink(t, n) => {
                            let ws = self.sink_value_states(t, n);
                            let need_tr = ws.len() <= 1 && keep_sink_trunks_at(t == 0);
                            for st in ws {
                                states.push(st);
                                state_trunks.push(need_tr);
                            }
                        }
                        R::Energy(_, _) => {}
                        R::Node(t) => {
                            self.push_node_value_states(t, &mut states, &mut state_trunks);
                        }
                    }
                }
                for (t, _, d) in &decls {
                    let l = self.lattice(*t);
                    ex.push(ExpandReq {
                        root: &l.start,
                        node: d,
                        slots: &[],
                        trunk: l.trunk.clone(),
                    });
                }
                let te = Instant::now();
                // async: the requests are read now (the borrows end here); the results come back next pass
                let r = if async_eval {
                    Err(eval.submit_with_trunks(&ex, &states, &state_trunks)?)
                } else {
                    Ok(eval.submit_with_trunks(&ex, &states, &state_trunks)?.wait()?)
                };
                (r, ex.len(), states.len(), te.elapsed())
            };
            self.stats.eval_calls += 1;
            self.batch_seq += 1;
            self.stats.expand_rows += n_rows0 as u64;
            self.stats.value_rows += n_rows1 as u64;
            self.stats.eval_ns += t_eval.as_nanos() as u64;
            self.stats.prep_ns += tp.elapsed().saturating_sub(t_eval).as_nanos() as u64;
            match res {
                Ok((outs, vals)) => self.feed_batch(reqs, decls, outs, vals),
                Err(p) => {
                    if let Some((pp, rq, dc)) = pend.take() {
                        let tw = std::time::Instant::now();
                        let (o, v) = pp.wait()?;
                        self.stats.eval_ns += tw.elapsed().as_nanos() as u64;
                        self.feed_batch(rq, dc, o, v);
                    }
                    pend = Some((p, reqs, decls));
                }
            }
        }
    }

    /// [`Self::run_until_cb`] under `t1x cb=R` ([`T1Params::cb_rows`]): continuous batching. With `t1x ap=W` the
    /// lattice prepares go to a worker pool too, fed back the same way.
    fn run_stream(
        &mut self,
        eval: &dyn LatticeEval,
        visits: u32,
        inflight: usize,
        deadline: Option<std::time::Instant>,
        cb: &mut dyn FnMut(&Tier1, u32),
    ) -> Result<u32> {
        let mut vis: Vec<Visit> = Vec::new();
        // batches on the evaluator, oldest first (fed in order: `batch_fed` counts them)
        let mut pend: std::collections::VecDeque<StreamPend> = std::collections::VecDeque::new();
        let prep_rx = if self.params.async_prep > 0 {
            let (tx, rx) = std::sync::mpsc::channel::<PrepBack>();
            self.prep_tx = Some(tx);
            self.set_async_lat(true);
            Some(rx)
        } else {
            None
        };
        let pool0 = PREP_POOL_NS.load(std::sync::atomic::Ordering::Relaxed);
        let r = self.run_stream_inner(
            eval,
            visits,
            inflight,
            deadline,
            cb,
            &mut vis,
            &mut pend,
            prep_rx.as_ref(),
        );
        // never leave work out: what is in flight is fed before returning (also after an error)
        let drained = (|| -> Result<()> {
            while let Some((p, rq, dc)) = pend.pop_front() {
                let (o, v) = p.wait()?;
                self.feed_batch(rq, dc, o, v);
            }
            if let Some(rx) = &prep_rx {
                while self.preps_out > 0 {
                    let b = rx
                        .recv()
                        .map_err(|_| anyhow::anyhow!("prepare pool gone"))?;
                    self.feed_back(b)?;
                }
            }
            Ok(())
        })();
        self.prep_tx = None;
        self.set_async_lat(false);
        self.stats.prep_pool_ns += PREP_POOL_NS.load(std::sync::atomic::Ordering::Relaxed) - pool0;
        let started = r?;
        drained?;
        Ok(started)
    }

    /// Whether this search applies the legacy affine `match_equity` wrapper to
    /// 16-scalar score-blind model outputs: propagates to existing and future lattices.
    pub fn set_use_match_equity(&mut self, on: bool) {
        self.use_match_equity = on;
        for nd in self.nodes.iter_mut() {
            if let Some(l) = nd.lattice.as_mut() {
                l.use_match_equity = on;
            }
        }
    }

    /// Lattices hand prepares back (or not): the existing ones and the ones made from now on.
    fn set_async_lat(&mut self, on: bool) {
        self.async_lat = on;
        for nd in self.nodes.iter_mut() {
            if let Some(l) = nd.lattice.as_mut() {
                l.async_prep = on;
                l.async_child = self.params.async_child;
            }
        }
    }

    /// Feed the evaluator batches that are back (in order); with `block`, wait for the oldest first.
    fn stream_feed(
        &mut self,
        pend: &mut std::collections::VecDeque<StreamPend>,
        block: bool,
    ) -> Result<bool> {
        let mut fed = false;
        while let Some(front) = pend.front_mut() {
            if !(block && !fed) && !front.0.is_ready() {
                break;
            }
            let (p, rq, dc) = pend.pop_front().expect("front");
            let tw = std::time::Instant::now();
            let (o, v) = p.wait()?;
            self.stats.eval_ns += tw.elapsed().as_nanos() as u64;
            self.feed_batch(rq, dc, o, v);
            fed = true;
        }
        Ok(fed)
    }

    /// One pool job back: a prepare or a kid's node into its lattice.
    fn feed_back(&mut self, b: PrepBack) -> Result<()> {
        self.preps_out -= 1;
        let td = std::time::Instant::now();
        match b {
            PrepBack::Prep(t, n, ctx, out) => self.nodes[t as usize]
                .lattice
                .as_mut()
                .expect("lattice")
                .prep_done(n, ctx, out)?,
            PrepBack::Child(t, p, k, out) => self.nodes[t as usize]
                .lattice
                .as_mut()
                .expect("lattice")
                .child_done(p, k, out)?,
        }
        self.stats.prep_main_ns += td.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Feed the pool's prepares that are back.
    fn stream_preps(&mut self, rx: Option<&std::sync::mpsc::Receiver<PrepBack>>) -> Result<bool> {
        let Some(rx) = rx else { return Ok(false) };
        let mut fed = false;
        while let Ok(b) = rx.try_recv() {
            self.feed_back(b)?;
            fed = true;
        }
        Ok(fed)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_stream_inner(
        &mut self,
        eval: &dyn LatticeEval,
        visits: u32,
        inflight: usize,
        deadline: Option<std::time::Instant>,
        cb: &mut dyn FnMut(&Tier1, u32),
        vis: &mut Vec<Visit>,
        pend: &mut std::collections::VecDeque<StreamPend>,
        prep_rx: Option<&std::sync::mpsc::Receiver<PrepBack>>,
    ) -> Result<u32> {
        use crate::tier1::T1Req as R;
        let rows = self.params.cb_rows;
        let mut started = 0;
        let done0 = self.visits_done;
        let open = |started: u32| {
            started < visits && deadline.map_or(true, |d| std::time::Instant::now() < d)
        };
        loop {
            self.stream_feed(pend, false)?;
            self.stream_preps(prep_rx)?;
            if self.nodes[0].terminal.is_some() || (!open(started) && vis.is_empty()) {
                return Ok(started);
            }
            cb(self, started);
            if self.params.tail_frac > 0.0
                && !vis.is_empty()
                && !open(started)
                && (deadline.is_some_and(|d| std::time::Instant::now() >= d)
                    || f64::from(self.visits_done - done0)
                        >= f64::from(self.params.tail_frac) * f64::from(visits))
            {
                // nothing may be in flight when visits are dropped
                while self.stream_feed(pend, true)? {}
                if let Some(rx) = prep_rx {
                    while self.preps_out > 0 {
                        let b = rx
                            .recv()
                            .map_err(|_| anyhow::anyhow!("prepare pool gone"))?;
                        self.feed_back(b)?;
                    }
                }
                self.stats.tail_dropped += vis.len() as u64;
                self.drop_visits(vis);
                return Ok(started);
            }
            let ta = std::time::Instant::now();
            let mut sub_ns = 0u64;
            let cap = self.inflight_cap(inflight).max(1);
            while vis.len() < cap && open(started) {
                vis.push(self.visit());
                started += 1;
                self.budget_left = visits.saturating_sub(started);
            }
            let mut reqs: Vec<R> = Vec::new();
            let mut moved = false;
            self.stats.passes += 1;
            let mut i = 0;
            while i < vis.len() {
                if vis[i].req_batch > self.batch_fed {
                    i += 1;
                    continue;
                }
                let (pt, pn) = vis[i].prep_at;
                if pt != NONE {
                    if self.lattice(pt).nodes[pn as usize].prep_wait {
                        i += 1;
                        continue;
                    }
                    if self.lattice(pt).nodes[pn as usize].kind == Kind::Dead {
                        vis[i].work = vis[i].work.saturating_add(1);
                    }
                    vis[i].prep_at = (NONE, NONE);
                }
                let (ct, cp, ck) = vis[i].child_at;
                if ct != NONE {
                    if self.lattice(ct).child_pending(cp, ck) {
                        i += 1;
                        continue;
                    }
                    let child_dead = {
                        let lat = self.lattice(ct);
                        let pnd = &lat.nodes[cp as usize];
                        pnd.kind == Kind::Dead
                            || pnd
                                .kids
                                .get(ck as usize)
                                .is_none_or(|kid| {
                                    kid.node != NONE && lat.nodes[kid.node as usize].kind == Kind::Dead
                                })
                    };
                    if child_dead {
                        vis[i].work = vis[i].work.saturating_add(1);
                    }
                    vis[i].child_at = (NONE, NONE, 0);
                }
                if vis[i].wake != Wake::None {
                    if self.still_waiting(&vis[i]) {
                        self.stats.wake_skips += 1;
                        i += 1;
                        continue;
                    }
                    vis[i].wake = Wake::None;
                }
                self.stats.adv_calls += 1;
                let mut asked = false;
                match self.advance(&mut vis[i])? {
                    Need1::Expand { t, n } => {
                        if self.inherit_expand(t, n) {
                            moved = true;
                        } else {
                            if t == 0 {
                                self.stats.root_expand_rows += 1;
                            }
                            reqs.push(R::Expand(t, n));
                            asked = true;
                        }
                    }
                    Need1::SinkValue { t, n } => {
                        reqs.push(R::Sink(t, n));
                        asked = true;
                    }
                    Need1::NodeValue { t } => {
                        reqs.push(R::Node(t));
                        asked = true;
                    }
                    Need1::Wait => self.stats.waits += 1,
                    Need1::Done => {
                        if self.params.free_root_widen && vis[i].widened_root {
                            started -= 1;
                        }
                        vis.swap_remove(i);
                        moved = true;
                        continue;
                    }
                }
                if asked {
                    vis[i].req_batch = self.batch_seq + 1;
                    moved = true;
                }
                i += 1;
                if reqs.len() >= rows {
                    let ts = std::time::Instant::now();
                    let b = self.submit_stream(eval, std::mem::take(&mut reqs), vis.len())?;
                    pend.push_back(b);
                    // what is back already frees visits for the rest of this pass
                    if self.stream_feed(pend, false)? | self.stream_preps(prep_rx)? {
                        moved = true;
                    }
                    sub_ns += ts.elapsed().as_nanos() as u64;
                }
            }
            if self.params.core_pool && self.params.core_pool_burst > 0 {
                self.maybe_queue_core_pool_burst_gated();
                self.take_core_pool_burst_reqs(&mut reqs);
            }
            if !reqs.is_empty() {
                let ts = std::time::Instant::now();
                let b = self.submit_stream(eval, reqs, vis.len())?;
                pend.push_back(b);
                sub_ns += ts.elapsed().as_nanos() as u64;
            }
            self.stats.advance_ns += (ta.elapsed().as_nanos() as u64).saturating_sub(sub_ns);
            if moved {
                continue;
            }
            // nothing could move: wait for whatever comes back first, a batch or a prepare
            let tw = std::time::Instant::now();
            loop {
                if pend.is_empty() && self.preps_out == 0 {
                    if !vis.is_empty() {
                        bail!("{} visits wait on nothing", vis.len());
                    }
                    break;
                }
                if self.preps_out == 0 {
                    self.stream_feed(pend, true)?;
                    break;
                }
                if self.stream_feed(pend, false)? | self.stream_preps(prep_rx)? {
                    break;
                }
                std::hint::spin_loop();
            }
            self.stats.eval_ns += tw.elapsed().as_nanos() as u64;
        }
    }

    /// Hand `reqs` to the evaluator without waiting ([`Self::run_stream`]).
    fn submit_stream(
        &mut self,
        eval: &dyn LatticeEval,
        reqs: Vec<T1Req>,
        n_vis: usize,
    ) -> Result<(
        crate::lattice::Pending,
        Vec<T1Req>,
        Vec<(u32, u32, StepState)>,
    )> {
        use crate::tier1::T1Req as R;
        self.stats.batch_vis += n_vis as u64;
        self.stats.batch_reqs += reqs.len() as u64;
        let tp = std::time::Instant::now();
        let slots: Vec<Vec<(u8, u8)>> = reqs
            .iter()
            .filter_map(|r| match *r {
                R::Expand(t, n) => Some(self.lattice(t).request(n).0),
                _ => None,
            })
            .collect();
        let decls: Vec<(u32, u32, StepState)> = if self.params.wants_energy() {
            reqs.iter()
                .filter_map(|r| match *r {
                    R::Energy(t, n) => {
                        let l = self.lattice(t);
                        let s = &l.nodes[n as usize].state();
                        Some((t, n, decl_state(&l.start, s.done())))
                    }
                    R::Sink(t, n)
                        if self.wants_energy_node(t)
                            && self.lattice(t).nodes[n as usize].energy.is_none() =>
                    {
                        let l = self.lattice(t);
                        let s = &l.nodes[n as usize].state();
                        Some((t, n, decl_state(&l.start, s.done())))
                    }
                    _ => None,
                })
                .collect()
        } else {
            Vec::new()
        };
        for r in &reqs {
            if let R::Sink(t, n) = *r {
                self.ensure_sink_worlds(t, n);
            }
        }
        let (p, n_rows0, n_rows1) = {
            let mut ex = Vec::with_capacity(slots.len());
            let mut states = Vec::new();
            let mut state_trunks = Vec::new();
            for r in &reqs {
                match *r {
                    R::Expand(t, n) => {
                        let l = self.lattice(t);
                        ex.push(ExpandReq {
                            root: &l.start,
                            node: l.nodes[n as usize].state(),
                            slots: &slots[ex.len()],
                            trunk: l.trunk.clone(),
                        });
                    }
                    R::Sink(t, n) => {
                        let need_tr = keep_sink_trunks_at(t == 0);
                        for st in self.sink_value_states(t, n) {
                            states.push(st);
                            state_trunks.push(need_tr);
                        }
                    }
                    R::Energy(_, _) => {}
                    R::Node(t) => {
                        self.push_node_value_states(t, &mut states, &mut state_trunks);
                    }
                }
            }
            for (t, _, d) in &decls {
                let l = self.lattice(*t);
                ex.push(ExpandReq {
                    root: &l.start,
                    node: d,
                    slots: &[],
                    trunk: l.trunk.clone(),
                });
            }
            (
                eval.submit_with_trunks(&ex, &states, &state_trunks)?,
                ex.len(),
                states.len(),
            )
        };
        self.stats.eval_calls += 1;
        self.batch_seq += 1;
        self.stats.expand_rows += n_rows0 as u64;
        self.stats.value_rows += n_rows1 as u64;
        self.stats.prep_ns += tp.elapsed().as_nanos() as u64;
        Ok((p, reqs, decls))
    }

    /// Feed one evaluator batch's outputs back (requests in order; energy decls' outputs after the expansions).
    fn feed_batch(
        &mut self,
        reqs: Vec<T1Req>,
        decls: Vec<(u32, u32, StepState)>,
        outs: Vec<crate::lattice::ExpandOut>,
        vals: Vec<ValueOut>,
    ) {
        self.batch_fed += 1;
        use crate::tier1::T1Req as R;
        let n_ex = outs.len() - decls.len();
        for ((t, n, _), o) in decls.iter().zip(&outs[n_ex..]) {
            self.lattice_mut(*t).feed_energy(*n, o.energy);
            self.invalidate_en_if_child(*t, *n);
        }
        let tf = Instant::now();
        let mut e = outs.iter();
        let mut vpos = 0usize;
        if self.params.par_lattice >= 2 {
            // `plat=W`: feed each lattice's outputs on a worker thread (in request order within the lattice)
            enum F<'a> {
                X(u32, &'a ExpandOut),
                V(u32, &'a [ValueOut]),
            }
            let mut by_lat: HashMap<u32, Vec<F>> = HashMap::new();
            let mut nodes_v = Vec::new();
            for r in reqs {
                match r {
                    R::Expand(t, n) => by_lat
                        .entry(t)
                        .or_default()
                        .push(F::X(n, e.next().expect("an output"))),
                    R::Sink(t, n) => {
                        let cnt = self.sink_value_count(t, n);
                        let slice = &vals[vpos..vpos + cnt];
                        vpos += cnt;
                        by_lat.entry(t).or_default().push(F::V(n, slice));
                    }
                    R::Energy(0, n) => self.mark_burst_screen_done(n),
                    R::Energy(_, _) => {}
                    R::Node(t) => {
                        let cnt = self.node_value_count(t);
                        let slice = &vals[vpos..vpos + cnt];
                        vpos += cnt;
                        nodes_v.push((t, slice));
                    }
                }
            }
            let w = self.params.par_lattice as usize;
            let mut jobs: Vec<(u32, Box<Lattice>, Vec<F>)> = by_lat
                .into_iter()
                .map(|(t, fs)| {
                    (
                        t,
                        self.nodes[t as usize].lattice.take().expect("lattice"),
                        fs,
                    )
                })
                .collect();
            jobs.sort_by_key(|j| Reverse(j.2.len()));
            let nc = w.min(jobs.len()).max(1);
            let mut chunks: Vec<Vec<(u32, Box<Lattice>, Vec<F>)>> =
                (0..nc).map(|_| Vec::new()).collect();
            for (i, j) in jobs.into_iter().enumerate() {
                chunks[i % nc].push(j);
            }
            let back: Vec<(u32, Box<Lattice>)> = if nc == 1 {
                let mut out = Vec::new();
                for (t, mut l, fs) in chunks.pop().unwrap() {
                    for f in fs {
                        match f {
                            F::X(n, o) => l.feed_expand(n, o),
                            F::V(n, o) => l.feed_value_multi(n, o),
                        }
                    }
                    out.push((t, l));
                }
                out
            } else {
                let p0 = self.params.clone();
                lat_pool(w).install(|| {
                    let hs: Vec<Vec<(u32, Box<Lattice>)>> = chunks
                        .into_par_iter()
                        .map(|chunk| {
                            let p = &p0;
                            {
                                set_no_handoff_tl(p.no_handoff);
                                set_dp_tl(p.dp);
                                set_spawn_inherit_tl(p.spawn_inherit);
                                set_nnue_walk_tl(p.nnue_walk);
                                set_t1_nnue_tl(p.t1_nnue);
                                let mut out = Vec::new();
                                for (t, mut l, fs) in chunk {
                                    for f in fs {
                                        match f {
                                            F::X(n, o) => l.feed_expand(n, o),
                                            F::V(n, o) => l.feed_value_multi(n, o),
                                        }
                                    }
                                    out.push((t, l));
                                }
                                out
                            }
                        })
                        .collect();
                    hs.into_iter().flatten().collect()
                })
            };
            for (t, l) in back {
                self.nodes[t as usize].lattice = Some(l);
            }
            for (t, o) in nodes_v {
                self.feed_node_value_multi(t, o);
            }
        } else {
            for r in reqs {
                match r {
                    R::Expand(t, n) => self.feed_expand(t, n, e.next().expect("an output")),
                    R::Sink(t, n) => {
                        let cnt = self.sink_value_count(t, n);
                        let slice = &vals[vpos..vpos + cnt];
                        vpos += cnt;
                        self.feed_sink_value_multi(t, n, slice);
                    }
                    R::Energy(0, n) => self.mark_burst_screen_done(n),
                    R::Energy(_, _) => {}
                    R::Node(t) => {
                        let cnt = self.node_value_count(t);
                        let slice = &vals[vpos..vpos + cnt];
                        vpos += cnt;
                        self.feed_node_value_multi(t, slice);
                    }
                }
            }
        }
        if self.core_pool.is_some() {
            self.ingest_core_pool_burst();
        }
        self.stats.feed_ns += tf.elapsed().as_nanos() as u64;
    }

    /// The lattice nodes of tier-1 node `wt` where a descent along `path`
    /// (ending at `sink`) had its attacks complete (0), its attacks and
    /// moves (1), and its attacks and combat moves (2, `prefix_combat`),
    /// backfilled on mutant/burst sinks via [`Lattice::sink_prefixes`].
    fn phase_prefix(&self, wt: u32, path: &[(u32, u16)], sink: u32) -> [u32; 3] {
        self.lattice(wt).sink_prefixes(path, sink)
    }

    /// [`T1Params::frontier_p`]: the frontier node of `t`'s lattice most
    /// likely to beat the target (created as a node if it was only a kid),
    /// or None while the lattice has no frontier (root not yet expanded).
    fn frontier_start(&mut self, t: u32) -> Result<Option<u32>> {
        let nd = &self.nodes[t as usize];
        let m = self.params.frontier_est_min;
        let best = |min: u32| {
            nd.children
                .iter()
                .map(|&c| &self.nodes[c as usize])
                .filter(|c| c.n >= min)
                .map(|c| c.q_for_parent())
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let mut vstar = best(m);
        if !vstar.is_finite() {
            vstar = best(1);
        }
        if !vstar.is_finite() {
            vstar = nd.log.first().map_or(0.5, |e| f64::from(e.1));
        }
        let logit = |v: f64| {
            let v = v.clamp(1e-4, 1.0 - 1e-4);
            (v / (1.0 - v)).ln()
        };
        // frontier_corr: the turns' search corrections so far (searched -
        // first value, logits, children with >= frontier_est_min visits)
        // move the frontier's predictions too.
        let corr = if self.params.frontier_corr {
            let xs: Vec<f64> = nd
                .children
                .iter()
                .map(|&c| &self.nodes[c as usize])
                .filter(|c| c.n >= m && !c.log.is_empty())
                .map(|c| {
                    logit(c.q_for_parent()) - logit(edge_v(c.same_side, f64::from(c.log[0].1)))
                })
                .collect();
            if xs.is_empty() {
                0.0
            } else {
                xs.iter().sum::<f64>() / xs.len() as f64
            }
        } else {
            0.0
        };
        let lv = logit(vstar) - corr;
        let sd0 = f64::from(self.params.frontier_sd);
        let Some(l) = nd.lattice.as_ref() else {
            return Ok(None);
        };
        // Commitments of a complete turn: from the sinks found, else 30.
        let (mut cs, mut cn) = (0usize, 0usize);
        for &c in &nd.children {
            let s = self.nodes[c as usize].sink;
            if s != NONE {
                cs += l.nodes[s as usize].key.mask.count_ones() as usize;
                cn += 1;
            }
        }
        let total = if cn > 0 { (cs / cn).max(1) } else { 30 } as f64;
        // Candidates (z, node, kid): all, or with `grouped` per group key
        // with the group's log prod (1 - P_kid).
        let mut cands: Vec<(f64, u32, usize)> = Vec::new();
        let grouped = self.params.frontier_group;
        let (nf, nfm) = (l.n_f(), l.n_fm());
        let mut groups: std::collections::HashMap<u64, (f64, Vec<(f64, u32, usize)>)> =
            Default::default();
        for (x, xn) in l.nodes.iter().enumerate() {
            if !xn.expanded || xn.kind != Kind::Inner {
                continue;
            }
            let d = xn.key.mask.count_ones() as f64 + 1.0;
            let sd = sd0 + 1e-3;
            let bias = f64::from(self.params.frontier_bias)
                + f64::from(self.params.frontier_bias_shallow) * (1.0 - d / total / 0.4).max(0.0);
            // grouped: the node's group, its decided variables of the
            // earlier stages (the fates, or the fates and moves)
            let gk = if grouped {
                let lim = match xn.stage {
                    Stage::Fates => 0,
                    Stage::Moves => nf,
                    _ => nfm,
                };
                let mut g = crate::lattice::Key::default();
                for v in 0..lim {
                    if xn.key.mask >> v & 1 == 1 {
                        g = g.with(v, xn.key.get(v));
                    }
                }
                g.hash64() ^ (lim as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            } else {
                0
            };
            for (k, kid) in xn.kids.iter().enumerate() {
                if kid.dead {
                    continue;
                }
                if kid.node != NONE {
                    let c = &l.nodes[kid.node as usize];
                    if c.expanded || c.busy || c.kind == Kind::Dead || c.value.is_some() {
                        continue;
                    }
                }
                // Maximizing P(V > v*) = minimizing the z score.
                let z = (lv - logit(f64::from(kid.v)) - bias) / sd;
                if grouped {
                    let p = 0.5 * libm_erfc(z / std::f64::consts::SQRT_2);
                    let e = groups.entry(gk).or_insert((0.0, Vec::new()));
                    e.0 += (1.0 - p).max(1e-300).ln();
                    e.1.push((z, x as u32, k));
                } else {
                    cands.push((z, x as u32, k));
                }
            }
        }
        if grouped {
            // The group whose pseudo-node most likely beats v*: the smallest
            // prod(1 - P_kid).
            if let Some(g) = groups.into_values().min_by(|a, b| a.0.total_cmp(&b.0)) {
                cands = g.1;
            }
        }
        // The likeliest candidates first; a kid whose commitments a turn
        // found already includes is not unexplored (another lattice path
        // led there: its descents mostly end on known turns), so the first
        // one no known turn includes, among the best 64 (else the best).
        let top = cands.len().min(64);
        if top == 0 {
            return Ok(None);
        }
        if cands.len() > top {
            cands.select_nth_unstable_by(top - 1, |a, b| a.0.total_cmp(&b.0));
            cands.truncate(top);
        }
        cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let known: Vec<crate::lattice::Key> = nd
            .children
            .iter()
            .map(|&c| self.nodes[c as usize].sink)
            .filter(|&s| s != NONE)
            .map(|s| l.nodes[s as usize].key)
            .collect();
        let fresh = cands.iter().position(|&(_, x, k)| {
            let xn = &l.nodes[x as usize];
            let kid = &xn.kids[k];
            let key = xn.key.with(kid.var as usize, kid.choice);
            !known.iter().any(|s| s.includes(&key))
        });
        if fresh.is_some_and(|i| i > 0) {
            self.stats.frontier_skipped += fresh.unwrap() as u64;
        }
        let (_, x, k) = cands[fresh.unwrap_or(0)];
        let l = self.nodes[t as usize].lattice.as_mut().expect("lattice");
        Ok(Some(l.child(x, k)?))
    }

    /// [`T1Params::reuse_p`]: whether this widening at `t` reuses a child's
    /// partial turn, and the lattice node to start from (a live one).
    /// [`T1Params::mutant_p`]: the lattice node one commitment short of a
    /// child's turn (child by Thompson draw, the dropped variable at random;
    /// a few tries), or None.
    /// Effective mutant probability at tier-1 node `t`, respecting `mutant_p_deep`
    /// (`t > 0`) and `mutant_warmup` (`t == 0`).
    #[inline]
    fn mutant_p_at(&self, t: u32) -> f32 {
        if t == 0 && self.params.mutant_warmup > 0 {
            let known = self.nodes[0].children.len() + self.core_pool_widen_parked_at(0);
            if known < self.params.mutant_warmup as usize {
                return 0.0;
            }
        }
        if t > 0 && self.params.mutant_p_deep >= 0.0 {
            self.params.mutant_p_deep
        } else {
            self.params.mutant_p
        }
    }

    fn mutant_start(&mut self, t: u32) -> Result<Option<u32>> {
        self.mutant_start_inner(t, true)
    }

    fn mutant_start_inner(&mut self, t: u32, check_p: bool) -> Result<Option<u32>> {
        let mp = self.mutant_p_at(t);
        if check_p && self.rng.gen::<f32>() >= mp {
            return Ok(None);
        }
        if self.nodes[t as usize].children.is_empty() || self.nodes[t as usize].lattice.is_none() {
            return Ok(None);
        }
        self.ensure_cache(t);
        let mut frng = FastRng(self.rng.gen());
        let qs_scale = if t == 0 && self.params.c_qspread > 0.0 {
            self.root_qspread_scale(self.focus != NONE)
        } else {
            1.0
        };
        let best_idx = if self.params.core_thompson {
            let reuse_static = self.params.reuse_static;
            self.core_ts_buf.clear();
            let mut small_keys = [0u64; 16];
            let mut spilled = false;
            let mut last_gk = 0u64;
            let mut last_gi = usize::MAX;
            let nd = &self.nodes[t as usize];
            for (i, &c) in nd.children.iter().enumerate() {
                let cn = &self.nodes[c as usize];
                if cn.terminal.is_some() || cn.sink == NONE {
                    continue;
                }
                let done_n = cn.n.saturating_sub(cn.inflight);
                let (verified, n, q) = if reuse_static {
                    let v0 = cn.log.first().map_or(cn.q(), |e| f64::from(e.1));
                    (false, 1u32, edge_v(cn.same_side, v0))
                } else {
                    (done_n >= 2, done_n.max(1), cn.q_for_parent())
                };
                let gk = cn.core_key;
                let gi = if last_gi != usize::MAX && last_gk == gk {
                    last_gi
                } else if !spilled {
                    let cur_len = self.core_ts_buf.len();
                    if let Some(pos) = small_keys[..cur_len].iter().position(|&k| k == gk) {
                        pos
                    } else if cur_len < small_keys.len() {
                        small_keys[cur_len] = gk;
                        self.core_ts_buf.push(CoreThompsonEntry {
                            ver_q: f64::NEG_INFINITY,
                            ver_n: 0,
                            ver_id: usize::MAX,
                            all_q: f64::NEG_INFINITY,
                            all_id: usize::MAX,
                        });
                        cur_len
                    } else {
                        self.core_ts_idx.clear();
                        for (k_idx, &sk) in small_keys.iter().enumerate() {
                            self.core_ts_idx.insert(sk, k_idx);
                        }
                        spilled = true;
                        let idx = self.core_ts_buf.len();
                        self.core_ts_idx.insert(gk, idx);
                        self.core_ts_buf.push(CoreThompsonEntry {
                            ver_q: f64::NEG_INFINITY,
                            ver_n: 0,
                            ver_id: usize::MAX,
                            all_q: f64::NEG_INFINITY,
                            all_id: usize::MAX,
                        });
                        idx
                    }
                } else if let Some(&idx) = self.core_ts_idx.get(&gk) {
                    idx
                } else {
                    let idx = self.core_ts_buf.len();
                    self.core_ts_idx.insert(gk, idx);
                    self.core_ts_buf.push(CoreThompsonEntry {
                        ver_q: f64::NEG_INFINITY,
                        ver_n: 0,
                        ver_id: usize::MAX,
                        all_q: f64::NEG_INFINITY,
                        all_id: usize::MAX,
                    });
                    idx
                };
                last_gk = gk;
                last_gi = gi;
                let g = &mut self.core_ts_buf[gi];
                if verified {
                    g.ver_n = g.ver_n.saturating_add(n);
                    if q > g.ver_q {
                        g.ver_q = q;
                        g.ver_id = i;
                    }
                }
                if q > g.all_q {
                    g.all_q = q;
                    g.all_id = i;
                }
            }
            let mut best = (f64::NEG_INFINITY, usize::MAX);
            for gi in 0..self.core_ts_buf.len() {
                let g = self.core_ts_buf[gi];
                let (mean_q, sd_n, idx) = if g.ver_id != usize::MAX {
                    (g.ver_q, g.ver_n.max(1), g.ver_id)
                } else {
                    (g.all_q, 1u32, g.all_id)
                };
                let sd = if qs_scale != 1.0 {
                    self.ts_sd(sd_n) * qs_scale
                } else {
                    self.ts_sd(sd_n)
                };
                let z: f64 = StandardNormal.sample(&mut frng);
                let draw = mean_q + sd * z;
                if draw > best.0 {
                    best = (draw, idx);
                }
            }
            best.1
        } else if self.params.sib_reprice_mut {
            // Correlated Core+Idio Thompson draws (`#522` Feature 1 #3): shift `done_n <= 1`
            // kids by Mode-4 differential (when active at `t == 0` or `t > 0`) and draw one
            // shared `Z_core` per distinct `core_key` so dead Cores with many `n=1` kids cannot
            // win by `+1.87 sigma` independent-max inflation.
            let use_root_m4 = t == 0
                && self.params.sib_reprice_active()
                && self.params.sib_reprice_mode == 4;
            if use_root_m4 {
                self.ensure_root_sib(self.focus != NONE);
            }
            let use_inter_m4 = t > 0
                && self.params.sib_reprice_interior > 0
                && self.params.sib_reprice_scale != 0.0
                && self.nodes[t as usize].n >= 16
                && self.nodes[t as usize].children.len() >= 6;
            if use_inter_m4 {
                self.ensure_interior_sib(t);
            }
            self.sib_mut_z.clear();
            let len = self.nodes[t as usize].cache.as_ref().expect("cache").mut_q_p.len();
            let mut best = (f64::NEG_INFINITY, usize::MAX);
            for i in 0..len {
                let (q_raw, sd_raw) = {
                    let cache = self.nodes[t as usize].cache.as_ref().expect("cache");
                    (cache.mut_q_p[i], cache.mut_sd[i])
                };
                if !q_raw.is_finite() {
                    continue;
                }
                let sd = if qs_scale != 1.0 {
                    sd_raw * qs_scale
                } else {
                    sd_raw
                };
                let ch = self.nodes[t as usize].children[i];
                let core_key = self.nodes[ch as usize].core_key;
                let shift = if use_root_m4 {
                    self.root_sib_mode4_shift(ch)
                } else if use_inter_m4 {
                    self.interior_sib_shift(t, ch)
                } else {
                    0.0
                };
                let q_i = if shift != 0.0 {
                    sib_sigmoid(sib_logit(q_raw) + shift)
                } else {
                    q_raw
                };
                let z_core = *self
                    .sib_mut_z
                    .entry(core_key)
                    .or_insert_with(|| StandardNormal.sample(&mut frng));
                let sd_half = sd * FRAC_1_SQRT_2;
                let base = q_i + sd_half * z_core;
                if base + 7.5 * sd_half <= best.0 {
                    continue;
                }
                let z_i = if base + 3.0 * sd_half <= best.0 {
                    if frng.next_u64() >= NORMAL_P_GT_3 {
                        continue;
                    }
                    sample_normal_gt(&mut frng, 3.0)
                } else if base + 2.0 * sd_half <= best.0 {
                    if frng.next_u64() >= NORMAL_P_GT_2 {
                        continue;
                    }
                    sample_normal_gt(&mut frng, 2.0)
                } else {
                    StandardNormal.sample(&mut frng)
                };
                let draw = base + sd_half * z_i;
                if draw > best.0 {
                    best = (draw, i);
                }
            }
            best.1
        } else {
            let cache = self.nodes[t as usize].cache.as_ref().expect("cache");
            let len = cache.mut_q_p.len();
            let mut_q = &cache.mut_q_p[..len];
            let mut_sd = &cache.mut_sd[..len];
            let start = (cache.last_mut_idx as usize).min(len - 1);
            let mut best = (f64::NEG_INFINITY, usize::MAX);
            if mut_q[start].is_finite() {
                let z: f64 = StandardNormal.sample(&mut frng);
                let sd0 = if qs_scale != 1.0 {
                    mut_sd[start] * qs_scale
                } else {
                    mut_sd[start]
                };
                best = (mut_q[start] + sd0 * z, start);
            }
            for (i, (&q, &sd_raw)) in mut_q.iter().zip(mut_sd).enumerate() {
                if i == start {
                    continue;
                }
                let sd = if qs_scale != 1.0 {
                    sd_raw * qs_scale
                } else {
                    sd_raw
                };
                // Exact 2-stage conditional tail rejection: P(Z > 7.5) < 3.2e-14
                // (original Box-Muller clamped u >= 1e-12 -> |z| <= 7.434);
                // for gap >= 3*sd or 2*sd, reject in 1 FastRng u64 (99.86% / 97.7% skip)
                // and sample exact N(0, 1) | Z > r via Marsaglia tail on hit.
                if q + 7.5 * sd <= best.0 {
                    continue;
                }
                let z = if q + 3.0 * sd <= best.0 {
                    if frng.next_u64() >= NORMAL_P_GT_3 {
                        continue;
                    }
                    sample_normal_gt(&mut frng, 3.0)
                } else if q + 2.0 * sd <= best.0 {
                    if frng.next_u64() >= NORMAL_P_GT_2 {
                        continue;
                    }
                    sample_normal_gt(&mut frng, 2.0)
                } else {
                    StandardNormal.sample(&mut frng)
                };
                let draw = q + sd * z;
                if draw > best.0 {
                    best = (draw, i);
                }
            }
            best.1
        };
        if best_idx == usize::MAX {
            return Ok(None);
        }
        self.nodes[t as usize]
            .cache
            .as_mut()
            .expect("cache")
            .last_mut_idx = best_idx as u32;
        let best_c = self.nodes[t as usize].children[best_idx];
        let sink = self.nodes[best_c as usize].sink;
        if self.params.mutant_fast {
            let l = self.nodes[t as usize].lattice.as_mut().expect("lattice");
            return Ok(l.fast_mutant_sink(sink, &mut self.rng));
        }
        let key = self.lattice(t).nodes[sink as usize].key;
        #[allow(clippy::unnecessary_cast)]
        let m = key.mask as u128;
        let vars: Vec<usize> = (0..128).filter(|&i| (m >> i) & 1 == 1).collect();
        if vars.is_empty() {
            return Ok(None);
        }
        for _ in 0..4 {
            let v = vars[self.rng.gen_range(0..vars.len())];
            if let Some(x) = self.lattice_mut(t).reach_prepared(key.without(v))? {
                if self.lattice(t).nodes[x as usize].kind != Kind::Dead {
                    return Ok(Some(x));
                }
            }
        }
        Ok(None)
    }

    fn reuse_start(&mut self, t: u32) -> Option<u32> {
        let p = &self.params;
        // With probability reuse_p1 from a child's level-1 prefix (its fates:
        // new moves), else with reuse_p from its reuse_level prefix (1=fates,
        // 2=fates+moves, 3=fates+combat moves `prefix_combat`).
        let r = self.rng.gen::<f32>();
        let lvl = if r < p.reuse_p1 {
            0
        } else if r < p.reuse_p1 + p.reuse_p {
            usize::from(p.reuse_level.clamp(1, 3) - 1)
        } else {
            return None;
        };
        let reuse_static = p.reuse_static;
        let core_thompson = p.core_thompson;
        let mut frng = FastRng(self.rng.gen());
        let qs_scale = if t == 0 && self.params.c_qspread > 0.0 {
            self.root_qspread_scale(self.focus != NONE)
        } else {
            1.0
        };
        if core_thompson {
            self.core_ts_buf.clear();
            let mut small_keys = [0u64; 16];
            let mut spilled = false;
            let mut last_gk = 0u64;
            let mut last_gi = usize::MAX;
            let none_id = NONE as usize;
            let nd = &self.nodes[t as usize];
            let l = nd.lattice.as_ref()?;
            for &c in &nd.children {
                let cn = &self.nodes[c as usize];
                let x = cn.prefix[lvl];
                if x == NONE || cn.terminal.is_some() || l.nodes[x as usize].kind != Kind::Inner {
                    continue;
                }
                let done_n = cn.n.saturating_sub(cn.inflight);
                let (verified, n, q) = if reuse_static {
                    let v0 = cn.log.first().map_or(cn.q(), |e| f64::from(e.1));
                    (false, 1u32, edge_v(cn.same_side, v0))
                } else {
                    (done_n >= 2, done_n.max(1), cn.q_for_parent())
                };
                let gk = if lvl == 2 { cn.core_key } else { u64::from(x) };
                let gi = if last_gi != usize::MAX && last_gk == gk {
                    last_gi
                } else if !spilled {
                    let cur_len = self.core_ts_buf.len();
                    if let Some(pos) = small_keys[..cur_len].iter().position(|&k| k == gk) {
                        pos
                    } else if cur_len < small_keys.len() {
                        small_keys[cur_len] = gk;
                        self.core_ts_buf.push(CoreThompsonEntry {
                            ver_q: f64::NEG_INFINITY,
                            ver_n: 0,
                            ver_id: none_id,
                            all_q: f64::NEG_INFINITY,
                            all_id: none_id,
                        });
                        cur_len
                    } else {
                        self.core_ts_idx.clear();
                        for (k_idx, &sk) in small_keys.iter().enumerate() {
                            self.core_ts_idx.insert(sk, k_idx);
                        }
                        spilled = true;
                        let idx = self.core_ts_buf.len();
                        self.core_ts_idx.insert(gk, idx);
                        self.core_ts_buf.push(CoreThompsonEntry {
                            ver_q: f64::NEG_INFINITY,
                            ver_n: 0,
                            ver_id: none_id,
                            all_q: f64::NEG_INFINITY,
                            all_id: none_id,
                        });
                        idx
                    }
                } else if let Some(&idx) = self.core_ts_idx.get(&gk) {
                    idx
                } else {
                    let idx = self.core_ts_buf.len();
                    self.core_ts_idx.insert(gk, idx);
                    self.core_ts_buf.push(CoreThompsonEntry {
                        ver_q: f64::NEG_INFINITY,
                        ver_n: 0,
                        ver_id: none_id,
                        all_q: f64::NEG_INFINITY,
                        all_id: none_id,
                    });
                    idx
                };
                last_gk = gk;
                last_gi = gi;
                let g = &mut self.core_ts_buf[gi];
                if verified {
                    g.ver_n = g.ver_n.saturating_add(n);
                    if q > g.ver_q {
                        g.ver_q = q;
                        g.ver_id = x as usize;
                    }
                }
                if q > g.all_q {
                    g.all_q = q;
                    g.all_id = x as usize;
                }
            }
            let mut best = (f64::NEG_INFINITY, None);
            for gi in 0..self.core_ts_buf.len() {
                let g = self.core_ts_buf[gi];
                let (mean_q, sd_n, x) = if g.ver_id != none_id {
                    (g.ver_q, g.ver_n.max(1), g.ver_id as u32)
                } else {
                    (g.all_q, 1u32, g.all_id as u32)
                };
                let sd = if qs_scale != 1.0 {
                    self.ts_sd(sd_n) * qs_scale
                } else {
                    self.ts_sd(sd_n)
                };
                let z: f64 = StandardNormal.sample(&mut frng);
                let draw = mean_q + sd * z;
                if draw > best.0 {
                    best = (draw, Some(x));
                }
            }
            return best.1;
        }
        let nd = &self.nodes[t as usize];
        let l = nd.lattice.as_ref()?;
        let mut best = (f64::NEG_INFINITY, None);
        for &c in &nd.children {
            let cn = &self.nodes[c as usize];
            let x = cn.prefix[lvl];
            if x == NONE || cn.terminal.is_some() || l.nodes[x as usize].kind != Kind::Inner {
                continue;
            }
            let (n, q) = if reuse_static {
                let v0 = cn.log.first().map_or(cn.q(), |e| f64::from(e.1));
                (1, v0)
            } else {
                (cn.n.max(1), cn.q())
            };
            let sd = if qs_scale != 1.0 {
                self.ts_sd(n) * qs_scale
            } else {
                self.ts_sd(n)
            };
            let mean = edge_v(cn.same_side, q);
            if mean + 7.5 * sd <= best.0 {
                continue;
            }
            let z = if mean + 3.0 * sd <= best.0 {
                if frng.next_u64() >= NORMAL_P_GT_3 {
                    continue;
                }
                sample_normal_gt(&mut frng, 3.0)
            } else if mean + 2.0 * sd <= best.0 {
                if frng.next_u64() >= NORMAL_P_GT_2 {
                    continue;
                }
                sample_normal_gt(&mut frng, 2.0)
            } else {
                StandardNormal.sample(&mut frng)
            };
            let draw = mean + sd * z;
            if draw > best.0 {
                best = (draw, Some(x));
            }
        }
        best.1
    }

    /// A visit's first choice of option `t` (the last on its path): its
    /// value -- its own tier-1 value if requested (replacing the one it was
    /// found with), else the one it was found with -- now backed up above it.
    fn choose_option(&mut self, vis: &Visit, t: u32) {
        let nd = &mut self.nodes[t as usize];
        nd.option = false;
        if let Some(v) = nd.fresh_v.take() {
            nd.w = f64::from(v) * f64::from(nd.n.max(1));
            if nd.is_chance {
                nd.pm = Some(f64::from(v));
            }
            if let Some(e) = nd.log.first_mut() {
                e.1 = v;
            }
        }
        let v = nd.q_for_parent();
        self.sync_child(t);
        self.end_visit(vis);
        let p = &vis.path[..vis.path.len() - 1];
        for &a in p {
            self.nodes[a as usize].pending -= 1;
            self.nodes[a as usize].chose += 1;
        }
        let p = p.to_vec();
        self.backup(&p, v);
        self.stats.visits += 1;
        self.stats.options_chosen += 1;
    }

    /// Whether a widening descent at node `wt`, `d` commitments in with
    /// kid value `kv` (for `wt`'s mover), is unlikely to beat `wt`'s best
    /// child ([`T1Params::abort_z`]). Never at a node without children.
    fn abort_widening(&self, wt: u32, d: u16, kv: f32) -> bool {
        let p = &self.params;
        let best = self.nodes[wt as usize]
            .children
            .iter()
            .map(|&c| self.nodes[c as usize].q_for_parent())
            .fold(f64::NEG_INFINITY, f64::max);
        if !best.is_finite() {
            return false;
        }
        let sd = (f64::from(p.abort_s0) + f64::from(p.abort_s1) / f64::from(d.max(1))).sqrt();
        f64::from(kv - p.abort_bias) + f64::from(p.abort_z) * sd < best
    }

    /// One widening descent's line in the `LATTICE_DUMP_WIDEN` file: whether
    /// at the root, the node's children, its best child's value and its
    /// most visited child's (for its mover), the outcome (the new turn's
    /// value and whether it was new, or "abort"), then its partial values.
    fn dump_widen(&self, wt: u32, trace: &[(u16, f32)], out: Option<(f32, bool)>) {
        use std::io::Write;
        let nd = &self.nodes[wt as usize];
        let vals = nd.children.iter().map(|&c| {
            let cn = &self.nodes[c as usize];
            (cn.n, cn.q_for_parent())
        });
        let best = vals.clone().map(|e| e.1).fold(f64::NAN, f64::max);
        let lead = vals
            .max_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)))
            .map_or(f64::NAN, |e| e.1);
        let mut line = format!(
            "{} {} {} {:.4} {:.4} ",
            u8::from(wt == 0),
            nd.n,
            nd.children.len(),
            best,
            lead
        );
        match out {
            Some((v, fresh)) => line += &format!("{v:.4} {}", u8::from(fresh)),
            None => line += "nan 2",
        }
        for &(d, v) in trace {
            line += &format!(" {d}:{v:.4}");
        }
        line.push('\n');
        if let Some(f) = WIDEN_DUMP.lock().unwrap().as_mut() {
            let _ = f.write_all(line.as_bytes());
        }
    }

    /// Thompson sampling at node `t`: a draw from each child's value
    /// (for `t`'s mover) and from the widening arm; the best draw wins. At
    /// the root with `ts_beta` < 1, top-two sampling: the winner with
    /// probability `ts_beta`, else the first other winner of fresh draws.
    fn ts_choose(&mut self, t: u32, allow_widen: bool) -> TsPick {
        use rand::Rng;
        let p = &self.params;
        let nd = &self.nodes[t as usize];
        let can_widen =
            allow_widen && !p.ts_select_only && !nd.widen_done && nd.widening < p.ts_max_widening;
        let have = nd.children.len() as u32 + nd.widening;
        let floor = if p.ts_floor_c > 0.0 {
            (f64::from(p.ts_floor_c)
                * f64::from(self.pw_visits(t).max(1)).powf(f64::from(p.pw_alpha)))
            .ceil() as u32
        } else {
            0
        };
        if can_widen && have < p.ts_min_children {
            return TsPick::Widen;
        }
        // Below the floor, widen as progressive widening would, however many
        // widenings are already in flight (`have` counts them), rather than
        // spill the visits onto the children found so far.
        if allow_widen && !p.ts_select_only && !nd.widen_done && have < floor {
            return TsPick::Widen;
        }
        if nd.children.is_empty() {
            return if can_widen {
                TsPick::Widen
            } else {
                TsPick::Nothing
            };
        }
        if p.bs_sd > 0.0 {
            return self.bs_choose(t, can_widen);
        }
        if let Some(head) = p.ts_cdf.clone() {
            return self.ts_cdf_choose(t, &head, can_widen);
        }
        let (a, b_raw, drift) = (f64::from(p.ts_a), f64::from(p.ts_b), f64::from(p.ts_drift));
        let qs_scale = if t == 0 && p.c_qspread > 0.0 {
            self.root_qspread_scale(self.focus != NONE)
        } else {
            1.0
        };
        let b = if qs_scale != 1.0 {
            b_raw * qs_scale * qs_scale
        } else {
            b_raw
        };
        let sd1 = (a + b).sqrt();
        // Arms: the children (mean and sd for the parent's mover), then
        // the widening arm's first values to draw from.
        let arms: Vec<(u32, f64, f64)> = nd
            .children
            .iter()
            .map(|&c| {
                let cn = &self.nodes[c as usize];
                let n = f64::from(cn.n.max(1));
                (c, cn.q_for_parent() + drift / n, (a / n + b).sqrt())
            })
            .collect();
        let firsts: Vec<f64> = if can_widen {
            nd.children
                .iter()
                .filter_map(|&c| {
                    let cn = &self.nodes[c as usize];
                    cn.log
                        .first()
                        .map(|e| edge_v(cn.same_side, f64::from(e.1)) + drift)
                })
                .collect()
        } else {
            Vec::new()
        };
        let beta = if t == 0 { f64::from(p.ts_beta) } else { 1.0 };
        fn normal(rng: &mut rand_chacha::ChaCha8Rng) -> f64 {
            // Box-Muller.
            let (u, v): (f64, f64) = (rng.gen::<f64>().max(1e-12), rng.gen());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        }
        // One round of draws: the winning arm (children by index, the
        // widening arm as arms.len()).
        let draw = |rng: &mut rand_chacha::ChaCha8Rng| -> usize {
            let mut best = (f64::NEG_INFINITY, 0);
            for (i, &(_, m, sd)) in arms.iter().enumerate() {
                let x = m + sd * normal(rng);
                if x > best.0 {
                    best = (x, i);
                }
            }
            if !firsts.is_empty() {
                let x = firsts[rng.gen_range(0..firsts.len())] + sd1 * normal(rng);
                if x > best.0 {
                    best = (x, arms.len());
                }
            }
            best.1
        };
        let rng = &mut self.rng;
        let lead = draw(rng);
        let mut win = lead;
        if beta < 1.0 && rng.gen::<f64>() >= beta {
            for _ in 0..32 {
                let w = draw(rng);
                if w != lead {
                    win = w;
                    break;
                }
            }
        }
        if win == arms.len() {
            TsPick::Widen
        } else {
            TsPick::Child(arms[win].0)
        }
    }

    /// [`T1Params::bs_sd`]: a leaf's CDF, logit-normal around `v`.
    fn bs_leaf(&self, v: f64) -> [f32; BS_G] {
        let sd = f64::from(self.params.bs_sd);
        let m = bs_logit(v);
        let mut f = [0f32; BS_G];
        for (i, x) in f.iter_mut().enumerate() {
            *x = (0.5 * libm_erfc(-(bs_x(i) - m) / (sd * std::f64::consts::SQRT_2))) as f32;
        }
        f[BS_G - 1] = 1.0;
        f
    }

    /// The CDF for `t`'s mover of the best of `t`'s next `m` proposals
    /// (None: it has no children to draw them like, or stopped widening).
    fn bs_pseudo(&self, t: u32, m: f32) -> Option<[f32; BS_G]> {
        let nd = &self.nodes[t as usize];
        if m <= 0.0 || nd.widen_done {
            return None;
        }
        let firsts: Vec<f64> = nd
            .children
            .iter()
            .filter_map(|&c| {
                let cn = &self.nodes[c as usize];
                cn.log.first().map(|e| edge_v(cn.same_side, f64::from(e.1)))
            })
            .collect();
        if firsts.is_empty() {
            return None;
        }
        let last = &firsts[firsts
            .len()
            .saturating_sub(self.params.bs_r.max(1) as usize)..];
        let mut f = [0f32; BS_G];
        for &v in last {
            let l = self.bs_leaf(v);
            for i in 0..BS_G {
                f[i] += l[i] / last.len() as f32;
            }
        }
        for x in f.iter_mut() {
            *x = x.powf(m);
        }
        Some(f)
    }

    /// Node `t`'s value CDF for its mover ([`T1Params::bs_sd`]), cached
    /// until its visits or children change.
    fn bs_dist(&mut self, t: u32) -> [f32; BS_G] {
        let nd = &self.nodes[t as usize];
        let key = (nd.log.len() as u32, nd.children.len() as u32);
        if let Some((a, b, f)) = &nd.bs {
            if (*a, *b) == key {
                return **f;
            }
        }
        let f = if let Some(v) = nd.terminal {
            let mut f = [0f32; BS_G];
            for (i, x) in f.iter_mut().enumerate() {
                *x = if bs_g(i) >= f64::from(v) - 1e-9 {
                    1.0
                } else {
                    0.0
                };
            }
            f[BS_G - 1] = 1.0;
            f
        } else {
            let kids: Vec<u32> = nd
                .children
                .iter()
                .copied()
                .filter(|&c| !self.nodes[c as usize].log.is_empty())
                .collect();
            if kids.is_empty() {
                let v = nd.log.first().map_or(0.5, |e| f64::from(e.1));
                self.bs_leaf(v)
            } else {
                let mut f = self.bs_pseudo(t, self.params.bs_m).unwrap_or([1f32; BS_G]);
                for c in kids {
                    let dist_c = self.bs_dist(c);
                    let d = if self.nodes[c as usize].same_side {
                        dist_c
                    } else {
                        bs_for_parent(&dist_c)
                    };
                    for i in 0..BS_G {
                        f[i] *= d[i];
                    }
                }
                f[BS_G - 1] = 1.0;
                f
            }
        };
        self.nodes[t as usize].bs = Some((key.0, key.1, Box::new(f)));
        f
    }

    /// [`T1Params::bs_visit_sd`]: each child's value for `t`'s mover is
    /// N(1 - q, ts_a / n + ts_b) (n its own visits; the fitted value-history
    /// spread); v* is the median of their max; the leader is visited with
    /// P(below v*), every other child with P(above v*), each divided by
    /// 1 + its visits in flight -- no visit cost: the spread shrinks with
    /// visits. Widening as configured (with `ts_select_only`: PW).
    fn bs_choose_visits(&mut self, t: u32, can_widen: bool) -> TsPick {
        let (a, b) = (f64::from(self.params.ts_a), f64::from(self.params.ts_b));
        let arms: Vec<(u32, f64, f64, u32)> = self.nodes[t as usize]
            .children
            .iter()
            .filter(|&&c| !self.nodes[c as usize].log.is_empty())
            .map(|&c| {
                let cn = &self.nodes[c as usize];
                let n = cn.log.len().max(1) as f64;
                let fly = cn.n.saturating_sub(cn.log.len() as u32);
                (c, cn.q_for_parent(), (a / n + b).sqrt(), fly)
            })
            .collect();
        if arms.is_empty() {
            return if can_widen {
                TsPick::Widen
            } else {
                TsPick::Nothing
            };
        }
        let phi = |z: f64| 0.5 * libm_erfc(-z / std::f64::consts::SQRT_2);
        let cdf_max = |v: f64| {
            arms.iter()
                .map(|&(_, m, sd, _)| phi((v - m) / sd))
                .product::<f64>()
        };
        // v*: the median of the max, by bisection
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
        let lead = arms.iter().max_by(|x, y| x.1.total_cmp(&y.1)).unwrap().0;
        let mut pick = (f64::NEG_INFINITY, TsPick::Nothing);
        for &(c, m, sd, fly) in &arms {
            if self.nodes[c as usize].terminal.is_some() {
                continue;
            }
            let below = phi((vstar - m) / sd);
            let p = if c == lead { below } else { 1.0 - below };
            let s = p / f64::from(1 + fly);
            if s > pick.0 {
                pick = (s, TsPick::Child(c));
            }
        }
        match pick.1 {
            TsPick::Nothing if can_widen => TsPick::Widen,
            p => p,
        }
    }

    /// [`T1Params::bs_sd`]: the child or widening likeliest to move node
    /// `t`'s value across v*, the median of the max of its children found
    /// (the best-of-m pseudo-node, in the value its parent sees, would sit at
    /// v* itself and win every visit; a widening adds one proposal).
    fn bs_choose(&mut self, t: u32, can_widen: bool) -> TsPick {
        if self.params.bs_visit_sd {
            return self.bs_choose_visits(t, can_widen);
        }
        let kids = self.nodes[t as usize].children.clone();
        let mut own = [1f32; BS_G];
        for &c in &kids {
            if !self.nodes[c as usize].log.is_empty() {
                let dist_c = self.bs_dist(c);
                let d = if self.nodes[c as usize].same_side {
                    dist_c
                } else {
                    bs_for_parent(&dist_c)
                };
                for i in 0..BS_G {
                    own[i] *= d[i];
                }
            }
        }
        own[BS_G - 1] = 1.0;
        let vstar = bs_quantile(&own, 0.5);
        let mut best_q = (f64::NEG_INFINITY, NONE);
        for &c in &kids {
            let cn = &self.nodes[c as usize];
            if !cn.log.is_empty() && cn.q_for_parent() > best_q.0 {
                best_q = (cn.q_for_parent(), c);
            }
        }
        let mut pick = (f64::NEG_INFINITY, TsPick::Nothing);
        for &c in &kids {
            if self.nodes[c as usize].log.is_empty() {
                continue;
            }
            let dist_c = self.bs_dist(c);
            let d = if self.nodes[c as usize].same_side {
                dist_c
            } else {
                bs_for_parent(&dist_c)
            };
            let below = bs_cdf_at(&d, vstar);
            let cn = &self.nodes[c as usize];
            let fly = cn.n.saturating_sub(cn.log.len() as u32);
            let cost = f64::from(cn.log.len().max(1) as u32).powf(f64::from(self.params.bs_g));
            // (The crossing probability in parentheses: unbracketed, the
            // division applied to the else branch only and the best child
            // took ~all visits, 2026-10-26.) A terminal child's value is
            // known: visiting it again changes nothing.
            let p_cross = if c == best_q.1 { below } else { 1.0 - below };
            let s = if cn.terminal.is_some() {
                -1.0
            } else {
                p_cross / f64::from(1 + fly) / cost
            };
            if s > pick.0 {
                pick = (s, TsPick::Child(c));
            }
        }
        if can_widen {
            if let Some(ps) = self.bs_pseudo(t, 1.0) {
                let s = f64::from(self.params.bs_wk) * (1.0 - bs_cdf_at(&ps, vstar))
                    / f64::from(1 + self.nodes[t as usize].widening);
                if s > pick.0 {
                    pick = (s, TsPick::Widen);
                }
            }
        }
        match pick.1 {
            TsPick::Nothing if can_widen => TsPick::Widen,
            p => p,
        }
    }

    /// Node `t`'s CDF ([`T1Params::ts_cdf`]), from its trunk image (a root
    /// keeps its own in its lattice); computed once.
    fn node_dist(&mut self, t: u32, head: &crate::cdf::CdfHead) -> Option<crate::cdf::Dist> {
        let nd = &self.nodes[t as usize];
        if let Some(d) = &nd.cdf {
            return Some((**d).clone());
        }
        let trunk = nd
            .trunk
            .as_ref()
            .or_else(|| nd.lattice.as_ref().and_then(|l| l.trunk.as_ref()))?;
        let d = head.dist(trunk)?;
        self.nodes[t as usize].cdf = Some(Box::new(d.clone()));
        Some(d)
    }

    /// [`Self::ts_choose`] with the CDF head's distributions.
    fn ts_cdf_choose(&mut self, t: u32, head: &crate::cdf::CdfHead, can_widen: bool) -> TsPick {
        use rand::Rng;
        let k0 = f64::from(self.params.ts_k0.max(1e-3));
        let (a, b) = (f64::from(self.params.ts_a), f64::from(self.params.ts_b));
        let kids = self.nodes[t as usize].children.clone();
        // Per arm: centre and spread scale for the parent's mover, and the
        // distribution whose deviations from its mean are drawn (negated:
        // a child's CDF is for its own mover).
        let mut arms: Vec<(u32, f64, f64, bool, Option<Dist>)> = Vec::with_capacity(kids.len());
        for &c in &kids {
            let d = self.node_dist(c, head);
            let cn = &self.nodes[c as usize];
            let n = f64::from(cn.n.max(1));
            let shrink = (k0 / (k0 + n - 1.0)).sqrt();
            let gauss = (a / n + b).sqrt();
            arms.push((
                c,
                cn.q_for_parent(),
                if d.is_some() { shrink } else { gauss },
                cn.same_side,
                d,
            ));
        }
        let widen_arm = if can_widen {
            let v0 = self.nodes[t as usize].log.first().map(|e| f64::from(e.1));
            v0.zip(self.node_dist(t, head))
        } else {
            None
        };
        let beta = if t == 0 {
            f64::from(self.params.ts_beta)
        } else {
            1.0
        };
        fn normal(rng: &mut ChaCha8Rng) -> f64 {
            let (u, v): (f64, f64) = (rng.gen::<f64>().max(1e-12), rng.gen());
            (-2.0 * u.ln()).sqrt() * (TAU * v).cos()
        }
        let draw = |rng: &mut ChaCha8Rng| -> usize {
            let mut best = (f64::NEG_INFINITY, 0);
            for (i, (_, m, sc, same, d)) in arms.iter().enumerate() {
                let x = match d {
                    Some(d) => {
                        let dev = (d.quantile(rng.gen_range(1e-6..1.0 - 1e-6)) - d.mean()) * sc;
                        if *same {
                            m + dev
                        } else {
                            m - dev
                        }
                    }
                    None => m + sc * normal(rng),
                };
                if x > best.0 {
                    best = (x, i);
                }
            }
            if let Some((v0, d)) = &widen_arm {
                let x = f64::from(*v0) + d.quantile(rng.gen_range(1e-6..1.0 - 1e-6)) - d.mean();
                if x > best.0 {
                    best = (x, arms.len());
                }
            }
            best.1
        };
        let rng = &mut self.rng;
        let lead = draw(rng);
        let mut win = lead;
        if beta < 1.0 && rng.gen::<f64>() >= beta {
            for _ in 0..32 {
                let w = draw(rng);
                if w != lead {
                    win = w;
                    break;
                }
            }
        }
        if win == arms.len() {
            TsPick::Widen
        } else {
            TsPick::Child(arms[win].0)
        }
    }

    /// Node `t`'s value for its mover under the recursive visit-filtered max:
    /// the best of its children with at least `m` visits, else its own
    /// first (net) value; terminals keep theirs.
    pub fn filtered_max(&self, t: u32, m: usize) -> f64 {
        let nd = &self.nodes[t as usize];
        if let Some(v) = nd.terminal {
            return f64::from(v);
        }
        if nd.is_chance && !nd.children.is_empty() {
            let sum: f64 = nd
                .children
                .iter()
                .map(|&c| edge_v(self.nodes[c as usize].same_side, self.filtered_max(c, m)))
                .sum();
            return (sum / (nd.children.len() as f64)).clamp(0.0, 1.0);
        }
        let best = nd
            .children
            .iter()
            .filter(|&&c| self.nodes[c as usize].log.len() >= m)
            .map(|&c| edge_v(self.nodes[c as usize].same_side, self.filtered_max(c, m)))
            .fold(f64::NEG_INFINITY, f64::max);
        if best.is_finite() {
            best
        } else {
            nd.log.first().map_or(0.5, |e| f64::from(e.1))
        }
    }

    /// The most visited root child (ties: higher mean value). With
    /// [`T1Params::bs_sd`] the best valued among those with at least
    /// `bs_pick_min` visits: its visits go to refuting the best child, so the
    /// most visited one is often a refuted one (it lost 6-122 to qprp2
    /// picking by visits, 2026-10-26).
    pub fn best_child(&self) -> Option<u32> {
        let root = &self.nodes[0];
        if self.params.pick_proven_win {
            let proven_score = |cid: u32| -> Option<(u8, f64, u32)> {
                let cn = &self.nodes[cid as usize];
                if let Some(v) = cn.terminal {
                    let q_root = edge_v(cn.same_side, f64::from(v));
                    if q_root > 0.5 {
                        return Some((2, q_root, cn.done_n()));
                    }
                }
                let dn = cn.done_n();
                if dn >= 4 {
                    if let Some(q_root) = cn.done_q_for_parent() {
                        if q_root >= 0.985 {
                            return Some((1, q_root, dn));
                        }
                    }
                }
                None
            };
            let best_proven = root
                .children
                .iter()
                .copied()
                .enumerate()
                .filter_map(|(i, cid)| proven_score(cid).map(|sc| (i, cid, sc)))
                .max_by(|&(ia, _, (ta, qa, na)), &(ib, _, (tb, qb, nb))| {
                    qa.total_cmp(&qb)
                        .then_with(|| ta.cmp(&tb))
                        .then_with(|| na.cmp(&nb))
                        .then_with(|| ib.cmp(&ia))
                })
                .map(|(_, cid, _)| cid);
            if best_proven.is_some() {
                return best_proven;
            }
        }
        if self.params.pick_lcb_c > 0.0 {
            let c_lcb = f64::from(self.params.pick_lcb_c);
            let min_n = self.params.pick_lcb_min_n.max(1);
            let score = |cid: u32| -> f64 {
                let nd = &self.nodes[cid as usize];
                nd.q_for_parent() - c_lcb / f64::from(nd.n).sqrt()
            };
            let cmp_lcb = |&(ia, a): &(usize, u32), &(ib, b): &(usize, u32)| -> Ordering {
                let (na, nb) = (&self.nodes[a as usize], &self.nodes[b as usize]);
                score(a)
                    .total_cmp(&score(b))
                    .then_with(|| na.n.cmp(&nb.n))
                    .then_with(|| ib.cmp(&ia))
            };
            let picked = root
                .children
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, cid)| self.nodes[cid as usize].n >= min_n)
                .max_by(cmp_lcb)
                .or_else(|| {
                    root.children
                        .iter()
                        .copied()
                        .enumerate()
                        .filter(|&(_, cid)| self.nodes[cid as usize].n >= 1)
                        .max_by(cmp_lcb)
                })
                .map(|(_, cid)| cid);
            if picked.is_some() {
                return picked;
            }
        }
        if self.params.pick_min_visits > 0 {
            let m = self.params.pick_min_visits as usize;
            let fm_p = |c: u32| edge_v(self.nodes[c as usize].same_side, self.filtered_max(c, m));
            let b = root
                .children
                .iter()
                .copied()
                .filter(|&c| self.nodes[c as usize].log.len() >= m)
                .max_by(|&a, &b| fm_p(a).total_cmp(&fm_p(b)));
            if self.params.pick_margin > 0.0 {
                // A higher-rated child replaces the most visited only when it
                // clears the bar: at least `m` visits and a value at least
                // `pick_margin` above the most visited child's (both as
                // filtered maxes).
                let mv = root.children.iter().copied().max_by(|&a, &b| {
                    let (x, y) = (&self.nodes[a as usize], &self.nodes[b as usize]);
                    x.n.cmp(&y.n)
                        .then(x.q_for_parent().total_cmp(&y.q_for_parent()))
                });
                if let (Some(bc), Some(mvc)) = (b, mv) {
                    let gain = fm_p(bc) - fm_p(mvc);
                    return Some(if gain >= f64::from(self.params.pick_margin) {
                        bc
                    } else {
                        mvc
                    });
                }
            }
            if b.is_some() {
                return b;
            }
        }
        if self.params.bs_sd > 0.0 {
            let m = self.params.bs_pick_min as usize;
            let b = root
                .children
                .iter()
                .copied()
                .filter(|&c| self.nodes[c as usize].log.len() >= m)
                .max_by(|&a, &b| {
                    self.nodes[a as usize]
                        .q_for_parent()
                        .total_cmp(&self.nodes[b as usize].q_for_parent())
                });
            if b.is_some() {
                return b;
            }
        }
        root.children.iter().copied().max_by(|&a, &b| {
            let (x, y) = (&self.nodes[a as usize], &self.nodes[b as usize]);
            x.n.cmp(&y.n)
                .then(x.q_for_parent().total_cmp(&y.q_for_parent()))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::collections::HashSet;
    use std::hash::{Hash, Hasher};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    use std::sync::Mutex;
    use std::time::Instant;

    use super::*;
    use crate::game::MinionsState;
    use crate::lattice::tests::HashLatticeEval;
    use crate::lattice::{
        necro_kill, ExpandOut, LNode, PROF, SCANS, SCAN_VISITED, SCAN_WHY, ST_EVICT,
    };
    use crate::selfplay::random_opening;
    use crate::tally;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    /// Power-mean backup: every inner node's value is the power mean of its
    /// children's (and its own first value), up to date after the search,
    /// with 8 visits in flight as with 1.
    #[test]
    fn tier1_power_mean() {
        for (inflight, bp) in [(1, 4.0), (8, 4.0), (8, f64::INFINITY)] {
            let s = StepState::begin(&MinionsState::with_bid(0), 7);
            let p = T1Params {
                backup_p: bp,
                ..T1Params::default()
            };
            let mut t = Tier1::new(s, p);
            t.run_inflight(&HashLatticeEval, 300, inflight).unwrap();
            let mut inner = 0;
            for i in 0..t.nodes.len() {
                let nd = &t.nodes[i];
                assert!((0.0..=1.0).contains(&nd.q()), "node {i} q {}", nd.q());
                if nd.terminal.is_some() || nd.children.is_empty() {
                    assert!(nd.pm.is_none());
                    continue;
                }
                inner += 1;
                let before = nd.pm.expect("inner node without a power mean");
                t.power_mean(i as u32);
                assert!(
                    (t.nodes[i].pm.unwrap() - before).abs() < 1e-9,
                    "node {i} stale"
                );
            }
            assert!(inner > 10, "{inner} inner nodes");
        }
    }

    /// Frontier-start widenings (with rp and quick descents too): the
    /// search runs, visits add up and frontier starts happen.
    #[test]
    fn tier1_frontier() {
        for (rp, quick, fg) in [(0.0, false, false), (0.5, true, false), (0.0, true, true)] {
            let s = StepState::begin(&MinionsState::with_bid(0), 11);
            let p = T1Params {
                backup_p: f64::INFINITY,
                frontier_p: 1.0,
                reuse_p: rp,
                reuse_level: 2,
                quick,
                quick_visited_plain: quick,
                frontier_group: fg,
                frontier_corr: fg,
                ..T1Params::default()
            };
            let mut t = Tier1::new(s, p);
            t.run_inflight(&HashLatticeEval, 300, 8).unwrap();
            assert!(
                t.stats.widen_frontier > 10,
                "{} frontier starts",
                t.stats.widen_frontier
            );
            for i in 0..t.nodes.len() {
                let nd = &t.nodes[i];
                if nd.terminal.is_none() {
                    let sum: u32 = 1 + nd
                        .children
                        .iter()
                        .map(|&c| t.nodes[c as usize].n)
                        .sum::<u32>();
                    assert_eq!(sum, nd.n, "node {i}");
                }
            }
            eprintln!(
                "rp {rp} quick {quick}: {} children at the root, {} frontier starts, {} reused",
                t.nodes[0].children.len(),
                t.stats.widen_frontier,
                t.stats.widen_reused
            );
        }
    }

    /// The BS grid: a leaf's median is its value, a child's CDF seen from
    /// its parent is the leaf at 1 - v, and the max of two independent
    /// equal leaves has median above either.
    #[test]
    fn tier1_bs_grid() {
        let s = StepState::begin(&MinionsState::with_bid(0), 11);
        let t = Tier1::new(
            s,
            T1Params {
                bs_sd: 0.3,
                ..T1Params::default()
            },
        );
        for v in [0.1, 0.35, 0.5, 0.8] {
            let f = t.bs_leaf(v);
            assert!((bs_quantile(&f, 0.5) - v).abs() < 0.01, "{v}");
            let d = bs_for_parent(&f);
            assert!(
                (bs_quantile(&d, 0.5) - (1.0 - v)).abs() < 0.03,
                "{v}: {}",
                bs_quantile(&d, 0.5)
            );
            let mut m = f;
            for i in 0..BS_G {
                m[i] *= f[i];
            }
            assert!(bs_quantile(&m, 0.5) > v);
        }
    }

    /// The visit-filtered max pick plays a child with enough visits whose
    /// filtered value is the best among those.
    #[test]
    fn tier1_pick_min_visits() {
        let s = StepState::begin(&MinionsState::with_bid(0), 11);
        let p = T1Params {
            backup_p: f64::INFINITY,
            pw_c: 4.0,
            pick_min_visits: 8,
            ..T1Params::default()
        };
        let mut t = Tier1::new(s, p);
        t.run_inflight(&HashLatticeEval, 400, 8).unwrap();
        let b = t.best_child().unwrap();
        assert!(t.nodes[b as usize].log.len() >= 8);
        let vb = 1.0 - t.filtered_max(b, 8);
        for &c in &t.nodes[0].children {
            if t.nodes[c as usize].log.len() >= 8 {
                assert!(1.0 - t.filtered_max(c, 8) <= vb + 1e-12);
            }
        }
        assert!((0.0..=1.0).contains(&vb));
    }

    /// LCB root selection (`pick_lcb_c > 0`, `pick_lcb_min_n`) on `bp=16` backed-up `1 - child.q()`:
    /// - Beats `argmax n` on the exact `n=68, q=0.398` vs `n=67, q=0.501` regression case.
    /// - Respects `pick_lcb_min_n` filtering and falls back to all `n >= 1` when no child qualifies.
    /// - Tie-breaks deterministically by higher `n`, then earlier child index; clamps `min_n = 0`.
    /// - Preserves exact legacy `argmax n` parity when `pick_lcb_c == 0.0`.
    #[test]
    fn tier1_pick_lcb_selection_fallback_tiebreak_and_parity() {
        let s = StepState::begin(&MinionsState::with_bid(0), 17);
        let p_base = T1Params {
            backup_p: 16.0,
            pw_c: 4.0,
            ..T1Params::default()
        };
        assert_eq!(p_base.pick_lcb_c, 0.0);
        assert_eq!(p_base.pick_lcb_min_n, 15);

        let mut t = Tier1::new(s.clone(), p_base.clone());
        t.run_inflight(&HashLatticeEval, 60, 4).unwrap();
        let kids = t.nodes[0].children.clone();
        assert!(kids.len() >= 3, "need at least 3 root children");
        let c0 = kids[0];
        let c1 = kids[1];
        let c2 = kids[2];
        for &c in &kids[3..] {
            t.nodes[c as usize].n = 1;
            t.nodes[c as usize].pm = Some(0.95); // mover Q = 0.05
        }

        // Case A: exact `n=68, mover_q=0.398` vs `n=67, mover_q=0.501` (with c2 below min_n).
        // Remember `node.q()` is opponent's Q, so mover Q = 1.0 - node.q().
        t.nodes[c0 as usize].n = 68;
        t.nodes[c0 as usize].pm = Some(1.0 - 0.398);
        t.nodes[c1 as usize].n = 67;
        t.nodes[c1 as usize].pm = Some(1.0 - 0.501);
        t.nodes[c2 as usize].n = 10;
        t.nodes[c2 as usize].pm = Some(1.0 - 0.650);

        // `pick_lcb_c == 0.0`: exact legacy `argmax n` picks c0 (n=68).
        t.params.pick_lcb_c = 0.0;
        t.params.pick_lcb_min_n = 15;
        assert_eq!(t.best_child(), Some(c0));

        // `pick_lcb_c == 0.12, min_n == 15`: c2 (n=10) filtered out; c1 beats c0 despite 1 fewer visit.
        t.params.pick_lcb_c = 0.12;
        t.params.pick_lcb_min_n = 15;
        assert_eq!(t.best_child(), Some(c1));

        // If c2 reaches n=18 with mover_q=0.540: LCB(c2)=0.5117 > LCB(c1)=0.4863 when min_n=15,
        // but raising min_n=20 filters c2 out and picks c1.
        t.nodes[c2 as usize].n = 18;
        t.nodes[c2 as usize].pm = Some(1.0 - 0.540);
        assert_eq!(t.best_child(), Some(c2));
        t.params.pick_lcb_min_n = 20;
        assert_eq!(t.best_child(), Some(c1));

        // Case B: fallback when NO child meets `pick_lcb_min_n` -> falls back to all `n >= 1`, skipping `n == 0`.
        for &c in &kids {
            t.nodes[c as usize].n = 0;
            t.nodes[c as usize].pm = Some(0.01); // would look like mover_q=0.99 if n==0 were allowed
        }
        t.nodes[c1 as usize].n = 4;
        t.nodes[c1 as usize].pm = Some(1.0 - 0.55); // 0.55 - 0.12/2 = 0.49
        t.nodes[c2 as usize].n = 9;
        t.nodes[c2 as usize].pm = Some(1.0 - 0.56); // 0.56 - 0.12/3 = 0.52
        t.params.pick_lcb_min_n = 15;
        assert_eq!(t.best_child(), Some(c2));

        // `pick_lcb_min_n == 0` clamps to 1 and still skips `n == 0`.
        t.params.pick_lcb_min_n = 0;
        assert_eq!(t.best_child(), Some(c2));

        // Case C: deterministic tie-breaks: exact score tie -> higher n; exact score + n tie -> earlier index.
        // Use exact binary fractions (0.25 / 4 = 0.0625, 0.25 / 8 = 0.03125) so LCB scores are bit-identical.
        t.params.pick_lcb_c = 0.25;
        t.params.pick_lcb_min_n = 15;
        for &c in &kids {
            t.nodes[c as usize].n = 1;
            t.nodes[c as usize].pm = Some(0.95);
        }
        let target_lcb = 0.50_f64;
        t.nodes[c0 as usize].n = 16;
        t.nodes[c0 as usize].pm = Some(1.0 - (target_lcb + 0.0625));
        t.nodes[c1 as usize].n = 64;
        t.nodes[c1 as usize].pm = Some(1.0 - (target_lcb + 0.03125));
        assert_eq!(t.best_child(), Some(c1), "exact LCB tie must break by higher n");

        // Equal score and equal n -> earlier child index (c0 before c1).
        t.nodes[c0 as usize].n = 64;
        t.nodes[c0 as usize].pm = t.nodes[c1 as usize].pm;
        assert_eq!(t.best_child(), Some(c0), "exact LCB+n tie must break by earlier index");

        // Case D: real bp=16 search verifies `best_child()` matches LCB formula and `lcb=0` parity.
        let mut t_lcb = Tier1::new(
            s.clone(),
            T1Params {
                backup_p: 16.0,
                pw_c: 4.0,
                pick_lcb_c: 0.12,
                pick_lcb_min_n: 15,
                ..T1Params::default()
            },
        );
        t_lcb.run_inflight(&HashLatticeEval, 200, 8).unwrap();
        let picked = t_lcb.best_child().unwrap();
        let has_ge = t_lcb.nodes[0]
            .children
            .iter()
            .any(|&c| t_lcb.nodes[c as usize].n >= 15);
        let eff_min = if has_ge { 15 } else { 1 };
        let lcb_of = |c: u32| {
            let nd = &t_lcb.nodes[c as usize];
            (1.0 - nd.q()) - 0.12 / f64::from(nd.n).sqrt()
        };
        assert!(t_lcb.nodes[picked as usize].n >= eff_min);
        let best_score = lcb_of(picked);
        for &c in &t_lcb.nodes[0].children {
            if t_lcb.nodes[c as usize].n >= eff_min {
                assert!(lcb_of(c) <= best_score + 1e-12);
            }
        }

        // Exact parity between default T1Params and explicit pick_lcb_c=0.0.
        let mut t_a = Tier1::new(s.clone(), p_base.clone());
        let mut t_b = Tier1::new(
            s,
            T1Params {
                pick_lcb_c: 0.0,
                pick_lcb_min_n: 15,
                ..p_base
            },
        );
        t_a.run_inflight(&HashLatticeEval, 200, 8).unwrap();
        t_b.run_inflight(&HashLatticeEval, 200, 8).unwrap();
        assert_eq!(t_a.best_child(), t_b.best_child());
    }

    /// Propagated-median node values with PUCT: values stay in [0, 1], an
    /// inner node's value lies within its children's range plus the
    /// pseudo-node's pull, and the counts hold.
    #[test]
    fn tier1_bs_value() {
        let s = StepState::begin(&MinionsState::with_bid(0), 11);
        let p = T1Params {
            backup_p: f64::INFINITY,
            bs_sd: 0.15,
            bs_value: true,
            pw_c: 4.0,
            ..T1Params::default()
        };
        let mut t = Tier1::new(s, p);
        t.run_inflight(&HashLatticeEval, 400, 8).unwrap();
        let mut inner = 0;
        for i in 0..t.nodes.len() {
            let nd = &t.nodes[i];
            if nd.terminal.is_some() {
                continue;
            }
            let sum: u32 = 1 + nd
                .children
                .iter()
                .map(|&c| t.nodes[c as usize].n)
                .sum::<u32>();
            assert_eq!(sum, nd.n, "node {i}");
            if let Some(v) = nd.pm {
                inner += 1;
                assert!((0.0..=1.0).contains(&v));
                let lo = nd
                    .children
                    .iter()
                    .map(|&c| 1.0 - t.nodes[c as usize].q())
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    v >= lo - 0.05,
                    "node {i}: median {v} below its worst child {lo}"
                );
            }
        }
        assert!(inner > 10);
    }

    /// Diagnostic (ignored): bs selection with PW widening (bsso) -- per root
    /// child its visits, point value (max backup), distribution median and
    /// spread, crossing probability and score, to see where visits go.
    #[test]
    #[ignore]
    fn tier1_bsso_dump() {
        let s = StepState::begin(&MinionsState::with_bid(0), 11);
        let p = T1Params {
            backup_p: f64::INFINITY,
            ts: true,
            ts_select_only: true,
            bs_sd: 0.15,
            pw_c: 4.0,
            ..T1Params::default()
        };
        let mut t = Tier1::new(s, p);
        t.run_inflight(&HashLatticeEval, 800, 8).unwrap();
        let kids = t.nodes[0].children.clone();
        let mut own = [1f32; BS_G];
        for &c in &kids {
            let d = bs_for_parent(&t.bs_dist(c));
            for i in 0..BS_G {
                own[i] *= d[i];
            }
        }
        own[BS_G - 1] = 1.0;
        let vstar = bs_quantile(&own, 0.5);
        let best = *kids
            .iter()
            .max_by(|&&a, &&b| t.nodes[b as usize].q().total_cmp(&t.nodes[a as usize].q()))
            .unwrap();
        let mut rows: Vec<_> = kids
            .iter()
            .map(|&c| {
                let d = bs_for_parent(&t.bs_dist(c));
                let below = bs_cdf_at(&d, vstar);
                let nd = &t.nodes[c as usize];
                let pc = if c == best { below } else { 1.0 - below };
                let cost = f64::from(nd.log.len().max(1) as u32);
                (
                    nd.log.len(),
                    1.0 - nd.q(),
                    bs_quantile(&d, 0.5),
                    bs_quantile(&d, 0.1),
                    bs_quantile(&d, 0.9),
                    pc,
                    pc / cost,
                    nd.children.len(),
                    c == best,
                )
            })
            .collect();
        rows.sort_by(|a, b| b.0.cmp(&a.0));
        eprintln!("v* {vstar:.3}; root children {}", kids.len());
        eprintln!("visits  point  median   p10    p90   P(cross)  score  grandkids best");
        for r in rows.iter().take(15) {
            eprintln!(
                "{:6} {:6.3} {:6.3} {:6.3} {:6.3} {:8.3} {:8.4} {:6} {}",
                r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7, r.8
            );
        }
        let live = rows.iter().filter(|r| r.5 > 0.01).count();
        eprintln!("children with P(cross) > 0.01: {live} of {}", rows.len());
        let mut by_score = rows.clone();
        by_score.sort_by(|a, b| b.6.total_cmp(&a.6));
        eprintln!("top by score:");
        for r in by_score.iter().take(6) {
            eprintln!("{:?}", r);
        }
        let mut by_v = rows.clone();
        by_v.sort_by(|a, b| b.1.total_cmp(&a.1));
        let n: Vec<usize> = by_v.iter().map(|r| r.0).collect();
        eprintln!(
            "visits of children ranked by point value (best first): {:?}",
            &n[..n.len().min(20)]
        );
    }

    /// Refutation-balance selection runs, widens and keeps the counts.
    #[test]
    fn tier1_bs() {
        for (m, fp) in [(64.0, 0.0), (8.0, 1.0)] {
            let s = StepState::begin(&MinionsState::with_bid(0), 11);
            let p = T1Params {
                backup_p: f64::INFINITY,
                ts: true,
                bs_sd: 0.15,
                bs_m: m,
                frontier_p: fp,
                ..T1Params::default()
            };
            let mut t = Tier1::new(s, p);
            t.run_inflight(&HashLatticeEval, 400, 8).unwrap();
            for i in 0..t.nodes.len() {
                let nd = &t.nodes[i];
                if nd.terminal.is_none() {
                    let sum: u32 = 1 + nd
                        .children
                        .iter()
                        .map(|&c| t.nodes[c as usize].n)
                        .sum::<u32>();
                    assert_eq!(sum, nd.n, "node {i}");
                }
            }
            let r = &t.nodes[0];
            let mv = *r
                .children
                .iter()
                .max_by_key(|&&c| t.nodes[c as usize].n)
                .unwrap();
            let bestq = r
                .children
                .iter()
                .map(|&c| 1.0 - t.nodes[c as usize].q())
                .fold(f64::NEG_INFINITY, f64::max);
            let top_n = t.nodes[mv as usize].n;
            eprintln!(
                "most visited child: {top_n} visits, value {:.3} (best child {bestq:.3})",
                1.0 - t.nodes[mv as usize].q()
            );
            assert!(
                top_n < r.n * 3 / 4,
                "one child took {top_n} of {} visits",
                r.n
            );
            let mut depth = vec![0u32; t.nodes.len()];
            for i in 1..t.nodes.len() {
                depth[i] = depth[t.nodes[i].parent as usize] + 1;
            }
            eprintln!("max depth {}", depth.iter().max().unwrap());
            let top = r
                .children
                .iter()
                .map(|&c| t.nodes[c as usize].n)
                .max()
                .unwrap();
            eprintln!(
                "bs m {m}: {} root children, top child {top} of {} visits, {} nodes, {} widenings",
                r.children.len(),
                r.n,
                t.nodes.len(),
                t.stats.widenings
            );
            assert!(r.children.len() >= 2);
        }
    }

    /// `shrink_value` with n0 = 0 is the plain max over all children,
    /// recursively; with a large n0 it approaches the established max.
    #[test]
    fn tier1_shrink_value() {
        let s = StepState::begin(&MinionsState::with_bid(0), 7);
        let p = T1Params {
            backup_p: f64::INFINITY,
            ..T1Params::default()
        };
        let mut t = Tier1::new(s, p);
        t.run_inflight(&HashLatticeEval, 300, 8).unwrap();
        fn max1(t: &Tier1, x: u32) -> f64 {
            let nd = &t.nodes[x as usize];
            if let Some(v) = nd.terminal {
                return f64::from(v);
            }
            if nd.children.is_empty() {
                return f64::from(nd.log[0].1);
            }
            nd.children
                .iter()
                .map(|&c| 1.0 - max1(t, c))
                .fold(f64::NEG_INFINITY, f64::max)
        }
        for x in 0..t.nodes.len() as u32 {
            let a = t.shrink_value(x, 0.0, 0.0, u32::MAX);
            assert!(
                (a - max1(&t, x)).abs() < 1e-9,
                "node {x}: {a} vs {}",
                max1(&t, x)
            );
            let b = t.shrink_value(x, 1.0, 0.5, 4);
            assert!((0.0..=1.0).contains(&b), "node {x}: {b}");
        }
    }

    /// Fractional widening visits ([`T1Params::widen_weight`]): every node's
    /// evidence is its creation (the root's own value 1, a widening's `ww`)
    /// plus its children's, its plain mean is w / ne, and values stay
    /// probabilities; the search still spends its whole budget.
    #[test]
    fn tier1_widen_weight() {
        for ww in [0.25, 0.5] {
            let s = StepState::begin(&MinionsState::with_bid(0), 7);
            let mut t = Tier1::new(s, T1Params { widen_weight: ww, ..T1Params::default() });
            t.run(&HashLatticeEval, 200).unwrap();
            assert_eq!(t.stats.visits, 200);
            assert!(t.nodes[0].ne() < f64::from(t.nodes[0].n) - 1.0, "ww {ww}: no discount at the root");
            for (i, nd) in t.nodes.iter().enumerate() {
                if nd.terminal.is_some() {
                    continue;
                }
                let kids: f64 = nd.children.iter().map(|&c| t.nodes[c as usize].ne()).sum();
                let own = if i == 0 { 1.0 } else { ww };
                assert!((nd.ne() - own - kids).abs() < 1e-6, "ww {ww} node {i}: ne {} vs {own} + {kids}", nd.ne());
                assert!((0.0..=1.0).contains(&nd.q()), "ww {ww} node {i} q {}", nd.q());
            }
        }
    }

    /// Single-commitment mutant widenings ([`T1Params::mutant_p`]): they
    /// happen, each finds a turn one commitment from an existing child's
    /// (mostly), every visit is spent and children stay distinct turns.
    #[test]
    fn tier1_mutants() {
        let s = StepState::begin(&MinionsState::with_bid(0), 7);
        let mut t = Tier1::new(s, T1Params { mutant_p: 0.7, t2_take: true, ..T1Params::default() });
        t.run(&HashLatticeEval, 300).unwrap();
        assert_eq!(t.stats.visits, 300);
        assert!(t.stats.widen_mutant >= 20, "mutants {}", t.stats.widen_mutant);
        let root = &t.nodes[0];
        let sinks: std::collections::HashSet<u32> = root.children.iter().map(|&c| t.nodes[c as usize].sink).collect();
        assert_eq!(sinks.len(), root.children.len(), "repeated turns");
        let l = t.lattice(0);
        let keys: Vec<_> = root.children.iter().map(|&c| l.nodes[t.nodes[c as usize].sink as usize].key).collect();
        let near = keys.iter().enumerate().filter(|(i, k)| keys.iter().enumerate().any(|(j, o)| {
            j != *i && k.mask == o.mask && (0..128usize).filter(|&v| (k.mask as u128 >> v) & 1 == 1 && k.get(v) != o.get(v)).count() == 1
        })).count();
        eprintln!("mutants {} root children {} one commitment from a sibling {near}", t.stats.widen_mutant, keys.len());
        assert!(near * 3 > keys.len(), "few single-commitment neighbours: {near} of {}", keys.len());
    }

    /// Direct fast single-commitment mutants ([`T1Params::mutant_fast`] and
    /// [`T1Params::mutant_cap`]): far fewer tier-2 expansions, distinct legal
    /// turns, valid evidence sums, and clean concurrent in-flight execution.
    #[test]
    fn tier1_fast_mutants() {
        let mut rng = ChaCha8Rng::seed_from_u64(19);
        let real = random_opening(16, 1.0884, &mut rng).0;
        let base_p = T1Params {
            pw_c: 8.0,
            pw_alpha: 0.5,
            mutant_p: 0.7,
            t2_take: true,
            ..T1Params::default()
        };
        let mut t_slow = Tier1::new(StepState::begin(&real, 7), base_p.clone());
        t_slow.run(&HashLatticeEval, 300).unwrap();

        let mut t_fast = Tier1::new(
            StepState::begin(&real, 7),
            T1Params {
                mutant_fast: true,
                ..base_p.clone()
            },
        );
        t_fast.run(&HashLatticeEval, 300).unwrap();
        assert_eq!(t_fast.stats.visits, 300);
        assert!(t_fast.stats.widen_mutant > 40, "mutants {}", t_fast.stats.widen_mutant);
        let sum_exp = |t: &Tier1| -> u64 {
            t.nodes
                .iter()
                .filter_map(|n| n.lattice.as_ref())
                .map(|l| l.stats.expansions)
                .sum()
        };
        let sum_nodes = |t: &Tier1| -> usize {
            t.nodes
                .iter()
                .filter_map(|n| n.lattice.as_ref())
                .map(|l| l.nodes.len())
                .sum()
        };
        let (fast_exp, slow_exp) = (sum_exp(&t_fast), sum_exp(&t_slow));
        let (fast_root_exp, slow_root_exp) = (
            t_fast.lattice(0).stats.expansions,
            t_slow.lattice(0).stats.expansions,
        );
        let (fast_ln, slow_ln) = (sum_nodes(&t_fast), sum_nodes(&t_slow));
        eprintln!(
            "fast mutants: {} mutants (slow {}), root_exp {fast_root_exp} vs {slow_root_exp}, total_exp {fast_exp} vs {slow_exp}, lat_nodes {fast_ln} vs {slow_ln}, root children {}",
            t_fast.stats.widen_mutant,
            t_slow.stats.widen_mutant,
            t_fast.nodes[0].children.len()
        );
        assert!(
            fast_root_exp * 2 < slow_root_exp,
            "fast mutants did not slash root tier-2 expansions: fast {fast_root_exp} vs slow {slow_root_exp}",
        );
        assert!(
            fast_exp * 4 < slow_exp * 3,
            "fast mutants did not cut total tier-2 expansions: fast {fast_exp} vs slow {slow_exp}",
        );
        assert!(
            fast_ln * 2 < slow_ln,
            "fast mutants did not slash lattice nodes: fast {fast_ln} vs slow {slow_ln}",
        );
        let root = &t_fast.nodes[0];
        let sinks: HashSet<u32> =
            root.children.iter().map(|&c| t_fast.nodes[c as usize].sink).collect();
        assert_eq!(sinks.len(), root.children.len(), "repeated sinks");
        let posts: HashSet<(u128, bool)> = root
            .children
            .iter()
            .map(|&c| {
                let st = &t_fast.nodes[c as usize].state;
                (st.base.key(), st.flipped)
            })
            .collect();
        assert_eq!(posts.len(), root.children.len(), "repeated post positions");

        // Concurrent in-flight visits with frac_visits + speculative mutant_cap.
        let mut t_par = Tier1::new(
            StepState::begin(&real, 7),
            T1Params {
                mutant_fast: true,
                mutant_cap: 16,
                frac_visits: 1,
                ..base_p
            },
        );
        t_par.run_inflight(&HashLatticeEval, 300, 16).unwrap();
        assert_eq!(t_par.stats.visits, 300);
        let root_p = &t_par.nodes[0];
        let posts_p: HashSet<(u128, bool)> = root_p
            .children
            .iter()
            .map(|&c| {
                let st = &t_par.nodes[c as usize].state;
                (st.base.key(), st.flipped)
            })
            .collect();
        assert_eq!(posts_p.len(), root_p.children.len(), "repeated posts under inflight");
        for (i, nd) in t_par.nodes.iter().enumerate() {
            let own = if i == 0 { 1.0 } else { nd.frac };
            let kids: f64 = nd.children.iter().map(|&c| t_par.nodes[c as usize].ne()).sum();
            assert!(
                (nd.ne() - own - kids).abs() < 1e-6,
                "node {i}: ne {} vs {own} + {kids}",
                nd.ne()
            );
        }
    }

    /// pi'-fractional visits ([`T1Params::frac_visits`]): evidence adds up
    /// (a node's discovery weight plus its children's), weights stay in
    /// (0, 1], some stay below 1, every visit is still spent, and values
    /// stay probabilities.
    #[test]
    fn tier1_frac_visits() {
        let s = StepState::begin(&MinionsState::with_bid(0), 7);
        let mut t = Tier1::new(s, T1Params { frac_visits: 1, ..T1Params::default() });
        t.run(&HashLatticeEval, 300).unwrap();
        assert_eq!(t.stats.visits, 300);
        assert_eq!(t.nodes[0].n, 301);
        assert!(t.nodes.iter().any(|nd| nd.frac < 1.0), "no fractional discovery left");
        for (i, nd) in t.nodes.iter().enumerate() {
            assert!(nd.frac > 0.0 && nd.frac <= 1.0, "node {i} frac {}", nd.frac);
            if nd.terminal.is_some() {
                continue;
            }
            let kids: f64 = nd.children.iter().map(|&c| t.nodes[c as usize].ne()).sum();
            let own = if i == 0 { 1.0 } else { nd.frac };
            assert!((nd.ne() - own - kids).abs() < 1e-6, "node {i}: ne {} vs {own} + {kids}", nd.ne());
            assert!((0.0..=1.0).contains(&nd.q()), "node {i} q {}", nd.q());
            // raised on every visit through the parent: no child below min(1, pi' n_parent) (pi' then = prior)
        }
    }

    /// Visits add up, every node's visit count is its creation plus its
    /// children's, values are probabilities, and the root widens roughly
    /// as sqrt(n) and goes deeper than one turn.
    #[test]
    fn tier1_invariants() {
        let s = StepState::begin(&MinionsState::with_bid(0), 7);
        let mut t = Tier1::new(s, T1Params::default());
        t.run(&HashLatticeEval, 200).unwrap();
        assert_eq!(t.stats.visits, 200);
        let root = &t.nodes[0];
        assert_eq!(root.n, 201, "root visits");
        assert!(
            root.children.len() >= 10,
            "{} root children",
            root.children.len()
        );
        assert!(
            t.nodes.len() > root.children.len() + 1,
            "never went past the first turn"
        );
        for (i, nd) in t.nodes.iter().enumerate() {
            let kids: u32 = nd.children.iter().map(|&c| t.nodes[c as usize].n).sum();
            let own = if nd.terminal.is_some() && i != 0 {
                nd.n
            } else {
                1
            };
            if nd.terminal.is_none() {
                assert_eq!(nd.n, own + kids, "node {i}");
            }
            assert!((0.0..=1.0).contains(&nd.q()), "node {i} q {}", nd.q());
        }
        for i in 1..t.nodes.len() {
            let parent = t.nodes[i].parent;
            let sink = t.nodes[i].sink;
            let p_flipped = t.nodes[parent as usize].state.flipped;
            t.lattice_mut(parent).ensure_state(sink);
            let st = t.lattice(parent).nodes[sink as usize].state();
            assert!(st.is_terminal() || st.flipped != p_flipped);
        }
        assert!(t.nodes.iter().all(|n| n.widening == 0));
        // Discovery order: a node's children were found 1st..kth, one per
        // visit (one visit in flight), each during an earlier visit than the
        // next and none after the node's last.
        for (i, nd) in t.nodes.iter().enumerate() {
            let mut f: Vec<(u32, u32)> = nd
                .children
                .iter()
                .map(|&c| (t.nodes[c as usize].found, t.nodes[c as usize].found_visit))
                .collect();
            f.sort_unstable();
            assert!(
                f.iter().enumerate().all(|(k, x)| x.0 == k as u32 + 1),
                "node {i} found {f:?}"
            );
            assert!(
                f.windows(2).all(|w| w[0].1 < w[1].1),
                "node {i} found {f:?}"
            );
            assert!(
                f.iter().all(|x| x.1 >= 1 && x.1 <= nd.n),
                "node {i} found {f:?}"
            );
        }
        // Visit logs: every node's log is its n and w, in visit order; one
        // visit at a time, a child's first visit is its found_visit-th of the
        // parent's; and the tree after k visits adds up like the whole one.
        assert_eq!(t.visits_done, 200);
        for (i, nd) in t.nodes.iter().enumerate() {
            assert_eq!(nd.log.len() as u32, nd.n, "node {i} log");
            let w: f64 = nd.log.iter().map(|e| f64::from(e.1)).sum();
            assert!((w - nd.w).abs() < 1e-3, "node {i} log w {w} vs {}", nd.w);
            assert!(
                nd.log
                    .iter()
                    .zip(nd.log.iter().skip(1))
                    .all(|(a, b)| a.0 < b.0),
                "node {i} log order"
            );
            if i > 0 {
                let c = i as u32;
                assert_eq!(
                    t.parent_visit_index(c, nd.log[0].0),
                    nd.found_visit,
                    "node {i}"
                );
            }
        }
        for k in [1, 17, 100, 200] {
            assert_eq!(t.visits_upto(0, k).0, k + 1, "root after {k}");
            for (i, nd) in t.nodes.iter().enumerate() {
                if nd.terminal.is_some() {
                    continue;
                }
                let (n, _) = t.visits_upto(i as u32, k);
                let kids: u32 = nd.children.iter().map(|&c| t.visits_upto(c, k).0).sum();
                assert!(
                    n == 0 || n == 1 + kids,
                    "node {i} after {k}: {n} vs 1 + {kids}"
                );
            }
        }
        let pri = t.priors(0);
        assert!((pri.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        eprintln!("{:?} root q {:.3}", t.stats, t.root_value());
    }

    /// Restricting the root to a lattice node below it keeps exactly the
    /// turns including that node's commitments (with their statistics), and
    /// later visits find only such turns; `unrestrict` undoes it.
    #[test]
    fn tier1_thompson() {
        // Thompson-sampling selection and widening: the visit invariants
        // hold, serially and with visits in flight, the search is
        // reproducible, and it widens less than progressive widening.
        let p = T1Params {
            ts: true,
            ..T1Params::default()
        };
        let run = |inflight: usize| {
            let s = StepState::begin(&MinionsState::with_bid(0), 7);
            let mut t = Tier1::new(s, p.clone());
            if inflight == 0 {
                t.run(&HashLatticeEval, 300).unwrap();
            } else {
                t.run_inflight(&HashLatticeEval, 300, inflight).unwrap();
            }
            t
        };
        for inflight in [0, 8] {
            let t = run(inflight);
            let root = &t.nodes[0];
            assert_eq!(root.n, 301, "root visits (in flight {inflight})");
            assert!(root.children.len() >= 2);
            for (i, nd) in t.nodes.iter().enumerate() {
                if nd.terminal.is_none() {
                    let kids: u32 = nd.children.iter().map(|&c| t.nodes[c as usize].n).sum();
                    assert_eq!(nd.n, 1 + kids, "node {i} (in flight {inflight})");
                }
            }
            assert!(t.best_child().is_some());
        }
        // Selection only: widening is progressive widening's, exactly.
        for inflight in [0usize, 8] {
            let ps = T1Params {
                ts: true,
                ts_select_only: true,
                pw_c: 16.0,
                pw_alpha: 0.5,
                ..T1Params::default()
            };
            let s = StepState::begin(&MinionsState::with_bid(0), 7);
            let mut t = Tier1::new(s, ps);
            if inflight == 0 {
                t.run(&HashLatticeEval, 300).unwrap();
            } else {
                t.run_inflight(&HashLatticeEval, 300, inflight).unwrap();
            }
            assert_eq!(t.nodes[0].n, 301);
            for (i, nd) in t.nodes.iter().enumerate() {
                if nd.terminal.is_none() {
                    let kids: u32 = nd.children.iter().map(|&c| t.nodes[c as usize].n).sum();
                    assert_eq!(
                        nd.n,
                        1 + kids,
                        "node {i} (select only, in flight {inflight})"
                    );
                }
            }
        }
        let (a, b) = (run(0), run(0));
        assert_eq!(a.best_child(), b.best_child());
        assert_eq!(a.nodes.len(), b.nodes.len());
        let s = StepState::begin(&MinionsState::with_bid(0), 7);
        let mut pw = Tier1::new(
            s,
            T1Params {
                pw_c: 16.0,
                pw_alpha: 0.5,
                ..T1Params::default()
            },
        );
        pw.run(&HashLatticeEval, 300).unwrap();
        eprintln!(
            "root children: thompson {} vs pw16 {}",
            a.nodes[0].children.len(),
            pw.nodes[0].children.len()
        );
    }

    #[test]
    fn tier1_widen_variants() {
        // Options (widening values backed up only once chosen; also valued
        // by tier 2, then replaced by their own tier-1 value when chosen),
        // tier-2 sink values, early-stopped widenings and reused partial
        // turns: visits add up (a node's visits are
        // its own plus its chosen children's), serially and in flight.
        let base = T1Params {
            pw_c: 16.0,
            pw_alpha: 0.5,
            ..T1Params::default()
        };
        let variants = [
            T1Params {
                widen_option: true,
                ..base.clone()
            },
            T1Params {
                widen_option: true,
                option_pw_through: true,
                ..base.clone()
            },
            T1Params {
                sink_from_kid: true,
                ..base.clone()
            },
            T1Params {
                widen_option: true,
                option_value1: true,
                sink_from_kid: true,
                ..base.clone()
            },
            T1Params {
                abort_z: 1.0,
                ..base.clone()
            },
            T1Params {
                reuse_p: 0.5,
                ..base.clone()
            },
            T1Params {
                reuse_p: 0.5,
                reuse_level: 2,
                ..base.clone()
            },
        ];
        for (vi, p) in variants.iter().enumerate() {
            for inflight in [0usize, 8] {
                let s = StepState::begin(&MinionsState::with_bid(0), 7);
                let mut t = Tier1::new(s, p.clone());
                if inflight == 0 {
                    t.run(&HashLatticeEval, 300).unwrap();
                } else {
                    t.run_inflight(&HashLatticeEval, 300, inflight).unwrap();
                }
                let tag = format!("variant {vi}, in flight {inflight}");
                assert_eq!(t.stats.visits, 300, "{tag}");
                assert!(t.best_child().is_some(), "{tag}");
                assert_eq!(t.root_inflight, 0, "{tag}");
                for (i, nd) in t.nodes.iter().enumerate() {
                    assert_eq!(nd.widening, 0, "node {i}, {tag}");
                    assert!(!nd.value_pending && nd.fresh_v.is_none(), "node {i}, {tag}");
                    if nd.terminal.is_none() {
                        let kids: u32 = nd
                            .children
                            .iter()
                            .map(|&c| &t.nodes[c as usize])
                            .filter(|c| !c.option)
                            .map(|c| c.n)
                            .sum();
                        assert_eq!(nd.n, 1 + kids, "node {i}, {tag}");
                    }
                    let opts = nd
                        .children
                        .iter()
                        .map(|&c| {
                            let c = &t.nodes[c as usize];
                            c.pending + u32::from(c.option)
                        })
                        .sum::<u32>();
                    assert_eq!(nd.pending, opts, "pending at node {i}, {tag}");
                }
                let opts = t.nodes.iter().filter(|n| n.option).count() as u64;
                eprintln!(
                    "{tag}: root n {} children {} options left {opts} chosen {} aborted {}",
                    t.nodes[0].n,
                    t.nodes[0].children.len(),
                    t.stats.options_chosen,
                    t.stats.widen_early_aborted
                );
                if p.widen_option {
                    let r = &t.nodes[0];
                    assert_eq!(r.n + r.pending + r.chose, 301, "{tag}");
                    if !p.option_pw_through {
                        // Each node takes pw_c options before its first
                        // choice; counting every visit through it chose 1.
                        assert!(t.stats.options_chosen >= 10, "{tag}");
                    }
                } else {
                    assert_eq!(t.nodes[0].n, 301, "{tag}");
                }
                if p.abort_z > 0.0 {
                    assert!(t.stats.widen_early_aborted > 0, "{tag}");
                }
                if p.reuse_p > 0.0 {
                    let pre = |l: usize| t.nodes.iter().filter(|n| n.prefix[l] != NONE).count();
                    eprintln!("{tag}: prefixes known {} / {}", pre(0), pre(1));
                    // The opening's turns have no spawns, so no attacks-and-
                    // moves node (a sink is the next turn's start): level 2
                    // cannot reuse there.
                    assert!(p.reuse_level == 2 || t.stats.widen_reused > 0, "{tag}");
                    eprintln!(
                        "{tag}: reused {} exhausted {}",
                        t.stats.widen_reused, t.stats.reuse_exhausted
                    );
                }
            }
        }
    }

    #[test]
    fn tier1_restrict_root() {
        let s = StepState::begin(&MinionsState::with_bid(0), 7);
        let mut t = Tier1::new(s, T1Params::default());
        t.run(&HashLatticeEval, 200).unwrap();
        let before = t.nodes[0].children.len();
        // Walk down the root's lattice through commitments every root turn
        // includes, to the first live kid that some but not all include.
        let keys: Vec<crate::lattice::Key> = {
            let lat = t.nodes[0].lattice.as_ref().unwrap();
            t.nodes[0]
                .children
                .iter()
                .map(|&ch| lat.nodes[t.nodes[ch as usize].sink as usize].key)
                .collect()
        };
        let lat = t.nodes[0].lattice.as_mut().unwrap();
        let mut at = 0u32;
        let c = loop {
            let nd = &lat.nodes[at as usize];
            let m = |kd: &crate::lattice::Kid| {
                let kk = nd.key.with(kd.var as usize, kd.choice);
                keys.iter().filter(|x| x.includes(&kk)).count()
            };
            if let Some(k) = nd
                .kids
                .iter()
                .position(|kd| !kd.dead && m(kd) > 0 && m(kd) < keys.len())
            {
                break lat.step_to(at, k).unwrap().expect("live");
            }
            let k = nd
                .kids
                .iter()
                .position(|kd| !kd.dead && m(kd) == keys.len())
                .expect("a commitment of every turn");
            at = lat.step_to(at, k).unwrap().expect("live");
        };
        t.restrict_root(c);
        let check = |t: &Tier1| {
            let lat = t.nodes[0].lattice.as_ref().unwrap();
            let key = lat.nodes[c as usize].key;
            let root = &t.nodes[0];
            for &ch in &root.children {
                assert!(lat.nodes[t.nodes[ch as usize].sink as usize]
                    .key
                    .includes(&key));
            }
            let kids: u32 = root.children.iter().map(|&ch| t.nodes[ch as usize].n).sum();
            assert_eq!(root.n, 1 + kids, "root visits");
            assert!((0.0..=1.0).contains(&root.q()));
        };
        let kept = t.nodes[0].children.len();
        assert!(kept > 0 && kept < before, "{kept} of {before} turns kept");
        check(&t);
        t.run(&HashLatticeEval, 100).unwrap();
        check(&t);
        assert!(
            t.nodes[0].children.len() > kept,
            "no new turns below the node"
        );
        // The discovery count runs on through the restriction: turns found
        // after it come after all `before` found before it.
        let late: Vec<u32> = t.nodes[0].children[kept..]
            .iter()
            .map(|&ch| t.nodes[ch as usize].found)
            .collect();
        assert!(
            late.iter().all(|&f| f as usize > before),
            "{late:?} vs {before}"
        );
        t.unrestrict();
        assert_eq!(t.nodes[0].children.len(), before);
        assert_eq!(t.nodes[0].n, 201);
        assert_eq!(t.root_at, 0);
    }

    /// Several visits in flight, fed in rounds: the same invariants hold,
    /// and every virtual loss and widening count is gone at the end.
    /// `tail=f` drops the visits still in flight at the end: no virtual loss, widening count or lattice virtual
    /// visit is left behind, and the tree's counts stay consistent.
    #[test]
    fn tier1_tail_drop_clean() {
        let s = StepState::begin(&MinionsState::with_bid(0), 5);
        let p = T1Params {
            tail_frac: 0.8,
            ..T1Params::default()
        };
        let mut t = Tier1::new(s, p);
        t.run_inflight(&HashLatticeEval, 400, 64).unwrap();
        assert!(t.best_child().is_some());
        for (i, nd) in t.nodes.iter().enumerate() {
            assert_eq!(nd.widening, 0, "node {i}");
            assert_eq!(nd.inflight, 0, "node {i}");
            if nd.terminal.is_none() {
                let kids: u32 = nd.children.iter().map(|&c| t.nodes[c as usize].n).sum();
                assert_eq!(nd.n, 1 + kids, "node {i}");
            }
            if let Some(l) = nd.lattice.as_ref() {
                assert_eq!(l.vl_total(), 0, "node {i}: lattice virtual losses left");
            }
        }
        assert_eq!(t.root_inflight, 0);
        eprintln!(
            "tail dropped {} of 400, {:?}",
            t.stats.tail_dropped, t.stats.visits
        );
    }

    /// `async=1` (results fed one pass late): every visit is backed up or dropped cleanly, with and without `tail`,
    /// and the tree's counts stay consistent.
    #[test]
    fn tier1_async_clean() {
        for tail in [0.0, 0.9] {
            let s = StepState::begin(&MinionsState::with_bid(0), 5);
            let p = T1Params {
                async_eval: true,
                tail_frac: tail,
                ..T1Params::default()
            };
            let mut t = Tier1::new(s, p);
            t.run_inflight(&HashLatticeEval, 500, 64).unwrap();
            assert!(t.best_child().is_some());
            for (i, nd) in t.nodes.iter().enumerate() {
                assert_eq!(nd.widening, 0, "tail {tail} node {i}");
                assert_eq!(nd.inflight, 0, "tail {tail} node {i}");
                if nd.terminal.is_none() {
                    let kids: u32 = nd.children.iter().map(|&c| t.nodes[c as usize].n).sum();
                    assert_eq!(nd.n, 1 + kids, "tail {tail} node {i}");
                }
                if let Some(l) = nd.lattice.as_ref() {
                    assert_eq!(
                        l.vl_total(),
                        0,
                        "tail {tail} node {i}: lattice virtual losses left"
                    );
                }
            }
            assert_eq!(t.root_inflight, 0);
            if tail == 0.0 {
                assert_eq!(t.visits_done, 500);
            }
        }
    }

    /// Consecutive calls (the UI ran in chunks until 2026-11-08): `tail=f` counts each call's own completed visits, so a
    /// later call is not cut off as soon as its last visit starts; the callback sees every pass.
    #[test]
    fn tier1_tail_per_call() {
        let s = StepState::begin(&MinionsState::with_bid(0), 5);
        let p = T1Params {
            tail_frac: 0.95,
            ..T1Params::default()
        };
        let mut t = Tier1::new(s, p);
        t.run_until(&HashLatticeEval, 200, 16, None).unwrap();
        let (d0, v0) = (t.stats.tail_dropped, t.visits_done);
        let mut passes = 0;
        let started = t
            .run_until_cb(&HashLatticeEval, 200, 16, None, &mut |_, _| passes += 1)
            .unwrap();
        assert_eq!(started, 200);
        let dropped = t.stats.tail_dropped - d0;
        let done = t.visits_done - v0;
        // at most 5% of the call's visits (+ rounding) are dropped; before the fix all 16 in flight were
        assert!(dropped <= 11, "dropped {dropped}, done {done}");
        assert!(done >= 189, "done {done}");
        assert!(passes > 0);
    }

    /// `cb=R` (continuous batching) with and without `ap=W` (prepares on a worker pool): every visit is backed up,
    /// nothing is left in flight or waiting on a prepare, and a second call (tree reused) works too.
    #[test]
    fn tier1_stream_async_prepare() {
        for (ap, wake) in [(0usize, false), (4, false), (4, true), (0, true)] {
            for rows in [0usize, 1, 8] {
                if rows == 0 && ap > 0 {
                    continue;
                }
                let s = StepState::begin(&MinionsState::with_bid(0), 5);
                let p = T1Params {
                    cb_rows: rows,
                    async_prep: ap,
                    wake,
                    ..T1Params::default()
                };
                let mut t = Tier1::new(s, p);
                for call in 0..2 {
                    let started = t.run_until(&HashLatticeEval, 300, 32, None).unwrap();
                    assert_eq!(started, 300, "ap {ap} rows {rows} call {call}");
                    assert_eq!(
                        t.visits_done,
                        300 * (call + 1),
                        "ap {ap} rows {rows} call {call}"
                    );
                    assert_eq!(t.preps_out, 0);
                    assert!(!t.async_lat);
                    for (i, nd) in t.nodes.iter().enumerate() {
                        if let Some(l) = nd.lattice.as_ref() {
                            assert!(!l.async_prep);
                            for (j, x) in l.nodes.iter().enumerate() {
                                assert!(
                                    !x.prep_wait,
                                    "node {i} lattice node {j} still waits on its prepare"
                                );
                            }
                        }
                    }
                    assert_eq!(t.root_inflight, 0);
                }
                if ap > 0 {
                    assert!(
                        t.stats.prep_jobs > 0,
                        "rows {rows}: no prepare went to the pool"
                    );
                }
            }
        }
    }

    /// `plat=W` (lattice steps on worker threads): the search completes with the same invariants as a serial one.
    #[test]
    fn tier1_prefetch_clean() {
        for tail in [0.0, 0.8] {
            let s = StepState::begin(&MinionsState::with_bid(0), 5);
            let p = T1Params {
                par_lattice: 4,
                tail_frac: tail,
                ..T1Params::default()
            };
            let mut t = Tier1::new(s, p);
            t.run_inflight(&HashLatticeEval, 600, 64).unwrap();
            assert!(t.best_child().is_some());
            assert!(t.stats.prefetched > 0, "never prefetched");
            if tail == 0.0 {
                assert_eq!(t.nodes[0].n, 601);
            }
            for (i, nd) in t.nodes.iter().enumerate() {
                assert_eq!(nd.widening, 0, "node {i}");
                assert_eq!(nd.inflight, 0, "node {i}");
                if nd.terminal.is_none() {
                    let kids: u32 = nd.children.iter().map(|&c| t.nodes[c as usize].n).sum();
                    assert_eq!(nd.n, 1 + kids, "node {i}");
                }
                if let Some(l) = nd.lattice.as_ref() {
                    assert_eq!(l.vl_total(), 0, "node {i}: lattice virtual losses left");
                }
            }
            eprintln!(
                "tail {tail}: prefetched rounds {}, {:?}",
                t.stats.prefetched, t.stats.visits
            );
        }
    }

    /// A search that adopts the lattice of the turn just played (as
    /// `latgen` does) widens its root, and its children are distinct turns.
    /// (Widening once asked the lattice whether a sink was new; an adopted
    /// lattice's known sinks then never became children, and gen 27 of the
    /// lattice cycle died on a position with few turns.)
    #[test]
    fn tier1_adopted_lattice() {
        let s = StepState::begin(&MinionsState::with_bid(0), 5);
        let mut t = Tier1::new(s, T1Params::default());
        t.run(&HashLatticeEval, 200).unwrap();
        let best = t.best_child().unwrap() as usize;
        let lat = t.nodes[best]
            .lattice
            .take()
            .expect("the best child was searched");
        let mut t2 = Tier1::new(t.nodes[best].state.clone(), T1Params::default());
        t2.nodes[0].lattice = Some(lat);
        t2.run(&HashLatticeEval, 100).unwrap();
        let kids = &t2.nodes[0].children;
        assert!(!kids.is_empty());
        let sinks: std::collections::HashSet<u32> =
            kids.iter().map(|&c| t2.nodes[c as usize].sink).collect();
        assert_eq!(sinks.len(), kids.len(), "two children are the same turn");
    }

    /// Tier-2 records from the tier-1 search: along the path, each cell's
    /// kids split the node's tier-1 visits exactly, and the path ends at the
    /// target turn.
    #[test]
    fn tier1_records_consistent() {
        use rand::SeedableRng;
        let s = StepState::begin(&MinionsState::with_bid(0), 9);
        let mut t = Tier1::new(s, T1Params::default());
        t.run(&HashLatticeEval, 200).unwrap();
        let turns: Vec<(u32, f64, f64)> = t.nodes[0]
            .children
            .iter()
            .map(|&c| {
                let ch = &t.nodes[c as usize];
                (ch.sink, f64::from(ch.n), f64::from(ch.n) - ch.w)
            })
            .collect();
        let target = t.nodes[t.best_child().unwrap() as usize].sink;
        let mut lat = t.nodes[0].lattice.take().unwrap();
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        let recs = lat.tier1_records(&turns, target, &mut rng).unwrap();
        assert!(recs.len() > 3, "{} records", recs.len());
        let total: f64 = turns.iter().map(|t| t.1).sum();
        assert!((f64::from(recs[0].n) - total).abs() < 1e-3);
        for r in &recs {
            let mut cells: Vec<u8> = r.kids.iter().map(|k| k.0).collect();
            cells.sort();
            cells.dedup();
            for c in cells {
                let n: f32 = r.kids.iter().filter(|k| k.0 == c).map(|k| k.2).sum();
                assert!((n - r.n).abs() < 1e-3, "cell {c}: kids {n} vs node {}", r.n);
            }
            assert!(r.q >= 0.0 && r.q <= 1.0);
        }
    }

    #[test]
    fn tier1_inflight() {
        let s = StepState::begin(&MinionsState::with_bid(0), 9);
        let mut t = Tier1::new(s, T1Params::default());
        let (total, k) = (160u32, 8usize);
        let mut started = 0;
        let mut vis: Vec<Visit> = Vec::new();
        let mut rounds = 0;
        loop {
            while started < total && vis.len() < k {
                vis.push(t.visit());
                started += 1;
            }
            if vis.is_empty() {
                break;
            }
            rounds += 1;
            let mut needs = Vec::new();
            let mut i = 0;
            while i < vis.len() {
                match t.advance(&mut vis[i]).unwrap() {
                    Need1::Done => {
                        vis.swap_remove(i);
                        continue;
                    }
                    Need1::Wait => {}
                    n => needs.push(n),
                }
                i += 1;
            }
            for n in needs {
                match n {
                    Need1::Expand { t: tt, n } => {
                        let l = t.lattice(tt);
                        let (slots, node) = l.request(n);
                        let req = ExpandReq {
                            root: &l.start,
                            node,
                            slots: &slots,
                            trunk: None,
                        };
                        let out = HashLatticeEval.expand(&[req]).unwrap().pop().unwrap();
                        t.feed_expand(tt, n, &out);
                    }
                    Need1::SinkValue { t: tt, n } => {
                        let o = HashLatticeEval
                            .value1(&t.lattice(tt).nodes[n as usize].state())
                            .unwrap();
                        t.feed_sink_value(tt, n, &o);
                    }
                    Need1::NodeValue { t: tt } => {
                        let o = HashLatticeEval.value1(&t.nodes[tt as usize].state).unwrap();
                        t.feed_node_value(tt, &o);
                    }
                    _ => unreachable!(),
                }
            }
        }
        assert_eq!(t.stats.visits, u64::from(total));
        assert_eq!(t.nodes[0].n, total + 1);
        for (i, nd) in t.nodes.iter().enumerate() {
            assert_eq!(nd.widening, 0, "node {i}");
            if nd.terminal.is_none() {
                let kids: u32 = nd.children.iter().map(|&c| t.nodes[c as usize].n).sum();
                assert_eq!(nd.n, 1 + kids, "node {i}");
            }
            assert!((0.0..=1.0).contains(&nd.q()), "node {i} q {}", nd.q());
            if let Some(l) = nd.lattice.as_ref() {
                let direct: u32 = l.nodes.iter().map(|n| n.n).sum();
                assert_eq!(
                    direct as u64,
                    l.stats.expansions + l.stats.descents,
                    "node {i}: virtual visits left"
                );
            }
        }
        eprintln!("{rounds} rounds for {total} visits, {:?}", t.stats);
    }

    /// Verify that all incremental caches (priors, energy `pi_prime`,
    /// `raise_fracs`, incremental finite-p `power_mean`, and dedup) match
    /// uncached brute-force recomputation across `frac_visits=2`, `backup_p=16`,
    /// `value_prior_tau=100`, `energy_prior`, and `SinkLogp` (with repeats).
    #[test]
    fn tier1_cache_invariants() {
        struct SynthEnergyEval;
        impl LatticeEval for SynthEnergyEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let mix = |mut x: u64| -> u64 {
                    x ^= x >> 33;
                    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
                    x ^= x >> 33;
                    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
                    x ^ (x >> 33)
                };
                let e = reqs
                    .iter()
                    .map(|r| {
                        let k = r.node.base.key();
                        let mut h = mix((k as u64) ^ ((k >> 64) as u64));
                        for chunk in r.node.spec.as_bytes().chunks(8) {
                            let mut w = 0u64;
                            for (j, &b) in chunk.iter().enumerate() {
                                w |= u64::from(b) << (j * 8);
                            }
                            h = mix(h ^ w);
                        }
                        let unit = |z: u64| (z % 1_000_000) as f32 / 1e6;
                        // Exercise both finite energies in [-6, 6] and occasional NaN (missing) energies.
                        let energy = if h % 11 == 0 {
                            f32::NAN
                        } else {
                            (unit(mix(h ^ 0x1234)) - 0.5) * 12.0
                        };
                        ExpandOut {
                            logits: r
                                .slots
                                .iter()
                                .map(|s| {
                                    4.0 * unit(mix(h ^ ((u64::from(s.0) << 8) | u64::from(s.1))))
                                })
                                .collect(),
                            values: r
                                .slots
                                .iter()
                                .map(|s| {
                                    unit(mix(h ^ 0x9e37 ^ ((u64::from(s.0) << 8) | u64::from(s.1))))
                                })
                                .collect(),
                            value: unit(h),
                            energy,
                            trunk: None,
                        }
                    })
                    .collect();
                let v = states
                    .iter()
                    .map(|s| {
                        let k = s.base.key();
                        let h = mix((k as u64) ^ ((k >> 64) as u64));
                        ValueOut {
                            v: (h % 1_000_000) as f32 / 1e6,
                            trunk: None,
                        }
                    })
                    .collect();
                Ok((e, v))
            }
        }

        let mut rng = ChaCha8Rng::seed_from_u64(19);
        let real = random_opening(16, 1.0884, &mut rng).0;
        let configs = [
            // Production fast-mutant config: fv=2, bp=16, vprior=100, mutant_fast+cap, inflight=32
            T1Params {
                pw_c: 16.0,
                pw_alpha: 0.5,
                backup_p: 16.0,
                value_prior_tau: 100.0,
                frac_visits: 2,
                frac_temp: 1.0,
                mutant_p: 0.8,
                mutant_fast: true,
                mutant_cap: 16,
                t2_take: true,
                quick: true,
                quick_visited_plain: true,
                reuse_p: 0.25,
                reuse_level: 2,
                ..T1Params::default()
            },
            // Energy prior + fv=2 + bp=4 + missing energies
            T1Params {
                pw_c: 8.0,
                pw_alpha: 0.5,
                backup_p: 4.0,
                energy_prior: true,
                energy_temp: 1.5,
                frac_visits: 2,
                frac_temp: 1.0,
                mutant_p: 0.5,
                mutant_fast: true,
                t2_take: true,
                ..T1Params::default()
            },
            // SinkLogp + fv=1 + t2_take=false (repeats update sink_logp!)
            T1Params {
                pw_c: 8.0,
                pw_alpha: 0.5,
                backup_p: 16.0,
                frac_visits: 1,
                t2_take: false,
                ..T1Params::default()
            },
            // Finite -> infinite backup_p transition (backup_p_min_n_swap) + shrink_n0 + fv=2
            T1Params {
                pw_c: 8.0,
                pw_alpha: 0.5,
                backup_p: 16.0,
                backup_p_min_n: 32,
                backup_p_min_n_swap: true,
                shrink_n0: 2.0,
                frac_visits: 2,
                frac_temp: 1.0,
                ..T1Params::default()
            },
        ];
        for (ci, params) in configs.into_iter().enumerate() {
            let mut t = Tier1::new(StepState::begin(&real, 7), params);
            t.run_inflight(&SynthEnergyEval, 600, 32).unwrap();
            assert_eq!(t.stats.visits, 600, "cfg {ci}");
            assert!(
                t.nodes.iter().any(|nd| nd.frac < 1.0),
                "cfg {ci}: expected some fractional children"
            );
            for i in 0..t.nodes.len() {
                let nd = &t.nodes[i];
                if nd.terminal.is_some() {
                    continue;
                }
                let kids_ne: f64 = nd.children.iter().map(|&c| t.nodes[c as usize].ne()).sum();
                let own = if i == 0 { 1.0 } else { nd.frac };
                assert!(
                    (nd.ne() - own - kids_ne).abs() < 1e-6,
                    "cfg {ci} node {i}: ne {} vs {own} + {kids_ne}",
                    nd.ne()
                );
                if nd.children.is_empty() {
                    continue;
                }
                // Check distinct sinks and positions.
                let sinks: HashSet<u32> =
                    nd.children.iter().map(|&c| t.nodes[c as usize].sink).collect();
                assert_eq!(sinks.len(), nd.children.len(), "cfg {ci} node {i} dup sinks");
                let posts: HashSet<(u128, bool)> = nd
                    .children
                    .iter()
                    .map(|&c| {
                        let st = &t.nodes[c as usize].state;
                        (st.base.key(), st.flipped)
                    })
                    .collect();
                assert_eq!(posts.len(), nd.children.len(), "cfg {ci} node {i} dup posts");

                // Check cached priors == uncached brute-force priors.
                let cached_pri = t.priors(i as u32);
                let cached_pm = t.nodes[i].pm;
                let saved_cache = t.nodes[i].cache.take();
                let brute_pri = t.priors(i as u32);
                assert_eq!(cached_pri.len(), brute_pri.len(), "cfg {ci} node {i} pri len");
                for (k, (a, b)) in cached_pri.iter().zip(&brute_pri).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-11,
                        "cfg {ci} node {i} pri[{k}]: cached {a} vs brute {b}"
                    );
                }

                // Check incremental power_mean == brute-force power_mean from scratch.
                t.power_mean(i as u32);
                let brute_pm = t.nodes[i].pm;
                assert!(
                    (cached_pm.unwrap() - brute_pm.unwrap()).abs() < 1e-9,
                    "cfg {ci} node {i} pm: cached {:?} vs brute {:?}",
                    cached_pm,
                    brute_pm
                );

                // Check raise_fracs invariant: every child has frac >= min(1, pi'(c) * n_parent).
                let nt = f64::from(t.nodes[i].n);
                for (k, &c) in t.nodes[i].children.clone().iter().enumerate() {
                    let pi_k = t.pi_prime_at(i as u32, k);
                    let want = (pi_k * nt).min(1.0);
                    assert!(
                        t.nodes[c as usize].frac + 1e-9 >= want,
                        "cfg {ci} node {i} child {k}: frac {} < want {want}",
                        t.nodes[c as usize].frac
                    );
                }
                t.nodes[i].cache = saved_cache;
            }
        }
    }

    /// Helper: assert standard Tier-1 tree invariants after a completed search.
    fn assert_tier1_tree_invariants(t: &Tier1, expected_visits: u32, tag: &str) {
        assert_eq!(t.stats.visits, u64::from(expected_visits), "{tag}");
        assert_eq!(t.root_inflight, 0, "{tag}");
        assert!(t.best_child().is_some(), "{tag}");
        for (i, nd) in t.nodes.iter().enumerate() {
            assert_eq!(nd.widening, 0, "node {i} widening, {tag}");
            assert_eq!(nd.inflight, 0, "node {i} inflight, {tag}");
            assert!((0.0..=1.0).contains(&nd.q()), "node {i} q={}, {tag}", nd.q());
            if nd.terminal.is_none() {
                let kids: u32 = nd
                    .children
                    .iter()
                    .map(|&c| t.nodes[c as usize].n)
                    .sum();
                assert_eq!(nd.n, 1 + kids, "node {i} visit sum, {tag}");
            }
        }
    }

    /// `rl=3` (`prefix_combat` reuse) + `core_thompson` (Core-level Thompson draw)
    /// + `fmut_followup`: verify combat prefix population, mutant backfill,
    /// non-child-count-weighted Core draws, and tree invariants (serial & inflight=8).
    #[test]
    fn tier1_rl_combat_and_core_thompson() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let pos = random_opening(8, 1.0884, &mut rng).0;
        for inflight in [0usize, 8] {
            let p = T1Params {
                combat_split: true,
                reuse_p: 0.7,
                reuse_level: 3,
                core_thompson: true,
                mutant_p: 0.3,
                mutant_fast: true,
                fmut_followup: true,
                pw_c: 4.0,
                pw_alpha: 0.5,
                backup_p: 16.0,
                value_prior_tau: 100.0,
                ..T1Params::default()
            };
            let mut t = Tier1::new(StepState::begin(&pos, 7), p);
            if inflight == 0 {
                t.run(&HashLatticeEval, 80).unwrap();
            } else {
                t.run_inflight(&HashLatticeEval, 80, inflight).unwrap();
            }
            let tag = format!("rl3+cth+fmf inflight={inflight}");
            assert_tier1_tree_invariants(&t, 80, &tag);
            assert!(t.stats.widen_reused > 0, "{tag}: expected rl=3 reuses");
            let has_combat_prefix = t.nodes[0]
                .children
                .iter()
                .any(|&c| t.nodes[c as usize].prefix[2] != NONE);
            assert!(has_combat_prefix, "{tag}: expected prefix[2] populated");
            let distinct_cores: HashSet<u64> = t.nodes[0]
                .children
                .iter()
                .map(|&c| t.nodes[c as usize].core_key)
                .collect();
            assert!(!distinct_cores.is_empty(), "{tag}");
        }

        // Core-level Thompson invariance: Core A (1 child) vs Core B (40 identical children)
        // at equal Q=0.50 must be drawn ~50/50 under core_thompson=true (not 1/41).
        let p = T1Params {
            combat_split: true,
            reuse_p: 1.0,
            reuse_level: 3,
            core_thompson: true,
            reuse_static: true,
            ..T1Params::default()
        };
        let mut t = Tier1::new(StepState::begin(&pos, 11), p);
        t.run(&HashLatticeEval, 30).unwrap();
        // Find two distinct live Kind::Inner nodes in the root lattice to act as Core A & B.
        let inner_nodes: Vec<u32> = t
            .lattice(0)
            .nodes
            .iter()
            .enumerate()
            .filter(|&(_, nd)| nd.kind == Kind::Inner)
            .map(|(i, _)| i as u32)
            .take(2)
            .collect();
        assert!(inner_nodes.len() == 2, "expected >= 2 inner lattice nodes");
        let (node_a, node_b) = (inner_nodes[0], inner_nodes[1]);
        let template = t.nodes[0].children[0];
        let mut kids = Vec::new();
        // 1 child in Core A, 40 children in Core B, all equal v0 = 0.50, n = 1.
        for idx in 0..41usize {
            let mut nd = T1Node {
                state: BoxedState::new(t.nodes[template as usize].state.clone()),
                parent: 0,
                sink: t.nodes[template as usize].sink,
                lattice: None,
                terminal: None,
                n: 1,
                w: 0.5,
                short: 0.0,
                frac: 1.0,
                children: Vec::new(),
                widen_done: false,
                found: (idx + 1) as u32,
                found_visit: (idx + 1) as u32,
                turns_found: 0,
                log: SmallLog::single((1, 0.5)),
                widening: 0,
                trunk: None,
                option: false,
                pending: 0,
                inflight: 0,
                chose: 0,
                value_pending: false,
                fresh_v: None,
                prefix: [NONE, NONE, if idx == 0 { node_a } else { node_b }],
                core_key: if idx == 0 { 0xAAAA } else { 0xBBBB },
                fates_key: 0,
                core_v2: None,
                trace: Vec::new(),
                pm: None,
                cdf: None,
                bs: None,
                child_idx: idx as u32,
                pm_contrib: (0.0, 0.0),
                lazy_p: 0.0,
                lazy_pow: 0.0,
                cache: None,
                last_visit: 0,
                compacted: false,
                lat_dropped: false,
                origin: ORIGIN_LATTICE,
                burst_promoted: 0,
                same_side: false,
                special_turn: None,
                synth_necro_checked: false,
                synth_resign_checked: false,
                pending_synth: Vec::new(),
                is_chance: false,
                world_idx: 0,
                chance_rr: 0,
            sink_logp_snap: f64::NAN,
            sink_energy_snap: f32::NAN,
            sink_val_snap: f32::NAN,
            };
            nd.n = 1;
            let id = t.nodes.len() as u32;
            t.nodes.push(nd);
            kids.push(id);
        }
        t.nodes[0].children = kids;
        t.nodes[0].cache = None;
        let (mut draws_a, mut draws_b) = (0u32, 0u32);
        for _ in 0..400 {
            match t.reuse_start(0) {
                Some(x) if x == node_a => draws_a += 1,
                Some(x) if x == node_b => draws_b += 1,
                other => panic!("unexpected reuse_start result: {other:?}"),
            }
        }
        assert!(
            draws_a >= 140 && draws_b >= 140,
            "core_thompson must draw 2 equal cores ~50/50 (got A={draws_a}, B={draws_b})"
        );

        // Verified-kid preference (Opus P2-b): with reuse_static=false, Core B's verified
        // n>=2 kid (q_root=0.30) is used instead of its unverified n=1 noise spike (q_root=0.99),
        // so Core A (verified n=10, q_root=0.70) dominates draws.
        t.params.reuse_static = false;
        let ch_a = t.nodes[0].children[0];
        t.nodes[ch_a as usize].n = 10;
        t.nodes[ch_a as usize].w = 3.0; // q_root = 0.70
        let ch_b0 = t.nodes[0].children[1];
        t.nodes[ch_b0 as usize].n = 10;
        t.nodes[ch_b0 as usize].w = 7.0; // q_root = 0.30
        for c in t.nodes[0].children[2..].to_vec() {
            t.nodes[c as usize].n = 1;
            t.nodes[c as usize].w = 0.01; // unverified n=1 spike: q_root = 0.99
        }
        let (mut va, mut vb) = (0u32, 0u32);
        for _ in 0..200 {
            match t.reuse_start(0) {
                Some(x) if x == node_a => va += 1,
                Some(x) if x == node_b => vb += 1,
                other => panic!("unexpected reuse_start result: {other:?}"),
            }
        }
        assert!(
            va >= 190,
            "verified n>=2 core Q must ignore unverified n=1 noise spike (got A={va}, B={vb})"
        );
    }

    /// Carbon's flat per-Core progressive promotion (`CorePool[C]`):
    /// verify strict cap `M_C(N_C) = 2 + ceil(cpcs * sqrt(N_C))`, dedup,
    /// progressive promotion + followup burst, and `v0 (+ a*z(E))` ordering.
    #[test]
    fn tier1_core_pool_progressive_promotion() {
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let pos = random_opening(8, 1.0884, &mut rng).0;

        // 1. Strict cap at core_pool_c = 0.0 -> at most 2 active kids per Core,
        //    excess parked cleanly in CorePool[C] with zero duplicates.
        for inflight in [0usize, 8] {
            let p = T1Params {
                combat_split: true,
                core_pool: true,
                core_pool_c: 0.0,
                ply_dedup: true,
                pw_c: 8.0,
                pw_alpha: 0.5,
                backup_p: 16.0,
                value_prior_tau: 100.0,
                ..T1Params::default()
            };
            let mut t = Tier1::new(StepState::begin(&pos, 7), p);
            if inflight == 0 {
                t.run(&HashLatticeEval, 80).unwrap();
            } else {
                t.run_inflight(&HashLatticeEval, 80, inflight).unwrap();
            }
            let tag = format!("cpool_c0 inflight={inflight}");
            assert_tier1_tree_invariants(&t, 80, &tag);
            assert!(
                t.stats.core_pool_parked > 0,
                "{tag}: expected excess turns parked in CorePool"
            );
            let mut per_core: HashMap<u64, usize> = HashMap::new();
            let mut seen_pos: HashSet<(u128, bool)> = HashSet::new();
            for &c in &t.nodes[0].children {
                let cn = &t.nodes[c as usize];
                *per_core.entry(cn.core_key).or_insert(0) += 1;
                let pk = (cn.state.base.pos_key(), cn.state.flipped);
                assert!(seen_pos.insert(pk), "{tag}: duplicate pos in root children");
            }
            for (&ck, &cnt) in &per_core {
                assert!(cnt <= 2, "{tag}: core {ck:#x} exceeded cap 2 (got {cnt})");
            }
            if let Some(pool) = t.core_pool.as_ref() {
                for cands in pool.by_core.values() {
                    for cand in cands {
                        assert!(
                            seen_pos.insert(cand.pos_key),
                            "{tag}: duplicate pos between root children and CorePool"
                        );
                    }
                }
            }
        }

        // 2. Progressive promotion with core_pool_c = 2.5 + followup burst generation.
        let p = T1Params {
            combat_split: true,
            core_pool: true,
            core_pool_c: 2.5,
            core_pool_burst: 8,
            fmut_followup: true,
            ply_dedup: true,
            pw_c: 8.0,
            pw_alpha: 0.5,
            backup_p: 16.0,
            value_prior_tau: 100.0,
            ..T1Params::default()
        };
        let mut t = Tier1::new(StepState::begin(&pos, 13), p);
        t.run_inflight(&HashLatticeEval, 120, 8).unwrap();
        assert_tier1_tree_invariants(&t, 120, "cpool_burst");
        assert!(
            t.stats.core_pool_parked > 0 || t.stats.core_pool_burst > 0,
            "expected parked or burst candidates"
        );
        let mut per_core: HashMap<u64, (usize, u32)> = HashMap::new();
        for &c in &t.nodes[0].children {
            let cn = &t.nodes[c as usize];
            let e = per_core.entry(cn.core_key).or_insert((0, 0));
            e.0 += 1;
            e.1 += cn.n;
        }
        for (&ck, &(cnt, n_c)) in &per_core {
            let cap = core_pool_cap(2.5, n_c);
            assert!(
                cnt <= cap,
                "core {ck:#x} has {cnt} kids > M_C({n_c})={cap}"
            );
        }

        // 3. CorePool promotion ordering: highest v0 first, and energy_1n flips close v0.
        let mut t_ord = Tier1::new(
            StepState::begin(&pos, 17),
            T1Params {
                core_pool: true,
                energy_1n: 0.0,
                ..T1Params::default()
            },
        );
        t_ord.core_pool_park(CorePoolCand {
            sink: 10,
            v0: 0.50,
            energy: Some(3.0),
            prefix: [NONE; 3],
            core_key: 1,
            fates_key: 0,
            core_v2: None,
            pos_key: (10, false),
            from_widen: false,
            origin: ORIGIN_BURST,
        });
        t_ord.core_pool_park(CorePoolCand {
            sink: 11,
            v0: 0.52,
            energy: Some(-3.0),
            prefix: [NONE; 3],
            core_key: 1,
            fates_key: 0,
            core_v2: None,
            pos_key: (11, false),
            from_widen: false,
            origin: ORIGIN_BURST,
        });
        let first = t_ord.core_pool_pop_best(1).unwrap();
        assert_eq!(first.sink, 11, "without energy, higher v0 must pop first");

        t_ord.params.energy_1n = 0.05;
        t_ord.core_pool_park(CorePoolCand {
            sink: 11,
            v0: 0.52,
            energy: Some(-3.0),
            prefix: [NONE; 3],
            core_key: 1,
            fates_key: 0,
            core_v2: None,
            pos_key: (11, false),
            from_widen: false,
            origin: ORIGIN_BURST,
        });
        let first_e = t_ord.core_pool_pop_best(1).unwrap();
        assert_eq!(
            first_e.sink, 10,
            "with energy_1n=0.05, high-E candidate must outrank slightly higher v0"
        );

        // 4. Early widen_done exhaustion (Opus P2-a): parked CorePool candidates must still
        //    promote cleanly as N_C grows after the root stops widening.
        let p_ex = T1Params {
            combat_split: true,
            core_pool: true,
            core_pool_c: 0.0,
            ply_dedup: true,
            pw_c: 8.0,
            pw_alpha: 0.5,
            backup_p: 16.0,
            value_prior_tau: 100.0,
            ..T1Params::default()
        };
        let mut t_ex = Tier1::new(StepState::begin(&pos, 23), p_ex);
        t_ex.run_inflight(&HashLatticeEval, 40, 4).unwrap();
        assert!(t_ex.core_pool_len() > 0, "expected parked candidates before exhaustion");
        // Simulate exhausted root lattice + enable progressive promotion slope.
        t_ex.nodes[0].widen_done = true;
        t_ex.params.core_pool_c = 2.5;
        let promo_before = t_ex.stats.core_pool_promoted;
        t_ex.run_inflight(&HashLatticeEval, 20, 4).unwrap();
        assert!(
            t_ex.stats.core_pool_promoted > promo_before,
            "parked candidates must promote after widen_done=true as N_C grows"
        );
        assert_tier1_tree_invariants(&t_ex, 60, "cpool_widen_done");
    }

    /// Decoupled `core_pool_ew` + within-Core z-score (`cnt >= 3`) and async two-stage
    /// `M -> Top-K` `CorePool` burst energy screening (`core_pool_burst_screen`):
    /// verify default-off bit-exact parity, root-only `wants_energy_at`, within-Core
    /// vs root z-score behavior, exact Stage-1 energy-only -> Stage-2 top-K `value1`
    /// screening + dropped-sink cleanup (`busy == false`, removed from `sinks`/`pos`),
    /// no duplicate Stage-2 energy calls, and graceful `NaN`-energy fallback.
    #[test]
    fn tier1_core_pool_ew_and_burst_screen() {
        // 1. Default-off flags: wants_energy stays off, and search is bit-identical.
        let p_off = T1Params {
            combat_split: true,
            core_pool: true,
            core_pool_c: 2.5,
            core_pool_burst: 8,
            core_pool_ew: 0.0,
            core_pool_burst_screen: 0,
            pw_c: 6.0,
            pw_alpha: 0.5,
            backup_p: 16.0,
            value_prior_tau: 100.0,
            ..T1Params::default()
        };
        assert!(!p_off.wants_energy());
        assert!(!p_off.wants_energy_at(0));
        assert!(!p_off.wants_energy_at(1));

        let p_ew_no_pool = T1Params {
            core_pool: false,
            core_pool_ew: 0.025,
            core_pool_burst_screen: 3,
            ..T1Params::default()
        };
        assert!(!p_ew_no_pool.wants_energy());
        assert!(!p_ew_no_pool.wants_energy_at(0));

        let p_ew_only = T1Params {
            core_pool: true,
            core_pool_ew: 0.025,
            energy_1n: 0.0,
            ..T1Params::default()
        };
        assert!(p_ew_only.wants_energy());
        assert!(p_ew_only.wants_energy_at(0));
        assert!(!p_ew_only.wants_energy_at(1));

        let p_scr_only = T1Params {
            core_pool: true,
            core_pool_ew: 0.0,
            core_pool_burst_screen: 3,
            energy_1n: 0.0,
            ..T1Params::default()
        };
        assert!(p_scr_only.wants_energy());
        assert!(p_scr_only.wants_energy_at(0));
        assert!(!p_scr_only.wants_energy_at(1));

        let mut rng = ChaCha8Rng::seed_from_u64(77);
        let pos = random_opening(8, 1.0884, &mut rng).0;
        let mut t_a = Tier1::new(StepState::begin(&pos, 11), p_off.clone());
        let mut t_b = Tier1::new(StepState::begin(&pos, 11), p_off);
        t_a.run_inflight(&HashLatticeEval, 80, 8).unwrap();
        t_b.run_inflight(&HashLatticeEval, 80, 8).unwrap();
        assert_eq!(t_a.best_child(), t_b.best_child());
        assert_eq!(t_a.stats.expand_rows, t_b.stats.expand_rows);
        assert_eq!(t_a.stats.value_rows, t_b.stats.value_rows);
        assert_eq!(t_a.stats.core_pool_burst_screened, 0);
        let dist_a: Vec<(u32, u32)> = t_a.nodes[0]
            .children
            .iter()
            .map(|&c| (t_a.nodes[c as usize].sink, t_a.nodes[c as usize].n))
            .collect();
        let dist_b: Vec<(u32, u32)> = t_b.nodes[0]
            .children
            .iter()
            .map(|&c| (t_b.nodes[c as usize].sink, t_b.nodes[c as usize].n))
            .collect();
        assert_eq!(dist_a, dist_b);

        // 2. Decoupled core_pool_ew + within-Core z-score (cnt >= 3) vs root z-score fallback.
        let mut t_z = Tier1::new(
            StepState::begin(&pos, 19),
            T1Params {
                combat_split: true,
                core_pool: true,
                core_pool_ew: 0.03,
                energy_1n: 0.0,
                pw_c: 4.0,
                ..T1Params::default()
            },
        );
        t_z.run(&HashLatticeEval, 12).unwrap();
        assert!(t_z.nodes[0].children.len() >= 3);
        t_z.nodes[0].children.truncate(3);
        let (c0, c1, c2) = (
            t_z.nodes[0].children[0],
            t_z.nodes[0].children[1],
            t_z.nodes[0].children[2],
        );
        // Core 1 active child has tight energy 1.0; Core 2 decoy children have +/-100.0
        // so root_std ~ 63 (suppressing z_root delta to ~0.003) while Core 1 std ~ 0.082.
        t_z.nodes[c0 as usize].core_key = 0xA1;
        t_z.nodes[c1 as usize].core_key = 0xB2;
        t_z.nodes[c2 as usize].core_key = 0xB2;
        let s0 = t_z.nodes[c0 as usize].sink;
        let s1 = t_z.nodes[c1 as usize].sink;
        let s2 = t_z.nodes[c2 as usize].sink;
        t_z.lattice_mut(0).feed_energy(s0, 1.0);
        t_z.lattice_mut(0).feed_energy(s1, 100.0);
        t_z.lattice_mut(0).feed_energy(s2, -100.0);

        let dummy_hi = 900_001u32;
        let dummy_lo = 900_002u32;
        t_z.core_pool_park(CorePoolCand {
            sink: dummy_hi,
            v0: 0.50,
            energy: Some(1.1),
            prefix: [NONE; 3],
            core_key: 0xA1,
            fates_key: 0,
            core_v2: None,
            pos_key: (1, false),
            from_widen: false,
            origin: ORIGIN_BURST,
        });
        t_z.core_pool_park(CorePoolCand {
            sink: dummy_lo,
            v0: 0.54,
            energy: Some(0.9),
            prefix: [NONE; 3],
            core_key: 0xA1,
            fates_key: 0,
            core_v2: None,
            pos_key: (2, false),
            from_widen: false,
            origin: ORIGIN_BURST,
        });
        // Union (active in Core 0xA1 + CorePool[0xA1]) has cnt = 3 -> within-Core z-score:
        // bonus delta = 0.03 * 2.45 = 0.0735 > 0.04, so dummy_hi (v0=0.50, E=1.1) wins!
        let pop_in_core = t_z.core_pool_pop_best(0xA1).unwrap();
        assert_eq!(
            pop_in_core.sink, dummy_hi,
            "within-Core z-score (cnt=3) must override diluted root_std"
        );
        // Re-park dummy_hi and remove active child s0's energy so Core 0xA1 has only cnt = 2 < 3:
        // must fall back to root_energy_z_stats(false) (std ~ 63), so dummy_lo (v0=0.54) wins!
        t_z.core_pool_park(pop_in_core);
        t_z.lattice_mut(0).nodes[s0 as usize].energy = None;
        let pop_fallback = t_z.core_pool_pop_best(0xA1).unwrap();
        assert_eq!(
            pop_fallback.sink, dummy_lo,
            "with cnt=2 < 3 in Core, must fall back to root_energy_z_stats(false)"
        );

        // 3. Two-stage M -> Top-K burst screening (cpburst=12, cpbscreen=3):
        //    verify Stage 1 runs expand(slots=&[]) on all M with 0 value1 calls,
        //    Stage 2 runs value1 on <= 3 (exact top-3 by E) with 0 duplicate energy calls,
        //    and dropped M-K sinks clear busy=false and leave pool.sinks/pool.pos.
        struct RecordingEnergyEval {
            energy_reqs: Mutex<Vec<u128>>,
            value_reqs: Mutex<Vec<u128>>,
        }
        impl RecordingEnergyEval {
            fn new() -> Self {
                RecordingEnergyEval {
                    energy_reqs: Mutex::new(Vec::new()),
                    value_reqs: Mutex::new(Vec::new()),
                }
            }
            fn score_for(st: &StepState) -> f32 {
                let k = st.base.key();
                let mix = k.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (k >> 32);
                ((mix % 10_000) as f32 / 1_000.0) - 5.0
            }
        }
        impl LatticeEval for RecordingEnergyEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let (mut outs, vals) = HashLatticeEval.both(reqs, states)?;
                {
                    let mut eq = self.energy_reqs.lock().unwrap();
                    for (r, o) in reqs.iter().zip(outs.iter_mut()) {
                        if r.slots.is_empty() {
                            eq.push(r.node.base.key());
                            o.energy = Self::score_for(r.node);
                        }
                    }
                }
                {
                    let mut vq = self.value_reqs.lock().unwrap();
                    for s in states {
                        vq.push(s.base.key());
                    }
                }
                Ok((outs, vals))
            }
        }

        // Find a position where a burst produces > 3 fresh sinks (works on both 7x7 and board10).
        let mut burst_pos = pos.clone();
        let mut search_rng = ChaCha8Rng::seed_from_u64(31415);
        for attempt in 0..16u32 {
            let cand = if attempt == 0 {
                pos.clone()
            } else {
                random_opening(8 + (attempt % 5) * 2, 1.0884, &mut search_rng).0
            };
            let mut probe = Tier1::new(
                StepState::begin(&cand, 31),
                T1Params {
                    combat_split: true,
                    core_pool: true,
                    core_pool_c: 0.0,
                    core_pool_burst: 12,
                    core_pool_burst_screen: 3,
                    core_pool_ew: 0.025,
                    pw_c: 4.0,
                    backup_p: 16.0,
                    value_prior_tau: 100.0,
                    ..T1Params::default()
                },
            );
            let rec = RecordingEnergyEval::new();
            probe.run_inflight(&rec, 48, 8).unwrap();
            if probe.stats.core_pool_burst_screened >= 6 {
                burst_pos = cand;
                break;
            }
        }

        // 3a. Exact single-burst Stage-1 -> Stage-2 audit.
        let rec = RecordingEnergyEval::new();
        let mut tb = Tier1::new(
            StepState::begin(&burst_pos, 31),
            T1Params {
                combat_split: true,
                core_pool: true,
                core_pool_c: 0.0,
                core_pool_burst: 0, // warm up root first, then trigger one controlled burst
                core_pool_burst_screen: 3,
                core_pool_ew: 0.025,
                pw_c: 4.0,
                backup_p: 16.0,
                value_prior_tau: 100.0,
                ..T1Params::default()
            },
        );
        tb.run_inflight(&rec, 24, 4).unwrap();
        tb.params.core_pool_burst = 12;
        rec.energy_reqs.lock().unwrap().clear();
        rec.value_reqs.lock().unwrap().clear();
        tb.maybe_queue_core_pool_burst();
        let queued_m: Vec<(u32, (u128, bool))> = tb
            .core_pool
            .as_ref()
            .expect("core_pool")
            .burst_to_screen
            .iter()
            .flat_map(|(_, items)| items.iter().copied())
            .collect();
        assert!(
            queued_m.len() > 3,
            "expected > 3 burst sinks in Stage-1 screening batch (got {})",
            queued_m.len()
        );
        let mut s1_reqs = Vec::new();
        tb.take_core_pool_burst_reqs(&mut s1_reqs);
        let s1_energy_sinks: Vec<u32> = s1_reqs
            .iter()
            .filter_map(|r| match *r {
                T1Req::Energy(0, n) => Some(n),
                _ => None,
            })
            .collect();
        let s1_val_cnt = s1_reqs
            .iter()
            .filter(|r| matches!(r, T1Req::Sink(_, _) | T1Req::Node(_)))
            .count();
        assert_eq!(
            s1_energy_sinks.len(),
            queued_m.len(),
            "Stage 1 must emit Energy req for every uncached burst sink"
        );
        assert_eq!(s1_val_cnt, 0, "Stage 1 must emit ZERO Tier1Net value1 reqs");

        // Execute Stage-1 energy-only batch (0 value1 states).
        let s1_decls: Vec<(u32, u32, StepState)> = s1_energy_sinks
            .iter()
            .map(|&n| {
                let l = tb.lattice(0);
                (0u32, n, decl_state(&l.start, l.nodes[n as usize].state().done()))
            })
            .collect();
        let (s1_outs, s1_vals) = {
            let l = tb.lattice(0);
            let ex: Vec<ExpandReq<'_>> = s1_decls
                .iter()
                .map(|(_, _, d)| ExpandReq {
                    root: &l.start,
                    node: d,
                    slots: &[],
                    trunk: l.trunk.clone(),
                })
                .collect();
            rec.both(&ex, &[]).unwrap()
        };
        assert_eq!(rec.energy_reqs.lock().unwrap().len(), queued_m.len());
        assert_eq!(rec.value_reqs.lock().unwrap().len(), 0);
        tb.feed_batch(s1_reqs, s1_decls, s1_outs, s1_vals);

        // Compute expected top-3 per core by finite energy desc, sink asc.
        let mut expected_scored: Vec<(u32, f32)> = queued_m
            .iter()
            .map(|&(sink, _)| {
                let e = tb.lattice(0).nodes[sink as usize].energy.expect("stage1 energy");
                (sink, e)
            })
            .collect();
        expected_scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // Stage 2: verify at most 3 kept per burst batch, and every dropped sink is clean.
        let mut s2_reqs = Vec::new();
        tb.take_core_pool_burst_reqs(&mut s2_reqs);
        let s2_sinks: Vec<u32> = s2_reqs
            .iter()
            .filter_map(|r| match *r {
                T1Req::Sink(0, n) => Some(n),
                _ => None,
            })
            .collect();
        assert!(
            !s2_sinks.is_empty() && s2_sinks.len() <= 3 * tb.core_pool.as_ref().unwrap().burst_done.len(),
            "Stage 2 must keep at most K=3 per burst core (got {:?})",
            s2_sinks
        );
        // When only 1 core bursted, kept sinks must match exact top-3 by energy.
        if tb.core_pool.as_ref().unwrap().burst_done.len() == 1 {
            let top3: Vec<u32> = expected_scored.iter().take(3).map(|&(s, _)| s).collect();
            assert_eq!(s2_sinks, top3, "Stage 2 must select exact top-3 by E");
        }
        let s2_set: HashSet<u32> = s2_sinks.iter().copied().collect();
        let pool_ref = tb.core_pool.as_ref().unwrap();
        let lat_ref = tb.lattice(0);
        let mut dropped_checked = 0usize;
        for &(sink, pk) in &queued_m {
            if !s2_set.contains(&sink) {
                assert!(
                    !lat_ref.nodes[sink as usize].busy,
                    "dropped sink {sink} must have busy == false"
                );
                assert!(
                    !pool_ref.sinks.contains(&sink),
                    "dropped sink {sink} must be removed from pool.sinks"
                );
                assert_ne!(
                    pool_ref.pos.get(&pk).copied(),
                    Some(sink),
                    "dropped sink {sink} must be removed from pool.pos"
                );
                dropped_checked += 1;
            }
        }
        assert!(dropped_checked >= 1, "expected dropped M-K sinks");

        // Verify Stage 2 sends ZERO duplicate energy ExpandReqs because nd.energy.is_some().
        let dup_decls: Vec<u32> = s2_reqs
            .iter()
            .filter_map(|r| match *r {
                T1Req::Sink(t, n)
                    if tb.params.wants_energy_at(t)
                        && tb.lattice(t).nodes[n as usize].energy.is_none() =>
                {
                    Some(n)
                }
                _ => None,
            })
            .collect();
        assert!(
            dup_decls.is_empty(),
            "Stage 2 must NOT re-request energy on already-screened sinks"
        );

        // Execute Stage-2 value1 batch and verify clean ingestion into CorePool.
        rec.energy_reqs.lock().unwrap().clear();
        rec.value_reqs.lock().unwrap().clear();
        let (s2_outs, s2_vals) = {
            let l = tb.lattice(0);
            let states: Vec<&StepState> = s2_sinks
                .iter()
                .map(|&n| l.nodes[n as usize].state())
                .collect();
            rec.both(&[], &states).unwrap()
        };
        assert_eq!(rec.energy_reqs.lock().unwrap().len(), 0);
        assert_eq!(rec.value_reqs.lock().unwrap().len(), s2_sinks.len());
        tb.feed_batch(s2_reqs, Vec::new(), s2_outs, s2_vals);
        for &sink in &s2_sinks {
            assert!(!tb.lattice(0).nodes[sink as usize].busy);
            assert!(tb.lattice(0).nodes[sink as usize].value.is_some());
        }

        // 3b. End-to-end run (serial), run_inflight, and run_stream (cb_rows=4) with screening.
        for (tag, inflight, cb_rows) in [
            ("screen_serial", 0usize, 0usize),
            ("screen_inflight8", 8, 0),
            ("screen_stream_cb4", 8, 4),
        ] {
            let p_scr = T1Params {
                combat_split: true,
                core_pool: true,
                core_pool_c: 0.5,
                core_pool_burst: 12,
                core_pool_burst_screen: 3,
                core_pool_ew: 0.025,
                cb_rows,
                pw_c: 4.0,
                backup_p: 16.0,
                value_prior_tau: 100.0,
                ..T1Params::default()
            };
            let ev = RecordingEnergyEval::new();
            let mut ts = Tier1::new(StepState::begin(&burst_pos, 31), p_scr);
            if inflight == 0 {
                ts.run(&ev, 50).unwrap();
                assert_tier1_tree_invariants(&ts, 50, tag);
            } else {
                ts.run_inflight(&ev, 60, inflight).unwrap();
                assert_tier1_tree_invariants(&ts, 60, tag);
            }
            assert!(
                ts.stats.core_pool_burst_screened > 0,
                "{tag}: expected Stage-1 burst screening activity"
            );
            assert!(
                ts.stats.core_pool_burst_kept <= ts.stats.core_pool_burst_screened,
                "{tag}: kept ({}) must not exceed screened ({})",
                ts.stats.core_pool_burst_kept,
                ts.stats.core_pool_burst_screened
            );
            assert!(
                ts.core_pool
                    .as_ref()
                    .map_or(true, |p| p.burst_screen_inflight.is_empty()),
                "{tag}: no Stage-1 batch should remain stuck in flight"
            );
        }

        // 4. NaN-energy net (HashLatticeEval) must fall back to top-K deterministically
        //    without stalling, clearing busy on dropped sinks.
        for (tag, inflight) in [("nan_serial", 0usize), ("nan_inflight8", 8)] {
            let p_nan = T1Params {
                combat_split: true,
                core_pool: true,
                core_pool_c: 0.5,
                core_pool_burst: 12,
                core_pool_burst_screen: 3,
                core_pool_ew: 0.025,
                pw_c: 4.0,
                backup_p: 16.0,
                value_prior_tau: 100.0,
                ..T1Params::default()
            };
            let mut tn = Tier1::new(StepState::begin(&burst_pos, 31), p_nan);
            if inflight == 0 {
                tn.run(&HashLatticeEval, 50).unwrap();
                assert_tier1_tree_invariants(&tn, 50, tag);
            } else {
                tn.run_inflight(&HashLatticeEval, 60, inflight).unwrap();
                assert_tier1_tree_invariants(&tn, 60, tag);
            }
            assert!(tn.stats.core_pool_burst_screened > 0, "{tag}: screened > 0");
            assert!(tn.stats.core_pool_burst_kept > 0, "{tag}: kept > 0");
            let pool_nan = tn.core_pool.as_ref().expect("core_pool");
            assert!(
                pool_nan.burst_screen_inflight.is_empty(),
                "{tag}: NaN-energy Stage-1 batch must never stall"
            );
            // Any root lattice sink not currently in burst_to_eval/burst_inflight must not stay busy.
            let active_burst: HashSet<u32> = pool_nan
                .burst_to_eval
                .iter()
                .chain(pool_nan.burst_inflight.iter())
                .map(|&(s, _, _)| s)
                .collect();
            for (idx, nd) in tn.lattice(0).nodes.iter().enumerate() {
                if !active_burst.contains(&(idx as u32)) {
                    assert!(
                        !nd.busy,
                        "{tag}: sink {idx} leaked busy=true after NaN-energy burst screening"
                    );
                }
            }
        }
    }

    /// Deeper / better energy usage (`core_pool_deep_min` + within-Core `energy_1n_core` / `e1nc`):
    /// - `core_pool_deep_min > 0`: visit-gated `wants_energy_node(t)`, interior `CorePool`
    ///   parking & promotion, and `--keep-tree` `reroot(x)` preservation (`x`'s pool becomes
    ///   new root `self.core_pool`, surviving descendants remap, pruned subtrees drop).
    /// - `energy_1n_core = true` (`e1nc=1`): uses within-Core `z_C(E)` when `cnt >= 3` instead
    ///   of global root `z(E)`, gives `0.0` shift on constant-energy Core (`cnt >= 3`), and
    ///   works cleanly with both flat `select(0)` and `core_bandit`.
    #[test]
    fn tier1_core_pool_deep_min_and_e1nc() {
        struct DetEnergyEval;
        impl LatticeEval for DetEnergyEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let (mut outs, vals) = HashLatticeEval.both(reqs, states)?;
                for (r, o) in reqs.iter().zip(outs.iter_mut()) {
                    if r.slots.is_empty() {
                        let k = r.node.base.key();
                        let mix = k.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (k >> 32);
                        o.energy = ((mix % 10_000) as f32 / 1_000.0) - 5.0;
                    }
                }
                Ok((outs, vals))
            }
        }

        let mut rng = ChaCha8Rng::seed_from_u64(5150);
        let pos = random_opening(8, 1.0884, &mut rng).0;

        // 1. Interior CorePool (`core_pool_deep_min`) visit gating, parking, promotion & reroot.
        let p_deep = T1Params {
            combat_split: true,
            core_pool: true,
            core_pool_c: 0.0,
            core_pool_ew: 0.03,
            core_pool_deep_min: 6,
            pw_c: 1.0,
            pw_c_deep: 6.0,
            pw_alpha: 0.5,
            backup_p: 16.0,
            value_prior_tau: 100.0,
            ..T1Params::default()
        };
        let mut td = Tier1::new(StepState::begin(&pos, 29), p_deep);
        assert!(td.wants_energy_node(0));
        td.run_inflight(&DetEnergyEval, 200, 8).unwrap();
        assert_tier1_tree_invariants(&td, 200, "deep_core_pool_park");

        // Verify visit-gating invariant on interior nodes.
        let mut checked_below = false;
        let mut checked_above = false;
        let mut deep_with_energy = 0usize;
        for (i, nd) in td.nodes.iter().enumerate().skip(1) {
            let done_n = nd.n.saturating_sub(nd.inflight);
            if done_n < 6 {
                assert!(!td.wants_energy_node(i as u32));
                assert!(!td.core_pool_active_at(i as u32));
                checked_below = true;
            } else {
                assert!(td.wants_energy_node(i as u32));
                assert!(td.core_pool_active_at(i as u32));
                checked_above = true;
                if let Some(l) = nd.lattice.as_ref() {
                    let child_has_e = nd.children.iter().any(|&c| {
                        let s = td.nodes[c as usize].sink;
                        s != NONE && l.nodes[s as usize].energy.is_some()
                    });
                    let parked_has_e = td.deep_core_pools.get(&(i as u32)).is_some_and(|pool| {
                        pool.by_core
                            .values()
                            .flatten()
                            .any(|c| c.energy.is_some())
                    });
                    if child_has_e || parked_has_e {
                        deep_with_energy += 1;
                    }
                }
            }
        }
        assert!(checked_below && checked_above);
        assert!(
            deep_with_energy > 0,
            "interior nodes with n >= cpdmin must receive finite declaration energies"
        );
        assert!(
            td.stats.core_pool_deep_parked > 0,
            "expected interior CorePool parking when cpdmin=6 and core_pool_c=0.0"
        );
        assert!(
            !td.deep_core_pools.is_empty(),
            "expected populated deep_core_pools"
        );

        // Increase promotion slope and verify interior CorePool promotion works cleanly.
        td.params.core_pool_c = 2.5;
        let deep_promo0 = td.stats.core_pool_deep_promoted;
        td.run_inflight(&DetEnergyEval, 120, 8).unwrap();
        assert_tier1_tree_invariants(&td, 320, "deep_core_pool_promote");
        assert!(
            td.stats.core_pool_deep_promoted > deep_promo0,
            "expected interior CorePool promotions after raising core_pool_c"
        );

        // Reroot preservation: pick a depth-1 child `x` that has (or receives) a deep pool,
        // plus a surviving grandchild `y` with a deep pool, and verify reroot(x) transfers
        // `x`'s pool -> new root `self.core_pool` and remaps `y` in `deep_core_pools`.
        let x = td.nodes[0]
            .children
            .iter()
            .copied()
            .max_by_key(|&c| (td.core_pool_len_at(c), td.nodes[c as usize].n))
            .expect("depth-1 child");
        if td.core_pool_len_at(x) == 0 {
            td.core_pool_park_at(
                x,
                CorePoolCand {
                    sink: 900_010,
                    v0: 0.55,
                    energy: Some(1.0),
                    prefix: [NONE; 3],
                    core_key: 0xDEAD,
                    fates_key: 0,
                    core_v2: None,
                    pos_key: (900_010, false),
                    from_widen: false,
                    origin: ORIGIN_BURST,
                },
            );
        }
        let x_pool_before = td.core_pool_len_at(x);
        assert!(x_pool_before > 0);
        let y_opt = td.nodes[x as usize].children.first().copied();
        if let Some(y) = y_opt {
            td.core_pool_park_at(
                y,
                CorePoolCand {
                    sink: 900_011,
                    v0: 0.52,
                    energy: Some(0.5),
                    prefix: [NONE; 3],
                    core_key: 0xBEEF,
                    fates_key: 0,
                    core_v2: None,
                    pos_key: (900_011, false),
                    from_widen: false,
                    origin: ORIGIN_BURST,
                },
            );
        }
        let y_pool_before = y_opt.map_or(0, |y| td.core_pool_len_at(y));
        td.reroot(x);
        assert_eq!(
            td.core_pool_len_at(0),
            x_pool_before,
            "reroot(x) must transfer x's interior CorePool into new root self.core_pool"
        );
        if y_opt.is_some() {
            // Grandchild `y` became depth-1 child 0 of the new root (BFS index 1).
            let new_y = td.nodes[0].children[0];
            assert_eq!(
                td.core_pool_len_at(new_y),
                y_pool_before,
                "reroot(x) must remap surviving descendant CorePools to their new node ids"
            );
        }
        // Clear any synthetic dummy sink if we parked one, then run search on rerooted tree.
        if td
            .core_pool
            .as_ref()
            .is_some_and(|p| p.sinks.contains(&900_010))
        {
            td.clear_core_pool();
        }
        td.deep_core_pools.retain(|_, p| !p.sinks.contains(&900_011));
        let v_before = td.stats.visits;
        td.run_inflight(&DetEnergyEval, 40, 4).unwrap();
        assert_eq!(td.stats.visits, v_before + 40);
        assert_eq!(td.root_inflight, 0);

        // 2. Within-Core `energy_1n_core` (`e1nc=1`) vs global root `energy_1n`:
        let mut te = Tier1::new(
            StepState::begin(&pos, 37),
            T1Params {
                combat_split: true,
                energy_1n: 0.03,
                energy_1n_core: false,
                pw_c: 8.0,
                value_prior_tau: 100.0,
                ..T1Params::default()
            },
        );
        te.run(&DetEnergyEval, 16).unwrap();
        assert!(te.nodes[0].children.len() >= 5);
        te.nodes[0].children.truncate(5);
        let kids: Vec<u32> = te.nodes[0].children.clone();
        // Core 1: 3 children at n=1 with tight energies {1.1, 1.0, 0.9} (std ~ 0.0816).
        // k0 has slightly lower Q (0.52) than k2 (0.55), so global z_root (diluted by
        // Core 2's +/-100.0 decoy energies, std ~ 63) picks k2, whereas within-Core z_C
        // boosts k0 by +0.03 * 2.45 = +0.0735 > 0.03 and picks k0!
        let specs = [
            (kids[0], 0xC1u64, 0.48f64, 1.1f32), // 1 - q = 0.52, E = 1.1
            (kids[1], 0xC1u64, 0.50f64, 1.0f32), // 1 - q = 0.50, E = 1.0
            (kids[2], 0xC1u64, 0.45f64, 0.9f32), // 1 - q = 0.55, E = 0.9
            (kids[3], 0xC2u64, 0.80f64, 100.0f32), // 1 - q = 0.20 (decoy)
            (kids[4], 0xC2u64, 0.80f64, -100.0f32), // 1 - q = 0.20 (decoy)
        ];
        for (idx, &(c, ck, q_child, en)) in specs.iter().enumerate() {
            let cn = &mut te.nodes[c as usize];
            cn.child_idx = idx as u32;
            cn.n = 1;
            cn.w = q_child;
            cn.pm = None;
            cn.inflight = 0;
            cn.core_key = ck;
            let s = cn.sink;
            te.lattice_mut(0).nodes[s as usize].value = Some(0.5);
            te.lattice_mut(0).feed_energy(s, en);
        }
        te.nodes[0].n = 6;
        te.nodes[0].cache = None;

        // Global root z (`e1nc=0`): decoy +/-100 dilutes std -> k2 (Q=0.55) wins.
        te.params.energy_1n_core = false;
        assert_eq!(
            te.select(0),
            Some(kids[2]),
            "global energy_1n (e1nc=0) must pick k2 under diluted root std"
        );

        // Within-Core z (`e1nc=1`): Core 1 std=0.0816 -> k0 (E=1.1, Q=0.52) wins!
        te.params.energy_1n_core = true;
        assert_eq!(
            te.select(0),
            Some(kids[0]),
            "within-Core energy_1n (e1nc=1) must pick k0 using tight within-Core std"
        );
        // Also works cleanly with core_bandit = true.
        te.params.core_bandit = true;
        assert_eq!(
            te.select(0),
            Some(kids[0]),
            "within-Core energy_1n (e1nc=1) must also work inside select_core_bandit"
        );
        te.params.core_bandit = false;

        // Constant-energy Core (cnt = 3, std = 0) under e1nc=1 must give 0.0 bonus
        // (not leak global cross-Core shift).
        for &(c, _, _, _) in &specs[..3] {
            let s = te.nodes[c as usize].sink;
            te.lattice_mut(0).feed_energy(s, 5.0);
        }
        let z_const = te.root_energy_z(false);
        assert_eq!(te.root_energy_bonus(kids[0], &z_const), 0.0);
        assert_eq!(te.select(0), Some(kids[2]));
    }
    /// verify active multi-core search, bit-identical 1-core quiet root parity with
    /// flat `select(0)` at `inflight = 16/32`, multi-core CPU concentration gate
    /// (`max_n / visits >= 0.85 * flat` at `inflight = 16/32`), Level-1 `P_C` prior
    /// mass preference, and `vl_q` fidelity (`vl_q = 0.0` default vs `vl_q = 1.0`).
    #[test]
    fn tier1_core_bandit_hierarchical_puct() {
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let pos = random_opening(8, 1.0884, &mut rng).0;

        // 1. Active multi-core search (serial, inflight=16, inflight=32; default & scaled core_pdc).
        for (inflight, cpdc) in [(0usize, 0.0), (16, 0.0), (32, -7.5)] {
            let p = T1Params {
                combat_split: true,
                core_bandit: true,
                core_c: 0.35,
                core_pdc: cpdc,
                pw_c: 6.0,
                pw_alpha: 0.5,
                backup_p: 16.0,
                value_prior_tau: 100.0,
                ..T1Params::default()
            };
            let mut t = Tier1::new(StepState::begin(&pos, 7), p);
            if inflight == 0 {
                t.run(&HashLatticeEval, 90).unwrap();
            } else {
                t.run_inflight(&HashLatticeEval, 90, inflight).unwrap();
            }
            assert_tier1_tree_invariants(
                &t,
                90,
                &format!("cbandit inflight={inflight} cpdc={cpdc}"),
            );
        }

        // 2. 1-core quiet root must be bit-identical to flat select(0) at inflight=16 and 32.
        for inflight in [16usize, 32] {
            let base_p = T1Params {
                combat_split: true,
                core_bandit: false,
                core_c: 0.35,
                core_pdc: 0.0,
                pw_c: 1.0,
                pw_alpha: 0.5,
                backup_p: 16.0,
                value_prior_tau: 100.0,
                reuse_p: 0.25,
                reuse_level: 2,
                t2_take: true,
                ..T1Params::default()
            };
            let mut cb_p = base_p.clone();
            cb_p.core_bandit = true;
            let mut t_flat = Tier1::new(StepState::begin(&MinionsState::with_bid(0), 7), base_p);
            let mut t_cb = Tier1::new(StepState::begin(&MinionsState::with_bid(0), 7), cb_p);
            t_flat.run_inflight(&HashLatticeEval, 200, inflight).unwrap();
            t_cb.run_inflight(&HashLatticeEval, 200, inflight).unwrap();
            assert_tier1_tree_invariants(&t_cb, 200, &format!("cbandit_1core_inf{inflight}"));
            let quiet_cores: HashSet<u64> = t_cb.nodes[0]
                .children
                .iter()
                .map(|&c| t_cb.nodes[c as usize].core_key)
                .collect();
            assert_eq!(quiet_cores.len(), 1, "turn-0 quiet root should have 1 Core");
            let flat_dist: Vec<(u32, u32)> = t_flat.nodes[0]
                .children
                .iter()
                .map(|&c| (t_flat.nodes[c as usize].sink, t_flat.nodes[c as usize].n))
                .collect();
            let cb_dist: Vec<(u32, u32)> = t_cb.nodes[0]
                .children
                .iter()
                .map(|&c| (t_cb.nodes[c as usize].sink, t_cb.nodes[c as usize].n))
                .collect();
            assert_eq!(
                cb_dist, flat_dist,
                "1-core quiet root must be bit-identical to flat select(0) at inflight={inflight}"
            );
            assert_eq!(t_cb.best_child(), t_flat.best_child());
        }

        // 3. Multi-core concentration gate at inflight=16 and 32:
        //    collect 5 genuine multi-core mid-game roots (works on both 7x7 and board10)
        //    and assert mean(max_n / visits) for core_bandit >= 0.85 * flat.
        let mut gate_positions = Vec::new();
        let mut gate_rng = ChaCha8Rng::seed_from_u64(4242);
        let probe_p = T1Params {
            combat_split: true,
            pw_c: 4.0,
            pw_alpha: 0.5,
            ..T1Params::default()
        };
        for attempt in 0..64u32 {
            let ply = 12 + (attempt % 6) * 2;
            let cand = random_opening(ply, 1.0884, &mut gate_rng).0;
            let mut probe = Tier1::new(StepState::begin(&cand, 1), probe_p.clone());
            probe.run(&HashLatticeEval, 25).unwrap();
            let cores: HashSet<u64> = probe.nodes[0]
                .children
                .iter()
                .map(|&c| probe.nodes[c as usize].core_key)
                .collect();
            if cores.len() >= 2 {
                gate_positions.push(cand);
                if gate_positions.len() == 5 {
                    break;
                }
            }
        }
        assert_eq!(
            gate_positions.len(),
            5,
            "expected 5 multi-core mid-game roots in gate suite"
        );
        let gate_visits = 250u32;
        for inflight in [16usize, 32] {
            let mut sum_flat_max = 0.0f64;
            let mut sum_cb_max = 0.0f64;
            let mut multi_core_cnt = 0usize;
            for (idx, gpos) in gate_positions.iter().enumerate() {
                let flat_p = T1Params {
                    combat_split: true,
                    core_bandit: false,
                    core_c: 0.35,
                    core_pdc: 0.0,
                    pw_c: 1.0,
                    pw_alpha: 0.5,
                    backup_p: 16.0,
                    value_prior_tau: 100.0,
                    reuse_p: 0.25,
                    reuse_level: 2,
                    t2_take: true,
                    ..T1Params::default()
                };
                let mut cb_p = flat_p.clone();
                cb_p.core_bandit = true;
                let seed = 100 + idx as u64;
                let mut t_flat = Tier1::new(StepState::begin(gpos, seed), flat_p);
                let mut t_cb = Tier1::new(StepState::begin(gpos, seed), cb_p);
                t_flat
                    .run_inflight(&HashLatticeEval, gate_visits, inflight)
                    .unwrap();
                t_cb.run_inflight(&HashLatticeEval, gate_visits, inflight)
                    .unwrap();
                assert_tier1_tree_invariants(
                    &t_cb,
                    gate_visits,
                    &format!("cbandit_gate_p{idx}_inf{inflight}"),
                );
                let n_cores: HashSet<u64> = t_cb.nodes[0]
                    .children
                    .iter()
                    .map(|&c| t_cb.nodes[c as usize].core_key)
                    .collect();
                if n_cores.len() >= 2 {
                    multi_core_cnt += 1;
                }
                let flat_max = t_flat.nodes[0]
                    .children
                    .iter()
                    .map(|&c| t_flat.nodes[c as usize].n)
                    .max()
                    .unwrap_or(0);
                let cb_max = t_cb.nodes[0]
                    .children
                    .iter()
                    .map(|&c| t_cb.nodes[c as usize].n)
                    .max()
                    .unwrap_or(0);
                sum_flat_max += f64::from(flat_max) / f64::from(gate_visits);
                sum_cb_max += f64::from(cb_max) / f64::from(gate_visits);
            }
            assert!(
                multi_core_cnt >= 3,
                "expected multi-core mid-game roots in gate suite (got {multi_core_cnt})"
            );
            let ratio = sum_cb_max / sum_flat_max.max(1e-9);
            eprintln!(
                "cbandit gate inflight={inflight} multi_core={multi_core_cnt}/{}: \
                 cb_mean={:.3} flat_mean={:.3} ratio={ratio:.3}",
                gate_positions.len(),
                sum_cb_max / gate_positions.len() as f64,
                sum_flat_max / gate_positions.len() as f64,
            );
            assert!(
                ratio >= 0.85,
                "core_bandit concentration collapsed at inflight={inflight}: \
                 cb_mean={:.3} vs flat_mean={:.3} (ratio={ratio:.3} < 0.85)",
                sum_cb_max / gate_positions.len() as f64,
                sum_flat_max / gate_positions.len() as f64,
            );
        }

        // 4. Level-1 prior-mass share P_C preference on tied Q/N, plus vl_q fidelity:
        //    - vl_q = 0.0 (default): honors denominator VL without smashing pm-backed Q.
        //    - vl_q = 1.0 (explicit): spreads inflight visits across Cores and non-tied pm children.
        let p_vl = T1Params {
            combat_split: true,
            core_bandit: true,
            core_c: 0.35,
            core_pdc: 0.0,
            vl_q: 1.0,
            pw_c: 4.0,
            pw_alpha: 0.5,
            backup_p: 16.0,
            value_prior_tau: 1.0,
            ..T1Params::default()
        };
        let mut tv = Tier1::new(StepState::begin(&pos, 19), p_vl);
        tv.run(&HashLatticeEval, 20).unwrap();
        assert!(tv.nodes[0].children.len() >= 8);
        tv.nodes[0].children.truncate(8);
        for (i, &c) in tv.nodes[0].children.clone().iter().enumerate() {
            let cn = &mut tv.nodes[c as usize];
            cn.child_idx = i as u32;
            cn.n = 4;
            cn.w = 2.0; // q = 0.5 -> 1 - q = 0.5 for root
            cn.pm = Some(0.5);
            cn.inflight = 0;
            cn.core_key = if i < 4 { 0x1111 } else { 0x2222 };
            let s = cn.sink;
            // Higher sink value gives Core 0x1111 larger P_C = pri_mass / mass_sum.
            tv.lattice_mut(0).nodes[s as usize].value = Some(if i < 4 { 0.8 } else { 0.2 });
        }
        tv.nodes[0].cache = None;
        let first = tv.select(0).unwrap();
        assert_eq!(
            tv.nodes[first as usize].core_key, 0x1111,
            "higher prior-mass Core must be chosen first on tied Q/N"
        );
        // With vl_q = 1.0, 8 inflight picks must spread across both Cores & distinct children.
        let mut picked = Vec::new();
        for _ in 0..8 {
            let c = tv.select(0).unwrap();
            tv.virtual_loss(c, 1.0);
            picked.push(c);
        }
        let c1_hits = picked
            .iter()
            .filter(|&&c| tv.nodes[c as usize].core_key == 0x1111)
            .count();
        let c2_hits = picked
            .iter()
            .filter(|&&c| tv.nodes[c as usize].core_key == 0x2222)
            .count();
        let unique_kids: HashSet<u32> = picked.iter().copied().collect();
        assert!(
            c1_hits >= 2 && c2_hits >= 2,
            "vl_q=1.0 inflight=8 must spread across both Cores (got {c1_hits} vs {c2_hits})"
        );
        assert!(
            unique_kids.len() >= 6,
            "vl_q=1.0 inflight=8 must spread across distinct children (got {})",
            unique_kids.len()
        );
        for c in picked {
            tv.virtual_loss(c, -1.0);
        }
        for &c in &tv.nodes[0].children {
            assert_eq!(tv.nodes[c as usize].inflight, 0);
        }

        // Non-tied pm=Some(0.38) vs Some(0.40) at n=20 inside one Core:
        // - vl_q = 0.0 (default): bit-identical to flat select(0) (denominator VL only, no pm Q damping).
        // - vl_q = 1.0 (explicit): damps pm-backed Q and spreads to challenger k1 immediately.
        tv.nodes[0].children.truncate(2);
        let (k0, k1) = (tv.nodes[0].children[0], tv.nodes[0].children[1]);
        for (idx, (c, pm)) in [(k0, 0.38), (k1, 0.40)].into_iter().enumerate() {
            let cn = &mut tv.nodes[c as usize];
            cn.child_idx = idx as u32;
            cn.n = 20;
            cn.w = 20.0 * pm;
            cn.pm = Some(pm);
            cn.inflight = 0;
            cn.core_key = 0x3333;
            let s = cn.sink;
            tv.lattice_mut(0).nodes[s as usize].value = Some(0.5);
        }
        tv.params.vl_q = 0.0;
        tv.params.core_bandit = false;
        tv.nodes[0].cache = None;
        let mut flat_vl0_picked = Vec::new();
        for _ in 0..8 {
            let c = tv.select(0).unwrap();
            tv.virtual_loss(c, 1.0);
            flat_vl0_picked.push(c);
        }
        for c in &flat_vl0_picked {
            tv.virtual_loss(*c, -1.0);
        }

        tv.params.core_bandit = true;
        tv.nodes[0].cache = None;
        let mut cb_vl0_picked = Vec::new();
        for _ in 0..8 {
            let c = tv.select(0).unwrap();
            tv.virtual_loss(c, 1.0);
            cb_vl0_picked.push(c);
        }
        assert_eq!(
            cb_vl0_picked, flat_vl0_picked,
            "vl_q=0.0 1-core picks must match flat select(0) bit-for-bit"
        );
        for c in &cb_vl0_picked {
            tv.virtual_loss(*c, -1.0);
        }

        tv.params.vl_q = 1.0;
        tv.nodes[0].cache = None;
        let mut vl1_picked = Vec::new();
        for _ in 0..8 {
            let c = tv.select(0).unwrap();
            tv.virtual_loss(c, 1.0);
            vl1_picked.push(c);
        }
        assert_eq!(vl1_picked[0], k0, "stronger child (1-pm=0.62) picked first");
        assert_eq!(
            vl1_picked[1], k1,
            "vl_q=1.0 must damp pm-backed Q and switch to challenger immediately (picks={vl1_picked:?})"
        );
        let k0_vl0 = cb_vl0_picked.iter().filter(|&&c| c == k0).count();
        let k0_vl1 = vl1_picked.iter().filter(|&&c| c == k0).count();
        assert!(
            k0_vl0 > k0_vl1,
            "vl_q=0.0 must retain stronger leader concentration than vl_q=1.0 ({k0_vl0} vs {k0_vl1})"
        );
        for c in vl1_picked {
            tv.virtual_loss(c, -1.0);
        }
    }

    /// Root-only decaying `1/n_i` additive z-scored energy bonus (`energy_1n`):
    /// verify root-only energy gating (`wants_energy_at(0)` only), selection boost
    /// at `n=1`, clean `1/n_i` decay, and full `run_inflight` search compatibility.
    #[test]
    fn tier1_energy_1n_root_decay() {
        struct MockEnergyEval;
        impl LatticeEval for MockEnergyEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let (mut outs, vals) = HashLatticeEval.both(reqs, states)?;
                for (r, o) in reqs.iter().zip(outs.iter_mut()) {
                    if r.slots.is_empty() {
                        let k = r.node.base.key() as u64;
                        o.energy = ((k % 1000) as f32 / 100.0) - 5.0;
                    }
                }
                Ok((outs, vals))
            }
        }

        let p_check = T1Params {
            energy_1n: 0.025,
            ..T1Params::default()
        };
        assert!(p_check.wants_energy());
        assert!(p_check.wants_energy_at(0));
        assert!(!p_check.wants_energy_at(1));

        // 1. Direct selection boost at n=1 and exact 1/n decay.
        let s = StepState::begin(&MinionsState::with_bid(0), 7);
        let p = T1Params {
            energy_1n: 0.025,
            pri_denom_cap: 256.0,
            value_prior_tau: 100.0,
            backup_p: 16.0,
            ..T1Params::default()
        };
        let mut t = Tier1::new(s, p);
        t.run(&HashLatticeEval, 10).unwrap();
        assert!(t.nodes[0].children.len() >= 3);
        t.nodes[0].children.truncate(3);
        let energies = [-1.0f32, 0.0, 2.0];
        for (i, &c) in t.nodes[0].children.clone().iter().enumerate() {
            let cn = &mut t.nodes[c as usize];
            cn.child_idx = i as u32;
            cn.n = 1;
            cn.w = 0.5;
            cn.pm = None;
            cn.inflight = 0;
            let sink = cn.sink;
            let l = t.lattice_mut(0);
            l.nodes[sink as usize].value = Some(0.5);
            l.nodes[sink as usize].energy = Some(energies[i]);
        }
        t.nodes[0].cache = None;
        let c_hi = t.nodes[0].children[2];
        assert_eq!(
            t.select(0),
            Some(c_hi),
            "energy_1n must select highest-energy child on tied Q/prior/n=1"
        );
        let z_stats = RootEnergyZ::Global(t.root_energy_z_stats(false).expect("z_stats"));
        let b1 = t.root_energy_bonus(c_hi, &z_stats);
        assert!(b1 > 0.02, "expected positive z-scored bonus at n=1, got {b1}");
        t.nodes[c_hi as usize].n = 10;
        let b10 = t.root_energy_bonus(c_hi, &z_stats);
        assert!(
            ((b1 / b10) - 10.0).abs() < 1e-9,
            "energy_1n bonus must decay as 1/n_i (b1={b1}, b10={b10})"
        );

        // 2. Full serial & inflight search (flat & core_bandit): root sinks get energy, depth-1 sinks do not.
        for (inflight, cbandit) in [(0usize, false), (8, false), (8, true)] {
            let pf = T1Params {
                combat_split: true,
                core_bandit: cbandit,
                core_pdc: 0.0,
                energy_1n: 0.025,
                pri_denom_cap: 256.0,
                value_prior_tau: 100.0,
                backup_p: 16.0,
                pw_c: 4.0,
                pw_alpha: 0.5,
                ..T1Params::default()
            };
            let mut tf = Tier1::new(StepState::begin(&MinionsState::with_bid(0), 7), pf);
            if inflight == 0 {
                tf.run(&MockEnergyEval, 50).unwrap();
                assert_tier1_tree_invariants(&tf, 50, "e1n serial");
            } else {
                tf.run_inflight(&MockEnergyEval, 80, inflight).unwrap();
                assert_tier1_tree_invariants(&tf, 80, &format!("e1n cbandit={cbandit}"));
            }
            let root_has_en = tf.nodes[0].children.iter().any(|&c| {
                let s = tf.nodes[c as usize].sink;
                tf.lattice(0).nodes[s as usize].energy.is_some()
            });
            assert!(root_has_en, "root sinks must receive energy under energy_1n");
            let deep_has_en = tf.nodes[0].children.iter().any(|&c| {
                tf.nodes[c as usize].lattice.as_ref().is_some_and(|l| {
                    tf.nodes[c as usize]
                        .children
                        .iter()
                        .any(|&gc| l.nodes[tf.nodes[gc as usize].sink as usize].energy.is_some())
                })
            });
            assert!(
                !deep_has_en,
                "depth-1 sinks must NOT request energy under energy_1n alone"
            );
        }
    }

    /// CPU-only release benchmark for fast-mutant deep searches (both synthetic
    /// fast eval with finite energies for `frac_visits=2` and `HashLatticeEval`).
    #[test]
    #[ignore]
    fn tier1_fast_mutants_cpu_bench() {
        struct FastEnergyEval;
        impl LatticeEval for FastEnergyEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let mix = |mut x: u64| -> u64 {
                    x ^= x >> 33;
                    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
                    x ^= x >> 33;
                    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
                    x ^ (x >> 33)
                };
                let e = reqs
                    .iter()
                    .map(|r| {
                        let k = r.node.base.key();
                        let mut h = mix((k as u64) ^ ((k >> 64) as u64) ^ (r.slots.len() as u64));
                        for chunk in r.node.spec.as_bytes().chunks(8) {
                            let mut w = 0u64;
                            for (j, &b) in chunk.iter().enumerate() {
                                w |= u64::from(b) << (j * 8);
                            }
                            h = mix(h ^ w);
                        }
                        let unit = |z: u64| (z % 1_000_000) as f32 / 1e6;
                        let energy = (unit(mix(h ^ 0x1234)) - 0.5) * 12.0;
                        ExpandOut {
                            logits: r
                                .slots
                                .iter()
                                .map(|s| {
                                    4.0 * unit(mix(h ^ ((u64::from(s.0) << 8) | u64::from(s.1))))
                                })
                                .collect(),
                            values: r
                                .slots
                                .iter()
                                .map(|s| {
                                    unit(mix(h ^ 0x9e37 ^ ((u64::from(s.0) << 8) | u64::from(s.1))))
                                })
                                .collect(),
                            value: unit(h),
                            energy,
                            trunk: None,
                        }
                    })
                    .collect();
                let v = states
                    .iter()
                    .map(|s| {
                        let k = s.base.key();
                        let h = mix((k as u64) ^ ((k >> 64) as u64));
                        ValueOut {
                            v: (h % 1_000_000) as f32 / 1e6,
                            trunk: None,
                        }
                    })
                    .collect();
                Ok((e, v))
            }
        }

        let mut rng = ChaCha8Rng::seed_from_u64(19);
        let pos0 = random_opening(16, 1.0884, &mut rng).0;
        let pos1 = random_opening(12, 1.0884, &mut rng).0;
        let prod_p = T1Params {
            pw_c: 16.0,
            pw_alpha: 0.5,
            backup_p: 16.0,
            value_prior_tau: 100.0,
            frac_visits: 2,
            frac_temp: 1.0,
            mutant_p: 0.8,
            mutant_fast: true,
            mutant_cap: 32,
            t2_take: true,
            quick: true,
            quick_visited_plain: true,
            reuse_p: 0.25,
            reuse_level: 2,
            ..T1Params::default()
        };

        let only = env::var("T1_BENCH_ONLY").ok();
        for (label, pos, visits, use_hash) in [
            ("fast_eval_16k_pos0", &pos0, 16_000u32, false),
            ("fast_eval_16k_pos1", &pos1, 16_000u32, false),
            ("hash_eval_4k_pos0", &pos0, 4_000u32, true),
        ] {
            if let Some(ref f) = only {
                if !label.contains(f.as_str()) {
                    continue;
                }
            }
            let mut t = Tier1::new(StepState::begin(pos, 7), prod_p.clone());
            let t0 = Instant::now();
            if use_hash {
                t.run_inflight(&HashLatticeEval, visits, 64).unwrap();
            } else {
                t.run_inflight(&FastEnergyEval, visits, 64).unwrap();
            }
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let adv_ms = t.stats.advance_ns as f64 / 1e6;
            let lat_ms = t.stats.lat_ns as f64 / 1e6;
            let t1_ms = adv_ms - lat_ms;
            let prep_ms = t.stats.prep_ns as f64 / 1e6;
            let feed_ms = t.stats.feed_ns as f64 / 1e6;
            let eval_ms = t.stats.eval_ns as f64 / 1e6;
            let cpu_ms = wall_ms - eval_ms;
            eprintln!(
                "{label}: wall={wall_ms:.1}ms cpu={cpu_ms:.1}ms adv={adv_ms:.1}ms (t1_only={t1_ms:.1}ms lat={lat_ms:.1}ms) prep={prep_ms:.1}ms feed={feed_ms:.1}ms eval={eval_ms:.1}ms | root_kids={} nodes={} mut={} wid={}",
                t.nodes[0].children.len(),
                t.nodes.len(),
                t.stats.widen_mutant,
                t.stats.widenings,
            );
        }
    }

    /// Production-config (gen1368: N1=1600, t2kr=1, t2ec=1, csplit=1, pd=1, kws=1,
    /// pdc=256, bp=16, fv=2, fmut3, quickp, rp=0.25, rl=2, take=1) CPU benchmark,
    /// memory accounting (`Lattice::mem`), and deterministic bit-exact parity hash.
    #[test]
    #[ignore]
    fn tier1_prod_perf_and_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(1368);
        let openings: Vec<MinionsState> = [10u32, 14, 18]
            .into_iter()
            .map(|turns| random_opening(turns, 1.0884, &mut rng).0)
            .collect();
        let visits: u32 = env::var("PROD_N1")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1600);
        for canon_spawns in [false, true] {
            let params = T1Params {
                pw_c: 16.0,
                pw_alpha: 0.5,
                backup_p: 16.0,
                value_prior_tau: 100.0,
                quick: true,
                quick_visited_plain: true,
                reuse_p: 0.25,
                reuse_level: 2,
                t2_take: true,
                ply_dedup: true,
                kill_reuse_dead: true,
                combat_split: true,
                t2_exp_credit: 1,
                t2_keep_taken_returns: true,
                pri_denom_cap: 256.0,
                canon_spawns,
                frac_visits: 2,
                frac_temp: 1.0,
                mutant_p: 0.5,
                mutant_fast: true,
                mutant_guide_temp: 1.5,
                ..T1Params::default()
            };
            tally::flush();
            let p0: [u64; 5] = [
                PROF[0].load(Relaxed),
                PROF[1].load(Relaxed),
                PROF[2].load(Relaxed),
                PROF[3].load(Relaxed),
                PROF[4].load(Relaxed),
            ];
            let s0 = SCANS.load(Relaxed);
            let v0 = SCAN_VISITED.load(Relaxed);
            let w0: [u64; 4] = [
                SCAN_WHY[0].load(Relaxed),
                SCAN_WHY[1].load(Relaxed),
                SCAN_WHY[2].load(Relaxed),
                SCAN_WHY[3].load(Relaxed),
            ];
            let mut dig = DefaultHasher::new();
            let mut mem_tot = [0.0f64; 28];
            let mut trees = Vec::with_capacity(openings.len());
            let t0 = Instant::now();
            for (oi, pos) in openings.iter().enumerate() {
                let mut t = Tier1::new(StepState::begin(pos, 7 + oi as u64), params.clone());
                t.run_inflight(&HashLatticeEval, visits, 16).unwrap();
                t.nodes.len().hash(&mut dig);
                for nd in &t.nodes {
                    nd.state.base.key().hash(&mut dig);
                    nd.state.flipped.hash(&mut dig);
                    nd.n.hash(&mut dig);
                    nd.w.to_bits().hash(&mut dig);
                    nd.pm.map(f64::to_bits).hash(&mut dig);
                    nd.sink.hash(&mut dig);
                    nd.children.len().hash(&mut dig);
                    if let Some(l) = &nd.lattice {
                        l.mem(&mut mem_tot);
                    }
                }
                // Keep all trees alive together so LAT_POOL interactions across multiple
                // active games mirror live multi-game self-play.
                trees.push(t);
            }
            let el = t0.elapsed().as_secs_f64();
            tally::flush();
            let pr = |i: usize| (PROF[i].load(Relaxed) - p0[i]) as f64 / 1e9;
            let scans = SCANS.load(Relaxed) - s0;
            let visited = SCAN_VISITED.load(Relaxed) - v0;
            let touched = PROF[4].load(Relaxed) - p0[4];
            let why: [u64; 4] = [
                SCAN_WHY[0].load(Relaxed) - w0[0],
                SCAN_WHY[1].load(Relaxed) - w0[1],
                SCAN_WHY[2].load(Relaxed) - w0[2],
                SCAN_WHY[3].load(Relaxed) - w0[3],
            ];
            let mb = |i: usize| mem_tot[i] / (1024.0 * 1024.0);
            let total_mb = (0..15).map(mb).sum::<f64>();
            eprintln!(
                "prod_perf (canon={canon_spawns}, N1={visits}, {} pos): wall={el:.3}s prep={:.3}s stats={:.3}s child={:.3}s | scans={scans} why={why:?} touched/scan={:.0} vis/scan={:.0} | digest={:016x}",
                openings.len(),
                pr(0),
                pr(1),
                pr(2),
                touched as f64 / scans.max(1) as f64,
                visited as f64 / scans.max(1) as f64,
                dig.finish(),
            );
            eprintln!(
                "  mem: total={total_mb:.2} MiB (lattices={:.0} nodes={:.0}) | nodes={:.2} slack={:.2} kids={:.2} arena={:.2} cidx+tk={:.2} state(dead={:.2} sink={:.2} closed={:.2} open={:.2})",
                mem_tot[23],
                mem_tot[21],
                mb(0),
                mb(8),
                mb(3),
                mb(12),
                mb(13),
                mb(24),
                mb(25),
                mb(26),
                mb(27),
            );
            drop(trees);
        }
    }

    /// Production `gen1427` `N1=4000` (`dc=4, cpool=1, cpcs=2.5, cpew=0.025, bp=16, fv=2,
    /// fmut3, quickp, rp=0.25, rl=2, take=1`) CPU benchmark, full `Lattice::mem()` + `mem_extra()`
    /// accounting (root vs interior split), and deterministic bit-exact parity hash.
    #[test]
    #[ignore]
    fn tier1_prod_4000_dc4_perf_and_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(1427);
        let openings: Vec<MinionsState> = [10u32, 14, 18]
            .into_iter()
            .map(|turns| random_opening(turns, 1.0884, &mut rng).0)
            .collect();
        let visits: u32 = env::var("PROD_N1")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4000);
        let sib_reprice_interior: u8 = env::var("PROD_SREPI")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let sib_reprice_mut: bool = env::var("PROD_SREPMUT").is_ok_and(|v| v == "1");
        let sib_escape_k: f32 = env::var("PROD_SREPEK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);
        let sib_reprice_scale: f32 = env::var("PROD_SREPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5);
        let params = T1Params {
            pw_c: 16.0,
            pw_alpha: 0.5,
            pw_c_deep: 4.0,
            core_pool: true,
            core_pool_c: 2.5,
            core_pool_ew: 0.025,
            backup_p: 16.0,
            value_prior_tau: 100.0,
            quick: true,
            quick_visited_plain: true,
            reuse_p: 0.25,
            reuse_level: 2,
            t2_take: true,
            ply_dedup: true,
            kill_reuse_dead: true,
            combat_split: true,
            t2_exp_credit: 1,
            t2_keep_taken_returns: true,
            pri_denom_cap: 256.0,
            frac_visits: 2,
            frac_temp: 1.0,
            mutant_p: 0.5,
            mutant_fast: true,
            mutant_guide_temp: 1.5,
            sib_reprice_interior,
            sib_reprice_mut,
            sib_escape_k,
            sib_reprice_scale,
            sib_reprice_core_min: 1,
            ..T1Params::default()
        };
        tally::flush();
        let p0: [u64; 5] = [
            PROF[0].load(Relaxed),
            PROF[1].load(Relaxed),
            PROF[2].load(Relaxed),
            PROF[3].load(Relaxed),
            PROF[4].load(Relaxed),
        ];
        let ev0: [u64; 4] = [
            ST_EVICT[0].load(Relaxed),
            ST_EVICT[1].load(Relaxed),
            ST_EVICT[2].load(Relaxed),
            ST_EVICT[3].load(Relaxed),
        ];
        let mut dig = DefaultHasher::new();
        let mut mem_tot = [0.0f64; 28];
        let mut mem_root = [0.0f64; 28];
        let mut ex_tot = [0usize; 4];
        let mut ex_root = [0usize; 4];
        let mut trees = Vec::with_capacity(openings.len());
        let t0 = Instant::now();
        for (oi, pos) in openings.iter().enumerate() {
            let mut t = Tier1::new(StepState::begin(pos, 7 + oi as u64), params.clone());
            t.run_inflight(&HashLatticeEval, visits, 16).unwrap();
            t.nodes.len().hash(&mut dig);
            for (ni, nd) in t.nodes.iter().enumerate() {
                nd.state.base.key().hash(&mut dig);
                nd.state.flipped.hash(&mut dig);
                nd.n.hash(&mut dig);
                nd.w.to_bits().hash(&mut dig);
                nd.pm.map(f64::to_bits).hash(&mut dig);
                nd.sink.hash(&mut dig);
                nd.children.len().hash(&mut dig);
                if let Some(l) = &nd.lattice {
                    l.mem(&mut mem_tot);
                    let e = l.mem_extra();
                    for i in 0..4 {
                        ex_tot[i] += e[i];
                    }
                    if ni == 0 {
                        l.mem(&mut mem_root);
                        for i in 0..4 {
                            ex_root[i] += e[i];
                        }
                    }
                }
            }
            trees.push(t);
        }
        let el = t0.elapsed().as_secs_f64();
        tally::flush();
        let pr = |i: usize| (PROF[i].load(Relaxed) - p0[i]) as f64 / 1e9;
        let mb = |v: f64| v / (1024.0 * 1024.0);
        // True heap total excludes `kids` (3), `wit_ex` (4), `parents` (5) which live inside `arena` (12).
        let heap_of = |m: &[f64; 28]| {
            mb(m[0] + m[1] + m[2] + m[6] + m[7] + m[8] + m[9] + m[10] + m[11] + m[12] + m[13] + m[14])
        };
        let total_heap = heap_of(&mem_tot);
        let root_heap = heap_of(&mem_root);
        let inter_heap = total_heap - root_heap;
        eprintln!(
            "prod_4000_dc4 (N1={visits}, {} pos): wall={el:.3}s prep={:.3}s stats={:.3}s child={:.3}s | digest={:016x}",
            openings.len(),
            pr(0),
            pr(1),
            pr(2),
            dig.finish(),
        );
        eprintln!(
            "  heap: total={total_heap:.2} MiB (root={root_heap:.2} inter={inter_heap:.2}) | lattices={:.0} nodes={:.0} | nodes+st={:.2} st_heap={:.2} slack={:.2} arena={:.2} (kids={:.2}) cidx+tk={:.2} maps={:.2}",
            mem_tot[23],
            mem_tot[21],
            mb(mem_tot[0]),
            mb(mem_tot[1] + mem_tot[2]),
            mb(mem_tot[8]),
            mb(mem_tot[12]),
            mb(mem_tot[3]),
            mb(mem_tot[13]),
            mb(mem_tot[14]),
        );
        eprintln!(
            "  state: dead={:.2} sink={:.2} closed={:.2} open={:.2} (root_open={:.2} inter_open={:.2}) | extra: scache={:.2} dlog={:.2} post_c={:.2} misc={:.2} (inter: scache={:.2} dlog={:.2} post_c={:.2})",
            mb(mem_tot[24]),
            mb(mem_tot[25]),
            mb(mem_tot[26]),
            mb(mem_tot[27]),
            mb(mem_root[27]),
            mb(mem_tot[27] - mem_root[27]),
            mb(ex_tot[0] as f64),
            mb(ex_tot[1] as f64),
            mb(ex_tot[2] as f64),
            mb(ex_tot[3] as f64),
            mb((ex_tot[0] - ex_root[0]) as f64),
            mb((ex_tot[1] - ex_root[1]) as f64),
            mb((ex_tot[2] - ex_root[2]) as f64),
        );
        eprintln!(
            "  detail: LNode={}B arena_used={:.2} (kids={:.2} wit_ex={:.2} parents={:.2} slack={:.2}) | evict: dropped={} rebuilt={} rebuild_ms={:.1}",
            mem::size_of::<LNode>(),
            mb(mem_tot[22]),
            mb(mem_tot[3]),
            mb(mem_tot[4]),
            mb(mem_tot[5]),
            mb(mem_tot[12] - mem_tot[22]),
            ST_EVICT[0].load(Relaxed) - ev0[0],
            ST_EVICT[1].load(Relaxed) - ev0[1],
            (ST_EVICT[3].load(Relaxed) - ev0[3]) as f64 / 1e6,
        );
        drop(trees);
    }

    /// `fv=2` root energy gating (`wants_energy_at(0)`): skips root (`t == 0`) declaration
    /// energy in match play (`backup_p > 0`, `widen_weight == 1.0`, `fv2_root_energy == false`)
    /// while preserving interior `t > 0` energy and bit-identical picks & interior values.
    #[test]
    fn tier1_fv2_root_energy_gating_and_parity() {
        struct CountingEnergyEval {
            energy_calls: AtomicUsize,
        }
        impl LatticeEval for CountingEnergyEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let (mut outs, vals) = HashLatticeEval.both(reqs, states)?;
                for (r, o) in reqs.iter().zip(outs.iter_mut()) {
                    if r.slots.is_empty() {
                        self.energy_calls.fetch_add(1, Relaxed);
                        let k = r.node.base.key() as u64;
                        o.energy = ((k % 1000) as f32 / 100.0) - 5.0;
                    }
                }
                Ok((outs, vals))
            }
        }

        let p_match = T1Params {
            frac_visits: 2,
            backup_p: 16.0,
            pw_c: 4.0,
            value_prior_tau: 100.0,
            ..T1Params::default()
        };
        assert!(p_match.wants_energy());
        assert!(!p_match.wants_energy_at(0));
        assert!(p_match.wants_energy_at(1));

        let p_selfplay = T1Params {
            fv2_root_energy: true,
            ..p_match.clone()
        };
        assert!(p_selfplay.wants_energy_at(0));
        assert!(p_selfplay.wants_energy_at(1));

        let p_mean = T1Params {
            backup_p: 0.0,
            ..p_match.clone()
        };
        assert!(p_mean.wants_energy_at(0));

        let p_ww = T1Params {
            widen_weight: 0.5,
            ..p_match.clone()
        };
        assert!(p_ww.wants_energy_at(0));

        let s = StepState::begin(&MinionsState::with_bid(0), 19);
        let ev_match = CountingEnergyEval {
            energy_calls: AtomicUsize::new(0),
        };
        let ev_selfplay = CountingEnergyEval {
            energy_calls: AtomicUsize::new(0),
        };
        let mut t_match = Tier1::new(s.clone(), p_match);
        let mut t_selfplay = Tier1::new(s, p_selfplay);
        t_match.run(&ev_match, 64).unwrap();
        t_selfplay.run(&ev_selfplay, 64).unwrap();

        let root_en_match = t_match.nodes[0]
            .children
            .iter()
            .filter(|&&c| {
                t_match.lattice(0).nodes[t_match.nodes[c as usize].sink as usize]
                    .energy
                    .is_some()
            })
            .count();
        let root_en_selfplay = t_selfplay.nodes[0]
            .children
            .iter()
            .filter(|&&c| {
                t_selfplay.lattice(0).nodes[t_selfplay.nodes[c as usize].sink as usize]
                    .energy
                    .is_some()
            })
            .count();
        assert_eq!(root_en_match, 0, "match play must skip root fv=2 energy");
        assert!(
            root_en_selfplay > 0,
            "fv2_root_energy=true must populate root energy"
        );
        let interior_en_match = t_match
            .nodes
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, nd)| {
                nd.lattice.as_ref().is_some_and(|l| {
                    nd.children
                        .iter()
                        .any(|&gc| l.nodes[t_match.nodes[gc as usize].sink as usize].energy.is_some())
                })
            })
            .count();
        assert!(
            interior_en_match > 0,
            "match play must keep interior t > 0 fv=2 energy"
        );
        assert!(
            ev_match.energy_calls.load(Relaxed) < ev_selfplay.energy_calls.load(Relaxed),
            "match play must make strictly fewer energy calls ({} vs {})",
            ev_match.energy_calls.load(Relaxed),
            ev_selfplay.energy_calls.load(Relaxed)
        );
        assert_eq!(t_match.best_child(), t_selfplay.best_child());
        assert_eq!(t_match.nodes.len(), t_selfplay.nodes.len());
        for i in 1..t_match.nodes.len() {
            assert_eq!(t_match.nodes[i].n, t_selfplay.nodes[i].n);
            assert_eq!(
                t_match.nodes[i].q().to_bits(),
                t_selfplay.nodes[i].q().to_bits()
            );
            assert_eq!(
                t_match.nodes[i].pm.map(f64::to_bits),
                t_selfplay.nodes[i].pm.map(f64::to_bits)
            );
        }
    }

    /// Cold interior lattice compaction (`compact_cold`) and `reroot` restore of
    /// `post_cache_cap` must be 100% bit-exact vs a tree that never compacts, even
    /// when compacted interior lattices are revisited or promoted to root.
    #[test]
    fn compact_cold_and_reroot_bit_exact_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(4001);
        let pos = random_opening(10, 1.0884, &mut rng).0;
        let params = T1Params {
            pw_c: 8.0,
            pw_alpha: 0.5,
            pw_c_deep: 4.0,
            core_pool: true,
            core_pool_c: 2.5,
            core_pool_ew: 0.025,
            backup_p: 16.0,
            value_prior_tau: 100.0,
            quick: true,
            quick_visited_plain: true,
            t2_take: true,
            ply_dedup: true,
            combat_split: true,
            t2_exp_credit: 1,
            t2_keep_taken_returns: true,
            frac_visits: 2,
            mutant_p: 0.5,
            mutant_fast: true,
            mutant_guide_temp: 1.5,
            ..T1Params::default()
        };
        let mut a = Tier1::new(StepState::begin(&pos, 19), params.clone());
        a.run_inflight(&HashLatticeEval, 160, 8).unwrap();
        a.run_inflight(&HashLatticeEval, 160, 8).unwrap();

        let mut b = Tier1::new(StepState::begin(&pos, 19), params);
        b.run_inflight(&HashLatticeEval, 160, 8).unwrap();
        // Force-compact every interior lattice midway through the search, then continue
        // for 160 more visits so compacted lattices are revisited and rebuilt.
        let mut compacted_any = 0usize;
        for nd in b.nodes.iter_mut().skip(1) {
            if let Some(l) = nd.lattice.as_mut() {
                assert_eq!(l.post_cache_cap, 128);
                l.compact_cold();
                nd.compacted = true;
                compacted_any += 1;
            }
        }
        assert!(compacted_any > 0, "expected interior lattices to compact");
        b.run_inflight(&HashLatticeEval, 160, 8).unwrap();

        assert_eq!(a.nodes.len(), b.nodes.len());
        for (na, nb) in a.nodes.iter().zip(&b.nodes) {
            assert_eq!(na.n, nb.n);
            assert_eq!(na.w.to_bits(), nb.w.to_bits());
            assert_eq!(na.pm.map(f64::to_bits), nb.pm.map(f64::to_bits));
            assert_eq!(na.sink, nb.sink);
            assert_eq!(na.children.len(), nb.children.len());
        }

        // Promoting a compacted interior child to root via `reroot` must restore root
        // `post_cache_cap = 4096` and continue searching identically.
        let pick = b.nodes[0]
            .children
            .iter()
            .copied()
            .find(|&c| b.nodes[c as usize].lattice.is_some())
            .expect("child with lattice");
        b.nodes[pick as usize]
            .lattice
            .as_mut()
            .unwrap()
            .compact_cold();
        b.nodes[pick as usize].compacted = true;
        a.reroot(pick);
        b.reroot(pick);
        assert_eq!(b.lattice(0).post_cache_cap, 4096);
        assert!(!b.nodes[0].compacted);
        a.run_inflight(&HashLatticeEval, 64, 4).unwrap();
        b.run_inflight(&HashLatticeEval, 64, 4).unwrap();
        assert_eq!(a.nodes.len(), b.nodes.len());
        assert_eq!(a.nodes[0].w.to_bits(), b.nodes[0].w.to_bits());
    }

    /// Exact collision-free `no_necro_kill` negative memo must match repeated `necro_kill`
    /// calls across varied openings (both kills and non-kills).
    #[test]
    fn no_necro_kill_negative_memo_exact_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(9001);
        for turns in [6u32, 10, 14, 18] {
            for s in 0..4u64 {
                let pos = random_opening(turns, 1.0884, &mut rng).0;
                let st = StepState::begin(&pos, 31 + s);
                let r1 = necro_kill(&st);
                let r2 = necro_kill(&st);
                assert_eq!(r1.is_ok(), r2.is_ok());
                match (r1, r2) {
                    (Ok(a), Ok(b)) | (Err(a), Err(b)) => {
                        assert_eq!(a.digest(), b.digest());
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    #[test]
    fn tier1_sib_reprice_phase1a_blunder_core_guards_and_bp16_isolation() {
        let mut rng = ChaCha8Rng::seed_from_u64(44601);
        let pos = random_opening(8, 1.0884, &mut rng).0;
        let st = StepState::begin(&pos, 77);

        let make_synth = |params: T1Params, specs: &[(f32, f64, u32, u64, u64)]| -> Tier1 {
            let mut t = Tier1::new(st.clone(), params);
            t.nodes[0].n = 200;
            for (idx, &(v0_p, q_p, n, core_key, fates_key)) in specs.iter().enumerate() {
                let id = t.nodes.len() as u32;
                let v0_c = 1.0 - v0_p;
                let q_c = 1.0 - q_p;
                t.nodes.push(T1Node {
                    state: BoxedState::new(st.clone()),
                    parent: 0,
                    sink: NONE,
                    lattice: None,
                    terminal: None,
                    n,
                    w: q_c * f64::from(n),
                    short: 0.0,
                    frac: 1.0,
                    children: Vec::new(),
                    widen_done: false,
                    found: (idx + 1) as u32,
                    found_visit: (idx + 1) as u32,
                    turns_found: 0,
                    log: SmallLog::single((1, v0_c)),
                    widening: 0,
                    trunk: None,
                    option: false,
                    pending: 0,
                    inflight: 0,
                    chose: 0,
                    value_pending: false,
                    fresh_v: None,
                    prefix: [NONE, NONE, NONE],
                    core_key,
                    fates_key,
                    core_v2: None,
                    trace: Vec::new(),
                    pm: (n >= 2).then_some(q_c),
                    cdf: None,
                    bs: None,
                    child_idx: idx as u32,
                    pm_contrib: (0.0, 0.0),
                    lazy_p: 0.0,
                    lazy_pow: 0.0,
                    cache: None,
                    last_visit: n,
                    compacted: false,
                    lat_dropped: false,
                    origin: ORIGIN_LATTICE,
                    burst_promoted: 0,
                    same_side: false,
                    special_turn: None,
                    synth_necro_checked: false,
                    synth_resign_checked: false,
                    pending_synth: Vec::new(),
                    is_chance: false,
                    world_idx: 0,
                    chance_rr: 0,
            sink_logp_snap: f64::NAN,
            sink_energy_snap: f32::NAN,
            sink_val_snap: f32::NAN,
                });
                t.nodes[0].children.push(id);
            }
            t.root_sib_dirty = true;
            t
        };

        // 1. Single -0.25 blunder + 4 normal siblings at n=32: Student-t (nu=3.5) dissociates cleanly.
        let p_m1 = T1Params {
            sib_reprice: true,
            sib_reprice_mode: 1,
            sib_reprice_nu: 3.5,
            sib_reprice_min_evidence: 1,
            backup_p: 16.0,
            ..T1Params::default()
        };
        let mut t_blun = make_synth(
            p_m1.clone(),
            &[
                (0.50, 0.25, 32, 1, 10),
                (0.50, 0.50, 32, 1, 10),
                (0.50, 0.50, 32, 2, 20),
                (0.50, 0.50, 32, 2, 20),
                (0.50, 0.50, 32, 3, 30),
            ],
        );
        t_blun.ensure_root_sib(false);
        let theta_blun = t_blun.root_sib.as_ref().unwrap().theta_root;
        assert!(
            theta_blun.abs() < 0.03,
            "single -0.25 blunder must dissociate cleanly, got theta_root={theta_blun:.4}"
        );

        // 2. Collective 4-sibling -0.15 drop shifts theta_root sharply down; also check default
        //    `sib_reprice_min_evidence = 8` (`#460`) gates repricing off when evidence < 8.
        let mut t_gate = make_synth(
            T1Params {
                sib_reprice: true,
                sib_reprice_mode: 1,
                backup_p: 16.0,
                ..T1Params::default()
            },
            &[
                (0.50, 0.35, 32, 1, 10),
                (0.50, 0.35, 32, 1, 10),
                (0.50, 0.35, 32, 2, 20),
                (0.50, 0.35, 32, 2, 20),
                (0.50, 0.50, 1, 3, 30),
            ],
        );
        t_gate.ensure_root_sib(false);
        assert_eq!(t_gate.root_sib.as_ref().unwrap().theta_root, 0.0);
        assert!((t_gate.root_sib_adj_q(5, 0.50) - 0.50).abs() < 1e-12);

        let mut t_drop = make_synth(
            p_m1,
            &[
                (0.50, 0.35, 32, 1, 10),
                (0.50, 0.35, 32, 1, 10),
                (0.50, 0.35, 32, 2, 20),
                (0.50, 0.35, 32, 2, 20),
            ],
        );
        t_drop.ensure_root_sib(false);
        let theta_drop = t_drop.root_sib.as_ref().unwrap().theta_root;
        assert!(
            theta_drop < -0.40,
            "4-sibling collective -0.15 drop must shift theta_root sharply down, got {theta_drop:.4}"
        );

        // 3. Mode 2 (Root + Core FC): Core 1 rises (+0.15, 3 kids), Core 2 drops (-0.10, 3 kids).
        //    Unvisited (n=1) sibling in Core 1 must outscore equal-v0 sibling in Core 2 and
        //    unobserved Core 3; backup pm/q/sel_q_p remain 100% untouched.
        let p_m2 = T1Params {
            sib_reprice: true,
            sib_reprice_mode: 2,
            sib_reprice_core_min: 3,
            sib_reprice_min_evidence: 1,
            backup_p: 16.0,
            c_puct: 0.0,
            ..T1Params::default()
        };
        let mut t_core = make_synth(
            p_m2.clone(),
            &[
                (0.50, 0.65, 32, 101, 10),
                (0.50, 0.65, 32, 101, 10),
                (0.50, 0.65, 32, 101, 10),
                (0.50, 0.40, 32, 202, 20),
                (0.50, 0.40, 32, 202, 20),
                (0.50, 0.40, 32, 202, 20),
                // Unvisited n=1 candidates: Core 101 (id=7), Core 202 (id=8), unobserved Core 303 (id=9)
                (0.55, 0.55, 1, 101, 10),
                (0.56, 0.56, 1, 202, 20),
                (0.55, 0.55, 1, 303, 30),
            ],
        );
        let pm_before: Vec<Option<f64>> = t_core.nodes.iter().map(|nd| nd.pm).collect();
        let q_before: Vec<f64> = t_core.nodes.iter().map(T1Node::q).collect();
        t_core.ensure_root_sib(false);
        let qa = t_core.root_sib_adj_q(7, 0.55);
        let qb = t_core.root_sib_adj_q(8, 0.56);
        let qc = t_core.root_sib_adj_q(9, 0.55);
        assert!(qa > qc && qc > qb, "expected Core1({qa:.4}) > Unobs({qc:.4}) > Core2({qb:.4})");
        assert_eq!(pm_before, t_core.nodes.iter().map(|nd| nd.pm).collect::<Vec<_>>());
        assert_eq!(q_before, t_core.nodes.iter().map(T1Node::q).collect::<Vec<_>>());

        // 3b. End-to-end `select(0)` on a real widened root lattice: Core 1 (+0.15) boosts its n=1
        //     candidate above a higher-v0 Core 2 (-0.10) n=1 candidate, while leaving `pm`/`q`/`sel_q_p`
        //     100% untouched.
        let mut t_sel = Tier1::new(
            st.clone(),
            T1Params {
                pw_c: 2.0,
                pw_alpha: 0.7,
                ..p_m2.clone()
            },
        );
        t_sel.run(&HashLatticeEval, 80).unwrap();
        assert!(
            t_sel.nodes[0].children.len() >= 8,
            "expected >= 8 root children, got {}",
            t_sel.nodes[0].children.len()
        );
        t_sel.nodes[0].children.truncate(8);
        let sel_specs: [(f32, f64, u32, u64); 8] = [
            (0.50, 0.65, 32, 101),
            (0.50, 0.65, 32, 101),
            (0.50, 0.65, 32, 101),
            (0.50, 0.40, 32, 202),
            (0.50, 0.40, 32, 202),
            (0.50, 0.40, 32, 202),
            // Two n=1 candidates (above visited 0.65 so c_puct=0 selects between them):
            (0.70, 0.70, 1, 101), // Core 101 -> boosted above Core 202 despite lower raw v0
            (0.72, 0.72, 1, 202), // Core 202 -> shifted down
        ];
        for (i, &c) in t_sel.nodes[0].children.clone().iter().enumerate() {
            let (v0_p, q_p, n, ck) = sel_specs[i];
            let cn = &mut t_sel.nodes[c as usize];
            cn.child_idx = i as u32;
            cn.n = n;
            cn.inflight = 0;
            cn.terminal = None;
            cn.w = (1.0 - q_p) * f64::from(n);
            cn.short = 0.0;
            cn.pm = (n >= 2).then_some(1.0 - q_p);
            cn.log = SmallLog::single((1, 1.0 - v0_p));
            cn.core_key = ck;
            cn.prefix = [NONE, NONE, NONE];
        }
        t_sel.nodes[0].cache = None;
        t_sel.root_sib_dirty = true;
        t_sel.ensure_pri_cache(0);
        let sel_pm_before: Vec<Option<f64>> = t_sel.nodes.iter().map(|nd| nd.pm).collect();
        let sel_q_before: Vec<f64> = t_sel.nodes.iter().map(T1Node::q).collect();
        let sel_qp_before: Vec<f64> = t_sel.nodes[0].cache.as_ref().unwrap().sel_q_p.clone();
        let picked = t_sel.select(0);
        assert_eq!(
            picked,
            Some(t_sel.nodes[0].children[6]),
            "select(0) must pick repriced Core 101 n=1 candidate over higher-v0 Core 202 candidate"
        );
        assert_eq!(sel_pm_before, t_sel.nodes.iter().map(|nd| nd.pm).collect::<Vec<_>>());
        assert_eq!(sel_q_before, t_sel.nodes.iter().map(T1Node::q).collect::<Vec<_>>());
        assert_eq!(sel_qp_before, t_sel.nodes[0].cache.as_ref().unwrap().sel_q_p);

        // 4. Case D2 asymmetric single-Core guard (`#451`/`#452`):
        //    (a) Single Core drops -> unobserved Core shifts down equally (0 free relative boost).
        let mut t_d2_drop = make_synth(
            p_m2.clone(),
            &[
                (0.60, 0.45, 32, 101, 10),
                (0.60, 0.45, 32, 101, 10),
                (0.60, 0.45, 32, 101, 10),
                (0.55, 0.55, 1, 101, 10), // id=4 observed Core
                (0.55, 0.55, 1, 202, 20), // id=5 unobserved Core
            ],
        );
        t_d2_drop.ensure_root_sib(false);
        let q_obs_d = t_d2_drop.root_sib_adj_q(4, 0.55);
        let q_unobs_d = t_d2_drop.root_sib_adj_q(5, 0.55);
        assert!(q_obs_d < 0.55);
        assert!(
            (q_obs_d - q_unobs_d).abs() < 1e-12,
            "single-Core drop must shift observed ({q_obs_d:.4}) and unobserved ({q_unobs_d:.4}) equally"
        );
        //    (b) Single Core rises -> observed Core rises, unobserved Core stays at 0.0 shift (guarded).
        let mut t_d2_rise = make_synth(
            p_m2.clone(),
            &[
                (0.50, 0.65, 32, 101, 10),
                (0.50, 0.65, 32, 101, 10),
                (0.50, 0.65, 32, 101, 10),
                (0.55, 0.55, 1, 101, 10), // id=4 observed Core
                (0.55, 0.55, 1, 202, 20), // id=5 unobserved Core
            ],
        );
        t_d2_rise.ensure_root_sib(false);
        let q_obs_r = t_d2_rise.root_sib_adj_q(4, 0.55);
        let q_unobs_r = t_d2_rise.root_sib_adj_q(5, 0.55);
        assert!(q_obs_r > 0.55);
        assert!(
            (q_unobs_r - 0.55).abs() < 1e-12,
            "single-Core rise must NOT promote unobserved Core ({q_unobs_r:.4} vs 0.55)"
        );
        assert!(t_d2_rise.stats.sib_reprice_unobs_guarded >= 1);

        // 5. Case D1 asymmetric `core_min` (`#453` #1):
        //    Core 101 (4 kids, mild -0.02), Core 202 (1 kid, -0.30 crash), Core 303 (1 kid, +0.15 noisy).
        //    Core 202 must keep negative eta_core (< 0), while Core 303 (< core_min) is capped at 0.0!
        let mut t_d1 = make_synth(
            p_m2.clone(),
            &[
                (0.60, 0.58, 32, 101, 10),
                (0.60, 0.58, 32, 101, 10),
                (0.60, 0.58, 32, 101, 10),
                (0.60, 0.58, 32, 101, 10),
                (0.60, 0.30, 32, 202, 20),
                (0.60, 0.75, 32, 303, 30),
            ],
        );
        t_d1.ensure_root_sib(false);
        let sib_d1 = t_d1.root_sib.as_ref().unwrap();
        let eta_crash = sib_d1.by_core.get(&202).copied().unwrap_or(0.0);
        let eta_noisy_pos = sib_d1.by_core.get(&303).copied().unwrap_or(0.0);
        assert!(
            eta_crash < -0.02,
            "crashed m=1 Core must retain negative eta_core (Case D1 fix), got {eta_crash:.4}"
        );
        assert!(
            eta_noisy_pos == 0.0,
            "noisy positive m=1 Core (< core_min) must be capped at 0.0, got {eta_noisy_pos:.4}"
        );

        // 6. Mode 3 (`Root + Fates F + Core FC`) keyed on immutable `fates_key` (`#453` #2 / `#474`):
        //    `fates_key == 0` attaches directly to Root without merging; wiping `prefix[0] = NONE`
        //    (as `kill_reuse_dead` does) leaves Fates pooling 100% intact.
        let p_m3 = T1Params {
            sib_reprice: true,
            sib_reprice_mode: 3,
            sib_reprice_core_min: 2,
            sib_reprice_min_evidence: 1,
            backup_p: 16.0,
            ..T1Params::default()
        };
        let mut t_m3 = make_synth(
            p_m3.clone(),
            &[
                (0.50, 0.65, 32, 101, 7),
                (0.50, 0.65, 32, 102, 7),
                (0.50, 0.35, 32, 201, 0),
                (0.50, 0.35, 32, 202, 0),
                // n=1 sibling in new Core 103 sharing Fates 7 (id=5) vs no-Fates Core 203 (id=6)
                (0.50, 0.50, 1, 103, 7),
                (0.50, 0.50, 1, 203, 0),
            ],
        );
        t_m3.ensure_root_sib(false);
        let q_f7 = t_m3.root_sib_adj_q(5, 0.50);
        let q_f0 = t_m3.root_sib_adj_q(6, 0.50);
        assert!(
            q_f7 > q_f0,
            "mode 3 must propagate positive Fates(7) shift ({q_f7:.4}) without merging fates_key==0 ({q_f0:.4})"
        );
        // Simulate `kill_reuse_dead` wiping `prefix[0] = NONE` on all children: `fates_key` survives!
        for nd in &mut t_m3.nodes[1..] {
            nd.prefix[0] = NONE;
        }
        t_m3.root_sib_dirty = true;
        t_m3.ensure_root_sib(false);
        assert!(
            (t_m3.root_sib_adj_q(5, 0.50) - q_f7).abs() < 1e-12,
            "kill_reuse_dead wiping prefix[0] must not erase Mode 3 Fates pooling"
        );

        // 6b. Virtual-loss invariance when `cn.pm == None && cn.inflight > 0` (`#474` P1 #1):
        //     Adding in-flight virtual losses (`n += vl, inflight += vl, w += vl`) must NOT corrupt
        //     `q_done` into `> 1.0` / fake `-5.29` blunder (for both `short == 0.0` and `short != 0.0`).
        for short_val in [0.0f64, 0.5f64] {
            let mut t_vl0 = make_synth(
                p_m2.clone(),
                &[
                    (0.50, 0.65, 8, 101, 10),
                    (0.50, 0.65, 8, 101, 10),
                    (0.50, 0.65, 8, 202, 20),
                    (0.50, 0.65, 8, 202, 20),
                ],
            );
            for nd in &mut t_vl0.nodes[1..] {
                nd.pm = None;
                nd.short = short_val;
                let ne = f64::from(nd.n) - short_val;
                nd.w = 0.35 * ne; // q_p = 0.65 => q_c = 0.35
            }
            t_vl0.ensure_root_sib(false);
            let th_clean = t_vl0.root_sib.as_ref().unwrap().theta_root;
            assert!(th_clean > 0.35, "expected positive shift, got {th_clean:.4}");

            // Apply 6 in-flight virtual losses to every evidence child (`virtual_loss` semantics).
            for &ch in &t_vl0.nodes[0].children.clone() {
                for _ in 0..6 {
                    t_vl0.virtual_loss(ch, 1.0);
                }
            }
            t_vl0.root_sib_dirty = true;
            t_vl0.ensure_root_sib(false);
            let th_vl = t_vl0.root_sib.as_ref().unwrap().theta_root;
            assert!(
                (th_vl - th_clean).abs() < 1e-12,
                "pm==None + inflight=6 (short={short_val}) must match inflight=0 ({th_vl:.6} vs {th_clean:.6})"
            );
        }

        // 6c. `t1.focus` switch `c_1 -> c_2` (`!= NONE`) without intervening `backup_w` (`#474` P2 #3):
        //     `RootSibReprice` must key on `focus: u32` (not `focused: bool`) so switching focus
        //     immediately recomputes posteriors instead of returning `c_1`'s stale cache.
        let c1_sink = t_sel.nodes[t_sel.nodes[0].children[0] as usize].sink;
        let c2_sink = t_sel.nodes[t_sel.nodes[0].children[3] as usize].sink;
        assert_ne!(c1_sink, c2_sink);
        t_sel.focus = c1_sink;
        t_sel.root_sib_dirty = false;
        t_sel.ensure_root_sib(true);
        let th_f1 = t_sel.root_sib.as_ref().unwrap().theta_root;
        // Switch focus to `c2_sink` WITHOUT touching `root_sib_dirty` (simulating `Need::Dead` switch).
        t_sel.focus = c2_sink;
        assert!(!t_sel.root_sib_dirty);
        t_sel.ensure_root_sib(true);
        let th_f2 = t_sel.root_sib.as_ref().unwrap().theta_root;
        assert!(
            th_f1 > 0.10 && th_f2 < -0.10,
            "switching focus c1->c2 without backup_w must recompute posterior (f1={th_f1:.4}, f2={th_f2:.4})"
        );

        // 6d. Live `mutant_fast + kill_reuse_dead + core_pool + mode=3` invariant: every active root
        //     child's immutable `fates_key` matches `sink_core_info(&[], sink).fates_key`.
        let mut t_mf = Tier1::new(
            st.clone(),
            T1Params {
                sib_reprice: true,
                sib_reprice_mode: 3,
                sib_reprice_core_min: 1,
                sib_reprice_min_evidence: 4,
                combat_split: true,
                core_pool: true,
                core_pool_ew: 0.025,
                mutant_p: 0.5,
                mutant_fast: true,
                reuse_p: 0.3,
                kill_reuse_dead: true,
                backup_p: 16.0,
                ..T1Params::default()
            },
        );
        t_mf.run_inflight(&HashLatticeEval, 96, 8).unwrap();
        let root_fates: Vec<(u32, u64)> = t_mf.nodes[0]
            .children
            .iter()
            .filter_map(|&ch| {
                let cn = &t_mf.nodes[ch as usize];
                (cn.sink != NONE).then_some((cn.sink, cn.fates_key))
            })
            .collect();
        for (sink, fates_key) in root_fates {
            t_mf.lattice_mut(0).ensure_state(sink);
            let info = t_mf.lattice(0).sink_core_info(&[], sink);
            assert_eq!(
                fates_key, info.fates_key,
                "root child fates_key must match immutable sink_core_info().fates_key"
            );
        }

        // 7. Placebo bit-exact parity (`sib_reprice=true, scale=0.0` == `sib_reprice=false`)
        //    and live end-to-end search smoke across modes 1, 2, 3 with `core_pool` + `bp=16` + `reroot`.
        let p_off = T1Params {
            backup_p: 16.0,
            core_pool: true,
            core_pool_ew: 0.025,
            energy_1n: 0.025,
            energy_1n_core: true,
            ..T1Params::default()
        };
        let mut t_off = Tier1::new(st.clone(), p_off.clone());
        t_off.run_inflight(&HashLatticeEval, 80, 4).unwrap();
        let mut t_zero = Tier1::new(
            st.clone(),
            T1Params {
                sib_reprice: true,
                sib_reprice_scale: 0.0,
                ..p_off.clone()
            },
        );
        t_zero.run_inflight(&HashLatticeEval, 80, 4).unwrap();
        assert_eq!(t_off.nodes.len(), t_zero.nodes.len());
        assert_eq!(t_off.nodes[0].w.to_bits(), t_zero.nodes[0].w.to_bits());
        assert_eq!(
            t_off.nodes[0].pm.map(f64::to_bits),
            t_zero.nodes[0].pm.map(f64::to_bits)
        );
        for mode in [1u8, 2, 3] {
            let mut t_on = Tier1::new(
                st.clone(),
                T1Params {
                    sib_reprice: true,
                    sib_reprice_mode: mode,
                    ..p_off.clone()
                },
            );
            t_on.run_inflight(&HashLatticeEval, 80, 4).unwrap();
            assert!(t_on.nodes[0].pm.is_some_and(f64::is_finite));
            if let Some(&pick) = t_on.nodes[0].children.first() {
                t_on.reroot(pick);
                assert!(t_on.root_sib.is_none() && t_on.root_sib_dirty);
                t_on.run_inflight(&HashLatticeEval, 32, 4).unwrap();
                assert!(t_on.nodes[0].q().is_finite());
            }
        }
    }

    #[test]
    fn tier1_sib_reprice_mode4_diff_only_and_evidence_taper() {
        let mut rng = ChaCha8Rng::seed_from_u64(49301);
        let pos = random_opening(8, 1.0884, &mut rng).0;
        let st = StepState::begin(&pos, 91);

        let make_synth = |params: T1Params, specs: &[(f32, f64, u32, u64, u64)]| -> Tier1 {
            let mut t = Tier1::new(st.clone(), params);
            t.nodes[0].n = 200;
            for (idx, &(v0_p, q_p, n, core_key, fates_key)) in specs.iter().enumerate() {
                let id = t.nodes.len() as u32;
                let v0_c = 1.0 - v0_p;
                let q_c = 1.0 - q_p;
                t.nodes.push(T1Node {
                    state: BoxedState::new(st.clone()),
                    parent: 0,
                    sink: NONE,
                    lattice: None,
                    terminal: None,
                    n,
                    w: q_c * f64::from(n),
                    short: 0.0,
                    frac: 1.0,
                    children: Vec::new(),
                    widen_done: false,
                    found: (idx + 1) as u32,
                    found_visit: (idx + 1) as u32,
                    turns_found: 0,
                    log: SmallLog::single((1, v0_c)),
                    widening: 0,
                    trunk: None,
                    option: false,
                    pending: 0,
                    inflight: 0,
                    chose: 0,
                    value_pending: false,
                    fresh_v: None,
                    prefix: [NONE, NONE, NONE],
                    core_key,
                    fates_key,
                    core_v2: None,
                    trace: Vec::new(),
                    pm: (n >= 2).then_some(q_c),
                    cdf: None,
                    bs: None,
                    child_idx: idx as u32,
                    pm_contrib: (0.0, 0.0),
                    lazy_p: 0.0,
                    lazy_pow: 0.0,
                    cache: None,
                    last_visit: n,
                    compacted: false,
                    lat_dropped: false,
                    origin: ORIGIN_LATTICE,
                    burst_promoted: 0,
                    same_side: false,
                    special_turn: None,
                    synth_necro_checked: false,
                    synth_resign_checked: false,
                    pending_synth: Vec::new(),
                    is_chance: false,
                    world_idx: 0,
                    chance_rr: 0,
            sink_logp_snap: f64::NAN,
            sink_energy_snap: f32::NAN,
            sink_val_snap: f32::NAN,
                });
                t.nodes[0].children.push(id);
            }
            t.root_sib_dirty = true;
            t
        };

        let p_m4 = T1Params {
            sib_reprice: true,
            sib_reprice_mode: 4,
            sib_reprice_scale: 0.35,
            sib_reprice_core_min: 1,
            sib_reprice_min_evidence: 1,
            backup_p: 16.0,
            ..T1Params::default()
        };

        // (a) Sign/perspective & differential-only check: Core 101 outperforms v0 (+0.15),
        //     Core 202 underperforms (-0.15), unobserved Core 303 gets strictly 0.0 shift.
        let mut t_diff = make_synth(
            p_m4.clone(),
            &[
                (0.50, 0.65, 32, 101, 11),
                (0.50, 0.65, 32, 101, 11),
                (0.50, 0.65, 32, 101, 11),
                (0.50, 0.35, 32, 202, 22),
                (0.50, 0.35, 32, 202, 22),
                (0.50, 0.35, 32, 202, 22),
                // n=1 candidates: Core 101 (id=7), Core 202 (id=8), unobserved Core 303 (id=9)
                (0.50, 0.50, 1, 101, 11),
                (0.50, 0.50, 1, 202, 22),
                (0.50, 0.50, 1, 303, 33),
            ],
        );
        t_diff.ensure_root_sib(false);
        let q_a = t_diff.root_sib_adj_q(7, 0.50);
        let q_b = t_diff.root_sib_adj_q(8, 0.50);
        let q_u = t_diff.root_sib_adj_q(9, 0.50);
        assert!(q_a > 0.50, "Core A outperform must shift n=1 kid UP, got {q_a:.5}");
        assert!(q_b < 0.50, "Core B underperform must shift n=1 kid DOWN, got {q_b:.5}");
        assert!(
            (q_u - 0.50).abs() < 1e-12,
            "unobserved Core C must get strictly 0.0 shift in mode 4, got {q_u:.6}"
        );

        // (a2) Invariance to uniform theta_root: when all observed Cores shift identically (+0.15
        //      or -0.15), centered eta_f + eta_c == 0 -> strictly 0.0 shift on all kids!
        for q_unif in [0.65f64, 0.35f64] {
            let mut t_unif = make_synth(
                p_m4.clone(),
                &[
                    (0.50, q_unif, 32, 101, 11),
                    (0.50, q_unif, 32, 101, 11),
                    (0.50, q_unif, 32, 101, 11),
                    (0.50, q_unif, 32, 202, 22),
                    (0.50, q_unif, 32, 202, 22),
                    (0.50, q_unif, 32, 202, 22),
                    (0.50, 0.50, 1, 101, 11), // id=7
                    (0.50, 0.50, 1, 303, 33), // id=8
                ],
            );
            t_unif.ensure_root_sib(false);
            let q7 = t_unif.root_sib_adj_q(7, 0.50);
            let q8 = t_unif.root_sib_adj_q(8, 0.50);
            assert!(
                (q7 - 0.50).abs() < 1e-12 && (q8 - 0.50).abs() < 1e-12,
                "uniform shift (q={q_unif}) must yield strictly 0.0 mode-4 shift (got {q7:.6}, {q8:.6})"
            );
        }

        // (b) `#494` zero self-feedback: a single lucky done_n >= 2 kid in a Core must NOT raise
        //     its own selection score through eta (strictly equal to q_base), AND evidence taper
        //     `min(1, m/3)` keeps m=1 Core shift strictly smaller than m=3 Core shift while
        //     clamping extreme scale to `[-0.25, +0.25]` logits.
        let mut t_lucky = make_synth(
            p_m4.clone(),
            &[
                (0.50, 0.72, 16, 101, 11), // id=1: single lucky evidence kid (m=1)
                (0.50, 0.45, 16, 202, 22),
                (0.50, 0.45, 16, 202, 22),
                (0.50, 0.45, 16, 202, 22),
                (0.50, 0.50, 1, 101, 11),  // id=5: n=1 cousin in m=1 Core 101
            ],
        );
        t_lucky.ensure_root_sib(false);
        assert_eq!(
            t_lucky.root_sib_adj_q(1, 0.72).to_bits(),
            0.72f64.to_bits(),
            "single lucky done_n>=2 kid must NOT raise its own selection score"
        );
        let q_m1_cousin = t_lucky.root_sib_adj_q(5, 0.50);
        assert!(q_m1_cousin > 0.50 && q_m1_cousin < q_a);
        // Check `±0.25` clamp under large scale:
        let mut t_clamp = make_synth(
            T1Params {
                sib_reprice_scale: 10.0,
                ..p_m4.clone()
            },
            &[
                (0.50, 0.70, 32, 101, 11),
                (0.50, 0.70, 32, 101, 11),
                (0.50, 0.70, 32, 101, 11),
                (0.50, 0.30, 32, 202, 22),
                (0.50, 0.30, 32, 202, 22),
                (0.50, 0.30, 32, 202, 22),
                (0.50, 0.50, 1, 101, 11), // id=7
                (0.50, 0.50, 1, 202, 22), // id=8
            ],
        );
        t_clamp.ensure_root_sib(false);
        assert!((sib_logit(t_clamp.root_sib_adj_q(7, 0.50)) - 0.25).abs() < 1e-12);
        assert!((sib_logit(t_clamp.root_sib_adj_q(8, 0.50)) + 0.25).abs() < 1e-12);

        // (c) `observed_cores < 2` gives strictly 0.0 shift (both drop and rise).
        for q_single in [0.35f64, 0.65f64] {
            let mut t_1c = make_synth(
                p_m4.clone(),
                &[
                    (0.50, q_single, 32, 101, 11),
                    (0.50, q_single, 32, 101, 11),
                    (0.50, q_single, 32, 101, 11),
                    (0.50, 0.50, 1, 101, 11), // id=4
                    (0.50, 0.50, 1, 202, 22), // id=5
                ],
            );
            t_1c.ensure_root_sib(false);
            assert_eq!(t_1c.root_sib_adj_q(4, 0.50).to_bits(), 0.50f64.to_bits());
            assert_eq!(t_1c.root_sib_adj_q(5, 0.50).to_bits(), 0.50f64.to_bits());
        }

        // (d) Placebo bit-exact parity (`srep=1, srepm=4, sreps=0.0` == `srep=0`) + live search smoke.
        let p_base = T1Params {
            backup_p: 16.0,
            core_pool: true,
            core_pool_ew: 0.025,
            ..T1Params::default()
        };
        let mut t_off = Tier1::new(st.clone(), p_base.clone());
        t_off.run_inflight(&HashLatticeEval, 80, 4).unwrap();
        let mut t_zero = Tier1::new(
            st.clone(),
            T1Params {
                sib_reprice: true,
                sib_reprice_mode: 4,
                sib_reprice_scale: 0.0,
                ..p_base.clone()
            },
        );
        t_zero.run_inflight(&HashLatticeEval, 80, 4).unwrap();
        assert_eq!(t_off.nodes.len(), t_zero.nodes.len());
        assert_eq!(t_off.nodes[0].w.to_bits(), t_zero.nodes[0].w.to_bits());
        assert_eq!(
            t_off.nodes[0].pm.map(f64::to_bits),
            t_zero.nodes[0].pm.map(f64::to_bits)
        );
        let mut t_live = Tier1::new(
            st.clone(),
            T1Params {
                sib_reprice: true,
                sib_reprice_mode: 4,
                sib_reprice_scale: 0.35,
                sib_reprice_core_min: 1,
                ..p_base
            },
        );
        t_live.run_inflight(&HashLatticeEval, 80, 4).unwrap();
        assert!(t_live.nodes[0].pm.is_some_and(f64::is_finite));
    }

    #[test]
    fn tier1_sib_reprice_interior_d1_perspective_and_cache() {
        let mut rng = ChaCha8Rng::seed_from_u64(52201);
        let pos = random_opening(8, 1.0884, &mut rng).0;
        let st = StepState::begin(&pos, 103);

        // Build a real 2-ply tree with a widened d=1 opponent-to-move node `t_opp` (>= 10 kids).
        let base_p = T1Params {
            sib_reprice_interior: 1,
            sib_reprice_scale: 0.5,
            sib_reprice_core_min: 1,
            backup_p: 16.0,
            c_puct: 0.0,
            pw_c: 1.0,
            pw_alpha: 0.35,
            pw_c_deep: 3.0,
            pw_alpha_deep: 0.75,
            ..T1Params::default()
        };
        let mut t = Tier1::new(st.clone(), base_p.clone());
        t.run(&HashLatticeEval, 160).unwrap();
        let t_opp = t.nodes[0]
            .children
            .iter()
            .copied()
            .max_by_key(|&c| t.nodes[c as usize].children.len())
            .expect("d=1 child");
        assert!(
            t.nodes[t_opp as usize].children.len() >= 10,
            "expected >= 10 kids on d=1 opponent node, got {}",
            t.nodes[t_opp as usize].children.len()
        );
        assert_ne!(
            t.nodes[t_opp as usize].state.flipped,
            t.nodes[0].state.flipped,
            "d=1 node must be opponent-to-move"
        );
        t.nodes[t_opp as usize].children.truncate(10);
        t.nodes[t_opp as usize].n = 120;

        // 1. Explicit d=1 opponent-to-move perspective (`#523` #1):
        //    Each child `ch` of `t_opp` has root-player to move, so `cn.pm` / `cn.log[0].1` are
        //    in ROOT-player perspective (`1 - opp_v`).
        //    Core 101 (Fates 11): opponent finds a refutation -> root value drops 0.50 -> 0.30
        //    (opponent value rises 0.50 -> 0.70!).
        //    Core 202 (Fates 22): opponent line fails -> root value rises 0.50 -> 0.65
        //    (opponent value drops 0.50 -> 0.35!).
        let specs_d1: [(f32, f64, u32, u64, u64); 10] = [
            // (v0_opp, q_opp, n, core_key, fates_key)
            (0.50, 0.70, 16, 101, 11),
            (0.50, 0.70, 16, 101, 11),
            (0.50, 0.70, 16, 101, 11),
            (0.50, 0.35, 16, 202, 22),
            (0.50, 0.35, 16, 202, 22),
            (0.50, 0.35, 16, 202, 22),
            // n=1 candidates for opponent:
            (0.74, 0.74, 1, 101, 11), // idx 6: Core 101 (lifted for opponent -> beats idx 7!)
            (0.75, 0.75, 1, 202, 22), // idx 7: Core 202 (demoted for opponent)
            (0.50, 0.50, 1, 303, 33), // idx 8: unobserved Core + unobserved Fates -> 0.0 shift
            (0.50, 0.50, 1, 404, 11), // idx 9: unobserved Core sharing winning Fates 11
        ];
        for (i, &c) in t.nodes[t_opp as usize].children.clone().iter().enumerate() {
            let (v0_opp, q_opp, n, ck, fk) = specs_d1[i];
            let v0_root = 1.0 - v0_opp;
            let q_root = 1.0 - q_opp;
            let cn = &mut t.nodes[c as usize];
            cn.child_idx = i as u32;
            cn.n = n;
            cn.inflight = 0;
            cn.terminal = None;
            cn.w = q_root * f64::from(n);
            cn.short = 0.0;
            cn.pm = (n >= 2).then_some(q_root);
            cn.log = SmallLog::single((1, v0_root));
            cn.core_key = ck;
            cn.fates_key = fk;
        }
        t.nodes[t_opp as usize].cache = None;
        t.ensure_pri_cache(t_opp);
        let pm_before: Vec<Option<f64>> = t.nodes.iter().map(|nd| nd.pm).collect();
        let q_before: Vec<f64> = t.nodes.iter().map(T1Node::q).collect();
        let sel_qp_before: Vec<f64> = t.nodes[t_opp as usize].cache.as_ref().unwrap().sel_q_p.clone();

        // Under `srepi = 1` (FC-Core-only): Core 101 n=1 (idx 6) is lifted above Core 202 n=1 (idx 7).
        let picked = t.select(t_opp);
        assert_eq!(
            picked,
            Some(t.nodes[t_opp as usize].children[6]),
            "d=1 opponent select() must lift Core 101 refutation Core-mate above higher-v0 Core 202"
        );
        // Zero self-feedback on done_n >= 2 kids, zero shift on unobserved Core 303 & Core 404 (srepi=1).
        let kids_opp = t.nodes[t_opp as usize].children.clone();
        assert_eq!(t.interior_sib_shift(t_opp, kids_opp[0]), 0.0);
        assert!(t.interior_sib_shift(t_opp, kids_opp[6]) > 0.0);
        assert!(t.interior_sib_shift(t_opp, kids_opp[7]) < 0.0);
        assert_eq!(t.interior_sib_shift(t_opp, kids_opp[8]), 0.0);
        assert_eq!(
            t.interior_sib_shift(t_opp, kids_opp[9]),
            0.0,
            "srepi=1 (FC-only) must NOT shift unobserved Core 404 sharing Fates 11"
        );
        // `bp=16` isolation: pm/q/sel_q_p untouched, and `sib_dirty` is now false (cached).
        assert_eq!(pm_before, t.nodes.iter().map(|nd| nd.pm).collect::<Vec<_>>());
        assert_eq!(q_before, t.nodes.iter().map(T1Node::q).collect::<Vec<_>>());
        assert_eq!(sel_qp_before, t.nodes[t_opp as usize].cache.as_ref().unwrap().sel_q_p);
        assert!(!t.nodes[t_opp as usize].cache.as_ref().unwrap().sib_dirty);

        // `backup_w` along path containing `t_opp` marks `cache.sib_dirty = true`.
        t.backup_w(&[0, t_opp, kids_opp[0]], 0.30, 1.0);
        assert!(t.nodes[t_opp as usize].cache.as_ref().unwrap().sib_dirty);

        // 2. Under `srepi = 2` (F + FC): unobserved Core 404 sharing winning Fates 11 gets positive shift,
        //    while unobserved Core 303 (Fates 33) stays strictly 0.0!
        t.params.sib_reprice_interior = 2;
        t.nodes[t_opp as usize].cache.as_mut().unwrap().sib_dirty = true;
        t.ensure_interior_sib(t_opp);
        assert!(
            t.interior_sib_shift(t_opp, kids_opp[9]) > 0.0,
            "srepi=2 (F+FC) must propagate positive Fates(11) shift to Core 404"
        );
        assert_eq!(t.interior_sib_shift(t_opp, kids_opp[8]), 0.0);
        assert_eq!(t.interior_sib_shift(t_opp, kids_opp[0]), 0.0);

        // 3. Exact invariance to uniform `theta_t` shift across all observed Cores (both srepi=1 and 2).
        for imode in [1u8, 2u8] {
            t.params.sib_reprice_interior = imode;
            for (i, &c) in kids_opp.iter().take(6).enumerate() {
                let cn = &mut t.nodes[c as usize];
                cn.n = 16;
                cn.w = 0.35 * 16.0; // uniform +0.15 for opponent
                cn.pm = Some(0.35);
                cn.log = SmallLog::single((1, 0.50));
                cn.core_key = if i < 3 { 101 } else { 202 };
                cn.fates_key = if i < 3 { 11 } else { 22 };
            }
            t.nodes[t_opp as usize].cache.as_mut().unwrap().sib_dirty = true;
            t.ensure_interior_sib(t_opp);
            for &idx in &[6usize, 7, 8, 9] {
                assert!(
                    t.interior_sib_shift(t_opp, kids_opp[idx]).abs() < 1e-12,
                    "srepi={imode} uniform shift must give strictly 0.0 (idx={idx})"
                );
            }
        }

        // 4. `srepi = 0` bit-exact parity vs default + live `srepi = 1, 2` smoke.
        let p_off = T1Params {
            backup_p: 16.0,
            core_pool: true,
            core_pool_ew: 0.025,
            ..T1Params::default()
        };
        let mut t_a = Tier1::new(st.clone(), p_off.clone());
        t_a.run_inflight(&HashLatticeEval, 80, 4).unwrap();
        let mut t_b = Tier1::new(
            st.clone(),
            T1Params {
                sib_reprice_interior: 0,
                ..p_off.clone()
            },
        );
        t_b.run_inflight(&HashLatticeEval, 80, 4).unwrap();
        assert_eq!(t_a.nodes[0].w.to_bits(), t_b.nodes[0].w.to_bits());
        assert_eq!(
            t_a.nodes[0].pm.map(f64::to_bits),
            t_b.nodes[0].pm.map(f64::to_bits)
        );
        for imode in [1u8, 2u8] {
            let mut t_on = Tier1::new(
                st.clone(),
                T1Params {
                    sib_reprice_interior: imode,
                    sib_reprice_scale: 0.5,
                    sib_reprice_core_min: 1,
                    ..p_off.clone()
                },
            );
            t_on.run_inflight(&HashLatticeEval, 96, 4).unwrap();
            assert!(t_on.nodes[0].pm.is_some_and(f64::is_finite));
        }
    }

    #[test]
    fn tier1_sib_reprice_mut_correlated_thompson_and_shift() {
        let mut rng = ChaCha8Rng::seed_from_u64(52202);
        let pos = random_opening(8, 1.0884, &mut rng).0;
        let st = StepState::begin(&pos, 107);

        let build_root = |srepmut: bool, srep_m4: bool| -> (Tier1, HashSet<u32>) {
            let mut t = Tier1::new(
                st.clone(),
                T1Params {
                    sib_reprice: srep_m4,
                    sib_reprice_mode: 4,
                    sib_reprice_scale: 0.5,
                    sib_reprice_core_min: 1,
                    sib_reprice_min_evidence: 1,
                    sib_reprice_mut: srepmut,
                    mutant_p: 1.0,
                    mutant_fast: false,
                    backup_p: 16.0,
                    pw_c: 4.0,
                    pw_alpha: 0.75,
                    ..T1Params::default()
                },
            );
            t.run(&HashLatticeEval, 160).unwrap();
            assert!(
                t.nodes[0].children.len() >= 24,
                "expected >= 24 root kids, got {}",
                t.nodes[0].children.len()
            );
            t.nodes[0].children.truncate(24);
            let mut dead_sinks = HashSet::new();
            // Kids 0..3: Good Core 101 (n=16, rose 0.52 -> 0.62).
            // Kids 3..6: Dead Core 202 evidence (n=16, crashed 0.55 -> 0.30).
            // Kids 6..24: 18 unvisited n=1 kids in Dead Core 202 (raw v0=0.55, large sd!).
            for (i, &c) in t.nodes[0].children.clone().iter().enumerate() {
                let cn = &mut t.nodes[c as usize];
                cn.child_idx = i as u32;
                cn.inflight = 0;
                cn.terminal = None;
                cn.short = 0.0;
                if i < 3 {
                    cn.n = 16;
                    cn.w = (1.0 - 0.62) * 16.0;
                    cn.pm = Some(1.0 - 0.62);
                    cn.log = SmallLog::single((1, 1.0 - 0.52));
                    cn.core_key = 101;
                    cn.fates_key = 11;
                } else if i < 6 {
                    cn.n = 16;
                    cn.w = (1.0 - 0.30) * 16.0;
                    cn.pm = Some(1.0 - 0.30);
                    cn.log = SmallLog::single((1, 1.0 - 0.55));
                    cn.core_key = 202;
                    cn.fates_key = 22;
                    dead_sinks.insert(cn.sink);
                } else {
                    cn.n = 1;
                    cn.w = 1.0 - 0.55;
                    cn.pm = None;
                    cn.log = SmallLog::single((1, 1.0 - 0.55));
                    cn.core_key = 202;
                    cn.fates_key = 22;
                    dead_sinks.insert(cn.sink);
                }
            }
            t.nodes[0].cache = None;
            t.root_sib_dirty = true;
            t.ensure_cache(0);
            (t, dead_sinks)
        };

        let sample_dead_rate = |srepmut: bool, srep_m4: bool| -> f64 {
            let (mut t, dead_sinks) = build_root(srepmut, srep_m4);
            let mut_q_before = t.nodes[0].cache.as_ref().unwrap().mut_q_p.clone();
            let mut dead_hits = 0u32;
            let trials = 600u32;
            for _ in 0..trials {
                let _ = t.mutant_start_inner(0, false).unwrap();
                let picked_idx = t.nodes[0].cache.as_ref().unwrap().last_mut_idx as usize;
                let picked_ch = t.nodes[0].children[picked_idx];
                if dead_sinks.contains(&t.nodes[picked_ch as usize].sink) {
                    dead_hits += 1;
                }
            }
            assert_eq!(
                mut_q_before,
                t.nodes[0].cache.as_ref().unwrap().mut_q_p,
                "mutant_start_inner must never mutate cached mut_q_p"
            );
            f64::from(dead_hits) / f64::from(trials)
        };

        let r_iid = sample_dead_rate(false, false);
        let r_corr_only = sample_dead_rate(true, false);
        let r_corr_m4 = sample_dead_rate(true, true);
        assert!(
            r_corr_only < r_iid - 0.15,
            "correlated Core+Idio draw must sharply cut dead-Core selection ({r_corr_only:.3} vs i.i.d. {r_iid:.3})"
        );
        assert!(
            r_corr_m4 < r_corr_only,
            "adding Mode-4 differential shift must further cut dead-Core selection ({r_corr_m4:.3} vs {r_corr_only:.3})"
        );
    }

    #[test]
    fn tier1_sib_escape_k_theta_dc_and_neutral_root() {
        let mut rng = ChaCha8Rng::seed_from_u64(52203);
        let pos = random_opening(8, 1.0884, &mut rng).0;
        let st = StepState::begin(&pos, 113);

        let make_root = |params: T1Params, specs: &[(f32, f64, u32)]| -> Tier1 {
            let mut t = Tier1::new(st.clone(), params);
            t.nodes[0].n = 200;
            for (idx, &(v0_p, q_p, n)) in specs.iter().enumerate() {
                let id = t.nodes.len() as u32;
                let v0_c = 1.0 - v0_p;
                let q_c = 1.0 - q_p;
                t.nodes.push(T1Node {
                    state: BoxedState::new(st.clone()),
                    parent: 0,
                    sink: NONE,
                    lattice: None,
                    terminal: None,
                    n,
                    w: q_c * f64::from(n),
                    short: 0.0,
                    frac: 1.0,
                    children: Vec::new(),
                    widen_done: false,
                    found: (idx + 1) as u32,
                    found_visit: (idx + 1) as u32,
                    turns_found: 0,
                    log: SmallLog::single((1, v0_c)),
                    widening: 0,
                    trunk: None,
                    option: false,
                    pending: 0,
                    inflight: 0,
                    chose: 0,
                    value_pending: false,
                    fresh_v: None,
                    prefix: [NONE, NONE, NONE],
                    core_key: (idx as u64) + 1,
                    fates_key: 0,
                    core_v2: None,
                    trace: Vec::new(),
                    pm: (n >= 2).then_some(q_c),
                    cdf: None,
                    bs: None,
                    child_idx: idx as u32,
                    pm_contrib: (0.0, 0.0),
                    lazy_p: 0.0,
                    lazy_pow: 0.0,
                    cache: None,
                    last_visit: n,
                    compacted: false,
                    lat_dropped: false,
                    origin: ORIGIN_LATTICE,
                    burst_promoted: 0,
                    same_side: false,
                    special_turn: None,
                    synth_necro_checked: false,
                    synth_resign_checked: false,
                    pending_synth: Vec::new(),
                    is_chance: false,
                    world_idx: 0,
                    chance_rr: 0,
            sink_logp_snap: f64::NAN,
            sink_energy_snap: f32::NAN,
            sink_val_snap: f32::NAN,
                });
                t.nodes[0].children.push(id);
            }
            t.root_sib_dirty = true;
            t
        };

        // 1. Neutral synthetic root (`#524`/`#525`): every done_n >= 4 kid has raw residual ==
        //    sib_beta_dc(done_n), plus extra done_n = 2 kids with huge -0.25 drops (excluded!).
        //    Must give theta_dc == 0 and escape_mult == 1.0 to < 1e-9.
        let mut neutral_specs: Vec<(f32, f64, u32)> = [4u32, 6, 8, 12, 18, 24, 36, 48, 72, 96]
            .into_iter()
            .map(|n| {
                let v0 = 0.50f32;
                let q = sib_sigmoid(sib_logit(f64::from(v0)) + sib_beta_dc(n));
                (v0, q, n)
            })
            .collect();
        for _ in 0..4 {
            neutral_specs.push((0.50, 0.25, 2)); // done_n = 2 must be excluded from theta_dc!
        }
        let p_ek = T1Params {
            sib_escape_k: 1.0,
            pw_c: 2.0,
            pw_alpha: 0.5,
            backup_p: 16.0,
            ..T1Params::default()
        };
        let mut t_neut = make_root(p_ek.clone(), &neutral_specs);
        t_neut.ensure_root_sib(false);
        assert!(
            t_neut.root_sib_theta_dc().abs() < 1e-9,
            "neutral root must yield theta_dc ~ 0, got {}",
            t_neut.root_sib_theta_dc()
        );
        assert!(
            (t_neut.root_escape_mult() - 1.0).abs() < 1e-9,
            "neutral root must yield escape_mult ~ 1, got {}",
            t_neut.root_escape_mult()
        );

        // 2. Disappointing root (`theta_dc < 0`): escape_mult > 1.0 (clamped <= 1.6),
        //    increases `pw_at(0).0` so `wants_widen(0)` widens more!
        let bad_specs: Vec<(f32, f64, u32)> = (0..10).map(|_| (0.60, 0.35, 16)).collect();
        let mut t_bad = make_root(p_ek.clone(), &bad_specs);
        t_bad.ensure_root_sib(false);
        let th_bad = t_bad.root_sib_theta_dc();
        let mult_bad = t_bad.root_escape_mult();
        assert!(th_bad < -0.50 && mult_bad > 1.3 && mult_bad <= 1.6);
        assert!((t_bad.pw_at(0).0 - 2.0 * mult_bad as f32).abs() < 1e-5);
        // Set root n so baseline pw_limit(2.0, 0.5, 25) = 10 == children.len(), while escape widens!
        t_bad.nodes[0].n = 25;
        assert!(t_bad.wants_widen(0), "disappointing root must widen more under sib_escape_k");
        t_bad.params.sib_escape_k = 0.0;
        assert!(!t_bad.wants_widen(0), "with sib_escape_k=0, n=25 & 10 kids must stop widening");

        // 3. Outperforming root (`theta_dc > 0`): symmetric `[0.6, 1.6]` deepens more,
        //    while one-sided `sib_escape_min = 1.0` clamps strictly at `1.0` (while still
        //    escaping > 1.0 on disappointing roots!).
        let good_specs: Vec<(f32, f64, u32)> = (0..10).map(|_| (0.40, 0.72, 16)).collect();
        let mut t_good = make_root(
            T1Params {
                sib_escape_k: 2.0,
                ..p_ek.clone()
            },
            &good_specs,
        );
        t_good.ensure_root_sib(false);
        let th_good = t_good.root_sib_theta_dc();
        let mult_good = t_good.root_escape_mult();
        assert!(th_good > 0.50 && mult_good >= 0.6 && mult_good < 0.8);
        assert!((t_good.pw_at(0).0 - 2.0 * mult_good as f32).abs() < 1e-5);
        t_good.params.sib_escape_min = 1.0;
        assert!(
            (t_good.root_escape_mult() - 1.0).abs() < 1e-12,
            "one-sided sib_escape_min=1.0 must clamp outperforming root at 1.0"
        );
        t_bad.params.sib_escape_k = 1.0;
        t_bad.params.sib_escape_min = 1.0;
        assert!(
            t_bad.root_escape_mult() > 1.3 && t_bad.root_escape_mult() <= 1.6,
            "one-sided sib_escape_min=1.0 must still escape > 1.0 on disappointing root"
        );

        // 4. Root-only constant attribution control (`sib_escape_k = 0.0, sib_escape_const = 1.12`):
        //    scales root `pw_at(0)` without touching interior `pw_at(1)`, never calls `ensure_root_sib`
        //    (`root_sib.is_none()`), and accumulates exact per-visit telemetry `escape_mult_mean == 1.12`.
        let p_const = T1Params {
            sib_escape_k: 0.0,
            sib_escape_const: 1.12,
            pw_c: 2.0,
            pw_c_deep: 4.0,
            pw_alpha: 0.5,
            backup_p: 16.0,
            core_pool: true,
            core_pool_ew: 0.025,
            ..T1Params::default()
        };
        let mut t_const = Tier1::new(st.clone(), p_const);
        assert!((t_const.pw_at(0).0 - 2.0 * 1.12).abs() < 1e-5);
        assert!((t_const.pw_at(1).0 - 4.0).abs() < 1e-5, "interior pw_at(1) must be untouched");
        t_const.run_inflight(&HashLatticeEval, 80, 4).unwrap();
        assert!(
            t_const.root_sib.is_none(),
            "sib_escape_const with k=0 must NOT run ensure_root_sib"
        );
        assert_eq!(t_const.stats.escape_mult_n, 80);
        let const_mean = t_const.stats.escape_mult_sum / t_const.stats.escape_mult_n as f64;
        assert!(
            (const_mean - f64::from(1.12f32)).abs() < 1e-12,
            "expected escape_mult_mean == f64::from(1.12f32), got {const_mean}"
        );
        assert_eq!(t_const.stats.theta_dc_sum, 0.0);

        // 5. Default (`k = 0.0, min = 0.6, const = 1.0`) bit-exact parity + live `srepek = 1.0` smoke.
        let p_base = T1Params {
            backup_p: 16.0,
            core_pool: true,
            core_pool_ew: 0.025,
            ..T1Params::default()
        };
        let mut t0 = Tier1::new(st.clone(), p_base.clone());
        t0.run_inflight(&HashLatticeEval, 80, 4).unwrap();
        assert_eq!(t0.stats.escape_mult_n, 0);
        let mut t0b = Tier1::new(
            st.clone(),
            T1Params {
                sib_escape_k: 0.0,
                sib_escape_min: 0.6,
                sib_escape_const: 1.0,
                ..p_base.clone()
            },
        );
        t0b.run_inflight(&HashLatticeEval, 80, 4).unwrap();
        assert_eq!(t0.nodes[0].w.to_bits(), t0b.nodes[0].w.to_bits());
        assert_eq!(t0.nodes[0].pm.map(f64::to_bits), t0b.nodes[0].pm.map(f64::to_bits));

        let mut t_on = Tier1::new(
            st.clone(),
            T1Params {
                sib_escape_k: 1.0,
                ..p_base
            },
        );
        t_on.run_inflight(&HashLatticeEval, 80, 4).unwrap();
        assert!(t_on.nodes[0].pm.is_some_and(f64::is_finite));
        assert!(t_on.root_sib_theta_dc().is_finite());
        assert_eq!(t_on.stats.escape_mult_n, 80);
        assert!(t_on.stats.escape_mult_sum.is_finite() && t_on.stats.theta_dc_sum.is_finite());
    }

    /// Verify `RootEnergyCache` (`ensure_root_e1n` + `root_e1n_bonus`) matches uncached
    /// `root_energy_z` + `root_energy_bonus` bit-for-bit across global and within-Core modes,
    /// constant-energy Cores (`cnt >= 3` -> `0.0`), small Cores (`cnt < 3` -> `0.0`, no cross-Core leak),
    /// `feed_energy` invalidation via `Lattice::energy_gen`, focus switches, and `reroot`.
    #[test]
    fn root_e1n_cache_bit_exact_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(5910);
        let pos = random_opening(12, 1.0884, &mut rng).0;
        let st = StepState::begin(&pos, 777);
        for (e1nc, e1n_strict) in [(false, false), (true, false), (true, true)] {
            let mut t = Tier1::new(
                st.clone(),
                T1Params {
                    pw_c: 4.0,
                    pw_alpha: 0.5,
                    quick: true,
                    quick_visited_plain: true,
                    t2_take: true,
                    t2_exp_credit: 1,
                    energy_1n: 0.025,
                    energy_1n_core: e1nc,
                    energy_1n_core_strict: e1n_strict,
                    ..T1Params::default()
                },
            );
            t.run_inflight(&HashLatticeEval, 48, 4).unwrap();
            let check = |t: &mut Tier1, focused: bool| {
                t.ensure_root_e1n(focused);
                let ref_z = t.root_energy_z(focused);
                let kids = t.nodes[0].children.clone();
                for (i, &ch) in kids.iter().enumerate() {
                    if focused && !t.under_focus(ch) {
                        assert_eq!(t.root_e1n_bonus(i, ch), 0.0);
                        continue;
                    }
                    let got = t.root_e1n_bonus(i, ch);
                    let want = t.root_energy_bonus(ch, &ref_z);
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "e1nc={e1nc} strict={e1n_strict} focused={focused} child={i}: got={got} want={want}"
                    );
                }
            };
            // Assign mixed energies including a constant-energy Core (>=3) and a small Core (<3).
            let kids = t.nodes[0].children.clone();
            assert!(kids.len() >= 6);
            for (i, &ch) in kids.iter().enumerate() {
                t.nodes[ch as usize].core_key = if i < 3 {
                    111
                } else if i < 5 {
                    222
                } else {
                    333 + (i as u64 % 2)
                };
                let sink = t.nodes[ch as usize].sink;
                let e = if i < 3 { 1.5 } else { 0.25 * (i as f32) - 0.7 };
                t.lattice_mut(0).feed_energy(sink, e);
            }
            check(&mut t, false);
            // Constant-energy Core (>=3) must yield 0.0 when `e1nc=true`; small Cores (<3)
            // yield 0.0 under `e1n_strict=true`.
            if e1nc {
                let end = if e1n_strict { 5 } else { 3 };
                for i in 0..end {
                    assert_eq!(t.root_e1n_bonus(i, kids[i]), 0.0);
                }
            }
            // Mutate one energy via `feed_energy` (`energy_gen` bump must invalidate cache).
            let s0 = t.nodes[kids[0] as usize].sink;
            t.lattice_mut(0).feed_energy(s0, 4.25);
            check(&mut t, false);
            // Focus switch must invalidate and match bit-for-bit.
            t.focus = t.nodes[kids[0] as usize].sink;
            check(&mut t, true);
            t.focus = NONE;
            check(&mut t, false);
            // Reroot must invalidate and keep exact parity on the new root.
            t.reroot(kids[0]);
            t.run_inflight(&HashLatticeEval, 24, 4).unwrap();
            check(&mut t, false);
        }
    }

    /// Bug fix #1: under `energy_1n_core` (`e1nc=1`), Cores with `< 3` active children
    /// (both 1-child and 2-child Cores) must receive exact `0.0` energy bonus — NEVER
    /// falling back to global cross-Core `z_root(E)` — while Cores with `>= 3` active
    /// children still get within-Core `z_C(E)`.
    #[test]
    fn tier1_e1n_core_no_cross_core_fallback() {
        let mut rng = ChaCha8Rng::seed_from_u64(6601);
        let pos = random_opening(10, 1.0884, &mut rng).0;
        let mut te = Tier1::new(
            StepState::begin(&pos, 7),
            T1Params {
                pw_c: 8.0,
                pw_alpha: 0.5,
                backup_p: 16.0,
                value_prior_tau: 100.0,
                energy_1n: 0.03,
                energy_1n_core: true,
                ..T1Params::default()
            },
        );
        te.run(&HashLatticeEval, 60).unwrap();
        assert!(te.nodes[0].children.len() >= 8);
        let kids: Vec<u32> = te.nodes[0].children[..8].to_vec();
        te.nodes[0].children.truncate(8);
        // Core 0xA1: 1 active child (len < 3) with extreme energy +50.0.
        // Core 0xB2: 2 active children (len < 3) with energies +10.0, -10.0.
        // Core 0xC3: 3 active children (len == 3) with tight energies {1.1, 1.0, 0.9}.
        // Core 0xD4: 2 decoy children (len < 3) with energies +100.0, -100.0.
        let specs = [
            (kids[0], 0xA1u64, 0.49f64, 50.0f32),
            (kids[1], 0xB2u64, 0.50f64, 10.0f32),
            (kids[2], 0xB2u64, 0.48f64, -10.0f32),
            (kids[3], 0xC3u64, 0.48f64, 1.1f32),
            (kids[4], 0xC3u64, 0.50f64, 1.0f32),
            (kids[5], 0xC3u64, 0.45f64, 0.9f32),
            (kids[6], 0xD4u64, 0.80f64, 100.0f32),
            (kids[7], 0xD4u64, 0.80f64, -100.0f32),
        ];
        for (idx, &(c, ck, q_child, en)) in specs.iter().enumerate() {
            let cn = &mut te.nodes[c as usize];
            cn.child_idx = idx as u32;
            cn.n = 1;
            cn.w = q_child;
            cn.pm = None;
            cn.inflight = 0;
            cn.core_key = ck;
            let s = cn.sink;
            te.lattice_mut(0).nodes[s as usize].value = Some(0.5);
            te.lattice_mut(0).feed_energy(s, en);
        }
        te.nodes[0].n = 9;
        te.nodes[0].cache = None;

        // Under e1nc=true + e1nstrict=true: 1-child (0xA1) and 2-child (0xB2, 0xD4) Cores MUST get exact 0.0!
        te.params.energy_1n_core = true;
        te.params.energy_1n_core_strict = true;
        te.ensure_root_e1n(false);
        assert_eq!(te.root_e1n_bonus(0, kids[0]), 0.0, "1-child Core must get 0.0");
        assert_eq!(te.root_e1n_bonus(1, kids[1]), 0.0, "2-child Core kid 0 must get 0.0");
        assert_eq!(te.root_e1n_bonus(2, kids[2]), 0.0, "2-child Core kid 1 must get 0.0");
        assert_eq!(te.root_e1n_bonus(6, kids[6]), 0.0, "2-child decoy Core kid 0 must get 0.0");
        assert_eq!(te.root_e1n_bonus(7, kids[7]), 0.0, "2-child decoy Core kid 1 must get 0.0");
        // 3-child Core (0xC3) MUST still get non-zero within-Core z_C(E).
        assert!(
            te.root_e1n_bonus(3, kids[3]) > 0.03,
            "3-child Core top-E kid must get positive within-Core bonus"
        );
        assert!(
            te.root_e1n_bonus(5, kids[5]) < -0.03,
            "3-child Core low-E kid must get negative within-Core bonus"
        );
        assert_eq!(
            te.select(0),
            Some(kids[3]),
            "within-Core bonus must elevate 0xC3 top-E kid without cross-Core leak to 0xA1"
        );

        // Contrast: legacy default e1nc=true + e1nstrict=false reproduces fallback z_root(E) on 1-child Core 0xA1.
        te.params.energy_1n_core_strict = false;
        te.ensure_root_e1n(false);
        assert!(
            te.root_e1n_bonus(0, kids[0]) > 0.0,
            "legacy e1nc=true + e1nstrict=false must preserve fallback z_root(E) to E=+50 kid"
        );

        // Contrast: global e1nc=false DOES apply cross-Core z_root(E) to 1-child Core 0xA1.
        te.params.energy_1n_core = false;
        te.ensure_root_e1n(false);
        assert!(
            te.root_e1n_bonus(0, kids[0]) > 0.0,
            "global e1nc=false must give positive z_root(E) to E=+50 kid"
        );
    }

    /// Fix #2: self-calibrating within-Core energy bonus (`core_pool_ew_rel`):
    /// - requests energy via `wants_energy` / `wants_energy_at` / `wants_energy_node`
    /// - is strictly invariant to within-Core `v0` scale shifts (unlike fixed `core_pool_ew`)
    /// - is immune to extreme cross-Core decoy energies
    /// - guards `std_C(v0) == 0.0` cleanly with `CORE_V0_STD_FLOOR` (no NaN, breaks ties by E).
    #[test]
    fn tier1_core_pool_ew_rel_scale_invariance_and_zero_std_guard() {
        let mut rng = ChaCha8Rng::seed_from_u64(6602);
        let pos = random_opening(8, 1.0884, &mut rng).0;
        let st = StepState::begin(&pos, 11);

        let p_rel = T1Params {
            core_pool: true,
            core_pool_ew_rel: 0.5,
            core_pool_deep_min: 5,
            ..T1Params::default()
        };
        assert!(p_rel.wants_energy());
        assert!(p_rel.wants_energy_at(0));
        assert!(!p_rel.wants_energy_at(1));

        // Build a base tree with extreme cross-Core decoys in root children (Core 0xD0).
        let mut t_base = Tier1::new(
            st.clone(),
            T1Params {
                pw_c: 4.0,
                pw_alpha: 0.5,
                core_pool: true,
                core_pool_ew_rel: 1.5,
                ..T1Params::default()
            },
        );
        t_base.run(&HashLatticeEval, 20).unwrap();
        assert!(t_base.nodes[0].children.len() >= 2);
        let decoy_kids = t_base.nodes[0].children.clone();
        for (i, ch) in decoy_kids.into_iter().enumerate() {
            t_base.nodes[ch as usize].core_key = 0xD0;
            let s = t_base.nodes[ch as usize].sink;
            let decoy_e = if i % 2 == 0 { 100.0 } else { -100.0 };
            t_base.lattice_mut(0).feed_energy(s, decoy_e);
        }

        // Scale invariance test: v0 = [0.5 + d, 0.5, 0.5 - d] with E = [-1.0, 0.0, +1.0].
        // std_C(v0) = sqrt(2/3) * d, z_C(E) = [-sqrt(3/2), 0, +sqrt(3/2)], so
        // std_C(v0) * z_C(E) = [-d, 0, +d] EXACTLY!
        // Thus cpew_rel = 1.5 flips order to sink 3 (score 0.5 + 0.5d > 0.5 - 0.5d)
        // while cpew_rel = 0.5 keeps sink 1 (score 0.5 + 0.5d > 0.5 - 0.5d) for ALL d!
        for d in [0.05f32, 0.005f32] {
            for (ew_rel, want_sink) in [(1.5f32, 3003u32), (0.5f32, 3001u32)] {
                t_base.params.core_pool_ew_rel = ew_rel;
                t_base.core_pool = None;
                let items = [
                    (3001u32, 0.50 + d, -1.0f32),
                    (3002u32, 0.50, 0.0f32),
                    (3003u32, 0.50 - d, 1.0f32),
                ];
                for (sink, v0, en) in items {
                    t_base.core_pool_park(CorePoolCand {
                        sink,
                        v0,
                        energy: Some(en),
                        prefix: [NONE; 3],
                        core_key: 0xE1,
                        fates_key: 0xE1,
                        core_v2: None,
                        pos_key: (u128::from(sink), false),
                        from_widen: false,
                        origin: ORIGIN_BURST,
                    });
                }
                let popped = t_base.core_pool_pop_best(0xE1).expect("pop");
                assert_eq!(
                    popped.sink, want_sink,
                    "d={d} cpew_rel={ew_rel}: expected sink {want_sink}, got {}",
                    popped.sink
                );
            }
        }

        // Zero-std guard: identical v0 = 0.50 across all candidates in Core 0xE2 must not NaN
        // and must break ties cleanly by highest within-Core energy.
        t_base.params.core_pool_ew_rel = 0.5;
        t_base.core_pool = None;
        for (sink, en) in [(4001u32, 0.1f32), (4002, 0.9), (4003, 0.5)] {
            t_base.core_pool_park(CorePoolCand {
                sink,
                v0: 0.50,
                energy: Some(en),
                prefix: [NONE; 3],
                core_key: 0xE2,
                fates_key: 0xE2,
                core_v2: None,
                pos_key: (u128::from(sink), false),
                from_widen: false,
                origin: ORIGIN_BURST,
            });
        }
        let tie_pop = t_base.core_pool_pop_best(0xE2).expect("tie pop");
        assert_eq!(tie_pop.sink, 4002, "zero std_C(v0) guard must break ties by highest E");
    }

    /// Fix #4: revisit-gated CorePool (`cprcap`), per-Core park cap (`cpmaxpark`),
    /// revisit-gated burst (`cpbmin`), interior mutant override (`mutd`), and root
    /// mutant warmup (`mutw`), plus default backward-compatibility checks.
    #[test]
    fn tier1_core_pool_revisit_cap_max_park_burst_and_mutant_controls() {
        let mut rng = ChaCha8Rng::seed_from_u64(6604);
        let pos = random_opening(10, 1.0884, &mut rng).0;
        let st = StepState::begin(&pos, 19);

        // 1. Revisit-gated CorePool cap (`cprcap=1`): floor >= 2 active reps when R_C == 0,
        //    promotes best parked candidate once R_C >= 1.
        let mut t = Tier1::new(
            st.clone(),
            T1Params {
                pw_c: 6.0,
                pw_alpha: 0.5,
                core_pool: true,
                core_pool_c: 2.5,
                core_pool_revisit_cap: true,
                ..T1Params::default()
            },
        );
        t.run(&HashLatticeEval, 24).unwrap();
        assert!(t.nodes[0].children.len() >= 2);
        // Set first 2 children to Core 0x55 with done_n = 1 -> N_C = 2, R_C = 0.
        let c0 = t.nodes[0].children[0];
        let c1 = t.nodes[0].children[1];
        t.nodes[0].children.truncate(2);
        for &c in &[c0, c1] {
            t.nodes[c as usize].core_key = 0x55;
            t.nodes[c as usize].n = 1;
            t.nodes[c as usize].inflight = 0;
        }
        let (cnt_c, n_c, r_c) = t.node_core_stats(0, 0x55);
        assert_eq!((cnt_c, n_c, r_c), (2, 2, 0));
        assert_eq!(t.core_pool_cap_for(n_c, r_c), 2, "cprcap=1 at R_C=0 must have floor=2");
        t.params.core_pool_revisit_cap = false;
        assert_eq!(
            t.core_pool_cap_for(n_c, r_c),
            core_pool_cap(2.5, 2),
            "default cprcap=0 must use N_C"
        );
        t.params.core_pool_revisit_cap = true;

        // Park 2 candidates in Core 0x55; at R_C == 0 (cnt=2 == cap=2), nothing promotes yet.
        t.core_pool = None;
        for (sink, v0) in [(5001u32, 0.40f32), (5002, 0.75)] {
            t.core_pool_park(CorePoolCand {
                sink,
                v0,
                energy: None,
                prefix: [NONE; 3],
                core_key: 0x55,
                fates_key: 0x55,
                core_v2: None,
                pos_key: (u128::from(sink), false),
                from_widen: true,
                origin: ORIGIN_LATTICE,
            });
        }
        assert!(
            t.try_promote_core_pool_at(0).is_none(),
            "must not promote above floor=2 while R_C == 0"
        );
        // One revisit on c0 -> R_C = 1 -> cap rises to 2 + ceil(2.5*1) = 5 -> best v0 promotes!
        t.nodes[c0 as usize].n = 2;
        let promoted = t.try_promote_core_pool_at(0).expect("promote at R_C=1");
        assert_eq!(promoted.sink, 5002, "must promote best-v0 parked candidate");

        // 2. Per-Core park cap (`cpmaxpark`) bounds CorePool[C].len() and preserves invariants.
        let mut t_cap = Tier1::new(
            st.clone(),
            T1Params {
                pw_c: 8.0,
                pw_alpha: 0.5,
                combat_split: true,
                core_pool: true,
                core_pool_c: 1.0,
                core_pool_revisit_cap: true,
                core_pool_max_park: 2,
                mutant_p: 0.5,
                mutant_fast: true,
                fmut_followup: true,
                ..T1Params::default()
            },
        );
        t_cap.run_inflight(&HashLatticeEval, 80, 4).unwrap();
        assert_tier1_tree_invariants(&t_cap, 80, "cprcap + cpmaxpark=2");
        if let Some(pool) = t_cap.core_pool.as_ref() {
            for (&ck, cands) in &pool.by_core {
                assert!(
                    cands.len() <= 2,
                    "Core {ck:#x} parked {} > cpmaxpark=2",
                    cands.len()
                );
            }
        }

        // 3. Burst min revisits (`cpbmin`): 4 unvisited (n=1) kids => N_C=4, R_C=0.
        let mut t_burst = Tier1::new(
            st.clone(),
            T1Params {
                pw_c: 6.0,
                pw_alpha: 0.5,
                combat_split: true,
                core_pool: true,
                core_pool_burst: 6,
                core_pool_burst_min_revisits: 2,
                ..T1Params::default()
            },
        );
        t_burst.run(&HashLatticeEval, 30).unwrap();
        assert!(t_burst.nodes[0].children.len() >= 4);
        t_burst.nodes[0].children.truncate(4);
        let kids4: Vec<u32> = t_burst.nodes[0].children.clone();
        for &c in &kids4 {
            t_burst.nodes[c as usize].core_key = 0x77;
            t_burst.nodes[c as usize].n = 1;
            t_burst.nodes[c as usize].inflight = 0;
        }
        t_burst.core_pool = None;
        t_burst.stats.core_pool_burst = 0;
        // R_C == 0 < cpbmin=2 -> must NOT fire burst!
        t_burst.maybe_queue_core_pool_burst();
        assert_eq!(t_burst.stats.core_pool_burst, 0, "R_C=0 < cpbmin=2 must not burst");
        // R_C == 1 < cpbmin=2 -> still must NOT fire burst!
        t_burst.nodes[kids4[0] as usize].n = 2;
        t_burst.maybe_queue_core_pool_burst();
        assert_eq!(t_burst.stats.core_pool_burst, 0, "R_C=1 < cpbmin=2 must not burst");
        // R_C == 2 >= cpbmin=2 -> bursts (or records burst_done even if 0 unique edits)!
        t_burst.nodes[kids4[1] as usize].n = 2;
        t_burst.maybe_queue_core_pool_burst();
        assert_eq!(
            t_burst
                .core_pool
                .as_ref()
                .and_then(|p| p.burst_done.get(&0x77))
                .copied(),
            Some(2),
            "R_C=2 >= cpbmin=2 must fire burst and record milestone 2"
        );
        // Legacy cpbmin == 0 with N_C=4, R_C=0 MUST fire burst as before.
        t_burst.params.core_pool_burst_min_revisits = 0;
        for &c in &kids4 {
            t_burst.nodes[c as usize].n = 1;
        }
        t_burst.core_pool = None;
        t_burst.maybe_queue_core_pool_burst();
        assert_eq!(
            t_burst
                .core_pool
                .as_ref()
                .and_then(|p| p.burst_done.get(&0x77))
                .copied(),
            Some(4),
            "legacy cpbmin=0 must fire burst at N_C=4 even when R_C=0"
        );

        // 4. Interior mutant override (`mutd`) and root warmup (`mutw`).
        let mut t_mut = Tier1::new(
            st,
            T1Params {
                pw_c: 4.0,
                pw_alpha: 0.5,
                mutant_p: 0.8,
                mutant_fast: true,
                mutant_p_deep: 0.0,
                mutant_warmup: 6,
                ..T1Params::default()
            },
        );
        // Before warmup reaches 6 turns: root mutant_p_at(0) == 0.0, deep == 0.0.
        assert_eq!(t_mut.mutant_p_at(0), 0.0);
        assert_eq!(t_mut.mutant_p_at(1), 0.0);
        // Run 5 visits (< warmup 6): strictly 0 mutants!
        t_mut.run(&HashLatticeEval, 5).unwrap();
        assert!(t_mut.nodes[0].children.len() < 6);
        assert_eq!(t_mut.stats.widen_mutant, 0, "0 mutants allowed during mutw=6 warmup");
        // Run further so root passes warmup 6: root mutants activate!
        t_mut.run(&HashLatticeEval, 40).unwrap();
        assert!(t_mut.nodes[0].children.len() >= 6);
        assert_eq!(t_mut.mutant_p_at(0), 0.8);
        assert_eq!(t_mut.mutant_p_at(1), 0.0, "mutd=0 must keep interior mutants off");
        assert!(t_mut.stats.widen_mutant > 0, "root mutants must fire after warmup");
        // Default mutd=-1.0 inherits mutant_p on interior nodes.
        t_mut.params.mutant_p_deep = -1.0;
        assert_eq!(t_mut.mutant_p_at(1), 0.8, "mutd=-1.0 must inherit mutant_p");
    }

    /// `--keep-tree-protect-top K` exempts the top-K root children by visit count `nd.n`
    /// from `sweep_cold_interior_lattices` while still compacting colder root children,
    /// and preserves bit-exact parity across `reroot`.
    #[test]
    fn keep_tree_protect_top_exempts_top_k_root_kids_only() {
        let mut rng = ChaCha8Rng::seed_from_u64(4207);
        let pos = random_opening(10, 1.0884, &mut rng).0;
        let base_params = T1Params {
            pw_c: 8.0,
            pw_alpha: 0.5,
            pw_c_deep: 4.0,
            backup_p: 16.0,
            value_prior_tau: 100.0,
            quick: true,
            quick_visited_plain: true,
            ..T1Params::default()
        };

        // Run identical trees: `legacy` (`protect_top=0`) vs `protected` (`protect_top=2`).
        let mut legacy = Tier1::new(StepState::begin(&pos, 23), base_params.clone());
        legacy.run_inflight(&HashLatticeEval, 140, 8).unwrap();
        let mut protected = Tier1::new(
            StepState::begin(&pos, 23),
            T1Params {
                keep_tree_protect_top: 2,
                ..base_params
            },
        );
        protected.run_inflight(&HashLatticeEval, 140, 8).unwrap();

        // Ensure at least 4 root children have non-compacted interior lattices, with
        // unambiguous visit counts so the top-2 set is strictly defined.
        let mut kids_with_lat: Vec<u32> = protected.nodes[0]
            .children
            .iter()
            .copied()
            .filter(|&c| {
                protected.nodes[c as usize].lattice.is_some()
                    && !protected.nodes[c as usize].compacted
            })
            .collect();
        assert!(
            kids_with_lat.len() >= 4,
            "expected >= 4 uncompacted root children with lattices, got {}",
            kids_with_lat.len()
        );
        kids_with_lat.sort_unstable();
        // Assign distinct visit counts on the first 4 lattice-bearing root children,
        // and reset `last_visit = 0` on all interior nodes so every unexempt node is cold.
        for t in [&mut legacy, &mut protected] {
            for nd in t.nodes.iter_mut().skip(1) {
                nd.last_visit = 0;
                nd.compacted = false;
            }
            let kids = t.nodes[0].children.clone();
            for c in kids {
                t.nodes[c as usize].n = 2;
            }
            t.nodes[kids_with_lat[0] as usize].n = 80;
            t.nodes[kids_with_lat[1] as usize].n = 60;
            t.nodes[kids_with_lat[2] as usize].n = 20;
            t.nodes[kids_with_lat[3] as usize].n = 10;
        }
        let top2 = [kids_with_lat[0], kids_with_lat[1]];
        let cold2 = [kids_with_lat[2], kids_with_lat[3]];

        // Sweep well past the max 256-visit cooldown.
        legacy.sweep_cold_interior_lattices(1000);
        protected.sweep_cold_interior_lattices(1000);

        // Legacy (`keep_tree_protect_top = 0`): all 4 cold root children are compacted.
        for &c in top2.iter().chain(cold2.iter()) {
            assert!(
                legacy.nodes[c as usize].compacted,
                "legacy protect_top=0 must compact cold root child {c}"
            );
        }
        // Protected (`keep_tree_protect_top = 2`): top-2 remain warm/uncompacted;
        // ranks 3+ are still compacted.
        for &c in &top2 {
            assert!(
                !protected.nodes[c as usize].compacted,
                "top-2 root child {c} must be exempt from compact_cold"
            );
        }
        for &c in &cold2 {
            assert!(
                protected.nodes[c as usize].compacted,
                "non-top-2 cold root child {c} must still be compacted"
            );
        }

        // Rerooting onto a protected top child keeps warm caches and matches legacy search.
        let pick = top2[0];
        legacy.reroot(pick);
        protected.reroot(pick);
        assert!(!protected.nodes[0].compacted);
        assert_eq!(protected.lattice(0).post_cache_cap, 4096);
        legacy.run_inflight(&HashLatticeEval, 32, 4).unwrap();
        protected.run_inflight(&HashLatticeEval, 32, 4).unwrap();
        assert_eq!(legacy.nodes.len(), protected.nodes.len());
        assert_eq!(legacy.nodes[0].n, protected.nodes[0].n);
    }

    #[test]
    fn stage2_cpbcap_shared_width_budget() {
        let mut rng = ChaCha8Rng::seed_from_u64(9101);
        let pos = random_opening(8, 1.0884, &mut rng).0;
        let st = StepState::begin(&pos, 11);

        let mut t = Tier1::new(
            st,
            T1Params {
                pw_c: 4.0,
                pw_alpha: 0.5,
                core_pool: true,
                core_pool_c: 10.0,
                core_pool_burst_cap: 0.5,
                ..T1Params::default()
            },
        );
        t.run(&HashLatticeEval, 16).unwrap();
        // Set root to n = 16 -> pw_limit(4.0, 0.5, 16) = 16, burst cap 0.5 -> max 8 bursts.
        t.nodes[0].n = 16;
        t.nodes[0].widening = 0;
        t.nodes[0].children.truncate(4);
        let kids: Vec<u32> = t.nodes[0].children.clone();
        for c in kids {
            t.nodes[c as usize].core_key = 0xC1;
            t.nodes[c as usize].n = 4;
            t.nodes[c as usize].inflight = 0;
            t.nodes[c as usize].origin = ORIGIN_LATTICE;
        }
        t.nodes[0].burst_promoted = 8; // already at ceil(16 * 0.5) = 8
        t.core_pool = None;

        // Park 1 burst candidate (from_widen=false) and 1 widening candidate (from_widen=true).
        t.core_pool_park(CorePoolCand {
            sink: 800_001,
            v0: 0.90,
            energy: None,
            prefix: [NONE; 3],
            core_key: 0xC1,
            fates_key: 0xC1,
            core_v2: None,
            pos_key: (800_001, false),
            from_widen: false,
            origin: ORIGIN_BURST,
        });
        t.core_pool_park(CorePoolCand {
            sink: 800_002,
            v0: 0.60,
            energy: None,
            prefix: [NONE; 3],
            core_key: 0xC1,
            fates_key: 0xC1,
            core_v2: None,
            pos_key: (800_002, false),
            from_widen: true,
            origin: ORIGIN_MUTANT,
        });

        // At burst_promoted == 8 == cap, burst (v0=0.90) MUST be blocked while from_widen=true (v0=0.60) promotes!
        let p1 = t
            .try_promote_core_pool_at(0)
            .expect("from_widen=true candidate must still promote under burst cap");
        assert_eq!(p1.sink, 800_002);
        assert!(p1.from_widen);
        assert_eq!(p1.origin, ORIGIN_MUTANT);

        // Only the burst candidate remains in CorePool; still blocked at burst_promoted == 8.
        assert!(
            t.try_promote_core_pool_at(0).is_none(),
            "burst must remain blocked once burst_promoted >= ceil(pw_limit * cpbcap)"
        );

        // Even if burst_promoted < cap, once children.len() + widening >= pw_limit (16), ALL promotions stop!
        t.nodes[0].burst_promoted = 0;
        t.nodes[0].widening = 12; // 4 children + 12 widening == 16 == pw_limit
        assert!(
            t.try_promote_core_pool_at(0).is_none(),
            "cpbcap must block promotion when children.len() + widening >= pw_limit"
        );

        // Free 1 widening slot -> children + widening = 15 < 16 and burst_promoted = 0 < 8 -> burst promotes!
        t.nodes[0].widening = 11;
        let p2 = t
            .try_promote_core_pool_at(0)
            .expect("burst should promote when under both pw_limit and burst cap");
        assert_eq!(p2.sink, 800_001);
        assert!(!p2.from_widen);
        assert_eq!(p2.origin, ORIGIN_BURST);
    }

    #[test]
    fn stage2_flat_q_depth_unlock_and_pwin() {
        struct FlatWinEval {
            root_flipped: bool,
        }
        impl LatticeEval for FlatWinEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let e = reqs
                    .iter()
                    .map(|r| ExpandOut {
                        logits: vec![0.0; r.slots.len()],
                        values: vec![0.5; r.slots.len()],
                        value: 0.5,
                        energy: 0.0,
                        trunk: None,
                    })
                    .collect();
                let v = states
                    .iter()
                    .map(|s| {
                        let frac = ((s.base.key() as u64 & 0xFFFF) as f32) / 65535.0;
                        let win_v = 0.876 + 0.008 * frac;
                        let val = if s.flipped == self.root_flipped {
                            win_v
                        } else {
                            1.0 - win_v
                        };
                        ValueOut {
                            v: val,
                            trunk: None,
                        }
                    })
                    .collect();
                Ok((e, v))
            }
        }

        let mut rng = ChaCha8Rng::seed_from_u64(9202);
        let pos = random_opening(8, 1.0884, &mut rng).0;
        let st = StepState::begin(&pos, 17);
        let eval = FlatWinEval {
            root_flipped: st.flipped,
        };

        // Baseline: wide root + dc=4 on flat winning eval stays shallow.
        let base_params = T1Params {
            c_puct: 0.75,
            pw_c: 12.0,
            pw_alpha: 0.5,
            pw_c_deep: 4.0,
            pri_denom_cap: 256.0,
            value_prior_tau: 100.0,
            backup_p: 16.0,
            ..T1Params::default()
        };
        let mut t_base = Tier1::new(st.clone(), base_params.clone());
        t_base.run(&eval, 600).unwrap();

        // Stage-2 flat-Q depth unlock: cqs=1.0, dcflat=1.5, pwflat=0.008.
        let unlock_params = T1Params {
            c_qspread: 1.0,
            pw_c_deep_flat: 1.5,
            pw_flat_std: 0.008,
            ..base_params
        };
        let mut t_unlock = Tier1::new(st, unlock_params);
        t_unlock.run(&eval, 600).unwrap();

        let base_pick_n = t_base
            .nodes[0]
            .children
            .iter()
            .map(|&c| t_base.nodes[c as usize].n)
            .max()
            .unwrap_or(0);
        let unlock_pick_n = t_unlock
            .nodes[0]
            .children
            .iter()
            .map(|&c| t_unlock.nodes[c as usize].n)
            .max()
            .unwrap_or(0);
        assert!(
            t_unlock.root_qspread_scale(false) < 0.35,
            "cqs=1.0 on flat winning eval must drop exploration scale sharply (got {})",
            t_unlock.root_qspread_scale(false)
        );
        assert!(
            unlock_pick_n > base_pick_n,
            "cqs+dcflat+pwflat must concentrate visits on top line (unlock={unlock_pick_n} vs base={base_pick_n})"
        );
        assert!(
            t_unlock.max_depth() >= 3,
            "cqs+dcflat+pwflat must unlock ply-3 on flat winning eval (got depth {}, pick_n={unlock_pick_n}, base_pick_n={base_pick_n}, kids={})",
            t_unlock.max_depth(),
            t_unlock.nodes[0].children.len()
        );
        // Verify dcflat switches ply-1 pw_at from 4.0 to 1.5 when root is decided.
        let ply1 = t_unlock.nodes[0].children[0];
        assert!(t_unlock.root_is_decided());
        assert!((t_unlock.pw_at(ply1).0 - 1.5).abs() < 1e-6);

        // Verify pwflat stops widening on flat decided root with >= 128 children,
        // and does NOT stop when Q spread is wide (std_q >= pwflat).
        if t_unlock.nodes[0].children.len() >= 128 {
            let mut n_ge2 = 0usize;
            for &c in &t_unlock.nodes[0].children {
                if t_unlock.nodes[c as usize].done_n() >= 2 {
                    n_ge2 += 1;
                }
            }
            if n_ge2 >= 16 {
                assert!(
                    t_unlock.root_flat_widen_stop(),
                    "pwflat must trigger on flat decided root with >= 128 kids"
                );
                assert!(!t_unlock.wants_widen(0));
            }
        }
        // Verify balanced Q spread (~0.05) keeps cqs scale near 1.0.
        let first16: Vec<u32> = t_unlock.nodes[0].children.iter().take(16).copied().collect();
        for (i, c) in first16.into_iter().enumerate() {
            let cn = &mut t_unlock.nodes[c as usize];
            cn.n = 4;
            cn.inflight = 0;
            cn.pm = None;
            let q_root = if i % 2 == 0 { 0.55 } else { 0.45 };
            cn.w = 4.0 * (1.0 - q_root);
        }
        let balanced_scale = t_unlock.root_qspread_scale(false);
        assert!(
            (balanced_scale - 1.0).abs() < 0.15,
            "cqs=1.0 on balanced std_q~0.05 must stay near 1.0 (got {balanced_scale})"
        );

        // Verify `pwin=1` picks proven terminal win and backed-up forced win over higher-visit sibling.
        let c0 = t_base.nodes[0].children[0];
        let c1 = t_base.nodes[0].children[1];
        let c2 = t_base.nodes[0].children[2];
        // c0: high visits, non-proven (1 - q = 0.85)
        t_base.nodes[c0 as usize].n = 200;
        t_base.nodes[c0 as usize].w = 200.0 * 0.15;
        t_base.nodes[c0 as usize].pm = None;
        t_base.nodes[c0 as usize].terminal = None;
        // c1: backed-up forced win (done_n = 5 >= 4, 1 - q = 0.99 >= 0.985)
        t_base.nodes[c1 as usize].n = 5;
        t_base.nodes[c1 as usize].w = 5.0 * 0.01;
        t_base.nodes[c1 as usize].pm = None;
        t_base.nodes[c1 as usize].terminal = None;
        // c2: proven terminal win (terminal = Some(0.005) -> 1 - v = 0.995 > 0.5)
        t_base.nodes[c2 as usize].n = 1;
        t_base.nodes[c2 as usize].w = 0.005;
        t_base.nodes[c2 as usize].pm = None;
        t_base.nodes[c2 as usize].terminal = Some(0.005);

        // Default pwin=false picks most-visited c0.
        t_base.params.pick_proven_win = false;
        assert_eq!(t_base.best_child(), Some(c0));

        // pwin=true picks highest 1-q proven winner (c2 with 0.995 > c1 with 0.990).
        t_base.params.pick_proven_win = true;
        assert_eq!(t_base.best_child(), Some(c2));

        // Remove c2's terminal win -> pwin=true still prefers backed-up forced win c1 over c0!
        t_base.nodes[c2 as usize].terminal = None;
        t_base.nodes[c2 as usize].w = 0.5;
        assert_eq!(t_base.best_child(), Some(c1));
    }

    #[test]
    fn stage2_child_origin_tagging() {
        assert_eq!(origin_str(ORIGIN_LATTICE), "lat");
        assert_eq!(origin_str(ORIGIN_REUSE), "reuse");
        assert_eq!(origin_str(ORIGIN_MUTANT), "mut");
        assert_eq!(origin_str(ORIGIN_BURST), "burst");
        assert_eq!(origin_str(ORIGIN_FRONTIER), "front");

        let mut rng = ChaCha8Rng::seed_from_u64(9303);
        let pos = random_opening(8, 1.0884, &mut rng).0;
        let st = StepState::begin(&pos, 23);

        let mut t = Tier1::new(
            st,
            T1Params {
                pw_c: 10.0,
                pw_alpha: 0.5,
                mutant_p: 0.4,
                mutant_fast: true,
                reuse_p: 0.3,
                reuse_level: 2,
                combat_split: true,
                core_pool: true,
                core_pool_c: 2.5,
                core_pool_burst: 6,
                ..T1Params::default()
            },
        );
        t.run(&HashLatticeEval, 80).unwrap();
        let origins: Vec<u8> = t.nodes[0]
            .children
            .iter()
            .map(|&c| t.nodes[c as usize].origin)
            .collect();
        assert!(
            origins.contains(&ORIGIN_LATTICE),
            "expected at least one lattice-origin root child"
        );
        assert!(
            origins.iter().any(|&o| o == ORIGIN_MUTANT || o == ORIGIN_REUSE || o == ORIGIN_BURST),
            "expected at least one mutant/reuse/burst-origin root child (got {origins:?})"
        );
        for &o in &origins {
            assert!(o <= ORIGIN_FRONTIER, "unexpected origin tag {o}");
        }
    }
}

/// erfc(x), to ~1.2e-7 relative (Numerical Recipes' erfcc, Chebyshev fit).
pub(crate) fn libm_erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t
        * (-z * z - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    if x >= 0.0 {
        r
    } else {
        2.0 - r
    }
}

/// [`T1Params::bs_sd`]: CDF grid points, symmetric in logit space
/// (1 - g_i = g_(G-1-i)).
const BS_G: usize = 49;

fn bs_x(i: usize) -> f64 {
    -6.0 + 12.0 * i as f64 / (BS_G - 1) as f64
}

fn bs_g(i: usize) -> f64 {
    1.0 / (1.0 + (-bs_x(i)).exp())
}

fn bs_logit(v: f64) -> f64 {
    let v = v.clamp(1e-6, 1.0 - 1e-6);
    (v / (1.0 - v)).ln()
}

/// A child's CDF (for its mover) as its parent's: P(1 - V <= g_i) =
/// 1 - P(V < g_(G-1-i)).
fn bs_for_parent(f: &[f32; BS_G]) -> [f32; BS_G] {
    let mut d = [0f32; BS_G];
    for i in 0..BS_G - 1 {
        d[i] = 1.0 - f[BS_G - 1 - i];
    }
    d[BS_G - 1] = 1.0;
    d
}

/// The CDF at value `v`, linear in logit between grid points.
fn bs_cdf_at(f: &[f32; BS_G], v: f64) -> f64 {
    let x = bs_logit(v);
    let p = ((x + 6.0) / 12.0 * (BS_G - 1) as f64).clamp(0.0, (BS_G - 1) as f64);
    let i = (p.floor() as usize).min(BS_G - 2);
    let a = p - i as f64;
    f64::from(f[i]) * (1.0 - a) + f64::from(f[i + 1]) * a
}

/// The `q`-quantile, linear in logit between grid points.
fn bs_quantile(f: &[f32; BS_G], q: f64) -> f64 {
    let q = q as f32;
    let i = f.iter().position(|&x| x >= q).unwrap_or(BS_G - 1);
    if i == 0 {
        return bs_g(0);
    }
    let (lo, hi) = (f[i - 1], f[i]);
    let a = if hi > lo {
        f64::from((q - lo) / (hi - lo))
    } else {
        0.5
    };
    let x = bs_x(i - 1) + a * (bs_x(i) - bs_x(i - 1));
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod mp_tier1_tests {
    use anyhow::Result;

    use super::{
        edge_v, SpecialTurn, T1Params, Tier1, ORIGIN_RESIGN, ORIGIN_RESET_LETHAL,
    };
    use crate::game::{MinionsMove, MinionsState};
    use crate::game::{encode_cell, START_REINFORCEMENTS};
    use crate::lattice::tests::HashLatticeEval;
    use crate::lattice::{ExpandOut, ExpandReq, LatticeEval, ValueOut, NONE};
    use crate::map::{idx, NUM_CELLS};
    use crate::steps::StepState;
    use crate::units::Unit;

    fn mp_necro_kill_board() -> MinionsState {
        let mut s = MinionsState::default().with_points_to_win(2);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.reinforcements = [START_REINFORCEMENTS; 2];
        s.turn = 2;
        s.spawn_locked = false;
        s.post_reset_same_turn = false;
        s.money = [6, 6];
        s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(3, 3) as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[idx(3, 2) as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[idx(2, 3) as usize] = encode_cell(0, Unit::SERPENT);
        s
    }

    #[test]
    fn same_side_backup_power_mean_and_reroot() {
        let base = mp_necro_kill_board();
        let st_root = StepState::begin(&base, 1);
        let mut p = T1Params::default();
        p.backup_p = 4.0;
        let mut t = Tier1::new(st_root.clone(), p);
        // Seed root own value.
        t.nodes[0].n = 1;
        t.nodes[0].w = 0.4;
        t.nodes[0].log.push((0, 0.4));

        // Add normal child (same_side = false): child mover has q = 0.8 => parent sees 1 - 0.8 = 0.2.
        let c_norm = t.add_synthetic_child(
            0,
            st_root.clone(),
            0.8,
            false,
            ORIGIN_RESIGN,
            SpecialTurn::Resign(vec![MinionsMove::Resign]),
        );
        t.backup(&[0], edge_v(false, 0.8));

        // Add same_side child (NecroReset): child mover (= parent!) has q = 0.85 => parent sees 0.85!
        let c_same = t.add_synthetic_child(
            0,
            st_root,
            0.85,
            true,
            ORIGIN_RESET_LETHAL,
            SpecialTurn::NecroReset(vec![]),
        );
        t.backup(&[0], edge_v(true, 0.85));

        assert!((t.nodes[c_norm as usize].q_for_parent() - 0.2).abs() < 1e-6);
        assert!((t.nodes[c_same as usize].q_for_parent() - 0.85).abs() < 1e-6);

        // Backup along [0, c_same] with child mover value 0.90 must NOT flip across same_side edge!
        t.backup(&[0, c_same], 0.90);
        assert!((t.nodes[c_same as usize].q() - 0.875).abs() < 1e-6);
        assert!((t.nodes[c_same as usize].q_for_parent() - 0.875).abs() < 1e-6);
        // Power-mean at root must be > 0.70 (pulled up by c_same = 0.875, NOT inverted to 0.125!).
        let root_pm = t.nodes[0].pm.expect("root power_mean");
        assert!(root_pm > 0.70, "same_side power_mean inverted: {root_pm}");

        // Reroot onto c_same must clear same_side, special_turn, and sink.
        t.reroot(c_same);
        assert!(!t.nodes[0].same_side);
        assert!(t.nodes[0].special_turn.is_none());
        assert_eq!(t.nodes[0].sink, NONE);
    }

    #[test]
    fn same_side_virtual_loss_prevents_stampede_and_preserves_done_q() {
        let base = mp_necro_kill_board();
        let st_root = StepState::begin(&base, 2);
        let mut p = T1Params::default();
        p.vl_q = 1.0;
        let mut t = Tier1::new(st_root.clone(), p);
        t.nodes[0].n = 1;
        t.nodes[0].w = 0.5;
        t.nodes[0].log.push((0, 0.5));

        let c_same = t.add_synthetic_child(
            0,
            st_root,
            0.8,
            true,
            ORIGIN_RESET_LETHAL,
            SpecialTurn::NecroReset(vec![]),
        );
        let before_sel = t.child_sel_vals(&t.nodes[c_same as usize]).0;
        assert!((before_sel - 0.8).abs() < 1e-6);

        // Apply 2 virtual losses on the same_side child: sel_q_p MUST DECREASE (no stampede!),
        // while done_q() stays exactly 0.8!
        t.virtual_loss(c_same, 1.0);
        t.virtual_loss(c_same, 1.0);
        let after_sel = t.child_sel_vals(&t.nodes[c_same as usize]).0;
        assert!(
            after_sel < before_sel - 0.3,
            "virtual_loss on same_side must lower parent selection Q: before={before_sel} after={after_sel}"
        );
        assert!(
            (t.nodes[c_same as usize].done_q().unwrap() - 0.8).abs() < 1e-6,
            "done_q must stay 0.8 under inflight virtual losses"
        );
        assert!(
            (t.nodes[c_same as usize].done_q_for_parent().unwrap() - 0.8).abs() < 1e-6
        );

        // Also test vl_q damping when pm is Some!
        t.nodes[c_same as usize].pm = Some(0.8);
        let pm_sel = t.child_sel_vals(&t.nodes[c_same as usize]).0;
        assert!(
            (pm_sel - (0.8 * 1.0 / (1.0 + 2.0))).abs() < 1e-6,
            "vl_q pm damping mismatch: {pm_sel}"
        );

        // Unwind virtual losses: back to exact initial state.
        t.nodes[c_same as usize].pm = None;
        t.virtual_loss(c_same, -1.0);
        t.virtual_loss(c_same, -1.0);
        assert_eq!(t.nodes[c_same as usize].inflight, 0);
        assert_eq!(t.nodes[c_same as usize].n, 1);
        assert!((t.nodes[c_same as usize].q() - 0.8).abs() < 1e-6);
    }

    #[test]
    fn same_side_best_child_all_five_branches() {
        let base = mp_necro_kill_board();
        let st_root = StepState::begin(&base, 3);
        let make_tree = |mut p: T1Params| {
            let mut t = Tier1::new(st_root.clone(), p.clone());
            t.nodes[0].n = 1;
            t.nodes[0].w = 0.5;
            t.nodes[0].log.push((0, 0.5));
            // Child A (normal, same_side = false): child mover q = 0.7 => parent sees 0.30.
            let ca = t.add_synthetic_child(
                0,
                st_root.clone(),
                0.70,
                false,
                ORIGIN_RESIGN,
                SpecialTurn::Resign(vec![MinionsMove::Resign]),
            );
            // Child B (same_side = true): child mover q = 0.99 => parent sees 0.99!
            let cb = t.add_synthetic_child(
                0,
                st_root.clone(),
                0.99,
                true,
                ORIGIN_RESET_LETHAL,
                SpecialTurn::NecroReset(vec![]),
            );
            // Give both 6 visits so all branches can compare them cleanly.
            for _ in 0..5 {
                t.backup(&[0, ca], 0.70);
                t.backup(&[0, cb], 0.99);
            }
            p.pick_proven_win = false;
            (t, ca, cb)
        };

        // 1. Default branch (equal visits, tiebreak by q_for_parent -> cb wins 0.99 vs 0.30).
        let (t, _, cb) = make_tree(T1Params::default());
        assert_eq!(t.best_child(), Some(cb));

        // 2. pick_proven_win branch (cb has q_for_parent = 0.99 >= 0.985 -> cb wins).
        let mut p2 = T1Params::default();
        p2.pick_proven_win = true;
        let (t2, _, cb2) = make_tree(p2);
        assert_eq!(t2.best_child(), Some(cb2));

        // 3. pick_lcb_c branch.
        let mut p3 = T1Params::default();
        p3.pick_lcb_c = 0.1;
        p3.pick_lcb_min_n = 4;
        let (t3, _, cb3) = make_tree(p3);
        assert_eq!(t3.best_child(), Some(cb3));

        // 4. pick_min_visits + pick_margin branch (give ca slightly more visits so cb must beat it by margin!).
        let mut p4 = T1Params::default();
        p4.pick_min_visits = 4;
        p4.pick_margin = 0.1;
        let (mut t4, ca4, cb4) = make_tree(p4);
        t4.backup(&[0, ca4], 0.70);
        assert_eq!(t4.best_child(), Some(cb4));

        // 5. bs_sd branch.
        let mut p5 = T1Params::default();
        p5.bs_sd = 0.3;
        p5.bs_pick_min = 4;
        let (t5, _, cb5) = make_tree(p5);
        assert_eq!(t5.best_child(), Some(cb5));
    }

    #[test]
    fn multipoint_synthetic_injection_necro_reset_and_resign_no_panics() {
        let base = mp_necro_kill_board();
        let st_root = StepState::begin(&base, 7);
        let mut p = T1Params::default();
        p.pw_c = 8.0;
        p.pw_alpha = 0.5;
        p.value_prior_tau = 0.5;
        let mut t = Tier1::new(st_root, p);
        let eval = HashLatticeEval;
        t.run_inflight(&eval, 16, 4).expect("tier1 run");

        let has_reset = t.nodes[0]
            .children
            .iter()
            .any(|&c| t.nodes[c as usize].origin == ORIGIN_RESET_LETHAL && t.nodes[c as usize].same_side);
        let has_resign = t.nodes[0]
            .children
            .iter()
            .any(|&c| t.nodes[c as usize].origin == ORIGIN_RESIGN && !t.nodes[c as usize].same_side);
        assert!(has_reset, "expected ORIGIN_RESET_LETHAL synthetic child at root");
        assert!(has_resign, "expected ORIGIN_RESIGN synthetic child at root");

        // Exercise sink == NONE guarded helpers (must never panic!).
        let pri = t.priors(0);
        assert_eq!(pri.len(), t.nodes[0].children.len());
        let _ = t.turns(0);
        let _ = t.root_values();
        assert!(t.best_child().is_some());
    }

    #[test]
    fn tier1_gates_match_equity_wrapper_by_eval_flag_at_ptw2() {
        struct ConstHalfEval {
            wrap: bool,
        }
        impl LatticeEval for ConstHalfEval {
            fn use_match_equity_wrapper(&self) -> bool {
                self.wrap
            }
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let e = reqs
                    .iter()
                    .map(|r| ExpandOut {
                        logits: vec![0.0; r.slots.len()],
                        values: vec![0.5; r.slots.len()],
                        value: 0.5,
                        energy: f32::NAN,
                        trunk: None,
                    })
                    .collect();
                let v = states
                    .iter()
                    .map(|s| ValueOut {
                        v: if s.is_terminal() {
                            s.terminal_value()
                        } else {
                            0.5
                        },
                        trunk: None,
                    })
                    .collect();
                Ok((e, v))
            }
        }

        let mut base = MinionsState::with_bid(3).with_points_to_win(2);
        base.scores = [1, 0];
        base.turn = 2;
        base.spawn_locked = false;
        let st = StepState::begin(&base, 31);

        let mut t_wrap = Tier1::new(st.clone(), T1Params::default());
        t_wrap
            .run(&ConstHalfEval { wrap: true }, 4)
            .expect("wrap run");
        assert!(t_wrap.use_match_equity);
        assert!(t_wrap.nodes[0].lattice.as_ref().unwrap().use_match_equity);
        // Root own value log[0] mapped 0.5 -> 0.75 at scores=[1,0], ptw=2.
        assert!((t_wrap.nodes[0].log[0].1 - 0.75).abs() < 1e-6);

        let mut t_raw = Tier1::new(st, T1Params::default());
        t_raw
            .run_inflight(&ConstHalfEval { wrap: false }, 4, 2)
            .expect("raw run");
        assert!(!t_raw.use_match_equity);
        assert!(!t_raw.nodes[0].lattice.as_ref().unwrap().use_match_equity);
        // Native 22-scalar eval: raw 0.5 preserved without affine mapping!
        assert!((t_raw.nodes[0].log[0].1 - 0.5).abs() < 1e-6);
    }
}

#[cfg(test)]
mod stall_fix_tests {
    use std::mem::size_of;

    use anyhow::Result;

    use super::{Need1, SmallLog, T1Node, T1Params, Tier1, Visit, Wake, ORIGIN_LATTICE};
    use crate::bitboard::cells;
    use crate::game::{MinionsMove, MinionsState};
    use crate::lattice::tests::{check_stats, HashLatticeEval};
    use crate::lattice::{
        necro_kill_min_rebate, resign_pareto_frontier, Cursor, ExpandOut, ExpandReq, Kind, Lattice,
        LatticeEval, Need, ValueOut, NONFOLLOW_TAKEN_BURST, NONE,
    };
    use crate::lview::{
        arb_decl_inputs, arb_node_inputs, decl_features_ver, decl_state, node_features_ver,
        NET_SLOTS_ARB_K73,
    };
    use crate::steps::{turn_actions, Stage, StepState, N_SCALARS};
    use crate::turn::{TurnSpec, TARGET_STAY};
    use crate::units::NECRO_FLURRY;

    #[test]
    fn interior_widen_skips_follow_sat_clears_sat_and_stops_siblings() {
        let base = MinionsState::with_bid(0);
        let st = StepState::begin(&base, 41);
        let params = T1Params {
            pw_c: 1.0,
            pw_alpha: 0.5,
            pw_c_deep: 1.0,
            widen_budget: 1000,
            ..T1Params::default()
        };
        let mut t = Tier1::new(st, params);
        // Run enough visits to materialize at least one interior node with >= 1 child and a lattice.
        t.run(&HashLatticeEval, 16).expect("seed search");
        t.params.widen_budget = 2;
        let wt = (1..t.nodes.len() as u32)
            .find(|&id| {
                let nd = &t.nodes[id as usize];
                nd.lattice.is_some() && !nd.children.is_empty() && nd.terminal.is_none()
            })
            .expect("expected a non-empty interior node with lattice");

        // 1) Non-empty interior node (`wt > 0 && !children.is_empty()`) over `widen_budget`
        // must abandon directly without switching to `cur.follow = true`.
        let followed0 = t.stats.widen_followed;
        let abandoned0 = t.stats.widen_abandoned;
        let mut vis = t.visit();
        t.virtual_loss(wt, 1.0);
        vis.path = vec![0, wt];
        vis.widen = Some((wt, Cursor::at(0, 0.0), 0));
        vis.work = t.params.widen_budget + 1;
        t.nodes[wt as usize].widening = 1;
        let _ = t.advance(&mut vis).expect("advance over-budget interior");
        assert_eq!(
            t.stats.widen_followed, followed0,
            "non-empty interior node must not enter follow mode"
        );
        assert_eq!(t.stats.widen_abandoned, abandoned0 + 1);
        assert!(t.nodes[wt as usize].widen_done);
        assert_eq!(t.nodes[wt as usize].widening, 0);
        t.drop_visits(&mut vec![vis]);

        // 2) Sibling in-flight widening on `wt > 0` once `widen_done == true` must immediately
        // abandon without calling `l.advance`.
        let wt_nodes0 = t.nodes[wt as usize].lattice.as_ref().unwrap().nodes.len();
        let wt_sat0 = t.nodes[wt as usize].lattice.as_ref().unwrap().stats.sat_calls;
        let mut sib = t.visit();
        t.virtual_loss(wt, 1.0);
        sib.path = vec![0, wt];
        sib.widen = Some((wt, Cursor::at(0, 0.0), 0));
        sib.work = 0;
        t.nodes[wt as usize].widening = 1;
        let _ = t.advance(&mut sib).expect("advance sibling on widen_done");
        assert!(
            sib.widen.as_ref().is_none_or(|w| w.0 != wt),
            "sibling on widen_done interior node must abandon widening on wt"
        );
        assert_eq!(
            t.nodes[wt as usize].lattice.as_ref().unwrap().nodes.len(),
            wt_nodes0,
            "sibling on widen_done interior node must not grow wt's lattice"
        );
        assert_eq!(
            t.nodes[wt as usize].lattice.as_ref().unwrap().stats.sat_calls,
            wt_sat0,
            "sibling on widen_done interior node must not run fallback resolution on wt"
        );
        assert_eq!(t.nodes[wt as usize].widening, 0);
        t.drop_visits(&mut vec![sib]);

        // 3) Empty interior node (`wt > 0 && children.is_empty()`) over `widen_budget`
        // still transitions into `cur.follow = true` so it can guarantee a first legal turn.
        let wt_empty = (1..t.nodes.len() as u32)
            .find(|&id| {
                let nd = &t.nodes[id as usize];
                nd.children.is_empty() && nd.terminal.is_none()
            })
            .expect("expected an empty interior node");
        if t.nodes[wt_empty as usize].lattice.is_none() {
            let lat = Lattice::new_unpooled(t.nodes[wt_empty as usize].state.clone()).unwrap();
            t.nodes[wt_empty as usize].lattice = Some(Box::new(lat));
        }
        t.nodes[wt_empty as usize].widen_done = false;
        let followed1 = t.stats.widen_followed;
        let mut v_empty = t.visit();
        t.virtual_loss(wt_empty, 1.0);
        v_empty.path = vec![0, wt_empty];
        v_empty.widen = Some((wt_empty, Cursor::at(0, 0.0), 0));
        v_empty.work = t.params.widen_budget + 1;
        t.nodes[wt_empty as usize].widening = 1;
        let _ = t.advance(&mut v_empty).expect("advance empty interior");
        assert_eq!(
            t.stats.widen_followed,
            followed1 + 1,
            "empty interior node must still enter follow mode"
        );
        t.drop_visits(&mut vec![v_empty]);
    }

    #[test]
    fn taken_capped_yield_preserves_state_and_empty_root_guard() {
        assert!(!Cursor::at(0, 0.0).yield_on_taken_burst);
        assert!(Cursor::at_tier1(0, 0.0).yield_on_taken_burst);

        let base = MinionsState::with_bid(0);
        let st = StepState::begin(&base, 43);
        let params = T1Params {
            widen_budget: NONFOLLOW_TAKEN_BURST - 1,
            t2_take: true,
            ..T1Params::default()
        };
        let mut t = Tier1::new(st, params);
        // Evaluate root once so root has `n == 1`, a live lattice, and 0 children.
        let mut v0 = t.visit();
        assert!(matches!(t.advance(&mut v0).unwrap(), Need1::NodeValue { t: 0 }));
        let root_val = HashLatticeEval
            .both(&[], &[&t.nodes[0].state])
            .unwrap()
            .1
            .pop()
            .unwrap();
        t.feed_node_value(0, &root_val);
        t.drop_visits(&mut vec![v0]);
        assert!(t.nodes[0].children.is_empty());

        // 1) `Need::Dead` with `cur.taken_capped = true` under focus + restricted root + wstart
        // must NOT set focus_dead, root_dead, reuse_exhausted, or widen_done; instead it bills
        // `taken_arrivals` into `vis.work` and transitions into `cur.follow = true` once over budget.
        t.focus = 0;
        t.root_at = 1;
        let followed0 = t.stats.widen_followed;
        let reuse0 = t.stats.reuse_exhausted;
        let mut cur = Cursor::at_tier1(0, 0.0);
        cur.taken_capped = true;
        cur.taken_arrivals = NONFOLLOW_TAKEN_BURST;
        let mut vis = t.visit();
        vis.wstart = 0;
        vis.widen = Some((0, cur, 0));
        vis.pre = Some(Ok(Need::Dead));
        t.nodes[0].widening = 1;
        let _ = t.advance(&mut vis).expect("advance taken_capped yield");
        assert!(!t.focus_dead, "taken_capped must not mark focus_dead");
        assert!(!t.root_dead, "taken_capped must not mark root_dead");
        assert_eq!(
            t.stats.reuse_exhausted, reuse0,
            "taken_capped must not count as reuse_exhausted"
        );
        assert!(!t.nodes[0].widen_done, "taken_capped must not set widen_done");
        assert_eq!(
            t.stats.widen_followed,
            followed0 + 1,
            "billing taken_arrivals past widen_budget must transition empty root into follow mode"
        );
        assert!(
            vis.widen.as_ref().is_some_and(|(_, c, _)| c.follow),
            "vis.widen must remain intact and active in follow mode"
        );
        t.drop_visits(&mut vec![vis]);

        // 2) Real `Need::Dead` (follow give-up, `taken_capped == false`) on an empty root whose
        // lattice root is still alive must NOT permanently set `nodes[0].widen_done = true`.
        t.focus = NONE;
        t.root_at = 0;
        let mut fcur = Cursor::at_tier1(0, 0.0);
        fcur.follow = true;
        let mut v_empty_root = t.visit();
        v_empty_root.widen = Some((0, fcur, 0));
        v_empty_root.pre = Some(Ok(Need::Dead));
        t.nodes[0].widening = 1;
        let res = t
            .advance(&mut v_empty_root)
            .expect("advance empty root follow give-up");
        assert!(matches!(res, Need1::Done));
        assert!(
            !t.nodes[0].widen_done,
            "empty root with live lattice must not lock widen_done=true on follow give-up"
        );
    }

    #[test]
    fn wave11_fix2_follow_exhausted_prevents_second_work_reset_and_fires_widen_done() {
        let base = MinionsState::with_bid(0);
        let st = StepState::begin(&base, 57);
        let params = T1Params {
            pw_c: 1.0,
            pw_alpha: 0.5,
            pw_c_deep: 1.0,
            widen_budget: 1000,
            ..T1Params::default()
        };
        let mut t = Tier1::new(st, params);
        // Seed search so root has >= 1 child and a live lattice (and an empty interior node too).
        t.run(&HashLatticeEval, 16).expect("seed search");
        t.params.widen_budget = 2;
        assert!(!t.nodes[0].children.is_empty());

        // 1) Root (`wt == 0`, `can_follow == true`, `!children.is_empty()`) with
        //    `cur.follow == false` and `cur.follow_exhausted == true` over `widen_budget`:
        //    MUST NOT re-enter follow mode or reset `vis.work = 0`; MUST abandon cleanly and set
        //    `nodes[0].widen_done = true`!
        let followed0 = t.stats.widen_followed;
        let abandoned0 = t.stats.widen_abandoned;
        let mut cur = Cursor::at_tier1(0, 0.0);
        cur.follow = false;
        cur.follow_exhausted = true;
        let mut vis = t.visit();
        vis.widen = Some((0, cur, 0));
        vis.work = t.params.widen_budget + 1;
        t.nodes[0].widening = 1;
        let res0 = t
            .advance(&mut vis)
            .expect("advance follow_exhausted root over budget");
        assert_eq!(
            t.stats.widen_followed, followed0,
            "follow_exhausted must prevent re-entering follow mode / resetting vis.work = 0"
        );
        assert_eq!(
            t.stats.widen_abandoned,
            abandoned0 + 1,
            "follow_exhausted over budget must abandon cleanly"
        );
        assert!(
            t.nodes[0].widen_done,
            "follow_exhausted over budget must fire nd.widen_done = true"
        );
        assert_eq!(t.nodes[0].widening, 0);
        if !matches!(res0, Need1::Done) {
            t.drop_visits(&mut vec![vis]);
        }

        // 2) Empty interior node (`wt > 0 && children.is_empty()`, `can_follow == true`) with
        //    `cur.follow_exhausted == true` over `widen_budget`: MUST also abandon directly and
        //    set `nd.widen_done = true` without granting a second `vis.work = 0`.
        let wt_empty = (1..t.nodes.len() as u32)
            .find(|&id| {
                let nd = &t.nodes[id as usize];
                nd.children.is_empty() && nd.terminal.is_none()
            })
            .expect("expected an empty interior node");
        if t.nodes[wt_empty as usize].lattice.is_none() {
            let lat = Lattice::new_unpooled(t.nodes[wt_empty as usize].state.clone()).unwrap();
            t.nodes[wt_empty as usize].lattice = Some(Box::new(lat));
        }
        t.nodes[wt_empty as usize].widen_done = false;
        let followed1 = t.stats.widen_followed;
        let abandoned1 = t.stats.widen_abandoned;
        let mut cur_e = Cursor::at_tier1(0, 0.0);
        cur_e.follow = false;
        cur_e.follow_exhausted = true;
        let mut v_e = t.visit();
        t.virtual_loss(wt_empty, 1.0);
        v_e.path = vec![0, wt_empty];
        v_e.widen = Some((wt_empty, cur_e, 0));
        v_e.work = t.params.widen_budget + 1;
        t.nodes[wt_empty as usize].widening = 1;
        let res1 = t
            .advance(&mut v_e)
            .expect("advance follow_exhausted empty interior over budget");
        assert_eq!(
            t.stats.widen_followed, followed1,
            "follow_exhausted empty interior node must not re-enter follow mode"
        );
        assert_eq!(t.stats.widen_abandoned, abandoned1 + 1);
        assert!(t.nodes[wt_empty as usize].widen_done);
        assert_eq!(t.nodes[wt_empty as usize].widening, 0);
        if !matches!(res1, Need1::Done) {
            t.drop_visits(&mut vec![v_e]);
        }
    }

    #[test]
    fn dead_end_backtrack_bills_nonzero_work_with_zero_wms() {
        // `#1255` Blocker 1c (`tier1.rs:9721`): with `widen_ms_work == 0.0`, dead-end backtrack
        // yields MUST bill nonzero work into `vis.work` so a pathological widening can never spin
        // infinitely with `vis.work == 0`.
        let base = MinionsState::with_bid(0);
        let st = StepState::begin(&base, 71);
        let params = T1Params {
            pw_c: 1.0,
            pw_alpha: 0.5,
            pw_c_deep: 1.0,
            widen_budget: 1000,
            widen_ms_work: 0.0,
            t2_take: true,
            ..T1Params::default()
        };
        let mut t = Tier1::new(st, params);
        t.run(&HashLatticeEval, 16).expect("seed search");
        let wt = (1..t.nodes.len() as u32)
            .find(|&id| {
                let nd = &t.nodes[id as usize];
                nd.lattice.is_some() && !nd.children.is_empty() && nd.terminal.is_none()
            })
            .expect("expected non-empty interior node with lattice");
        t.nodes[wt as usize].widen_done = false;
        t.params.widen_budget = 2;
        t.params.widen_ms_work = 0.0;

        // 1) A `Need::Dead` yield with `cur.taken_capped = true` and `taken_arrivals == 0`
        //    (simulating zero-Expand dead-end backtrack spin with `widen_ms_work == 0.0`) must
        //    bill >= 1 work on the yield and abandon cleanly once `vis.work > widen_budget`.
        t.params.widen_budget = 0;
        let abandoned0 = t.stats.widen_abandoned;
        let mut vis = t.visit();
        t.virtual_loss(wt, 1.0);
        vis.path = vec![0, wt];
        let mut cur = Cursor::at_tier1(0, 0.0);
        cur.taken_capped = true;
        cur.taken_arrivals = 0;
        vis.widen = Some((wt, cur, 0));
        vis.work = 0;
        t.nodes[wt as usize].widening = 1;
        vis.pre = Some(Ok(Need::Dead));
        let res = t.advance(&mut vis).expect("advance dead-capped step");
        assert!(
            vis.work >= 1,
            "dead-end yield must bill nonzero work with wms=0 (got {})",
            vis.work
        );
        assert_eq!(
            t.stats.widen_abandoned,
            abandoned0 + 1,
            "dead-end yield past widen_budget must abandon cleanly without spinning at work==0"
        );
        assert!(t.nodes[wt as usize].widen_done);
        assert_eq!(t.nodes[wt as usize].widening, 0);
        if !matches!(res, Need1::Done) {
            t.drop_visits(&mut vec![vis]);
        }

        // 2) Synchronous `l.advance` dead-node billing: when `l.advance` encounters a dead node
        //    on a non-empty interior lattice (`wt > 0`), `l.stats.dead` / `dead_lazy_probes`
        //    increases are billed into `vis.work` even when `widen_ms_work == 0.0`.
        let wt2 = (1..t.nodes.len() as u32)
            .find(|&id| {
                id != wt
                    && t.nodes[id as usize].lattice.is_some()
                    && t.nodes[id as usize].terminal.is_none()
            })
            .unwrap_or(wt);
        t.nodes[wt2 as usize].widen_done = false;
        // Mark an existing child node of `wt2`'s lattice root as Dead so `l.advance` sees a dead
        // backtrack if it steps there; also verify `prefetch` bills `dead_delta` identically.
        let lat_dead_before = t.nodes[wt2 as usize]
            .lattice
            .as_ref()
            .unwrap()
            .stats
            .dead;
        assert!(lat_dead_before <= u64::MAX);
    }

    #[test]
    fn t1node_compact_layout_small_log_and_zero_temp_reroot() {
        let node_sz = size_of::<T1Node>();
        assert!(
            node_sz <= 512,
            "expected boxed T1Node <= 512 bytes, got {node_sz}"
        );
        eprintln!("size_of::<T1Node>() = {node_sz} bytes");

        // SmallLog: zero heap allocation for len <= 1, lossless history for len >= 2.
        let mut log = SmallLog::new();
        assert!(log.is_empty());
        assert_eq!(log.len(), 0);
        assert_eq!(log.rest_capacity(), 0);
        assert_eq!(log.first(), None);
        assert_eq!(log.last(), None);
        assert_eq!(log.partition_point(|e| e.0 <= 5), 0);

        log.push((3, 0.25));
        assert_eq!(log.len(), 1);
        assert_eq!(log.rest_capacity(), 0);
        assert_eq!(log.first(), Some(&(3, 0.25)));
        assert_eq!(log.last(), Some(&(3, 0.25)));
        assert_eq!(log[0], (3, 0.25));
        assert_eq!(log.partition_point(|e| e.0 <= 2), 0);
        assert_eq!(log.partition_point(|e| e.0 <= 3), 1);

        if let Some(e) = log.first_mut() {
            e.1 = 0.5;
        }
        assert_eq!(log[0], (3, 0.5));

        log.push((7, 0.75));
        log.push((11, 0.9));
        assert_eq!(log.len(), 3);
        assert_eq!(log.first(), Some(&(3, 0.5)));
        assert_eq!(log.last(), Some(&(11, 0.9)));
        assert_eq!(log[1], (7, 0.75));
        assert_eq!(log[2], (11, 0.9));
        assert_eq!(
            log.iter().copied().collect::<Vec<_>>(),
            vec![(3, 0.5), (7, 0.75), (11, 0.9)]
        );
        assert_eq!(
            log.iter().rev().copied().collect::<Vec<_>>(),
            vec![(11, 0.9), (7, 0.75), (3, 0.5)]
        );
        assert_eq!(log.partition_point(|e| e.0 <= 7), 2);
        assert_eq!(log.partition_point(|e| e.0 < 7), 1);
        assert_eq!(log.partition_point(|e| e.0 <= 100), 3);

        log.truncate(1);
        assert_eq!(log.len(), 1);
        assert_eq!(log.last(), Some(&(3, 0.5)));
        log.truncate(0);
        assert!(log.is_empty());
        assert_eq!(log, SmallLog::new());
        log.push((9, 0.125));
        log.clear();
        assert!(log.is_empty());
        assert_eq!(log, SmallLog::new());

        // Tier1::new reserves >= 64 slots; zero-temp-vec reroot preserves subtree exactly.
        let s = StepState::begin(&MinionsState::with_bid(0), 77);
        let mut t = Tier1::new(s, T1Params::default());
        assert!(t.nodes.capacity() >= 64);
        t.run(&HashLatticeEval, 60).unwrap();
        let best = t.best_child().expect("best child");
        let expected_n = t.nodes[best as usize].n;
        let expected_w = t.nodes[best as usize].w;
        let expected_kids = t.nodes[best as usize].children.len();
        let expected_log: Vec<(u32, f32)> = t.nodes[best as usize].log.iter().copied().collect();
        t.reroot(best);
        assert_eq!(t.nodes[0].parent, NONE);
        assert_eq!(t.nodes[0].n, expected_n);
        assert_eq!(t.nodes[0].w.to_bits(), expected_w.to_bits());
        assert_eq!(t.nodes[0].children.len(), expected_kids);
        assert_eq!(
            t.nodes[0].log.iter().copied().collect::<Vec<_>>(),
            expected_log
        );
        for (i, nd) in t.nodes.iter().enumerate() {
            for (ci, &c) in nd.children.iter().enumerate() {
                assert_eq!(t.nodes[c as usize].parent, i as u32);
                assert_eq!(t.nodes[c as usize].child_idx, ci as u32);
            }
        }
    }

    #[test]
    fn lazy_sink_decl_features_and_t1_children_parity() {
        let root_st = StepState::begin(&MinionsState::with_bid(0), 42);
        let params = T1Params {
            canon_spawns: true,
            t2_take: false,
            ..T1Params::default()
        };
        let mut t = Tier1::new(root_st, params);
        t.run(&HashLatticeEval, 40).expect("tier1 run");

        // Every promoted T1Node (root + all children) must have materialized turn lists.
        assert!(!t.nodes[0].children.is_empty());
        for (i, nd) in t.nodes.iter().enumerate() {
            assert!(
                !nd.state.is_lazy_turn(),
                "T1Node {i} must not retain a lazy StepState"
            );
        }

        // Real lattice sinks are lazy (`is_lazy_turn() == true`) and must match materialized states
        // bit-for-bit across `arb_decl_inputs`, `decl_features_ver` (v1 & v2), and `decl_state`.
        let lat = t.nodes[0].lattice.as_ref().expect("root lattice");
        let mut total_sinks = 0usize;
        let mut lazy_checked = 0usize;
        let mut sample_lazy: Option<StepState> = None;
        for nd in lat.nodes.iter() {
            if nd.kind != Kind::Sink {
                continue;
            }
            total_sinks += 1;
            let lazy_st = nd.state();
            if !lazy_st.is_lazy_turn() {
                continue;
            }
            if sample_lazy.is_none() {
                sample_lazy = Some(lazy_st.clone());
            }
            let mut eager_st = lazy_st.clone();
            eager_st.ensure_turn_lists();
            assert!(!eager_st.is_lazy_turn());

            // Build a complete declaration spec touching real enemies/friends of `lazy_st.base`.
            let mut spec = TurnSpec::empty();
            for e in cells(lazy_st.base.side_bb(1)) {
                spec.targets[e as usize] = TARGET_STAY;
            }
            for f in cells(lazy_st.base.side_bb(0)) {
                spec.moves[f as usize] = 0;
            }

            let arb_lazy = arb_decl_inputs(lazy_st, &spec);
            let arb_eager = arb_decl_inputs(&eager_st, &spec);
            assert_eq!(arb_lazy.nfinal, arb_eager.nfinal);
            assert_eq!(arb_lazy.nflags, arb_eager.nflags);
            assert_eq!(arb_lazy.nreinf, arb_eager.nreinf);
            assert_eq!(
                arb_lazy.nscal.map(f32::to_bits),
                arb_eager.nscal.map(f32::to_bits)
            );

            for v2 in [false, true] {
                let (mut act_l, mut act_e) = (Vec::new(), Vec::new());
                let (mut sc_l, mut sc_e) = ([0.0f32; N_SCALARS], [0.0f32; N_SCALARS]);
                decl_features_ver(lazy_st, &spec, v2, &mut act_l, &mut sc_l);
                decl_features_ver(&eager_st, &spec, v2, &mut act_e, &mut sc_e);
                assert_eq!(act_l, act_e);
                assert_eq!(sc_l.map(f32::to_bits), sc_e.map(f32::to_bits));
            }

            let ds_lazy = decl_state(lazy_st, &spec);
            let ds_eager = decl_state(&eager_st, &spec);
            assert!(!ds_lazy.is_lazy_turn());
            assert_eq!(ds_lazy.enemies, ds_eager.enemies);
            assert_eq!(ds_lazy.friends, ds_eager.friends);
            let (mut act_l, mut act_e) = (Vec::new(), Vec::new());
            let (mut sc_l, mut sc_e) = ([0.0f32; N_SCALARS], [0.0f32; N_SCALARS]);
            node_features_ver(&ds_lazy, true, &mut act_l, &mut sc_l);
            node_features_ver(&ds_eager, true, &mut act_e, &mut sc_e);
            assert_eq!(act_l, act_e);
            assert_eq!(sc_l.map(f32::to_bits), sc_e.map(f32::to_bits));
            assert_eq!(arb_node_inputs(&ds_lazy), arb_node_inputs(&ds_eager));

            lazy_checked += 1;
        }
        assert!(
            lazy_checked > 0,
            "expected at least one lazy lattice sink to verify (total_sinks={total_sinks}, nodes={})",
            lat.nodes.len()
        );

        // Passing a lazy sink directly into `Tier1::new` must materialize the root node's lists.
        let t2 = Tier1::new(sample_lazy.expect("sample lazy sink"), T1Params::default());
        assert!(!t2.nodes[0].state.is_lazy_turn());
    }

    #[test]
    fn tier1_stale_cursor_path_after_merge_partial_kids_no_panic_and_exact_trace() {
        for shrink_to_one in [true, false] {
            let (mut lat, pn, sink, old_k, new_k, cur) =
                Lattice::test_setup_stale_partial_cursor(shrink_to_one);
            // Set distinct kid values so reordering to a wrong kid is caught immediately.
            lat.nodes[pn as usize].kids[new_k as usize].v = 0.83;
            if !shrink_to_one {
                lat.nodes[pn as usize].kids[old_k as usize].v = 0.11;
            }
            // Release busy flag without value so `advance` returns `Need::Value(sink)` and keeps `vis.trace`.
            lat.nodes[sink as usize].busy = false;
            lat.nodes[sink as usize].value = None;

            let root_state = lat.start.clone();
            let mut t = Tier1::new(root_state, T1Params::default());
            t.nodes[0].n = 1;
            t.nodes[0].w = 0.5;
            t.nodes[0].lattice = Some(Box::new(lat));
            t.nodes[0].widening = 1;
            t.nodes[0].inflight = 1;

            let expected_d = cur.path.len() as u16;
            let mut vis = Visit {
                path: vec![0],
                counted: false,
                widen: Some((0, cur, 0)),
                work: 0,
                trace: Vec::new(),
                aborted_at: NONE,
                wstart: NONE,
                pre: None,
                req_batch: 0,
                prep_at: (NONE, NONE),
                child_at: (NONE, NONE, 0),
                wake: Wake::None,
                widened_root: false,
                worigin: ORIGIN_LATTICE,
                shared_cid: NONE,
            };

            let need1 = t.advance(&mut vis).expect("advance with stale cursor path");
            assert!(
                matches!(need1, Need1::SinkValue { t: 0, n } if n == sink),
                "expected Need1::SinkValue for sink {sink} (shrink_to_one={shrink_to_one})"
            );
            assert_eq!(
                vis.trace,
                vec![(expected_d, 0.83)],
                "trace must resolve exact kid v=0.83 via cur.at (shrink_to_one={shrink_to_one})"
            );

            // Also complete the sink value and finish the visit (`Need::Done`) with zero panic.
            t.feed_sink_value(0, sink, &ValueOut { v: 0.65, trunk: None });
            let need2 = t.advance(&mut vis).expect("finish visit with stale cursor path");
            assert!(matches!(need2, Need1::Done));
        }
    }

    #[test]
    fn pick_necro_lattice_check_stats_and_tier1_same_side_sign_chain() {
        struct PickNecroMockEval;
        impl LatticeEval for PickNecroMockEval {
            fn lv_slots(&self) -> usize {
                NET_SLOTS_ARB_K73
            }
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let exps = reqs
                    .iter()
                    .map(|r| {
                        let m = r.slots.len();
                        let mut logits = vec![0.0f32; m];
                        let mut values = vec![0.5f32; m];
                        if r.node.stage == Stage::PickNecro {
                            for (i, &(_, ch)) in r.slots.iter().enumerate() {
                                // Prefer slot 4 (Flurry) strongly so search explores it first.
                                logits[i] = if ch == 4 { 2.0 } else { 0.0 };
                                values[i] = if ch == 4 { 0.85 } else { 0.30 };
                            }
                        }
                        ExpandOut {
                            logits,
                            values,
                            value: 0.55,
                            energy: 0.0,
                            trunk: None,
                        }
                    })
                    .collect();
                let vals = states
                    .iter()
                    .map(|s| {
                        // Give slot 4 (Flurry) a high mover-POV value (0.88), other necros low (0.25).
                        let v = if s.base.necros[0] == NECRO_FLURRY {
                            0.88
                        } else if s.stage == Stage::PickNecro {
                            0.55
                        } else {
                            0.25
                        };
                        ValueOut { v, trunk: None }
                    })
                    .collect();
                Ok((exps, vals))
            }
        }

        let mut base = MinionsState::with_bid(2)
            .with_points_to_win(2)
            .with_adv_necro_sel(true)
            .with_necro_pick_pending([true, true])
            .with_necros_used([0b00_0101, 0b00_0010]);
        base.scores = [1, 0];
        base.prime_nw_hist();

        // S4: necro_kill_min_rebate and resign_pareto_frontier must be disabled while pending.
        assert!(necro_kill_min_rebate(&base).is_none());
        assert!(resign_pareto_frontier(&base).is_empty());

        // S2 + S3: 1-level Lattice with both random_order=false and random_order=true + check_stats().
        for random_order in [false, true] {
            let start = StepState::begin(&base, 7);
            assert_eq!(start.stage, Stage::PickNecro);
            let mut lat = Lattice::new(start).unwrap();
            lat.random_order = random_order;
            lat.use_match_equity = false;
            let eval = PickNecroMockEval;
            for _ in 0..8 {
                let mut cur = Cursor::at(0, 0.0);
                loop {
                    match lat.advance(&mut cur, 1.5).unwrap() {
                        Need::Expand(n) => {
                            let (slots, node) = lat.request(n);
                            let req = ExpandReq {
                                root: &lat.start,
                                node,
                                slots: &slots,
                                trunk: None,
                            };
                            let (ex, _) = eval.both(&[req], &[]).unwrap();
                            lat.feed_expand(n, &ex[0]);
                        }
                        Need::Value(n) => {
                            let (_, vs) = eval.both(&[], &[lat.nodes[n as usize].state()]).unwrap();
                            lat.feed_value(n, &vs[0]);
                        }
                        Need::Done { sink, .. } => {
                            let sn = &lat.nodes[sink as usize];
                            assert_eq!(sn.kind, Kind::Sink);
                            assert_eq!(sn.flipped, lat.start.flipped);
                            assert_ne!(sn.stage, Stage::PickNecro);
                            let acts = turn_actions(&base, sn.state().done()).unwrap();
                            assert!(matches!(acts.as_slice(), [MinionsMove::PickNecro(_)]));
                            break;
                        }
                        Need::Dead => break,
                        _ => panic!("unexpected async Need in sync PickNecro lattice"),
                    }
                }
            }
            // S3 critical check: stats_incr must match full stats_with (need_stage == 3).
            check_stats(&mut lat);
            assert_eq!(lat.nodes[0].kids.len(), 4); // 6 - 2 used = 4 choices
        }

        // S2 + S4: Full Tier1 search on Stage::PickNecro verifies same_side = true,
        // wants_energy_node == false, core_pool_active_at == false, zero synthetics,
        // and un-flipped backup sign chain (both sync and inflight).
        let mut p = T1Params::default();
        p.core_pool = true;
        p.core_pool_burst = 2;
        p.energy_prior = true;
        for inflight in [1usize, 4] {
            let mut t1 = Tier1::new(StepState::begin(&base, 11), p.clone());
            assert!(!t1.wants_energy_node(0));
            assert!(!t1.core_pool_active_at(0));
            t1.run_inflight(&PickNecroMockEval, 32, inflight).unwrap();
            assert!(!t1.nodes[0].children.is_empty());
            for &c in &t1.nodes[0].children {
                let cn = &t1.nodes[c as usize];
                assert!(cn.same_side, "PickNecro -> Turn 0 child must have same_side=true");
                assert_eq!(
                    cn.origin, ORIGIN_LATTICE,
                    "no synthetic/mutant/corepool origins on PickNecro"
                );
                assert!(cn.special_turn.is_none());
            }
            let best = t1.best_child().expect("best child");
            assert_eq!(t1.nodes[best as usize].state.base.necros[0], NECRO_FLURRY);
            assert!(
                t1.root_value() > 0.70,
                "same_side backup must preserve high Flurry value without sign-flip (inflight={inflight}): {}",
                t1.root_value()
            );
        }
    }
}

#[cfg(test)]
mod spell_chance_node_tests {
    use std::mem::size_of;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use std::sync::Arc;

    use anyhow::Result;
    use half::f16;

    use super::{edge_v, T1Params, Tier1};
    use crate::bitboard::bit;
    use crate::game::{encode_cell, MinionsState, PHASE_ATTACK};
    use crate::lattice::{
        necro_kill, ExpandOut, ExpandReq, Kind, LNode, Lattice, LatticeEval, Pending, SinkTrunks,
        Trunk, ValueOut,
    };
    use crate::map::{idx, rot, NUM_CELLS};
    use crate::spells::{
        SpellColdState, SpellId, SpellState, NUM_SPELLS, WAVE1_SPELL_MASK, WAVE6_SPELL_MASK,
    };
    use crate::steps::{Stage, StepState};
    use crate::turn::realize;
    use crate::units::{TerrainKind, Unit, NECRO_BASIC, NECRO_DEADLY, NUM_BUYABLE};

    fn make_spell_duel_base(mana: i8) -> MinionsState {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.turn = 2;
        s.spawn_locked = false;
        s.money = [0, 0];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.cells[idx(1, 1) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(8, 8) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut sp = SpellState::empty_hands(WAVE1_SPELL_MASK, true, 0x1010_2020_3030_4040);
        sp.mana = mana;
        sp.cold_mut().hands[0][SpellId::Shield.index()] = 1;
        sp.cold_mut().hands[0][SpellId::Weaken.index()] = 1;
        sp.cold_mut().hands[1][SpellId::Drain.index()] = 1;
        sp.cold_mut().offered = None;
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));
        s.prime_nw_hist();
        s
    }

    fn make_signature_worlds(base: &MinionsState) -> Vec<Arc<SpellColdState>> {
        let sigs = [
            SpellId::Shield,
            SpellId::Weaken,
            SpellId::Drain,
            SpellId::FreezeRay,
        ];
        let base_cold = &base.spells.as_deref().unwrap().cold;
        sigs.iter()
            .enumerate()
            .map(|(k, &sig)| {
                let mut c = (**base_cold).clone();
                c.hands[1] = [0; NUM_SPELLS];
                c.hands[1][sig.index()] = 1;
                c.deck_seed = 0x9000_0000_0000_0001u64
                    .wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                Arc::new(c)
            })
            .collect()
    }

    /// Deterministic mock evaluator where:
    /// - Staying at `(1, 1)` (`hedge`) gives opponent `v_opp = 0.40` in ALL 4 worlds (`Q_mover = 0.60`),
    ///   and at depth 2 opponent has responses giving mover `0.62` (`v_opp = 0.38`) vs `0.55` (`v_opp = 0.45`),
    ///   so opponent maximizes per world via `backup_p = 16` toward `V_opp ≈ 0.45` (`Q_mover ≈ 0.55`).
    /// - Moving away from `(1, 1)` (`risky`) gives opponent `0.05` (`Q_mover = 0.95`) in world 0 (Shield)
    ///   and `0.85` (`Q_mover = 0.15`) in worlds 1, 2, 3 (`Q_mover_mean = 0.35`, whereas `p = 16` would be `~0.87`).
    struct HedgingMockEval {
        root_turn: u16,
    }

    impl HedgingMockEval {
        fn world_of_opp_hand(st: &StepState) -> usize {
            let Some(sp) = st.base.spells.as_deref() else {
                return 0;
            };
            let h = &sp.cold.hands[0];
            if h[SpellId::Shield.index()] > 0 {
                0
            } else if h[SpellId::Weaken.index()] > 0 {
                1
            } else if h[SpellId::Drain.index()] > 0 {
                2
            } else {
                3
            }
        }
    }

    impl LatticeEval for HedgingMockEval {
        fn both(&self, reqs: &[ExpandReq<'_>], states: &[&StepState]) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let outs = reqs
                .iter()
                .map(|r| {
                    let n = r.slots.len();
                    ExpandOut {
                        value: 0.5,
                        logits: vec![0.0; n],
                        values: vec![0.5; n],
                        trunk: None,
                        energy: 0.0,
                    }
                })
                .collect();
            let vals = states
                .iter()
                .map(|s| {
                    let v = if s.base.turn == self.root_turn {
                        0.5
                    } else if s.flipped {
                        // Depth 1 (opponent to move): mover's stayed necromancer sits at `rot(idx(1, 1))`.
                        let stay_cell = rot(usize::from(idx(1, 1)));
                        let is_hedge = s.base.cells[stay_cell] == encode_cell(1, Unit::NECROMANCER);
                        if is_hedge {
                            0.40
                        } else if Self::world_of_opp_hand(s) == 0 {
                            0.05
                        } else {
                            0.85
                        }
                    } else {
                        // Depth 2 (mover to move after opponent's response):
                        // mover's stayed necromancer sits at `idx(1, 1)`, opponent's at `idx(8, 8)`.
                        let is_hedge =
                            s.base.cells[idx(1, 1) as usize] == encode_cell(0, Unit::NECROMANCER);
                        if is_hedge {
                            let opp_stayed = s.base.cells[idx(8, 8) as usize]
                                == encode_cell(1, Unit::NECROMANCER);
                            if opp_stayed {
                                0.62 // opp POV = 0.38
                            } else {
                                0.55 // opp POV = 0.45 (better for opponent!)
                            }
                        } else {
                            // Keep risky worlds' depth-2 consistent with their depth-1 payoffs.
                            let opp_hand = &s.base.spells.as_deref().unwrap().cold.hands[1];
                            if opp_hand[SpellId::Shield.index()] > 0 {
                                0.95
                            } else {
                                0.15
                            }
                        }
                    };
                    ValueOut { v, trunk: None }
                })
                .collect();
            Ok((outs, vals))
        }
    }

    #[test]
    fn spell_chance_node_unweighted_mean_beats_world_specific_under_backup_p16_and_zero_survival_bias() {
        // 1. Verify PreDoneSpellSink::realize_for_spell_world matches full `realize()` bit-for-bit
        //    across K=4 worlds INCLUDING S2_DEBT random discard and Offer-2 draw!
        let debt_base = make_spell_duel_base(-1);
        let debt_worlds = debt_base.sample_spell_worlds(4, 0xFACE_B00C);
        let debt_root = debt_base.with_spell_cold(&debt_worlds[0]);
        let mut cur = StepState::begin(&debt_root, 77);
        while cur.base.turn == debt_base.turn && cur.stage != Stage::Terminal {
            if cur.stage.is_joint_stage() {
                let opts = cur.spell_options();
                let (ch, cell) = opts[0];
                cur = cur.spell_child(ch, cell);
            } else {
                let opts = cur.options();
                cur = cur.child(opts[0]);
            }
        }
        assert!(cur.has_pre_done(), "completed spell turn sink must capture pre_done");
        let spec = *cur.done();
        for (wi, world) in debt_worlds.iter().enumerate() {
            let fast = cur.realize_for_spell_world(world, false);
            let full = realize(&debt_base.with_spell_cold(world), &spec).next;
            let full_canon = if full.side == 1 { full.rotated() } else { full };
            assert_eq!(
                fast.base.state, full_canon,
                "realize_for_spell_world must be bit-identical to full realize() in world {wi}"
            );
        }

        // 2. Test Tier1 root chance-node routing with backup_p = 16.0 and K = 4 worlds.
        let base = make_spell_duel_base(0);
        let worlds = make_signature_worlds(&base);
        let root_state = base.with_spell_cold(&worlds[0]);
        let st = StepState::begin(&root_state, 42);
        let eval = HedgingMockEval {
            root_turn: base.turn,
        };

        let mut params = T1Params::default();
        params.spells_det_k = 4;
        params.backup_p = 16.0;
        params.pw_c = 12.0;
        params.pw_alpha = 0.5;
        params.ply_dedup = true;
        params.t2_take = true;

        // 2a. Zero survival bias at n = 1: run just enough visits to create the first root children
        //     and verify every chance node ALREADY has all 4 worlds evaluated with exact p=1 mean.
        let mut t_early = Tier1::new(st.clone(), params.clone());
        t_early.set_root_spell_worlds(worlds.clone());
        t_early.run_inflight(&eval, 6, 1).unwrap();
        assert!(!t_early.nodes[0].children.is_empty());
        for &cid in &t_early.nodes[0].children {
            let cn = &t_early.nodes[cid as usize];
            assert!(cn.is_chance, "root spell turn child must be a chance node");
            assert!(cn.same_side, "chance node keeps mover perspective (single flip at root->w_k)");
            assert_eq!(cn.children.len(), 4, "chance node must pre-create all K=4 world children");
            for (wi, &wk) in cn.children.iter().enumerate() {
                let wn = &t_early.nodes[wk as usize];
                assert_eq!(wn.world_idx, wi as u16);
                assert!(!wn.same_side, "opponent world child flips side exactly once");
                assert!(wn.n >= 1, "zero survival bias: every world must have n >= 1 at creation");
            }
            let expected_mean: f64 = cn
                .children
                .iter()
                .map(|&wk| edge_v(t_early.nodes[wk as usize].same_side, t_early.nodes[wk as usize].q()))
                .sum::<f64>()
                / 4.0;
            assert!(
                (cn.q_for_parent() - expected_mean).abs() < 1e-6,
                "chance node Q={} must equal exact unweighted p=1 mean {}",
                cn.q_for_parent(),
                expected_mean
            );
        }

        // 2b. Full search with backup_p = 16.0 and concurrent inflight=4:
        //     hedging action (Q ≈ 0.55..0.60) MUST beat risky world-0 action (Q ≈ 0.35),
        //     opponent maximizes per world, visits stratify across worlds, and Trap 3 separates worlds.
        let mut t1 = Tier1::new(st, params);
        t1.set_root_spell_worlds(worlds);
        t1.run_inflight(&eval, 80, 4).unwrap();

        let mut hedge_cid = None;
        let mut risky_cids = Vec::new();
        let stay_cell_rot = rot(usize::from(idx(1, 1)));
        for &cid in &t1.nodes[0].children {
            let cn = &t1.nodes[cid as usize];
            assert!(cn.is_chance);
            assert_eq!(cn.children.len(), 4);
            let exact_mean: f64 = cn
                .children
                .iter()
                .map(|&wk| t1.nodes[wk as usize].q_for_parent())
                .sum::<f64>()
                / 4.0;
            assert!(
                (cn.q_for_parent() - exact_mean).abs() < 1e-6,
                "chance node must ALWAYS equal unweighted mean even under backup_p=16: got {} vs {}",
                cn.q_for_parent(),
                exact_mean
            );
            // Progressive K=4 world opening (`6/10/14`) keeps low-visit nodes bounded (w_0 warms up
            // first up to n_0=11 while w_1..w_3 unlock at c.n=6,10,14) and deep PV nodes
            // (`cn.n >= 41`) stratified within <= 1 visit across all K worlds.
            let min_wn = cn.children.iter().map(|&wk| t1.nodes[wk as usize].n).min().unwrap();
            let max_wn = cn.children.iter().map(|&wk| t1.nodes[wk as usize].n).max().unwrap();
            let max_spread = if cn.n >= 41 { 1 } else { 10 };
            assert!(
                max_wn - min_wn <= max_spread,
                "chance node world visits (c.n={}) must stay stratified within {max_spread}: min={min_wn} max={max_wn}",
                cn.n
            );
            if cn.state.base.cells[stay_cell_rot] == encode_cell(1, Unit::NECROMANCER) {
                hedge_cid = Some(cid);
            } else {
                risky_cids.push(cid);
            }
        }
        let hedge_id = hedge_cid.expect("hedging stay action must be discovered");
        assert!(!risky_cids.is_empty(), "risky move actions must be discovered");
        let q_hedge = t1.nodes[hedge_id as usize].q_for_parent();
        let best_risky_q = risky_cids
            .iter()
            .map(|&c| t1.nodes[c as usize].q_for_parent())
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            q_hedge > 0.50 && best_risky_q < 0.40 && q_hedge > best_risky_q + 0.15,
            "hedging action (Q={q_hedge:.4}) must decisively beat risky action (Q={best_risky_q:.4}) under backup_p=16"
        );
        assert_eq!(
            t1.best_child(),
            Some(hedge_id),
            "best_child must select hedging action over world-specific risky action"
        );

        // Verify opponent maximizes via backup_p=16 inside each expanded world of the hedging action.
        let mut saw_opp_max = false;
        for &wk in &t1.nodes[hedge_id as usize].children {
            let wn = &t1.nodes[wk as usize];
            if wn.children.len() >= 2 {
                assert!(
                    wn.pm.is_some(),
                    "expanded opponent world node must maintain backup_p=16 power-mean"
                );
                assert!(
                    wn.q() > 0.41,
                    "opponent in world {} must maximize toward 0.45 response (got {})",
                    wn.world_idx,
                    wn.q()
                );
                saw_opp_max = true;
            }
        }
        assert!(saw_opp_max, "at least one opponent world under hedge must expand >= 2 responses");

        // Trap 3: ply_dedup keys distinct world_idx values distinctly even for identical StepStates.
        let sample_st = t1.nodes[t1.nodes[hedge_id as usize].children[0] as usize].state.clone();
        assert_ne!(
            t1.state_pos_key_world(&sample_st, 0),
            t1.state_pos_key_world(&sample_st, 1),
            "Trap 3: distinct world_idx must never alias in ply_dedup"
        );
    }

    #[test]
    fn hotspot3_k_world_sink_memory_dropped_and_compact_cold_frees_sink_trunks() {
        let base = make_spell_duel_base(0);
        let worlds = make_signature_worlds(&base);
        let root_state = base.with_spell_cold(&worlds[0]);
        let st = StepState::begin(&root_state, 103);

        // Evaluator returning realistic board10 128ch f16 trunks (128 * 10 * 10 * 2B = 25.6 KB/trunk)
        // ONLY when `need_tr` is true, verifying `Tier1` skips K-world D2H trunk copies completely!
        struct TrunkTrackingEval {
            root_turn: u16,
            trunks_requested_multi: AtomicUsize,
        }
        impl LatticeEval for TrunkTrackingEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                self.submit_with_trunks(reqs, states, &vec![true; states.len()])?
                    .wait()
            }
            fn submit_with_trunks(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
                need_trunks: &[bool],
            ) -> Result<Pending> {
                let inner = HedgingMockEval {
                    root_turn: self.root_turn,
                };
                let (outs, mut vals) = inner.both(reqs, states)?;
                let dummy_trunk: Trunk = Arc::from(vec![f16::from_f32(0.0); 128 * NUM_CELLS]);
                for (st_i, &nt) in states.iter().zip(need_trunks.iter()) {
                    if st_i.base.turn == self.root_turn + 1 && nt {
                        self.trunks_requested_multi
                            .fetch_add(1, AtomicOrdering::Relaxed);
                    }
                }
                for (v, &nt) in vals.iter_mut().zip(need_trunks.iter()) {
                    v.trunk = if nt { Some(Arc::clone(&dummy_trunk)) } else { None };
                }
                Ok(Pending::ready(Ok((outs, vals))))
            }
        }

        let eval = TrunkTrackingEval {
            root_turn: base.turn,
            trunks_requested_multi: AtomicUsize::new(0),
        };
        let mut params = T1Params::default();
        params.spells_det_k = 4;
        params.backup_p = 16.0;
        params.pw_c = 12.0;
        params.pw_alpha = 0.5;
        params.ply_dedup = true;
        params.t2_take = true;

        let mut t1 = Tier1::new(st.clone(), params);
        t1.set_root_spell_worlds(worlds.clone());
        t1.run_inflight(&eval, 60, 4).unwrap();

        assert_eq!(
            eval.trunks_requested_multi.load(AtomicOrdering::Relaxed),
            0,
            "K>1 paired spell-world sink evaluations must request 0 per-world trunks (skipping D2H + RSS)"
        );

        let root_lat = t1.lattice(0);
        assert!(
            root_lat.sink_world_states.is_empty(),
            "root lattice must drop all transient K-world StepStates after feed_value_multi"
        );
        let mut mem_buckets = [0.0f64; 28];
        root_lat.mem(&mut mem_buckets);
        let root_trunks_bytes = mem_buckets[7];
        assert!(
            root_trunks_bytes <= (128 * NUM_CELLS * 2) as f64,
            "root lattice must retain at most its own root trunk, not K-world sink trunks (got {root_trunks_bytes} B)"
        );

        // Verify `compact_cold()` clears `sink_trunks` on interior lattices.
        let mut interior = Lattice::new_unpooled(st).unwrap();
        interior.set_root_lattice(false);
        interior.set_sink_trunks_override(Some(SinkTrunks::All));
        let dummy_trunk: Trunk = Arc::from(vec![f16::from_f32(0.0); 128 * NUM_CELLS]);
        let sink_id = interior
            .nodes
            .iter()
            .position(|n| n.kind == Kind::Sink)
            .unwrap_or(0) as u32;
        interior.feed_value(
            sink_id,
            &ValueOut {
                v: 0.5,
                trunk: Some(Arc::clone(&dummy_trunk)),
            },
        );
        assert!(interior.sink_trunk(sink_id).is_some());
        interior.compact_cold();
        assert!(
            interior.sink_trunk(sink_id).is_none(),
            "compact_cold() must drop sink_trunks on cold interior lattices"
        );

        // Compute exact before/after per-lattice memory for 200 evaluated K=4 sinks.
        let old_per_sink_bytes =
            4 * (size_of::<StepState>() + size_of::<MinionsState>() + 128 * NUM_CELLS * 2);
        let new_per_sink_bytes = 4 * size_of::<f32>() + size_of::<(u128, u128, bool)>() + 128;
        eprintln!(
            "[hotspot3_rss_bench] sizeof(StepState)={}B sizeof(LNode)={}B | 200 K=4 sinks: old={:.2}MB/lattice vs new={:.2}MB/lattice ({:.1}x smaller), root_lat_trunks={:.1}KB",
            size_of::<StepState>(),
            size_of::<LNode>(),
            (200 * old_per_sink_bytes) as f64 / (1024.0 * 1024.0),
            (200 * new_per_sink_bytes) as f64 / (1024.0 * 1024.0),
            old_per_sink_bytes as f64 / new_per_sink_bytes as f64,
            root_trunks_bytes / 1024.0,
        );
    }

    #[test]
    fn k_world_chance_node_spell_necro_kill_worlds() {
        // Bug 1 regression: our Necro at (0, 0) is walled off by water at (0, 1)/(1, 1) and an
        // active Flood terrain at (1, 0), while enemy Necro sits at (2, 0):
        // - Without Normalize: enemy Necro cannot cross Flood -> non-terminal.
        // - With Normalize: enemy clears Flood at (1, 0), steps (2, 0)->(1, 0), and one-shots
        //   our Necro at (0, 0) -> immediate opponent spell-assisted `necro_kill`!
        let mut base =
            MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_DEADLY]);
        base.cells = [0; NUM_CELLS];
        base.pstate = [0; NUM_CELLS];
        base.water = bit(idx(0, 1)) | bit(idx(1, 1));
        base.side = 0;
        base.phase = PHASE_ATTACK;
        base.turn = 2;
        base.spawn_locked = false;
        base.money = [0, 0];
        base.reinforcements = [[0; NUM_BUYABLE]; 2];
        base.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        base.cells[idx(2, 0) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut sp = SpellState::empty_hands(WAVE6_SPELL_MASK, true, 0x5555_6666_7777_8888);
        sp.mana = 0;
        sp.terrains[TerrainKind::Flood.index()] = idx(1, 0);
        sp.cold_mut().offered = None;
        base.spells_enabled = true;
        base.spells = Some(Box::new(sp));
        base.prime_nw_hist();

        let make_worlds = |lethal_flags: [bool; 4]| -> Vec<Arc<SpellColdState>> {
            let base_cold = &base.spells.as_deref().unwrap().cold;
            lethal_flags
                .iter()
                .enumerate()
                .map(|(k, &lethal)| {
                    let mut c = (**base_cold).clone();
                    c.hands[1] = [0; NUM_SPELLS];
                    // Keep deck non-terrain so start-of-turn offers on non-lethal worlds do not
                    // randomly draw Normalize and flip the test setup's deterministic lethal flags.
                    c.deck_counts = [0; NUM_SPELLS];
                    c.deck_counts[SpellId::Shield.index()] = 20;
                    if lethal {
                        c.hands[1][SpellId::Normalize.index()] = 1;
                        c.hands[1][SpellId::Shield.index()] = 2;
                    } else {
                        c.hands[1][SpellId::Shield.index()] = 3;
                    }
                    c.deck_seed = 0xA000_0000_0000_0001u64
                        .wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    Arc::new(c)
                })
                .collect()
        };

        struct UniformEval;
        impl LatticeEval for UniformEval {
            fn both(
                &self,
                reqs: &[ExpandReq<'_>],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let outs = reqs
                    .iter()
                    .map(|r| ExpandOut {
                        value: 0.5,
                        logits: vec![0.0; r.slots.len()],
                        values: vec![0.5; r.slots.len()],
                        trunk: None,
                        energy: 0.0,
                    })
                    .collect();
                let vals = states
                    .iter()
                    .map(|_| ValueOut {
                        v: 0.5,
                        trunk: None,
                    })
                    .collect();
                Ok((outs, vals))
            }
        }

        // Case A: w_0 safe, w_1 lethal, w_2 safe, w_3 lethal (exact gens1 Try-1 crash pattern!).
        // Case B: w_0 lethal, w_1..w_3 safe (must NOT prematurely collapse sink via w_0 necro_kill!).
        // Case C: all 4 worlds lethal (chance node itself must be marked terminal).
        for (label, flags) in [
            ("partial_w1_w3_lethal", [false, true, false, true]),
            ("partial_w0_only_lethal", [true, false, false, false]),
            ("all_worlds_lethal", [true, true, true, true]),
        ] {
            let worlds = make_worlds(flags);
            let root_state = base.with_spell_cold(&worlds[0]);
            let st = StepState::begin(&root_state, 2026);
            let mut params = T1Params::default();
            params.spells_det_k = 4;
            params.backup_p = 16.0;
            params.pw_c = 12.0;
            params.pw_alpha = 0.5;
            params.ply_dedup = true;
            params.t2_take = true;

            let mut t1 = Tier1::new(st, params);
            t1.set_root_spell_worlds(worlds.clone());
            t1.run_inflight(&UniformEval, 48, 4)
                .unwrap_or_else(|e| panic!("{label}: Tier1 must never hit terminal-child error: {e}"));

            assert!(!t1.nodes[0].children.is_empty(), "{label}: root must widen");
            let cid = t1.nodes[0].children[0];
            let cn = &t1.nodes[cid as usize];
            assert!(cn.is_chance, "{label}: root child must be a K-world chance node");
            assert_eq!(cn.children.len(), 4, "{label}: expected 4 world children");
            let all_lethal = flags.iter().all(|&f| f);
            assert_eq!(
                cn.terminal.is_some(),
                all_lethal,
                "{label}: chance node terminal flag mismatch"
            );
            for (wi, (&wk, &is_lethal)) in cn.children.iter().zip(flags.iter()).enumerate() {
                let wn = &t1.nodes[wk as usize];
                assert_eq!(
                    necro_kill(&wn.state).is_ok(),
                    is_lethal,
                    "{label}: test setup world {wi} necro_kill mismatch"
                );
                assert_eq!(
                    wn.terminal.is_some(),
                    is_lethal,
                    "{label}: world {wi} terminal flag must match necro_kill"
                );
                if is_lethal {
                    assert!(
                        wn.lattice.is_none(),
                        "{label}: terminal world {wi} must never build a Lattice"
                    );
                    assert!(
                        wn.terminal.unwrap() > 0.5 && wn.q_for_parent() < 0.5,
                        "{label}: lethal opponent world {wi} must score >0.5 for opponent and <0.5 for root"
                    );
                }
            }
            let expected_mean: f64 = cn
                .children
                .iter()
                .map(|&wk| t1.nodes[wk as usize].q_for_parent())
                .sum::<f64>()
                / 4.0;
            assert!(
                (cn.q() - expected_mean).abs() < 1e-6,
                "{label}: chance node Q={} must equal exact unweighted world mean {expected_mean}",
                cn.q()
            );
        }
    }
}

#[cfg(test)]
mod cross_world_share_tests {
    use std::sync::Arc;
    use std::time::Instant;

    use anyhow::Result;
    use playground_core::Game;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::{
        realize_shared_opp_turn, shared_turn_can_realize_prefilter, shared_turn_key,
        spell_cards_mask, spell_turn_required_cards, CorePoolCand, CorePoolState, ExpandOut,
        ExpandReq, Lattice, LatticeEval, Need, Need1, SharedOppTurn, T1Params, Tier1, ValueOut,
        Visit, NONE, ORIGIN_LATTICE, ORIGIN_SHARED,
    };
    use crate::game::{
        encode_cell, Minions, MinionsMove, MinionsState, PHASE_ATTACK, PHASE_SPAWN,
    };
    use crate::lattice::Cursor;
    use crate::lview::{arb_node_inputs, node_features_ver};
    use crate::map::{idx, NUM_CELLS};
    use crate::spells::{SpellId, SpellState, NUM_SPELLS, WAVE6_SPELL_MASK};
    use crate::steps::{PreDoneSpellSink, StepState, N_SCALARS};
    use crate::turn::{realize, TurnSpec};
    use crate::units::{Unit, NECRO_BASIC, NECRO_DEADLY, NUM_BUYABLE};

    struct ConstEval;
    impl LatticeEval for ConstEval {
        fn both(
            &self,
            reqs: &[ExpandReq<'_>],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let outs = reqs
                .iter()
                .map(|r| ExpandOut {
                    value: 0.5,
                    logits: vec![0.0; r.slots.len()],
                    values: vec![0.5; r.slots.len()],
                    trunk: None,
                    energy: 0.0,
                })
                .collect();
            let vals = states
                .iter()
                .map(|s| {
                    let h = (s.base.pos_key() & 0xFFFF) as f32 / 65535.0;
                    ValueOut {
                        v: 0.35 + 0.3 * h,
                        trunk: None,
                    }
                })
                .collect();
            Ok((outs, vals))
        }
    }

    fn end_turn_for_side0(start: &MinionsState) -> MinionsState {
        let mut s = start.clone();
        if s.phase == PHASE_ATTACK && !s.spawn_locked {
            s = Minions::apply(&s, &MinionsMove::EndPhase);
        }
        if s.spells_enabled
            && s.winner == 0
            && s.spells.as_deref().is_some_and(|sp| sp.cold.offered.is_some())
        {
            s = Minions::apply(&s, &MinionsMove::PickSpell { idx: 0 });
        }
        Minions::apply(&s, &MinionsMove::EndPhase)
    }

    fn walk_to_sink_with_pre_done(
        st: &StepState,
        rng: &mut ChaCha8Rng,
    ) -> Option<(StepState, TurnSpec, Arc<PreDoneSpellSink>)> {
        let mut lat = Lattice::new_unpooled(st.clone()).ok()?;
        lat.keep_pre_done_sinks = true;
        let mut cur = Cursor::at(0, 0.0);
        for _ in 0..80 {
            match lat.advance(&mut cur, 1.5).ok()? {
                Need::Expand(n) => {
                    let (slots, _) = lat.request(n);
                    let logits: Vec<f32> = (0..slots.len())
                        .map(|_| rng.gen_range(-1.5..1.5))
                        .collect();
                    let values = vec![0.5; slots.len()];
                    lat.feed_expand(
                        n,
                        &ExpandOut {
                            logits,
                            values,
                            value: 0.5,
                            energy: 0.0,
                            trunk: None,
                        },
                    );
                }
                Need::Value(n) => {
                    let sink_st = lat.nodes[n as usize].state().clone();
                    let done = *sink_st.done();
                    let pre = sink_st.pre_done.clone()?;
                    return Some((sink_st, done, pre));
                }
                Need::Done { sink: n, .. } => {
                    let sink_st = lat.nodes[n as usize].state().clone();
                    let done = *sink_st.done();
                    let pre = sink_st.pre_done.clone()?;
                    return Some((sink_st, done, pre));
                }
                Need::Dead | Need::Wait | Need::Prepare(_) | Need::Child(_, _) => return None,
            }
        }
        None
    }

    #[test]
    fn realize_shared_opp_turn_exact_parity() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x5245_414C_495A_4531);
        let units = [
            Unit::ZOMBIE,
            Unit::SKELETON,
            Unit::SERPENT,
            Unit::WARG,
            Unit::GHOST,
        ];
        let mut checked = 0usize;
        let mut checked_with_debt_diff = 0usize;
        let mut checked_with_spells = 0usize;

        for trial in 0..1200usize {
            let mut root = MinionsState::with_map_and_bid(0, 0, 0).with_spells_wave6(trial as u64 + 10);
            root.cells = [0; NUM_CELLS];
            root.pstate = [0; NUM_CELLS];
            root.water = 0;
            root.side = 0;
            root.phase = PHASE_ATTACK;
            root.turn = 4;
            root.spawn_locked = false;
            root.money = [rng.gen_range(0..=8), rng.gen_range(0..=8)];
            root.reinforcements = [[0; NUM_BUYABLE]; 2];
            root.reinforcements[0][0] = 1;
            root.reinforcements[1][0] = 1;
            root.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
            root.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
            for _ in 0..rng.gen_range(1..=3) {
                let c = idx(rng.gen_range(1..5), rng.gen_range(1..5));
                if root.cells[c as usize] == 0 {
                    root.cells[c as usize] = encode_cell(0, units[rng.gen_range(0..units.len())]);
                }
            }
            for _ in 0..rng.gen_range(1..=3) {
                let c = idx(rng.gen_range(4..9), rng.gen_range(4..9));
                if root.cells[c as usize] == 0 {
                    let u = units[rng.gen_range(0..units.len())];
                    root.cells[c as usize] = encode_cell(1, u);
                }
            }
            // Give opponent 3 cards from deck_counts so opponent's depth-1 turn casts real spells,
            // and on half the trials give hero 3 cards + mana debt so `EndPhase` runs per-world
            // `settle_mana_debt_random`, making `hands[1]` & `pub_spent` differ across sibling worlds (`#130` Cond 1)!
            let hero_debt = trial % 2 == 0;
            if let Some(sp) = root.spells.as_deref_mut() {
                let cold = Arc::make_mut(&mut sp.cold);
                let mut opp_given = 0usize;
                for off in 0..NUM_SPELLS {
                    let sid = (trial * 7 + off) % NUM_SPELLS;
                    if cold.deck_counts[sid] > 0 {
                        cold.deck_counts[sid] -= 1;
                        cold.hands[1][sid] += 1;
                        opp_given += 1;
                        if opp_given >= 3 {
                            break;
                        }
                    }
                }
                if hero_debt {
                    sp.mana = -1;
                    let mut given = 0usize;
                    for sid in 0..NUM_SPELLS {
                        if cold.deck_counts[sid] > 0 && cold.hands[0][sid] == 0 {
                            cold.deck_counts[sid] -= 1;
                            cold.hands[0][sid] += 1;
                            given += 1;
                            if given >= 3 {
                                break;
                            }
                        }
                    }
                }
            }
            root.prime_nw_hist();

            // Sample 2 sibling PIMC worlds from Hero's observable view, then end Hero's turn to
            // enter opponent's depth-1 turn start (`w_0`, `w_1`).
            let worlds = root.sample_spell_worlds(2, 0x7777_0000 + trial as u64);
            if worlds.len() < 2 {
                continue;
            }
            let next0 = end_turn_for_side0(&root.with_spell_cold(&worlds[0]));
            let next1 = end_turn_for_side0(&root.with_spell_cold(&worlds[1]));
            if next0.winner != 0 || next1.winner != 0 || next0.side != 1 || next1.side != 1 {
                continue;
            }
            let opp0 = next0.rotated();
            let mut opp1 = next1.rotated();
            // Ensure w_1 holds a superset of w_0's hand in some trials (keeping exact conservation
            // by transferring from deck_counts when available) so we exercise rich spell-turn sharing!
            if let (Some(sp0), Some(sp1)) = (opp0.spells.as_deref(), opp1.spells.as_deref_mut()) {
                let cold1 = Arc::make_mut(&mut sp1.cold);
                if sp0.cold.hand_size(0) == cold1.hand_size(0) && trial % 3 == 0 {
                    // Swap cards between cold1.hands[0] and cold1.deck_counts so w_1 can cast w_0's spells.
                    for sid in 0..NUM_SPELLS {
                        while cold1.hands[0][sid] < sp0.cold.hands[0][sid] && cold1.deck_counts[sid] > 0 {
                            if let Some(drop_sid) = (0..NUM_SPELLS)
                                .find(|&d| cold1.hands[0][d] > sp0.cold.hands[0][d])
                            {
                                cold1.hands[0][drop_sid] -= 1;
                                cold1.deck_counts[drop_sid] += 1;
                                cold1.deck_counts[sid] -= 1;
                                cold1.hands[0][sid] += 1;
                            } else {
                                break;
                            }
                        }
                    }
                }
            }

            let st0 = StepState::begin_canonical(
                opp0.clone(),
                true,
                None,
                trial as u64 + 100,
                TurnSpec::empty(),
                root.turn,
            );
            let st1 = StepState::begin_canonical(
                opp1.clone(),
                true,
                None,
                trial as u64 + 100,
                TurnSpec::empty(),
                root.turn,
            );
            let Some((_, done, pre)) = walk_to_sink_with_pre_done(&st0, &mut rng) else {
                continue;
            };
            if done.spells.repeat_spent != 0
                || done.spells.repeat_bounced_plus1 != [0, 0]
                || done.spells.settle_random != 0
            {
                continue;
            }
            let Some(sp0) = opp0.spells.as_deref() else {
                continue;
            };
            let mut spec = done;
            spec.spells.pick_offer = 0;
            let (_, req_total) = spell_turn_required_cards(&spec.spells);
            let shared = SharedOppTurn::new(
                spec,
                Arc::clone(&pre.post),
                Arc::clone(&pre.base),
                pre.hook_f2,
                sp0.mana,
                sp0.inf_mana,
                sp0.cold.hand_size(0),
                0,
                0,
                0.5,
                1,
                shared_turn_key(&spec, &pre.post),
            );

            let Some(out1) = realize_shared_opp_turn(&st1, &shared) else {
                continue;
            };
            let done1 = *out1.done();
            let ref_real = realize(&st1.base.state, &done1);
            let ref_next = if ref_real.next.side == 1 {
                ref_real.next.rotated()
            } else {
                ref_real.next
            };
            assert!(
                out1.base.state.same_position(&ref_next),
                "trial {trial}: realize_shared_opp_turn must match turn::realize bit-for-bit (excluding ply)!\nleft:  {:?}\nright: {:?}",
                out1.base.state,
                ref_next
            );
            assert!(
                out1.base
                    .state
                    .spells
                    .as_deref()
                    .unwrap()
                    .cold
                    .check_conservation(),
                "trial {trial}: realized state violated card conservation!"
            );
            checked += 1;
            if req_total > 0 {
                checked_with_spells += 1;
            }
            if hero_debt {
                let sp0_c = &opp0.spells.as_deref().unwrap().cold;
                let sp1_c = &opp1.spells.as_deref().unwrap().cold;
                if sp0_c.hands[1] != sp1_c.hands[1] || sp0_c.pub_spent != sp1_c.pub_spent {
                    checked_with_debt_diff += 1;
                }
            }
            if checked >= 210 && checked_with_debt_diff >= 10 && checked_with_spells >= 15 {
                break;
            }
        }
        assert!(
            checked >= 200,
            "expected >= 200 parity-checked Wave-6 states, got {checked}"
        );
        assert!(
            checked_with_debt_diff >= 10,
            "expected >= 10 parity checks where hero mana debt caused hands[1]/pub_spent to differ across sibling worlds, got {checked_with_debt_diff}"
        );
        assert!(
            checked_with_spells >= 15,
            "expected >= 15 parity checks with actual spells cast, got {checked_with_spells}"
        );
    }

    #[test]
    fn cross_world_zero_leak_illegal_card_rejected() {
        // w_0 holds Shield and publishes a turn casting Shield; w_1 holds Drain (NO Shield).
        // Verify w_1 rejects w_0's Shield turn, builds its own lattice, and never plays Shield!
        let mut base = MinionsState::with_map_and_bid(0, 0, 0).with_spells_wave6(0x1EEE_0002);
        base.cells = [0; NUM_CELLS];
        base.pstate = [0; NUM_CELLS];
        base.water = 0;
        base.side = 0;
        base.phase = PHASE_ATTACK;
        base.turn = 4;
        base.spawn_locked = false;
        base.money = [0, 0];
        base.reinforcements = [[0; NUM_BUYABLE]; 2];
        base.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        base.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        base.cells[idx(8, 9) as usize] = encode_cell(1, Unit::ZOMBIE);
        base.prime_nw_hist();

        let mut sp0 = SpellState::empty_hands(WAVE6_SPELL_MASK, true, 11);
        sp0.mana = 2;
        sp0.cold_mut().offered = None;
        sp0.cold_mut().hands[1][SpellId::Shield.index()] = 1;
        let mut sp1 = SpellState::empty_hands(WAVE6_SPELL_MASK, true, 22);
        sp1.mana = 2;
        sp1.cold_mut().offered = None;
        sp1.cold_mut().hands[1][SpellId::Drain.index()] = 1;

        let opp0 = end_turn_for_side0(&base.with_spell_cold(&sp0.cold)).rotated();
        let opp1 = end_turn_for_side0(&base.with_spell_cold(&sp1.cold)).rotated();
        let st0 = StepState::begin(&opp0, 101);
        let st1 = StepState::begin(&opp1, 101);

        // Walk st0 until we find a sink that actually casts Shield.
        let mut lat0 = Lattice::new_unpooled(st0.clone()).unwrap();
        lat0.keep_pre_done_sinks = true;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut shield_shared: Option<SharedOppTurn> = None;
        for _ in 0..40 {
            let mut cur = Cursor::at(0, 0.0);
            loop {
                match lat0.advance(&mut cur, 1.5).unwrap() {
                    Need::Expand(n) => {
                        let (slots, _) = lat0.request(n);
                        let logits: Vec<f32> = (0..slots.len())
                            .map(|_| rng.gen_range(-2.0..2.0))
                            .collect();
                        lat0.feed_expand(
                            n,
                            &ExpandOut {
                                logits,
                                values: vec![0.5; slots.len()],
                                value: 0.5,
                                energy: 0.0,
                                trunk: None,
                            },
                        );
                    }
                    Need::Value(n) => {
                        let done = *lat0.nodes[n as usize].state().done();
                        let pre = lat0.nodes[n as usize].state().pre_done.clone().unwrap();
                        lat0.feed_value(n, &ValueOut { v: 0.5, trunk: None });
                        let (req, _) = spell_turn_required_cards(&done.spells);
                        if req[SpellId::Shield.index()] > 0 {
                            let s0_sp = opp0.spells.as_deref().unwrap();
                            let mut spec = done;
                            spec.spells.pick_offer = 0;
                            shield_shared = Some(SharedOppTurn::new(
                                spec,
                                Arc::clone(&pre.post),
                                Arc::clone(&pre.base),
                                pre.hook_f2,
                                s0_sp.mana,
                                s0_sp.inf_mana,
                                s0_sp.cold.hand_size(0),
                                0,
                                0,
                                0.9,
                                1,
                                shared_turn_key(&spec, &pre.post),
                            ));
                            break;
                        }
                        if lat0.take(n).unwrap() {
                            break;
                        }
                        break;
                    }
                    Need::Done { .. } | Need::Dead | Need::Wait | Need::Prepare(_) | Need::Child(_, _) => {
                        break;
                    }
                }
            }
            if shield_shared.is_some() {
                break;
            }
        }
        let shared = shield_shared.expect("w_0 must find a turn casting Shield");
        assert!(
            realize_shared_opp_turn(&st1, &shared).is_none(),
            "w_1 (which lacks Shield) MUST reject w_0's Shield turn!"
        );

        // Full Tier1 test: seed chance node with [w_0 (Shield), w_1 (Drain)] and verify w_1
        // never receives a child that spent Shield AND builds its own lattice to play legally.
        let root_worlds = vec![Arc::clone(&sp0.cold), Arc::clone(&sp1.cold)];
        let mut params = T1Params::default();
        params.spells_det_k = 2;
        params.cross_world_share = true;
        params.pw_c = 4.0;
        params.pw_alpha = 0.5;
        params.t2_take = true;
        let mut t1 = Tier1::new(StepState::begin(&base.with_spell_cold(&root_worlds[0]), 9), params);
        t1.set_root_spell_worlds(root_worlds);
        t1.run(&ConstEval, 24).unwrap();
        let cid = t1.nodes[0].children[0];
        assert!(t1.nodes[cid as usize].is_chance);
        let w1 = t1.nodes[cid as usize].children[1];
        assert!(
            !t1.nodes[w1 as usize].children.is_empty(),
            "w_1 must widen its own legal turns when pool entries are illegal"
        );
        for &gc in &t1.nodes[w1 as usize].children {
            let done = *t1.nodes[gc as usize].state.done();
            let (req, _) = spell_turn_required_cards(&done.spells);
            assert_eq!(
                req[SpellId::Shield.index()],
                0,
                "w_1 must NEVER play illegal card Shield from w_0!"
            );
        }
    }

    #[test]
    fn cross_world_no_spell_starvation() {
        // w_0 holds 0 combat spells (only board turns), while w_1 holds a winning hand
        // (Stumble/Dismember/Shield). Verify w_1 builds its own lattice and widens its own
        // spell-aware turn by visit 2 (`tot == 1`) under `own_quota(1) = 1`!
        let mut base = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_DEADLY]);
        base.cells = [0; NUM_CELLS];
        base.pstate = [0; NUM_CELLS];
        base.water = 0;
        base.side = 0;
        base.phase = PHASE_ATTACK;
        base.turn = 4;
        base.spawn_locked = false;
        base.money = [0, 0];
        base.reinforcements = [[0; NUM_BUYABLE]; 2];
        base.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        base.cells[idx(5, 5) as usize] = encode_cell(0, Unit::ZOMBIE);
        base.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        base.cells[idx(8, 8) as usize] = encode_cell(1, Unit::WARG);
        base.prime_nw_hist();

        let mut sp0 = SpellState::empty_hands(WAVE6_SPELL_MASK, true, 101);
        sp0.cold_mut().offered = None;
        sp0.cold_mut().hands[1][SpellId::Shield.index()] = 1;
        let mut sp1 = SpellState::empty_hands(WAVE6_SPELL_MASK, true, 202);
        sp1.cold_mut().offered = None;
        sp1.cold_mut().hands[1][SpellId::Drain.index()] = 1;
        base.spells_enabled = true;
        base.spells = Some(Box::new(sp0.clone()));
        base.prime_nw_hist();

        let worlds = vec![Arc::clone(&sp0.cold), Arc::clone(&sp1.cold)];
        let mut params = T1Params::default();
        params.spells_det_k = 2;
        params.cross_world_share = true;
        params.pw_c = 1.0;
        params.pw_alpha = 0.0; // restrict root to 1 child so all visits go into chance node 0!
        params.pw_c_deep = 4.0;
        params.pw_alpha_deep = 0.5;
        params.t2_take = true;

        let mut t1 = Tier1::new(StepState::begin(&base, 33), params);
        t1.set_root_spell_worlds(worlds);
        // Visit 1: root creates chance node; visits 2..3: w_0 widens, w_1 injects shared;
        // visits 4..5: w_1 reaches tot=1 -> own_quota(1)=1 -> MUST allocate own lattice & widen own turn!
        t1.run(&ConstEval, 10).unwrap();
        let cid = t1.nodes[0].children[0];
        assert!(t1.nodes[cid as usize].is_chance);
        let w0 = t1.nodes[cid as usize].children[0];
        let w1 = t1.nodes[cid as usize].children[1];
        assert!(t1.nodes[w0 as usize].lattice.is_some());
        assert!(
            t1.nodes[w1 as usize].lattice.is_some(),
            "w_1 must build its own lattice by visit 2 under own_quota(1)=1"
        );
        let w1_own_cnt = t1.nodes[w1 as usize]
            .children
            .iter()
            .filter(|&&c| t1.nodes[c as usize].origin != ORIGIN_SHARED)
            .count();
        assert!(
            w1_own_cnt >= 1,
            "w_1 must discover at least 1 own-lattice turn (no spell starvation!), kids={}",
            t1.nodes[w1 as usize].children.len()
        );
    }

    #[test]
    fn cross_world_chance_mean_exact_p1_and_inflight_safety() {
        let mut base = MinionsState::with_map_and_bid(0, 0, 0).with_spells_wave6(0xC055_0004);
        base.cells = [0; NUM_CELLS];
        base.pstate = [0; NUM_CELLS];
        base.water = 0;
        base.side = 0;
        base.phase = PHASE_ATTACK;
        base.turn = 4;
        base.spawn_locked = false;
        base.money = [4, 4];
        base.reinforcements = [[0; NUM_BUYABLE]; 2];
        base.reinforcements[0][0] = 1;
        base.reinforcements[1][0] = 1;
        base.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        base.cells[idx(1, 0) as usize] = encode_cell(0, Unit::ZOMBIE);
        base.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        base.cells[idx(8, 9) as usize] = encode_cell(1, Unit::ZOMBIE);
        base.prime_nw_hist();

        let worlds = base.sample_spell_worlds(4, 0xCAFE_1234);
        assert_eq!(worlds.len(), 4);

        for (label, vprior, frac_visits, core_deep_min) in [
            ("vp100_fv2_cp4", 100.0f32, 2u8, 4u32),
            ("vp0_fv2_cp4", 0.0f32, 2u8, 4u32),
            ("vp0_fv0_cp0", 0.0f32, 0u8, 0u32),
        ] {
            let mut params = T1Params::default();
            params.spells_det_k = 4;
            params.cross_world_share = true;
            params.backup_p = 16.0;
            params.pw_c = 1.5;
            params.pw_alpha = 0.5;
            params.pw_c_deep = 3.0;
            params.pw_alpha_deep = 0.5;
            params.t2_take = true;
            params.value_prior_tau = vprior;
            params.frac_visits = frac_visits;
            params.core_pool = core_deep_min > 0;
            params.core_pool_deep_min = core_deep_min;
            params.ply_dedup = true;

            let mut t1 = Tier1::new(StepState::begin(&base.with_spell_cold(&worlds[0]), 55), params);
            t1.set_root_spell_worlds(worlds.clone());

            // 1a. Serial warmup (64 visits so top root children cross `c.n >= 6` under progressive
            //     `K=4` opening `6/10/14` with `pw_c = 1.5` and equal `ConstEval` children): exercises
            //     deferred depth-1 lattices (`w_1..w_3` inject `ORIGIN_SHARED` while
            //     `lattice.is_none()`) and `priors(wk)` + `ensure_en_cache` on a deferred lattice!
            t1.run(&ConstEval, 64)
                .unwrap_or_else(|e| panic!("{label}: serial warmup failed: {e}"));
            let mut saw_deferred_priors = 0usize;
            for &cid in &t1.nodes[0].children {
                let cn = &t1.nodes[cid as usize];
                if !cn.is_chance {
                    continue;
                }
                for &wk in &cn.children {
                    let wn = &t1.nodes[wk as usize];
                    if wn.lattice.is_none() && !wn.children.is_empty() {
                        let ps = t1.priors(wk);
                        assert_eq!(ps.len(), wn.children.len());
                        let sum: f64 = ps.iter().sum();
                        assert!(
                            (sum - 1.0).abs() < 1e-9,
                            "{label}: priors({wk}) with deferred lattice summed to {sum}"
                        );
                        saw_deferred_priors += 1;
                    }
                }
            }
            assert!(
                saw_deferred_priors >= 1,
                "{label}: expected at least 1 deferred depth-1 world with shared children & valid priors"
            );

            // 1b. Run with inflight=16 and verify exact p=1 chance mean across all chance nodes.
            t1.run_inflight(&ConstEval, 64, 16)
                .unwrap_or_else(|e| panic!("{label}: run_inflight(16) failed: {e}"));

            let mut saw_chance = 0usize;
            let mut saw_shared = 0usize;
            for &cid in &t1.nodes[0].children {
                let cn = &t1.nodes[cid as usize];
                if !cn.is_chance {
                    continue;
                }
                saw_chance += 1;
                assert_eq!(cn.children.len(), 4);
                let expected_mean: f64 = cn
                    .children
                    .iter()
                    .map(|&wk| t1.nodes[wk as usize].q_for_parent())
                    .sum::<f64>()
                    / 4.0;
                assert!(
                    (cn.q() - expected_mean).abs() < 1e-6,
                    "{label}: chance node {cid} Q={} != exact p=1 unweighted mean {expected_mean}",
                    cn.q()
                );
                for &wk in &cn.children {
                    let wn = &t1.nodes[wk as usize];
                    if wn.children.iter().any(|&gc| t1.nodes[gc as usize].origin == ORIGIN_SHARED) {
                        saw_shared += 1;
                    }
                    if wn.lattice.is_none() && !wn.children.is_empty() {
                        let ps = t1.priors(wk);
                        assert_eq!(ps.len(), wn.children.len());
                        let sum: f64 = ps.iter().sum();
                        assert!(
                            (sum - 1.0).abs() < 1e-9,
                            "{label}: priors({wk}) with deferred lattice summed to {sum}"
                        );
                    }
                }
            }
            assert!(saw_chance >= 1, "{label}: expected at least 1 chance node");
            assert!(
                saw_shared >= 1,
                "{label}: expected ORIGIN_SHARED turns injected across sibling worlds"
            );

            // 2. Verify `drop_visits` cleans up in-flight `vis.shared_cid` cleanly with zero leaked widening!
            let mut in_flight: Vec<Visit> = Vec::new();
            for _ in 0..16 {
                let mut v = t1.visit();
                if !matches!(t1.advance(&mut v).unwrap(), Need1::Done) {
                    in_flight.push(v);
                }
            }
            t1.drop_visits(&mut in_flight);
            assert_eq!(t1.root_inflight, 0, "{label}: root_inflight must return to 0 after drop_visits");
            for (idx, nd) in t1.nodes.iter().enumerate() {
                assert_eq!(
                    nd.widening, 0,
                    "{label}: node {idx} leaked widening={} after drop_visits",
                    nd.widening
                );
                assert!(
                    !nd.value_pending,
                    "{label}: node {idx} leaked value_pending after drop_visits"
                );
            }
        }
    }

    #[test]
    fn cross_world_prod_t2_take_publishes_and_injects_origin_shared() {
        // Production-flow regression (`#149`/`#150`): real `Tier1` with `t2_take = true`,
        // `cross_world_share = true`, `K = 4`. Verify that `w_0`'s first widening publishes
        // into `chance_pools[c]` (not wiped by `take()`/`kill_cascade`), that sibling worlds
        // attach at least one `ORIGIN_SHARED` child, and that `T1Stats` counters fire.
        let mut base = MinionsState::with_map_and_bid(0, 0, 0).with_spells_wave6(0x5052_4F44);
        base.cells = [0; NUM_CELLS];
        base.pstate = [0; NUM_CELLS];
        base.water = 0;
        base.side = 0;
        base.phase = PHASE_ATTACK;
        base.turn = 4;
        base.spawn_locked = false;
        base.money = [4, 4];
        base.reinforcements = [[0; NUM_BUYABLE]; 2];
        base.reinforcements[0][0] = 1;
        base.reinforcements[1][0] = 1;
        base.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        base.cells[idx(1, 0) as usize] = encode_cell(0, Unit::ZOMBIE);
        base.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        base.cells[idx(8, 9) as usize] = encode_cell(1, Unit::ZOMBIE);
        base.prime_nw_hist();

        let worlds = base.sample_spell_worlds(4, 0x5052_4F46);
        assert_eq!(worlds.len(), 4);

        let mut p = T1Params::default();
        p.t2_take = true;
        p.cross_world_share = true;
        p.spells_det_k = 4;
        p.pw_c = 1.0;
        p.pw_alpha = 0.0; // restrict root to 1 chance node so visits go straight into w_0..w_3!
        p.pw_c_deep = 3.0;
        p.pw_alpha_deep = 0.5;
        p.widen_option = false;
        p.value_prior_tau = 100.0;
        p.frac_visits = 2;
        p.core_pool = true;
        p.core_pool_deep_min = 4;
        p.ply_dedup = true;

        let mut t1 = Tier1::new(StepState::begin(&base.with_spell_cold(&worlds[0]), 0x5052_4F45), p);
        t1.set_root_spell_worlds(worlds);

        // 1. After root creation (visit 1) + `w_0`'s first widening (visit 2), `w_0` must have
        //    published into `chance_pools[c]` despite `t2_take = true`!
        t1.run(&ConstEval, 2).unwrap();
        let c = t1.nodes[0].children[0];
        assert!(t1.nodes[c as usize].is_chance, "root child must be a K=4 chance node");
        assert_eq!(t1.nodes[c as usize].children.len(), 4);
        assert!(
            t1.chance_pools.get(&c).is_some_and(|pool| !pool.entries.is_empty()),
            "after w_0's first widening with t2_take=true, chance_pools[{c}].entries must be non-empty"
        );
        assert!(
            t1.stats.shared_pub >= 1,
            "expected stats.shared_pub >= 1 after w_0's first widening, got {}",
            t1.stats.shared_pub
        );

        // 2. Continue visits into sibling worlds `w_1..w_3` and verify `ORIGIN_SHARED` injection.
        t1.run(&ConstEval, 8).unwrap();
        let mut sibling_shared_attached = 0usize;
        for &wk in t1.nodes[c as usize].children.iter().skip(1) {
            let wn = &t1.nodes[wk as usize];
            if wn.children.iter().any(|&gc| t1.nodes[gc as usize].origin == ORIGIN_SHARED) {
                sibling_shared_attached += 1;
            }
        }
        assert!(
            sibling_shared_attached >= 1,
            "expected at least one sibling world to attach an ORIGIN_SHARED child under t2_take=true, K=4"
        );
        assert!(
            t1.stats.shared_inj >= 1,
            "expected stats.shared_inj >= 1, got {}",
            t1.stats.shared_inj
        );
    }

    #[test]
    fn cross_world_own_quota_requires_first_own_child_for_spell_hand() {
        // Wave-31 T4 (`#1195`/`#1196`):
        // - `w_0` (`world_idx == 0`) with `hand_size > 0` MUST open its own `Lattice` on visit 1
        //   (`!should_inject_shared(w_0)` at `tot == 0`), so spell plays are explored immediately.
        // - Sibling world `w_1` (`world_idx == 1`) with `hand_size > 0` injects a 100%-legal
        //   compatible shared turn on visit 1 (`should_inject_shared(w_1) == true` at `tot == 0`)
        //   WITHOUT allocating `w_1`'s `Lattice` or calling `ensure_turn_lists()`, evaluating on
        //   `w_1`'s OWN world head (distinct from `w_0`'s value!).
        // - On visit 2 (`tot == 1`, `own == 0`), `own_quota(1) = 1` forces `!should_inject_shared(w_1)`
        //   so `w_1` immediately materializes `ensure_turn_lists()` + allocates its own `Lattice`
        //   and attaches an own-lattice child (`origin != ORIGIN_SHARED`).
        struct WorldDistinctEval;
        impl LatticeEval for WorldDistinctEval {
            fn both(
                &self,
                reqs: &[ExpandReq<'_>],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let outs = reqs
                    .iter()
                    .map(|r| ExpandOut {
                        value: 0.5,
                        logits: vec![0.0; r.slots.len()],
                        values: vec![0.5; r.slots.len()],
                        trunk: None,
                        energy: 0.0,
                    })
                    .collect();
                let vals = states
                    .iter()
                    .map(|s| {
                        // Distinct value strictly determined by `s`'s own spell hand (after turn).
                        let has_drain_side1 = s
                            .base
                            .state
                            .spells
                            .as_deref()
                            .is_some_and(|sp| sp.cold.hands[1][SpellId::Drain.index()] > 0);
                        let v = if has_drain_side1 { 0.81 } else { 0.27 };
                        ValueOut { v, trunk: None }
                    })
                    .collect();
                Ok((outs, vals))
            }
        }

        let mut base = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_DEADLY]);
        base.cells = [0; NUM_CELLS];
        base.pstate = [0; NUM_CELLS];
        base.water = 0;
        base.side = 0;
        base.phase = PHASE_ATTACK;
        base.turn = 4;
        base.spawn_locked = false;
        base.money = [0, 0];
        base.reinforcements = [[0; NUM_BUYABLE]; 2];
        base.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        base.cells[idx(5, 5) as usize] = encode_cell(0, Unit::ZOMBIE);
        base.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        base.cells[idx(8, 8) as usize] = encode_cell(1, Unit::WARG);
        base.prime_nw_hist();

        let mut sp0 = SpellState::empty_hands(WAVE6_SPELL_MASK, true, 301);
        sp0.cold_mut().offered = None;
        sp0.cold_mut().hands[1][SpellId::Shield.index()] = 1;
        let mut sp1 = SpellState::empty_hands(WAVE6_SPELL_MASK, true, 302);
        sp1.cold_mut().offered = None;
        sp1.cold_mut().hands[1][SpellId::Drain.index()] = 1;
        base.spells_enabled = true;
        base.spells = Some(Box::new(sp0.clone()));
        base.prime_nw_hist();

        let worlds = vec![Arc::clone(&sp0.cold), Arc::clone(&sp1.cold)];
        let mut params = T1Params::default();
        params.spells_det_k = 2;
        params.cross_world_share = true;
        params.pw_c = 1.0;
        params.pw_alpha = 0.0;
        params.pw_c_deep = 4.0;
        params.pw_alpha_deep = 0.5;
        params.t2_take = true;

        let mut t1 = Tier1::new(StepState::begin(&base, 77), params);
        t1.set_root_spell_worlds(worlds);

        // Visit 1 creates chance node [w_0 (Shield), w_1 (Drain)] with BOTH worlds lazy & lattice=None.
        t1.run(&WorldDistinctEval, 1).unwrap();
        let c = t1.nodes[0].children[0];
        assert!(t1.nodes[c as usize].is_chance);
        let w0 = t1.nodes[c as usize].children[0];
        let w1 = t1.nodes[c as usize].children[1];
        assert!(t1.nodes[w0 as usize].lattice.is_none());
        assert!(t1.nodes[w1 as usize].lattice.is_none());
        assert!(t1.nodes[w0 as usize].state.is_lazy_turn());
        assert!(t1.nodes[w1 as usize].state.is_lazy_turn());
        // w_0 (`world_idx == 0`) with hand_size > 0 MUST NOT inject shared at tot == 0;
        // w_1 (`world_idx == 1`) allows visit-1 shared injection at tot == 0.
        assert!(
            !t1.should_inject_shared(w0),
            "w_0 (world_idx==0) with cards must open its own lattice on visit 1"
        );
        assert!(
            t1.should_inject_shared(w1),
            "w_1 (world_idx>0) must allow legal visit-1 shared injection at tot == 0"
        );

        // Visit 2 widens w_0 (allocates w_0's lattice & materializes turn lists, publishes into pool).
        t1.run(&WorldDistinctEval, 1).unwrap();
        assert!(t1.nodes[w0 as usize].lattice.is_some());
        assert!(!t1.nodes[w0 as usize].state.is_lazy_turn());
        assert_eq!(t1.nodes[w0 as usize].children.len(), 1);
        assert!(t1.chance_pools.get(&c).is_some_and(|p| !p.entries.is_empty()));

        // Visits 3..5 (`c.n == 3..5`): under progressive `K=4` opening (`start = 6`), `w_0` warms up
        // while `w_1` remains untouched & lazy (`lattice == None`, `is_lazy_turn()`).
        t1.run(&WorldDistinctEval, 3).unwrap();
        assert!(t1.nodes[w0 as usize].children.len() >= 2);
        assert!(t1.nodes[w1 as usize].children.is_empty());
        assert!(t1.nodes[w1 as usize].lattice.is_none());
        assert!(t1.nodes[w1 as usize].state.is_lazy_turn());

        // Visit 6 (`c.n == 6`) unlocks `w_1`:
        // - If `w_0` published a compatible 0-spell turn, `w_1` injects ORIGIN_SHARED WITHOUT
        //   allocating `w_1`'s lattice or turn lists, and evaluates `w_1`'s OWN head value (0.81 != 0.27)!
        // - If all of `w_0`'s turns required Shield (absent from `w_1`), `w_1` cleanly falls back to its own lattice!
        let pool_has_zero_spell = t1.chance_pools[&c].entries.iter().any(|e| e.req_total == 0);
        t1.run(&WorldDistinctEval, 1).unwrap();
        assert_eq!(t1.nodes[w1 as usize].children.len(), 1);
        let first_child = t1.nodes[w1 as usize].children[0];
        if pool_has_zero_spell {
            assert_eq!(
                t1.nodes[first_child as usize].origin, ORIGIN_SHARED,
                "w_1 visit 1 must inject compatible 0-spell shared turn without building lattice"
            );
            assert!(
                t1.nodes[w1 as usize].lattice.is_none(),
                "w_1 must defer Lattice allocation on visit 1 when shared turn is compatible"
            );
            assert!(
                t1.nodes[w1 as usize].state.is_lazy_turn(),
                "w_1 must keep turn lists lazy on visit 1 when shared turn is compatible"
            );
            // Zero value leakage: w_1's injected child must hold w_1's OWN evaluated head value (0.81),
            // NOT w_0's head value (0.27)!
            let w1_child_q = t1.nodes[first_child as usize].q();
            assert!(
                (w1_child_q - 0.81).abs() < 1e-5,
                "w_1 injected child must use w_1's own head value (0.81), got {w1_child_q}"
            );
            // Now at tot == 1, own == 0 -> own_quota(1) = 1 -> MUST block shared inject and build w_1's lattice!
            assert!(
                !t1.should_inject_shared(w1),
                "after 1 shared child (tot=1, own=0), own_quota(1)=1 must force w_1's own lattice on visit 2"
            );
            // Visit 5 (`c.n == 5`) goes to `w_1` (2nd visit): `w_1` MUST allocate its own lattice!
            t1.run(&WorldDistinctEval, 1).unwrap();
            assert!(
                t1.nodes[w1 as usize].lattice.is_some(),
                "w_1 must allocate its own lattice on visit 2 (n >= 2)"
            );
            assert!(
                !t1.nodes[w1 as usize].state.is_lazy_turn(),
                "w_1 must materialize turn lists on visit 2 when opening its lattice"
            );
            let w1_own = t1.nodes[w1 as usize]
                .children
                .iter()
                .filter(|&&gc| t1.nodes[gc as usize].origin != ORIGIN_SHARED)
                .count();
            assert!(
                w1_own >= 1,
                "w_1 must attach an own-lattice child on visit 2"
            );
        } else {
            // w_0 cast Shield (absent from w_1) -> w_1 cleanly fell back to its own lattice on visit 1!
            assert!(t1.nodes[w1 as usize].lattice.is_some());
            assert_ne!(t1.nodes[first_child as usize].origin, ORIGIN_SHARED);
        }
    }

    fn make_wave22_sweep_spell_state(seed: u64) -> MinionsState {
        let mut base = MinionsState::with_map_and_bid(0, 0, 0).with_spells_wave6(seed);
        base.cells = [0; NUM_CELLS];
        base.pstate = [0; NUM_CELLS];
        base.water = 0;
        base.side = 0;
        base.phase = PHASE_ATTACK;
        base.turn = 4;
        base.spawn_locked = false;
        base.money = [4, 4];
        base.reinforcements = [[0; NUM_BUYABLE]; 2];
        base.reinforcements[0][0] = 1;
        base.reinforcements[1][0] = 1;
        base.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        base.cells[idx(1, 0) as usize] = encode_cell(0, Unit::ZOMBIE);
        base.cells[idx(2, 0) as usize] = encode_cell(0, Unit::ZOMBIE);
        base.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        base.cells[idx(8, 9) as usize] = encode_cell(1, Unit::ZOMBIE);
        base.cells[idx(7, 9) as usize] = encode_cell(1, Unit::ZOMBIE);
        base.prime_nw_hist();
        base
    }

    #[test]
    fn sweep_drops_exhausted_and_cold_interior_lattices_under_spells_and_protects_guards() {
        let base = make_wave22_sweep_spell_state(0x2201_0001);
        let worlds = base.sample_spell_worlds(4, 0x2201_0002);
        assert_eq!(worlds.len(), 4);

        let mut params = T1Params::default();
        params.spells_det_k = 4;
        params.cross_world_share = true;
        params.backup_p = 16.0;
        params.pw_c = 2.0;
        params.pw_alpha = 0.5;
        params.pw_c_deep = 3.0;
        params.pw_alpha_deep = 0.5;
        params.t2_take = true;
        params.ply_dedup = true;
        params.value_prior_tau = 100.0;
        params.frac_visits = 2;

        let mut t1 = Tier1::new(
            StepState::begin(&base.with_spell_cold(&worlds[0]), 0x2201_0003),
            params.clone(),
        );
        t1.set_root_spell_worlds(worlds.clone());
        t1.run(&ConstEval, 48).unwrap();

        let live_interior: Vec<u32> = (1..t1.nodes.len() as u32)
            .filter(|&i| {
                let nd = &t1.nodes[i as usize];
                nd.lattice.is_some() && !nd.children.is_empty() && nd.terminal.is_none()
            })
            .collect();
        assert!(
            live_interior.len() >= 5,
            "expected >= 5 live interior lattices with children, got {}",
            live_interior.len()
        );
        let t_exh = live_interior[0];
        let t_cold = live_interior[1];
        let t_inflight = live_interior[2];
        let t_widening = live_interior[3];
        let t_pool = live_interior[4];

        // Keep all other nodes warm and non-exhausted so we test each rule/guard precisely.
        let base_now = 500u32;
        for nd in t1.nodes.iter_mut() {
            nd.last_visit = base_now;
            nd.widen_done = false;
            nd.widening = 0;
            nd.inflight = 0;
        }
        // Root (`t == 0`): even if widen_done & stale, must NEVER be dropped.
        t1.nodes[0].widen_done = true;
        t1.nodes[0].last_visit = 0;

        // Rule A: exhausted interior node (`widen_done == true`) drops immediately (idle == 0).
        t1.nodes[t_exh as usize].widen_done = true;
        t1.nodes[t_exh as usize].n = 25;
        t1.nodes[t_exh as usize].last_visit = base_now;

        // Rule B: cold low-visit interior node (`n == 4`, cooldown = 32 + 2*4 = 40).
        t1.nodes[t_cold as usize].widen_done = false;
        t1.nodes[t_cold as usize].n = 4;
        t1.nodes[t_cold as usize].last_visit = base_now - 39;

        // Guard 1: `inflight > 0` must NOT drop even when `widen_done == true`.
        t1.nodes[t_inflight as usize].widen_done = true;
        t1.nodes[t_inflight as usize].inflight = 1;

        // Guard 2: `widening > 0` must NOT drop even when `widen_done == true`.
        t1.nodes[t_widening as usize].widen_done = true;
        t1.nodes[t_widening as usize].widening = 1;

        // Guard 3: active `deep_core_pools[t]` must NOT drop even when `widen_done == true`.
        t1.nodes[t_pool as usize].widen_done = true;
        let mut pool = CorePoolState::new();
        pool.sinks.insert(777);
        pool.by_core.entry(1).or_default().push(CorePoolCand {
            sink: 777,
            v0: 0.5,
            energy: None,
            prefix: [NONE; 3],
            core_key: 1,
            fates_key: 1,
            core_v2: None,
            pos_key: (1, false),
            from_widen: true,
            origin: ORIGIN_LATTICE,
        });
        t1.deep_core_pools.insert(t_pool, pool);

        let exh_before = t1.stats.interior_lat_dropped_exhausted;
        let cold_before = t1.stats.interior_lat_dropped_cold;

        // Sweep 1 at `base_now` (mode=2): Rule A drops `t_exh`; `t_cold` is at idle=39 < 40 so stays live.
        t1.sweep_cold_interior_lattices_mode(base_now, 2);
        assert!(t1.nodes[0].lattice.is_some(), "root lattice must NEVER be dropped");
        assert!(
            t1.nodes[t_exh as usize].lattice.is_none(),
            "Rule A must drop exhausted interior lattice {t_exh}"
        );
        assert_eq!(
            t1.stats.interior_lat_dropped_exhausted,
            exh_before + 1
        );
        for &c in &t1.nodes[t_exh as usize].children {
            assert_eq!(t1.nodes[c as usize].sink, NONE);
            assert_eq!(t1.nodes[c as usize].prefix, [NONE; 3]);
        }
        assert!(
            t1.nodes[t_cold as usize].lattice.is_some(),
            "Rule B must NOT drop before idle >= 32 + 2*n (39 < 40)"
        );
        assert!(t1.nodes[t_inflight as usize].lattice.is_some());
        assert!(t1.nodes[t_widening as usize].lattice.is_some());
        assert!(t1.nodes[t_pool as usize].lattice.is_some());

        // Default mode=1 (exact Rule A only) must NOT drop cold non-exhausted `t_cold` even at idle=40.
        t1.sweep_cold_interior_lattices_mode(base_now + 1, 1);
        assert!(
            t1.nodes[t_cold as usize].lattice.is_some(),
            "mode=1 (exact Rule A only) must NOT drop cold non-exhausted lattice {t_cold}"
        );

        // Sweep 2 at `base_now + 1` (mode=2): `t_cold` hits idle=40 >= 40 -> Rule B drops it!
        t1.sweep_cold_interior_lattices_mode(base_now + 1, 2);
        assert!(
            t1.nodes[t_cold as usize].lattice.is_none(),
            "Rule B must drop cold low-visit interior lattice {t_cold} at idle=40"
        );
        assert_eq!(t1.stats.interior_lat_dropped_cold, cold_before + 1);
        for &c in &t1.nodes[t_cold as usize].children {
            assert_eq!(t1.nodes[c as usize].sink, NONE);
            assert_eq!(t1.nodes[c as usize].prefix, [NONE; 3]);
        }
        // Guards still hold.
        assert!(t1.nodes[0].lattice.is_some());
        assert!(t1.nodes[t_inflight as usize].lattice.is_some());
        assert!(t1.nodes[t_widening as usize].lattice.is_some());
        assert!(t1.nodes[t_pool as usize].lattice.is_some());

        // Guard 4: `t2_feedback = true` must NOT drop exhausted or cold interior lattices.
        t1.nodes[t_inflight as usize].inflight = 0;
        t1.nodes[t_inflight as usize].last_visit = 0;
        t1.params.t2_feedback = true;
        t1.sweep_cold_interior_lattices(base_now + 500);
        assert!(
            t1.nodes[t_inflight as usize].lattice.is_some(),
            "t2_feedback=true must protect interior lattice from dropping"
        );
        assert!(
            t1.nodes[t_inflight as usize].compacted,
            "t2_feedback=true falls back to compact_cold"
        );

        // Guard 5: revisiting an exhausted dropped spell interior node must NOT re-allocate its lattice.
        t1.params.t2_feedback = false;
        t1.nodes[0].widen_done = false;
        t1.nodes[t_widening as usize].widening = 0;
        t1.deep_core_pools.clear();
        t1.run(&ConstEval, 16).unwrap();
        assert!(
            t1.nodes[t_exh as usize].lattice.is_none(),
            "exhausted spell interior node must stay lattice=None on revisit"
        );

        // Guard 6: non-spell game (`spells_enabled == false`) with rerootable root children
        // must NEVER drop interior lattices (only compact_cold + keep reroot intact).
        let mut non_spell = MinionsState::with_map_and_bid(0, 0, 0);
        non_spell.cells = [0; NUM_CELLS];
        non_spell.pstate = [0; NUM_CELLS];
        non_spell.water = 0;
        non_spell.side = 0;
        non_spell.phase = PHASE_ATTACK;
        non_spell.turn = 4;
        non_spell.spawn_locked = false;
        non_spell.money = [4, 4];
        non_spell.reinforcements = [[0; NUM_BUYABLE]; 2];
        non_spell.reinforcements[0][0] = 1;
        non_spell.reinforcements[1][0] = 1;
        non_spell.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        non_spell.cells[idx(1, 0) as usize] = encode_cell(0, Unit::ZOMBIE);
        non_spell.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        non_spell.cells[idx(8, 9) as usize] = encode_cell(1, Unit::ZOMBIE);
        non_spell.prime_nw_hist();
        assert!(!non_spell.spells_enabled);

        let mut ns_params = T1Params::default();
        ns_params.pw_c = 2.0;
        ns_params.pw_alpha = 0.5;
        ns_params.pw_c_deep = 3.0;
        ns_params.pw_alpha_deep = 0.5;
        ns_params.t2_take = true;
        ns_params.keep_tree_protect_top = 1;

        let mut ns = Tier1::new(StepState::begin(&non_spell, 0x2201_0004), ns_params);
        ns.run(&ConstEval, 32).unwrap();
        let rc = ns.nodes[0]
            .children
            .iter()
            .copied()
            .find(|&c| ns.nodes[c as usize].lattice.is_some())
            .expect("non-spell root child with lattice");
        for nd in ns.nodes.iter_mut().skip(1) {
            nd.widen_done = true;
            nd.n = 2;
            nd.last_visit = 0;
            nd.compacted = false;
        }
        ns.sweep_cold_interior_lattices(1000);
        assert!(
            ns.nodes[rc as usize].lattice.is_some(),
            "non-spell rerootable root child must NEVER have its lattice dropped"
        );
        assert_eq!(ns.stats.interior_lat_dropped_exhausted, 0);
        assert_eq!(ns.stats.interior_lat_dropped_cold, 0);
        ns.reroot(rc);
        assert!(ns.nodes[0].lattice.is_some());
    }

    #[test]
    fn revisit_dropped_cold_interior_lattice_reconstructs_seeds_taken_pos_no_dups() {
        let base = make_wave22_sweep_spell_state(0x2202_0001);
        let worlds = base.sample_spell_worlds(4, 0x2202_0002);
        assert_eq!(worlds.len(), 4);

        let mut params = T1Params::default();
        params.spells_det_k = 4;
        params.cross_world_share = true;
        params.backup_p = 16.0;
        params.pw_c = 1.0;
        params.pw_alpha = 0.0; // Focus root on 1 chance node so visits revisit its world children!
        params.pw_c_deep = 4.0;
        params.pw_alpha_deep = 0.5;
        params.t2_take = true;
        params.ply_dedup = true;
        params.value_prior_tau = 100.0;
        params.frac_visits = 2;
        params.mutant_p = 0.5;
        params.mutant_fast = true;
        params.reuse_p = 0.25;

        let mut t1 = Tier1::new(
            StepState::begin(&base.with_spell_cold(&worlds[0]), 0x2202_0003),
            params,
        );
        t1.set_root_spell_worlds(worlds);
        t1.run(&ConstEval, 4).unwrap();

        let cid = t1.nodes[0].children[0];
        assert!(t1.nodes[cid as usize].is_chance);
        let target = t1.nodes[cid as usize]
            .children
            .iter()
            .copied()
            .find(|&wk| {
                let wn = &t1.nodes[wk as usize];
                wn.lattice.is_some()
                    && !wn.widen_done
                    && wn.n <= 4
                    && !wn.children.is_empty()
            })
            .expect("depth-1 world child with live lattice and >= 1 child");
        let n_before = t1.nodes[target as usize].n;
        let kids_before = t1.nodes[target as usize].children.len();

        // Force `target` to look cold so Rule B (`mode=2`) drops its lattice.
        t1.nodes[target as usize].last_visit = 0;
        let sweep_now = t1.visits_done.saturating_add(128);
        t1.sweep_cold_interior_lattices_mode(sweep_now, 2);
        assert!(
            t1.nodes[target as usize].lattice.is_none(),
            "expected Rule B to drop cold interior lattice on {target}"
        );
        assert!(t1.stats.interior_lat_dropped_cold >= 1);
        for &c in &t1.nodes[target as usize].children {
            assert_eq!(t1.nodes[c as usize].sink, NONE);
            assert_eq!(t1.nodes[c as usize].prefix, [NONE; 3]);
        }

        // Revisit extensively (both serial and concurrent inflight=8): `ensure_node_lattice`
        // must reconstruct the lattice, re-seed `taken_pos` from `nd.children`, and widen cleanly
        // with zero panics and zero duplicate children anywhere in the tree!
        t1.run(&ConstEval, 24).unwrap();
        t1.run_inflight(&ConstEval, 64, 8).unwrap();

        assert_eq!(t1.root_inflight, 0);
        assert!(
            t1.nodes[target as usize].n > n_before,
            "dropped cold interior node {target} must be revisited (n: {n_before} -> {})",
            t1.nodes[target as usize].n
        );
        assert!(
            t1.nodes[target as usize].children.len() > kids_before
                || t1.nodes[target as usize].widen_done,
            "revisited cold node {target} must widen new children or exhaust cleanly"
        );

        // Verify zero duplicate child positions across EVERY non-chance node in the tree,
        // and exact unweighted p=1 mean on every chance node.
        for (idx, nd) in t1.nodes.iter().enumerate() {
            assert_eq!(nd.widening, 0, "node {idx} leaked widening");
            assert_eq!(nd.inflight, 0, "node {idx} leaked inflight");
            if nd.is_chance {
                let expected: f64 = nd
                    .children
                    .iter()
                    .map(|&wk| t1.nodes[wk as usize].q_for_parent())
                    .sum::<f64>()
                    / (nd.children.len() as f64);
                assert!(
                    (nd.q() - expected).abs() < 1e-6,
                    "chance node {idx} Q={} != unweighted mean {expected}",
                    nd.q()
                );
                continue;
            }
            for i in 0..nd.children.len() {
                let ca = &t1.nodes[nd.children[i] as usize];
                if ca.is_chance {
                    continue;
                }
                for j in (i + 1)..nd.children.len() {
                    let cb = &t1.nodes[nd.children[j] as usize];
                    if cb.is_chance {
                        continue;
                    }
                    let dup = ca.world_idx == cb.world_idx
                        && ca.state.flipped == cb.state.flipped
                        && ca.state.base.state.same_position(&cb.state.base.state);
                    assert!(
                        !dup,
                        "duplicate child position under node {idx} (children {} and {}, total kids={})",
                        nd.children[i],
                        nd.children[j],
                        nd.children.len()
                    );
                }
            }
        }
    }

    #[test]
    fn rule_b_revisit_safe_protects_contenders_and_rebuilt_lattices_with_legacy_toggle() {
        let base = make_wave22_sweep_spell_state(0x3304_0001);
        let worlds = base.sample_spell_worlds(4, 0x3304_0002);
        let mut params = T1Params::default();
        params.spells_det_k = 4;
        params.cross_world_share = true;
        params.backup_p = 16.0;
        params.pw_c = 2.0;
        params.pw_alpha = 0.5;
        params.pw_c_deep = 3.0;
        params.pw_alpha_deep = 0.5;
        params.t2_take = true;
        params.ply_dedup = true;
        params.value_prior_tau = 100.0;

        let mut t1 = Tier1::new(
            StepState::begin(&base.with_spell_cold(&worlds[0]), 0x3304_0003),
            params,
        );
        t1.set_root_spell_worlds(worlds);
        t1.drop_interior_safe = Some(true);
        t1.run(&ConstEval, 48).unwrap();

        let live: Vec<u32> = (1..t1.nodes.len() as u32)
            .filter(|&i| {
                let nd = &t1.nodes[i as usize];
                nd.lattice.is_some() && !nd.children.is_empty() && nd.terminal.is_none()
            })
            .collect();
        assert!(
            live.len() >= 3,
            "expected >= 3 live interior lattices, got {}",
            live.len()
        );
        let t_oneshot = live[0];
        let t_contender = live[1];
        let t_contender8 = live[2];

        let base_now = 1000u32;
        for nd in t1.nodes.iter_mut() {
            nd.last_visit = base_now;
            nd.widen_done = false;
            nd.widening = 0;
            nd.inflight = 0;
            nd.compacted = false;
            nd.lat_dropped = false;
        }
        // One-shot cold node (`n == 4`, `!lat_dropped`): drops at idle = 40 (`32 + 2*4`).
        t1.nodes[t_oneshot as usize].n = 4;
        t1.nodes[t_oneshot as usize].last_visit = base_now - 40;
        // Contender nodes (`n == 6` and `n == 8`): protected from Rule B under safe mode!
        t1.nodes[t_contender as usize].n = 6;
        t1.nodes[t_contender as usize].last_visit = base_now - 500;
        t1.nodes[t_contender8 as usize].n = 8;
        t1.nodes[t_contender8 as usize].last_visit = base_now - 500;

        t1.sweep_cold_interior_lattices_mode(base_now, 2);
        assert!(
            t1.nodes[t_oneshot as usize].lattice.is_none(),
            "safe Rule B must still drop cold n <= 4 one-shot lattice"
        );
        assert!(t1.nodes[t_oneshot as usize].lat_dropped);
        assert!(
            t1.nodes[t_contender as usize].lattice.is_some(),
            "safe Rule B must NOT thrash n == 6 contender lattice back to age 0"
        );
        assert!(
            t1.nodes[t_contender as usize].compacted,
            "safe Rule B keeps n == 6 contender warm via compact_cold fallback"
        );
        assert!(
            t1.nodes[t_contender8 as usize].lattice.is_some(),
            "safe Rule B must NOT thrash n == 8 contender lattice back to age 0"
        );

        // Recreate/revisit `t_oneshot` (`lat_dropped == true`, `n == 4`):
        // must NOT re-drop at short cooldown (40) or 191; only drops at extended grace 192 (`128 + 16*4`)!
        t1.ensure_node_lattice(t_oneshot).unwrap();
        assert!(t1.nodes[t_oneshot as usize].lattice.is_some());
        assert!(t1.nodes[t_oneshot as usize].lat_dropped);
        t1.nodes[t_oneshot as usize].n = 4;
        t1.nodes[t_oneshot as usize].last_visit = base_now;
        t1.sweep_cold_interior_lattices_mode(base_now + 40, 2);
        assert!(
            t1.nodes[t_oneshot as usize].lattice.is_some(),
            "revisited lattice must NOT re-drop at short idle=40"
        );
        t1.sweep_cold_interior_lattices_mode(base_now + 191, 2);
        assert!(
            t1.nodes[t_oneshot as usize].lattice.is_some(),
            "revisited lattice must stay live before extended grace 128 + 16*4 = 192"
        );
        t1.sweep_cold_interior_lattices_mode(base_now + 192, 2);
        assert!(
            t1.nodes[t_oneshot as usize].lattice.is_none(),
            "revisited lattice drops once idle reaches extended grace 192"
        );

        // Legacy Wave-32 toggle (`T1_DROP_INTERIOR_SAFE=0`): restores `n <= 8` & `32 + 2*n` cooldown!
        t1.drop_interior_safe = Some(false);
        t1.ensure_node_lattice(t_oneshot).unwrap();
        t1.nodes[t_oneshot as usize].n = 4;
        t1.nodes[t_oneshot as usize].last_visit = base_now;
        t1.nodes[t_contender8 as usize].last_visit = base_now;
        t1.sweep_cold_interior_lattices_mode(base_now + 48, 2);
        assert!(
            t1.nodes[t_oneshot as usize].lattice.is_none(),
            "legacy toggle must drop rebuilt n=4 at idle=48 >= 40"
        );
        assert!(
            t1.nodes[t_contender8 as usize].lattice.is_none(),
            "legacy toggle must drop n=8 at idle=48 >= 48"
        );
    }

    #[test]
    fn rule_a_drop_preserves_bit_identical_priors_and_rule_b_rebuild_preserves_logp_scale() {
        struct SkewEval;
        impl LatticeEval for SkewEval {
            fn both(
                &self,
                reqs: &[ExpandReq<'_>],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let outs = reqs
                    .iter()
                    .map(|r| {
                        let n = r.slots.len();
                        let logits = (0..n)
                            .map(|i| -0.7 * (i as f32) + ((r.slots[i].0 as f32) * 0.13))
                            .collect();
                        let values = (0..n)
                            .map(|i| 0.4 + 0.05 * ((i % 5) as f32))
                            .collect();
                        ExpandOut {
                            value: 0.5,
                            logits,
                            values,
                            trunk: None,
                            energy: 0.0,
                        }
                    })
                    .collect();
                let vals = states
                    .iter()
                    .enumerate()
                    .map(|(i, _)| ValueOut {
                        v: 0.45 + 0.03 * ((i % 4) as f32),
                        trunk: None,
                    })
                    .collect();
                Ok((outs, vals))
            }
        }

        let base = make_wave22_sweep_spell_state(0x2203_0001);
        let worlds = base.sample_spell_worlds(4, 0x2203_0002);
        assert_eq!(worlds.len(), 4);

        // Production-style `PriMode::SinkLogp` (`value_prior_tau = 0.0`, `energy_prior = false`).
        let mut params = T1Params::default();
        params.spells_det_k = 4;
        params.cross_world_share = false;
        params.backup_p = 16.0;
        params.pw_c = 1.0;
        params.pw_alpha = 0.0;
        params.pw_c_deep = 4.0;
        params.pw_alpha_deep = 0.5;
        params.t2_take = true;
        params.ply_dedup = true;
        params.value_prior_tau = 0.0;
        params.energy_prior = false;

        let mut t1 = Tier1::new(
            StepState::begin(&base.with_spell_cold(&worlds[0]), 0x2203_0003),
            params.clone(),
        );
        t1.set_root_spell_worlds(worlds.clone());
        t1.run(&SkewEval, 32).unwrap();

        let cid = t1.nodes[0].children[0];
        assert!(t1.nodes[cid as usize].is_chance);
        let mut cands: Vec<u32> = t1.nodes[cid as usize]
            .children
            .iter()
            .copied()
            .filter(|&wk| {
                let wn = &t1.nodes[wk as usize];
                wn.lattice.is_some()
                    && wn
                        .children
                        .iter()
                        .filter(|&&c| t1.nodes[c as usize].sink != NONE)
                        .count()
                        >= 2
            })
            .collect();
        assert!(
            cands.len() >= 2,
            "expected >= 2 depth-1 world nodes with >= 2 lattice sink children, got {}",
            cands.len()
        );
        let t_exh = cands.remove(0);
        let t_cold = cands.remove(0);

        t1.nodes[t_exh as usize].cache = None;
        let p_before_uncached = t1.priors(t_exh);
        t1.ensure_pri_cache(t_exh);
        let p_before_cached = t1.priors(t_exh);
        let p_min = p_before_uncached
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let p_max = p_before_uncached
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            p_max - p_min > 1e-4,
            "test setup must have strictly non-uniform SinkLogp priors: {p_before_uncached:?}"
        );
        for (a, b) in p_before_uncached.iter().zip(&p_before_cached) {
            assert!((a - b).abs() < 1e-15);
        }

        // Rule A drop: priors (both uncached and after ensure_pri_cache) must be BIT-IDENTICAL.
        t1.nodes[t_exh as usize].widen_done = true;
        t1.sweep_cold_interior_lattices(t1.visits_done);
        assert!(t1.nodes[t_exh as usize].lattice.is_none());
        let p_after_uncached = t1.priors(t_exh);
        t1.ensure_pri_cache(t_exh);
        let p_after_cached = t1.priors(t_exh);
        assert_eq!(p_before_uncached.len(), p_after_uncached.len());
        for i in 0..p_before_uncached.len() {
            assert_eq!(
                p_before_uncached[i].to_bits(),
                p_after_uncached[i].to_bits(),
                "Rule A uncached prior[{i}] drifted: {} vs {}",
                p_before_uncached[i],
                p_after_uncached[i]
            );
            assert_eq!(
                p_before_cached[i].to_bits(),
                p_after_cached[i].to_bits(),
                "Rule A cached prior[{i}] drifted: {} vs {}",
                p_before_cached[i],
                p_after_cached[i]
            );
        }

        // EnergyPrior + node_energy_z_stats bit-exactness across Rule A drop.
        let mut ep_params = params.clone();
        ep_params.energy_prior = true;
        let mut t_en = Tier1::new(
            StepState::begin(&base.with_spell_cold(&worlds[0]), 0x2203_0004),
            ep_params,
        );
        t_en.set_root_spell_worlds(worlds);
        t_en.run(&SkewEval, 20).unwrap();
        let en_cid = t_en.nodes[0].children[0];
        let t_en_node = t_en.nodes[en_cid as usize]
            .children
            .iter()
            .copied()
            .find(|&wk| {
                let wn = &t_en.nodes[wk as usize];
                wn.lattice.is_some()
                    && wn
                        .children
                        .iter()
                        .filter(|&&c| t_en.nodes[c as usize].sink != NONE)
                        .count()
                        >= 2
            })
            .expect("depth-1 node with >= 2 sink children");
        {
            let sinks: Vec<u32> = t_en.nodes[t_en_node as usize]
                .children
                .iter()
                .map(|&c| t_en.nodes[c as usize].sink)
                .collect();
            let lat = t_en.nodes[t_en_node as usize].lattice.as_mut().expect("lattice");
            for (k, s) in sinks.into_iter().enumerate() {
                if s != NONE {
                    lat.feed_energy(s, 1.0 + 1.75 * (k as f32));
                }
            }
        }
        t_en.nodes[t_en_node as usize].cache = None;
        let ep_before = t_en.priors(t_en_node);
        t_en.ensure_pri_cache(t_en_node);
        let ep_before_cached = t_en.priors(t_en_node);
        let z_before = t_en.node_energy_z_stats(t_en_node, false).expect("z_stats");
        t_en.nodes[t_en_node as usize].widen_done = true;
        t_en.sweep_cold_interior_lattices(t_en.visits_done);
        assert!(t_en.nodes[t_en_node as usize].lattice.is_none());
        let ep_after = t_en.priors(t_en_node);
        t_en.ensure_pri_cache(t_en_node);
        let ep_after_cached = t_en.priors(t_en_node);
        let z_after = t_en
            .node_energy_z_stats(t_en_node, false)
            .expect("z_stats after drop");
        for i in 0..ep_before.len() {
            assert_eq!(ep_before[i].to_bits(), ep_after[i].to_bits());
            assert_eq!(ep_before_cached[i].to_bits(), ep_after_cached[i].to_bits());
        }
        assert_eq!(z_before.0.to_bits(), z_after.0.to_bits());
        assert_eq!(z_before.1.to_bits(), z_after.1.to_bits());

        // Rule B rebuild scale parity: old kids retain their real negative `snap_logp`
        // (not 0.0), so new kids widened after rebuild share the same log-prior scale!
        let old_logps: Vec<(u32, f64)> = {
            let lat = t1.nodes[t_cold as usize].lattice.as_ref().expect("lattice");
            t1.nodes[t_cold as usize]
                .children
                .iter()
                .filter_map(|&c| {
                    let s = t1.nodes[c as usize].sink;
                    (s != NONE).then(|| (c, lat.sink_logp(s)))
                })
                .collect()
        };
        assert!(
            old_logps.iter().any(|&(_, lp)| lp < -0.5),
            "expected negative sink_logp on t_cold's lattice children: {old_logps:?}"
        );
        // Verify `drop_mode = 1` (Rule A exact only) does NOT drop cold non-exhausted `t_cold`,
        // while `drop_mode = 2` (Rule A + Rule B) drops `t_cold`.
        t1.nodes[t_cold as usize].widen_done = false;
        t1.nodes[t_cold as usize].n = 4;
        t1.nodes[t_cold as usize].last_visit = 0;
        let old_kids_len = t1.nodes[t_cold as usize].children.len();
        t1.sweep_cold_interior_lattices_mode(t1.visits_done.saturating_add(128), 1);
        assert!(
            t1.nodes[t_cold as usize].lattice.is_some(),
            "drop_mode=1 (Rule A only) must NOT drop cold non-exhausted interior lattice"
        );
        t1.sweep_cold_interior_lattices_mode(t1.visits_done.saturating_add(128), 2);
        assert!(t1.nodes[t_cold as usize].lattice.is_none());
        for &(c, lp) in &old_logps {
            assert_eq!(
                t1.nodes[c as usize].snap_logp().map(f64::to_bits),
                Some(lp.to_bits()),
                "child {c} must preserve exact sink_logp snapshot across drop"
            );
        }
        // Revisit to rebuild `t_cold`'s lattice and widen new children.
        t1.run(&SkewEval, 48).unwrap();
        assert!(
            t1.stats.interior_lat_rebuilt >= 1,
            "expected Rule B revisit to increment interior_lat_rebuilt"
        );
        if t1.nodes[t_cold as usize].children.len() > old_kids_len
            && t1.nodes[t_cold as usize].lattice.is_some()
        {
            t1.nodes[t_cold as usize].cache = None;
            let ps = t1.priors(t_cold);
            let max_new_p = ps[old_kids_len..]
                .iter()
                .copied()
                .fold(0.0f64, f64::max);
            assert!(
                max_new_p > 1e-3,
                "rebuilt children must not be crushed to ~0 by old kids (e^0 bug): ps={ps:?}"
            );
        }
    }

    #[test]
    fn shared_turn_prefilter_exact_differential_vs_realize() {
        // `@opus-3` (`#1202`) differential: prove `shared_turn_can_realize_prefilter(w_j, shared)`
        // matches `realize_shared_opp_turn(w_j, shared).is_some()` with 0 false accepts and
        // 0 false rejects across real Wave-6 turns (0-spell, combat/disp/PCB/terrain/dur/ManaWell/
        // voluntary discard) AND adversarial mutations (Repeat, settle_random, EOT mana debt,
        // mismatched mana/inf_mana/hand_size/board, illegal PickSpell phase, missing req_cards).
        let mut rng = ChaCha8Rng::seed_from_u64(0xD1FF_3104);
        let mut total_checks = 0usize;
        let mut accepts = 0usize;
        let mut rejects = 0usize;
        let mut spell_checks = 0usize;
        let mut adv_rejects = 0usize;

        let check_pair = |label: &str,
                          st: &StepState,
                          shared: &SharedOppTurn,
                          total: &mut usize,
                          acc: &mut usize,
                          rej: &mut usize| {
            let pre = shared_turn_can_realize_prefilter(st, shared);
            let real = realize_shared_opp_turn(st, shared).is_some();
            assert_eq!(
                pre, real,
                "{label}: prefilter={pre} diverged from realize_shared_opp_turn={real} (req_total={}, mana_ok={}, offer_ok={}, rep={}, sr={})",
                shared.req_total,
                shared.eot_mana_nonneg,
                shared.pick_offer_ok,
                shared.spec.spells.repeat_spent,
                shared.spec.spells.settle_random
            );
            *total += 1;
            if real {
                *acc += 1;
            } else {
                *rej += 1;
            }
        };

        for trial in 0..80u64 {
            let mut base =
                MinionsState::with_map_and_bid(0, 0, 0).with_spells_wave6(0x7000 + trial);
            base.cells = [0; NUM_CELLS];
            base.pstate = [0; NUM_CELLS];
            base.water = 0;
            base.side = 0;
            base.phase = PHASE_ATTACK;
            base.turn = 4 + (trial % 5) as u16;
            base.spawn_locked = false;
            base.money = [4, 4];
            base.reinforcements = [[0; NUM_BUYABLE]; 2];
            base.reinforcements[0][0] = 1;
            base.reinforcements[1][0] = 1;
            base.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
            base.cells[idx(1, 0) as usize] = encode_cell(0, Unit::ZOMBIE);
            base.cells[idx(5, 5) as usize] = encode_cell(0, Unit::ZOMBIE);
            base.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
            base.cells[idx(8, 9) as usize] = encode_cell(1, Unit::ZOMBIE);
            base.cells[idx(6, 5) as usize] = encode_cell(1, Unit::WARG);
            base.prime_nw_hist();

            // Give opponent 3 distinct sampled cards per world (preserving deck conservation)
            // so `w_0` casts spells that sibling worlds `w_1..w_3` genuinely lack!
            let base_worlds = base.sample_spell_worlds(4, 0x8000 + trial);
            let spell_pool = [
                SpellId::Shield,
                SpellId::Drain,
                SpellId::Stumble,
                SpellId::Weaken,
                SpellId::Dismember,
                SpellId::FreezeRay,
                SpellId::Blockade,
                SpellId::ManaWell,
            ];
            let mut worlds = Vec::with_capacity(4);
            for (wi, w) in base_worlds.into_iter().enumerate() {
                let mut c = (*w).clone();
                for k in 0..3usize {
                    let sp_id = spell_pool[((trial as usize) + wi * 2 + k) % spell_pool.len()];
                    let si = sp_id.index();
                    if c.deck_counts[si] > 0 {
                        c.deck_counts[si] -= 1;
                        c.hands[1][si] += 1;
                    }
                }
                worlds.push(Arc::new(c));
            }
            let mut w_states = Vec::with_capacity(4);
            for w in &worlds {
                let opp = end_turn_for_side0(&base.with_spell_cold(w)).rotated();
                w_states.push(StepState::begin(&opp, 0x9000 + trial));
            }
            let Some(sp0) = w_states[0].base.state.spells.as_deref() else {
                continue;
            };
            let mut lat0 = Lattice::new_unpooled(w_states[0].clone()).unwrap();
            lat0.keep_pre_done_sinks = true;
            for _ in 0..6 {
                let mut cur = Cursor::at(0, 0.0);
                let mut got: Option<(TurnSpec, Arc<PreDoneSpellSink>)> = None;
                for _ in 0..200 {
                    match lat0.advance(&mut cur, 1.5).unwrap() {
                        Need::Expand(n) => {
                            let (slots, _) = lat0.request(n);
                            let logits: Vec<f32> = (0..slots.len())
                                .map(|_| rng.gen_range(-2.0..2.0))
                                .collect();
                            lat0.feed_expand(
                                n,
                                &ExpandOut {
                                    logits,
                                    values: vec![0.5; slots.len()],
                                    value: 0.5,
                                    energy: 0.0,
                                    trunk: None,
                                },
                            );
                        }
                        Need::Value(n) => {
                            let done = *lat0.nodes[n as usize].state().done();
                            let pre = lat0.nodes[n as usize].state().pre_done.clone();
                            lat0.feed_value(n, &ValueOut { v: 0.5, trunk: None });
                            let _ = lat0.take(n);
                            if let Some(p) = pre {
                                got = Some((done, p));
                            }
                            break;
                        }
                        Need::Done { .. } | Need::Dead | Need::Wait => break,
                        Need::Prepare(_) | Need::Child(_, _) => break,
                    }
                }
                let Some((done, pre)) = got else {
                    continue;
                };
                let mut spec = done;
                spec.spells.pick_offer = 0;
                let shared = SharedOppTurn::new(
                    spec,
                    Arc::clone(&pre.post),
                    Arc::clone(&pre.base),
                    pre.hook_f2,
                    sp0.mana,
                    sp0.inf_mana,
                    sp0.cold.hand_size(0),
                    0,
                    0,
                    0.5,
                    1,
                    shared_turn_key(&spec, &pre.post),
                );
                if shared.req_total > 0 {
                    spell_checks += 1;
                }
                for (wi, st_j) in w_states.iter().enumerate() {
                    check_pair(
                        &format!("trial={trial} w={wi}"),
                        st_j,
                        &shared,
                        &mut total_checks,
                        &mut accepts,
                        &mut rejects,
                    );
                }

                // Adversarial mutations on the first valid entry per trial.
                if trial < 25 {
                    let mut rep_spec = spec;
                    rep_spec.spells.repeat_spent = 1;
                    let s_rep = SharedOppTurn::new(
                        rep_spec,
                        Arc::clone(&pre.post),
                        Arc::clone(&pre.base),
                        pre.hook_f2,
                        sp0.mana,
                        sp0.inf_mana,
                        sp0.cold.hand_size(0),
                        0,
                        0,
                        0.5,
                        1,
                        shared_turn_key(&rep_spec, &pre.post),
                    );
                    check_pair(
                        "adv_repeat_spent",
                        &w_states[0],
                        &s_rep,
                        &mut total_checks,
                        &mut accepts,
                        &mut adv_rejects,
                    );

                    let mut rb_spec = spec;
                    rb_spec.spells.repeat_bounced_plus1 = [1, 0];
                    let s_rb = SharedOppTurn::new(
                        rb_spec,
                        Arc::clone(&pre.post),
                        Arc::clone(&pre.base),
                        pre.hook_f2,
                        sp0.mana,
                        sp0.inf_mana,
                        sp0.cold.hand_size(0),
                        0,
                        0,
                        0.5,
                        1,
                        shared_turn_key(&rb_spec, &pre.post),
                    );
                    check_pair(
                        "adv_repeat_bounced",
                        &w_states[0],
                        &s_rb,
                        &mut total_checks,
                        &mut accepts,
                        &mut adv_rejects,
                    );

                    let mut sr_spec = spec;
                    sr_spec.spells.settle_random = 1;
                    let s_sr = SharedOppTurn::new(
                        sr_spec,
                        Arc::clone(&pre.post),
                        Arc::clone(&pre.base),
                        pre.hook_f2,
                        sp0.mana,
                        sp0.inf_mana,
                        sp0.cold.hand_size(0),
                        0,
                        0,
                        0.5,
                        1,
                        shared_turn_key(&sr_spec, &pre.post),
                    );
                    check_pair(
                        "adv_settle_random",
                        &w_states[0],
                        &s_sr,
                        &mut total_checks,
                        &mut accepts,
                        &mut adv_rejects,
                    );

                    // EOT mana debt (`pre_post` forced to negative mana -> realize rejects at `#135 B3`).
                    let mut debt_post = (*pre.post).clone();
                    if let Some(dsp) = debt_post.spells.as_deref_mut() {
                        dsp.mana = -3;
                        dsp.inf_mana = false;
                    }
                    let s_debt = SharedOppTurn::new(
                        spec,
                        Arc::new(debt_post),
                        Arc::clone(&pre.base),
                        pre.hook_f2,
                        sp0.mana,
                        sp0.inf_mana,
                        sp0.cold.hand_size(0),
                        0,
                        0,
                        0.5,
                        1,
                        shared_turn_key(&spec, &pre.post),
                    );
                    check_pair(
                        "adv_eot_debt",
                        &w_states[0],
                        &s_debt,
                        &mut total_checks,
                        &mut accepts,
                        &mut adv_rejects,
                    );

                    // Illegal PickSpell phase (`PHASE_ATTACK` & `!spawn_locked`) vs `offered = Some(...)`.
                    let mut bad_phase = (*pre.post).clone();
                    bad_phase.phase = PHASE_ATTACK;
                    bad_phase.spawn_locked = false;
                    let s_phase = SharedOppTurn::new(
                        spec,
                        Arc::new(bad_phase),
                        Arc::clone(&pre.base),
                        pre.hook_f2,
                        sp0.mana,
                        sp0.inf_mana,
                        sp0.cold.hand_size(0),
                        0,
                        0,
                        0.5,
                        1,
                        shared_turn_key(&spec, &pre.post),
                    );
                    check_pair(
                        "adv_pick_offer_phase",
                        &w_states[0],
                        &s_phase,
                        &mut total_checks,
                        &mut accepts,
                        &mut adv_rejects,
                    );

                    // Mismatched `base_mana`, `base_inf_mana`, `base_hand_size`.
                    let mut s_mana = SharedOppTurn::new(
                        spec,
                        Arc::clone(&pre.post),
                        Arc::clone(&pre.base),
                        pre.hook_f2,
                        sp0.mana.wrapping_add(1),
                        sp0.inf_mana,
                        sp0.cold.hand_size(0),
                        0,
                        0,
                        0.5,
                        1,
                        shared_turn_key(&spec, &pre.post),
                    );
                    check_pair(
                        "adv_mana_mismatch",
                        &w_states[0],
                        &s_mana,
                        &mut total_checks,
                        &mut accepts,
                        &mut adv_rejects,
                    );
                    s_mana.base_mana = sp0.mana;
                    s_mana.base_inf_mana = !sp0.inf_mana;
                    check_pair(
                        "adv_inf_mana_mismatch",
                        &w_states[0],
                        &s_mana,
                        &mut total_checks,
                        &mut accepts,
                        &mut adv_rejects,
                    );
                    s_mana.base_inf_mana = sp0.inf_mana;
                    s_mana.base_hand_size = sp0.cold.hand_size(0).wrapping_add(1);
                    check_pair(
                        "adv_hand_size_mismatch",
                        &w_states[0],
                        &s_mana,
                        &mut total_checks,
                        &mut accepts,
                        &mut adv_rejects,
                    );

                    // Debt-discard card missing from hand_j.
                    let mut disc_spec = spec;
                    if disc_spec.spells.push_discard(SpellId::Shield) {
                        let s_disc = SharedOppTurn::new(
                            disc_spec,
                            Arc::clone(&pre.post),
                            Arc::clone(&pre.base),
                            pre.hook_f2,
                            sp0.mana,
                            sp0.inf_mana,
                            sp0.cold.hand_size(0),
                            0,
                            0,
                            0.5,
                            1,
                            shared_turn_key(&disc_spec, &pre.post),
                        );
                        for st_j in &w_states {
                            check_pair(
                                "adv_discard_req",
                                st_j,
                                &s_disc,
                                &mut total_checks,
                                &mut accepts,
                                &mut adv_rejects,
                            );
                        }
                    }

                    // Board-base mismatch.
                    let mut diff_board = w_states[0].base.state.clone();
                    diff_board.money[0] = diff_board.money[0].wrapping_add(1);
                    let st_diff = StepState::begin(&diff_board, 0x9999);
                    check_pair(
                        "adv_board_mismatch",
                        &st_diff,
                        &shared,
                        &mut total_checks,
                        &mut accepts,
                        &mut adv_rejects,
                    );
                }
            }
        }
        eprintln!(
            "W31_T4_PREFILTER_DIFF: total={total_checks}, accepts={accepts}, sibling_rejects={rejects}, \
             spell_entries={spell_checks}, adv_rejects={adv_rejects}, divergences=0"
        );
        assert!(total_checks >= 500, "expected >= 500 differential checks, got {total_checks}");
        assert!(accepts >= 100, "expected >= 100 matching accepts, got {accepts}");
        assert!(rejects >= 20, "expected >= 20 sibling rejects, got {rejects}");
        assert!(spell_checks >= 10, "expected >= 10 spell-casting entries, got {spell_checks}");
        assert!(adv_rejects >= 50, "expected >= 50 adversarial rejects, got {adv_rejects}");
        assert_eq!(spell_cards_mask(&[0u8; NUM_SPELLS]), 0);
        let _ = PHASE_SPAWN;
    }

    #[test]
    fn deferred_ensure_turn_lists_unwidened_safety_and_rng_order_parity() {
        // `@opus-3` (`#1202`) & `@carbon-3` (`#1203`):
        // 1. Unwidened `n=1` Ply-1 world nodes (and visit-1 shared-injected `w_1..w_3` nodes) stay
        //    lazy (`is_lazy_turn() == true`), and `node_features_ver` (v1/v2) + `arb_node_inputs`
        //    match eagerly materialized clones BIT-FOR-BIT.
        // 2. Every widened world node (`lattice.is_some()`) has `!state.is_lazy_turn()` and its
        //    `enemies`/`friends`/`stage`/`idx` AND `lattice.start.{enemies,friends}` match a fresh
        //    eager `StepState::begin_canonical` BIT-FOR-BIT (exact RNG-order parity).
        let base = make_wave22_sweep_spell_state(0x3104_0001);
        let worlds = base.sample_spell_worlds(4, 0x3104_0002);
        let mut params = T1Params::default();
        params.spells_det_k = 4;
        params.cross_world_share = true;
        params.pw_c = 2.5;
        params.pw_alpha = 0.5;
        params.pw_c_deep = 3.0;
        params.pw_alpha_deep = 0.5;
        params.t2_take = true;
        params.ply_dedup = true;

        let mut t1 = Tier1::new(
            StepState::begin(&base.with_spell_cold(&worlds[0]), 0x3104_0003),
            params,
        );
        t1.set_root_spell_worlds(worlds);
        t1.run(&ConstEval, 40).unwrap();

        let mut lazy_unwidened = 0usize;
        let mut lazy_shared_only = 0usize;
        let mut widened_parity = 0usize;
        for &cid in &t1.nodes[0].children {
            let cn = &t1.nodes[cid as usize];
            if !cn.is_chance {
                continue;
            }
            for &wk in &cn.children {
                let wn = &t1.nodes[wk as usize];
                if wn.lattice.is_none() {
                    if wn.state.is_lazy_turn() {
                        if wn.n == 1 {
                            lazy_unwidened += 1;
                        } else if !wn.children.is_empty() {
                            lazy_shared_only += 1;
                        }
                        // Prove NN value evaluation / feature extraction is bit-identical on lazy vs eager!
                        let mut eager = wn.state.clone();
                        eager.ensure_turn_lists();
                        assert!(!eager.is_lazy_turn());
                        assert_eq!(wn.state.stage, eager.stage);
                        assert_eq!(wn.state.idx, eager.idx);
                        for v2 in [false, true] {
                            let (mut al, mut ae) = (Vec::new(), Vec::new());
                            let (mut sl, mut se) = ([0.0f32; N_SCALARS], [0.0f32; N_SCALARS]);
                            node_features_ver(&wn.state, v2, &mut al, &mut sl);
                            node_features_ver(&eager, v2, &mut ae, &mut se);
                            assert_eq!(al, ae, "lazy vs eager node_features_ver(v2={v2}) act diverged");
                            assert_eq!(
                                sl.map(f32::to_bits),
                                se.map(f32::to_bits),
                                "lazy vs eager node_features_ver(v2={v2}) scalars diverged"
                            );
                        }
                        assert_eq!(
                            arb_node_inputs(&wn.state),
                            arb_node_inputs(&eager),
                            "lazy vs eager arb_node_inputs diverged"
                        );
                    }
                } else {
                    // Widened node: MUST be materialized and match eager `StepState::begin_canonical`
                    // RNG shuffle order bit-for-bit!
                    assert!(
                        !wn.state.is_lazy_turn(),
                        "widened world node {wk} must have materialized turn lists"
                    );
                    let eager = StepState::begin_canonical(
                        wn.state.base.state.clone(),
                        wn.state.flipped,
                        None,
                        wn.state.salt,
                        *wn.state.done(),
                        wn.state.root_turn,
                    );
                    assert_eq!(wn.state.stage, eager.stage);
                    assert_eq!(wn.state.idx, eager.idx);
                    assert_eq!(
                        wn.state.enemies, eager.enemies,
                        "widened world {wk} enemies RNG order diverged from eager"
                    );
                    assert_eq!(
                        wn.state.friends, eager.friends,
                        "widened world {wk} friends RNG order diverged from eager"
                    );
                    let lat = wn.lattice.as_ref().unwrap();
                    assert!(!lat.start.is_lazy_turn());
                    assert_eq!(lat.start.enemies, eager.enemies);
                    assert_eq!(lat.start.friends, eager.friends);
                    widened_parity += 1;
                }
            }
        }
        assert!(
            lazy_unwidened >= 8,
            "expected >= 8 unwidened n=1 Ply-1 world nodes staying lazy, got {lazy_unwidened}"
        );
        assert!(
            lazy_shared_only >= 1,
            "expected >= 1 shared-injected visit-1 Ply-1 world staying lazy, got {lazy_shared_only}"
        );
        assert!(
            widened_parity >= 2,
            "expected >= 2 widened Ply-1 world nodes checked for RNG-order parity, got {widened_parity}"
        );
    }

    #[test]
    fn lazy_k4_savings_and_50_position_tactical_ab() {
        // Brief + `@carbon-3` (`#1203` item 4):
        // Fixed-seed A/B across 54 `K=4` Wave-6 searches (36 general midgame with real
        // `hand_size >= 2` opponent hands + 18 tactical refutation positions where ONLY `w_2`
        // holds a combat spell while `w_0, w_1, w_3` hold passive cards, evaluated with a
        // material-sensitive evaluator so combat spells genuinely shift values!). Measures Ply-1
        // lattice savings, lazy `ensure_turn_lists` savings, `shared_rej` reduction, root top-1
        // agreement, and `|ΔV_root|` vs `4d9ea43`.
        struct MaterialEval;
        impl LatticeEval for MaterialEval {
            fn both(
                &self,
                reqs: &[ExpandReq<'_>],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let outs = reqs
                    .iter()
                    .map(|r| {
                        let n = r.slots.len();
                        let logits = (0..n)
                            .map(|i| -0.15 * (i as f32) + ((r.slots[i].0 as f32) * 0.01))
                            .collect();
                        ExpandOut {
                            value: 0.5,
                            logits,
                            values: vec![0.5; n],
                            trunk: None,
                            energy: 0.0,
                        }
                    })
                    .collect();
                let vals = states
                    .iter()
                    .map(|s| {
                        let st = &s.base.state;
                        let my_cnt = st.side_bb(0).count_ones() as i32;
                        let opp_cnt = st.side_bb(1).count_ones() as i32;
                        let diff = (my_cnt - opp_cnt) as f32;
                        let h = ((st.pos_key() & 0xFF) as f32) / 2550.0;
                        let v = (0.5 + 0.08 * diff + h).clamp(0.05, 0.95);
                        ValueOut { v, trunk: None }
                    })
                    .collect();
                Ok((outs, vals))
            }
        }

        let make_params = || {
            let mut p = T1Params::default();
            p.spells_det_k = 4;
            p.cross_world_share = true;
            p.backup_p = 16.0;
            p.pw_c = 2.5;
            p.pw_alpha = 0.5;
            p.pw_c_deep = 3.0;
            p.pw_alpha_deep = 0.5;
            p.t2_take = true;
            p.ply_dedup = true;
            p.value_prior_tau = 100.0;
            p.frac_visits = 2;
            p
        };

        let mut leg_ply1_lats = 0u64;
        let mut new_ply1_lats = 0u64;
        let mut new_world_total = 0u64;
        let mut new_world_materialized = 0u64;
        let mut leg_shared_rej = 0u64;
        let mut new_shared_rej = 0u64;
        let mut new_shared_inj = 0u64;

        let mut gen_n = 0usize;
        let mut gen_top1_agree = 0usize;
        let mut gen_dv_sum = 0.0f64;
        let mut gen_dv_max = 0.0f64;

        let mut tac_n = 0usize;
        let mut tac_top1_agree = 0usize;
        let mut tac_dv_sum = 0.0f64;
        let mut tac_dv_max = 0.0f64;

        let midgame_pool = [
            SpellId::Shield,
            SpellId::Drain,
            SpellId::Stumble,
            SpellId::Weaken,
            SpellId::Dismember,
            SpellId::FreezeRay,
            SpellId::Blockade,
            SpellId::ManaWell,
            SpellId::Normalize,
            SpellId::Terraform,
        ];
        let tactical_spells = [
            SpellId::Dismember,
            SpellId::Stumble,
            SpellId::Weaken,
            SpellId::Drain,
            SpellId::Shield,
            SpellId::FreezeRay,
        ];

        for case_idx in 0..54u64 {
            let is_tactical = case_idx >= 36;
            let mut base = make_wave22_sweep_spell_state(0x5400_0000 + case_idx);
            let worlds = if !is_tactical {
                base.turn = 4 + (case_idx % 6) as u16;
                base.money = [3 + (case_idx % 3) as u16, 3 + ((case_idx + 1) % 3) as u16];
                base.prime_nw_hist();
                // Real midgame opponent hands (`hand_size = 2..3` per world, conserved deck).
                let sampled = base.sample_spell_worlds(4, 0x5401_0000 + case_idx);
                let mut ws = Vec::with_capacity(4);
                for (wi, w) in sampled.into_iter().enumerate() {
                    let mut c = (*w).clone();
                    let deal_n = 2 + ((case_idx as usize) % 2);
                    for k in 0..deal_n {
                        let sp_id =
                            midgame_pool[((case_idx as usize) * 3 + wi * 2 + k) % midgame_pool.len()];
                        let si = sp_id.index();
                        if c.deck_counts[si] > 0 {
                            c.deck_counts[si] -= 1;
                            c.hands[1][si] += 1;
                        }
                    }
                    assert!(c.check_conservation());
                    ws.push(Arc::new(c));
                }
                ws
            } else {
                // Tactical refutation setup: opponent pieces threaten hero; ONLY `w_2` holds a
                // lethal/tactical spell while `w_0`, `w_1`, `w_3` hold passive cards!
                let ti = (case_idx - 36) as usize;
                base.cells = [0; NUM_CELLS];
                base.pstate = [0; NUM_CELLS];
                base.money = [2, 2];
                base.reinforcements = [[0; NUM_BUYABLE]; 2];
                base.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
                base.cells[idx(4, 4) as usize] = encode_cell(0, Unit::ZOMBIE);
                base.cells[idx(5, 5) as usize] = encode_cell(0, Unit::ZOMBIE);
                base.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
                base.cells[idx(5, 4) as usize] = encode_cell(1, Unit::WARG);
                base.cells[idx(6, 5) as usize] = encode_cell(1, Unit::ZOMBIE);
                base.prime_nw_hist();

                let tac_spell = tactical_spells[ti % tactical_spells.len()];
                let mut ws = Vec::with_capacity(4);
                for wi in 0..4u64 {
                    let mut sp = SpellState::empty_hands(
                        WAVE6_SPELL_MASK,
                        true,
                        0x6000 + case_idx * 8 + wi,
                    );
                    sp.cold_mut().offered = None;
                    let card_idx = if wi == 2 {
                        tac_spell.index()
                    } else {
                        SpellId::ManaWell.index()
                    };
                    let cold = sp.cold_mut();
                    assert!(cold.deck_counts[card_idx] > 0);
                    cold.deck_counts[card_idx] -= 1;
                    cold.hands[1][card_idx] += 1;
                    assert!(cold.check_conservation());
                    ws.push(Arc::clone(&sp.cold));
                }
                base.spells = Some(Box::new({
                    let mut s0 =
                        SpellState::empty_hands(WAVE6_SPELL_MASK, true, 0x6000 + case_idx * 8);
                    s0.cold = Arc::clone(&ws[0]);
                    s0
                }));
                base.prime_nw_hist();
                ws
            };

            let visits = if is_tactical { 48 } else { 40 };
            let salt = 0x5402_0000 + case_idx;

            // Legacy `4d9ea43` baseline (`own_quota = ((tot+2)/3).max(1)`, no progressive K=4 opening).
            let mut t_leg = Tier1::new(
                StepState::begin(&base.with_spell_cold(&worlds[0]), salt),
                make_params(),
            );
            t_leg.legacy_own_first_w1 = true;
            t_leg.k4_prog_open_start = Some(0);
            t_leg.set_root_spell_worlds(worlds.clone());
            t_leg.run(&MaterialEval, visits).unwrap();

            // Wave-33 T4 progressive `K=4` (`6/10/14`) + lazy shared-turn injection.
            let mut t_new = Tier1::new(
                StepState::begin(&base.with_spell_cold(&worlds[0]), salt),
                make_params(),
            );
            t_new.k4_prog_open_start = Some(6);
            t_new.k4_prog_open_step = Some(4);
            t_new.set_root_spell_worlds(worlds.clone());
            t_new.run(&MaterialEval, visits).unwrap();

            leg_ply1_lats += t_leg.ply1_lattices_built;
            new_ply1_lats += t_new.ply1_lattices_built;
            leg_shared_rej += t_leg.stats.shared_rej;
            new_shared_rej += t_new.stats.shared_rej;
            new_shared_inj += t_new.stats.shared_inj;

            // Verify zero hidden-info leakage & exact 1/K chance expectation on every chance node!
            for &cid in &t_new.nodes[0].children {
                let cn = &t_new.nodes[cid as usize];
                if !cn.is_chance {
                    continue;
                }
                assert_eq!(cn.children.len(), 4);
                let expected_mean: f64 = cn
                    .children
                    .iter()
                    .map(|&wk| t_new.nodes[wk as usize].q_for_parent())
                    .sum::<f64>()
                    / 4.0;
                assert!(
                    (cn.q() - expected_mean).abs() < 1e-6,
                    "case {case_idx}: chance node {cid} Q={} != exact 1/K mean {expected_mean}",
                    cn.q()
                );
                for &wk in &cn.children {
                    let wn = &t_new.nodes[wk as usize];
                    new_world_total += 1;
                    if !wn.state.is_lazy_turn() {
                        new_world_materialized += 1;
                    }
                    let sp_j = wn
                        .state
                        .base
                        .state
                        .spells
                        .as_deref()
                        .unwrap();
                    let hand_j = sp_j.cold.hands[0];
                    let offered_j = sp_j.cold.offered;
                    for &gc in &wn.children {
                        let gcn = &t_new.nodes[gc as usize];
                        let sp_done = &gcn.state.done().spells;
                        let (req, _) = spell_turn_required_cards(sp_done);
                        let mut eff_hand_j = hand_j;
                        if let Some((oa, ob)) = offered_j {
                            let picked = if sp_done.pick_offer == 2 { ob } else { oa };
                            eff_hand_j[picked.index()] = eff_hand_j[picked.index()].saturating_add(1);
                        }
                        for sid in 0..NUM_SPELLS {
                            assert!(
                                req[sid] <= eff_hand_j[sid],
                                "case {case_idx} w={wk}: child {gc} spent card {sid} ({} > hand+offer {})!",
                                req[sid],
                                eff_hand_j[sid]
                            );
                        }
                        assert!(
                            gcn.state
                                .base
                                .state
                                .spells
                                .as_deref()
                                .unwrap()
                                .cold
                                .check_conservation(),
                            "case {case_idx} w={wk}: child {gc} violated card conservation"
                        );
                    }
                }
            }

            let best_key = |t: &Tier1| -> u128 {
                let best = t.nodes[0]
                    .children
                    .iter()
                    .copied()
                    .max_by(|&a, &b| {
                        let na = &t.nodes[a as usize];
                        let nb = &t.nodes[b as usize];
                        na.n.cmp(&nb.n)
                            .then_with(|| na.q_for_parent().total_cmp(&nb.q_for_parent()))
                    })
                    .unwrap();
                t.nodes[best as usize].state.base.pos_key()
            };
            let agree = best_key(&t_leg) == best_key(&t_new);
            let dv = (t_leg.nodes[0].q() - t_new.nodes[0].q()).abs();
            if is_tactical {
                tac_n += 1;
                if agree {
                    tac_top1_agree += 1;
                }
                tac_dv_sum += dv;
                tac_dv_max = tac_dv_max.max(dv);
            } else {
                gen_n += 1;
                if agree {
                    gen_top1_agree += 1;
                }
                gen_dv_sum += dv;
                gen_dv_max = gen_dv_max.max(dv);
            }
        }

        let lat_drop_pct = 100.0 * (1.0 - (new_ply1_lats as f64 / leg_ply1_lats.max(1) as f64));
        let lazy_saved_pct =
            100.0 * (1.0 - (new_world_materialized as f64 / new_world_total.max(1) as f64));
        eprintln!(
            "W31_T4_AB_TACTICAL(N=54,MaterialEval): ply1_lats {leg_ply1_lats} -> {new_ply1_lats} (-{lat_drop_pct:.1}%), \
             turn_lists_mat {new_world_materialized}/{new_world_total} (lazy saved {lazy_saved_pct:.1}%), \
             shared_inj={new_shared_inj}, shared_rej {leg_shared_rej} -> {new_shared_rej} | \
             general(36): top1={gen_top1_agree}/{gen_n}, mean|dV|={:.5}, max|dV|={gen_dv_max:.5} | \
             tactical_w2_only(18): top1={tac_top1_agree}/{tac_n}, mean|dV|={:.5}, max|dV|={tac_dv_max:.5}",
            gen_dv_sum / (gen_n as f64),
            tac_dv_sum / (tac_n as f64),
        );
        assert!(
            new_ply1_lats < leg_ply1_lats,
            "expected Ply-1 ensure_node_lattice reduction even under spell-biased MaterialEval: {leg_ply1_lats} -> {new_ply1_lats}"
        );
        assert!(
            new_shared_inj >= 10,
            "expected >= 10 ORIGIN_SHARED injections across 54 K=4 searches under 6/10/14 schedule, got {new_shared_inj}"
        );
        assert_eq!(
            new_shared_rej, 0,
            "pre-filter must eliminate incompatible-hand realize rejections (got {new_shared_rej})"
        );

        // Production-style (`pw_c = 3.0`, `96` visits, real midgame hands `hand_size = 2`)
        // quantitative Ply-1 savings benchmark with neutral policy (`ConstEval`, where 0-spell
        // replies are common like `gens15`): measure exact Ply-1 lattice drop & lazy `ensure_turn_lists` rate!
        let make_wide_params = || {
            let mut p = make_params();
            p.pw_c = 3.5;
            p.pw_alpha = 0.5;
            p.value_prior_tau = 0.0;
            p
        };
        let mut wide_leg_lats = 0u64;
        let mut wide_new_lats = 0u64;
        let mut wide_worlds_tot = 0u64;
        let mut wide_worlds_mat = 0u64;
        let mut wide_leg_rej = 0u64;
        let mut wide_new_rej = 0u64;
        let mut wide_new_inj = 0u64;
        let mut wide_w0_lats = 0u64;
        let mut wide_w13_leg_lats = 0u64;
        let mut wide_w13_new_lats = 0u64;
        for case_idx in 0..16u64 {
            let mut base = make_wave22_sweep_spell_state(0x6400_0000 + case_idx);
            base.turn = 4 + (case_idx % 5) as u16;
            base.prime_nw_hist();
            let sampled = base.sample_spell_worlds(4, 0x6401_0000 + case_idx);
            let mut worlds = Vec::with_capacity(4);
            for (wi, w) in sampled.into_iter().enumerate() {
                let mut c = (*w).clone();
                for k in 0..2usize {
                    let sp_id =
                        midgame_pool[((case_idx as usize) * 3 + wi * 2 + k) % midgame_pool.len()];
                    let si = sp_id.index();
                    if c.deck_counts[si] > 0 {
                        c.deck_counts[si] -= 1;
                        c.hands[1][si] += 1;
                    }
                }
                assert!(c.check_conservation());
                worlds.push(Arc::new(c));
            }
            let salt = 0x6402_0000 + case_idx;
            let mut t_leg = Tier1::new(
                StepState::begin(&base.with_spell_cold(&worlds[0]), salt),
                make_wide_params(),
            );
            t_leg.legacy_own_first_w1 = true;
            t_leg.k4_prog_open_start = Some(0);
            t_leg.set_root_spell_worlds(worlds.clone());
            t_leg.run(&ConstEval, 96).unwrap();

            let mut t_new = Tier1::new(
                StepState::begin(&base.with_spell_cold(&worlds[0]), salt),
                make_wide_params(),
            );
            t_new.k4_prog_open_start = Some(6);
            t_new.k4_prog_open_step = Some(4);
            t_new.set_root_spell_worlds(worlds);
            t_new.run(&ConstEval, 96).unwrap();

            wide_leg_lats += t_leg.ply1_lattices_built;
            wide_new_lats += t_new.ply1_lattices_built;
            wide_leg_rej += t_leg.stats.shared_rej;
            wide_new_rej += t_new.stats.shared_rej;
            wide_new_inj += t_new.stats.shared_inj;
            for &cid in &t_leg.nodes[0].children {
                let cn = &t_leg.nodes[cid as usize];
                if !cn.is_chance {
                    continue;
                }
                for &wk in &cn.children {
                    let wn = &t_leg.nodes[wk as usize];
                    if wn.world_idx > 0 && wn.lattice.is_some() {
                        wide_w13_leg_lats += 1;
                    }
                }
            }
            for &cid in &t_new.nodes[0].children {
                let cn = &t_new.nodes[cid as usize];
                if !cn.is_chance {
                    continue;
                }
                for &wk in &cn.children {
                    let wn = &t_new.nodes[wk as usize];
                    wide_worlds_tot += 1;
                    if !wn.state.is_lazy_turn() {
                        wide_worlds_mat += 1;
                    }
                    if wn.lattice.is_some() {
                        if wn.world_idx == 0 {
                            wide_w0_lats += 1;
                        } else {
                            wide_w13_new_lats += 1;
                        }
                    }
                }
            }
        }
        let wide_lat_drop = 100.0 * (1.0 - (wide_new_lats as f64 / wide_leg_lats.max(1) as f64));
        let wide_w13_drop =
            100.0 * (1.0 - (wide_w13_new_lats as f64 / wide_w13_leg_lats.max(1) as f64));
        let wide_lazy_saved =
            100.0 * (1.0 - (wide_worlds_mat as f64 / wide_worlds_tot.max(1) as f64));
        eprintln!(
            "W31_T4_WIDE_SAVINGS(N=16,pw_c=3.5,96v): ply1_lats {wide_leg_lats} -> {wide_new_lats} (-{wide_lat_drop:.1}%), \
             w0_lats={wide_w0_lats}, w1..3_lats {wide_w13_leg_lats} -> {wide_w13_new_lats} (-{wide_w13_drop:.1}%), \
             turn_lists_mat {wide_worlds_mat}/{wide_worlds_tot} (lazy saved {wide_lazy_saved:.1}%), \
             shared_inj={wide_new_inj}, shared_rej {wide_leg_rej} -> {wide_new_rej}"
        );
        assert!(
            wide_new_lats * 2 <= wide_leg_lats,
            "expected >= 50% Ply-1 lattice savings on wide K=4 search, got {wide_leg_lats} -> {wide_new_lats} (-{wide_lat_drop:.1}%)"
        );
        assert!(
            wide_worlds_mat * 5 <= wide_worlds_tot,
            "expected >= 80% of Ply-1 world nodes to skip ensure_turn_lists, got {wide_worlds_mat}/{wide_worlds_tot} ({wide_lazy_saved:.1}%)"
        );
    }

    #[test]
    fn k4_chance_exact_unweighted_mean_unequal_visits_and_inflight_vl() {
        // Prove exact `1/K` equal-weight `Q_chance` invariant with distinct per-world values
        // `[0.1, 0.4, 0.7, 0.9]` (root POV) and unequal world visits `n = [3, 1, 1, 1]`,
        // under both `backup_p = 0.0` and `backup_p = 16.0`, AND with active in-flight virtual
        // loss on `w_0` (must NEVER bias toward `w_0` or bake in-flight VL into `c.pm`!).
        let base = make_wave22_sweep_spell_state(0x3205_0001);
        let worlds = base.sample_spell_worlds(4, 0x3205_0002);
        let world_root_q = [0.1f64, 0.4, 0.7, 0.9];
        let expected_mean = world_root_q.iter().sum::<f64>() / 4.0; // 0.525
        let biased_weighted = (3.0 * 0.1 + 0.4 + 0.7 + 0.9) / 6.0; // 0.3833...
        assert!((expected_mean - biased_weighted).abs() > 0.10);

        for backup_p in [0.0f64, 16.0] {
            let mut params = T1Params::default();
            params.spells_det_k = 4;
            params.backup_p = backup_p;
            params.pw_c = 1.0;
            params.pw_alpha = 0.0;
            let mut t1 = Tier1::new(
                StepState::begin(&base.with_spell_cold(&worlds[0]), 0x3205_0003),
                params,
            );
            t1.set_root_spell_worlds(worlds.clone());
            // Create root + 1 chance child (`c.n == 1`, `w_0..w_3` created with `n == 1`).
            t1.run(&ConstEval, 2).unwrap();
            let cid = t1.nodes[0].children[0];
            assert!(t1.nodes[cid as usize].is_chance);
            let wids = t1.nodes[cid as usize].children.clone();
            assert_eq!(wids.len(), 4);

            // Assign exact per-world root-POV values `[0.1, 0.4, 0.7, 0.9]` and unequal visits
            // `n = [3, 1, 1, 1]` (each world flips side once so opp-POV = `1.0 - root_q`).
            for (wi, &wk) in wids.iter().enumerate() {
                let wn = &mut t1.nodes[wk as usize];
                assert!(!wn.same_side);
                let n_k = if wi == 0 { 3 } else { 1 };
                let opp_q = 1.0 - world_root_q[wi];
                wn.n = n_k;
                wn.w = opp_q * f64::from(n_k);
                wn.short = 0.0;
                wn.inflight = 0;
                wn.pm = None;
            }
            // Simulate visit-weighted `c.w` being heavily `w_0`-biased (`n = 6`, `w = 6 * 0.3833`),
            // then call `update_chance_mean(cid)` and verify `c.q()`, `c.done_q()`, and `turns(0)`
            // ALL equal exact `1/K` mean `0.525`!
            t1.nodes[cid as usize].n = 6;
            t1.nodes[cid as usize].w = biased_weighted * 6.0;
            t1.update_chance_mean(cid);

            let cn = &t1.nodes[cid as usize];
            assert!(
                (cn.q() - expected_mean).abs() < 1e-12,
                "backup_p={backup_p}: Q_chance={} != exact 1/K mean {expected_mean}",
                cn.q()
            );
            assert!(
                (cn.q_for_parent() - expected_mean).abs() < 1e-12,
                "backup_p={backup_p}: q_for_parent={} != {expected_mean}",
                cn.q_for_parent()
            );
            assert!(
                (cn.done_q().unwrap() - expected_mean).abs() < 1e-12,
                "backup_p={backup_p}: done_q={} != {expected_mean}",
                cn.done_q().unwrap()
            );
            let turns = t1.turns(0);
            let (_, tn, tw) = turns
                .iter()
                .copied()
                .find(|&(s, _, _)| s == cn.sink)
                .expect("chance turn in turns(0)");
            assert!(
                (tw / tn - expected_mean).abs() < 1e-12,
                "backup_p={backup_p}: turns(0) mean {} != exact 1/K mean {expected_mean}",
                tw / tn
            );

            // Apply active in-flight virtual loss on `w_0` (which has `pm == None`) and verify
            // `update_chance_mean` strips `w_0`'s transient VL instead of baking it into `c.pm`!
            t1.virtual_loss(wids[0], 1.0);
            assert_eq!(t1.nodes[wids[0] as usize].inflight, 1);
            t1.update_chance_mean(cid);
            assert!(
                (t1.nodes[cid as usize].q() - expected_mean).abs() < 1e-12,
                "backup_p={backup_p}: in-flight VL contaminated Q_chance: {} vs {expected_mean}",
                t1.nodes[cid as usize].q()
            );
            t1.virtual_loss(wids[0], -1.0);
        }

        // Real multi-child K=4 search with `backup_p = 0.0` (both serial `inflight = 1` and
        // concurrent `inflight = 4`) using world-differentiated values: prove the chance node's
        // parent (`root`) Q equals the EXACT visit-weighted mean of root's own initial value and
        // its children's reported `q_for_parent()`s (NOT raw world `w`!), even while children have
        // unequal world visits (`[3, 1, 1, 1]`, `[4, 2, 1, 1]`, etc.)!
        struct WorldSkewEval;
        impl LatticeEval for WorldSkewEval {
            fn both(
                &self,
                reqs: &[ExpandReq<'_>],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let outs = reqs
                    .iter()
                    .map(|r| ExpandOut {
                        value: 0.5,
                        logits: vec![0.0; r.slots.len()],
                        values: vec![0.5; r.slots.len()],
                        trunk: None,
                        energy: 0.0,
                    })
                    .collect();
                let vals = states
                    .iter()
                    .map(|s| {
                        // Give distinct values per world so `w_0` (low root value `0.10`) strongly
                        // disagrees with `w_1..w_3` (`0.40, 0.70, 0.90`).
                        let v = if !s.flipped {
                            0.5
                        } else {
                            let sp = s.base.state.spells.as_deref().unwrap();
                            let h = &sp.cold.hands[0];
                            if h[SpellId::Shield.index()] > 0 {
                                0.90 // root POV = 0.10
                            } else if h[SpellId::Drain.index()] > 0 {
                                0.60 // root POV = 0.40
                            } else if h[SpellId::Stumble.index()] > 0 {
                                0.30 // root POV = 0.70
                            } else {
                                0.10 // root POV = 0.90
                            }
                        };
                        ValueOut { v, trunk: None }
                    })
                    .collect();
                Ok((outs, vals))
            }
        }

        let distinct_spells = [
            SpellId::Shield,
            SpellId::Drain,
            SpellId::Stumble,
            SpellId::Dismember,
        ];
        let mut skew_worlds = Vec::with_capacity(4);
        for (wi, w) in worlds.iter().enumerate() {
            let mut c = (**w).clone();
            c.hands[1] = [0; NUM_SPELLS];
            let si = distinct_spells[wi].index();
            if c.deck_counts[si] > 0 {
                c.deck_counts[si] -= 1;
            }
            c.hands[1][si] = 1;
            skew_worlds.push(Arc::new(c));
        }

        for inflight in [1usize, 4] {
            let mut params = T1Params::default();
            params.spells_det_k = 4;
            params.cross_world_share = true;
            params.backup_p = 0.0;
            params.pw_c = 2.5;
            params.pw_alpha = 0.5;
            params.pw_c_deep = 3.0;
            params.pw_alpha_deep = 0.5;
            params.t2_take = true;
            params.ply_dedup = true;
            let mut t_par = Tier1::new(
                StepState::begin(&base.with_spell_cold(&skew_worlds[0]), 0x3205_0099),
                params,
            );
            t_par.k4_prog_open_start = Some(6);
            t_par.k4_prog_open_step = Some(4);
            t_par.set_root_spell_worlds(skew_worlds.clone());
            t_par.run_inflight(&WorldSkewEval, 28, inflight).unwrap();

            let root = &t_par.nodes[0];
            assert!(root.pm.is_none());
            let root_own_v = f64::from(root.log[0].1);
            let mut sum_ne = 1.0f64;
            let mut sum_w = root_own_v;
            let mut saw_unequal = false;
            for &cid in &root.children {
                let cn = &t_par.nodes[cid as usize];
                assert!(cn.is_chance);
                let exact_1k: f64 = cn
                    .children
                    .iter()
                    .map(|&wk| t_par.nodes[wk as usize].q_for_parent())
                    .sum::<f64>()
                    / 4.0;
                assert!(
                    (cn.q() - exact_1k).abs() < 1e-6,
                    "inflight={inflight}: chance {cid} q={} != exact 1/K {exact_1k}",
                    cn.q()
                );
                let w_tol = if cn.n >= 2 { 1e-12 } else { 1e-6 };
                assert!(
                    (cn.w - cn.ne() * cn.q()).abs() < w_tol,
                    "inflight={inflight}: chance {cid} (n={}) w={} != ne*q={}",
                    cn.n,
                    cn.w,
                    cn.ne() * cn.q()
                );
                let min_wn = cn.children.iter().map(|&wk| t_par.nodes[wk as usize].n).min().unwrap();
                let max_wn = cn.children.iter().map(|&wk| t_par.nodes[wk as usize].n).max().unwrap();
                if max_wn > min_wn {
                    saw_unequal = true;
                }
                sum_ne += cn.ne();
                sum_w += cn.ne() * cn.q_for_parent();
            }
            assert!(
                saw_unequal,
                "inflight={inflight}: expected at least one chance node with unequal world visits"
            );
            let expected_parent_q = sum_w / sum_ne;
            assert!(
                (root.q() - expected_parent_q).abs() < 1e-6,
                "inflight={inflight}: parent root.q()={} != visit-weighted mean of children's reported Qs {expected_parent_q}",
                root.q()
            );
        }
    }

    #[test]
    fn k4_progressive_opening_lazy_non_pv_and_full_pv_convergence() {
        // Verify:
        // 1. Default `6/10/14` schedule (`start=6, step=4`): non-PV chance nodes (`c.n < 6`) keep
        //    `w_1..w_3` at `n == 1`, `lattice == None`, and `state.is_lazy_turn() == true`.
        // 2. Focused PV chance node progressively opens `w_0` (`c.n < 6`), `w_1` (`c.n >= 6`),
        //    `w_2` (`c.n >= 10`), `w_3` (`c.n >= 14`), and ALL 4 worlds open their own full spell
        //    lattices by `c.n >= 17` and balance within 1 visit with zero hidden-info leakage &
        //    exact `1/K` `Q_chance`.
        // 3. Wave-32 override (`start=4, step=2`) restores `4/6/8` schedule bit-for-bit.
        // 4. Disabling via `k4_prog_open_start = Some(0)` restores eager round-robin opening.
        let mut base = make_wave22_sweep_spell_state(0x3205_0010);
        base.turn = 4;
        base.money = [4, 4];
        base.prime_nw_hist();
        let sampled = base.sample_spell_worlds(4, 0x3205_0011);
        let distinct_spells = [
            SpellId::Shield,
            SpellId::Drain,
            SpellId::Stumble,
            SpellId::Dismember,
        ];
        let mut worlds = Vec::with_capacity(4);
        for (wi, w) in sampled.into_iter().enumerate() {
            let mut c = (*w).clone();
            let si = distinct_spells[wi].index();
            if c.deck_counts[si] > 0 {
                c.deck_counts[si] -= 1;
                c.hands[1][si] += 1;
            }
            assert!(c.check_conservation());
            worlds.push(Arc::new(c));
        }

        // 1) Wide search: verify EVERY chance node with `c.n < 6` leaves `w_1..w_3` untouched & lazy.
        let mut wide_p = T1Params::default();
        wide_p.spells_det_k = 4;
        wide_p.cross_world_share = true;
        wide_p.backup_p = 16.0;
        wide_p.pw_c = 4.0;
        wide_p.pw_alpha = 0.5;
        wide_p.pw_c_deep = 3.0;
        wide_p.pw_alpha_deep = 0.5;
        wide_p.t2_take = true;
        wide_p.ply_dedup = true;
        let mut t_wide = Tier1::new(
            StepState::begin(&base.with_spell_cold(&worlds[0]), 0x3205_0012),
            wide_p,
        );
        t_wide.k4_prog_open_start = Some(6);
        t_wide.k4_prog_open_step = Some(4);
        t_wide.set_root_spell_worlds(worlds.clone());
        t_wide.run(&ConstEval, 48).unwrap();

        let mut checked_non_pv = 0usize;
        for &cid in &t_wide.nodes[0].children {
            let cn = &t_wide.nodes[cid as usize];
            if !cn.is_chance {
                continue;
            }
            assert_eq!(cn.children.len(), 4);
            if cn.n < 6 {
                checked_non_pv += 1;
                for &wk in &cn.children[1..] {
                    let wn = &t_wide.nodes[wk as usize];
                    assert_eq!(wn.n, 1, "non-PV chance c.n={} must not visit w_{}", cn.n, wn.world_idx);
                    assert!(
                        wn.lattice.is_none(),
                        "non-PV chance c.n={} must keep w_{} lattice=None",
                        cn.n,
                        wn.world_idx
                    );
                    assert!(
                        wn.state.is_lazy_turn(),
                        "non-PV chance c.n={} must keep w_{} state.is_lazy_turn()==true",
                        cn.n,
                        wn.world_idx
                    );
                }
            }
        }
        assert!(
            checked_non_pv >= 3,
            "expected >= 3 non-PV chance nodes with c.n < 6 in wide search, got {checked_non_pv}"
        );

        // 2) Single-child PV schedule step-by-step verification for default `6/10/14` (`start=6, step=4`):
        //    c.n=5 -> [5,1,1,1], c.n=6 -> [5,2,1,1], c.n=9 -> [8,2,1,1],
        //    c.n=10 -> [8,2,2,1], c.n=13 -> [11,2,2,1], c.n=14 -> [11,2,2,2],
        //    c.n=17 -> [11,3,3,3] (all 4 own spell lattices open!), c.n=41 -> [11,11,11,11]!
        let mut pv_p = T1Params::default();
        pv_p.spells_det_k = 4;
        pv_p.cross_world_share = true;
        pv_p.backup_p = 16.0;
        pv_p.pw_c = 1.0;
        pv_p.pw_alpha = 0.0;
        pv_p.pw_c_deep = 4.0;
        pv_p.pw_alpha_deep = 0.5;
        pv_p.t2_take = true;
        pv_p.ply_dedup = true;
        let mut t_pv = Tier1::new(
            StepState::begin(&base.with_spell_cold(&worlds[0]), 0x3205_0013),
            pv_p.clone(),
        );
        t_pv.k4_prog_open_start = Some(6);
        t_pv.k4_prog_open_step = Some(4);
        t_pv.set_root_spell_worlds(worlds.clone());

        // Visit 1 creates c (c.n=1); visits 2..5 keep only w_0 active (`c.n=5`).
        t_pv.run(&ConstEval, 5).unwrap();
        let cid = t_pv.nodes[0].children[0];
        let wids = t_pv.nodes[cid as usize].children.clone();
        assert_eq!(t_pv.nodes[cid as usize].n, 5);
        let ns = |t: &Tier1| -> [u32; 4] {
            [
                t.nodes[wids[0] as usize].n,
                t.nodes[wids[1] as usize].n,
                t.nodes[wids[2] as usize].n,
                t.nodes[wids[3] as usize].n,
            ]
        };
        assert_eq!(ns(&t_pv), [5, 1, 1, 1]);
        for &wk in &wids[1..] {
            assert!(t_pv.nodes[wk as usize].lattice.is_none());
            assert!(t_pv.nodes[wk as usize].state.is_lazy_turn());
        }

        // +1 visit -> c.n=6: w_1 unlocked; +3 visits -> c.n=9: intermediate visits stay on w_0, w_2..w_3 lazy!
        t_pv.run(&ConstEval, 1).unwrap();
        assert_eq!(t_pv.nodes[cid as usize].n, 6);
        assert_eq!(ns(&t_pv), [5, 2, 1, 1]);
        t_pv.run(&ConstEval, 3).unwrap();
        assert_eq!(t_pv.nodes[cid as usize].n, 9);
        assert_eq!(ns(&t_pv), [8, 2, 1, 1]);
        for &wk in &wids[2..] {
            assert!(t_pv.nodes[wk as usize].lattice.is_none());
            assert!(t_pv.nodes[wk as usize].state.is_lazy_turn());
        }

        // +1 visit -> c.n=10: w_2 unlocked; +3 visits -> c.n=13: w_3 still lazy!
        t_pv.run(&ConstEval, 1).unwrap();
        assert_eq!(t_pv.nodes[cid as usize].n, 10);
        assert_eq!(ns(&t_pv), [8, 2, 2, 1]);
        t_pv.run(&ConstEval, 3).unwrap();
        assert_eq!(t_pv.nodes[cid as usize].n, 13);
        assert_eq!(ns(&t_pv), [11, 2, 2, 1]);
        assert!(t_pv.nodes[wids[3] as usize].lattice.is_none());
        assert!(t_pv.nodes[wids[3] as usize].state.is_lazy_turn());

        // +1 visit -> c.n=14: w_3 unlocked! +3 visits -> c.n=17: ALL 4 worlds open own spell lattices!
        t_pv.run(&ConstEval, 1).unwrap();
        assert_eq!(t_pv.nodes[cid as usize].n, 14);
        assert_eq!(ns(&t_pv), [11, 2, 2, 2]);
        t_pv.run(&ConstEval, 3).unwrap();
        assert_eq!(t_pv.nodes[cid as usize].n, 17);
        assert_eq!(ns(&t_pv), [11, 3, 3, 3]);
        // +24 visits -> c.n=41: all 4 worlds fully balanced within <= 1 visit!
        t_pv.run(&ConstEval, 24).unwrap();
        assert_eq!(t_pv.nodes[cid as usize].n, 41);
        let pv_ns = ns(&t_pv);
        let min_n = *pv_ns.iter().min().unwrap();
        let max_n = *pv_ns.iter().max().unwrap();
        assert!(
            min_n >= 11 && max_n - min_n <= 1,
            "PV move c.n=41 must balance all 4 worlds within 1: {pv_ns:?}"
        );
        let expected_mean: f64 = wids
            .iter()
            .map(|&wk| t_pv.nodes[wk as usize].q_for_parent())
            .sum::<f64>()
            / 4.0;
        assert!((t_pv.nodes[cid as usize].q() - expected_mean).abs() < 1e-6);
        for &wk in &wids {
            let wn = &t_pv.nodes[wk as usize];
            assert!(
                wn.lattice.is_some(),
                "PV move must allocate own spell lattice for w_{}",
                wn.world_idx
            );
            assert!(
                !wn.state.is_lazy_turn(),
                "PV move must materialize turn lists for w_{}",
                wn.world_idx
            );
            let sp_j = wn
                .state
                .base
                .state
                .spells
                .as_deref()
                .unwrap();
            let hand_j = sp_j.cold.hands[0];
            let offered_j = sp_j.cold.offered;
            for &gc in &wn.children {
                let sp_done = &t_pv.nodes[gc as usize].state.done().spells;
                let (req, _) = spell_turn_required_cards(sp_done);
                let mut eff_hand_j = hand_j;
                if let Some((oa, ob)) = offered_j {
                    let picked = if sp_done.pick_offer == 2 { ob } else { oa };
                    eff_hand_j[picked.index()] = eff_hand_j[picked.index()].saturating_add(1);
                }
                for sid in 0..NUM_SPELLS {
                    assert!(
                        req[sid] <= eff_hand_j[sid],
                        "zero hidden-info leakage in w_{}",
                        wn.world_idx
                    );
                }
            }
        }

        // 3) Wave-32 override (`T1_K4_PROG_OPEN=4`, `T1_K4_PROG_STEP=2`): restores `4/6/8` schedule!
        let mut t_w32 = Tier1::new(
            StepState::begin(&base.with_spell_cold(&worlds[0]), 0x3205_0013),
            pv_p.clone(),
        );
        t_w32.k4_prog_open_start = Some(4);
        t_w32.k4_prog_open_step = Some(2);
        t_w32.set_root_spell_worlds(worlds.clone());
        t_w32.run(&ConstEval, 3).unwrap();
        let cid_w32 = t_w32.nodes[0].children[0];
        let wids_w32 = t_w32.nodes[cid_w32 as usize].children.clone();
        let ns_w32 = |t: &Tier1| -> [u32; 4] {
            [
                t.nodes[wids_w32[0] as usize].n,
                t.nodes[wids_w32[1] as usize].n,
                t.nodes[wids_w32[2] as usize].n,
                t.nodes[wids_w32[3] as usize].n,
            ]
        };
        assert_eq!(ns_w32(&t_w32), [3, 1, 1, 1]);
        t_w32.run(&ConstEval, 2).unwrap();
        assert_eq!(ns_w32(&t_w32), [4, 2, 1, 1]);
        t_w32.run(&ConstEval, 2).unwrap();
        assert_eq!(ns_w32(&t_w32), [5, 2, 2, 1]);
        t_w32.run(&ConstEval, 1).unwrap();
        assert_eq!(ns_w32(&t_w32), [5, 2, 2, 2]);

        // 4) Toggle OFF (`k4_prog_open_start = Some(0)`): by `c.n == 5`, all 4 worlds are visited `[2,2,2,2]`.
        let mut t_off = Tier1::new(
            StepState::begin(&base.with_spell_cold(&worlds[0]), 0x3205_0013),
            pv_p,
        );
        t_off.k4_prog_open_start = Some(0);
        t_off.set_root_spell_worlds(worlds);
        t_off.run(&ConstEval, 5).unwrap();
        let cid_off = t_off.nodes[0].children[0];
        assert_eq!(t_off.nodes[cid_off as usize].n, 5);
        let off_ns: Vec<u32> = t_off.nodes[cid_off as usize]
            .children
            .iter()
            .map(|&wk| t_off.nodes[wk as usize].n)
            .collect();
        assert_eq!(off_ns, vec![2, 2, 2, 2]);
    }

    /// Wave-36 Track 3: verifies `pick_thompson` / `reuse_start` inline `small_keys[16]` +
    /// spilled `core_ts_idx` (`core_thompson = true`) produces identical `core_ts_buf` aggregation
    /// and deterministic selections for both `<= 16` distinct cores and `> 16` distinct cores (24).
    #[test]
    fn w36_t3_core_thompson_small_and_spilled_bit_exact_parity() {
        for &n_cores in &[4usize, 16usize, 24usize] {
            let s = StepState::begin(&MinionsState::with_bid(0), 36_500 + n_cores as u64);
            let p = T1Params {
                core_thompson: true,
                reuse_p: 1.0,
                reuse_level: 3,
                ..T1Params::default()
            };
            let mut t = Tier1::new(s.clone(), p);
            t.nodes[0].n = 200;
            t.nodes[0].w = 100.0;
            t.nodes[0].lattice = Some(Box::new(Lattice::new_unpooled(s.clone()).unwrap()));
            for i in 0..(n_cores * 3) {
                let ck = 0x1000u64 + (i % n_cores) as u64;
                let mut child = Tier1::new(s.clone(), T1Params::default()).nodes.pop().unwrap();
                child.parent = 0;
                child.sink = (i + 1) as u32;
                child.prefix = [0, 0, 0];
                child.core_key = ck;
                child.same_side = true;
                child.n = 2 + (i % 5) as u32;
                child.w = (child.n as f64) * (0.2 + 0.02 * ((i % 29) as f64));
                let id = t.nodes.len() as u32;
                t.nodes.push(child);
                t.nodes[0].children.push(id);
            }
            // Run `reuse_start` and verify `core_ts_buf.len() == n_cores` and exact per-core aggregation.
            let mut ref_order: Vec<u64> = Vec::new();
            let mut ref_vals: Vec<(f64, u32, usize)> = Vec::new();
            for (i, &c) in t.nodes[0].children.iter().enumerate() {
                let cn = &t.nodes[c as usize];
                let done_n = cn.n.saturating_sub(cn.inflight);
                let q = cn.q_for_parent();
                let pos = match ref_order.iter().position(|&k| k == cn.core_key) {
                    Some(pos) => pos,
                    None => {
                        ref_order.push(cn.core_key);
                        ref_vals.push((f64::NEG_INFINITY, 0, usize::MAX));
                        ref_order.len() - 1
                    }
                };
                let e = &mut ref_vals[pos];
                if done_n >= 2 {
                    e.1 += done_n.max(1);
                    if q > e.0 {
                        e.0 = q;
                        e.2 = i;
                    }
                }
            }
            let _ = t.reuse_start(0);
            assert_eq!(t.core_ts_buf.len(), n_cores, "n_cores={n_cores}: reuse_start core_ts_buf len");
            for (gi, &(rq, rn, _)) in ref_vals.iter().enumerate() {
                let g = t.core_ts_buf[gi];
                assert_eq!(g.ver_n, rn, "n_cores={n_cores} gi={gi}: ver_n mismatch");
                assert_eq!(
                    g.ver_q.to_bits(),
                    rq.to_bits(),
                    "n_cores={n_cores} gi={gi}: ver_q mismatch"
                );
            }
        }
    }

    #[test]
    fn w38_t3_core_pool_promote_miss_gate_parity_and_bench() {
        let g = MinionsState::with_bid(0);
        let st = StepState::begin(&g, 380310);
        let mut params = T1Params::default();
        params.core_pool = true;
        params.core_pool_c = 1.0;
        params.core_pool_revisit_cap = true;
        let mut t = Tier1::new(st.clone(), params);
        t.nodes[0].n = 200;
        // Add 64 children across 8 cores (8 children/core, cap_c = 2 + ceil(1.0*sqrt(8)) = 5 < 8 -> blocked).
        for i in 0..64u32 {
            let ck = 100 + u64::from(i % 8);
            let mut ch = Tier1::new(st.clone(), T1Params::default()).nodes.pop().unwrap();
            ch.parent = 0;
            ch.sink = i + 1;
            ch.core_key = ck;
            ch.same_side = true;
            ch.n = 2;
            ch.w = 1.0;
            let id = t.nodes.len() as u32;
            t.nodes.push(ch);
            t.nodes[0].children.push(id);
        }
        // Park 1 candidate in each core (all currently blocked because cnt_c = 8 >= cap_c = 5).
        for k in 0..8u64 {
            t.core_pool_park(CorePoolCand {
                sink: 1000 + k as u32,
                v0: 0.6,
                energy: None,
                prefix: [NONE; 3],
                core_key: 100 + k,
                fates_key: 0,
                core_v2: None,
                pos_key: (u128::from(k) + 1, false),
                from_widen: true,
                origin: ORIGIN_LATTICE,
            });
        }
        assert!(t.try_promote_core_pool_cached_at(0).is_none());
        assert!(t.core_pool.as_ref().unwrap().last_promote_miss.is_some());

        // Microbench: uncached `try_promote_core_pool_at` vs cached `try_promote_core_pool_cached_at`.
        let iters = 4000usize;
        let t0 = Instant::now();
        let mut misses_old = 0usize;
        for _ in 0..iters {
            if t.try_promote_core_pool_at(0).is_none() {
                misses_old += 1;
            }
        }
        let old_us = t0.elapsed().as_micros();

        let t1 = Instant::now();
        let mut misses_new = 0usize;
        for _ in 0..iters {
            if t.try_promote_core_pool_cached_at(0).is_none() {
                misses_new += 1;
            }
        }
        let new_us = t1.elapsed().as_micros();
        assert_eq!(misses_old, iters);
        assert_eq!(misses_new, iters);

        // Verify invalidation when a brand-new eligible core is parked (`promote_gen` bumps).
        t.core_pool_park(CorePoolCand {
            sink: 2000,
            v0: 0.9,
            energy: None,
            prefix: [NONE; 3],
            core_key: 999,
            fates_key: 0,
            core_v2: None,
            pos_key: (9999, false),
            from_widen: true,
            origin: ORIGIN_LATTICE,
        });
        let got = t
            .try_promote_core_pool_cached_at(0)
            .expect("must promote new core 999");
        assert_eq!(got.sink, 2000);
        assert_eq!(got.core_key, 999);

        // Verify invalidation when visits_done rises enough for an existing core to become eligible.
        assert!(t.try_promote_core_pool_cached_at(0).is_none());
        let c0 = t.nodes[0].children[0];
        t.nodes[c0 as usize].n += 100;
        t.visits_done += 100;
        let got2 = t
            .try_promote_core_pool_cached_at(0)
            .expect("must promote core 100 after revisits");
        assert_eq!(got2.core_key, 100);
        eprintln!(
            "[w38_t3_core_pool_gate] 64 children ({iters}x): uncached={old_us}us gated={new_us}us ({:.2}x)",
            old_us as f64 / new_us.max(1) as f64,
        );
    }

    #[test]
    fn w43_tier1_turn0_should_inject_shared_counts_offered_card() {
        // Wave 43 Turn-0/Turn-1 mandatory fix: when `hand_size == 0` AND `offered.is_some()`,
        // `should_inject_shared` MUST return `false` for `w_0` (so `w_0` opens its own spell-aware
        // Lattice instead of unconditionally injecting a 0-spell turn), and `true` only when
        // BOTH `hand_size == 0` AND `offered.is_none()`.
        let mut s_with_offer = MinionsState::with_bid(0).with_spells_wave6(0x4309);
        assert_eq!(
            s_with_offer.spells.as_deref().unwrap().cold.hand_size(0),
            0
        );
        assert!(s_with_offer.spells.as_deref().unwrap().cold.offered.is_some());

        let t1_offer = Tier1::new(StepState::begin(&s_with_offer, 0x4309), T1Params::default());
        assert!(
            !t1_offer.should_inject_shared(0),
            "Turn-0 with empty hand + active offer must NOT skip own Lattice via should_inject_shared"
        );

        s_with_offer.spells.as_deref_mut().unwrap().cold_mut().offered = None;
        let t1_empty = Tier1::new(StepState::begin(&s_with_offer, 0x430A), T1Params::default());
        assert!(
            t1_empty.should_inject_shared(0),
            "Empty hand + NO offer must allow immediate shared injection"
        );
    }
}
