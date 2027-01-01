//! Simplified-Minions engine binary. Subcommand semantics follow
//! arimaa-engine: `serve` is the interactive gRPC-Web endpoint the web UI
//! talks to, and works without a model server running (the model channel is
//! lazy) — only the NN seat needs one.

mod soak;

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::collections::HashMap;
use std::env::{self, set_var as env_set_var, var as env_var, var_os as env_var_os};
use std::io::{stderr, stdin, stdout, BufRead, BufReader, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;
use std::thread::{available_parallelism, spawn as thread_spawn};
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Result};
use clap::{ArgAction, Args, Parser, Subcommand};
use minions_engine::bfs::{Evaluator, MaterialEval, Params as BfsParams};
use minions_engine::bitboard::bit;
use minions_engine::cdf::CdfHead;
use minions_engine::cgt::EvMode;
use minions_engine::cheap::CheapCfg;
use minions_engine::game::{
    encode_cell, Minions, MinionsMove, MinionsState, ATTACKED, BID_MAX, BID_MIN, EXHAUSTED,
    MAX_TURNS, MOVED, PHASE_ATTACK, PHASE_SPAWN,
};
use minions_engine::latgen::{
    build_var_pool, generate_with_gen_eval, parse_mp_probs, parse_necro_mix, parse_roster_mix,
    GenConfig, NecroMixRegime, VarPoolConfig, DEFAULT_NECRO_MIX, DEFAULT_ROSTER_MIX,
    HANDICAP_MEAN, HANDICAP_STD, S_ERA_T2_CACHE_MB,
};
use minions_engine::lattice::{
    HybridEval, LatticeEval, RootedParams, StepsBridge, WalkParams,
};
use minions_engine::lattice_ort::{runner_report, OrtLatticeEval};
use minions_engine::lattice_ui::{
    configure_with_gen_eval, serve_http as serve_lattice_http, set_generaling_ui_config,
    set_spells_det_k, set_spells_wave, GeneralingUiConfig, NetMeta,
};
use minions_engine::map::{idx, N as MAP_N, NO_CELL, NUM_CELLS};
use minions_engine::multiboard::B_MAX;
use minions_engine::nnue8::{Net8, TrunkHead};
use minions_engine::spells::{
    try_spell_mask_for_wave, SpellId, SpellState, MAX_SPELLS_WAVE, NUM_SPELLS,
    WILD_CARD_MODE_DAMAGE, WILD_CARD_MODE_UNSUMMON,
};
use minions_engine::steps::LAZY_WITNESS;
use minions_engine::stepsp::{
    apply_t1x, money_probe, parse_eval_necros, parse_eval_rosters, parse_t1x_pairs,
    play_generaling_match, play_match_with_rosters_necros_screened, set_match_adv_necro_sel,
    set_match_spells_det_k, set_match_spells_wave, EvalScreenConfig, GeneralingMatchConfig,
    GeneralingPlayer, LatticePlay, Player,
};
use minions_engine::t2nnue::{NnueSplit, T2Nnue};
use minions_engine::t2route::{RoutedEval, T2Route};
use minions_engine::tier1::{DummyBoardEval, DummyGenEval, GeneralingEval, T1Params};
use minions_engine::units::{
    Attack, NecroSpec, TerrainKind, Unit, UnitDef, UnitTable, ADV_NECRO_FULL_NAMES, BUYABLE,
    MAX_ROSTER_SLOTS, NECRO_BASIC, NUM_BUYABLE,
};
use playground_core::Game;
use playground_model_client::RemoteModelClient;
use serde_json::{from_str as json_from_str, Value as JsonValue};

extern "C" {
    fn _exit(code: i32) -> !;
}

/// Flush stdout/stderr and exit immediately without running TensorRT/CUDA
/// destructors (which can hang or abort after all work is written).
fn exit_now(code: i32) -> ! {
    let _ = stdout().flush();
    let _ = stderr().flush();
    // SAFETY: plain process exit; no Rust teardown is needed after flushing streams.
    unsafe { _exit(code) }
}

#[derive(Parser)]
#[command(name = "minions-engine", version)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

fn parse_handicap_range(s: &str) -> Result<(i16, i16), String> {
    let (a, b) = s
        .split_once(',')
        .ok_or_else(|| format!("expected min,max handicap range, got '{s}'"))?;
    let lo: i16 = a
        .trim()
        .parse()
        .map_err(|_| format!("invalid handicap range min '{a}'"))?;
    let hi: i16 = b
        .trim()
        .parse()
        .map_err(|_| format!("invalid handicap range max '{b}'"))?;
    if lo > hi {
        return Err(format!("handicap range min ({lo}) > max ({hi})"));
    }
    if lo < BID_MIN || hi > BID_MAX {
        return Err(format!(
            "handicap range {lo},{hi} out of bounds [{BID_MIN}, {BID_MAX}]"
        ));
    }
    Ok((lo, hi))
}

#[derive(Args)]
struct LatticeGenPhase5Args {
    /// Early-turn root temperature applied for `turn < --temp1-early-turns` (`0.0` = off).
    #[arg(long, default_value_t = 0.0)]
    temp1_early: f64,
    /// Exclusive upper turn bound for `--temp1-early` (`0` = off).
    #[arg(long, default_value_t = 0)]
    temp1_early_turns: u32,
    /// Turn at which root selection switches to greedy (`temp1 = 0.0` for `turn >= n`; `0` = off).
    #[arg(long, default_value_t = 0)]
    temp1_greedy_turn: u32,
    /// Exclusive upper turn bound for applying `--dir1-frac` (`0` = legacy all turns).
    #[arg(long, default_value_t = 0)]
    dir1_early_turns: u32,
    /// Minimum completed child visits (`done_n >= n`) in `is_decided_turn` spread check, requiring at least 2 verified children (`s*`-era default `2`, `0` = legacy all children).
    #[arg(long)]
    decided_min_child_visits: Option<u32>,
    /// Uniform inclusive handicap range `min,max` (dollars to blue, e.g. `2,3`),
    /// overriding `--handicap`/`--random-handicap` and suppressing turn-0 `--open-money-jitter`.
    #[arg(long, allow_hyphen_values = true, value_parser = parse_handicap_range)]
    handicap_range: Option<(i16, i16)>,
    /// Fraction of new games (`0.0..=1.0`, `s*`-era default `1.0`, `0.0` = off) that apply
    /// even-bid openings (`EVEN_BID_TARGET`).
    #[arg(long)]
    open_even_bid_frac: Option<f64>,
    /// Number of opening turns played before applying even-bid (default `2`).
    #[arg(long, default_value_t = 2)]
    open_even_bid_turns: u32,
    /// Conditional fraction of even-bid games (`0.0..=1.0`, `s*`-era default `0.20`) started at Turn 0
    /// (`h = 0`, `open_turns = 0`, screen `baseline = 3`) with zero cash inflation.
    #[arg(long)]
    open_even_bid_zero_frac: Option<f64>,
    /// Fraction of even-bid openings (`0.0..=1.0`, `s*`-era default `0.25`, `0.0` = off) receiving `+-1` dollar
    /// cash jitter on top of the even bid for money-slope calibration.
    #[arg(long)]
    open_even_bid_jitter_frac: Option<f64>,
    /// Minimum signed Turn-0 handicap bid `h` for `--generaling` even-bid openings (default `-8`).
    #[arg(long, allow_hyphen_values = true)]
    open_even_bid_min: Option<i16>,
    /// Pre-screen max `|bid - baseline|` for even-bid openings (`0` = off; default `6` legacy,
    /// `16` for `--generaling`).
    #[arg(long, alias = "even-bid-screen-max", allow_hyphen_values = true)]
    open_even_bid_max: Option<i16>,
    /// Pre-screen max `|v_x - target|` for even-bid openings (`0.0` = off; default `0.08`).
    #[arg(long, alias = "even-bid-screen-tol", default_value_t = 0.08)]
    open_even_bid_tol: f32,
    /// Maximum pre-screen retries for even-bid openings before picking the closest candidate (default `8`).
    #[arg(long, alias = "even-bid-screen-tries", default_value_t = 8)]
    open_even_bid_tries: u32,
    /// Per-search wall-time cap in seconds during the rooted T2 phase (`0.0` = off; default `20.0`).
    #[arg(long, default_value_t = 20.0)]
    rooted_search_max_secs: f64,
    /// Balance rooted T2 target selection across Fates/Moves/Spawns (~33% each,
    /// redistributing any stage deficit cleanly across remaining stages; `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    rooted_stage_balance: Option<bool>,
}

#[derive(Args)]
struct LatticeGenExploreArgs {
    /// Boltzmann-Q root selection initial temperature (`0.0` = off / legacy visit-temp).
    #[arg(long, default_value_t = 0.0)]
    root_q_temp: f64,
    /// Asymptotic floor temperature for Boltzmann-Q root selection (`0.0` = decays to 0).
    #[arg(long, default_value_t = 0.0)]
    root_q_temp_min: f64,
    /// Exponential decay timescale in turns for Boltzmann-Q root selection (default `8.0`).
    #[arg(long, default_value_t = 8.0)]
    root_q_decay: f64,
    /// Per-turn full-support exploratory tail draw probability (`0.0` = off).
    #[arg(long, default_value_t = 0.0)]
    traj_eps: f64,
    /// Boltzmann-Q temperature for `--traj-eps` exploratory tail draws (`0.0` = uniform).
    #[arg(long, default_value_t = 0.0)]
    traj_eps_temp: f64,
    /// Off-policy outcome masking Q-drop threshold (`< 0.0` = off; when `>= 0.0`, flushes prior
    /// `lv_t1_pending` turns as unlabeled on exploratory tail draws or `q_best - q_picked > threshold`).
    #[arg(long, default_value_t = -1.0, allow_hyphen_values = true)]
    mask_explore_dq: f32,
    /// Probability in `[0.0, 1.0]` of queueing rooted T2 supervision on decided-stopped turns
    /// (`s*`-era default `0.10`; `< 0.0` = legacy `--decided-skip-rooted` bool).
    #[arg(long, allow_hyphen_values = true)]
    decided_rooted_prob: Option<f32>,
    /// Rotate depth-0 round-robin live kids by a deterministic hash offset when `--rooted-cap-moves`/
    /// `--rooted-cap-spawns` truncates `live` (`RootedParams::cap_rotate`, `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    rooted_cap_rotate: Option<bool>,
    /// Dedicated per-variable uniform prior floor for `advance_rooted` downstream PUCT
    /// (`s*`-era default `0.02`; `< 0.0` = inherit `--t2-prior-floor`).
    #[arg(long, allow_hyphen_values = true)]
    rooted_prior_floor: Option<f32>,
    /// Smooth exponential decay timescale in turns for root visit temperature
    /// (`0.0` = legacy piecewise schedule; when `> 0.0`,
    /// `tau(t) = temp1 + (max(temp1_early, temp1) - temp1) * exp(-t / temp1_decay)`).
    #[arg(long, default_value_t = 0.0)]
    temp1_decay: f64,
}

fn parse_ev_mode(s: &str) -> Result<EvMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "comonotone" => Ok(EvMode::ChainComonotone),
        "boltzmann" => Ok(EvMode::FeasBoltzmann),
        _ => bail!("invalid --ev-mode '{s}': expected 'comonotone' or 'boltzmann'"),
    }
}

/// Shared Generaling (Techline) + Multi-Board CLI flags flattened into `lattice-gen`,
/// `lattice-match` (`steps-match`), and `lattice-ui` (`serve`).
#[derive(Args, Clone, Debug)]
struct GeneralingCliArgs {
    /// Enable factored two-stage Generaling (techline) + Multi-Board search (`--generaling`).
    #[arg(long, default_value_t = false)]
    generaling: bool,
    /// Number of simultaneous boards (`1..=5`, default `1`).
    #[arg(long, default_value_t = 1)]
    num_boards: u8,
    /// Optional explicit path override for Engine 1 `gen_core.onnx`.
    #[arg(long)]
    gen_net: Option<PathBuf>,
    /// Optional explicit path override for Engine 2 `board_ebm.onnx`.
    #[arg(long)]
    ebm_net: Option<PathBuf>,
    /// Ply 3+ density-free EV mode: `comonotone` (Opus v2) or `boltzmann` (Carbon).
    #[arg(long, default_value = "comonotone")]
    ev_mode: String,
    /// Enable split-global board trunk mode (`--split-global` / `--t1-split-global`).
    #[arg(long, visible_alias = "t1-split-global", default_value_t = false)]
    split_global: bool,
    /// Use the concrete Greedy-Techline Baseline during Stage 1 (`--greedy-techline`).
    #[arg(long, default_value_t = false)]
    greedy_techline: bool,
    /// Enable Phase 1.1 Ply 3+ continuous curried EBM (`--ply3-ebm`).
    #[arg(long, default_value_t = false)]
    ply3_ebm: bool,
}

#[derive(Subcommand)]
enum Cmd {
    #[command(visible_alias = "lattice-ui")]
    Serve {
        #[arg(long, default_value = "127.0.0.1:7105")]
        addr: SocketAddr,
        #[arg(long, default_value = "http://127.0.0.1:7205")]
        model_uri: String,
        /// Weights for the interactive net seat. Without this the UI's "net"
        /// player reports that none is configured rather than quietly playing
        /// the greedy heuristic instead.
        #[arg(long)]
        net_dir: Option<String>,
        #[arg(long, default_value_t = String::from("ort"))]
        backend: String,
        #[arg(long, default_value_t = String::from("trt"))]
        ep: String,
        #[arg(long, default_value_t = true)]
        fp16: bool,
        #[arg(long, default_value_t = false)]
        cuda: bool,
        /// Self-play's recorded search (`search.json` in the live dir, written
        /// by `selfplay-loop`). The net seat and the analyser run exactly this
        /// search, so the UI shows what self-play does. Required with
        /// `--net-dir`.
        #[arg(long)]
        search_config: Option<String>,
        /// Play the "net" seat with the best-first step search instead
        /// (docs/minions-steps.md): a step net (`.onnx`, `.bin` MLP, or
        /// `old:<dir>`). Each turn searches for the UI's time budget, else
        /// `--steps-secs`.
        #[arg(long)]
        steps_net: Option<String>,
        #[arg(long, default_value_t = 5.0)]
        steps_secs: f64,
        #[arg(long, default_value_t = 32)]
        steps_heads: usize,
        /// Play the "net" seat with the lattice player instead: a lattice
        /// net dir or player spec as steps-match takes it, at --lattice-n1
        /// tier-1 visits a turn (the UI's max_visits overrides it). A bare
        /// dir searches as the cycle's gates do: `pw=16/0.5:vprior=100:<dir>`
        /// (tier-1 widening ceil(16 N^0.5), value prior tau 100), 800 visits,
        /// 16 in flight. The panel can change all of it.
        #[arg(long)]
        lattice_net: Option<String>,
        #[arg(long, default_value_t = 800)]
        lattice_n1: u32,
        /// Tier-1 visits in flight per search of the lattice seat. Before
        /// the widening fix (visits wait for a pending widening; the root
        /// counts its visits in flight) 64 put 79 of 400 visits on turns
        /// with Q < 0.3 (serial: 6); with it, 16 put 8 and 64 put 19.
        #[arg(long, default_value_t = 16)]
        lattice_inflight: usize,
        /// Where the lattice panel's JSON is served (web: /latapi).
        #[arg(long, default_value = "127.0.0.1:7107")]
        lattice_http: String,
        /// Default Spell Era wave (`0` = off, `1..=6` = Waves 1..6; `6` = Full 46 spells) for `/config` and `/new`.
        #[arg(long, default_value_t = 0)]
        spells_wave: u8,
        /// Default PIMC root determinizations averaged per turn on spell-enabled positions (default `4`).
        #[arg(long, default_value_t = 4)]
        spells_det_k: usize,
        /// Optional Ply-1 PW chance widening coefficient (`c_ch1 > 0` activates unbounded PW chance nodes).
        #[arg(long)]
        c_ch1: Option<f32>,
        /// Optional Ply-1 PW chance widening exponent (`alpha_ch1`).
        #[arg(long)]
        alpha_ch1: Option<f32>,
        /// Optional Ply >= 2 PW chance widening coefficient (`c_ch > 0`).
        #[arg(long)]
        c_ch: Option<f32>,
        /// Optional Ply >= 2 PW chance widening exponent (`alpha_ch`).
        #[arg(long)]
        alpha_ch: Option<f32>,
        /// Enable flag-gated cross-turn public-state merging at Hero's turn starts (`chm=1`).
        #[arg(long, default_value_t = false)]
        chance_merge: bool,
        /// Optional Ply-1 PW chance Visit-1 multi-draw probe count (`chik`, default `1` = off).
        #[arg(long)]
        pw_init_k: Option<u16>,
        /// Optional Ply >= 2 PW chance Visit-1 multi-draw probe count (`chik2`, default `1` = off).
        #[arg(long)]
        pw_init_k_deep: Option<u16>,
        /// Enable zero-SAT `Stage::CardSettlement` sibling mutant (`smut=1`, default `false`).
        #[arg(long, default_value_t = false)]
        spell_settle_mutant: bool,
        /// Enable zero-SAT `Stage::EndDurations` target-mutant (`emut=1`, default `false`).
        #[arg(long, default_value_t = false)]
        end_dur_mutant: bool,
        /// Track B1: Bounded top-4 spell-tail `CorePool` bypass cap `B` (`stbc=B`, default `0` = legacy uncapped).
        #[arg(long, default_value_t = 0)]
        spell_tail_bypass_cap: u32,
        /// Track B2: Minimal unified any-substage ancestor mutant under `spells_enabled` (`amut=1`, default `false`).
        #[arg(long, default_value_t = false)]
        amut: bool,
        /// Opt out of `s*`-era search defaults and start lattice players from bare `T1Params::default()`.
        #[arg(long, default_value_t = false)]
        legacy_defaults: bool,
        #[command(flatten)]
        gen_cli: GeneralingCliArgs,
    },
    SelfPlay {
        #[arg(long, default_value = "127.0.0.1:7105")]
        addr: SocketAddr,
        #[arg(long, default_value = "http://127.0.0.1:7205")]
        model_uri: String,
        #[arg(long, default_value_t = 16)]
        workers: u32,
    },
    /// Continuous self-play actor: play games with the sampled search, append
    /// chunks to the learner's replay buffer, hot-reload weights between flushes.
    SelfplayLoop {
        #[arg(long, default_value = "data/models/minions/live")]
        live: String,
        /// `candle` (development, parity) or `ort` (production — on Hex the ORT
        /// TensorRT path ran ~45x faster end to end).
        #[arg(long, default_value = "candle")]
        backend: String,
        /// ORT execution provider: `trt` (tensor cores) or `cuda`.
        #[arg(long, default_value = "trt")]
        ep: String,
        /// fp16 for the TensorRT EP — this is what puts tensor cores to work.
        #[arg(long)]
        fp16: bool,
        /// Run the candle backend on the GPU. Needs `--features cuda`.
        #[arg(long)]
        cuda: bool,
        /// Games in flight. The pool is deliberately far larger than
        /// `--max-batch` so there is always a full batch of games wanting an
        /// expansion, and a finished game is replaced at once rather than
        /// letting the batch narrow. This is the batch multiplier —
        /// every forward is `concurrency` (or `concurrency x candidates`) wide
        /// instead of 1, and at batch 1 the GPU is ~99% idle on launch latency.
        ///
        /// Diminishing past the point where the heads saturate (measured: the
        /// diffusion head tops out near batch 512, so `concurrency x candidates`
        /// beyond that buys little). Note the whole batch advances together, so
        /// `--chunk-secs` must exceed the time for one batch of games to finish
        /// or nothing is ever flushed.
        #[arg(long, default_value_t = 128)]
        concurrency: usize,
        /// Positions per batched forward — the batch multiplier. At batch 1 the
        /// GPU is ~99% idle on launch latency (measured: 817 vs 115,000
        /// positions/s for the trunk). Batches are padded to this exact width so
        /// TensorRT builds one engine per graph rather than one per shape.
        ///
        /// A single GPU consumer on purpose: concurrent CUDA launches from many
        /// threads serialize badly (the Connect 4 engine measured that collapse
        /// at ~1 game/s), so throughput comes from a wider batch, not threads.
        #[arg(long, default_value_t = 32)]
        max_batch: usize,
        #[arg(long, default_value_t = 200)]
        sims: u32,
        #[arg(long, default_value_t = 50)]
        fast_sims: u32,
        #[arg(long, default_value_t = 0.25)]
        full_search_prob: f64,
        /// Candidate turns proposed per node expansion.
        #[arg(long, default_value_t = 12)]
        candidates: usize,
        /// Candidate turns for *fast* (playout-cap) searches. These are never
        /// recorded, and at `--fast-sims` visits a large candidate set is spread
        /// too thin to form a tree, so this is cheaper *and* better shaped.
        #[arg(long, default_value_t = 6)]
        candidates_fast: usize,
        /// Sampler draws per node: the node is asked for exactly this many
        /// proposals, and a shortfall of distinct ones against `--candidates`
        /// is filled with random playouts. Default: `--candidates`.
        #[arg(long)]
        draws: Option<usize>,
        /// Draws per node for fast searches. Default: `--candidates-fast`.
        #[arg(long)]
        draws_fast: Option<usize>,
        /// Diffusion rounds. 1 = mean-field; set to a large number for the
        /// exact-density diagnostic mode.
        #[arg(long, default_value_t = 4)]
        t_steps: usize,
        /// Diffusion rounds for *fast* (playout-cap) searches, which advance the
        /// game but yield no training data. Diffusion is the largest single term
        /// in expansion cost and scales linearly in this.
        #[arg(long, default_value_t = 2)]
        t_steps_fast: usize,
        /// Share of candidates drawn by forced exploration — a random legal turn
        /// played out, independent of the net.
        #[arg(long, default_value_t = 0.0)]
        random_fraction: f32,
        /// Random legal turns played before the search takes over, per game.
        /// None become training examples; the point is to keep the training
        /// distribution moving when self-play comes from one frozen net.
        #[arg(long, default_value_t = 15)]
        random_opening_max: u32,
        /// Shape of the opening length: `P(n) ∝ decay^-n` on `0..=max`.
        /// 15 / 1.1335 has mean 5, a quarter of the 20-turn cap. 1.0 is uniform.
        #[arg(long, default_value_t = 1.1335)]
        random_opening_decay: f32,
        /// Pool workers. Each owns a disjoint slice of the pool, so one worker's
        /// CPU phases (commit, realize, playout) overlap another's GPU phases.
        /// 1 restores the single-threaded actor.
        #[arg(long, default_value_t = 4)]
        workers: usize,
        /// Visits guaranteed to each forced-exploration candidate at the root,
        /// regardless of its prior. Subtracted again before the policy target is
        /// formed, so they cost search budget but never enter training. 0 falls
        /// back to KataGo's prior-scaled floor alone, which cannot buy a first
        /// visit for a candidate the energy head scores near zero.
        #[arg(long, default_value_t = 2.0)]
        min_explore_visits: f32,
        /// Flat visits guaranteed to each forced-exploration candidate. These
        /// are excluded from PUCT and from the policy target; they buy a value
        /// estimate only.
        #[arg(long, default_value_t = 0)]
        forced_visits: u32,
        /// Non-explore candidates drawn at random to also get a quota, on top
        /// of every explore candidate.
        #[arg(long, default_value_t = 0)]
        forced_extra: u32,
        /// KataGo forced-playout constant, applied at the root: a low-prior
        /// candidate cannot be starved before it is tried. 0 disables root
        /// forced playouts, leaving the root sweep's one seeded visit per
        /// candidate as the only guarantee of a first look.
        #[arg(long, default_value_t = 2.0)]
        k_forced: f32,
        /// KR-PUCT kernel bandwidth over the turn metric (`turn::distance`).
        /// Candidates within roughly this distance share visit counts and
        /// values instead of being scored as unrelated actions.
        ///
        /// **0 (the default) is the flat PUCT search, bit-for-bit** — the
        /// kernel is an alternative mode, not a replacement, and both run
        /// against the same net.
        #[arg(long, default_value_t = 0.0)]
        kernel_sigma: f32,
        /// Which visits back up into a candidate's value: `all` (default),
        /// `true-only`, or `node-gate`.
        ///
        /// Forced visits and refinement hand-overs are bought, not chosen.
        /// `all` folds them into the value as the search has always done;
        /// `true-only` counts none of them; `node-gate` ignores a candidate
        /// whose visits are *all* bought but keeps the whole count once one is
        /// earned. `min-two` ignores provenance and gates on thinness instead:
        /// a candidate with a single visit says nothing to its parent, and from
        /// the second on it contributes its whole count.
        /// **`all` reproduces the previous search bit-for-bit.**
        #[arg(long, default_value = "all")]
        value_visits: playground_core::sampled_mcts::ValueVisits,
        /// How a node's value is formed: `avg` (default) averages every value
        /// backed up through it; `minimax` makes it the best child instead, so
        /// one refutation is not diluted by the siblings sampled beside it.
        /// **`avg` reproduces the previous search bit-for-bit.**
        #[arg(long, default_value = "avg")]
        value_backup: playground_core::sampled_mcts::ValueBackup,
        /// What an interior node's widening budget `ceil(pw_beta * n^pw_alpha)`
        /// counts: `children` (default) the candidates it holds, or `attempts`
        /// the widen requests it has made.
        ///
        /// `children` budgets results -- a widen that brings back a duplicate
        /// costs nothing and the node simply asks again, and candidates arriving
        /// from draws, fills or explore injection count against the budget and
        /// hold growth back. `attempts` budgets requests: each widen spends one
        /// whatever it returns, so the rate follows how often the node was asked
        /// to grow rather than what came of it.
        /// `attempts` is the default since it beat `children` 285-114 over 400
        /// games on gen405; `children` is the pre-2026-09-19 search.
        #[arg(long, default_value = "attempts")]
        widen_by: playground_core::sampled_mcts::WidenBy,
        /// Candidates generated per model call. 0 (default) produces a node's
        /// whole set in one call.
        ///
        /// With a chunk, a wave becomes `max_batch` requests of this size
        /// instead of `max_batch` requests of `--candidates` — identical tensor
        /// shape and head rows, spread over more *nodes*. 69% of nodes are
        /// visited once and never look at a full candidate set; a node that
        /// earns visits asks for its next chunk, and that request batches
        /// alongside expansions because it is the same shape.
        #[arg(long, default_value_t = 1)]
        pw_chunk: usize,
        /// Sampler draws in a row that may add nothing at an interior node
        /// before its widen fills with a random playout instead. 0 = keep
        /// drawing until the node's draw budget is spent.
        #[arg(long, default_value_t = 3)]
        draw_retries: u32,
        /// Refine every this many visits to a node (full and fast searches):
        /// redraw part of the picked turn instead of descending. 0 = off.
        #[arg(long, default_value_t = 0.0)]
        resample_every: f32,
        /// Deepest node that refines, root = 0. Default: every depth.
        #[arg(long)]
        resample_depth: Option<u32>,
        /// Diffusion rounds a refinement redraws with.
        #[arg(long, default_value_t = 2)]
        resample_t: usize,
        /// Most of a turn a refinement masks again (share uniform in [0, this]).
        #[arg(long, default_value_t = 0.5)]
        resample_frac: f32,
        /// Write `search.json` for these settings into `--live` and exit
        /// without playing. Every run writes it on start anyway; this records
        /// the search without starting self-play, for eval and the UI.
        #[arg(long)]
        write_search_config: bool,
        /// Score candidates with the energy head (off = uniform priors).
        #[arg(long)]
        no_energy: bool,
        #[arg(long, default_value_t = 60)]
        chunk_secs: u64,
        #[arg(long, default_value_t = 200_000)]
        max_examples: usize,
        #[arg(long, default_value_t = 200)]
        max_chunks: usize,
        /// Move pruned chunks here instead of deleting them.
        #[arg(long)]
        archive_dir: Option<String>,
        /// Cap on the archive's size; the oldest chunks are deleted past it.
        #[arg(long, default_value_t = 50.0)]
        archive_max_gb: f64,
        /// Exit once this many examples have been produced (0 = run forever).
        #[arg(long, default_value_t = 0)]
        target_examples: usize,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
    /// Play a candidate net against a champion (or the greedy heuristic) and
    /// print `A_score`, which the eval loop parses to decide promotion.
    EvalMatch {
        #[arg(long)]
        a: String,
        /// Champion checkpoint; omit to play the greedy heuristic instead.
        #[arg(long)]
        b: Option<String>,
        #[arg(long, default_value_t = 20)]
        games: u32,
        /// Eval's search settings are its own (see `eval::match_search`); the
        /// search that runs them is self-play's.
        #[arg(long, default_value_t = 100)]
        sims: u32,
        #[arg(long, default_value_t = 16)]
        candidates: usize,
        #[arg(long, default_value_t = 6)]
        t_steps: usize,
        /// Diffusion rounds for seat B; defaults to A's. Set it to play one net
        /// against itself at two sampler depths.
        #[arg(long)]
        t_steps_b: Option<usize>,
        /// Candidates (and draws) per node for seat B; defaults to A's.
        #[arg(long)]
        candidates_b: Option<usize>,
        /// Simulations per turn for seat B; defaults to A's (`--sims`).
        #[arg(long)]
        sims_b: Option<u32>,
        /// Seat A refines every this many visits to a node: the visit redraws
        /// part of the picked turn and visits the result. 0 = off.
        #[arg(long, default_value_t = 0.0)]
        resample_every: f32,
        /// As `--resample-every`, for seat B; defaults to A's.
        #[arg(long)]
        resample_every_b: Option<f32>,
        /// Progressive-widening `beta` for seat A; 0 turns widening off (every
        /// candidate a node earns is selectable at once). Default: eval's.
        #[arg(long)]
        pw_beta: Option<f32>,
        /// As `--pw-beta`, for seat B; defaults to A's.
        #[arg(long)]
        pw_beta_b: Option<f32>,
        /// What seat A's widening budget counts: `children` or `attempts`.
        /// Default: eval's.
        #[arg(long)]
        widen_by: Option<playground_core::sampled_mcts::WidenBy>,
        /// As `--widen-by`, for seat B; defaults to A's. Set only this to play
        /// the two widening schedules against each other on one checkpoint.
        #[arg(long)]
        widen_by_b: Option<playground_core::sampled_mcts::WidenBy>,
        /// Completions drawn from the last diffusion step for seat A, the best
        /// by NNUE kept and the rest offered as extra candidates. 1 = the
        /// ordinary sampler. Needs `--nnue-weights`.
        #[arg(long, default_value_t = 1)]
        last_stage_samples: usize,
        /// As `--last-stage-samples`, for seat B; defaults to A's. Set only
        /// this to play best-of-N against the ordinary sampler on one
        /// checkpoint.
        #[arg(long)]
        last_stage_samples_b: Option<usize>,
        /// Distilled value net used to order those completions. Required by
        /// `--last-stage-samples` above 1; never reaches the search's values.
        #[arg(long, default_value = "data/minions_nnue/student_512_long.bin")]
        nnue_weights: String,
        /// Seat A picks resample variables by the head's belief -- each one
        /// unmasked with probability `1 - p(value already there)` -- instead of
        /// a uniform random share. Ignores `--resample-frac`.
        #[arg(long)]
        resample_bias: bool,
        /// As `--resample-bias`, for seat B; defaults to A's. Set only this to
        /// play biased unmasking against the random one on one checkpoint.
        #[arg(long)]
        resample_bias_b: Option<bool>,
        /// Diffusion rounds a resample redraws with (both seats).
        #[arg(long, default_value_t = 2)]
        resample_t: usize,
        /// Most of a turn a resample masks again: the share is uniform in
        /// `[0, this]` (both seats).
        #[arg(long, default_value_t = 0.5)]
        resample_frac: f32,
        /// Deepest node that refines, root = 0 (both seats). Default: all.
        #[arg(long)]
        resample_depth: Option<u32>,
        /// Seat B's `--resample-t`, `--resample-frac` and `--resample-depth`;
        /// each defaults to A's.
        #[arg(long)]
        resample_t_b: Option<usize>,
        #[arg(long)]
        resample_frac_b: Option<f32>,
        #[arg(long)]
        resample_depth_b: Option<u32>,
        /// Both seats: no forced visits, no explore quotas and no random
        /// fills -- every candidate is a sampler draw, chosen by plain PUCT.
        #[arg(long)]
        no_explore: bool,
        #[arg(long, default_value = "candle")]
        backend: String,
        #[arg(long, default_value = "trt")]
        ep: String,
        #[arg(long)]
        fp16: bool,
        #[arg(long)]
        cuda: bool,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// KR-PUCT kernel bandwidth for seat A. 0 = today's flat PUCT search.
        #[arg(long, default_value_t = 0.0)]
        kernel_sigma: f32,
        /// Kernel bandwidth for seat B; defaults to A's, so both seats search
        /// the same way unless you ask for the flat-vs-KR comparison.
        #[arg(long)]
        kernel_sigma_b: Option<f32>,
        /// Value-visit mode for seat A: `all` (default), `true-only`,
        /// `node-gate` or `min-two`. See the selfplay flag of the same name.
        #[arg(long, default_value = "all")]
        value_visits: playground_core::sampled_mcts::ValueVisits,
        /// Value-backup mode for seat A: `avg` (default) or `minimax`.
        #[arg(long, default_value = "avg")]
        value_backup: playground_core::sampled_mcts::ValueBackup,
        /// Value-backup mode for seat B; defaults to A's. Set only this to play
        /// averaging against minimax on a single checkpoint.
        #[arg(long)]
        value_backup_b: Option<playground_core::sampled_mcts::ValueBackup>,
        /// Value-visit mode for seat B; defaults to A's. Set only this to play
        /// one mode against another on a single checkpoint, which is the whole
        /// point of the knob.
        #[arg(long)]
        value_visits_b: Option<playground_core::sampled_mcts::ValueVisits>,
        /// Write a turn-by-turn transcript of the first N games here. These are
        /// the very games the promotion gate scored, so the sample and the
        /// number always agree.
        #[arg(long)]
        render_file: Option<String>,
        #[arg(long, default_value_t = 5)]
        render_games: u32,
        /// Record *every* game to this path as JSON: per game the settled bid,
        /// which seat had yellow, the outcome, and the position after each
        /// turn as a hex-encoded `GameState.payload`. Unlike `--render-file`,
        /// which writes a human transcript of the first few games, this is the
        /// machine-readable record the web viewer replays.
        #[arg(long)]
        record_file: Option<String>,
        /// Also record each turn's search: the root's top candidates with the
        /// visits, priors, energies and values the search actually selected
        /// on, so a recorded game can be read the way the analysis view reads
        /// a live one. Roughly 2 MB per 80 games on top of the positions.
        #[arg(long)]
        record_search: bool,
    },
    /// Time the three graphs on a backend, at the batch sizes the sampler
    /// actually uses. Far quicker than a self-play chunk, and it isolates
    /// inference cost from tree work.
    Bench {
        #[arg(long, default_value = "data/models/minions/live")]
        live: String,
        #[arg(long, default_value = "candle")]
        backend: String,
        #[arg(long, default_value = "trt")]
        ep: String,
        #[arg(long)]
        fp16: bool,
        #[arg(long)]
        cuda: bool,
        /// Candidates per expansion — the batch the heads run at.
        #[arg(long, default_value_t = 32)]
        candidates: usize,
        /// Diffusion rounds per expansion.
        #[arg(long, default_value_t = 6)]
        t_steps: usize,
        #[arg(long, default_value_t = 3)]
        secs: u64,
        /// Sweep batch sizes instead of timing one configuration, to show where
        /// the GPU stops being latency-bound.
        #[arg(long)]
        sweep: bool,
        /// Time every graph at exactly this many rows instead (0 = trunk at 1,
        /// heads at `candidates`) -- the production shape is ~100-170 rows.
        #[arg(long, default_value_t = 0)]
        rows: usize,
    },
    /// Write a bundle the Python validator checks itself against: a real replay
    /// chunk plus this side's `Partial::write_planes` output for known
    /// declarations. Anywhere Rust and Python implement the same encoding twice
    /// is a place they can silently diverge.
    DumpValidation {
        #[arg(long, default_value = "data/minions_validation")]
        out: String,
        #[arg(long, default_value_t = 24)]
        cases: usize,
        #[arg(long, default_value_t = 7)]
        seed: u64,
    },
    /// Hammer the realizer with random declarations, checking that every action
    /// it emits is legal and reporting fidelity, throughput and how much the
    /// greedy attack assignment gives up against an exact one.
    Soak {
        #[arg(long, default_value_t = 8)]
        threads: usize,
        #[arg(long, default_value_t = 600)]
        secs: u64,
        /// Skip the per-action `legal_moves` check (much faster; measures raw
        /// realizer throughput rather than correctness).
        #[arg(long)]
        no_verify: bool,
        /// Skip the exact-assignment oracle, which is exponential.
        #[arg(long)]
        no_oracle: bool,
        #[arg(long, default_value_t = 20260825)]
        seed: u64,
        #[arg(long, default_value = "data/minions_soak.json")]
        out: String,
    },
    /// Play the greedy solver against itself and print the final board.
    /// Play one full game with a trained net against itself, rendering every
    /// turn — the only way to actually see what the policy has learned, as
    /// opposed to inferring it from aggregate statistics.
    NetGame {
        #[arg(long)]
        live: String,
        #[arg(long, default_value_t = 100)]
        sims: u32,
        #[arg(long, default_value_t = 32)]
        candidates: usize,
        #[arg(long, default_value_t = 6)]
        t_steps: usize,
        #[arg(long, default_value_t = String::from("candle"))]
        backend: String,
        #[arg(long, default_value_t = String::from("trt"))]
        ep: String,
        #[arg(long)]
        fp16: bool,
        #[arg(long)]
        cuda: bool,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Opponent for the second seat: `net` (the same checkpoint), `greedy`,
        /// or a path to another checkpoint — which is how you watch the current
        /// candidate play the champion, the pairing the promotion gate scores.
        #[arg(long, default_value_t = String::from("net"))]
        opponent: String,
        /// Play this many games instead of one. A single game is a sample of
        /// one and reads as a story; several show which habits are consistent.
        #[arg(long, default_value_t = 1)]
        games: u32,
    },
    /// Measure whether re-sending trunk features every diffusion step costs us.
    BenchBind {
        #[arg(long)]
        live: String,
        #[arg(long, default_value_t = String::from("trt"))]
        ep: String,
        #[arg(long, default_value_t = false)]
        fp16: bool,
        #[arg(long, default_value_t = 384)]
        rows: usize,
        #[arg(long, default_value_t = 4)]
        steps: usize,
        #[arg(long, default_value_t = 5)]
        reps: usize,
    },
    GreedyGame {
        #[arg(long, default_value_t = 1)]
        games: u32,
        /// Print the board after every completed turn.
        #[arg(long)]
        verbose: bool,
    },
    /// Generate random positions for the small value net's distillation set.
    ///
    /// Same opening law as self-play — a bid, then uniformly random *legal*
    /// turns — but the turn count is drawn from a normal truncated above rather
    /// than self-play's decaying geometric. Planes are written in the replay
    /// buffer's own encoding so the buffer can validate a net trained on this.
    GenPositions {
        #[arg(long, default_value = "data/minions_nnue/positions")]
        out: String,
        #[arg(long, default_value_t = 10_000_000)]
        count: usize,
        #[arg(long, default_value_t = 20.0)]
        mean: f64,
        #[arg(long, default_value_t = 5.0)]
        stdev: f64,
        /// Draws longer than this are rejected, not clamped.
        #[arg(long, default_value_t = 20)]
        max_turns: u32,
        #[arg(long, default_value_t = 250_000)]
        shard_size: usize,
        #[arg(long, default_value_t = 8)]
        threads: usize,
        #[arg(long, default_value_t = 20260918)]
        seed: u64,
    },
    /// Measure the small value net's evaluation rate in the language it would
    /// ship in. Both Python harnesses were overhead-bound — they reported rates
    /// flat across an 8x change in hidden width — so neither could answer
    /// whether the 100k/s design target is reachable.
    NnueBench {
        /// Active features per position. Generated positions measure 27.1 of
        /// 588 (range 14–41), so 27 is the realistic operating point.
        #[arg(long, default_value_t = 27)]
        active: usize,
        #[arg(long, default_value_t = 200_000)]
        reps: usize,
    },
    /// Greedy match between two step evaluators (each step: evaluate every
    /// option, take the best). Evaluators: `old:<dir>`, `<path>.onnx`, or an
    /// MLP's `<path>.bin` (CPU). `--b` may list several, comma-separated: one
    /// match against each, in turn.
    /// Tier-1 search speed against visits in flight: one search of --n1
    /// visits per position (net-sampled openings of 2, 8 and 14 turns at
    /// handicap 3), for each --inflight value up the list and back down.
    LatticeSpeed {
        #[arg(long)]
        net: String,
        #[arg(long, default_value_t = 800)]
        n1: u32,
        #[arg(long, default_value = "1,2,4,8,16,32,64,128,256")]
        inflight: String,
        /// Positions per opening length.
        #[arg(long, default_value_t = 2)]
        positions: u32,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// > 0: search this many seconds per position instead (--n1 is
        /// ignored) and report the visits done.
        #[arg(long, default_value_t = 0.0)]
        secs: f64,
    },
    /// How a lattice net values money (`stepsp::money_probe`): its curve of
    /// yellow's value against extra dollars after sampled openings, and the
    /// even bids, to tell when matches can use --even-bid.
    MoneyProbe {
        /// Lattice net dir (tier-1 value and the opening sampler).
        #[arg(long)]
        net: String,
        #[arg(long, default_value_t = 64)]
        positions: u32,
        #[arg(long, default_value_t = 2)]
        opening_turns: u32,
        #[arg(long, default_value_t = 3)]
        handicap: i16,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value = "trt")]
        ep: String,
        /// Probe as if this many turns were left before the cap (the turn
        /// counter moved; the position unchanged).
        #[arg(long)]
        turns_left: Option<u16>,
    },
    /// One position searched at several money swings, each printed as a tree
    /// (`stepsp::print_search_tree`): does search price the money?
    SearchTree {
        /// A lattice player spec (prefixes as in steps-match).
        #[arg(long)]
        net: String,
        /// An opening pool file; the position is entry --index.
        #[arg(long)]
        pool: String,
        #[arg(long, default_value_t = 0)]
        index: usize,
        /// Dollars to blue (negative: to yellow), comma-separated.
        #[arg(long, default_value = "0,10,-10", allow_hyphen_values = true)]
        swings: String,
        #[arg(long, default_value_t = 800)]
        n1: u32,
        #[arg(long, default_value_t = 16)]
        inflight: usize,
        #[arg(long, default_value_t = 8)]
        top: usize,
        #[arg(long, default_value_t = 3)]
        top2: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
    /// Keep the openings of a pool whose searched value (a lattice search of
    /// --n1 visits by --net, for the side to move) is within --tol of even;
    /// duplicates dropped. For gate starts: positions the champion calls even.
    FilterOpenings {
        /// A lattice player spec (prefixes as in steps-match).
        #[arg(long)]
        net: String,
        #[arg(long)]
        pool: String,
        #[arg(long)]
        out: String,
        #[arg(long, default_value_t = 400)]
        n1: u32,
        #[arg(long, default_value_t = 16)]
        inflight: usize,
        #[arg(long, default_value_t = 0.1)]
        tol: f32,
        /// Stop once this many are kept.
        #[arg(long, default_value_t = 64)]
        count: usize,
        #[arg(long, default_value_t = 8)]
        threads: usize,
    },
    /// Tier-1 search strategies on the same positions (`pickbench`): pick
    /// mode records each position's pick at visit checkpoints and saves the
    /// positions they lead to; `--reference` scores positions with a full
    /// search into a cache.
    /// The saved deep trees' root turns rebuilt and valued with their trunk
    /// images (`pickbench::dump_root_states`), for heads outside the search
    /// (the --cdf head).
    /// Saved deep trees' root turns as positions (pickbench::dump_root_positions; no net).
    DeepPositions {
        #[arg(long)]
        run: String,
        #[arg(long)]
        out: String,
    },
    DeepStates {
        /// A deep run's directory (with deep.json and trees/).
        #[arg(long)]
        run: String,
        #[arg(long)]
        out: String,
        #[arg(long, default_value_t = 12)]
        threads: usize,
        /// Value the turns with this lattice net instead of the run's own
        /// (the turns are rebuilt from their commitments either way).
        #[arg(long)]
        net: Option<String>,
    },
    /// Quantized NNUE (nnue8) evaluations per second per thread: children from a parent accumulator (+add/-sub rows).
    Nnue8Bench {
        #[arg(long, default_value_t = 1024)]
        l1: usize,
        #[arg(long, default_value_t = 1300)]
        feats: usize,
        #[arg(long, default_value_t = 2)]
        add: usize,
        #[arg(long, default_value_t = 1)]
        sub: usize,
        #[arg(long, default_value_t = 3.0)]
        secs: f64,
    },
    /// t2nnue parity: JSON lines {act, sc, kids: [[cell, slot]], values, value} (the Python model's outputs) -> max errors.
    T2nnueCheck {
        #[arg(long)]
        nnue: String,
        #[arg(long)]
        cases: String,
    },
    /// Random turns' values (`randwiden::value_turns`): JSON lines {pos, root, values in the order found}.
    RwValue {
        #[arg(long)]
        positions: String,
        /// A lattice net dir (tier1.onnx).
        #[arg(long)]
        net: String,
        #[arg(long, default_value_t = 0)]
        first: usize,
        #[arg(long, default_value_t = 100)]
        count: usize,
        #[arg(long, default_value_t = 4096)]
        k: usize,
        #[arg(long, default_value_t = 20.0)]
        secs: f64,
        #[arg(long, default_value_t = 8)]
        threads: usize,
        #[arg(long, default_value = "cpu")]
        ep: String,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Guide the walk by the tier-2 net's node value of each option's child (softmax temperature; 0 = best-first).
        #[arg(long)]
        guide_tau: Option<f32>,
        /// > 0: PUCT over the trie with this c (the guide values as prior via softmax(v / guide_tau) and as unvisited q).
        #[arg(long, default_value_t = 0.0)]
        guide_c: f32,
        /// Write every guide row (child features + value) here (randwiden::DUMP_ROW layout).
        #[arg(long)]
        dump: Option<String>,
        /// Guide by this quantized NNUE (n8train.py's n8.bin) instead of the tier-2 net.
        #[arg(long)]
        nnue8: Option<String>,
    },
    /// Per position: the turn each of two players chooses, each resulting position valued by a reference search
    /// (the chooser's side). JSON lines {pos, va, vb, same}.
    TurnCompare {
        #[arg(long)]
        positions: String,
        #[arg(long, default_value_t = 0)]
        first: usize,
        #[arg(long, default_value_t = 60)]
        count: usize,
        #[arg(long)]
        a: String,
        #[arg(long)]
        b: String,
        #[arg(long)]
        reference: String,
        #[arg(long, default_value_t = 800)]
        n1_a: u32,
        #[arg(long, default_value_t = 800)]
        n1_b: u32,
        #[arg(long, default_value_t = 3200)]
        n1_ref: u32,
        /// Reuse B's turns and reference values from an earlier run's output (rows with "b_next").
        #[arg(long)]
        b_from: Option<String>,
        #[arg(long, default_value_t = 16)]
        inflight: usize,
        /// A's visits in flight (default: --inflight; B and the reference keep that).
        #[arg(long)]
        inflight_a: Option<usize>,
        #[arg(long, default_value_t = 8)]
        threads: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
    /// nnue8 parity: n8train.py's parity.jsonl {feats, bucket, logit} vs the integer net.
    N8Check {
        #[arg(long)]
        net: String,
        #[arg(long)]
        cases: String,
    },
    /// Random widening without tier 2 (`randwiden`): per position a fixed-order trie of cheap-filtered random choices with
    /// exhaustion tracking; rates of turns (unchecked, checked at the leaf, or with the exact walk up after an illegal one).
    RwBench {
        #[arg(long)]
        positions: String,
        #[arg(long, default_value_t = 0)]
        first: usize,
        #[arg(long, default_value_t = 200)]
        count: usize,
        #[arg(long, default_value_t = 16)]
        threads: usize,
        /// Per position.
        #[arg(long, default_value_t = 1.0)]
        secs: f64,
        #[arg(long, default_value_t = u64::MAX)]
        max_descents: u64,
        /// unchecked, check or walk.
        #[arg(long, default_value = "check")]
        mode: String,
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
    /// Turn-value distributions (`sweep`): a tier-1 search of each root position, then a fresh search of every turn it found,
    /// read at each checkpoint (JSON lines, resumable).
    LatticeSweep {
        #[arg(long)]
        spec: String,
        #[arg(long)]
        positions: String,
        #[arg(long, default_value_t = 0)]
        first: usize,
        #[arg(long, default_value_t = 32)]
        count: usize,
        #[arg(long, default_value_t = 1)]
        stride: usize,
        #[arg(long, default_value_t = 200)]
        n_root: u32,
        #[arg(long, default_value = "1,2,3,4,6,8,12,16,24,32,48,64,96,128,160,200")]
        checkpoints: String,
        #[arg(long, default_value_t = 8)]
        inflight: usize,
        #[arg(long, default_value_t = 32)]
        threads: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        out: String,
    },
    LatticePick {
        /// Lattice player spec, as matches take (a bare net dir gets the
        /// cycle's `pw=16/0.5:vprior=100:`).
        #[arg(long)]
        spec: String,
        /// Opening pool(s) (comma-separated with --reference).
        #[arg(long)]
        positions: String,
        #[arg(long, default_value_t = 0)]
        first: usize,
        #[arg(long, default_value_t = 500)]
        count: usize,
        /// Visits of the reference search, or of pick mode's last checkpoint.
        #[arg(long, default_value_t = 800)]
        n1: u32,
        #[arg(long, default_value_t = 8)]
        inflight: usize,
        #[arg(long, default_value = "25,50,100,200,400,800")]
        checkpoints: String,
        #[arg(long, default_value_t = 16)]
        threads: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Pick mode: the JSON lines out, and the pool of reached positions.
        #[arg(long, default_value = "")]
        out: String,
        #[arg(long, default_value = "")]
        refs: String,
        #[arg(long)]
        reference: bool,
        /// Reference mode: the cache of scored positions (appended).
        #[arg(long, default_value = "")]
        cache: String,
        /// Pick mode: save each position's whole tier-1 tree in this
        /// directory (`pickbench::save_tree`).
        #[arg(long, default_value = "")]
        save_trees: String,
        /// With --save-trees: also save the lattices of tier-1 nodes at most
        /// this deep (root 0; -1: none).
        #[arg(long, default_value_t = -1)]
        save_lattice_depth: i64,
    },
    #[command(visible_alias = "lattice-match")]
    StepsMatch {
        #[arg(long)]
        a: String,
        #[arg(long)]
        b: String,
        #[arg(long, default_value_t = 100)]
        pairs: usize,
        /// Pairs start after this many random turns from the standard start
        /// (at --handicap); 0 = the older starts (--opening-max).
        #[arg(long, default_value_t = 2)]
        opening_turns: u32,
        /// Dollars to blue at the start of --opening-turns games (`None` -> `3`, or even-bid in `--generaling`).
        #[arg(long)]
        handicap: Option<i16>,
        /// After the opening, each side's net bids money to even the
        /// position (the average applies; `s*`-era default ON for `--generaling`).
        #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
        even_bid: Option<bool>,
        /// With --opening-turns 0: 0 = standard opening with bidding;
        /// otherwise random openings (with a random handicap).
        #[arg(long, default_value_t = 22)]
        opening_max: u32,
        #[arg(long, default_value_t = 1.0884)]
        opening_decay: f32,
        #[arg(long, default_value = "trt")]
        ep: String,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Leaf expansions per turn for each side (0 = greedy on static values).
        #[arg(long, default_value_t = 0)]
        expansions: u64,
        /// B's expansions per turn, if different from A's.
        #[arg(long)]
        expansions_b: Option<u64>,
        /// Backup power-mean exponent (`inf` = max) for A, and for B if different.
        #[arg(long, default_value_t = 2.0)]
        power: f32,
        #[arg(long)]
        power_b: Option<f32>,
        #[arg(long, default_value_t = 32)]
        heads: usize,
        /// Game-pair threads (`s*`-era default `32` for `--generaling`, else `1` unless set).
        #[arg(long)]
        threads: Option<usize>,
        /// Runner sessions per net (`None` -> `LATTICE_SESSIONS` env or `1` for safe 2-net VRAM).
        #[arg(long)]
        lattice_sessions: Option<usize>,
        /// Seat A (and B with --two-tier-b) searches with `two_tier` instead
        /// of best-first, on the same expansion budget.
        #[arg(long)]
        two_tier_a: bool,
        #[arg(long)]
        two_tier_b: bool,
        /// Two-tier: UCT constant of the in-turn search.
        #[arg(long, default_value_t = 0.1)]
        t2_c: f32,
        /// Two-tier: tier-2 descents that may end on known turns before a
        /// node's widening is dropped.
        #[arg(long, default_value_t = 20)]
        t2_retries: u32,
        /// Two-tier widening value: `current` (the newest turn's value now)
        /// or `static` (its value when found).
        #[arg(long, default_value = "current")]
        t2_widen: String,
        /// A or B given as a lattice net directory (tier1.onnx + tier2.onnx)
        /// plays by tier-1 lattice search: visits per turn, and in flight.
        #[arg(long, default_value_t = 200)]
        n1: u32,
        /// B's tier-1 visits, if different from A's.
        #[arg(long)]
        n1_b: Option<u32>,
        #[arg(long, default_value_t = 16)]
        lattice_inflight: usize,
        /// B's tier-1 visits in flight, if different from A's.
        #[arg(long)]
        lattice_inflight_b: Option<usize>,
        /// Log every game (positions, and each lattice player's root search
        /// and played turn) to this file as JSON lines, for the explorer.
        #[arg(long)]
        game_log: Option<String>,
        /// Pairs start from these positions (an opening pool file, as
        /// lattice-gen writes it; pair i takes entry i) instead of random
        /// openings: e.g. even openings selected by the champion.
        #[arg(long)]
        openings: Option<String>,
        /// With --game-log: at every turn the player not moving also searches
        /// the position, logged beside the mover's (never played) -- both
        /// nets' beliefs at every node, for the explorer's featured games.
        #[arg(long)]
        shadow: bool,
        /// Check every candidate option eagerly in the lattices (self-play,
        /// lattice-gen, defers them: `steps::LAZY_WITNESS`). Eager checks gave
        /// single games a heavy tail of 30+ minutes.
        #[arg(long)]
        no_lazy_witness: bool,
        /// Sample a fresh random symmetric graveyard map per pair (ignored when --openings is set).
        #[arg(long)]
        random_maps: bool,
        /// Sample a fresh random symmetric graveyard+water map per pair (takes precedence over --random-maps; ignored when --openings is set).
        #[arg(long)]
        water_maps: bool,
        /// Fraction (`0.0..=1.0`, default `0.0`) of pairs drawn from the 10 standard 10×10 maps
        /// without replacement (ignored when --openings is set).
        #[arg(long, default_value_t = 0.0)]
        std_map_frac: f64,
        /// Adjudication turn cap (`0` = no turn cap / unlimited; `s*`-era `--generaling` default `80`, else `MAX_TURNS = 30`).
        /// Opening-invariant: stamped as `opening.turn + turn_cap * points_to_win` once the opening completes.
        #[arg(long)]
        turn_cap: Option<u16>,
        /// Match points required to win (`1` = single board, `2`/`3` = multi-point match; default `1`).
        #[arg(long)]
        points_to_win: Option<u8>,
        /// Optional mixture of `points_to_win` targets per pair (e.g. `1:0.75,2:0.20,3:0.05`; overrides `--points-to-win`).
        #[arg(long, visible_alias = "ptw-mix")]
        mp_probs: Option<String>,
        /// Optional deterministic per-pair roster split (e.g. `"techline_var:2,random:2,classic:1"`).
        /// Assigns each pair's `(roster, avail)` before opening & color-swap and prints per-split sub-scores.
        #[arg(long)]
        eval_rosters: Option<String>,
        /// Optional deterministic per-pair Necromancer split (e.g. `"basic:2,arcane:1,sym_specialist:2,asym:3"`).
        /// Mutually exclusive with `--necro-p0` / `--necro-p1`.
        #[arg(long)]
        eval_necros: Option<String>,
        /// Optional fixed P0 Necromancer variant name (e.g. `basic`, `arcane`, `zombie`, `deadly`, `ranged`, `flurry`, `mounted`).
        #[arg(long)]
        necro_p0: Option<String>,
        /// Optional fixed P1 Necromancer variant name (defaults to `basic` when only `--necro-p0` is set).
        #[arg(long)]
        necro_p1: Option<String>,
        /// Enable board-reset advanced Necromancer selection (`s*`-era default ON for `--generaling`).
        #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
        adv_necro_sel: Option<bool>,
        /// Spell Era wave (`0` = off, `1..=6` = Waves 1..=6; `6` = Full 46 `s50/k104/d20`).
        #[arg(long, default_value_t = 0)]
        spells_wave: u8,
        /// Number of PIMC root determinizations averaged per turn when `--spells-wave >= 1` (default `4`).
        #[arg(long, default_value_t = 4)]
        spells_det_k: usize,
        /// Optional Ply-1 PW chance widening coefficient applied to match players when unset in `t1x`.
        #[arg(long)]
        c_ch1: Option<f32>,
        /// Optional Ply-1 PW chance widening exponent applied to match players when unset in `t1x`.
        #[arg(long)]
        alpha_ch1: Option<f32>,
        /// Optional Ply >= 2 PW chance widening coefficient applied to match players when unset in `t1x`.
        #[arg(long)]
        c_ch: Option<f32>,
        /// Optional Ply >= 2 PW chance widening exponent applied to match players when unset in `t1x`.
        #[arg(long)]
        alpha_ch: Option<f32>,
        /// Enable flag-gated cross-turn public-state merging (`chm=1`) when unset in `t1x`.
        #[arg(long, default_value_t = false)]
        chance_merge: bool,
        /// Optional Ply-1 PW chance Visit-1 multi-draw probe count (`chik`) when unset in `t1x`.
        #[arg(long)]
        pw_init_k: Option<u16>,
        /// Optional Ply >= 2 PW chance Visit-1 multi-draw probe count (`chik2`) when unset in `t1x`.
        #[arg(long)]
        pw_init_k_deep: Option<u16>,
        /// Enable zero-SAT `Stage::CardSettlement` sibling mutant (`smut=1`) when unset in `t1x`.
        #[arg(long, default_value_t = false)]
        spell_settle_mutant: bool,
        /// Enable zero-SAT `Stage::EndDurations` target-mutant (`emut=1`) when unset in `t1x`.
        #[arg(long, default_value_t = false)]
        end_dur_mutant: bool,
        /// Track B1: Bounded top-4 spell-tail `CorePool` bypass cap `B` (`stbc=B`) when unset in `t1x`.
        #[arg(long, default_value_t = 0)]
        spell_tail_bypass_cap: u32,
        /// Track B2: Minimal unified any-substage ancestor mutant (`amut=1`) when unset in `t1x`.
        #[arg(long, default_value_t = false)]
        amut: bool,
        /// Pre-screen max `|bid - baseline|` in `steps-match --even-bid` (`0` = off).
        #[arg(long, default_value_t = 0)]
        eval_bid_max: i16,
        /// Pre-screen max `|v_avg - target|` in `steps-match --even-bid` (`0.0` = off).
        #[arg(long, default_value_t = 0.0)]
        eval_bid_tol: f32,
        /// Total shallow Tier-1 visits split across A and B for opening pre-screening (`0` = off).
        #[arg(long, default_value_t = 0)]
        eval_screen_n1: u32,
        /// Pre-screen max `|v_search - 0.50|` for shallow Tier-1 screening (default `0.15`).
        #[arg(long, default_value_t = 0.15)]
        eval_screen_tol: f32,
        /// Maximum screening attempts per pair before selecting the closest candidate (default `6`).
        #[arg(long, default_value_t = 6)]
        eval_screen_tries: u32,
        #[command(flatten)]
        gen_cli: GeneralingCliArgs,
        /// Seat B override: use Greedy-Techline Baseline (`--greedy-techline-b`).
        #[arg(long, default_value_t = false)]
        greedy_techline_b: bool,
        /// Seat B override: enable Phase 1.1 Ply 3+ EBM (`--ply3-ebm-b`).
        #[arg(long, default_value_t = false)]
        ply3_ebm_b: bool,
        /// Seat B override: explicit `gen_core.onnx` path (`--gen-net-b`).
        #[arg(long)]
        gen_net_b: Option<PathBuf>,
        /// Seat B override: explicit `board_ebm.onnx` path (`--ebm-net-b`).
        #[arg(long)]
        ebm_net_b: Option<PathBuf>,
        /// Opt out of `s*`-era search defaults and start match players from bare `T1Params::default()`.
        #[arg(long, default_value_t = false)]
        legacy_defaults: bool,
    },
    /// The step search (best-first) against the old sampled-AZ MCTS, standard
    /// openings with bidding. Old side defaults to the old ladder's eval
    /// search: 400 sims, 16 candidates, 4 diffusion steps, no refinement.
    StepsVsMcts {
        /// Step net (`.onnx`).
        #[arg(long)]
        a: String,
        /// Old model directory (trunk/diffusion/energy ONNX + config.json).
        #[arg(long)]
        old: String,
        #[arg(long, default_value_t = 50)]
        pairs: usize,
        #[arg(long, default_value = "trt")]
        ep: String,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Step side: leaf expansions per turn (best-first).
        #[arg(long, default_value_t = 2000)]
        expansions: u64,
        #[arg(long, default_value_t = 32)]
        heads: usize,
        #[arg(long, default_value_t = 400)]
        sims: u32,
        #[arg(long, default_value_t = 16)]
        candidates: usize,
        #[arg(long, default_value_t = 4)]
        t_steps: usize,
        #[arg(long, default_value_t = 0.0)]
        resample_every: f32,
        /// Step-player threads.
        #[arg(long, default_value_t = 8)]
        threads: usize,
        /// Rescale the step budget each round to the MCTS's time per move
        /// (`--expansions` is then only the first round's budget).
        #[arg(long)]
        equal_time: bool,
        /// `a` as a lattice net directory: tier-1 visits per turn, in flight.
        #[arg(long, default_value_t = 200)]
        n1: u32,
        #[arg(long, default_value_t = 16)]
        lattice_inflight: usize,
    },
    /// Check a step-trained MLP's CPU evaluator against its ONNX graph on
    /// random step-tree positions.
    StepsCheck {
        /// Evaluator specs as for steps-match (`.bin` CPU MLP, `.onnx`, `old:<dir>`).
        #[arg(long)]
        a: String,
        #[arg(long)]
        b: String,
        #[arg(long, default_value = "cuda")]
        ep: String,
        #[arg(long, default_value_t = 2000)]
        positions: usize,
    },
    /// Self-play with the best-first step search (docs/minions-steps.md):
    /// writes every well-visited search node as a value record.
    /// Replay a dumped exact-search query corpus (`STEPS_EXACT_DUMP`) at a
    /// given budget.
    /// Serve saved self-play trees (`steps-selfplay --save-trees`) to the web
    /// viewer, node by node (`tree_serve`).
    StepsTreeServe {
        /// The directory holding the runs (`data/models/minions/steps/trees`).
        #[arg(long)]
        dir: String,
        #[arg(long, default_value = "127.0.0.1:7106")]
        addr: String,
    },
    StepsExactBench {
        #[arg(long)]
        corpus: String,
        #[arg(long, default_value_t = 1000)]
        budget: u32,
        #[arg(long, default_value_t = 0)]
        limit: usize,
        /// Write each query's outcome at this budget (one byte: 0 found,
        /// 1 impossible, 2 unknown) for `steps-exact-diag`.
        #[arg(long)]
        labels_out: Option<String>,
        /// Instead of replaying: profile the queries against these labels and
        /// score the candidate impossibility checks.
        #[arg(long)]
        diag: Option<String>,
    },
    /// Turn-lattice generation (docs/minions-lattice.md): tier-1 searches
    /// every turn, tier-2 walks for the tier-2 net's records.
    LatticeGen(Box<LatticeGenArgs>),
    /// Build a depth-stratified, evenness-weighted MOPN opening pool from one or more MVAR files.
    VarPool {
        /// Input MVAR variation files (repeatable).
        #[arg(long = "in", required = true)]
        inputs: Vec<PathBuf>,
        /// Output MOPN opening pool path.
        #[arg(long)]
        out: PathBuf,
        /// Total number of openings to write.
        #[arg(long, default_value_t = 4096)]
        count: usize,
        /// PRNG seed for deterministic sampling and shuffling.
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Fraction of fresh turn-0 starting positions.
        #[arg(long, default_value_t = 0.08)]
        start_frac: f64,
        /// Peak depth turn of the target depth distribution.
        #[arg(long, default_value_t = 10)]
        peak_turn: u16,
        /// Exponential growth base for depths `1..=peak_turn`.
        #[arg(long, default_value_t = 1.5)]
        exp_base: f64,
        /// Evenness sampling temperature (`exp(-|v - 0.5| / even_tau)`); `<= 0` = uniform.
        #[arg(long, default_value_t = 0.15)]
        even_tau: f64,
        /// Hard evenness cutoff `|v - 0.5| <= even_tol` (`0.0` = disabled).
        #[arg(long, default_value_t = 0.0)]
        even_tol: f64,
        /// Mean handicap (dollars to blue) for fresh turn-0 starting positions.
        #[arg(long, default_value_t = HANDICAP_MEAN)]
        handicap_mean: f64,
        /// Handicap standard deviation when `--random-handicap` is set.
        #[arg(long, default_value_t = 3.0)]
        handicap_std: f64,
        /// Draw turn-0 handicaps from `N(handicap_mean, handicap_std)` rounded & clamped to bid range.
        #[arg(long)]
        random_handicap: bool,
        /// Probability (`0.0..=1.0`, default `0.0`) that fresh turn-0 starts use random symmetric graveyard maps.
        #[arg(long, default_value_t = 0.0)]
        random_map_frac: f64,
        /// Conditional probability (`0.0..=1.0`, default `0.0`) that a randomly generated map includes water tiles.
        #[arg(long, default_value_t = 0.0)]
        water_frac: f64,
        /// Turn cap for depth quotas and freshly generated turn-0 starts (`0` = no cap; default `MAX_TURNS = 30`).
        #[arg(long, default_value_t = MAX_TURNS)]
        turn_cap: u16,
    },
    StepsSelfplay {
        /// Record output directory.
        #[arg(long)]
        out: String,
        /// Evaluate with the sampled-AZ champion's value head on the projected
        /// board (a dir holding trunk.onnx + config.json).
        #[arg(long)]
        old_net: Option<String>,
        /// Evaluate with a step-trained value net: an ONNX graph on the GPU, or
        /// an MLP's `mlp.bin` on the CPU.
        #[arg(long)]
        onnx: Option<String>,
        #[arg(long, default_value = "trt")]
        ep: String,
        #[arg(long, default_value_t = 8)]
        workers: usize,
        /// ONNX sessions for a GPU step net (0 = one per worker).
        #[arg(long, default_value_t = 0)]
        sessions: usize,
        /// Shared-queue GPU runner threads for a GPU step net (0 = each worker
        /// calls its own session).
        #[arg(long, default_value_t = 0)]
        batcher: usize,
        #[arg(long, default_value_t = 32)]
        heads: usize,
        /// Threads building each wave's leaf expansions, per worker. With one
        /// worker, a large --heads and this at the core count, self-play
        /// searches a single game tree with the whole machine.
        #[arg(long, default_value_t = 1)]
        expand_threads: usize,
        /// Games sharing one search tree (one worker, --expand-threads > 1):
        /// the descents are spread over their positions each round.
        #[arg(long, default_value_t = 1)]
        games: usize,
        #[arg(long, default_value_t = 2.0)]
        power: f32,
        /// Leaf expansions per move.
        #[arg(long, default_value_t = 2000)]
        expansions: u64,
        #[arg(long, default_value_t = 0.0)]
        move_secs: f64,
        #[arg(long, default_value_t = 20)]
        min_visits: u32,
        #[arg(long, default_value_t = 1.0)]
        temp: f32,
        #[arg(long, default_value_t = 0.3)]
        dirichlet_alpha: f32,
        #[arg(long, default_value_t = 0.25)]
        dirichlet_eps: f32,
        /// Random turns before the search takes over (0 = none: the game is
        /// already randomized by the Dirichlet noise and the bid).
        #[arg(long, default_value_t = 0)]
        opening_max: u32,
        #[arg(long, default_value_t = 1.0884)]
        opening_decay: f32,
        /// Search: `descent` (to the end of the game, the self-play search) or
        /// `bfs` (best-first, the eval search).
        #[arg(long, default_value = "descent")]
        search: String,
        /// Turn walk: `ordinal` (ordinal distribution + completed action
        /// selection) or `visits` (descents with --temp and Dirichlet noise).
        #[arg(long, default_value = "ordinal")]
        select: String,
        /// Probability of keeping each eligible node as a record.
        #[arg(long, default_value_t = 1.0)]
        record_frac: f64,
        /// Keep records in proportion to visits^alpha (normalized so the
        /// expected count is unchanged; 0 = uniform).
        #[arg(long, default_value_t = 0.5)]
        record_alpha: f64,
        /// Defer exact witness searches to each child's first expansion
        /// (`steps::LAZY_WITNESS`).
        #[arg(long)]
        lazy_witness: bool,
        #[arg(long, default_value_t = 1_000_000)]
        target_records: u64,
        #[arg(long, default_value_t = 20_000)]
        chunk_records: usize,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Save each shared tree (the whole tree at every round) under this
        /// directory, for the web viewer (`tree_save`). Needs --games > 1.
        #[arg(long)]
        save_trees: Option<String>,
        /// Give every sampled position its own best-first search of this many
        /// expansions at the end of the generation (the eval procedure) and
        /// record its root value instead of the self-play tree's (0 = off).
        #[arg(long, default_value_t = 0)]
        resample_expansions: u64,
        /// Leaves per iteration of those searches.
        #[arg(long, default_value_t = 8)]
        resample_heads: usize,
        /// Threads running those searches (0 = twice --expand-threads).
        #[arg(long, default_value_t = 0)]
        resample_threads: usize,
        /// Those searches: best-first, or two-tier (`two_tier`).
        #[arg(long, default_value = "best-first")]
        resample_search: String,
        /// Two-tier: UCT constant of the in-turn search.
        #[arg(long, default_value_t = 0.1)]
        t2_c: f32,
        /// Two-tier: tier-2 descents that may end on known turns before a
        /// node's widening is dropped.
        #[arg(long, default_value_t = 20)]
        t2_retries: u32,
        /// Two-tier widening value: `current` (the newest turn's value now)
        /// or `static` (its value when found).
        #[arg(long, default_value = "current")]
        t2_widen: String,
    },
    /// Replay JSONL Wave-1 spell differential test cases from `python/test_spells_wave1_diff.py`
    /// on stdin through Rust `MinionsState` + `end_turn_with_replay` and verify exact parity.
    SpellDiff,
}

#[derive(Args)]
struct LatticeGenArgs {
    #[arg(long)]
    out: String,
    /// A lattice net directory (tier1.onnx, tier2.onnx, lattice.json), or
    /// a steps-mode value net (`value_sparse.onnx`) behind the bridge.
    #[arg(long)]
    onnx: String,
    /// Opt out of canonical `s*`-era (`board10_spells`) search & rooted-T2 defaults and
    /// fall back to bare legacy `GenConfig::default()` / `T1Params::default()`.
    #[arg(long, default_value_t = false)]
    legacy_defaults: bool,
    #[arg(long, default_value = "trt")]
    ep: String,
    #[arg(long, default_value_t = 2)]
    batcher: usize,
    #[arg(long)]
    workers: Option<usize>,
    /// Games per worker (`s*`-era default `5`, legacy `32`; `0` = unlimited in `--generaling`
    /// when `--target-t1 > 0` or `--secs > 0`, which is the default when omitted).
    #[arg(long)]
    games: Option<usize>,
    #[arg(long, default_value_t = 400)]
    n1: u32,
    /// Tier-1 visits and tier-2 walk descents in flight per game (`s*`-era default `16`).
    #[arg(long)]
    inflight: Option<usize>,
    #[arg(long, default_value_t = 20)]
    n2: u32,
    /// Tier-1 PUCT constant (`s*`-era default `1.0`).
    #[arg(long)]
    c1: Option<f32>,
    #[arg(long, default_value_t = 1.5)]
    c2: f32,
    /// Tier-1 progressive widening coefficient (`s*`-era default `16.0`).
    #[arg(long)]
    pw_c: Option<f32>,
    /// Tier-1 progressive widening exponent (`s*`-era default `0.5`).
    #[arg(long)]
    pw_alpha: Option<f32>,
    /// Tier-1 power-mean backup exponent (`T1Params::backup_p`; `s*`-era default `16.0`, 0 =
    /// means, inf = max); the records' tier-1 targets follow it.
    #[arg(long)]
    backup_p: Option<f64>,
    /// Below the root (`T1Params::backup_p_deep`; negative: as --backup-p, 0: means).
    #[arg(long, default_value_t = -1.0)]
    backup_p_deep: f64,
    /// Widenings are not visits (`T1Params::widen_option`, user 2026-10-23; in self-play 2026-11-17 for the policy
    /// targets): a new turn keeps its value unbacked until a visit first chooses it, and progressive widening
    /// counts proper visits only.
    #[arg(long)]
    widen_option: bool,
    /// Fractional widening visits (`T1Params::widen_weight`; 1 = every widening a full visit).
    #[arg(long, default_value_t = 1.0)]
    widen_weight: f64,
    /// pi'-fractional widening visits (`T1Params::frac_visits`: 0 off, 1 pi' = PUCT prior, 2 pi' = energy softmax).
    #[arg(long, default_value_t = 0)]
    frac_visits: u8,
    #[arg(long, default_value_t = 1.0)]
    frac_temp: f32,
    /// Single-commitment mutant widenings (`T1Params::mutant_p`; `s*`-era default `0.5`).
    #[arg(long)]
    mutant_p: Option<f32>,
    /// Direct fast single-commitment mutants (`T1Params::mutant_fast`; `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    mutant_fast: Option<bool>,
    /// Speculative concurrent fast-mutant widenings while short of turns (`T1Params::mutant_cap`).
    #[arg(long, default_value_t = 0)]
    mutant_cap: u32,
    /// > 0: guide fast-mutant choices by cached tier-2 `logp` (`T1Params::mutant_guide_temp`; `s*`-era default `1.5`).
    #[arg(long)]
    mutant_guide_temp: Option<f32>,
    /// Skip `VarPriors` updates on `LATTICE_SPAWN_INHERIT=1` inherited expansions (`T1Params::var_priors_skip_inherit`; `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    var_priors_skip_inherit: Option<bool>,
    /// >= 0.0: override `--mutant-p` on interior nodes `t > 0` (`< 0.0` = inherit; `T1Params::mutant_p_deep`; `s*`-era default `0.0`).
    #[arg(long, allow_hyphen_values = true)]
    mutant_p_deep: Option<f32>,
    /// > 0: suppress root mutants until at least this many root turns are discovered (`T1Params::mutant_warmup`).
    #[arg(long, default_value_t = 0)]
    mutant_warmup: u32,
    /// Shrinkage max backup (`T1Params::shrink_n0`, `shrink_kappa`; 0 = off).
    #[arg(long, default_value_t = 0.0)]
    shrink_n0: f64,
    #[arg(long, default_value_t = 0.0)]
    shrink_kappa: f64,
    /// `T1Params::shrink_n0_deep` (negative: as --shrink-n0).
    #[arg(long, default_value_t = -1.0)]
    shrink_n0_deep: f64,
    /// `T1Params::shrink_est_min` (0: shrink toward the node's own net value).
    #[arg(long, default_value_t = 0)]
    shrink_est_min: u32,
    /// Widening below the root (`T1Params::pw_c_deep`, `pw_alpha_deep`; `s*`-era default `pw_c_deep = 4.0`).
    #[arg(long)]
    pw_c_deep: Option<f32>,
    #[arg(long, default_value_t = 0.0)]
    pw_alpha_deep: f32,
    #[arg(long, default_value_t = 20)]
    retries: u32,
    /// Tier-1 children's priors from their energies (lattice-view nets
    /// with an energy output) instead of their lattice paths' priors.
    #[arg(long)]
    energy_prior: bool,
    #[arg(long, default_value_t = 1.0)]
    energy_temp: f32,
    /// Tier-1 priors softmax(child value / this); `s*`-era default `100.0` (0: the path prior).
    #[arg(long, allow_hyphen_values = true)]
    value_prior_tau: Option<f32>,
    /// Quick tier-2 descents (`Lattice::quick`; `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    quick: Option<bool>,
    /// Tier-2 prior from the kids' values, log_softmax(v / tau) per variable (`Lattice::value_prior_tau`; 0 = the net's prior).
    #[arg(long, default_value_t = 0.0)]
    t2_value_prior_tau: f32,
    /// Tier-2 PUCT selection temperature (`Lattice::puct_temp`, 1.0 = off; >1 softens `select`/`select_quick` while leaving `quick_plan` untouched).
    #[arg(long, default_value_t = 1.0)]
    t2_puct_temp: f32,
    /// Tier-2 PUCT visit-adaptive cooling (`Lattice::puct_cool`, `T_eff = t2_puct_temp + t2_puct_cool * ln(1 + descents)`; 0.0 = off).
    #[arg(long, default_value_t = 0.0)]
    t2_puct_cool: f32,
    /// Tier-2 PUCT per-variable (or joint canonical) uniform mixture prior floor over live kids (`Lattice::prior_floor`; `s*`-era default `0.02`).
    #[arg(long)]
    t2_prior_floor: Option<f32>,
    /// Tier-2 PUCT variable ordering (`Lattice::var_order`: 0=all compete, 1=max-entropy, 2=min-entropy, 3=rand-node, 4=rand-visit).
    #[arg(long, default_value_t = 0)]
    t2_var_order: u8,
    /// Split `Stage::Moves` into combat-relevant moves then check-free non-combat moves (`Lattice::combat_split`; `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    combat_split: Option<bool>,
    /// Weight on child-node `R` (log root-mass) synergy residual in tier-2 PUCT (`Lattice::r_synergy`; 0.0 = off).
    #[arg(long, default_value_t = 0.0)]
    t2_r_synergy: f32,
    /// Tier-2 expansion pseudo-visit credit (`Lattice::exp_credit`; `s*`-era default `1`).
    #[arg(long)]
    t2_exp_credit: Option<u8>,
    /// Ignore `MinionsState.ply` in Tier-1/Lattice post-turn position dedup (`s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    ply_dedup: Option<bool>,
    /// Clear `prefix` references to exhausted `vis.wstart` when `reuse_start` hits `Need::Dead` (`s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    kill_reuse_dead: Option<bool>,
    /// Bypass `LATTICE_SPAWN_INHERIT` on actual purchases (`choice != 0`) so post-purchase nodes get fresh GPU evals.
    #[arg(long)]
    t2_spawn_buy_eval: bool,
    /// With --t2-take: taken sinks keep their returns in the tier-2 statistics (`Lattice::keep_taken_returns`; `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    t2_keep_taken_returns: Option<bool>,
    /// Canonical purchase-action spawn stage (`Lattice::canon_spawns`): buy (cell, unit) above the last cell, or stop.
    #[arg(long)]
    canon_spawns: bool,
    /// Cap `cache.pri_sum` denominator in Tier-1 PUCT `select()` (`s*`-era default `256.0`, 0.0 = uncapped).
    #[arg(long)]
    pri_denom_cap: Option<f64>,
    /// With --quick: only at nodes of these stages (letters f, m, s; `Lattice::quick_stages`; empty = all).
    #[arg(long, default_value = "")]
    quick_stages: String,
    /// With --quick: plain PUCT at visited nodes (`Lattice::quick_visited_plain`; `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    quick_visited_plain: Option<bool>,
    /// Tier 2: a turn already returned backs up 0 (`Lattice::inhibit_repeats`).
    #[arg(long)]
    t2_inhibit: bool,
    /// Tier 2: turns returned to tier 1 are taken out of the lattice (`Lattice::take`). Default ON;
    /// `--t2-take false` to disable.
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    t2_take: Option<bool>,
    /// Widenings restart from a child's partial turn with this probability (`T1Params::reuse_p`; `s*`-era default `0.40`).
    #[arg(long)]
    reuse_p: Option<f32>,
    /// The partial turn reused: 1 = fates complete, 2 = fates and moves, 3 = fates and combat moves (`T1Params::reuse_level`; `s*`-era default `2`).
    #[arg(long)]
    reuse_level: Option<u8>,
    /// Draw reused/mutated Cores at the Core level (`max_q(core)` Thompson draw over Cores; `T1Params::core_thompson`; `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    core_thompson: Option<bool>,
    /// Thompson variance slope `ts_a` (`sd^2 = ts_a / n + ts_b`; `T1Params::ts_a`; `s*`-era default `0.0008`).
    #[arg(long)]
    ts_a: Option<f32>,
    /// Thompson variance floor `ts_b` (`sd^2 = ts_a / n + ts_b`; `T1Params::ts_b`; `s*`-era default `0.0001`).
    #[arg(long)]
    ts_b: Option<f32>,
    /// Restrict fast mutants to check-free followup vars (`NonCombatMoves` + `Spawns`) with 1-var & 2-var edits (`T1Params::fmut_followup`).
    #[arg(long)]
    fmut_followup: bool,
    /// Root-only per-Core reserve pool (`CorePool[C]`) with progressive promotion (`T1Params::core_pool`; `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    core_pool: Option<bool>,
    /// Per-Core progressive promotion slope `c` in `M_C(N_C) = 2 + ceil(c * sqrt(N_C))` (`T1Params::core_pool_c`; `s*`-era default `2.5`).
    #[arg(long)]
    core_pool_c: Option<f32>,
    /// > 0 (with `--core-pool`): check-free followup burst size generated per Core milestone (`T1Params::core_pool_burst`; `s*`-era default `16`).
    #[arg(long)]
    core_pool_burst: Option<u32>,
    /// != 0.0 (with `--core-pool`): decoupled within-Core energy z-score weight for `CorePool[C]` promotion ordering (`T1Params::core_pool_ew`; `s*`-era default `0.035`).
    #[arg(long)]
    core_pool_ew: Option<f32>,
    /// != 0.0 (with `--core-pool`): self-calibrating within-Core energy bonus `cpew_rel * std_C(v0) * z_C(E)` (`T1Params::core_pool_ew_rel`).
    #[arg(long, default_value_t = 0.0)]
    core_pool_ew_rel: f32,
    /// Gate `CorePool[C]` active width on revisits `R_C` via `M_C = 2 + ceil(c * sqrt(R_C))` (`T1Params::core_pool_revisit_cap`).
    #[arg(long)]
    core_pool_revisit_cap: bool,
    /// > 0 (with `--core-pool`): cap parked candidates per Core in `CorePool[C]` (`T1Params::core_pool_max_park`; 0 = uncapped).
    #[arg(long, default_value_t = 0)]
    core_pool_max_park: u32,
    /// > 0 (with `--core-pool` + `--core-pool-burst`): require Core revisits `R_C >= this` before firing bursts (`T1Params::core_pool_burst_min_revisits`; `s*`-era default `2`).
    #[arg(long)]
    core_pool_burst_min_revisits: Option<u32>,
    /// > 0 (with `--core-pool` + `--core-pool-burst`): two-stage `M -> Top-K` energy-only burst screening (`T1Params::core_pool_burst_screen`; `s*`-era default `4`).
    #[arg(long)]
    core_pool_burst_screen: Option<u32>,
    /// > 0 (with `--core-pool`): allow `CorePool` + within-Core z-scored Energy on interior nodes once completed visits >= this (`T1Params::core_pool_deep_min`; `s*`-era default `48`).
    #[arg(long)]
    core_pool_deep_min: Option<u32>,
    /// > 0.0 (with `--core-pool`): shared width budget cap for `CorePool` burst promotions (`T1Params::core_pool_burst_cap`; `s*`-era default `0.5`).
    #[arg(long)]
    core_pool_burst_cap: Option<f32>,
    /// Root-only 2-level `Core -> Followup` hierarchical PUCT selection (`T1Params::core_bandit`).
    #[arg(long)]
    core_bandit: bool,
    /// Level-1 Core exploration constant in `--core-bandit` (`T1Params::core_c`).
    #[arg(long, default_value_t = 0.35)]
    core_c: f32,
    /// Optional Level-2 prior-denominator cap override in `--core-bandit` (`T1Params::core_pdc`; 0 = global pdc, <0 = |c|*sqrt(N)).
    #[arg(long, default_value_t = 0.0)]
    core_pdc: f64,
    /// Root-only decaying `1/n_i` additive z-scored energy bonus in `select()` (`T1Params::energy_1n`; `s*`-era default `0.025`).
    #[arg(long)]
    energy_1n: Option<f32>,
    /// Use within-Core `z_C(E)` instead of global root `z(E)` for `--energy-1n` (`T1Params::energy_1n_core`; `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    energy_1n_core: Option<bool>,
    /// Strict within-Core `--energy-1n-core`: return `0.0` (never global fallback) when a Core has `< 3` active children (`T1Params::energy_1n_core_strict`; `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    energy_1n_core_strict: Option<bool>,
    /// Phase 1A selection-only hierarchical Student-t IRLS sibling repricing at root `t == 0` (`T1Params::sib_reprice`).
    #[arg(long)]
    sib_reprice: bool,
    /// Multiplier on applied `--sib-reprice` logit shift (`T1Params::sib_reprice_scale`).
    #[arg(long, default_value_t = 1.0)]
    sib_reprice_scale: f32,
    /// Student-t degrees of freedom for `--sib-reprice` (`T1Params::sib_reprice_nu`).
    #[arg(long, default_value_t = 3.5)]
    sib_reprice_nu: f32,
    /// Hierarchy mode for `--sib-reprice`: 1=Root, 2=Root+Core(FC), 3=Root+Fates(F)+Core(FC), 4=Diff-only F+FC (no theta_root, m/3 taper) (`T1Params::sib_reprice_mode`).
    #[arg(long, default_value_t = 2)]
    sib_reprice_mode: u8,
    /// Min visited evidence kids (`done_n >= 2`) per Core/Fates before applying positive `eta` (`T1Params::sib_reprice_core_min`).
    #[arg(long, default_value_t = 3)]
    sib_reprice_core_min: u32,
    /// Min total root evidence kids (`done_n >= 2`) before `--sib-reprice` activates (`T1Params::sib_reprice_min_evidence`).
    #[arg(long, default_value_t = 8)]
    sib_reprice_min_evidence: u32,
    /// Optional visit-count drift slope for `--sib-reprice` (`T1Params::sib_reprice_beta`; 0.0 = off on dc=4).
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    sib_reprice_beta: f32,
    /// Interior (`t > 0`) Mode-4 differential sibling repricing: 0=off, 1=FC-Core only, 2=F+FC (`T1Params::sib_reprice_interior`).
    #[arg(long, default_value_t = 0)]
    sib_reprice_interior: u8,
    /// Correlated Core+Idio Thompson draws + Mode-4 differential shift on `done_n <= 1` in `mutant_start` (`T1Params::sib_reprice_mut`).
    #[arg(long)]
    sib_reprice_mut: bool,
    /// Root drift-corrected `theta_dc` escape-widening multiplier gain (`(1 - k*theta_dc).clamp(sib_escape_min, 1.6)` on root `c_puct` & `pw_c`; `T1Params::sib_escape_k`).
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    sib_escape_k: f32,
    /// Lower clamp for `--sib-escape-k` (`0.6` default; `1.0` = one-sided `[1.0, 1.6]`; `T1Params::sib_escape_min`).
    #[arg(long, default_value_t = 0.6)]
    sib_escape_min: f32,
    /// Root-only constant multiplier attribution control on root `c_puct` & `pw_c` (`1.0` = off; `T1Params::sib_escape_const`).
    #[arg(long, default_value_t = 1.0)]
    sib_escape_const: f32,
    #[arg(long, default_value_t = 1.0)]
    temp1: f64,
    /// Root `temp1` tail truncation: zero out selection weight for kids with visits `< temp1_min_frac * max_visits` (`0.0` = off).
    #[arg(long, default_value_t = 0.0)]
    temp1_min_frac: f32,
    #[command(flatten)]
    phase5: LatticeGenPhase5Args,
    #[command(flatten)]
    explore: LatticeGenExploreArgs,
    /// KataGo playout-cap randomization: probability of a full (`n1`) recorded turn (`1.0` = off).
    #[arg(long, default_value_t = 1.0)]
    pcr_prob: f32,
    /// Fast-turn visit cap under playout-cap randomization (`0` = off / use `n1`).
    #[arg(long, default_value_t = 0)]
    pcr_n1: u32,
    /// Record fast PCR turns into `t1/` with `visits = 0` sentinel and exact game-end `outcome_code` + `z` (for outcome-only value training without touching `t1_records`/`t1e`/`t2`).
    #[arg(long)]
    pcr_fast_value: bool,
    /// Adaptive fast-budget probe visits on decided full turns (`s*`-era default `n1 * 3 / 10`; `0` = off).
    #[arg(long)]
    decided_n1: Option<u32>,
    /// Decided-turn margin: triggers when `(root_q - 0.5).abs() >= decided_margin` (`s*`-era default `0.247`).
    #[arg(long)]
    decided_margin: Option<f32>,
    /// Decided-turn child Q spread cap: triggers when `q_best - q_p75 <= decided_spread` (`s*`-era default `0.012`).
    #[arg(long)]
    decided_spread: Option<f32>,
    /// Skip queueing `rooted_q` T2 roots on decided-stopped turns.
    #[arg(long)]
    decided_skip_rooted: bool,
    /// Adjudication turn cap for newly generated games (`0` = no turn cap / unlimited; `s*`-era default `80`, legacy `MAX_TURNS = 30`).
    /// Opening-invariant: stamped as `real.turn + turn_cap * points_to_win` once the opening completes (never re-stamped on carried/pool games).
    #[arg(long)]
    turn_cap: Option<u16>,
    /// Match points required to win for newly generated games (`1` = single board, `2`/`3` = multi-point match; default `1`).
    #[arg(long)]
    points_to_win: Option<u8>,
    /// Optional mixture of `points_to_win` targets per newly generated game (`s*`-era default `1:0.75,2:0.20,3:0.05`; pass `none` or `--points-to-win` to disable).
    #[arg(long, visible_alias = "ptw-mix")]
    mp_probs: Option<String>,
    /// Minimum `state.turn` to allow `--decided-n1` early stop and `--decided-skip-rooted` (`s*`-era default `14`, `0` = legacy all turns).
    #[arg(long)]
    decided_min_turn: Option<u32>,
    /// Exclude decided-stopped turns from `--target-t1` stop quota (`t1_records - decided_stops >= target_t1`).
    #[arg(long)]
    decided_skip_quota: bool,
    /// Per-turn T1 visit target for early full turns (`state.turn < --t1-early-turns`; `0` = disabled, use `--n1`).
    #[arg(long, default_value_t = 0)]
    t1_early_n1: u32,
    /// Exclusive upper turn bound for `--t1-early-n1` (default `8`, i.e., turns `0..7`).
    #[arg(long, default_value_t = 8)]
    t1_early_turns: u32,
    /// LCB root pick penalty constant on `1 - child.q()` (`0.0` = disabled; `T1Params::pick_lcb_c`).
    #[arg(long, default_value_t = 0.0)]
    pick_lcb_c: f32,
    /// Minimum root-child visits for `--pick-lcb-c` (falls back to all `n >= 1`; `T1Params::pick_lcb_min_n`).
    #[arg(long, default_value_t = 15)]
    pick_lcb_min_n: u32,
    /// Wire `CorePool` followup bursts (`--core-pool-burst`) into self-play (`s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    latgen_core_pool_burst: Option<bool>,
    /// Stepwise self-play: play each turn one lattice commitment at a
    /// time, a full search at each (latgen::GenConfig::stepwise).
    #[arg(long)]
    stepwise: bool,
    /// Anchored turn choice: the played turn is drawn from a rooted
    /// search at a random node on the path to the picked turn
    /// (latgen::GenConfig::anchor).
    #[arg(long)]
    anchor: bool,
    /// Explorer logs (the web data explorer): every finished game to
    /// <out>/games/w<i>.jsonl (each turn's position, search, picked,
    /// anchor and played turn), and one in --game-log-t2-every of the
    /// rooted phase's records to <out>/games/t2_w<i>.jsonl.
    #[arg(long)]
    game_log: bool,
    #[arg(long, default_value_t = 10)]
    game_log_t2_every: u32,
    /// Every game starts at the initial position (no openings; any
    /// --pool is ignored and left as it is).
    #[arg(long)]
    from_start: bool,
    /// Every game draws its starting handicap (dollars to blue) from
    /// N(3.5, --handicap-std), rounded and clipped to BID_MIN..=BID_MAX, so the value
    /// head learns what money is worth (a net trained at one handicap
    /// cannot bid).
    #[arg(long)]
    random_handicap: bool,
    /// --random-handicap's standard deviation in dollars.
    #[arg(long, default_value_t = HANDICAP_STD)]
    handicap_std: f64,
    /// Every game at this handicap (dollars to blue) instead of the net's
    /// bid (without --random-handicap).
    #[arg(long)]
    handicap: Option<i16>,
    /// Each worker starts its games spread over this many seconds (`s*`-era default `2.0`, `0` = all at once).
    #[arg(long)]
    ramp_secs: Option<f64>,
    /// Stepwise with a full search at each commitment (else: one search a
    /// turn, then commitments sampled from its marginals).
    #[arg(long)]
    step_search: bool,
    /// Root visits for each search after a turn's first (0: n1).
    #[arg(long, default_value_t = 0)]
    step_n1: u32,
    #[arg(long, default_value_t = 1.0)]
    step_temp: f64,
    #[arg(long, default_value_t = 0.3)]
    step_dir_alpha: f64,
    #[arg(long, default_value_t = 0.25)]
    step_dir_frac: f64,
    /// Step searches: probability of a uniformly random base choice (`GenConfig::step_uniform_frac`).
    #[arg(long, default_value_t = 0.0)]
    step_uniform_frac: f64,
    #[arg(long, default_value_t = 0.3)]
    dir1_alpha: f64,
    #[arg(long, default_value_t = 0.25)]
    dir1_frac: f64,
    #[arg(long, default_value_t = 1.0)]
    temp2: f64,
    #[arg(long, default_value_t = 0.3)]
    dir2_alpha: f64,
    #[arg(long, default_value_t = 0.25)]
    dir2_frac: f64,
    /// Games start MAX_TURNS - G turns in, G geometric with this mean.
    #[arg(long, default_value_t = 10.0)]
    from_end_mean: f64,
    /// G's median instead of its mean (if positive): turn MAX_TURNS - m
    /// is the median start.
    #[arg(long, default_value_t = 0.0)]
    from_end_median: f64,
    /// The start turn itself geometric on 0, 1, ... (below the cap) with
    /// this mean, if positive (overrides both of the above).
    #[arg(long, default_value_t = 0.0)]
    start_turn_mean: f64,
    /// The start turn uniform on 0..=min(this, MAX_TURNS - 2), if
    /// positive (overrides the above).
    #[arg(long, default_value_t = 0)]
    start_turn_max: u32,
    /// Openings played from the start for D turns, D geometric on 1, 2, ... with this median, if positive
    /// (overrides the above; user 2026-11-12: boards as deep as real games reach, less crowded than near the cap).
    #[arg(long, default_value_t = 0.0)]
    open_turns_median: f64,
    /// With --open-turns-median, if positive: D centred there instead (user 2026-11-12), D = median +- G, G
    /// geometric on 0, 1, ... with this median, the sign a coin flip (redrawn outside 1..=MAX_TURNS - 2).
    #[arg(long, default_value_t = 0.0)]
    open_turns_spread: f64,
    /// With --open-turns-median: this fraction of games starts at the start position itself (depth 0; user
    /// 2026-11-13: keep non-trivial mass at 0 beside the median).
    #[arg(long, default_value_t = 0.0)]
    open_turns_zero_frac: f64,
    /// With --open-turns-median: the opening's end position gets L turns left before the cap (its counter set to
    /// MAX_TURNS - L, keeping the side to move's parity), L geometric on 1, 2, ... with this median, independent of
    /// how deep the board is (positions are defined by turns left, not turns elapsed).
    #[arg(long, default_value_t = 0.0)]
    turns_left_median: f64,
    /// Every game's start position (after its opening, depth 0 too) gets d extra dollars for one side, d uniform
    /// on -J..=J (user 2026-11-14: randomize opening money differences so the nets learn to price them).
    #[arg(long, default_value_t = 0)]
    open_money_jitter: u16,
    /// Tier-1 value targets from final game results (user 2026-11-14) instead of search values; games in play
    /// at the stop are finished. Not with --stepwise, --anchor or --keep-tree.
    #[arg(long)]
    t1_final: bool,
    /// Drain all in-flight games to terminal once --secs / --target-t1 / --target-t2 hits
    /// (no new games started), so 100% of recorded full turns get exact `outcome_code`.
    /// Works cleanly with --keep-tree and --pcr-prob.
    #[arg(long)]
    drain_games: bool,
    /// Zero-drain cross-gen game carryover (`MCAR` v1): load paused games from PATH (if present)
    /// at startup and atomically save paused in-flight games to PATH on success (shorthand for
    /// setting both --carryover-in and --carryover-out). Mutually exclusive with --drain-games.
    #[arg(long)]
    carryover: Option<PathBuf>,
    /// Load paused cross-gen games from this `MCAR` file before popping from --pool (overrides --carryover).
    #[arg(long)]
    carryover_in: Option<PathBuf>,
    /// Atomically save paused in-flight games to this `MCAR` file on success (overrides --carryover).
    #[arg(long)]
    carryover_out: Option<PathBuf>,
    /// Optional MVAR output path for per-step variation harvesting (default off).
    #[arg(long)]
    var_out: Option<PathBuf>,
    /// Base expected random variations harvested per turn (beyond the chosen move).
    #[arg(long, default_value_t = 1.0)]
    var_per_turn: f32,
    /// Early-turn variation multiplier (`post_turn <= 10`, tapering linearly to 1.0 over 10..=15).
    #[arg(long, default_value_t = 2.5)]
    var_early_mult: f32,
    /// Probability a harvested random variation is drawn from Tier-1 root visits (vs Tier-2 lattice sinks).
    #[arg(long, default_value_t = 0.5)]
    var_t1_prob: f32,
    /// Temperature for Tier-1 variation sampling (`noisy_pick` on root visits).
    #[arg(long, default_value_t = 1.0)]
    var_t1_temp: f64,
    /// Softmax temperature for Tier-2 variation sampling (`softmax(sink_logp / var_t2_temp)`).
    #[arg(long, default_value_t = 1.0)]
    var_t2_temp: f64,
    /// Dirichlet alpha mixed into T1 and T2 variation sampling.
    #[arg(long, default_value_t = 0.3)]
    var_dir_alpha: f64,
    /// Dirichlet noise fraction mixed into T1 and T2 variation sampling.
    #[arg(long, default_value_t = 0.25)]
    var_dir_frac: f64,
    /// Omit the chosen move (`source=0`) from harvested variations.
    #[arg(long)]
    var_no_chosen: bool,
    /// Half the games start at turn 1 (one turn shorter), so turns left does not reveal the seat (user 2026-11-14).
    #[arg(long)]
    random_start_parity: bool,
    /// Root widenings (a new turn's first value) do not count toward --n1 (user 2026-11-14); with --pw-alpha 0
    /// --pw-c K (and --pw-c-deep/--pw-alpha-deep below) the root takes K turns, then spends --n1 visits on them.
    #[arg(long)]
    free_root_widen: bool,
    /// No new root turn once it could not overtake the most visited one with the visits left (`t1x ews=1`; `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    early_widen_stop: Option<bool>,
    /// Deep policy games beside the value games, batched together (GenConfig::deep_workers): extra workers,
    /// games each, visits per turn, tier-1 backup p; they keep the played subtree and write under out/deep/.
    #[arg(long, default_value_t = 0)]
    deep_workers: usize,
    #[arg(long, default_value_t = 1)]
    deep_games: usize,
    #[arg(long, default_value_t = 32000)]
    deep_n1: u32,
    #[arg(long, default_value_t = 16.0)]
    deep_backup_p: f64,
    /// Deep games' tier-2 back-fill (GenConfig::deep_t2_backfill): at most this many records a turn, in
    /// out/deep/t2b/, each record's n its share of the root's tier-1 visits (0 = none).
    #[arg(long, default_value_t = 0)]
    deep_t2_backfill: u32,
    /// Even openings (if positive): each opening commitment drawn with
    /// weight exp(-|v - 0.5| / this), v the net's value right after it.
    #[arg(long, default_value_t = 0.0)]
    even_open_tau: f64,
    /// With --even-open-tau: drop an opening whose last commitment's
    /// value is further than this from 0.5 (0: keep all).
    #[arg(long, default_value_t = 0.0)]
    even_open_tol: f64,
    /// Self-play seconds (0: no limit; then --target-t1 stops it).
    #[arg(long, default_value_t = 60.0)]
    secs: f64,
    #[arg(long, default_value_t = 0)]
    target_t2: u64,
    /// Stop self-play after this many tier-1 records (0: no limit).
    #[arg(long, default_value_t = 0)]
    target_t1: u64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Check every offered option's witness on the spot instead of
    /// deferring the exact search to the child's expansion.
    #[arg(long)]
    no_lazy_witness: bool,
    /// For lattice nets: execution provider and runners (the CUDA EP
    /// computed the one-graph export wrongly for some shapes; use trt).
    #[arg(long, default_value = "trt")]
    lattice_ep: String,
    #[arg(long)]
    lattice_sessions: Option<usize>,
    /// Lattice nets on TensorRT: replay CUDA graphs, one per call-size
    /// bucket (`s*`-era default `true`; `--cuda-graph false` or `--legacy-defaults` to disable).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    cuda_graph: Option<bool>,
    /// Lattice nets: cache tier-2 expansions across lattices, up to this
    /// many MB (`s*`-era default `1024`, 0: off). Exact: a hit returns the outputs the net gave.
    #[arg(long)]
    t2_cache_mb: Option<usize>,
    #[arg(long, default_value_t = 20000)]
    chunk_records: usize,
    /// Also record non-root tier-1 turns with at least this many visits
    /// as tier-1 value targets (`s*`-era default `16`, 0 = roots only).
    #[arg(long)]
    t1_min_visits: Option<u32>,
    /// Tier-2 records back-filled from each searched turn's tier-1
    /// search, at most this many a turn, in t2b/ (`GenConfig::t2_backfill`; `s*`-era default `0`).
    #[arg(long)]
    t2_backfill: Option<u32>,
    /// Stepwise self-play's harvest of tier-2 records with at least this
    /// many tier-1 visits below them, in t2h/ (`GenConfig::harvest_min`; 0 = off).
    #[arg(long, default_value_t = 0)]
    harvest_min: u32,
    /// The harvest's value: max over turns with at least this many visits (`GenConfig::harvest_turn_min`).
    #[arg(long, default_value_t = 16)]
    harvest_turn_min: u32,
    /// Harvested records keep kid targets (`GenConfig::harvest_kids`; default: node values only).
    #[arg(long)]
    harvest_kids: bool,
    /// Harvested records keep kid visits as prior targets whatever the kid-target mode (`GenConfig::harvest_prior`).
    #[arg(long)]
    harvest_prior: bool,
    /// Harvested tier-2 records as tier 2's own: min widenings, max initial values, one count per turn (`GenConfig::harvest_t2like`).
    #[arg(long)]
    harvest_t2like: bool,
    /// With --harvest-t2like: count tier-2 descents (sink returns) instead of turns (`GenConfig::harvest_t2desc`).
    #[arg(long)]
    harvest_t2desc: bool,
    /// With --harvest-t2like: also every exhausted lattice node (all completions below known), whatever its count (`GenConfig::harvest_exhausted`).
    #[arg(long)]
    harvest_exhausted: bool,
    /// Harvested kid targets: every harvested node target also trains its parents' matching kid outputs, given at least this many of its turns with --harvest-turn-min visits; 1 = the node rule (`GenConfig::harvest_kid_turns`; 0 = off).
    #[arg(long, default_value_t = 0)]
    harvest_kid_turns: u32,
    /// With --harvest-kid-turns: also every implicit parent of each harvested node (`GenConfig::harvest_implicit`).
    #[arg(long)]
    harvest_implicit: bool,
    /// Keep the played turn's tier-1 search for the next turn (`GenConfig::keep_tree`).
    #[arg(long)]
    keep_tree: bool,
    /// Protect the top-K root children by visit count from cold interior lattice compaction (`s*`-era default `4`, 0 = off).
    #[arg(long)]
    keep_tree_protect_top: Option<usize>,
    /// Stepwise: every tier-1 node is a tier-1 record once, with its final statistics, when it leaves the search (`GenConfig::harvest_t1`).
    #[arg(long)]
    harvest_t1: bool,
    /// Tier-1 record targets under the consistent shrinkage, n0:kappa:est_min (`GenConfig::target_shrink`; the search keeps its backup).
    #[arg(long, default_value = "")]
    target_shrink: String,
    /// Tier-1 record targets: max over children with at least this many visits (`GenConfig::t1_turn_min`; 0 = the search's value).
    #[arg(long, default_value_t = 0)]
    t1_turn_min: u32,
    /// Stepwise kid visit floor and equal-budget kid targets in t2k/ (`GenConfig::kid_floor`; 0 = off).
    #[arg(long, default_value_t = 0)]
    kid_floor: u32,
    /// Also record tier-2 nodes, and their kids with at least this many
    /// visits, as tier-1 value targets on partial-turn views (0 = none).
    #[arg(long, default_value_t = 0)]
    view_min_visits: u32,
    /// Tier-2 records from the tier-1 search (each kid's targets: the
    /// visits and mean value of the tier-1 turns containing it) instead
    /// of the walk.
    #[arg(long)]
    t2_from_t1: bool,
    /// Distill the evaluator into tier 2: expansions become the tier-2
    /// records (child values as value targets, a per-cell softmax of
    /// them at this temperature as prior targets; 0 = off).
    #[arg(long, default_value_t = 0.0)]
    distill_tau: f64,
    /// The share of expansions recorded when distilling.
    #[arg(long, default_value_t = 0.25)]
    distill_frac: f64,
    /// Self-distillation: the share of the nodes on the path to each
    /// chosen turn recorded from completions (0 = off; then the other
    /// tier-2 record modes apply).
    #[arg(long, default_value_t = 0.0)]
    sd_frac: f64,
    /// Self-distillation: descents per kid.
    #[arg(long, default_value_t = 1)]
    sd_descents: u32,
    /// Self-distillation: temperature of the per-cell softmax priors.
    #[arg(long, default_value_t = 0.02)]
    sd_tau: f64,
    /// The separate tier-2 phase (overrides the other tier-2 record
    /// modes): self-play queues each node on the path to each chosen turn
    /// with this probability, and after --secs each queued node gets a
    /// tier-2 search of its own rooted there, from scratch, ending at
    /// complete turns valued by tier 1 (`s*`-era default `1.0`, 0 = off).
    #[arg(long)]
    rooted_frac: Option<f64>,
    /// Tier-2 phase: descents per node (`s*`-era default `0`: only `--rooted-min` / stage caps).
    #[arg(long)]
    rooted_n: Option<u32>,
    /// Tier-2 phase: minimum descents per live kid (`s*`-era default `10`).
    #[arg(long)]
    rooted_min: Option<u32>,
    /// Skip all-forced nodes in `path_to_filtered` and skip 1-choice forced kids in `advance_rooted` (`RootedParams::skip_forced`; `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    rooted_skip_forced: Option<bool>,
    /// Stage-adaptive `--rooted-min` overrides (`s*`-era defaults `12`/`8`/`6`, 0 = fall back to `--rooted-min`).
    #[arg(long)]
    rooted_min_fates: Option<u32>,
    #[arg(long)]
    rooted_min_moves: Option<u32>,
    #[arg(long)]
    rooted_min_spawns: Option<u32>,
    /// Stage-adaptive max total descents per rooted node (`s*`-era defaults `384`/`512`/`640`, 0 = uncapped).
    #[arg(long)]
    rooted_cap_fates: Option<u32>,
    #[arg(long)]
    rooted_cap_moves: Option<u32>,
    #[arg(long)]
    rooted_cap_spawns: Option<u32>,
    /// Per-rooted-search lattice node ceiling (`s*`-era default `10240`, 0 = env/default `LATTICE_ROOTED_NODES_MAX`).
    #[arg(long)]
    rooted_nodes_max: Option<usize>,
    /// Debias `Stage::Spawns` `skip` (`choice == 0`) max returns via matched-sample-size U-statistic (`RootedParams::spawn_debias`; `s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    rooted_spawn_debias: Option<bool>,
    /// Tier-2 phase: prior targets = per-cell softmax of the kids' best
    /// complete turns at this temperature (0: their shares of the turns
    /// found).
    #[arg(long, default_value_t = 0.02)]
    rooted_tau: f64,
    /// Rooted searches (tier-2 phase and anchors) also write their
    /// records with MEAN targets (each kid's value the mean of the
    /// complete turns below it, not the best) to t2m/, for the learner's
    /// --t2-sub t2m.
    #[arg(long)]
    rooted_mean_too: bool,
    /// With --rooted-mean-too: weight the complete turns each rooted
    /// search reached by softmax(energy / this) (the tier-2 net's energy
    /// for the turn, each distinct turn once) instead of every descent
    /// equally, for the kids' values and counts and the node's value
    /// (0 = off; needs a lattice-view net with an energy output).
    #[arg(long, default_value_t = 0.0)]
    rooted_energy_temp: f64,
    /// Tier-2 phase: seconds (`s*`-era default `0.0` = no limit when `--rooted-per-t1 > 0`).
    #[arg(long)]
    rooted_secs: Option<f64>,
    /// Tier-2 phase: search this many nodes per tier-1 record (`s*`-era default `3.0`, 0: the whole queue).
    #[arg(long)]
    rooted_per_t1: Option<f64>,
    /// Searches per worker at a time in the rooted tier-2 phase (`s*`-era default `12`).
    #[arg(long)]
    rooted_tasks: Option<usize>,
    /// Variant tier-2 records (`GenConfig::rooted_keep`; 0 = off): with --rooted-n 1024 and 512, t2/ holds today's
    /// 512-descent records, t2x/ the best 512 of 1024 by static value.
    #[arg(long, default_value_t = 0)]
    rooted_keep: u32,
    /// With --rooted-keep: a tier-1 search of this many visits over each rooted node's found turns (t2y/, t2r/ + ranks).
    #[arg(long, default_value_t = 0)]
    rank_visits: u32,
    /// With --rank-visits: also t2v/ (best by visits, then value) and t2l<i>/ (best by value - c sqrt(N)/(1+n) for each --rank-lcb-c).
    #[arg(long)]
    rank_orders: bool,
    #[arg(long, value_delimiter = ',', default_value = "0.02,0.05")]
    rank_lcb_c: Vec<f64>,
    /// A tier-1 --cdf head (cdf.bin): also write the rooted records in t2c/ with k-th birth CDF targets (.kth side files).
    #[arg(long, default_value = "")]
    kth_cdf: String,
    /// With --kth-cdf: a kid's turns are only those of the descents started through it (with --rooted-min D and
    /// --rooted-n 0: every kid judged on D descents of its own, not on the prior-guided rest).
    #[arg(long)]
    kth_own: bool,
    /// Rooted T2 descents in flight per search (`s*`-era default `24`).
    #[arg(long)]
    rooted_inflight: Option<usize>,
    /// Rooted T2 expansion budget per search (`s*`-era default `10240`).
    #[arg(long)]
    rooted_budget: Option<u32>,
    /// The walk's descents select on the lattice's accumulated statistics
    /// (the tier-1 search's included) instead of a fresh per-ply search.
    #[arg(long)]
    walk_accumulated: bool,
    /// Value turn starts (complete turns, tier-1 nodes) with this steps
    /// value net instead of the lattice net's tier 1; tier 2 still
    /// expands from --onnx.
    #[arg(long)]
    sink_values: Option<String>,
    /// The walk's descents in flight per game (default: --inflight). With
    /// n2 descents per ply all in flight at once, their virtual losses
    /// spread them by prior order before any value comes back.
    #[arg(long)]
    walk_inflight: Option<usize>,
    /// Walk records count the complete turns containing each kid (the
    /// marginals) instead of each descent's first step.
    #[arg(long)]
    walk_marginal: bool,
    /// Walk records with completed-Q targets (Gumbel-style policy
    /// improvement over edge statistics at each locked node).
    #[arg(long)]
    walk_cq: bool,
    /// Records in the lattice view (original position plus decisions,
    /// per-kind output slots) and energy records (t1e/).
    #[arg(long)]
    lview: bool,
    /// Interior tier-1 turns with at least this many visits also write
    /// energy groups (`s*`-era default `0`: the root's only).
    #[arg(long)]
    energy_min_visits: Option<u32>,
    /// Tier-2 records also carry the old (steps) view of root and node
    /// (`.old` side files), for training against an old-view teacher.
    #[arg(long)]
    teacher_view: bool,
    /// Groups of games per worker taking turns, so a worker advances one
    /// group while another's net call is in flight (1 = no overlap).
    #[arg(long, default_value_t = 2)]
    pipeline: usize,
    /// Openings played up front, all at once (batched), before the
    /// searches start; searches play theirs inline once these run out.
    #[arg(long, default_value_t = 768)]
    openings: usize,
    /// Threads for the opening phase (0 = all hardware threads).
    #[arg(long, default_value_t = 0)]
    open_workers: usize,
    /// A saved opening pool: games start from it (oldest first), the
    /// rest is written back, and `--openings` is ignored.
    #[arg(long)]
    pool: Option<PathBuf>,
    /// Refill the pool to this many openings and stop (no searches).
    #[arg(long, default_value_t = 0)]
    refill_to: usize,
    /// Probability (`0.0..=1.0`, default `0.0`) that newly started games sample a random
    /// symmetric graveyard map instead of the default static map.
    #[arg(long, default_value_t = 0.0)]
    random_map_frac: f64,
    /// Conditional probability (`0.0..=1.0`, default `0.0`) that a randomly generated map
    /// includes water tiles (requires `--random-map-frac > 0`).
    #[arg(long, default_value_t = 0.0)]
    water_frac: f64,
    /// Probability (`0.0..=1.0`, default `0.0`) that newly started games draw uniformly from
    /// the 10 standard 10×10 maps instead of random/default maps.
    #[arg(long, default_value_t = 0.0)]
    std_map_frac: f64,
    /// Enable arbitrary 24-slot variable rosters (`arb24`): sample rosters via `--roster-mix`,
    /// write compact `MLRS`/`MSTA`/`MLA2`/`MLAE` chunks, and stamp `ARB24` in `--out`.
    #[arg(long)]
    arb_roster: bool,
    /// Comma-separated `kind:weight` mix for `--arb-roster` self-play
    /// (default `"techline_var:0.45,random:0.40,classic:0.10,asym4:0.05"`).
    #[arg(long, default_value = DEFAULT_ROSTER_MIX)]
    roster_mix: String,
    /// Comma-separated `regime:weight` Necromancer sampling mix
    /// (default `"basic:1"`; Track 2 balanced preset: `"basic:0.25,arcane:0.15,sym_specialist:0.20,asym:0.40"`).
    #[arg(long, default_value = DEFAULT_NECRO_MIX)]
    necro_mix: String,
    /// Enable board-reset advanced Necromancer selection (`s*`-era default `true`, legacy `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    adv_necro_sel: Option<bool>,
    /// Probability (`0.0..=1.0`, default `0.0`) of starting directly on a fresh post-reset
    /// `Stage::PickNecro` board with `open_turns = 0`.
    #[arg(long, default_value_t = 0.0)]
    necro_pick_start_prob: f64,
    /// Probability (`0.0..=1.0`) of sampling artificial `necros_used` subsets on advanced-Necro
    /// starts (defaults to `0.5` when `--adv-necro-sel` is enabled, else `0.0`).
    #[arg(long)]
    necro_used_sample_prob: Option<f64>,
    /// Spell Era wave (`0` = off / legacy v1 `s36`, `1..=6` = Waves 1..=6 + v2 binary records; `6` = Full 46 `s50/k104/d20`).
    #[arg(long, default_value_t = 0)]
    spells_wave: u8,
    /// Paired-CRN PIMC root determinization count `K` for Spell Era self-play & rooted T2 (`s*`-era default `4` when `--spells-wave >= 1`).
    #[arg(long)]
    spells_det_k: Option<usize>,
    /// Opt-in rooted T2 determinization count override (`0` = inherit `--spells-det-k`; `1` = single-world; `>= 2` = `K` paired-CRN worlds).
    #[arg(long, default_value_t = 0)]
    rooted_det_k: usize,
    /// Ply-1 PW chance widening coefficient (`s*`-era default `2.0` when `--spells-wave >= 1`; `0.0` = legacy fixed-K).
    #[arg(long)]
    c_ch1: Option<f32>,
    /// Ply-1 PW chance widening exponent (`s*`-era default `0.5`).
    #[arg(long)]
    alpha_ch1: Option<f32>,
    /// Ply >= 2 PW chance widening coefficient (`s*`-era default `1.0` when `--spells-wave >= 1`).
    #[arg(long)]
    c_ch: Option<f32>,
    /// Ply >= 2 PW chance widening exponent (`s*`-era default `0.5`).
    #[arg(long)]
    alpha_ch: Option<f32>,
    /// Enable flag-gated cross-turn public-state merging at Hero's turn starts (`chm=1`, `s*`-era default `true` when `--spells-wave >= 1`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    chance_merge: Option<bool>,
    /// Ply-1 PW chance Visit-1 multi-draw probe count (`chik`, default `1` = off).
    #[arg(long, default_value_t = 1)]
    pw_init_k: u16,
    /// Ply >= 2 PW chance Visit-1 multi-draw probe count (`chik2`, default `1` = off).
    #[arg(long, default_value_t = 1)]
    pw_init_k_deep: u16,
    /// Enable zero-SAT `Stage::CardSettlement` sibling mutant (`smut=1`, `s*`-era default `true` when `--spells-wave >= 1`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    spell_settle_mutant: Option<bool>,
    /// Enable zero-SAT `Stage::EndDurations` target-mutant (`emut=1`, default `false`).
    #[arg(long, default_value_t = false)]
    end_dur_mutant: bool,
    /// Track B1: Bounded top-4 spell-tail `CorePool` bypass cap `B` (`stbc=B`, `s*`-era default `2` when `--spells-wave >= 1`).
    #[arg(long)]
    spell_tail_bypass_cap: Option<u32>,
    /// Track B2: Minimal unified any-substage ancestor mutant under `spells_enabled` (`amut=1`, `s*`-era default `true` when `--spells-wave >= 1`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    amut: Option<bool>,
    /// Track A5 (Phase 1a): Write multi-ply T1 joint-stage (`EndDurations` + diagnostic
    /// `CardSettlement`) telemetry records to non-trained `t2j/` and log `done_n>=2` vs
    /// `ply2_n>=2` summary stats (default `false`; strictly 0 change to live `t2/`).
    #[arg(long, default_value_t = false)]
    t1_joint_telemetry: bool,
    /// Track A5 (Phase 1b): Switch live `t2/` `CardSettlement` harvest from legacy
    /// `mean=false` (`kbest`) + `done_n>=2` to `mean=true` + `ply2_n>=2` searched-world Q +
    /// Empirical-Bayes policy shrinkage (default `false`).
    #[arg(long, default_value_t = false)]
    t1_cs_ply2_eb: bool,
    /// Track A5: Empirical-Bayes shrinkage pseudocount `n0` (`s*`-era default `8.0`).
    #[arg(long)]
    t1_cs_eb_n0: Option<f64>,
    /// Track B3a (Phase 3a): Harvest multi-ply `Stage::EndDurations` T2 records (`ply2_n>=2`,
    /// `mean=true`, EB shrinkage `t1_cs_eb_n0` on `wt` only) from T1 directly into live `t2/`
    /// (`s*`-era default `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    t1_ed_to_t2: Option<bool>,
    /// Track B3a (Phase 3a): Exclude `Stage::EndDurations` from 1-ply rooted T2 candidate
    /// collection (`rooted_q`, mirroring `Stage::CardSettlement` exclusion; default `false`).
    #[arg(long, default_value_t = false)]
    rooted_exclude_ed: bool,
    /// Generaling-only fast auxiliary harvest (`--generaling --gen-only-data`): skip `t1/`, `t2/`,
    /// `t1e/` and the entire Rooted T2 phase, emit only `gen_t1/` (`MLG1`), `gen_t2/` (`MLG2`),
    /// `board_ebm/` (`MLBD`) + `GEN_ONLY_DATA` marker, and stop on `MLG1 >= target_t1`.
    #[arg(long, default_value_t = false)]
    gen_only_data: bool,
    /// Optional override for Stage-1 Ply-1 Money Menu screening visits (`TwoStageConfig::menu_visits`;
    /// default scales cleanly with `n1` via `(n1 / 2).clamp(16, 64)`).
    #[arg(long)]
    menu_visits: Option<u32>,
    /// Concurrent active games pipelined per OS worker thread in `--generaling` self-play
    /// (`1..=4`, default `3`).
    #[arg(long)]
    gen_concurrent: Option<usize>,
    #[command(flatten)]
    gen_cli: GeneralingCliArgs,
}

/// Parsed prefix overrides from a lattice / generaling player spec string.
struct ParsedLatticeSpec<'a> {
    spec: &'a str,
    params: T1Params,
    t2temp: Option<f32>,
    t2vtau: Option<f32>,
    secs: f64,
    tscdf: Option<f32>,
    t1x_keys: Vec<String>,
}

/// Parse optional `board10_spells` lattice-player prefix spec (`legacy:`, `t2temp=`,
/// `t2vprior=`, `secs=`, `pw=`, `rorder:`, `quick:`, `noquick:`, `quicks=`, `quickp:`,
/// `noquickp:`, `shadowq:`, `ts:`, `ts=`, `tscdf:`, `energy:`, `t1x=`, `vprior=`).
///
/// Defaults to [`T1Params::s_era_default`] unless `legacy_defaults` is true or the spec
/// starts with `legacy:`. Every explicit prefix overrides only its own field(s).
fn parse_lattice_spec_params(spec: &str, legacy_defaults: bool) -> Result<ParsedLatticeSpec<'_>> {
    let (spec, ignore_spells) = match spec.strip_prefix("nospells:") {
        Some(s) => (s, true),
        None => (spec, false),
    };
    let (spec, use_legacy) = match spec.strip_prefix("legacy:") {
        Some(s) => (s, true),
        None => (spec, legacy_defaults),
    };
    let (spec, t2temp) = match spec.strip_prefix("t2temp=").and_then(|r| r.split_once(':')) {
        Some((t, s)) => (s, Some(t.parse::<f32>()?)),
        None => (spec, None),
    };
    let (spec, t2vtau) = match spec.strip_prefix("t2vprior=").and_then(|r| r.split_once(':')) {
        Some((t, s)) => (s, Some(t.parse::<f32>()?)),
        None => (spec, None),
    };
    let (spec, secs) = match spec.strip_prefix("secs=").and_then(|r| r.split_once(':')) {
        Some((t, s)) => (s, t.parse::<f64>()?),
        None => (spec, 0.0),
    };
    let (spec, pw) = match spec.strip_prefix("pw=").and_then(|r| r.split_once(':')) {
        Some((t, s)) => {
            let (c, a) = t
                .split_once([',', '/'])
                .ok_or_else(|| anyhow!("pw=<c>,<alpha>"))?;
            (s, Some((c.parse::<f32>()?, a.parse::<f32>()?)))
        }
        None => (spec, None),
    };
    let (spec, random_order) = match spec.strip_prefix("rorder:") {
        Some(s) => (s, Some(true)),
        None => (spec, None),
    };
    let (spec, quick_override) = if let Some(s) = spec.strip_prefix("noquick:") {
        (s, Some((false, Some(false))))
    } else if let Some(s) = spec.strip_prefix("quick:") {
        (s, Some((true, None)))
    } else {
        (spec, None)
    };
    let (spec, quick_stages) =
        match spec.strip_prefix("quicks=").and_then(|r| r.split_once(':')) {
            Some((st, r)) => (r, Some(stage_mask(st)?)),
            None => (spec, None),
        };
    let (spec, quickp_override) = if let Some(s) = spec.strip_prefix("noquickp:") {
        (s, Some((None, false)))
    } else if let Some(s) = spec.strip_prefix("quickp:") {
        (s, Some((Some(true), true)))
    } else {
        (spec, None)
    };
    let (spec, shadow_quick) = match spec.strip_prefix("shadowq:") {
        Some(s) => (s, Some(true)),
        None => (spec, None),
    };
    let (spec, ts) = if let Some(r) = spec.strip_prefix("ts:") {
        (r, Some(Vec::new()))
    } else if let Some((t, r)) = spec.strip_prefix("ts=").and_then(|r| r.split_once(':')) {
        (
            r,
            Some(
                t.split('/')
                    .map(|x| x.parse::<f32>())
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        )
    } else {
        (spec, None)
    };
    let (spec, tscdf) = if let Some(r) = spec.strip_prefix("tscdf:") {
        (r, Some(1.0f32))
    } else if let Some((t, r)) = spec.strip_prefix("tscdf=").and_then(|r| r.split_once(':')) {
        (r, Some(t.parse::<f32>()?))
    } else {
        (spec, None)
    };
    let (spec, energy) = match spec.strip_prefix("energy:") {
        Some(s) => (s, Some(true)),
        None => (spec, None),
    };
    let (spec, t1x) = match spec.strip_prefix("t1x=").and_then(|r| r.split_once(':')) {
        Some((x, r)) => (r, parse_t1x_pairs(x)?),
        None => (spec, Vec::new()),
    };
    let (spec, vtau) = match spec.strip_prefix("vprior=").and_then(|r| r.split_once(':')) {
        Some((t, s)) => (s, Some(t.parse::<f32>()?)),
        None => (spec, None),
    };
    let mut params = if use_legacy {
        T1Params::default()
    } else {
        T1Params::s_era_default()
    };
    if let Some((c, a)) = pw {
        params.pw_c = c;
        params.pw_alpha = a;
    }
    if let Some(ro) = random_order {
        params.random_order = ro;
    }
    if let Some((q, qp)) = quick_override {
        params.quick = q;
        if let Some(qpv) = qp {
            params.quick_visited_plain = qpv;
        }
    }
    if let Some(qs) = quick_stages {
        params.quick = true;
        params.quick_stages = qs;
    }
    if let Some((q_opt, qpv)) = quickp_override {
        if let Some(q) = q_opt {
            params.quick = q;
        }
        params.quick_visited_plain = qpv;
    }
    if let Some(sq) = shadow_quick {
        params.shadow_quick = sq;
    }
    if let Some(v) = ts {
        params.ts = true;
        if let Some(&x) = v.first() {
            params.ts_beta = x;
        }
        if let Some(&x) = v.get(1) {
            params.ts_min_children = x as u32;
        }
        if let Some(&x) = v.get(2) {
            params.ts_a = x;
        }
        if let Some(&x) = v.get(3) {
            params.ts_b = x;
        }
        if let Some(&x) = v.get(4) {
            params.ts_drift = x;
        }
        if let Some(&x) = v.get(5) {
            params.ts_floor_c = x;
        }
        if let Some(&x) = v.get(6) {
            params.ts_select_only = x != 0.0;
        }
    }
    if let Some(en) = energy {
        params.energy_prior = en;
    }
    let t1x_keys: Vec<String> = t1x.iter().map(|(k, _)| k.clone()).collect();
    apply_t1x(&mut params, &t1x)?;
    if let Some(vt) = vtau {
        params.value_prior_tau = vt;
    }
    if ignore_spells {
        params.ignore_spells = true;
    }
    Ok(ParsedLatticeSpec {
        spec,
        params,
        t2temp,
        t2vtau,
        secs,
        tscdf,
        t1x_keys,
    })
}

/// Apply global match-level spell CLI overrides on top of parsed per-seat [`T1Params`],
/// letting explicit per-seat `t1x=` keys take precedence over global CLI flags.
#[allow(clippy::too_many_arguments)]
fn apply_match_spell_cli_overrides(
    params: &mut T1Params,
    t1x_keys: &[String],
    c_ch1: Option<f32>,
    alpha_ch1: Option<f32>,
    c_ch: Option<f32>,
    alpha_ch: Option<f32>,
    chance_merge: bool,
    pw_init_k: Option<u16>,
    pw_init_k_deep: Option<u16>,
    spell_settle_mutant: bool,
    end_dur_mutant: bool,
    spell_tail_bypass_cap: u32,
    amut: bool,
) {
    let has_key = |k: &str| t1x_keys.iter().any(|x| x == k);
    if let Some(v) = c_ch1 {
        if !has_key("cch1") {
            params.c_ch1 = v;
            if let Some(a) = alpha_ch1 {
                if !has_key("ach1") {
                    params.alpha_ch1 = a;
                }
            }
        }
    } else if let Some(a) = alpha_ch1 {
        if !has_key("ach1") {
            params.alpha_ch1 = a;
        }
    }
    if let Some(v) = c_ch {
        if !has_key("cch") {
            params.c_ch = v;
            if let Some(a) = alpha_ch {
                if !has_key("ach2") && !has_key("ach") {
                    params.alpha_ch = a;
                }
            }
        }
    } else if let Some(a) = alpha_ch {
        if !has_key("ach2") && !has_key("ach") {
            params.alpha_ch = a;
        }
    }
    if chance_merge && !has_key("chm") {
        params.chance_merge = true;
    }
    if let Some(v) = pw_init_k {
        if !has_key("chik") {
            params.pw_init_k = v.max(1);
        }
    }
    if let Some(v) = pw_init_k_deep {
        if !has_key("chik2") {
            params.pw_init_k_deep = v.max(1);
        }
    }
    if spell_settle_mutant && !has_key("smut") {
        params.spell_settle_mutant = true;
    }
    if end_dur_mutant && !has_key("emut") {
        params.end_dur_mutant = true;
    }
    if spell_tail_bypass_cap > 0 && !has_key("stbc") {
        params.spell_tail_bypass_cap = spell_tail_bypass_cap;
    }
    if amut && !has_key("amut") {
        params.amut = true;
    }
}

/// Parse optional `board10_spells` lattice-player prefix spec for `lattice-match --generaling`,
/// returning `(net_dir_or_dummy, params, t2temp, t2vtau)`.
/// Defaults to [`T1Params::s_era_default`] unless `legacy:` prefix is present.
#[cfg(test)]
fn parse_generaling_spec(spec: &str) -> Result<(&str, T1Params, Option<f32>, Option<f32>)> {
    let parsed = parse_lattice_spec_params(spec, false)?;
    Ok((parsed.spec, parsed.params, parsed.t2temp, parsed.t2vtau))
}

/// Anything else is a steps spec, passed through.
fn lattice_play(spec: &str, n1: u32, inflight: usize) -> Result<(String, Option<LatticePlay>)> {
    let (name, play, _meta, _keys) = lattice_play_with_meta_mode(spec, n1, inflight, false)?;
    Ok((name, play))
}

fn lattice_play_with_keys(
    spec: &str,
    n1: u32,
    inflight: usize,
    legacy_defaults: bool,
) -> Result<(String, Option<LatticePlay>, Vec<String>)> {
    let (name, play, _meta, keys) =
        lattice_play_with_meta_mode(spec, n1, inflight, legacy_defaults)?;
    Ok((name, play, keys))
}

fn lattice_play_with_meta_mode(
    spec: &str,
    n1: u32,
    inflight: usize,
    legacy_defaults: bool,
) -> Result<(String, Option<LatticePlay>, Option<NetMeta>, Vec<String>)> {
    let (name, play, meta, _gen_eval, keys) =
        lattice_play_with_gen_eval(spec, n1, inflight, legacy_defaults, "trt", true, None, None)?;
    Ok((name, play, meta, keys))
}

#[allow(clippy::too_many_arguments)]
fn lattice_play_with_gen_eval(
    spec: &str,
    n1: u32,
    inflight: usize,
    legacy_defaults: bool,
    ep: &str,
    fp16: bool,
    gen_net: Option<&Path>,
    ebm_net: Option<&Path>,
) -> Result<(
    String,
    Option<LatticePlay>,
    Option<NetMeta>,
    Option<Arc<dyn GeneralingEval>>,
    Vec<String>,
)> {
    // `bridge:<steps net>`: the lattice search on a steps value net (tier-1
    // values, tier-2 child values on partial turns, uniform priors).
    if let Some(net) = spec.strip_prefix("bridge:") {
        let eval: Arc<dyn LatticeEval> = Arc::new(StepsBridge {
            eval: load_step_eval_runners(net, ep, 1)?,
        });
        let play = LatticePlay {
            eval,
            n1,
            inflight,
            params: T1Params::default(),
            secs: 0.0,
            cheap: None,
        };
        return Ok((net.to_string(), Some(play), None, None, Vec::new()));
    }
    let parsed = parse_lattice_spec_params(spec, legacy_defaults)?;
    let spec = parsed.spec;
    let mut params = parsed.params;
    let t2temp = parsed.t2temp;
    let t2vtau = parsed.t2vtau;
    let secs = parsed.secs;
    let tscdf = parsed.tscdf;
    let t1x_keys = parsed.t1x_keys;
    // `cheap=<tau1>@<n8 file>:<lattice dir>`: the cheap two-tier search (cheap.rs): an nnue8 walk as tier 2, tier-1
    // priors softmax(turn values / tau1), the lattice dir's net for tier-1 values only.
    // `cheapg=`: the same, every new turn valued by the GPU at its widening.
    let (spec, cheapg) = match spec.strip_prefix("cheapg=") {
        Some(r) => (r, true),
        None => (spec, false),
    };
    let spec_c = if cheapg {
        format!("cheap={spec}")
    } else {
        spec.to_string()
    };
    let spec = spec_c.as_str();
    let (spec, cheap) = match spec.strip_prefix("cheap=").and_then(|r| r.split_once(':')) {
        Some((x, r)) => {
            let (t, f) = x
                .split_once('@')
                .ok_or_else(|| anyhow!("cheap=<tau1>@<file>"))?;
            let net = Arc::new(Net8::load(Path::new(f))?);
            let mut c = CheapCfg::new(net);
            // a trunk-conditioned NNUE: its head beside it
            let hp = Path::new(f).with_file_name("n8head.bin");
            if hp.exists() {
                c.head = Some(Arc::new(TrunkHead::load(&hp)?));
            }
            // `<tau1>/<ratio>`: equal-time tier 2 (walk time = ratio x GPU time); more options as
            // `<tau1>,r=<ratio>,k=<pool k>,c2=..,t2=..,c1=..,fpu=..,tries=..`
            let mut it = t.split(',');
            let t = it.next().unwrap_or("0.05");
            let (t, ratio) = match t.split_once('/') {
                Some((t, r)) => (t, Some(r.parse::<f32>()?)),
                None => (t, None),
            };
            c.tau1 = t.parse::<f32>()?;
            c.t2_ratio = ratio;
            for kv in it {
                let (k, v) = kv
                    .split_once('=')
                    .ok_or_else(|| anyhow!("cheap option {kv}: want key=value"))?;
                c.set_opt(k, v)?;
            }
            c.gpu_widen |= cheapg;
            (r, Some(c))
        }
        None => (spec, None),
    };
    // `t2nnue=<tau>@<file>:<lattice dir>`: tier 2 from a CPU NNUE (t2nnue.rs), priors values / tau.
    let (spec, t2nnue) = match spec.strip_prefix("t2nnue=").and_then(|r| r.split_once(':')) {
        Some((x, r)) => {
            let (t, f) = x
                .split_once('@')
                .ok_or_else(|| anyhow!("t2nnue=<tau>@<file>"))?;
            (r, Some((t.parse::<f32>()?, Arc::new(T2Nnue::load(Path::new(f))?))))
        }
        None => (spec, None),
    };
    // `t2r=<stages>@<n8.bin>:`: tier-2 expansions of the listed stages (f, m, s) from the CPU NNUE, the rest on the
    // GPU (t2route.rs; the self-play side is LATTICE_NNUE).
    let (spec, t2r) = match spec.strip_prefix("t2r=").and_then(|r| r.split_once(':')) {
        Some((x, r)) => {
            let (st, f) = x
                .split_once('@')
                .ok_or_else(|| anyhow!("t2r=<stages>@<n8.bin>"))?;
            (r, Some(Arc::new(T2Route::new(Path::new(f), st)?)))
        }
        None => (spec, None),
    };
    let dir = Path::new(spec);
    if !dir.join("tier1.onnx").is_file()
        && !(dir.join("tier1_board.onnx").is_file() && dir.join("tier1_world_head.onnx").is_file())
    {
        return Ok((spec.to_string(), None, None, None, t1x_keys));
    }
    // LATTICE_SESSIONS: runner sessions for matches and tools (lattice-gen has --lattice-sessions).
    let sessions = env_var("LATTICE_SESSIONS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let use_fp16 = fp16 && !ep.eq_ignore_ascii_case("cpu");
    let mut ev = OrtLatticeEval::load(dir, ep, use_fp16, sessions)?;
    ev.set_t2_prior(t2temp, t2vtau);
    if let Some(gp) = gen_net {
        ev.load_gen_core_override(gp)?;
    }
    if let Some(ep_path) = ebm_net {
        ev.load_board_ebm_override(ep_path)?;
    }
    let meta = NetMeta::from_ort_eval(dir, &ev);
    let ort_arc = Arc::new(ev);
    let gen_eval: Option<Arc<dyn GeneralingEval>> = if meta.has_gen_core {
        Some(ort_arc.clone())
    } else {
        None
    };
    let eval: Arc<dyn LatticeEval> = match t2nnue {
        Some((tau, nnue)) => Arc::new(NnueSplit {
            gpu: ort_arc,
            nnue,
            tau,
        }),
        None => ort_arc,
    };
    let eval: Arc<dyn LatticeEval> = match t2r {
        Some(route) => Arc::new(RoutedEval { gpu: eval, route }),
        None => eval,
    };
    if let Some(k0) = tscdf {
        params.ts = true;
        params.ts_k0 = k0;
        params.ts_cdf = Some(Arc::new(CdfHead::load(&dir.join("cdf.bin"))?));
    }
    let cheap = cheap.map(|mut c| {
        c.pw_c = params.pw_c;
        c.pw_alpha = params.pw_alpha;
        c
    });
    let play = LatticePlay {
        eval,
        n1,
        inflight,
        params,
        secs,
        cheap,
    };
    Ok((
        dir.join("value_sparse.onnx").to_string_lossy().into_owned(),
        Some(play),
        Some(meta),
        gen_eval,
        t1x_keys,
    ))
}

/// Self-play-only GPU micro-batching pipe/gather defaults applied automatically by
/// `lattice-gen` (unless `--legacy-defaults` is passed or an env var is explicitly set).
/// Kept isolated from `lattice-match` / `steps-match` so low-concurrency eval gates retain
/// their fast standalone defaults without requiring shell `env -u` wrappers.
const SELFPLAY_BATCHING_ENV_DEFAULTS: &[(&str, &str)] = &[
    ("LATTICE_PIPE_MIN", "128"),
    ("LATTICE_PIPE_CAP_US", "10000"),
    ("LATTICE_PIPE_SINGLE_US", "1500"),
    ("LATTICE_T2_IDLE_US", "6000"),
    ("LATTICE_T2_IDLE_MIN", "96"),
    ("LATTICE_T1_GATHER_US", "10000"),
    ("LATTICE_T1_VAL_CACHE", "1"),
    ("LATTICE_T1_EPOCH_US", "80000"),
    ("LATTICE_T1_TRUNKS", "1"),
    ("LATTICE_T1_ALL", "1"),
    ("LATTICE_T1_MIN", "100000"),
    ("LATTICE_T1_WAIT_US", "150000"),
    ("LATTICE_T1_HOLD_IDLE", "1"),
];

fn apply_selfplay_batching_env_defaults() {
    for &(k, v) in SELFPLAY_BATCHING_ENV_DEFAULTS {
        if env_var_os(k).is_none() {
            env_set_var(k, v);
        }
    }
}

/// Resolve runtime `(lattice_sessions, cuda_graph)` for [`LatticeGenArgs`] (`s*`-era defaults:
/// `2` sessions + `cuda_graph = true`; `--legacy-defaults`: `1` session + `cuda_graph = false`).
fn resolve_lattice_gen_runtime(lg: &LatticeGenArgs) -> (usize, bool) {
    let sessions = lg
        .lattice_sessions
        .or_else(|| env_var("LATTICE_SESSIONS").ok().and_then(|v| v.parse().ok()))
        .unwrap_or(if lg.legacy_defaults { 1 } else { 2 })
        .max(1);
    let cuda_graph = lg.cuda_graph.unwrap_or(!lg.legacy_defaults);
    (sessions, cuda_graph)
}

/// Resolve [`LatticeGenArgs`] into `(GenConfig, t2_cache_mb)`.
///
/// Defaults to [`GenConfig::s_era_default`] (`S_ERA_T2_CACHE_MB = 1024`) unless
/// `--legacy-defaults` is passed, with any explicit CLI flag overriding its field on top.
fn resolve_lattice_gen_config(lg: &LatticeGenArgs) -> Result<(GenConfig, usize)> {
    ensure!(
        (1..=(B_MAX as u8)).contains(&lg.gen_cli.num_boards),
        "lattice-gen: --num-boards must be in 1..={B_MAX}, got {}",
        lg.gen_cli.num_boards
    );
    let base = if lg.legacy_defaults {
        GenConfig::default()
    } else {
        GenConfig::s_era_default()
    };
    let points_to_win = lg.points_to_win.unwrap_or(base.points_to_win);
    ensure!(
        points_to_win >= 1,
        "--points-to-win must be >= 1, got {points_to_win}"
    );
    ensure!(
        lg.spells_wave <= MAX_SPELLS_WAVE,
        "lattice-gen: --spells-wave must be in 0..={MAX_SPELLS_WAVE}, got {}",
        lg.spells_wave
    );
    let ev_mode = parse_ev_mode(&lg.gen_cli.ev_mode)?;
    let mp_probs = match lg.mp_probs.as_deref() {
        Some(spec) if spec.is_empty() || spec.eq_ignore_ascii_case("none") => Vec::new(),
        Some(spec) => parse_mp_probs(spec)?,
        None => {
            if lg.points_to_win.is_some() {
                Vec::new()
            } else {
                base.mp_probs.clone()
            }
        }
    };
    let roster_mix = if lg.arb_roster {
        parse_roster_mix(&lg.roster_mix)?
    } else {
        Vec::new()
    };
    let necro_mix = parse_necro_mix(&lg.necro_mix)?;
    let t2_cache_mb = lg
        .t2_cache_mb
        .unwrap_or(if lg.legacy_defaults { 0 } else { S_ERA_T2_CACHE_MB });
    let inflight = lg.inflight.unwrap_or(base.inflight1);
    let keep_tree_protect_top = lg
        .keep_tree_protect_top
        .unwrap_or(base.keep_tree_protect_top);
    let spells_on = lg.spells_wave >= 1;
    let adv_necro_sel = lg.adv_necro_sel.unwrap_or(base.adv_necro_sel);
    let decided_n1 = lg.decided_n1.unwrap_or(if lg.legacy_defaults {
        0
    } else {
        lg.n1.saturating_mul(3) / 10
    });
    let target_shrink = if lg.target_shrink.is_empty() {
        None
    } else {
        let f: Vec<&str> = lg.target_shrink.split(':').collect();
        ensure!(f.len() == 3, "--target-shrink n0:kappa:est_min");
        Some((f[0].parse()?, f[1].parse()?, f[2].parse()?))
    };
    let cfg = GenConfig {
        out: PathBuf::from(&lg.out),
        workers: lg.workers.unwrap_or(base.workers),
        games: lg.games.unwrap_or_else(|| {
            if lg.gen_cli.generaling && (lg.target_t1 > 0 || lg.secs > 0.0) {
                0
            } else {
                base.games
            }
        }),
        n1: lg.n1,
        inflight1: inflight,
        t1: T1Params {
            c_puct: lg.c1.unwrap_or(base.t1.c_puct),
            pw_c: lg.pw_c.unwrap_or(base.t1.pw_c),
            pw_alpha: lg.pw_alpha.unwrap_or(base.t1.pw_alpha),
            backup_p: lg.backup_p.unwrap_or(base.t1.backup_p),
            backup_p_deep: lg.backup_p_deep,
            widen_option: lg.widen_option,
            widen_weight: lg.widen_weight,
            frac_visits: lg.frac_visits,
            frac_temp: lg.frac_temp,
            mutant_p: lg.mutant_p.unwrap_or(base.t1.mutant_p),
            mutant_fast: lg.mutant_fast.unwrap_or(base.t1.mutant_fast),
            mutant_cap: lg.mutant_cap,
            mutant_guide_temp: lg.mutant_guide_temp.unwrap_or(base.t1.mutant_guide_temp),
            var_priors_skip_inherit: lg
                .var_priors_skip_inherit
                .unwrap_or(base.t1.var_priors_skip_inherit),
            mutant_p_deep: lg.mutant_p_deep.unwrap_or(base.t1.mutant_p_deep),
            mutant_warmup: lg.mutant_warmup,
            shrink_n0: lg.shrink_n0,
            shrink_kappa: lg.shrink_kappa,
            shrink_n0_deep: lg.shrink_n0_deep,
            shrink_est_min: lg.shrink_est_min,
            pw_c_deep: lg.pw_c_deep.unwrap_or(base.t1.pw_c_deep),
            pw_alpha_deep: lg.pw_alpha_deep,
            retries: lg.retries,
            c2: lg.c2,
            energy_prior: lg.energy_prior,
            energy_temp: lg.energy_temp,
            value_prior_tau: lg.value_prior_tau.unwrap_or(base.t1.value_prior_tau),
            quick: lg.quick.unwrap_or(base.t1.quick),
            quick_stages: stage_mask(&lg.quick_stages)?,
            quick_visited_plain: lg
                .quick_visited_plain
                .unwrap_or(base.t1.quick_visited_plain),
            t2_inhibit: lg.t2_inhibit,
            t2_take: lg.t2_take.unwrap_or(base.t1.t2_take),
            reuse_p: lg.reuse_p.unwrap_or(base.t1.reuse_p),
            reuse_level: lg.reuse_level.unwrap_or(base.t1.reuse_level),
            core_thompson: lg.core_thompson.unwrap_or(base.t1.core_thompson),
            ts_a: lg.ts_a.unwrap_or(base.t1.ts_a),
            ts_b: lg.ts_b.unwrap_or(base.t1.ts_b),
            fmut_followup: lg.fmut_followup,
            core_pool: lg.core_pool.unwrap_or(base.t1.core_pool),
            core_pool_c: lg.core_pool_c.unwrap_or(base.t1.core_pool_c),
            core_pool_burst: lg.core_pool_burst.unwrap_or(base.t1.core_pool_burst),
            core_pool_ew: lg.core_pool_ew.unwrap_or(base.t1.core_pool_ew),
            core_pool_ew_rel: lg.core_pool_ew_rel,
            core_pool_revisit_cap: lg.core_pool_revisit_cap,
            core_pool_max_park: lg.core_pool_max_park,
            core_pool_burst_min_revisits: lg
                .core_pool_burst_min_revisits
                .unwrap_or(base.t1.core_pool_burst_min_revisits),
            core_pool_burst_screen: lg
                .core_pool_burst_screen
                .unwrap_or(base.t1.core_pool_burst_screen),
            core_pool_deep_min: lg.core_pool_deep_min.unwrap_or(base.t1.core_pool_deep_min),
            core_pool_burst_cap: lg
                .core_pool_burst_cap
                .unwrap_or(base.t1.core_pool_burst_cap),
            core_bandit: lg.core_bandit,
            core_c: lg.core_c,
            core_pdc: lg.core_pdc,
            energy_1n: lg.energy_1n.unwrap_or(base.t1.energy_1n),
            energy_1n_core: lg.energy_1n_core.unwrap_or(base.t1.energy_1n_core),
            energy_1n_core_strict: lg
                .energy_1n_core_strict
                .unwrap_or(base.t1.energy_1n_core_strict),
            sib_reprice: lg.sib_reprice,
            sib_reprice_scale: lg.sib_reprice_scale,
            sib_reprice_nu: lg.sib_reprice_nu,
            sib_reprice_mode: lg.sib_reprice_mode,
            sib_reprice_core_min: lg.sib_reprice_core_min,
            sib_reprice_min_evidence: lg.sib_reprice_min_evidence,
            sib_reprice_beta: lg.sib_reprice_beta,
            sib_reprice_interior: lg.sib_reprice_interior,
            sib_reprice_mut: lg.sib_reprice_mut,
            sib_escape_k: lg.sib_escape_k,
            sib_escape_min: lg.sib_escape_min,
            sib_escape_const: lg.sib_escape_const,
            t2_value_prior_tau: lg.t2_value_prior_tau,
            t2_puct_temp: lg.t2_puct_temp,
            t2_puct_cool: lg.t2_puct_cool,
            t2_prior_floor: lg.t2_prior_floor.unwrap_or(base.t1.t2_prior_floor),
            t2_var_order: lg.t2_var_order,
            combat_split: lg.combat_split.unwrap_or(base.t1.combat_split),
            t2_r_synergy: lg.t2_r_synergy,
            t2_exp_credit: lg.t2_exp_credit.unwrap_or(base.t1.t2_exp_credit),
            ply_dedup: lg.ply_dedup.unwrap_or(base.t1.ply_dedup),
            kill_reuse_dead: lg.kill_reuse_dead.unwrap_or(base.t1.kill_reuse_dead),
            t2_spawn_buy_eval: lg.t2_spawn_buy_eval,
            t2_keep_taken_returns: lg
                .t2_keep_taken_returns
                .unwrap_or(base.t1.t2_keep_taken_returns),
            canon_spawns: lg.canon_spawns,
            pri_denom_cap: lg.pri_denom_cap.unwrap_or(base.t1.pri_denom_cap),
            early_widen_stop: lg.early_widen_stop.unwrap_or(base.t1.early_widen_stop),
            keep_tree_protect_top,
            pick_lcb_c: lg.pick_lcb_c,
            pick_lcb_min_n: lg.pick_lcb_min_n,
            c_ch1: if spells_on {
                lg.c_ch1.unwrap_or(base.t1.c_ch1)
            } else {
                0.0
            },
            alpha_ch1: lg.alpha_ch1.unwrap_or(base.t1.alpha_ch1),
            c_ch: if spells_on {
                lg.c_ch.unwrap_or(base.t1.c_ch)
            } else {
                0.0
            },
            alpha_ch: lg.alpha_ch.unwrap_or(base.t1.alpha_ch),
            chance_merge: spells_on && lg.chance_merge.unwrap_or(base.t1.chance_merge),
            pw_init_k: if spells_on { lg.pw_init_k.max(1) } else { 1 },
            pw_init_k_deep: if spells_on {
                lg.pw_init_k_deep.max(1)
            } else {
                1
            },
            spell_settle_mutant: spells_on
                && lg
                    .spell_settle_mutant
                    .unwrap_or(base.t1.spell_settle_mutant),
            end_dur_mutant: spells_on && lg.end_dur_mutant,
            spell_tail_bypass_cap: if spells_on {
                lg.spell_tail_bypass_cap
                    .unwrap_or(base.t1.spell_tail_bypass_cap)
            } else {
                0
            },
            amut: spells_on && lg.amut.unwrap_or(base.t1.amut),
            if_ratio: env_var("LATTICE_IFR")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0),
            if_min: env_var("LATTICE_IFM")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(16),
            ..base.t1
        },
        walk: WalkParams {
            n2: lg.n2,
            c2: lg.c2,
            temp: lg.temp2,
            dir_alpha: lg.dir2_alpha,
            dir_frac: lg.dir2_frac,
            inflight: lg.walk_inflight.unwrap_or(inflight),
            sd_descents: lg.sd_descents,
            sd_tau: lg.sd_tau,
            fresh: !lg.walk_accumulated,
            first_step: !lg.walk_marginal,
            cq: lg.walk_cq,
            ..WalkParams::default()
        },
        temp1: lg.temp1,
        temp1_min_frac: lg.temp1_min_frac,
        temp1_early: lg.phase5.temp1_early,
        temp1_early_turns: lg.phase5.temp1_early_turns,
        temp1_greedy_turn: lg.phase5.temp1_greedy_turn,
        temp1_decay: lg.explore.temp1_decay,
        root_q_temp: lg.explore.root_q_temp,
        root_q_temp_min: lg.explore.root_q_temp_min,
        root_q_decay: lg.explore.root_q_decay,
        traj_eps: lg.explore.traj_eps,
        traj_eps_temp: lg.explore.traj_eps_temp,
        mask_explore_dq: lg.explore.mask_explore_dq,
        pcr_prob: lg.pcr_prob,
        pcr_n1: lg.pcr_n1,
        pcr_fast_value: lg.pcr_fast_value,
        decided_n1,
        decided_margin: lg.decided_margin.unwrap_or(base.decided_margin),
        decided_spread: lg.decided_spread.unwrap_or(base.decided_spread),
        decided_skip_rooted: lg.decided_skip_rooted,
        decided_rooted_prob: lg
            .explore
            .decided_rooted_prob
            .unwrap_or(base.decided_rooted_prob),
        rooted_prior_floor: lg
            .explore
            .rooted_prior_floor
            .unwrap_or(base.rooted_prior_floor),
        decided_min_turn: lg.decided_min_turn.unwrap_or(base.decided_min_turn),
        turn_cap: lg.turn_cap.unwrap_or(base.turn_cap),
        points_to_win,
        mp_probs,
        decided_min_child_visits: lg
            .phase5
            .decided_min_child_visits
            .unwrap_or(base.decided_min_child_visits),
        decided_skip_quota: lg.decided_skip_quota,
        t1_early_n1: lg.t1_early_n1,
        t1_early_turns: lg.t1_early_turns,
        keep_tree_protect_top,
        latgen_core_pool_burst: lg
            .latgen_core_pool_burst
            .unwrap_or(base.latgen_core_pool_burst),
        dir1_alpha: lg.dir1_alpha,
        dir1_frac: lg.dir1_frac,
        dir1_early_turns: lg.phase5.dir1_early_turns,
        from_end_mean: lg.from_end_mean,
        from_end_median: lg.from_end_median,
        start_turn_mean: lg.start_turn_mean,
        start_turn_max: lg.start_turn_max,
        open_turns_median: lg.open_turns_median,
        open_turns_spread: lg.open_turns_spread,
        open_turns_zero_frac: lg.open_turns_zero_frac,
        turns_left_median: lg.turns_left_median,
        open_money_jitter: lg.open_money_jitter,
        t1_final: lg.t1_final,
        drain_games: lg.drain_games,
        carryover_in: lg.carryover_in.clone().or_else(|| lg.carryover.clone()),
        carryover_out: lg.carryover_out.clone().or_else(|| lg.carryover.clone()),
        var_out: lg.var_out.clone(),
        var_per_turn: lg.var_per_turn,
        var_early_mult: lg.var_early_mult,
        var_t1_prob: lg.var_t1_prob,
        var_t1_temp: lg.var_t1_temp,
        var_t2_temp: lg.var_t2_temp,
        var_dir_alpha: lg.var_dir_alpha,
        var_dir_frac: lg.var_dir_frac,
        var_no_chosen: lg.var_no_chosen,
        random_start_parity: lg.random_start_parity,
        free_root_widen: lg.free_root_widen,
        deep_workers: lg.deep_workers,
        deep_games: lg.deep_games,
        deep_n1: lg.deep_n1,
        deep_backup_p: lg.deep_backup_p,
        deep_t2_backfill: lg.deep_t2_backfill,
        deep_game: false,
        even_open_tau: lg.even_open_tau,
        even_open_tol: lg.even_open_tol,
        secs: lg.secs,
        target_t2: lg.target_t2,
        target_t1: lg.target_t1,
        seed: lg.seed,
        chunk_records: lg.chunk_records,
        t1_min_visits: lg.t1_min_visits.unwrap_or(base.t1_min_visits),
        t2_backfill: lg.t2_backfill.unwrap_or(base.t2_backfill),
        harvest_min: lg.harvest_min,
        harvest_turn_min: lg.harvest_turn_min,
        harvest_kids: lg.harvest_kids,
        harvest_prior: lg.harvest_prior,
        harvest_t2like: lg.harvest_t2like,
        harvest_t2desc: lg.harvest_t2desc,
        harvest_exhausted: lg.harvest_exhausted,
        harvest_kid_turns: lg.harvest_kid_turns,
        harvest_implicit: lg.harvest_implicit,
        keep_tree: lg.keep_tree,
        harvest_t1: lg.harvest_t1,
        target_shrink,
        kid_floor: lg.kid_floor,
        t1_turn_min: lg.t1_turn_min,
        view_min_visits: lg.view_min_visits,
        t2_from_t1: lg.t2_from_t1,
        distill_tau: lg.distill_tau,
        distill_frac: lg.distill_frac,
        sd_frac: lg.sd_frac,
        lview: lg.lview,
        energy_min_visits: lg.energy_min_visits.unwrap_or(base.energy_min_visits),
        teacher_view: lg.teacher_view,
        pipeline: lg.pipeline,
        openings: lg.openings,
        pool: if lg.from_start {
            None
        } else {
            lg.pool.clone()
        },
        refill_to: lg.refill_to,
        rooted_frac: lg.rooted_frac.unwrap_or(base.rooted_frac),
        anchor: lg.anchor,
        game_log: lg.game_log,
        game_log_t2_every: lg.game_log_t2_every,
        from_start: lg.from_start,
        random_handicap: lg.random_handicap,
        handicap_std: lg.handicap_std,
        handicap: lg.handicap,
        handicap_range: lg.phase5.handicap_range,
        open_even_bid_frac: lg
            .phase5
            .open_even_bid_frac
            .unwrap_or(base.open_even_bid_frac),
        open_even_bid_turns: lg.phase5.open_even_bid_turns,
        open_even_bid_zero_frac: lg
            .phase5
            .open_even_bid_zero_frac
            .unwrap_or(base.open_even_bid_zero_frac),
        open_even_bid_jitter_frac: lg
            .phase5
            .open_even_bid_jitter_frac
            .unwrap_or(base.open_even_bid_jitter_frac),
        even_bid_screen_max: lg
            .phase5
            .open_even_bid_max
            .unwrap_or(base.even_bid_screen_max),
        open_even_bid_min: lg
            .phase5
            .open_even_bid_min
            .unwrap_or(base.open_even_bid_min),
        open_even_bid_max: lg
            .phase5
            .open_even_bid_max
            .unwrap_or(base.open_even_bid_max),
        even_bid_screen_tol: lg.phase5.open_even_bid_tol,
        even_bid_screen_tries: lg.phase5.open_even_bid_tries,
        ramp_secs: lg.ramp_secs.unwrap_or(base.ramp_secs),
        stepwise: lg.stepwise,
        step_search: lg.step_search,
        step_n1: lg.step_n1,
        step_temp: lg.step_temp,
        step_dir_alpha: lg.step_dir_alpha,
        step_dir_frac: lg.step_dir_frac,
        step_uniform_frac: lg.step_uniform_frac,
        rooted: RootedParams {
            n: lg.rooted_n.unwrap_or(base.rooted.n),
            min_per_kid: lg.rooted_min.unwrap_or(base.rooted.min_per_kid),
            c2: lg.c2,
            inflight: lg.rooted_inflight.unwrap_or(base.rooted.inflight),
            tau: lg.rooted_tau,
            budget: lg.rooted_budget.unwrap_or(base.rooted.budget),
            mean_too: lg.rooted_mean_too,
            energy_temp: lg.rooted_energy_temp,
            skip_forced: lg.rooted_skip_forced.unwrap_or(base.rooted.skip_forced),
            min_fates: lg.rooted_min_fates.unwrap_or(base.rooted.min_fates),
            min_moves: lg.rooted_min_moves.unwrap_or(base.rooted.min_moves),
            min_spawns: lg.rooted_min_spawns.unwrap_or(base.rooted.min_spawns),
            cap_fates: lg.rooted_cap_fates.unwrap_or(base.rooted.cap_fates),
            cap_moves: lg.rooted_cap_moves.unwrap_or(base.rooted.cap_moves),
            cap_spawns: lg.rooted_cap_spawns.unwrap_or(base.rooted.cap_spawns),
            nodes_max: lg.rooted_nodes_max.unwrap_or(base.rooted.nodes_max),
            spawn_debias: lg.rooted_spawn_debias.unwrap_or(base.rooted.spawn_debias),
            cap_rotate: lg
                .explore
                .rooted_cap_rotate
                .unwrap_or(base.rooted.cap_rotate),
            ..base.rooted
        },
        rooted_secs: lg.rooted_secs.unwrap_or(base.rooted_secs),
        rooted_search_max_secs: lg.phase5.rooted_search_max_secs,
        rooted_per_t1: lg.rooted_per_t1.unwrap_or(base.rooted_per_t1),
        rooted_stage_balance: lg
            .phase5
            .rooted_stage_balance
            .unwrap_or(base.rooted_stage_balance),
        rooted_tasks: lg.rooted_tasks.unwrap_or(if lg.gen_cli.generaling {
            12
        } else {
            base.rooted_tasks
        }),
        rooted_keep: lg.rooted_keep,
        rank_visits: lg.rank_visits,
        rank_orders: lg.rank_orders,
        rank_lcb_c: lg.rank_lcb_c.clone(),
        kth_cdf: (!lg.kth_cdf.is_empty()).then(|| PathBuf::from(&lg.kth_cdf)),
        kth_own: lg.kth_own,
        random_map_frac: lg.random_map_frac,
        water_frac: lg.water_frac,
        std_map_frac: lg.std_map_frac,
        arb_roster: lg.arb_roster,
        roster_mix,
        necro_mix,
        adv_necro_sel,
        necro_pick_start_prob: lg.necro_pick_start_prob,
        necro_used_sample_prob: lg
            .necro_used_sample_prob
            .unwrap_or(if adv_necro_sel { 0.5 } else { 0.0 }),
        spells_wave: lg.spells_wave,
        spells_det_k: if spells_on {
            lg.spells_det_k.unwrap_or(base.spells_det_k).max(1)
        } else {
            1
        },
        rooted_det_k: if spells_on { lg.rooted_det_k } else { 0 },
        t1_card_settle_t2: true,
        t1_joint_telemetry: lg.t1_joint_telemetry,
        t1_cs_ply2_eb: lg.t1_cs_ply2_eb,
        t1_cs_eb_n0: lg.t1_cs_eb_n0.unwrap_or(base.t1_cs_eb_n0),
        t1_ed_to_t2: lg.t1_ed_to_t2.unwrap_or(base.t1_ed_to_t2),
        rooted_exclude_ed: lg.rooted_exclude_ed,
        end_dur_mutant: spells_on && lg.end_dur_mutant,
        generaling: lg.gen_cli.generaling,
        gen_only_data: lg.gen_only_data,
        menu_visits: lg.menu_visits,
        num_boards: lg.gen_cli.num_boards,
        ev_mode,
        split_global: lg.gen_cli.split_global,
        greedy_techline: lg.gen_cli.greedy_techline,
        ply3_ebm: lg.gen_cli.ply3_ebm,
        gen_concurrent_games: lg
            .gen_concurrent
            .unwrap_or(base.gen_concurrent_games)
            .clamp(1, 4),
        open_workers: if lg.open_workers > 0 {
            lg.open_workers
        } else {
            available_parallelism().map_or(8, |n| n.get())
        },
    };
    Ok((cfg, t2_cache_mb))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Serve {
            addr,
            model_uri,
            net_dir,
            backend,
            ep,
            fp16,
            cuda,
            search_config,
            steps_net,
            steps_secs,
            steps_heads,
            lattice_net,
            lattice_n1,
            lattice_inflight,
            lattice_http,
            spells_wave,
            spells_det_k,
            c_ch1,
            alpha_ch1,
            c_ch,
            alpha_ch,
            chance_merge,
            pw_init_k,
            pw_init_k_deep,
            spell_settle_mutant,
            end_dur_mutant,
            spell_tail_bypass_cap,
            amut,
            legacy_defaults,
            gen_cli,
        } => {
            ensure!(
                try_spell_mask_for_wave(spells_wave).is_some(),
                "serve: --spells-wave must be in 0..={MAX_SPELLS_WAVE}, got {spells_wave}"
            );
            ensure!(
                spells_det_k >= 1,
                "serve: --spells-det-k must be >= 1, got {spells_det_k}"
            );
            ensure!(
                (1..=(B_MAX as u8)).contains(&gen_cli.num_boards),
                "serve: --num-boards must be in 1..={B_MAX}, got {}",
                gen_cli.num_boards
            );
            let ev_mode = parse_ev_mode(&gen_cli.ev_mode)?;
            set_spells_wave(spells_wave);
            set_spells_det_k(spells_det_k);
            let gen_net_path = gen_cli.gen_net.clone();
            let ebm_net_path = gen_cli.ebm_net.clone();
            set_generaling_ui_config(GeneralingUiConfig {
                generaling: gen_cli.generaling,
                num_boards: gen_cli.num_boards,
                ev_mode,
                split_global: gen_cli.split_global,
                greedy_techline: gen_cli.greedy_techline,
                ply3_ebm: gen_cli.ply3_ebm,
                gen_net: gen_net_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                ebm_net: ebm_net_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                ..GeneralingUiConfig::default()
            });
            if let Some(spec) = lattice_net {
                // CUDA graphs on unless set or running CPU EP (2026-11-05: a single game is 3.3x faster with them; matches had them via
                // chunked_match.py, the UI did not)
                if !ep.eq_ignore_ascii_case("cpu") && env_var_os("LATTICE_CUDA_GRAPH").is_none() {
                    env_set_var("LATTICE_CUDA_GRAPH", "1");
                }
                LAZY_WITNESS.store(true, Relaxed);
                let (name, play, meta, gen_eval, t1x_keys) = lattice_play_with_gen_eval(
                    &spec,
                    lattice_n1,
                    lattice_inflight,
                    legacy_defaults,
                    &ep,
                    fp16,
                    gen_net_path.as_deref(),
                    ebm_net_path.as_deref(),
                )?;
                let mut play = play.ok_or_else(|| anyhow!("{spec}: not a lattice player"))?;
                apply_match_spell_cli_overrides(
                    &mut play.params,
                    &t1x_keys,
                    c_ch1,
                    alpha_ch1,
                    c_ch,
                    alpha_ch,
                    chance_merge,
                    pw_init_k,
                    pw_init_k_deep,
                    spell_settle_mutant,
                    end_dur_mutant,
                    spell_tail_bypass_cap,
                    amut,
                );
                let gen_eval: Option<Arc<dyn GeneralingEval>> = match gen_eval {
                    Some(ge) => Some(ge),
                    None if gen_cli.generaling || gen_cli.greedy_techline => {
                        Some(Arc::new(DummyGenEval {
                            enable_ebm: gen_cli.ply3_ebm,
                        }))
                    }
                    None => None,
                };
                eprintln!(
                    "net seat: lattice player {name}, ep {ep}, n1 {lattice_n1}, spells_wave {spells_wave}, spells_det_k {spells_det_k}, generaling {}, has_gen_core {}, c_ch1 {}, c_ch {}, chm {}, chik {}, chik2 {}, smut {}, emut {}, stbc {}, amut {}",
                    gen_cli.generaling,
                    meta.as_ref().is_some_and(|m| m.has_gen_core),
                    play.params.c_ch1,
                    play.params.c_ch,
                    play.params.chance_merge,
                    play.params.pw_init_k,
                    play.params.pw_init_k_deep,
                    play.params.spell_settle_mutant,
                    play.params.end_dur_mutant,
                    play.params.spell_tail_bypass_cap,
                    play.params.amut
                );
                configure_with_gen_eval(play, meta, gen_eval);
                let addr = lattice_http.clone();
                thread_spawn(move || {
                    if let Err(e) = serve_lattice_http(&addr) {
                        eprintln!("lattice panel http: {e}");
                    }
                });
            } else if let Some(spec) = steps_net {
                eprintln!("net seat: step search with {spec}, {steps_secs}s per turn, {steps_heads} heads");
                minions_engine::net_seat::configure_steps(minions_engine::net_seat::StepsSeat {
                    eval: load_step_eval(&spec, &ep)?,
                    params: minions_engine::bfs::Params { heads: steps_heads, ..Default::default() },
                    secs: steps_secs,
                    max_expansions: u64::MAX,
                });
            } else if let Some(dir) = net_dir {
                let path = search_config.ok_or_else(|| {
                    anyhow::anyhow!(
                        "--net-dir needs --search-config (the live dir's search.json), so the \
                         seat searches exactly as self-play does"
                    )
                })?;
                let (actor, sampler) =
                    minions_engine::search_config::load(std::path::Path::new(&path))?;
                let kind = minions_engine::net::BackendKind::parse(&backend, &ep, fp16, cuda)?;
                eprintln!(
                    "net seat: {dir} ({backend}/{ep}); search from {path}: {} sims, K={}, T={}, \
                     random {:.2}, forced {}",
                    actor.sims,
                    sampler.k_candidates,
                    sampler.t_steps,
                    sampler.random_fraction,
                    actor.forced_visits
                );
                minions_engine::net_seat::configure(minions_engine::net_seat::NetSeatConfig {
                    dir: std::path::PathBuf::from(&dir),
                    kind,
                    actor,
                    sampler,
                });
            } else {
                eprintln!("net seat: not configured (pass --net-dir to enable it)");
            }
            let model = RemoteModelClient::<Minions>::connect(&model_uri).await?;
            let models = std::collections::HashMap::from([("nn".to_string(), model)]);
            playground_engine_server::run::<Minions, _>(addr, models).await?;
        }
        Cmd::SelfPlay {
            addr, model_uri, ..
        } => {
            let model = RemoteModelClient::<Minions>::connect(&model_uri).await?;
            let models = std::collections::HashMap::from([("nn".to_string(), model)]);
            playground_engine_server::run::<Minions, _>(addr, models).await?;
        }
        Cmd::SelfplayLoop {
            live,
            backend,
            ep,
            fp16,
            cuda,
            concurrency,
            max_batch,
            sims,
            fast_sims,
            full_search_prob,
            candidates,
            candidates_fast,
            draws,
            draws_fast,
            t_steps,
            t_steps_fast,
            random_fraction,
            random_opening_max,
            random_opening_decay,
            min_explore_visits,
            forced_visits,
            forced_extra,
            k_forced,
            workers,
            no_energy,
            kernel_sigma,
            value_visits,
            value_backup,
            pw_chunk,
            widen_by,
            draw_retries,
            resample_every,
            resample_depth,
            resample_t,
            resample_frac,
            write_search_config,
            chunk_secs,
            max_examples,
            max_chunks,
            archive_dir,
            archive_max_gb,
            target_examples,
            seed,
        } => {
            let kind = minions_engine::net::BackendKind::parse(&backend, &ep, fp16, cuda)?;
            let actor = minions_engine::selfplay::ActorConfig {
                sims,
                fast_sims,
                full_search_prob,
                backend: kind,
                min_explore_visits,
                forced_visits,
                forced_extra,
                k_forced,
                workers,
                random_opening_max,
                random_opening_decay,
                kernel_sigma,
                value_visits,
                value_backup,
                pw_chunk,
                widen_by,
                draw_retries,
                resample_every,
                resample_max_depth: resample_depth.unwrap_or(u32::MAX),
                ..Default::default()
            };
            let sampler = minions_engine::sampler::SamplerConfig {
                t_steps,
                t_steps_fast,
                k_candidates: candidates,
                k_candidates_fast: candidates_fast,
                k_draws: draws.unwrap_or(candidates),
                k_draws_fast: draws_fast.unwrap_or(candidates_fast),
                random_fraction,
                use_energy: !no_energy,
                resample_t,
                resample_frac,
                seed,
                ..Default::default()
            };
            if write_search_config {
                std::fs::create_dir_all(&live)?;
                let path = std::path::Path::new(&live).join(minions_engine::search_config::FILE);
                minions_engine::search_config::save(&path, &actor, &sampler)?;
                println!("wrote {}", path.display());
                return Ok(());
            }
            minions_engine::selfplay::run_loop(
                &live,
                actor,
                sampler,
                concurrency,
                max_batch,
                chunk_secs,
                max_examples,
                max_chunks,
                archive_dir.map(|d| minions_engine::selfplay::Archive {
                    dir: d.into(),
                    max_bytes: (archive_max_gb * 1e9) as u64,
                }),
                target_examples,
                seed,
            )?
        }
        Cmd::EvalMatch {
            a,
            b,
            games,
            sims,
            candidates,
            t_steps,
            t_steps_b,
            candidates_b,
            sims_b,
            resample_every,
            resample_every_b,
            resample_t,
            resample_frac,
            resample_depth,
            resample_t_b,
            resample_frac_b,
            resample_depth_b,
            pw_beta,
            pw_beta_b,
            widen_by,
            widen_by_b,
            last_stage_samples,
            last_stage_samples_b,
            nnue_weights,
            no_explore,
            backend,
            ep,
            fp16,
            cuda,
            seed,
            kernel_sigma,
            kernel_sigma_b,
            value_visits,
            value_visits_b,
            value_backup,
            value_backup_b,
            render_file,
            render_games,
            record_file,
            record_search,
            resample_bias,
            resample_bias_b,
        } => {
            use minions_engine::eval::{load_seat, match_search, run_match, Seat};
            // Every game advances together, so the live count falls as games
            // finish. Padding to the full match width keeps one tensor shape
            // for the whole match instead of letting TensorRT rebuild an
            // engine each time a game ends.
            let (mut sampler, params) =
                match_search(sims, candidates, t_steps, games as usize, seed);
            sampler.resample_t = resample_t;
            sampler.resample_frac = resample_frac;
            sampler.resample_bias = resample_bias;
            // Biased unmasking only acts inside a resample, so with refinement
            // off it is a silent no-op: both seats run the identical search and
            // the match measures nothing but seat noise. Caught the hard way --
            // a 40-game run reported 22-18 having never called the code path.
            if (resample_bias || resample_bias_b.unwrap_or(false)) && resample_every == 0.0 {
                anyhow::bail!(
                    "--resample-bias needs --resample-every > 0: refinement is off, \
                     so the flag would change nothing"
                );
            }
            sampler.last_stage_samples = last_stage_samples;
            let kind = minions_engine::net::BackendKind::parse(&backend, &ep, fp16, cuda)?;
            // One evaluator per seat: it owns its scratch, and the whole point
            // of the match is that the seats differ in exactly this.
            let load_nnue = |n: usize| -> anyhow::Result<Option<minions_engine::nnue::Evaluator>> {
                if n > 1 {
                    Ok(Some(minions_engine::nnue::Evaluator::load(
                        std::path::Path::new(&nnue_weights),
                    )?))
                } else {
                    Ok(None)
                }
            };
            let sa = load_seat(
                std::path::Path::new(&a),
                &kind,
                sampler,
                load_nnue(last_stage_samples)?,
            )?;
            let tb = t_steps_b.unwrap_or(t_steps);
            let cb = candidates_b.unwrap_or(candidates);
            let sampler_b = minions_engine::sampler::SamplerConfig {
                t_steps: tb,
                t_steps_fast: tb,
                k_candidates: cb,
                k_candidates_fast: cb,
                k_draws: cb,
                k_draws_fast: cb,
                resample_t: resample_t_b.unwrap_or(resample_t),
                resample_frac: resample_frac_b.unwrap_or(resample_frac),
                resample_bias: resample_bias_b.unwrap_or(resample_bias),
                last_stage_samples: last_stage_samples_b.unwrap_or(last_stage_samples),
                ..sampler
            };
            let sb = match &b {
                Some(p) => load_seat(
                    std::path::Path::new(p),
                    &kind,
                    sampler_b,
                    load_nnue(sampler_b.last_stage_samples)?,
                )?,
                None => Seat::Greedy,
            };
            use playground_core::sampled_mcts::SampledParams;
            let params = if no_explore {
                SampledParams {
                    k_forced: 0.0,
                    min_explore_visits: 0.0,
                    forced_visits: 0,
                    forced_extra: 0,
                    fills: false,
                    ..params
                }
            } else {
                params
            };
            let pa = SampledParams {
                kernel_sigma,
                value_visits,
                value_backup,
                resample_every,
                resample_max_depth: resample_depth.unwrap_or(u32::MAX),
                pw_beta: pw_beta.unwrap_or(params.pw_beta),
                widen_by: widen_by.unwrap_or(params.widen_by),
                ..params
            };
            let pb = SampledParams {
                simulations: sims_b.unwrap_or(sims),
                kernel_sigma: kernel_sigma_b.unwrap_or(kernel_sigma),
                value_visits: value_visits_b.unwrap_or(value_visits),
                value_backup: value_backup_b.unwrap_or(value_backup),
                resample_every: resample_every_b.unwrap_or(resample_every),
                pw_beta: pw_beta_b.or(pw_beta).unwrap_or(params.pw_beta),
                widen_by: widen_by_b.or(widen_by).unwrap_or(params.widen_by),
                resample_max_depth: resample_depth_b.or(resample_depth).unwrap_or(u32::MAX),
                ..params
            };
            let rf = render_file.as_ref().map(std::path::PathBuf::from);
            let render = rf.as_deref().map(|p| (p, render_games));
            let cf = record_file.as_ref().map(std::path::PathBuf::from);
            let (score, w, l, d, margin, game_score) = run_match(
                &sa,
                &sb,
                games,
                (&pa, &pb),
                render,
                cf.as_deref(),
                record_search,
            )?;
            println!("A_wins {w} B_wins {l} draws {d}");
            println!("A_score {score:.4}");
            // Mean net-worth margin from A's seat. Reported alongside the score
            // because the score alone can be pinned at 0.5 by seat asymmetry.
            println!("A_margin {margin:.3}");
            // Mean terminal score from A's seat: the margin plus a speed term,
            // so a fast win outranks a slow one that ends on the same material.
            //
            // Deliberately *not* called `A_score` -- that name is already the
            // win rate the eval loop gates promotion on, and a second line with
            // the same key would be matched by its regex instead.
            println!("A_gamescore {game_score:.3}");
        }
        Cmd::Bench {
            live,
            backend,
            ep,
            fp16,
            cuda,
            candidates,
            t_steps,
            secs,
            sweep,
            rows,
        } => bench(
            &live, &backend, &ep, fp16, cuda, candidates, t_steps, secs, sweep, rows,
        )?,
        Cmd::DumpValidation { out, cases, seed } => dump_validation(&out, cases, seed)?,
        Cmd::Soak {
            threads,
            secs,
            no_verify,
            no_oracle,
            seed,
            out,
        } => soak::run(threads, secs, !no_verify, !no_oracle, seed, &out)?,
        Cmd::NetGame {
            live,
            sims,
            candidates,
            t_steps,
            backend,
            ep,
            fp16,
            cuda,
            seed,
            opponent,
            games,
        } => {
            use minions_engine::eval::{load_seat, match_search, Seat};
            use playground_core::sampled_mcts::search;
            use playground_core::Game;
            // Eval's search: the policy as it plays, no random candidates and
            // the most-visited turn.
            let (sampler, params) = match_search(sims, candidates, t_steps, 0, seed);
            let kind = minions_engine::net::BackendKind::parse(&backend, &ep, fp16, cuda)?;
            let seat = load_seat(std::path::Path::new(&live), &kind, sampler, None)?;
            // Second seat: the net again, or the heuristic. Yellow is the net.
            let foe = match opponent.as_str() {
                "greedy" => Seat::Greedy,
                "net" => load_seat(std::path::Path::new(&live), &kind, sampler, None)?,
                path => load_seat(std::path::Path::new(path), &kind, sampler, None)?,
            };
            for g in 0..games.max(1) {
                // Alternate colours between games. Minions is not symmetric — the
                // second player is paid START_MONEY_SECOND — so watching one seat
                // only would show half the policy's habits.
                let a_yellow = g % 2 == 0;
                println!(
                    "\n===== game {} of {games}  ({} is yellow) =====",
                    g + 1,
                    if a_yellow { "A" } else { "B" }
                );
                let mut params = params;
                params.seed = seed ^ ((g as u64) << 24);
                let mut state = Minions::initial_state();
                println!("{}", state.render());
                let mut turn = 0u32;
                while !Minions::outcome(&state).is_terminal() {
                    // Yellow (side 0) is the net; the opponent takes blue.
                    let actor = if (state.side == 0) == a_yellow {
                        &seat
                    } else {
                        &foe
                    };
                    let spec = match actor {
                        Seat::Net(m) => {
                            let r = search::<minions_engine::turn::MinionsTurns, _>(
                                &**m,
                                state.clone(),
                                &params,
                                turn,
                            )?;
                            r.candidates
                                .get(r.chosen)
                                .map(|(s, _)| *s)
                                .unwrap_or_default()
                        }
                        Seat::Greedy => minions_engine::turn::TurnSpec::from_play(&state, |st| {
                            if Minions::outcome(st).is_terminal() {
                                return None;
                            }
                            Some(<Minions as playground_core::Solver>::choose_move(st).best_move)
                        }),
                    };
                    let r = minions_engine::turn::realize(&state, &spec);
                    state = r.next;
                    turn += 1;
                    let nw = [
                        minions_engine::game::net_worth(&state, 0),
                        minions_engine::game::net_worth(&state, 1),
                    ];
                    println!(
                        "turn {turn}  gold {:?}  net worth {nw:?}  actions {}",
                        state.money,
                        r.actions.len()
                    );
                    println!("{}", state.render());
                }
                println!(
                    "outcome: {:?} after {} turns",
                    Minions::outcome(&state),
                    state.turn
                );
            }
        }
        Cmd::BenchBind {
            live,
            ep,
            fp16,
            rows,
            steps,
            reps,
        } => {
            let dir = std::path::Path::new(&live);
            let cache = dir.join("trt_cache");
            minions_engine::ort_net::bench_binding(
                dir,
                &ep,
                fp16,
                cache.to_str().unwrap(),
                rows,
                steps,
                reps,
            )?;
        }
        Cmd::GreedyGame { games, verbose } => greedy_games(games, verbose),
        Cmd::GenPositions {
            out,
            count,
            mean,
            stdev,
            max_turns,
            shard_size,
            threads,
            seed,
        } => {
            minions_engine::genpos::generate(
                &out,
                minions_engine::genpos::GenConfig {
                    count,
                    mean,
                    stdev,
                    max_turns,
                    shard_size,
                    threads,
                    seed,
                },
            )?;
        }
        Cmd::NnueBench { active, reps } => minions_engine::nnue::bench_sweep(active, reps),
        Cmd::LatticeSpeed { net, n1, inflight, positions, seed, secs: tsecs } => {
            use rand::SeedableRng;
            // A bare net dir gets vprior=100 (the cycle's); a spec with
            // prefixes (pw=, quick:, ...) is taken as it is.
            let spec = if net.contains(':') { net.clone() } else { format!("vprior=100:{net}") };
            let (_, lat) = lattice_play(&spec, n1, 1)?;
            let lp = lat.ok_or_else(|| anyhow::anyhow!("{net}: not a lattice net dir"))?;
            let ks: Vec<usize> = inflight.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>()?;
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
            let mut pos = Vec::new();
            for n in [2u32, 8, 14] {
                for _ in 0..positions {
                    pos.push(minions_engine::stepsp::sampled_opening(n, 3, lp.eval.as_ref(), &mut rng)?);
                }
            }
            // Seconds for --n1 visits, or with --secs the visits in that time;
            // the profile (per in-flight value, summed over searches): wall s,
            // net s, prepare/stats/child s, net calls, expansion rows, value
            // rows, visits, widenings.
            let prof = std::cell::RefCell::new(vec![[0f64; 12]; ks.len()]);
            let run = |s: &minions_engine::game::MinionsState, k: usize, salt: u64, i: usize| -> anyhow::Result<f64> {
                use std::sync::atomic::Ordering::Relaxed;
                let start = minions_engine::steps::StepState::begin(s, salt);
                let mut t = minions_engine::tier1::Tier1::new(start, lp.params.clone());
                minions_engine::tally::flush();
                let p0: Vec<u64> = minions_engine::lattice::PROF.iter().map(|x| x.load(Relaxed)).collect();
                let t0 = std::time::Instant::now();
                let (out, visits) = if tsecs > 0.0 {
                    let dl = t0 + std::time::Duration::from_secs_f64(tsecs);
                    let v = t.run_until(lp.eval.as_ref(), u32::MAX, k, Some(dl))?;
                    (f64::from(v), f64::from(v))
                } else {
                    t.run_inflight(lp.eval.as_ref(), n1, k)?;
                    (t0.elapsed().as_secs_f64(), f64::from(n1))
                };
                let wall = t0.elapsed().as_secs_f64();
                minions_engine::tally::flush();
                let pd: Vec<f64> = minions_engine::lattice::PROF.iter().zip(&p0).map(|(x, a)| (x.load(Relaxed) - a) as f64 * 1e-9).collect();
                let st = &t.stats;
                let row = [wall, st.eval_ns as f64 * 1e-9, pd[0], pd[1], pd[2], st.eval_calls as f64, st.expand_rows as f64, st.value_rows as f64, visits, st.widenings as f64, st.t2_descents as f64, st.t2_repeats as f64];
                for (a, b) in prof.borrow_mut()[i].iter_mut().zip(row) {
                    *a += b;
                }
                Ok(out)
            };
            run(&pos[0], 32, 0, 0)?; // engine warm-up
            prof.borrow_mut()[0] = [0f64; 12];
            let mut secs = vec![0f64; ks.len()];
            let order: Vec<usize> = (0..ks.len()).chain((0..ks.len()).rev()).collect();
            for (r, &i) in order.iter().enumerate() {
                for (j, s) in pos.iter().enumerate() {
                    secs[i] += run(s, ks[i], (r * 1000 + j) as u64, i)?;
                }
            }
            let searches = 2.0 * pos.len() as f64;
            println!("time breakdown (share of wall): net, CPU in lattice prepare (options + witnesses) / stats scans / child creation, other CPU; per tier-1 visit: tier-2 expansions, net calls");
            for (i, k) in ks.iter().enumerate() {
                let p = prof.borrow()[i];
                let w = p[0].max(1e-9);
                println!(
                    "  in flight {k:>4}: net {:3.0}%  prepare {:3.0}%  stats {:3.0}%  child {:3.0}%  other {:3.0}%;  {:.1} expansions + {:.2} values per visit, {:.2} net calls per visit ({:.0} rows/call), {:.2} widenings per visit, {:.2} tier-2 descents per widening ({:.2} repeats)",
                    100.0 * p[1] / w, 100.0 * p[2] / w, 100.0 * p[3] / w, 100.0 * p[4] / w,
                    100.0 * (w - p[1] - p[2] - p[3] - p[4]) / w,
                    p[6] / p[8].max(1.0), p[7] / p[8].max(1.0), p[5] / p[8].max(1.0), (p[6] + p[7]) / p[5].max(1.0), p[9] / p[8].max(1.0), p[10] / p[9].max(1.0), p[11] / p[9].max(1.0)
                );
            }
            if tsecs > 0.0 {
                println!("tier-1 visits in {tsecs} s, {} positions, each in flight up and back down:", pos.len());
                for (i, k) in ks.iter().enumerate() {
                    let v = secs[i] / searches;
                    println!("  in flight {k:>4}: {v:7.0} visits, x{:.1} vs {}", secs[i] / secs[0], ks[0]);
                }
                return Ok(());
            }
            if let Some(r) = minions_engine::lattice::shadow_report() {
                println!("{r}");
            }
            println!("tier-1 search speed, {n1} visits, {} positions, each in flight up and back down:", pos.len());
            for (i, k) in ks.iter().enumerate() {
                let per = secs[i] / searches;
                println!("  in flight {k:>4}: {per:6.2} s per search, {:7.0} visits/s, x{:.1} vs {}", f64::from(n1) / per, secs[0] / secs[i], ks[0]);
            }
        }
        Cmd::MoneyProbe { net, positions, opening_turns, handicap, seed, ep, turns_left } => {
            let (vspec, lat) = lattice_play(&net, 1, 1)?;
            let lat = lat.ok_or_else(|| anyhow!("{net}: not a lattice net dir"))?;
            let use_steps = env::var("MONEY_PROBE_STEPS").is_ok_and(|x| x == "1");
            let value = resolve_step_eval(&vspec, &ep, 1, !use_steps)?;
            money_probe(value.as_ref(), lat.eval.as_ref(), positions, opening_turns, handicap, seed, turns_left)?;
        }
        Cmd::SearchTree { net, pool, index, swings, n1, inflight, top, top2, seed } => {
            let (_, lp) = lattice_play(&net, n1, inflight)?;
            let lp = lp.ok_or_else(|| anyhow::anyhow!("--net: not a lattice net"))?;
            let all = minions_engine::latgen::load_pool(std::path::Path::new(&pool))?;
            let base = all.get(index).ok_or_else(|| anyhow::anyhow!("{pool}: no entry {index}"))?.real_base();
            for x in swings.split(',') {
                let x: i16 = x.trim().parse()?;
                println!("=== swing {x:+} (dollars to blue)");
                let s = minions_engine::stepsp::with_money_bid(&base, x);
                minions_engine::stepsp::print_search_tree(&s, &lp, seed, top, top2)?;
                println!();
            }
        }
        Cmd::FilterOpenings { net, pool, out, n1, inflight, tol, count, threads } => {
            let (_, lp) = lattice_play(&net, n1, inflight)?;
            let lp = lp.ok_or_else(|| anyhow::anyhow!("--net: not a lattice net"))?;
            let all = minions_engine::latgen::load_pool(std::path::Path::new(&pool))?;
            let mut seen = std::collections::HashSet::new();
            let uniq: Vec<_> = all
                .into_iter()
                .filter(|s| seen.insert(<minions_engine::game::Minions as playground_core::game::Game>::encode_state(&s.real_base())))
                .collect();
            eprintln!("filter-openings: {} unique openings", uniq.len());
            let next = std::sync::atomic::AtomicUsize::new(0);
            let kept: std::sync::Mutex<Vec<(usize, minions_engine::steps::StepState, f64)>> = std::sync::Mutex::new(Vec::new());
            let done = std::sync::atomic::AtomicBool::new(false);
            std::thread::scope(|sc| {
                for _ in 0..threads.max(1) {
                    sc.spawn(|| loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= uniq.len() || done.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        let s = uniq[i].clone();
                        let mut t = minions_engine::tier1::Tier1::new(s.clone(), lp.params.clone());
                        if t.run_inflight(lp.eval.as_ref(), lp.n1, lp.inflight).is_err() {
                            continue;
                        }
                        let v = t.root_value();
                        if (v - 0.5).abs() <= f64::from(tol) {
                            let mut k = kept.lock().unwrap();
                            k.push((i, s, v));
                            if k.len() >= count {
                                done.store(true, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                    });
                }
            });
            let mut k = kept.into_inner().unwrap();
            k.sort_by_key(|x| x.0);
            k.truncate(count);
            let vs: Vec<f64> = k.iter().map(|x| x.2).collect();
            let m = vs.iter().sum::<f64>() / vs.len().max(1) as f64;
            eprintln!("filter-openings: kept {} of {} tried (searched value mean {m:.3})", k.len(), next.load(std::sync::atomic::Ordering::Relaxed).min(uniq.len()));
            let states: Vec<_> = k.into_iter().map(|x| x.1).collect();
            minions_engine::latgen::save_pool(std::path::Path::new(&out), &states)?;
        }
        Cmd::DeepPositions { run, out } => {
            let dir = std::path::Path::new(&run);
            let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("deep.json"))?)?;
            let pos = minions_engine::latgen::load_pool(&dir.join(meta["positions"].as_str().unwrap_or("../positions.bin")))?;
            minions_engine::pickbench::dump_root_positions(dir, &pos, meta["seed"].as_u64().unwrap_or(1), std::path::Path::new(&out))?;
        }
        Cmd::DeepStates { run, out, threads, net } => {
            minions_engine::steps::LAZY_WITNESS.store(true, std::sync::atomic::Ordering::Relaxed);
            let dir = std::path::Path::new(&run);
            let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("deep.json"))?)?;
            let spec = format!("{}:{}", meta["spec"].as_str().unwrap_or("pw=16/0.5:vprior=100"), net.as_deref().unwrap_or(meta["net"].as_str().unwrap_or_default()));
            let (_, lat) = lattice_play(&spec, 800, 8)?;
            let lp = lat.ok_or_else(|| anyhow::anyhow!("{spec}: not a lattice player"))?;
            let pos = minions_engine::latgen::load_pool(&dir.join(meta["positions"].as_str().unwrap_or("../positions.bin")))?;
            minions_engine::pickbench::dump_root_states(dir, &pos, meta["seed"].as_u64().unwrap_or(1), lp.eval.as_ref(), std::path::Path::new(&out), threads)?;
        }
        Cmd::Nnue8Bench { l1, feats, add, sub, secs } => {
            use minions_engine::nnue8::{bench, detect, Isa};
            let best = detect();
            for isa in [Isa::Scalar, Isa::Avx2, Isa::Vnni] {
                if isa == Isa::Vnni && best != Isa::Vnni {
                    continue;
                }
                let (r, _) = bench(l1, feats, 32, add, sub, secs, isa);
                println!("L1 {l1}, +{add}/-{sub} rows per child, {isa:?}: {:.2}M evals/s/thread ({:.0} ns each)", r / 1e6, 1e9 / r);
            }
        }
        Cmd::T2nnueCheck { nnue, cases } => {
            let net = minions_engine::t2nnue::T2Nnue::load(std::path::Path::new(&nnue))?;
            let (mut ek, mut en, mut n) = (0f32, 0f32, 0usize);
            for line in std::fs::read_to_string(&cases)?.lines() {
                let c: serde_json::Value = serde_json::from_str(line)?;
                let act: Vec<u16> = c["act"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u16).collect();
                let mut sc = [0f32; minions_engine::steps::N_SCALARS];
                for (i, x) in c["sc"].as_array().unwrap().iter().enumerate() {
                    sc[i] = x.as_f64().unwrap() as f32;
                }
                let kids: Vec<(u8, u8)> = c["kids"].as_array().unwrap().iter().map(|k| (k[0].as_u64().unwrap() as u8, k[1].as_u64().unwrap() as u8)).collect();
                let tr: Option<Vec<f32>> = c.get("trunk").and_then(|t| t.as_array()).map(|t| t.iter().map(|x| x.as_f64().unwrap() as f32).collect());
                let (vs, v) = net.eval_features(&act, &sc, &kids, tr.as_deref());
                for (a, b) in vs.iter().zip(c["values"].as_array().unwrap()) {
                    ek = ek.max((a - b.as_f64().unwrap() as f32).abs());
                }
                en = en.max((v - c["value"].as_f64().unwrap() as f32).abs());
                n += 1;
            }
            println!("{n} cases: max |kid value error| {ek:.2e}, max |node value error| {en:.2e}");
        }
        Cmd::TurnCompare { positions, first, count, a, b, reference, n1_a, n1_b, n1_ref, b_from, inflight, inflight_a, threads, seed } => {
            let mut bmap: std::collections::HashMap<u64, serde_json::Value> = Default::default();
            if let Some(f) = &b_from {
                for l in std::fs::read_to_string(f)?.lines() {
                    let v: serde_json::Value = serde_json::from_str(l)?;
                    if v["b_next"].is_string() {
                        bmap.insert(v["pos"].as_u64().unwrap_or(u64::MAX), v);
                    }
                }
                eprintln!("{} B rows from {f}", bmap.len());
            }
            use minions_engine::stepsp::lattice_turn_logged;
            let pos = minions_engine::latgen::load_pool(std::path::Path::new(&positions))?;
            let tmp = std::env::temp_dir().join(format!("turn_compare_{}.jsonl", std::process::id()));
            minions_engine::stepsp::set_match_log(&tmp)?;
            let pa = lattice_play(&a, n1_a, inflight_a.unwrap_or(inflight))?.1.ok_or_else(|| anyhow::anyhow!("--a is not a lattice player"))?;
            let pb = lattice_play(&b, n1_b, inflight)?.1.ok_or_else(|| anyhow::anyhow!("--b is not a lattice player"))?;
            let pr = lattice_play(&reference, n1_ref, inflight)?.1.ok_or_else(|| anyhow::anyhow!("--reference is not a lattice player"))?;
            let idx: Vec<usize> = (first..(first + count).min(pos.len())).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            let value_of = |real: &minions_engine::game::MinionsState, salt: u64| -> anyhow::Result<f32> {
                // the reference's value of `real` for the side that just moved
                let s = minions_engine::steps::StepState::begin(real, salt);
                if s.is_terminal() {
                    return Ok(1.0 - s.terminal_value());
                }
                let (_, log) = lattice_turn_logged(real, &pr, salt)?;
                // a necromancer kill: the mover wins outright
                let v = log.and_then(|l| if l["necro_kill"].as_bool() == Some(true) { Some(1.0) } else { l["value"].as_f64() }).unwrap_or(f64::NAN) as f32;
                Ok(1.0 - v)
            };
            std::thread::scope(|sc| {
                for _ in 0..threads.max(1) {
                    sc.spawn(|| loop {
                        let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if j >= idx.len() {
                            return;
                        }
                        let i = idx[j];
                        let real = pos[i].real_base();
                        let salt = seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        let r = (|| -> anyhow::Result<serde_json::Value> {
                            use playground_core::Game;
                            let (na, la) = lattice_turn_logged(&real, &pa, salt)?;
                            let ha = minions_engine::game::Minions::encode_state(&na).iter().map(|b| format!("{b:02x}")).collect::<String>();
                            let (hb, lb, vb_known) = match bmap.get(&(i as u64)) {
                                Some(r) => (r["b_next"].as_str().unwrap().to_string(), Some(serde_json::json!({"secs": r["b_secs"], "value": r["b_value"]})), r["vb"].as_f64().map(|v| v as f32)),
                                None => {
                                    let (nb, lb) = lattice_turn_logged(&real, &pb, salt)?;
                                    (minions_engine::game::Minions::encode_state(&nb).iter().map(|b| format!("{b:02x}")).collect::<String>(), lb, None)
                                }
                            };
                            let same = ha == hb;
                            let va = value_of(&na, salt)?;
                            let vb = match vb_known {
                                Some(v) => v,
                                None if same => va,
                                None => {
                                    let bytes: Vec<u8> = (0..hb.len()).step_by(2).map(|k| u8::from_str_radix(&hb[k..k + 2], 16).unwrap()).collect();
                                    value_of(&minions_engine::game::Minions::decode_state(&bytes)?, salt)?
                                }
                            };
                            Ok(serde_json::json!({"pos": i, "va": va, "vb": vb, "same": same, "b_next": hb,
                                "a_secs": la.as_ref().and_then(|l| l["secs"].as_f64()), "b_secs": lb.as_ref().and_then(|l| l["secs"].as_f64()),
                                "a_value": la.as_ref().and_then(|l| l["value"].as_f64()), "b_value": lb.as_ref().and_then(|l| l["value"].as_f64()),
                                "a_log": la.as_ref().map(|l| { let mut l = l.clone(); if let Some(o) = l.as_object_mut() { o.remove("cands"); o.remove("played"); } l })}))
                        })();
                        match r {
                            Ok(v) => println!("{v}"),
                            Err(e) => eprintln!("position {i}: {e}"),
                        }
                    });
                }
            });
        }
        Cmd::N8Check { net, cases } => {
            use minions_engine::nnue8::{detect, Acc, Isa, Net8};
            let n = Net8::load(std::path::Path::new(&net))?;
            let hp = std::path::Path::new(&net).with_file_name("n8head.bin");
            let head = if hp.exists() { Some(minions_engine::nnue8::TrunkHead::load(&hp)?) } else { None };
            let mut sc = n.scratch();
            let mut acc = Acc::zeros(n.l1);
            let (mut emax, mut esum, mut cnt, mut agree) = (0f32, 0f32, 0usize, 0usize);
            let isa = detect();
            for line in std::fs::read_to_string(&cases)?.lines() {
                let c: serde_json::Value = serde_json::from_str(line)?;
                let f: Vec<u16> = c["feats"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u16).collect();
                n.refresh(&f, &mut acc);
                match (&head, c["trunk"].as_array()) {
                    (Some(h), Some(t)) => {
                        let t: Vec<f32> = t.iter().map(|x| x.as_f64().unwrap() as f32).collect();
                        acc.add_i16(&h.bias_f32(&t));
                    }
                    // a trunk-conditioned case without its trunk (only the first 50 carry one)
                    (Some(_), None) => continue,
                    _ => {}
                }
                let b = c["bucket"].as_u64().unwrap() as usize;
                let got = n.eval(isa, &acc, b, &mut sc);
                let sc_ = n.eval(Isa::Scalar, &acc, b, &mut sc);
                if got == sc_ {
                    agree += 1;
                }
                let want = c["logit"].as_f64().unwrap() as f32;
                let sg = |x: f32| 1.0 / (1.0 + (-x).exp());
                let e = (sg(got) - sg(want)).abs();
                emax = emax.max(e);
                esum += e;
                cnt += 1;
            }
            println!("{cnt} cases ({isa:?}): |int8 - float| in value: mean {:.4}, max {:.4}; SIMD == scalar {agree}/{cnt}", esum / cnt.max(1) as f32, emax);
        }
        Cmd::RwValue { positions, net, first, count, k, secs, threads, ep, seed, guide_tau, guide_c, dump, nnue8 } => {
            let nnue8_head = match &nnue8 {
                Some(p) if std::path::Path::new(p).with_file_name("n8head.bin").exists() => {
                    Some(minions_engine::nnue8::TrunkHead::load(&std::path::Path::new(p).with_file_name("n8head.bin"))?)
                }
                _ => None,
            };
            let nnue8 = match nnue8 {
                Some(p) => Some(minions_engine::nnue8::Net8::load(std::path::Path::new(&p))?),
                None => None,
            };
            // the teacher's prior logit per row (energy targets), row for row
            let prior_dump = match &dump {
                Some(p) => Some(std::sync::Mutex::new(std::io::BufWriter::new(std::fs::File::create(format!("{p}.prior"))?))),
                None => None,
            };
            let trunk_dump = match &dump {
                Some(p) => Some(std::sync::Mutex::new(std::io::BufWriter::new(std::fs::File::create(format!("{p}.trunk"))?))),
                None => None,
            };
            let dump = match dump {
                Some(p) => Some(std::sync::Mutex::new(std::io::BufWriter::new(std::fs::File::create(p)?))),
                None => None,
            };
            let pos = minions_engine::latgen::load_pool(std::path::Path::new(&positions))?;
            let eval = minions_engine::lattice_ort::OrtLatticeEval::load(std::path::Path::new(&net), &ep, ep != "cpu", 1)?;
            let idx: Vec<usize> = (first..(first + count).min(pos.len())).collect();
            for (i, rv, vals) in minions_engine::randwiden::value_turns(&pos, &idx, k, secs, threads, seed, &eval, guide_tau, guide_c, dump.as_ref(), nnue8.as_ref(), trunk_dump.as_ref(), nnue8_head.as_ref(), prior_dump.as_ref()) {
                println!("{}", serde_json::json!({"pos": i, "root": rv, "values": vals}));
            }
        }
        Cmd::RwBench { positions, first, count, threads, secs, max_descents, mode, seed } => {
            use minions_engine::randwiden::{bench, Mode, RwCfg};
            let mode = match mode.as_str() {
                "unchecked" => Mode::Unchecked,
                "check" => Mode::Check,
                "walk" => Mode::Walk,
                m => anyhow::bail!("--mode {m}: unchecked, check or walk"),
            };
            let pos = minions_engine::latgen::load_pool(std::path::Path::new(&positions))?;
            let cfg = RwCfg { mode, secs, max_descents, threads, first, count, seed };
            let t0 = std::time::Instant::now();
            let res = bench(&pos, &cfg);
            let wall = t0.elapsed().as_secs_f64();
            let mut tot = minions_engine::randwiden::RwStats::default();
            let mut per: Vec<f64> = Vec::new();
            let mut leaves: Vec<u64> = Vec::new();
            let mut exh = 0;
            for (i, st) in &res {
                println!("{{\"pos\": {i}, \"descents\": {}, \"leaves\": {}, \"decls\": {}, \"illegal\": {}, \"dead_ends\": {}, \"exact\": {}, \"exact_dead\": {}, \"exact_secs\": {:.4}, \"nodes\": {}, \"exhausted\": {}, \"secs\": {:.4}, \"depth\": {:.2}}}",
                    st.descents, st.leaves, st.decls, st.illegal, st.dead_ends, st.exact, st.exact_dead, st.exact_secs, st.nodes, st.exhausted, st.secs, st.depth_sum as f64 / st.leaves.max(1) as f64);
                tot.descents += st.descents;
                tot.leaves += st.leaves;
                tot.illegal += st.illegal;
                tot.decls += st.decls;
                tot.dead_ends += st.dead_ends;
                tot.exact += st.exact;
                tot.exact_dead += st.exact_dead;
                tot.exact_secs += st.exact_secs;
                tot.secs += st.secs;
                per.push(st.leaves as f64 / st.secs.max(1e-9));
                leaves.push(st.leaves);
                exh += usize::from(st.exhausted);
            }
            per.sort_by(f64::total_cmp);
            leaves.sort();
            let q = |v: &[f64], f: f64| v.get(((v.len() as f64 - 1.0) * f) as usize).copied().unwrap_or(0.0);
            let ql = |v: &[u64], f: f64| v.get(((v.len() as f64 - 1.0) * f) as usize).copied().unwrap_or(0);
            eprintln!(
                "rw-bench {mode:?}: {} positions, {threads} threads, {wall:.1}s wall; per thread: {:.0} descents/s, {:.0} distinct legal declarations/s, {:.0} leaves/s (per position median {:.0}, p10 {:.0}, p90 {:.0}); pooled {:.0} leaves/s; illegal {:.1}% of declarations, dead ends {:.1}% of descents; exact checks {} ({:.1} ms each, {:.1}% dead, {:.1}% of time); exhausted {} of {}; leaves per position median {} p10 {} p90 {}",
                res.len(), tot.descents as f64 / tot.secs, tot.decls as f64 / tot.secs, tot.leaves as f64 / tot.secs, q(&per, 0.5), q(&per, 0.1), q(&per, 0.9),
                tot.leaves as f64 / wall,
                100.0 * tot.illegal as f64 / (tot.illegal + tot.leaves).max(1) as f64,
                100.0 * tot.dead_ends as f64 / tot.descents.max(1) as f64,
                tot.exact, 1e3 * tot.exact_secs / tot.exact.max(1) as f64, 100.0 * tot.exact_dead as f64 / tot.exact.max(1) as f64,
                100.0 * tot.exact_secs / tot.secs, exh, res.len(), ql(&leaves, 0.5), ql(&leaves, 0.1), ql(&leaves, 0.9),
            );
        }
        Cmd::LatticeSweep { spec, positions, first, count, stride, n_root, checkpoints, inflight, threads, seed, out } => {
            minions_engine::steps::LAZY_WITNESS.store(true, std::sync::atomic::Ordering::Relaxed);
            let spec = if spec.contains(':') { spec } else { format!("pw=16/0.5:vprior=100:{spec}") };
            let cps: Vec<u32> = checkpoints.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>()?;
            let (_, lat) = lattice_play(&spec, n_root, inflight)?;
            let lp = lat.ok_or_else(|| anyhow::anyhow!("{spec}: not a lattice player"))?;
            let pos = minions_engine::latgen::load_pool(std::path::Path::new(&positions))?;
            eprintln!("lattice-sweep: {spec}, {} positions loaded", pos.len());
            let cfg = minions_engine::sweep::SweepCfg { n_root, checkpoints: cps, threads, first, count, stride, seed };
            minions_engine::sweep::sweep(&pos, &lp, &cfg, std::path::Path::new(&out))?;
        }
        Cmd::LatticePick { spec, positions, first, count, n1, inflight, checkpoints, threads, seed, out, refs, reference, cache, save_trees, save_lattice_depth } => {
            minions_engine::steps::LAZY_WITNESS.store(true, std::sync::atomic::Ordering::Relaxed);
            let spec = if spec.contains(':') { spec } else { format!("pw=16/0.5:vprior=100:{spec}") };
            let cps: Vec<u32> = checkpoints.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>()?;
            let n1 = if reference { n1 } else { *cps.iter().max().unwrap_or(&n1) };
            let (_, lat) = lattice_play(&spec, n1, inflight)?;
            let lp = lat.ok_or_else(|| anyhow::anyhow!("{spec}: not a lattice player"))?;
            let mut pos = Vec::new();
            for p in positions.split(',') {
                pos.extend(minions_engine::latgen::load_pool(std::path::Path::new(p))?);
            }
            eprintln!("lattice-pick: {spec}, {} positions loaded", pos.len());
            if reference {
                anyhow::ensure!(!cache.is_empty(), "--reference needs --cache");
                minions_engine::pickbench::reference(&pos, &lp, threads, seed, std::path::Path::new(&cache))?;
            } else {
                anyhow::ensure!(!out.is_empty() && !refs.is_empty(), "pick mode needs --out and --refs");
                let save_trees = (!save_trees.is_empty()).then(|| std::path::PathBuf::from(&save_trees));
                if let Some(d) = &save_trees {
                    std::fs::create_dir_all(d)?;
                }
                let cfg = minions_engine::pickbench::PickCfg { save_trees, lattice_depth: (save_lattice_depth >= 0).then_some(save_lattice_depth as u32), checkpoints: cps, threads, first, count, seed };
                minions_engine::pickbench::pick(&pos, &lp, &cfg, std::path::Path::new(&out), std::path::Path::new(&refs))?;
            }
        }
        Cmd::StepsMatch { a, b, pairs, opening_turns, handicap, even_bid, opening_max, opening_decay, ep, seed, expansions, expansions_b, power, power_b, heads, threads, lattice_sessions, two_tier_a, two_tier_b, t2_c, t2_retries, t2_widen, n1, n1_b, lattice_inflight, lattice_inflight_b, no_lazy_witness, game_log, shadow, openings, random_maps, water_maps, std_map_frac, turn_cap, points_to_win, mp_probs, eval_rosters, eval_necros, necro_p0, necro_p1, adv_necro_sel, spells_wave, spells_det_k, c_ch1, alpha_ch1, c_ch, alpha_ch, chance_merge, pw_init_k, pw_init_k_deep, spell_settle_mutant, end_dur_mutant, spell_tail_bypass_cap, amut, eval_bid_max, eval_bid_tol, eval_screen_n1, eval_screen_tol, eval_screen_tries, gen_cli, greedy_techline_b, ply3_ebm_b, gen_net_b, ebm_net_b, legacy_defaults } => {
            ensure!(
                spells_wave <= MAX_SPELLS_WAVE,
                "steps-match: --spells-wave must be in 0..={MAX_SPELLS_WAVE}, got {spells_wave}"
            );
            ensure!(
                (1..=(B_MAX as u8)).contains(&gen_cli.num_boards),
                "steps-match: --num-boards must be in 1..={B_MAX}, got {}",
                gen_cli.num_boards
            );
            let ev_mode = parse_ev_mode(&gen_cli.ev_mode)?;
            if gen_cli.generaling {
                if env_var_os("LATTICE_CUDA_GRAPH").is_none() {
                    env_set_var("LATTICE_CUDA_GRAPH", "1");
                }
                LAZY_WITNESS.store(!no_lazy_witness, Relaxed);
                let sessions = lattice_sessions
                    .or_else(|| env_var("LATTICE_SESSIONS").ok().and_then(|v| v.parse().ok()))
                    .unwrap_or(1)
                    .max(1);
                let gen_base = if legacy_defaults {
                    GenConfig::default()
                } else {
                    GenConfig::s_era_default()
                };
                let eff_threads = threads.unwrap_or(if legacy_defaults { 8 } else { 32 }).max(1);
                let eff_turn_cap = turn_cap.unwrap_or(gen_base.turn_cap);
                let eff_p2w = points_to_win.unwrap_or(1);
                ensure!(eff_p2w >= 1, "--points-to-win must be >= 1, got {eff_p2w}");
                let eff_mp_probs = match mp_probs.as_deref() {
                    Some(spec) if spec.is_empty() || spec.eq_ignore_ascii_case("none") => {
                        Vec::new()
                    }
                    Some(spec) => parse_mp_probs(spec)?,
                    None => {
                        if points_to_win.is_some() {
                            Vec::new()
                        } else {
                            gen_base.mp_probs.clone()
                        }
                    }
                };
                let eff_adv_necro = adv_necro_sel.unwrap_or(gen_base.adv_necro_sel);
                let eff_even_bid = even_bid.unwrap_or(!legacy_defaults && handicap.is_none());
                let eff_handicap = handicap.unwrap_or(3);
                let eff_bid_min = gen_base.open_even_bid_min;
                let eff_bid_max = if eval_bid_max > 0 {
                    eval_bid_max
                } else {
                    gen_base.open_even_bid_max
                };
                let load_gen_player = |spec: &str,
                                       seat_n1: u32,
                                       seat_inf: usize,
                                       seat_greedy: bool,
                                       seat_ply3: bool,
                                       seat_gen_net: Option<&Path>,
                                       seat_ebm_net: Option<&Path>|
                 -> Result<GeneralingPlayer> {
                    let parsed = parse_lattice_spec_params(spec, legacy_defaults)?;
                    let net_spec = parsed.spec;
                    let mut params = parsed.params;
                    let t2temp = parsed.t2temp;
                    let t2vtau = parsed.t2vtau;
                    apply_match_spell_cli_overrides(
                        &mut params,
                        &parsed.t1x_keys,
                        c_ch1,
                        alpha_ch1,
                        c_ch,
                        alpha_ch,
                        chance_merge,
                        pw_init_k,
                        pw_init_k_deep,
                        spell_settle_mutant,
                        end_dur_mutant,
                        spell_tail_bypass_cap,
                        amut,
                    );
                    if spells_wave >= 1 && params.c_ch1 == 0.0 {
                        params.spells_det_k = spells_det_k.max(1);
                    }
                    let dir = Path::new(net_spec);
                    let (board_eval, gen_eval): (Arc<dyn LatticeEval>, Arc<dyn GeneralingEval>) =
                        if net_spec == "dummy" {
                            let bridge: Arc<dyn LatticeEval> = Arc::new(DummyBoardEval);
                            let ge: Arc<dyn GeneralingEval> =
                                Arc::new(DummyGenEval { enable_ebm: seat_ply3 });
                            (bridge, ge)
                        } else {
                            ensure!(
                                dir.is_dir(),
                                "steps-match --generaling: net directory not found: '{net_spec}' (from spec '{spec}')"
                            );
                            let mut ort = OrtLatticeEval::load(dir, &ep, true, sessions)?;
                            ort.set_t2_prior(t2temp, t2vtau);
                            if let Some(gp) = seat_gen_net {
                                ort.load_gen_core_override(gp)?;
                            }
                            if let Some(ep_path) = seat_ebm_net {
                                ort.load_board_ebm_override(ep_path)?;
                            }
                            let has_gc = ort.has_gen_core();
                            let ort_arc = Arc::new(ort);
                            let be: Arc<dyn LatticeEval> = ort_arc.clone();
                            let ge: Arc<dyn GeneralingEval> = if has_gc {
                                ort_arc
                            } else {
                                Arc::new(DummyGenEval { enable_ebm: seat_ply3 })
                            };
                            (be, ge)
                        };
                    Ok(GeneralingPlayer {
                        board_eval,
                        gen_eval,
                        n1_stage1: seat_n1.clamp(16, 128),
                        n1_stage2: seat_n1.max(1),
                        inflight: seat_inf.max(1),
                        params,
                        ev_mode,
                        greedy_techline: seat_greedy,
                        ply3_ebm: seat_ply3,
                    })
                };
                let t = Instant::now();
                let ga = load_gen_player(
                    &a,
                    n1,
                    lattice_inflight,
                    gen_cli.greedy_techline,
                    gen_cli.ply3_ebm,
                    gen_cli.gen_net.as_deref(),
                    gen_cli.ebm_net.as_deref(),
                )?;
                let gb = load_gen_player(
                    &b,
                    n1_b.unwrap_or(n1),
                    lattice_inflight_b.unwrap_or(lattice_inflight),
                    greedy_techline_b,
                    ply3_ebm_b,
                    gen_net_b.as_deref().or(gen_cli.gen_net.as_deref()),
                    ebm_net_b.as_deref().or(gen_cli.ebm_net.as_deref()),
                )?;
                let mcfg = GeneralingMatchConfig {
                    pairs,
                    num_boards: gen_cli.num_boards,
                    points_to_win: eff_p2w,
                    mp_probs: eff_mp_probs,
                    turn_cap: eff_turn_cap,
                    spells_wave,
                    handicap: eff_handicap,
                    even_bid: eff_even_bid,
                    even_bid_min: eff_bid_min,
                    even_bid_max: eff_bid_max,
                    adv_necro_sel: eff_adv_necro,
                    random_maps,
                    water_maps,
                    threads: eff_threads,
                    seed,
                };
                let res = play_generaling_match(&ga, &gb, &mcfg)?;
                let score = res.score_a();
                let total_g = (2 * pairs.max(1)) as f64;
                let se = (score * (1.0 - score) / total_g).sqrt();
                println!(
                    "A {a} (greedy={}, ply3_ebm={})\nB {b} (greedy={}, ply3_ebm={})\n\
                     A score {score:.3} +- {se:.3} over {} games (A wins {}, B wins {}, draws {}, cap_hits {}, boards {}, turns {}) in {:.1}s",
                    gen_cli.greedy_techline,
                    gen_cli.ply3_ebm,
                    greedy_techline_b,
                    ply3_ebm_b,
                    2 * pairs.max(1),
                    res.a_wins,
                    res.b_wins,
                    res.draws,
                    res.cap_hits,
                    gen_cli.num_boards,
                    res.total_turns,
                    t.elapsed().as_secs_f64()
                );
                exit_now(0);
            }
            let handicap = handicap.unwrap_or(3);
            let even_bid = even_bid.unwrap_or(false);
            let threads = threads.unwrap_or(1).max(1);
            let turn_cap = turn_cap.unwrap_or(MAX_TURNS);
            let points_to_win = points_to_win.unwrap_or(1);
            let adv_necro_sel = adv_necro_sel.unwrap_or(false);
            if let Some(s) = lattice_sessions {
                env_set_var("LATTICE_SESSIONS", s.max(1).to_string());
            }
            set_match_adv_necro_sel(adv_necro_sel);
            set_match_spells_wave(spells_wave);
            set_match_spells_det_k(spells_det_k);
            ensure!(
                points_to_win >= 1,
                "--points-to-win must be >= 1, got {points_to_win}"
            );
            ensure!(
                std_map_frac.is_finite() && (0.0..=1.0).contains(&std_map_frac),
                "--std-map-frac must be in [0, 1], got {std_map_frac}"
            );
            let eval_rosters = match eval_rosters.as_deref() {
                Some(spec) => Some(parse_eval_rosters(spec)?),
                None => None,
            };
            ensure!(
                !(eval_necros.is_some() && (necro_p0.is_some() || necro_p1.is_some())),
                "steps-match: cannot combine --eval-necros with --necro-p0 / --necro-p1"
            );
            let eval_necros = if let Some(spec) = eval_necros.as_deref() {
                Some(parse_eval_necros(spec)?)
            } else if necro_p0.is_some() || necro_p1.is_some() {
                let n0 = match necro_p0.as_deref() {
                    Some(name) => NecroSpec::from_name(name)
                        .ok_or_else(|| anyhow!("unknown --necro-p0 '{name}'"))?,
                    None => NECRO_BASIC,
                };
                let n1_spec = match necro_p1.as_deref() {
                    Some(name) => NecroSpec::from_name(name)
                        .ok_or_else(|| anyhow!("unknown --necro-p1 '{name}'"))?,
                    None => NECRO_BASIC,
                };
                Some(vec![(NecroMixRegime::Fixed([n0, n1_spec]), 1.0)])
            } else {
                None
            };
            let eval_screen = EvalScreenConfig {
                bid_max: eval_bid_max,
                bid_tol: eval_bid_tol,
                screen_n1: eval_screen_n1,
                screen_tol: eval_screen_tol,
                tries: eval_screen_tries,
            };
            // CUDA graphs on unless set (as chunked_match.py does; 2026-11-05)
            if std::env::var_os("LATTICE_CUDA_GRAPH").is_none() {
                std::env::set_var("LATTICE_CUDA_GRAPH", "1");
            }
            minions_engine::steps::LAZY_WITNESS.store(!no_lazy_witness, std::sync::atomic::Ordering::Relaxed);
            if let Some(p) = &game_log {
                minions_engine::stepsp::set_match_log(std::path::Path::new(p))?;
            }
            anyhow::ensure!(!shadow || game_log.is_some(), "--shadow needs --game-log");
            minions_engine::stepsp::set_match_shadow(shadow);
            if let Some(p) = &openings {
                let pool = minions_engine::latgen::load_pool(std::path::Path::new(p))?;
                // Duplicate positions play out (nearly) identically: one each.
                let mut seen = std::collections::HashSet::new();
                let starts: Vec<_> = pool
                    .iter()
                    .map(|s| s.real_base())
                    .filter(|r| seen.insert(<minions_engine::game::Minions as playground_core::game::Game>::encode_state(r)))
                    .collect();
                anyhow::ensure!(starts.len() >= pairs, "{p}: {} distinct openings for {pairs} pairs", starts.len());
                minions_engine::stepsp::set_match_starts(starts);
            }
            // A match evaluates one batch at a time per game thread, so one
            // runner (two sessions per net, not four) is enough: the session
            // builds were most of a short match's time and memory.
            anyhow::ensure!(t2_widen == "current" || t2_widen == "static", "--t2-widen: current or static");
            let tt = minions_engine::two_tier::TwoTierParams { c_uct: t2_c, retries: t2_retries, widen_current: t2_widen == "current" };
            let player = |spec: &str, expansions: u64, power: f32, two: bool, n1: u32, inflight: usize| -> Result<Player> {
                let params = BfsParams { heads, power, ..Default::default() };
                let two_tier = two.then(|| tt.clone());
                let (spec, mut lattice, t1x_keys) =
                    lattice_play_with_keys(spec, n1, inflight, legacy_defaults)?;
                if let Some(lp) = lattice.as_mut() {
                    apply_match_spell_cli_overrides(
                        &mut lp.params,
                        &t1x_keys,
                        c_ch1,
                        alpha_ch1,
                        c_ch,
                        alpha_ch,
                        chance_merge,
                        pw_init_k,
                        pw_init_k_deep,
                        spell_settle_mutant,
                        end_dur_mutant,
                        spell_tail_bypass_cap,
                        amut,
                    );
                }
                let eval = resolve_step_eval(&spec, &ep, 1, lattice.is_some())?;
                Ok(Player { eval, expansions, params, two_tier, lattice, solver: false })
            };
            let pa = player(&a, expansions, power, two_tier_a, n1, lattice_inflight)?;
            // `--b x,y,...`: a match against each in turn (seed + its index),
            // A loaded once and each B freed after its match.
            // a `cheap=` option list has commas of its own: keep it whole up to its `@`
            let mut bs: Vec<String> = Vec::new();
            for x in b.split(',') {
                match bs.last_mut() {
                    Some(l) if l.rfind("cheap=").is_some_and(|i| !l[i..].contains('@')) => { l.push(','); l.push_str(x); }
                    _ => bs.push(x.to_string()),
                }
            }
            for (k, b) in bs.iter().map(String::as_str).enumerate() {
                let t = std::time::Instant::now();
                // `greedy`: the heuristic solver (A's net only for bids).
                let pb = if b == "greedy" {
                    Ok(minions_engine::stepsp::Player { solver: true, lattice: None, two_tier: None, expansions: 0, ..pa.clone() })
                } else {
                    player(b, expansions_b.unwrap_or(expansions), power_b.unwrap_or(power), two_tier_b, n1_b.unwrap_or(n1), lattice_inflight_b.unwrap_or(lattice_inflight))
                };
                minions_engine::stepsp::set_match_names(&a, b);
                let res = pb.and_then(|pb| {
                    play_match_with_rosters_necros_screened(&pa, &pb, pairs, opening_turns, handicap, even_bid, opening_max, opening_decay, turn_cap, points_to_win, random_maps, water_maps, std_map_frac, eval_rosters.as_deref(), eval_necros.as_deref(), eval_screen, seed + k as u64, threads)
                });
                let (score, wdl) = match res {
                    Ok(r) => r,
                    Err(e) => {
                        println!("A {a}\nB {b}\nError: {e:#}");
                        continue;
                    }
                };
                let n = (2 * pairs) as f64;
                let se = (score * (1.0 - score) / n).sqrt();
                println!(
                    "A {a}\nB {b}\nA score {score:.3} +- {se:.3} over {} games (A wins {}, B wins {}, draws {}) in {:.0}s",
                    2 * pairs, wdl[0], wdl[1], wdl[2], t.elapsed().as_secs_f64()
                );
                if let Some(r) = minions_engine::lattice::shadow_report() {
                    println!("{r}");
                }
                eprintln!("{}", minions_engine::lattice_ort::runner_report(t.elapsed().as_secs_f64()));
            }
            // All match output and game logs are written; bypass TensorRT/CUDA
            // teardown hangs/aborts just like `LatticeGen`.
            exit_now(0);
        }
        Cmd::StepsVsMcts { a, old, pairs, ep, seed, expansions, heads, sims, candidates, t_steps, resample_every, threads, equal_time, n1, lattice_inflight } => {
            let (a_eval, lattice) = lattice_play(&a, n1, lattice_inflight)?;
            let t = Instant::now();
            let eval = resolve_step_eval(&a_eval, &ep, 2, lattice.is_some())?;
            let steps = Player {
                eval,
                expansions,
                params: BfsParams { heads, ..Default::default() },
                two_tier: None,
                lattice,
                solver: false,
            };
            let (sampler, params) = minions_engine::eval::match_search(sims, candidates, t_steps, 2 * pairs, seed);
            let params = playground_core::sampled_mcts::SampledParams { resample_every, ..params };
            let kind = minions_engine::net::BackendKind::parse("ort", &ep, true, false)?;
            let seat = minions_engine::eval::load_seat(std::path::Path::new(&old), &kind, sampler, None)?;
            let (score, wdl, (tw, tl)) = minions_engine::stepsp::play_vs_mcts(&steps, &seat, &params, pairs, seed, threads, equal_time)?;
            let n = (2 * pairs) as f64;
            let se = (score * (1.0 - score) / n).sqrt();
            println!(
                "steps {a} ({expansions} expansions) vs old MCTS {old} ({sims} sims, {candidates} candidates)\nsteps score {score:.3} +- {se:.3} over {} games (steps wins {}, MCTS wins {}, draws {}); mean turn of steps wins {tw:.1}, losses {tl:.1}; {:.0}s",
                2 * pairs, wdl[0], wdl[1], wdl[2], t.elapsed().as_secs_f64()
            );
        }
        Cmd::StepsCheck { a, b, ep, positions } => {
            use rand::{Rng, SeedableRng};
            let (ea, eb) = (load_step_eval(&a, &ep)?, load_step_eval(&b, &ep)?);
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(9);
            let mut views = Vec::new();
            while views.len() < positions {
                let mut real = minions_engine::game::MinionsState::with_bid(rng.gen_range(-5..=10));
                for _ in 0..rng.gen_range(0..20) {
                    let mut s = minions_engine::steps::StepState::begin(&real, 1);
                    let f0 = s.flipped;
                    while !s.is_terminal() && s.flipped == f0 {
                        views.push(s.view());
                        let ch = s.children();
                        if ch.is_empty() {
                            break;
                        }
                        s.apply(ch[rng.gen_range(0..ch.len())]);
                    }
                    if s.is_terminal() {
                        break;
                    }
                    real = s.real_base();
                }
            }
            views.truncate(positions);
            let a = ea.eval(&views)?;
            let b = eb.eval(&views)?;
            let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let mean = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32;
            println!("{} positions: max |a - b| {d:.2e}, mean {mean:.2e}; a mean value {:.3}", a.len(), a.iter().sum::<f32>() / a.len() as f32);
        }
        Cmd::StepsTreeServe { dir, addr } => {
            minions_engine::tree_serve::serve(std::path::Path::new(&dir), &addr)?;
        }
        Cmd::StepsExactBench { corpus, budget, limit, labels_out, diag } => {
            let corpus = std::path::Path::new(&corpus);
            match diag {
                Some(labels) => minions_engine::steps::exact_diag(corpus, std::path::Path::new(&labels))?,
                None => minions_engine::steps::exact_bench(corpus, budget, limit, labels_out.as_deref().map(std::path::Path::new))?,
            }
        }
        Cmd::LatticeGen(lg) => {
            let (cfg, t2_cache_mb) = resolve_lattice_gen_config(&lg)?;
            let (lattice_sessions, cuda_graph) = resolve_lattice_gen_runtime(&lg);
            if !lg.legacy_defaults {
                apply_selfplay_batching_env_defaults();
            }
            LAZY_WITNESS.store(!lg.no_lazy_witness, Relaxed);
            if cuda_graph {
                env_set_var("LATTICE_CUDA_GRAPH", "1");
            }
            if t2_cache_mb > 0 {
                env_set_var("LATTICE_T2_CACHE_MB", t2_cache_mb.to_string());
            }
            // A directory is the lattice nets (tier1/tier2.onnx); a file a steps value net behind the bridge.
            let mut gen_eval_opt: Option<Arc<dyn GeneralingEval>> = None;
            let bridge: Arc<dyn LatticeEval> = if lg.onnx == "dummy" {
                gen_eval_opt = Some(Arc::new(DummyGenEval {
                    enable_ebm: lg.gen_cli.ply3_ebm,
                }));
                Arc::new(DummyBoardEval)
            } else if Path::new(&lg.onnx).is_dir() {
                let mut ort = OrtLatticeEval::load(
                    Path::new(&lg.onnx),
                    &lg.lattice_ep,
                    true,
                    lattice_sessions,
                )?;
                if let Some(ref gp) = lg.gen_cli.gen_net {
                    ort.load_gen_core_override(gp)?;
                }
                if let Some(ref ep_path) = lg.gen_cli.ebm_net {
                    ort.load_board_ebm_override(ep_path)?;
                }
                let has_gc = ort.has_gen_core();
                let ort_arc = Arc::new(ort);
                if has_gc {
                    gen_eval_opt = Some(ort_arc.clone());
                }
                ort_arc
            } else {
                let eval = load_step_eval_runners(&lg.onnx, &lg.ep, lg.batcher)?;
                Arc::new(StepsBridge { eval })
            };
            let bridge: Arc<dyn LatticeEval> = match &lg.sink_values {
                Some(net) => Arc::new(HybridEval {
                    expand: bridge,
                    values: Arc::new(StepsBridge {
                        eval: load_step_eval_runners(net, &lg.ep, lg.batcher)?,
                    }),
                }),
                None => bridge,
            };
            let t_gen = Instant::now();
            // A clone: main keeps the evaluator (ORT/TensorRT runners) alive to the _exit below. Moved, its last reference
            // dropped inside generate and ran the teardown anyway (2026-11-10, board10 gen 3: glibc heap corruption
            // reported there, past a complete generation).
            generate_with_gen_eval(&cfg, bridge.clone(), gen_eval_opt)?;
            eprintln!("{}", runner_report(t_gen.elapsed().as_secs_f64()));
            // Everything is written. TensorRT/CUDA teardown can hang and
            // crash (signal 11 after a 2.5 min hang, 2026-10-17, past a
            // complete generation), and the cycle takes a non-zero status
            // for a failed generation and regenerates it: leave without
            // running destructors.
            exit_now(0);
        }
        Cmd::VarPool {
            inputs,
            out,
            count,
            seed,
            start_frac,
            peak_turn,
            exp_base,
            even_tau,
            even_tol,
            handicap_mean,
            handicap_std,
            random_handicap,
            random_map_frac,
            water_frac,
            turn_cap,
        } => {
            let cfg = VarPoolConfig {
                inputs,
                out,
                count,
                seed,
                start_frac,
                peak_turn,
                exp_base,
                even_tau,
                even_tol,
                handicap_mean,
                handicap_std,
                random_handicap,
                random_map_frac,
                water_frac,
                turn_cap,
            };
            build_var_pool(&cfg)?;
        }
        Cmd::SpellDiff => {
            run_spell_diff()?;
        }
        Cmd::StepsSelfplay {
            out,
            old_net,
            onnx,
            ep,
            workers,
            sessions,
            batcher,
            heads,
            expand_threads,
            games,
            power,
            expansions,
            move_secs,
            min_visits,
            temp,
            dirichlet_alpha,
            dirichlet_eps,
            opening_max,
            opening_decay,
            search,
            select,
            record_frac,
            record_alpha,
            lazy_witness,
            target_records,
            chunk_records,
            seed,
            save_trees,
            resample_expansions,
            resample_heads,
            resample_threads,
            resample_search,
            t2_c,
            t2_retries,
            t2_widen,
        } => {
            use std::sync::Arc;
            anyhow::ensure!(search == "descent" || search == "bfs", "--search descent|bfs");
            anyhow::ensure!(save_trees.is_none() || games > 1, "--save-trees needs --games > 1");
            anyhow::ensure!(select == "ordinal" || select == "visits", "--select ordinal|visits");
            minions_engine::steps::LAZY_WITNESS.store(lazy_witness, std::sync::atomic::Ordering::Relaxed);
            let eval: Arc<dyn minions_engine::bfs::Evaluator> = match (old_net, onnx) {
                (Some(dir), None) => {
                    let dir = std::path::Path::new(&dir);
                    let cache = dir.join("trt_cache").to_string_lossy().into_owned();
                    let net = minions_engine::ort_net::OrtNet::new(dir, &ep, true, &cache)?;
                    Arc::new(minions_engine::bfs::OldNetEval { net: Box::new(net) })
                }
                (None, Some(path)) if path.ends_with(".bin") => {
                    // A step-trained MLP's raw weights: evaluate on the CPU.
                    Arc::new(minions_engine::bfs::CpuMlpEval::load(std::path::Path::new(&path))?)
                }
                (None, Some(path)) => {
                    let p = std::path::Path::new(&path);
                    let cache = p.with_extension("trt_cache").to_string_lossy().into_owned();
                    if batcher > 0 {
                        Arc::new(minions_engine::bfs::BatchedOnnxEval::load(p, &ep, true, &cache, batcher)?)
                    } else {
                        Arc::new(minions_engine::bfs::OnnxEval::load(p, &ep, true, &cache, if sessions == 0 { workers } else { sessions })?)
                    }
                }
                _ => anyhow::bail!("give exactly one of --old-net / --onnx"),
            };
            let cfg = minions_engine::stepsp::Config {
                workers,
                params: minions_engine::bfs::Params { heads, power, threads: expand_threads },
                expansions,
                move_secs,
                min_visits,
                temp,
                dirichlet_alpha,
                dirichlet_eps,
                opening_max,
                opening_decay,
                descent: search == "descent",
                ordinal: select == "ordinal",
                record_frac,
                record_alpha,
                target_records,
                chunk_records,
                seed,
                games,
                save_trees: save_trees.map(std::path::PathBuf::from),
                resample_expansions,
                resample_heads,
                resample_threads: if resample_threads == 0 { 2 * expand_threads } else { resample_threads },
                resample_two_tier: match resample_search.as_str() {
                    "best-first" => None,
                    "two-tier" => { anyhow::ensure!(t2_widen == "current" || t2_widen == "static", "--t2-widen: current or static"); Some(minions_engine::two_tier::TwoTierParams { c_uct: t2_c, retries: t2_retries, widen_current: t2_widen == "current" }) }
                    o => anyhow::bail!("--resample-search: best-first or two-tier, not {o}"),
                },
            };
            anyhow::ensure!(games == 1 || workers == 1 && expand_threads > 1, "--games needs --workers 1 and --expand-threads > 1");
            minions_engine::stepsp::run(cfg, eval, std::path::Path::new(&out))?;
        }
    }
    Ok(())
}

/// A step evaluator by spec: `old:<dir>` (the sampled-AZ champion's value head
/// on projected boards), `<path>.bin` (a step MLP on the CPU), or an ONNX graph.
fn load_step_eval(spec: &str, ep: &str) -> anyhow::Result<std::sync::Arc<dyn minions_engine::bfs::Evaluator>> {
    load_step_eval_runners(spec, ep, 2)
}

/// Step evaluator for a player: lattice players never invoke `Player.eval`
/// (turns and bids use `Player.lattice`), so skip loading `value_sparse.onnx`
/// and pass [`MaterialEval`] instead.
fn resolve_step_eval(
    spec: &str,
    ep: &str,
    runners: usize,
    is_lattice: bool,
) -> Result<Arc<dyn Evaluator>> {
    if is_lattice {
        return Ok(Arc::new(MaterialEval));
    }
    load_step_eval_runners(spec, ep, runners)
}

/// [`load_step_eval`] with `runners` GPU threads for an ONNX net (each holds
/// one session, i.e. one TensorRT engine load, per batch shape).
fn load_step_eval_runners(spec: &str, ep: &str, runners: usize) -> Result<Arc<dyn Evaluator>> {
    if spec == "material" {
        return Ok(Arc::new(MaterialEval));
    }
    if let Some(dir) = spec.strip_prefix("old:") {
        let dir = std::path::Path::new(dir);
        let cache = dir.join("trt_cache").to_string_lossy().into_owned();
        let net = minions_engine::ort_net::OrtNet::new(dir, ep, true, &cache)?;
        return Ok(Arc::new(minions_engine::bfs::OldNetEval { net: Box::new(net) }));
    }
    let p = std::path::Path::new(spec);
    if spec.ends_with(".bin") {
        return Ok(Arc::new(minions_engine::bfs::CpuMlpEval::load(p)?));
    }
    let cache = p.with_extension("trt_cache").to_string_lossy().into_owned();
    Ok(Arc::new(minions_engine::bfs::BatchedOnnxEval::load(p, ep, true, &cache, runners)?))
}

fn greedy_games(games: u32, verbose: bool) {
    use playground_core::{Game, Outcome, Solver};

    let mut tally = [0u32; 3]; // first wins, second wins, draws
    for g in 0..games {
        let mut state = Minions::initial_state();
        let mut turn = state.turn;
        while Minions::outcome(&state) == Outcome::InProgress {
            let mv = Minions::choose_move(&state).best_move;
            state = Minions::apply(&state, &mv);
            if verbose && state.turn != turn {
                turn = state.turn;
                println!("{}", state.render());
            }
        }
        let outcome = Minions::outcome(&state);
        match outcome {
            Outcome::FirstWins => tally[0] += 1,
            Outcome::SecondWins => tally[1] += 1,
            _ => tally[2] += 1,
        }
        println!(
            "game {g}: {outcome:?} after {} turns / {} actions",
            state.turn, state.ply
        );
        if !verbose {
            println!("{}", state.render());
        }
    }
    println!(
        "first {} / second {} / draw {}",
        tally[0], tally[1], tally[2]
    );
}

/// Emit the cross-implementation validation bundle. See `python/minions_validate.py`.
fn dump_validation(out: &str, cases: usize, seed: u64) -> anyhow::Result<()> {
    use minions_engine::game::{Minions, PLANES};
    use minions_engine::map::NUM_CELLS;
    use minions_engine::turn::{
        LiveMask, Partial, TurnSpec, C_MOVE, C_SPAWN, C_TARGET, DECL_PLANES,
    };
    use playground_core::Game;
    use rand::SeedableRng;

    std::fs::create_dir_all(out)?;
    let dir = std::path::Path::new(out);
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);

    // Declaration-plane cases: a spec, a committed mask, and the planes Rust
    // produces for them. Partial commitment matters — the sampler feeds the net
    // half-built declarations, so an encoding bug there would only show up
    // mid-diffusion.
    let mut specs = Vec::new();
    let mut masks = Vec::new();
    let mut lives = Vec::new();
    let mut planes = Vec::new();
    let mut state = Minions::initial_state();
    for i in 0..cases {
        if Minions::outcome(&state).is_terminal() {
            state = Minions::initial_state();
        }
        let spec = if i % 2 == 0 {
            TurnSpec::wild(&mut rng)
        } else {
            TurnSpec::random_plausible(&state, &mut rng)
        };
        let live = LiveMask::of(&state);
        let mut p = Partial {
            spec,
            committed: [0; NUM_CELLS],
        };
        // Commit a varying fraction, including none and all.
        let frac = i as f64 / (cases.max(2) - 1) as f64;
        for (c, bit) in [C_MOVE, C_TARGET, C_SPAWN].into_iter().enumerate() {
            let cells = match c {
                0 => live.moves,
                1 => live.targets,
                _ => live.spawns,
            };
            for cell in minions_engine::bitboard::cells(cells) {
                if rand::Rng::gen_bool(&mut rng, frac) {
                    p.committed[cell as usize] |= bit;
                }
            }
        }
        let mut buf = vec![0f32; DECL_PLANES * NUM_CELLS];
        p.write_planes(&mut buf);
        let mut live_bytes = vec![0u8; NUM_CELLS];
        for (cells, bit) in [
            (live.moves, C_MOVE),
            (live.targets, C_TARGET),
            (live.spawns, C_SPAWN),
        ] {
            for cell in minions_engine::bitboard::cells(cells) {
                live_bytes[cell as usize] |= bit;
            }
        }
        specs.extend_from_slice(&p.spec.to_bytes());
        masks.extend_from_slice(&p.committed);
        lives.extend_from_slice(&live_bytes);
        planes.extend(buf.iter().flat_map(|v| v.to_le_bytes()));
        state = minions_engine::turn::realize(&state, &spec).next;
    }
    std::fs::write(dir.join("decl_specs.bin"), &specs)?;
    std::fs::write(dir.join("decl_masks.bin"), &masks)?;
    std::fs::write(dir.join("decl_live.bin"), &lives)?;
    std::fs::write(dir.join("decl_planes.bin"), &planes)?;

    // A features case, so the learner's plane reshape is checked against the
    // encoder that actually feeds the net.
    let s0 = Minions::initial_state();
    std::fs::write(dir.join("features.bin"), Minions::to_features(&s0))?;
    std::fs::write(
        dir.join("meta.json"),
        format!(
            r#"{{"cases": {cases}, "cells": {NUM_CELLS}, "decl_planes": {DECL_PLANES}, "in_planes": {PLANES}}}"#
        ),
    )?;
    println!("wrote validation bundle to {out} ({cases} declaration cases)");
    Ok(())
}

/// Time each graph at the batch the sampler uses, then derive the cost of one
/// node expansion: 1 trunk (batch 1) + T diffusion + 1 energy (batch K).
#[allow(clippy::too_many_arguments)]
fn bench(
    live: &str,
    backend: &str,
    ep: &str,
    fp16: bool,
    cuda: bool,
    k: usize,
    t_steps: usize,
    secs: u64,
    sweep: bool,
    rows: usize,
) -> anyhow::Result<()> {
    use minions_engine::game::Minions;
    use minions_engine::map::NUM_CELLS;
    use minions_engine::net::{load_backend, repeat_trunk, BackendKind};
    use minions_engine::turn::{LiveMask, Partial, TurnSpec, DECL_PLANES, ENERGY_PLANES};
    use playground_core::Game;
    use std::time::{Duration, Instant};

    let live_path = std::path::Path::new(live);
    let kind = BackendKind::parse(backend, ep, fp16, cuda)?;
    let cache = live_path.join("trt_cache").to_string_lossy().into_owned();
    println!("loading {kind:?} from {live} ...");
    let t0 = Instant::now();
    let net = load_backend(live_path, &kind, &cache)?;
    println!(
        "loaded in {:.1}s (channels {})",
        t0.elapsed().as_secs_f64(),
        net.channels()
    );

    let state = Minions::initial_state();
    let planes: Vec<f32> = Minions::to_features(&state)
        .iter()
        .map(|&b| b as f32)
        .collect();
    let live_mask = LiveMask::of(&state);
    let mut rng = <rand_chacha::ChaCha8Rng as rand::SeedableRng>::seed_from_u64(1);
    let stride = DECL_PLANES * NUM_CELLS;
    // The energy head takes the declaration planes *minus* plane 2, the
    // move-commit flag (`ENERGY_PLANES`; see `turn.rs` -- with everything
    // committed that flag degenerates into a liveness mask `h` already
    // carries). So it needs its own buffer, written by `write_energy_planes`,
    // exactly as production does in `sampler.rs`. Feeding it the 12-plane
    // buffer made every `bench` run die at the energy step with
    // "shape [k, 11, 7, 7] ... larger than the length of the data provided".
    let estride = ENERGY_PLANES * NUM_CELLS;
    let mut decl = vec![0f32; k * stride];
    let mut edecl = vec![0f32; k * estride];
    for i in 0..k {
        let spec = TurnSpec::random_plausible(&state, &mut rng);
        let p = Partial::fully_committed(&spec, &live_mask);
        p.write_planes(&mut decl[i * stride..(i + 1) * stride]);
        p.write_energy_planes(&mut edecl[i * estride..(i + 1) * estride]);
    }

    let tr = net.trunk(&planes, 1)?;
    let h_k = repeat_trunk(&tr.h, k);

    let timed = |name: &str, f: &dyn Fn() -> anyhow::Result<()>| -> anyhow::Result<f64> {
        f()?; // warm up: TensorRT builds and caches its engine on first use
        let deadline = Instant::now() + Duration::from_secs(secs);
        let start = Instant::now();
        let mut n = 0u64;
        while Instant::now() < deadline {
            f()?;
            n += 1;
        }
        let per = start.elapsed().as_secs_f64() / n.max(1) as f64;
        println!("  {name:<12} {n:>7} calls   {:>8.3} ms/call", per * 1000.0);
        Ok(per)
    };

    if sweep {
        // At small batches a GPU spends its time on launch latency rather than
        // arithmetic, so throughput-per-item keeps improving long after the
        // batch looks "big enough". This is the measurement that says how much
        // batching across concurrent games is worth.
        println!("\nbatch sweep (throughput per item; higher is better):");
        println!(
            "  {:>6}  {:>12}  {:>12}  {:>12}",
            "batch", "trunk/s", "diffusion/s", "energy/s"
        );
        for &b in &[1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
            let planes_b = repeat_trunk(&planes, b);
            let h_b = repeat_trunk(&tr.h, b);
            let mut decl_b = vec![0f32; b * stride];
            let mut edecl_b = vec![0f32; b * estride];
            for i in 0..b {
                let src = (i % k) * stride;
                decl_b[i * stride..(i + 1) * stride].copy_from_slice(&decl[src..src + stride]);
                let esrc = (i % k) * estride;
                edecl_b[i * estride..(i + 1) * estride]
                    .copy_from_slice(&edecl[esrc..esrc + estride]);
            }
            let rate = |f: &dyn Fn() -> anyhow::Result<()>| -> anyhow::Result<f64> {
                f()?;
                let deadline = Instant::now() + Duration::from_millis(700);
                let start = Instant::now();
                let mut n = 0u64;
                while Instant::now() < deadline {
                    f()?;
                    n += 1;
                }
                Ok(n as f64 * b as f64 / start.elapsed().as_secs_f64())
            };
            let rt = rate(&|| net.trunk(&planes_b, b).map(|_| ()))?;
            let rd = rate(&|| net.diffusion(&h_b, &decl_b, b).map(|_| ()))?;
            let re = rate(&|| net.energy(&h_b, &edecl_b, b).map(|_| ()))?;
            println!("  {b:>6}  {rt:>12.0}  {rd:>12.0}  {re:>12.0}");
        }
        return Ok(());
    }

    if rows > 0 {
        // Every graph at the same production-sized batch, one thread, no
        // contention: the floor each call costs before any queueing.
        let planes_r = repeat_trunk(&planes, rows);
        let h_r = repeat_trunk(&tr.h, rows);
        let tile = |src: &[f32], stride: usize| -> Vec<f32> {
            (0..rows)
                .flat_map(|i| src[(i % k) * stride..(i % k + 1) * stride].iter().copied())
                .collect()
        };
        let (decl_r, edecl_r) = (tile(&decl, stride), tile(&edecl, estride));
        // `MINIONS_BENCH_THREADS=n`: n threads share the net, as self-play's
        // workers do, and the aggregate rate is what counts -- whether a
        // contended call is bound by its rows or by its count.
        let threads: usize = std::env::var("MINIONS_BENCH_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        if threads > 1 {
            let (decl_r, edecl_r) = (tile(&decl, stride), tile(&edecl, estride));
            net.trunk(&planes_r, rows)?;
            net.diffusion(&h_r, &decl_r, rows)?;
            net.energy(&h_r, &edecl_r, rows)?;
            // One wave's worth of calls in production's proportions:
            // 3 trunk : 6 diffusion : 2 energy.
            let mix = |i: u64| -> anyhow::Result<()> {
                match i % 11 {
                    0..=2 => net.trunk(&planes_r, rows).map(|_| ()),
                    3..=8 => net.diffusion(&h_r, &decl_r, rows).map(|_| ()),
                    _ => net.energy(&h_r, &edecl_r, rows).map(|_| ()),
                }
            };
            for (name, only_diff) in [("diffusion", true), ("mix", false)] {
                let deadline = Instant::now() + Duration::from_secs(secs);
                let start = Instant::now();
                let calls: u64 = std::thread::scope(|sc| {
                    let hs: Vec<_> = (0..threads)
                        .map(|t| {
                            let (h_r, decl_r, net) = (&h_r, &decl_r, &*net);
                            let mix = &mix;
                            sc.spawn(move || {
                                let mut n = 0u64;
                                while Instant::now() < deadline {
                                    if only_diff {
                                        net.diffusion(h_r, decl_r, rows).expect("diffusion");
                                    } else {
                                        mix(n + t as u64).expect("mix");
                                    }
                                    n += 1;
                                }
                                n
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).sum()
                });
                let s = start.elapsed().as_secs_f64();
                println!(
                    "  {threads} threads {name:<10} {:>8.0} calls/s  {:>9.0} rows/s",
                    calls as f64 / s,
                    calls as f64 * rows as f64 / s
                );
            }
            if let Some(r) = minions_engine::ort_net::call_stats::take_report(1.0) {
                println!("{r}");
            }
            return Ok(());
        }
        println!("timing at {rows} rows, {secs}s each:");
        timed("trunk", &|| net.trunk(&planes_r, rows).map(|_| ()))?;
        timed("diffusion", &|| {
            net.diffusion(&h_r, &decl_r, rows).map(|_| ())
        })?;
        timed("energy", &|| net.energy(&h_r, &edecl_r, rows).map(|_| ()))?;
        // A whole T-step pass as the sampler runs it: one `diffusion_pass`,
        // then `t_steps` steps against it.
        let per = timed("dif pass", &|| {
            let mut p = net.diffusion_pass(&h_r, rows)?;
            for _ in 0..t_steps {
                p.step(&decl_r)?;
            }
            Ok(())
        })?;
        println!(
            "  = {:.3} ms per diffusion step within a {t_steps}-step pass",
            per * 1e3 / t_steps as f64
        );
        for p in net.end_profiling() {
            println!("profile: {p}");
        }
        if let Some(r) = minions_engine::ort_net::call_stats::take_report(1.0) {
            println!("{r}");
        }
        return Ok(());
    }

    println!("timing (trunk at batch 1, heads at batch {k}, {secs}s each):");
    let t_trunk = timed("trunk", &|| net.trunk(&planes, 1).map(|_| ()))?;
    let t_diff = timed("diffusion", &|| net.diffusion(&h_k, &decl, k).map(|_| ()))?;
    let t_energy = timed("energy", &|| net.energy(&h_k, &edecl, k).map(|_| ()))?;

    let per_expansion = t_trunk + t_steps as f64 * t_diff + t_energy;
    println!(
        "\nper expansion (1 trunk + {t_steps} diffusion + 1 energy): {:.2} ms -> {:.0}/s",
        per_expansion * 1000.0,
        1.0 / per_expansion
    );
    for sims in [100u32, 200] {
        let per_game = per_expansion * sims as f64 * 40.0;
        println!(
            "  at {sims} sims: {:.1}s of inference per game, {:.3} games/s/thread",
            per_game,
            1.0 / per_game
        );
    }
    Ok(())
}

/// Letters f, m, s -> a `Lattice::quick_stages` mask (fates 1, moves 2, spawns 4).
fn stage_mask(s: &str) -> Result<u8> {
    s.chars().try_fold(0u8, |m, c| match c {
        'f' => Ok(m | 1),
        'm' => Ok(m | 2),
        's' => Ok(m | 4),
        _ => bail!("quick stages: {s:?} (letters f, m, s)"),
    })
}

fn parse_diff_hex(s: &str) -> Result<u8> {
    let (qs, rs) = s
        .split_once(',')
        .ok_or_else(|| anyhow!("invalid hex '{s}' (expected q,r)"))?;
    let q: usize = qs.trim().parse()?;
    let r: usize = rs.trim().parse()?;
    ensure!(q < MAP_N && r < MAP_N, "hex ({q},{r}) out of bounds for N={MAP_N}");
    // Exact hex-metric isometry between minions-python `coords.py` (`dist = max(|dq|, |dr|, |dq-dr|)`)
    // and Rust `map.rs` (`dist = max(|dx|, |dy|, |dx+dy|)`): `(x, y) = (q, N - 1 - r)`.
    Ok(idx(q as u8, (MAP_N - 1 - r) as u8))
}

fn parse_diff_side(s: &str) -> Result<u8> {
    match s {
        "yellow" => Ok(0),
        "blue" => Ok(1),
        other => bail!("unknown side '{other}'"),
    }
}

fn parse_diff_attack(v: &JsonValue) -> Result<Attack> {
    if let Some(n) = v.as_u64() {
        ensure!(n <= u8::MAX as u64, "attack {n} out of u8 range");
        return Ok(Attack::Damage(n as u8));
    }
    if let Some(s) = v.as_str() {
        let stars = s.chars().filter(|&c| c == '*').count();
        ensure!(
            stars > 0 && stars == s.len() && stars <= u8::MAX as usize,
            "invalid symbolic attack '{s}'"
        );
        return Ok(Attack::Unsummon(stars as u8));
    }
    bail!("unsupported attack JSON value: {v}")
}

fn parse_diff_hand(arr: &JsonValue) -> Result<[u8; NUM_SPELLS]> {
    let mut counts = [0u8; NUM_SPELLS];
    let items = arr
        .as_array()
        .ok_or_else(|| anyhow!("expected hand array, got {arr}"))?;
    for v in items {
        let name = v
            .as_str()
            .ok_or_else(|| anyhow!("expected spell name string, got {v}"))?;
        let sp = SpellId::from_name(name)
            .ok_or_else(|| anyhow!("unknown spell name '{name}'"))?;
        counts[sp.index()] = counts[sp.index()].saturating_add(1);
    }
    Ok(counts)
}

fn hand_to_sorted_names(counts: &[u8; NUM_SPELLS]) -> Vec<&'static str> {
    let mut out = Vec::new();
    for i in 0..NUM_SPELLS {
        if counts[i] > 0 {
            let name = SpellId::from_u8(i as u8).expect("valid spell").name();
            for _ in 0..counts[i] {
                out.push(name);
            }
        }
    }
    out.sort_unstable();
    out
}

fn parse_diff_unit_def(uval: &JsonValue) -> Result<UnitDef> {
    let cost = uval["cost"].as_u64().unwrap_or(2) as u8;
    let rebate = uval["rebate"].as_u64().unwrap_or(1) as u8;
    let def = uval["defense"].as_u64().unwrap_or(1) as u8;
    let spd = uval["speed"].as_u64().unwrap_or(1) as u8;
    let rng = uval["range"].as_u64().unwrap_or(1) as u8;
    let ward = uval["ward"].as_u64().unwrap_or(0) > 0;
    let fly = uval["flying"].as_bool().unwrap_or(false);
    let lumb = uval["lumbering"].as_bool().unwrap_or(false);
    let pers = uval["persistent"].as_bool().unwrap_or(false);
    let spwn = uval["spawn"].as_bool().unwrap_or(false);
    let flurry = uval["flurry"].as_bool().unwrap_or(false);
    let blink = uval["blink"].as_bool().unwrap_or(false);
    let mut ts_mask = 0u8;
    if let Some(arr) = uval["terrain_spawn"].as_array() {
        for tv in arr {
            if let Some(name) = tv.as_str() {
                if let Some(kind) = TerrainKind::from_name(name) {
                    ts_mask |= kind.flag2_bit();
                }
            }
        }
    }
    let atk = parse_diff_attack(&uval["attack"])?;
    Ok(match atk {
        Attack::Damage(d) => UnitDef::new(cost, rebate, d, def, spd, rng, lumb, fly, pers, spwn)
            .with_keywords(flurry, blink)
            .with_ward(ward)
            .with_terrain_mask(ts_mask),
        Attack::Unsummon(k) => {
            UnitDef::new_unsummon_k(cost, rebate, k, def, spd, rng, lumb, fly, pers, spwn, blink)
                .with_ward(ward)
                .with_terrain_mask(ts_mask)
        }
    })
}

struct DiffUnitMeta {
    tpl_map: HashMap<String, Unit>,
    unit_names: HashMap<Unit, String>,
}

impl DiffUnitMeta {
    fn new() -> Self {
        let mut tpl_map = HashMap::new();
        let mut unit_names = HashMap::new();
        tpl_map.insert("necromancer".to_string(), Unit::NECROMANCER);
        tpl_map.insert("zombie".to_string(), Unit::ZOMBIE);
        unit_names.insert(Unit::NECROMANCER, "necromancer".to_string());
        unit_names.insert(Unit::ZOMBIE, "zombie".to_string());
        Self {
            tpl_map,
            unit_names,
        }
    }

    fn register(&mut self, tpl: &str, udef: UnitDef, slot_defs: &mut Vec<UnitDef>) -> Result<Unit> {
        if let Some(&u) = self.tpl_map.get(tpl) {
            return Ok(u);
        }
        let slot = if let Some(pos) = slot_defs.iter().position(|d| *d == udef) {
            pos
        } else {
            ensure!(
                slot_defs.len() < MAX_ROSTER_SLOTS,
                "spell-diff case exceeded MAX_ROSTER_SLOTS={MAX_ROSTER_SLOTS}"
            );
            slot_defs.push(udef);
            slot_defs.len() - 1
        };
        let u = Unit::from_index((2 + slot) as u8)
            .ok_or_else(|| anyhow!("invalid unit slot {slot}"))?;
        if !tpl.is_empty() {
            self.tpl_map.insert(tpl.to_string(), u);
            self.unit_names.entry(u).or_insert_with(|| tpl.to_string());
        }
        Ok(u)
    }

    fn lookup(&self, tpl: &str) -> Result<Unit> {
        self.tpl_map
            .get(tpl)
            .copied()
            .ok_or_else(|| anyhow!("unknown template_id '{tpl}' in spell-diff"))
    }
}

fn build_diff_state(case: &JsonValue) -> Result<(MinionsState, DiffUnitMeta)> {
    let init = &case["init"];
    let seed = case["seed"].as_u64().unwrap_or(0);
    let wave = case["wave"].as_u64().unwrap_or(1);
    let active_mask = u8::try_from(wave)
        .ok()
        .filter(|&w| w >= 1)
        .and_then(try_spell_mask_for_wave)
        .ok_or_else(|| anyhow!("invalid spell-diff wave {wave} (expected 1..={MAX_SPELLS_WAVE})"))?;
    let adv_necro = case["advanced_necromancers"].as_bool().unwrap_or(false);
    let side = parse_diff_side(
        init["turn"]
            .as_str()
            .ok_or_else(|| anyhow!("missing init.turn"))?,
    )?;
    let mut necros = [NECRO_BASIC; 2];
    for (s_idx, col) in [(0usize, "yellow"), (1usize, "blue")] {
        if let Some(name) = case["necros"][col].as_str() {
            if let Some(spec) = NecroSpec::from_name(name) {
                necros[s_idx] = spec;
            }
        }
    }

    let mut slot_defs: Vec<UnitDef> = Vec::new();
    let mut umeta = DiffUnitMeta::new();
    if let Some(tpls) = case["templates"].as_object() {
        let mut keys: Vec<&String> = tpls.keys().collect();
        keys.sort();
        for tpl in keys {
            if tpl == "necromancer" || tpl == "zombie" {
                continue;
            }
            let udef = parse_diff_unit_def(&tpls[tpl])?;
            let _ = umeta.register(tpl, udef, &mut slot_defs)?;
        }
    }

    let units_map = init["units"]
        .as_object()
        .ok_or_else(|| anyhow!("missing init.units object"))?;
    let mut placed: Vec<(u8, u8, Unit, u16, bool, bool, bool)> = Vec::new();
    for (hex_str, uval) in units_map {
        let cell = parse_diff_hex(hex_str)?;
        let team = parse_diff_side(
            uval["team"]
                .as_str()
                .ok_or_else(|| anyhow!("missing unit team at {hex_str}"))?,
        )?;
        let tpl = uval["template_id"].as_str().unwrap_or("");
        let dmg = uval["damage"].as_u64().unwrap_or(0) as u16;
        let exhausted = uval["exhausted"].as_bool().unwrap_or(false);
        let attacked = uval["attacked"].as_bool().unwrap_or(false);
        let moved = uval["moved"].as_bool().unwrap_or(false);
        let unit = if tpl == "necromancer" {
            if let Some(nt) = uval["necromancer_type"].as_str() {
                if let Some(spec) = NecroSpec::from_name(nt) {
                    necros[team as usize] = spec;
                }
            }
            if let Some(d) = uval["defense"].as_u64() {
                necros[team as usize].def.defense = d as u8;
            }
            Unit::NECROMANCER
        } else if tpl == "zombie" {
            Unit::ZOMBIE
        } else if let Some(&existing) = umeta.tpl_map.get(tpl) {
            existing
        } else {
            let udef = parse_diff_unit_def(uval)?;
            umeta.register(tpl, udef, &mut slot_defs)?
        };
        placed.push((cell, team, unit, dmg, exhausted, attacked, moved));
    }

    let roster = UnitTable::from_slice(&slot_defs);
    let avail_mask = roster.all_buyable_mask();
    let mut state = MinionsState::with_map_and_bid(0, 0, 0)
        .with_roster(roster, [avail_mask, avail_mask])
        .with_necros(necros)
        .with_adv_necro_sel(adv_necro);
    if let Some(ptw) = case["points_to_win"].as_u64() {
        state = state.with_points_to_win(ptw as u8);
    }
    state.cells = [0; NUM_CELLS];
    state.pstate = [0; NUM_CELLS];
    state.side = side;
    state.phase = PHASE_ATTACK;
    state.turn = init["turn_number"].as_u64().unwrap_or(1).saturating_sub(1) as u16;
    let active_col = if side == 0 { "yellow" } else { "blue" };
    state.spawn_locked = if let Some(b) = init["spawn_locked"].as_bool() {
        b
    } else if let Some(obj) = init["spawn_locked"].as_object() {
        obj.get(active_col)
            .and_then(JsonValue::as_bool)
            .unwrap_or(false)
    } else {
        false
    };
    if let Some(water_arr) = init["water"].as_array() {
        let mut wb = 0u128;
        for hv in water_arr {
            let hs = hv
                .as_str()
                .ok_or_else(|| anyhow!("expected water hex string"))?;
            wb |= bit(parse_diff_hex(hs)?);
        }
        state.water = wb;
    }
    if let Some(gy_arr) = init["graveyards"].as_array() {
        let mut gb = 0u128;
        for hv in gy_arr {
            let hs = hv
                .as_str()
                .ok_or_else(|| anyhow!("expected graveyard hex string"))?;
            gb |= bit(parse_diff_hex(hs)?);
        }
        state.graveyards = gb;
    }
    if let Some(m_obj) = init["money"].as_object() {
        state.money[0] = m_obj
            .get("yellow")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as u16;
        state.money[1] = m_obj
            .get("blue")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as u16;
    }
    if let Some(r_obj) = init["reinforcements"].as_object() {
        state.reinforcements = [[0; NUM_BUYABLE]; 2];
        for (s_idx, col) in [(0usize, "yellow"), (1usize, "blue")] {
            if let Some(arr) = r_obj.get(col).and_then(JsonValue::as_array) {
                for tv in arr {
                    let tpl = tv
                        .as_str()
                        .ok_or_else(|| anyhow!("expected reinforcement template string"))?;
                    let u = umeta.lookup(tpl)?;
                    let slot = u
                        .reinforcement_slot()
                        .ok_or_else(|| anyhow!("non-buyable reinforcement '{tpl}'"))?;
                    state.reinforcements[s_idx][slot] =
                        state.reinforcements[s_idx][slot].saturating_add(1);
                }
            }
        }
    }

    let mut sp = SpellState::empty_hands(active_mask, false, seed);
    sp.mana = init["mana"][active_col].as_i64().unwrap_or(0) as i8;
    sp.inf_mana = init["infinite_mana"][active_col].as_bool().unwrap_or(false);
    if let Some(rs_obj) = init["repeat_spell"].as_object() {
        sp.repeat_spell = rs_obj
            .get(active_col)
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
    } else if let Some(rs_b) = init["repeat_spell"].as_bool() {
        sp.repeat_spell = rs_b;
    }
    sp.mana_drains = [
        init["mana_drains"]["yellow"].as_u64().unwrap_or(0) as u8,
        init["mana_drains"]["blue"].as_u64().unwrap_or(0) as u8,
    ];
    if let Some(t_obj) = init
        .get("terrain")
        .or_else(|| init.get("terrains"))
        .and_then(JsonValue::as_object)
    {
        for kind in TerrainKind::ALL {
            if let Some(hv) = t_obj.get(kind.name()) {
                if let Some(hs) = hv.as_str() {
                    sp.terrains[kind.index()] = parse_diff_hex(hs)?;
                }
            }
        }
    }
    if let Some(b_obj) = init["blockades"].as_object() {
        for (s_idx, col) in [(0usize, "yellow"), (1usize, "blue")] {
            if let Some(arr) = b_obj.get(col).and_then(JsonValue::as_array) {
                for hv in arr {
                    let hs = hv
                        .as_str()
                        .ok_or_else(|| anyhow!("expected blockade hex string"))?;
                    sp.blockades[s_idx] |= bit(parse_diff_hex(hs)?);
                }
            }
        }
    }
    if let Some(b) = init["terrain_necro_just_picked"].as_bool() {
        sp.terrain_necro_just_picked[side as usize] = b;
    } else if let Some(obj) = init["terrain_necro_just_picked"].as_object() {
        sp.terrain_necro_just_picked = [
            obj.get("yellow").and_then(JsonValue::as_bool).unwrap_or(false),
            obj.get("blue").and_then(JsonValue::as_bool).unwrap_or(false),
        ];
    }
    if let Some(fb_arr) = init["force_back"]
        .as_object()
        .and_then(|o| o.get(active_col))
        .and_then(JsonValue::as_array)
        .or_else(|| init["force_back"].as_array())
    {
        for hv in fb_arr {
            let hs = hv
                .as_str()
                .ok_or_else(|| anyhow!("expected force_back hex string"))?;
            sp.force_backed |= bit(parse_diff_hex(hs)?);
        }
    }
    {
        let c = sp.cold_mut();
        c.hands[0] = parse_diff_hand(&init["hands"]["yellow"])?;
        c.hands[1] = parse_diff_hand(&init["hands"]["blue"])?;
    }
    state.spells_enabled = true;
    state.spells = Some(Box::new(sp));
    let nu = state.necros_used;
    state = state.with_necros_used(nu);
    if let Some(np_obj) = init["necro_pick_pending"].as_object() {
        let p0 = np_obj
            .get("yellow")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let p1 = np_obj
            .get("blue")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        state = state.with_necro_pick_pending([p0, p1]);
    }
    if let Some(nu_obj) = init["necros_used"].as_object() {
        let u0 = nu_obj.get("yellow").and_then(JsonValue::as_u64).unwrap_or(0) as u8;
        let u1 = nu_obj.get("blue").and_then(JsonValue::as_u64).unwrap_or(0) as u8;
        state = state.with_necros_used([u0, u1]);
    }

    for (cell, team, unit, dmg, exhausted, attacked, moved) in placed {
        state.cells[cell as usize] = encode_cell(team, unit);
        if team == side {
            let mut ps = 0u8;
            if moved {
                ps |= MOVED;
            }
            if attacked {
                ps |= ATTACKED;
            }
            if exhausted {
                ps |= EXHAUSTED;
            }
            state.pstate[cell as usize] = ps;
        } else {
            state.pstate[cell as usize] = (dmg.min(31) as u8) << 3;
            if let Some(sp) = state.spells.as_deref_mut() {
                sp.dmg_hi[cell as usize] = dmg;
            }
        }
    }
    Ok((state, umeta))
}

fn parse_diff_move(
    case_id: u64,
    t_idx: usize,
    a_idx: usize,
    aval: &JsonValue,
    umeta: &DiffUnitMeta,
) -> Result<MinionsMove> {
    let kind = aval["kind"].as_str().unwrap_or("");
    match kind {
        "cast" => {
            let sp_name = aval["spell"].as_str().unwrap_or("");
            let sp = SpellId::from_name(sp_name).ok_or_else(|| {
                anyhow!("case {case_id} turn {t_idx} act {a_idx}: unknown spell '{sp_name}'")
            })?;
            let target = match aval["target_hex"].as_str() {
                Some(h) => parse_diff_hex(h)?,
                None => NO_CELL,
            };
            Ok(MinionsMove::CastSpell { spell: sp, target })
        }
        "cast2" => {
            let sp_name = aval["spell"].as_str().unwrap_or("");
            let sp = SpellId::from_name(sp_name).ok_or_else(|| {
                anyhow!("case {case_id} turn {t_idx} act {a_idx}: unknown spell '{sp_name}'")
            })?;
            let target = parse_diff_hex(
                aval["target_hex"]
                    .as_str()
                    .ok_or_else(|| anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing target_hex"))?,
            )?;
            let target2 = if sp == SpellId::WildCard {
                match aval["choice"].as_str() {
                    Some("damage") => WILD_CARD_MODE_DAMAGE,
                    Some("unsummon") => WILD_CARD_MODE_UNSUMMON,
                    Some("move") | None => {
                        let target2_str = aval["target2_hex"]
                            .as_str()
                            .or_else(|| aval["dest_hex"].as_str())
                            .ok_or_else(|| {
                                anyhow!(
                                    "case {case_id} turn {t_idx} act {a_idx}: missing target2_hex/dest_hex for wild_card"
                                )
                            })?;
                        match target2_str {
                            "damage" => WILD_CARD_MODE_DAMAGE,
                            "unsummon" => WILD_CARD_MODE_UNSUMMON,
                            _ => parse_diff_hex(target2_str)?,
                        }
                    }
                    Some(_) => NO_CELL,
                }
            } else {
                let target2_str = aval["target2_hex"]
                    .as_str()
                    .or_else(|| aval["dest_hex"].as_str())
                    .ok_or_else(|| {
                        anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing target2_hex/dest_hex")
                    })?;
                parse_diff_hex(target2_str)?
            };
            Ok(MinionsMove::CastSpell2 {
                spell: sp,
                target,
                target2,
            })
        }
        "cast3" => {
            let sp_name = aval["spell"].as_str().unwrap_or("");
            let sp = SpellId::from_name(sp_name).ok_or_else(|| {
                anyhow!("case {case_id} turn {t_idx} act {a_idx}: unknown spell '{sp_name}'")
            })?;
            let target = parse_diff_hex(
                aval["target_hex"]
                    .as_str()
                    .ok_or_else(|| anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing target_hex"))?,
            )?;
            let target2_str = aval["target2_hex"]
                .as_str()
                .or_else(|| aval["dest_hex"].as_str())
                .ok_or_else(|| {
                    anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing target2_hex/dest_hex")
                })?;
            let target2 = parse_diff_hex(target2_str)?;
            let arg = if let Some(tname) = aval["terrain"].as_str() {
                TerrainKind::from_name(tname).ok_or_else(|| {
                    anyhow!("case {case_id} turn {t_idx} act {a_idx}: unknown terrain '{tname}'")
                })? as u8
            } else {
                aval["arg"].as_u64().ok_or_else(|| {
                    anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing terrain/arg for cast3")
                })? as u8
            };
            Ok(MinionsMove::CastSpell3 {
                spell: sp,
                target,
                target2,
                arg,
            })
        }
        "spawn_terrain" => {
            let unit_str = aval["unit_hex"]
                .as_str()
                .or_else(|| aval["source_hex"].as_str())
                .or_else(|| aval["from_hex"].as_str())
                .ok_or_else(|| {
                    anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing unit_hex/source_hex")
                })?;
            let unit = parse_diff_hex(unit_str)?;
            let dst_str = aval["dest_hex"]
                .as_str()
                .or_else(|| aval["dst_hex"].as_str())
                .or_else(|| aval["to_hex"].as_str())
                .ok_or_else(|| {
                    anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing dest_hex/dst_hex")
                })?;
            let dst = parse_diff_hex(dst_str)?;
            let terrain = if let Some(tname) = aval["terrain"].as_str() {
                TerrainKind::from_name(tname).ok_or_else(|| {
                    anyhow!("case {case_id} turn {t_idx} act {a_idx}: unknown terrain '{tname}'")
                })? as u8
            } else {
                aval["terrain"].as_u64().ok_or_else(|| {
                    anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing terrain")
                })? as u8
            };
            Ok(MinionsMove::SpawnTerrain { unit, terrain, dst })
        }
        "pick_necro" => {
            let slot = if let Some(s) = aval["slot"].as_u64() {
                s as u8
            } else if let Some(name) = aval["necro"].as_str() {
                let lower = name.trim().to_ascii_lowercase();
                ADV_NECRO_FULL_NAMES
                    .iter()
                    .position(|&n| n == lower)
                    .ok_or_else(|| {
                        anyhow!("case {case_id} turn {t_idx} act {a_idx}: unknown necro '{name}'")
                    })? as u8
            } else {
                bail!("case {case_id} turn {t_idx} act {a_idx}: missing slot/necro for pick_necro");
            };
            Ok(MinionsMove::PickNecro(slot))
        }
        "discard" => {
            let sp_name = aval["spell"].as_str().unwrap_or("");
            let sp = SpellId::from_name(sp_name).ok_or_else(|| {
                anyhow!("case {case_id} turn {t_idx} act {a_idx}: unknown spell '{sp_name}'")
            })?;
            Ok(MinionsMove::DiscardSpell { spell: sp })
        }
        "move" => {
            let from = parse_diff_hex(
                aval["from_hex"]
                    .as_str()
                    .ok_or_else(|| anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing from_hex"))?,
            )?;
            let to = parse_diff_hex(
                aval["to_hex"]
                    .as_str()
                    .ok_or_else(|| anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing to_hex"))?,
            )?;
            Ok(MinionsMove::Move { from, to })
        }
        "cycle" => {
            let arr = aval["cells"]
                .as_array()
                .ok_or_else(|| anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing cells"))?;
            let mut cyc = Vec::with_capacity(arr.len());
            for hv in arr {
                let hs = hv.as_str().ok_or_else(|| {
                    anyhow!("case {case_id} turn {t_idx} act {a_idx}: bad cycle hex")
                })?;
                cyc.push(parse_diff_hex(hs)?);
            }
            Ok(MinionsMove::cycle(&cyc))
        }
        "attack" => {
            let from = parse_diff_hex(
                aval["from_hex"]
                    .as_str()
                    .ok_or_else(|| anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing from_hex"))?,
            )?;
            let to = parse_diff_hex(
                aval["to_hex"]
                    .as_str()
                    .ok_or_else(|| anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing to_hex"))?,
            )?;
            Ok(MinionsMove::Attack { from, to })
        }
        "attack_split" => {
            let from = parse_diff_hex(
                aval["from_hex"]
                    .as_str()
                    .ok_or_else(|| anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing from_hex"))?,
            )?;
            let to = parse_diff_hex(
                aval["to_hex"]
                    .as_str()
                    .ok_or_else(|| anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing to_hex"))?,
            )?;
            let dmg = aval["dmg"]
                .as_u64()
                .or_else(|| aval["amount"].as_u64())
                .ok_or_else(|| {
                    anyhow!(
                        "case {case_id} turn {t_idx} act {a_idx}: missing dmg/amount for attack_split"
                    )
                })? as u8;
            Ok(MinionsMove::AttackSplit { from, to, dmg })
        }
        "buy" => {
            let tpl = aval["template_id"]
                .as_str()
                .ok_or_else(|| anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing template_id"))?;
            Ok(MinionsMove::Buy(umeta.lookup(tpl)?))
        }
        "spawn" => {
            let tpl = aval["template_id"]
                .as_str()
                .ok_or_else(|| anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing template_id"))?;
            let at = parse_diff_hex(
                aval["at_hex"]
                    .as_str()
                    .or_else(|| aval["dest_hex"].as_str())
                    .ok_or_else(|| anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing at_hex"))?,
            )?;
            Ok(MinionsMove::Spawn {
                unit: umeta.lookup(tpl)?,
                at,
            })
        }
        "exile" => {
            let at = parse_diff_hex(
                aval["target_hex"]
                    .as_str()
                    .or_else(|| aval["at_hex"].as_str())
                    .ok_or_else(|| anyhow!("case {case_id} turn {t_idx} act {a_idx}: missing target_hex"))?,
            )?;
            Ok(MinionsMove::Exile { at })
        }
        "end_phase" => Ok(MinionsMove::EndPhase),
        "resign" => Ok(MinionsMove::Resign),
        other => bail!("case {case_id} turn {t_idx} act {a_idx}: unknown kind '{other}'"),
    }
}

fn verify_diff_snapshot(
    case_id: u64,
    label: &str,
    state: &MinionsState,
    snap: &JsonValue,
    umeta: &DiffUnitMeta,
) -> Result<()> {
    let exp_side = parse_diff_side(
        snap["turn"]
            .as_str()
            .ok_or_else(|| anyhow!("case {case_id} {label}: missing turn"))?,
    )?;
    ensure!(
        state.side == exp_side,
        "case {case_id} {label}: side mismatch rust={} py={exp_side}",
        state.side
    );
    let sp = state
        .spells
        .as_deref()
        .ok_or_else(|| anyhow!("case {case_id} {label}: missing SpellState"))?;
    let active_col = if exp_side == 0 { "yellow" } else { "blue" };
    let exp_mana = snap["mana"][active_col].as_i64().unwrap_or(0) as i8;
    ensure!(
        sp.mana == exp_mana,
        "case {case_id} {label}: active mana mismatch rust={} py={exp_mana}",
        sp.mana
    );
    let exp_inf = snap["infinite_mana"][active_col].as_bool().unwrap_or(false);
    ensure!(
        sp.inf_mana == exp_inf,
        "case {case_id} {label}: active inf_mana mismatch rust={} py={exp_inf}",
        sp.inf_mana
    );
    if let Some(rs_obj) = snap["repeat_spell"].as_object() {
        if let Some(exp_rs) = rs_obj.get(active_col).and_then(JsonValue::as_bool) {
            ensure!(
                sp.repeat_spell == exp_rs,
                "case {case_id} {label}: active repeat_spell mismatch rust={} py={exp_rs}",
                sp.repeat_spell
            );
        }
    } else if let Some(exp_rs) = snap["repeat_spell"].as_bool() {
        ensure!(
            sp.repeat_spell == exp_rs,
            "case {case_id} {label}: active repeat_spell mismatch rust={} py={exp_rs}",
            sp.repeat_spell
        );
    }
    if let Some(m_obj) = snap["money"].as_object() {
        for (s_idx, col) in [(0usize, "yellow"), (1usize, "blue")] {
            if let Some(exp_m) = m_obj.get(col).and_then(JsonValue::as_u64) {
                ensure!(
                    u64::from(state.money[s_idx]) == exp_m,
                    "case {case_id} {label}: money[{col}] mismatch rust={} py={exp_m}",
                    state.money[s_idx]
                );
            }
        }
    }
    if let Some(r_obj) = snap["reinforcements"].as_object() {
        for (s_idx, col) in [(0usize, "yellow"), (1usize, "blue")] {
            if let Some(arr) = r_obj.get(col).and_then(JsonValue::as_array) {
                let mut exp_counts = [0u8; NUM_BUYABLE];
                for tv in arr {
                    let tpl = tv
                        .as_str()
                        .ok_or_else(|| anyhow!("case {case_id} {label}: bad reinforcement"))?;
                    let u = umeta.lookup(tpl)?;
                    let slot = u
                        .reinforcement_slot()
                        .ok_or_else(|| anyhow!("non-buyable reinforcement '{tpl}'"))?;
                    exp_counts[slot] = exp_counts[slot].saturating_add(1);
                }
                for u in BUYABLE {
                    let slot = u.reinforcement_slot().unwrap();
                    ensure!(
                        state.reinforcements[s_idx][slot] == exp_counts[slot],
                        "case {case_id} {label}: reinforcements[{col}][{:?}] mismatch rust={} py={}",
                        u,
                        state.reinforcements[s_idx][slot],
                        exp_counts[slot]
                    );
                }
            }
        }
    }
    for (s_idx, col) in [(0usize, "yellow"), (1usize, "blue")] {
        let exp_dr = snap["mana_drains"][col].as_u64().unwrap_or(0) as u8;
        ensure!(
            sp.mana_drains[s_idx] == exp_dr,
            "case {case_id} {label}: mana_drains[{col}] mismatch rust={} py={exp_dr}",
            sp.mana_drains[s_idx]
        );
        let exp_hand = parse_diff_hand(&snap["hands"][col])?;
        ensure!(
            sp.cold.hands[s_idx] == exp_hand,
            "case {case_id} {label}: hands[{col}] mismatch rust={:?} py={:?}",
            hand_to_sorted_names(&sp.cold.hands[s_idx]),
            hand_to_sorted_names(&exp_hand),
        );
    }
    if let Some(sc_obj) = snap["scores"].as_object() {
        for (s_idx, col) in [(0usize, "yellow"), (1usize, "blue")] {
            if let Some(exp_sc) = sc_obj.get(col).and_then(JsonValue::as_u64) {
                ensure!(
                    u64::from(state.scores[s_idx]) == exp_sc,
                    "case {case_id} {label}: scores[{col}] mismatch rust={} py={exp_sc}",
                    state.scores[s_idx]
                );
            }
        }
    }
    if let Some(exp_w) = snap["winner"].as_str() {
        let exp_code = match exp_w {
            "yellow" => 1u8,
            "blue" => 2u8,
            "draw" => 3u8,
            _ => 0u8,
        };
        ensure!(
            state.winner == exp_code,
            "case {case_id} {label}: winner mismatch rust={} py={exp_w}({exp_code})",
            state.winner
        );
    }
    if let Some(units) = snap["units"].as_object() {
        let mut seen_cells = 0usize;
        for (hex_str, uval) in units {
            let cell = parse_diff_hex(hex_str)?;
            let (side, unit) = state
                .piece_at(cell)
                .ok_or_else(|| anyhow!("case {case_id} {label}: missing Rust unit at {hex_str}"))?;
            let exp_team = parse_diff_side(uval["team"].as_str().unwrap_or(""))?;
            ensure!(
                side == exp_team,
                "case {case_id} {label}: team mismatch at {hex_str} rust={side} py={exp_team}"
            );
            if let Some(tpl) = uval["template_id"].as_str() {
                if let Ok(exp_u) = umeta.lookup(tpl) {
                    ensure!(
                        unit == exp_u,
                        "case {case_id} {label}: unit mismatch at {hex_str} rust={unit:?} py={exp_u:?} ({tpl})"
                    );
                }
            }
            let eff = state.effective_stats_at(cell);
            let exp_def = uval["defense"].as_u64().unwrap_or(0) as u16;
            let exp_atk = parse_diff_attack(&uval["attack"])?;
            let exp_ward = uval["ward"].as_u64().unwrap_or(0) as u8;
            let exp_spd = uval["speed"].as_u64().unwrap_or(0) as u8;
            let exp_rng = uval["range"].as_u64().unwrap_or(0) as u8;
            let exp_fly = uval["flying"].as_bool().unwrap_or(false);
            let exp_lumb = uval["lumbering"].as_bool().unwrap_or(false);
            let exp_pers = uval["persistent"].as_bool().unwrap_or(false);
            let exp_dmg = uval["damage"].as_u64().unwrap_or(0) as u16;
            let got_dmg = if side == state.side {
                0
            } else {
                state.damage_on(cell)
            };
            ensure!(
                eff.defense == exp_def
                    && eff.attack == exp_atk
                    && eff.ward == exp_ward
                    && eff.speed == exp_spd
                    && eff.range == exp_rng
                    && eff.flying == exp_fly
                    && eff.lumbering == exp_lumb
                    && eff.persistent == exp_pers
                    && got_dmg == exp_dmg,
                "case {case_id} {label}: unit stat mismatch at {hex_str}: rust=(def={}, atk={:?}, ward={}, spd={}, rng={}, fly={}, lumb={}, pers={}, dmg={}) py=(def={exp_def}, atk={exp_atk:?}, ward={exp_ward}, spd={exp_spd}, rng={exp_rng}, fly={exp_fly}, lumb={exp_lumb}, pers={exp_pers}, dmg={exp_dmg})",
                eff.defense,
                eff.attack,
                eff.ward,
                eff.speed,
                eff.range,
                eff.flying,
                eff.lumbering,
                eff.persistent,
                got_dmg,
            );
            if let Some(exp_spwn) = uval["spawn"].as_bool() {
                ensure!(
                    eff.spawn == exp_spwn,
                    "case {case_id} {label}: spawn stat mismatch at {hex_str} rust={} py={exp_spwn}",
                    eff.spawn
                );
            }
            if let Some(exp_cs) = uval["crit_stacks"].as_u64() {
                ensure!(
                    u64::from(sp.crit_stacks[cell as usize]) == exp_cs,
                    "case {case_id} {label}: crit_stacks mismatch at {hex_str} rust={} py={exp_cs}",
                    sp.crit_stacks[cell as usize]
                );
            }
            let dur = state.unit_dur_at(cell);
            if let Some(exp_b) = uval["banner_count"].as_u64() {
                let got_b = state.banner_count_at(cell as usize);
                ensure!(
                    u64::from(got_b) == exp_b,
                    "case {case_id} {label}: banner_count mismatch at {hex_str} rust={got_b} py={exp_b}"
                );
            }
            if let Some(exp_t) = uval["taunt"].as_bool() {
                ensure!(
                    dur.has_taunt() == exp_t,
                    "case {case_id} {label}: taunt mismatch at {hex_str} rust={} py={exp_t}",
                    dur.has_taunt()
                );
            }
            if let Some(exp_st) = uval["sticky"].as_bool() {
                ensure!(
                    dur.has_sticky() == exp_st,
                    "case {case_id} {label}: sticky mismatch at {hex_str} rust={} py={exp_st}",
                    dur.has_sticky()
                );
            }
            if let Some(exp_u) = uval["undying"].as_bool() {
                ensure!(
                    dur.has_undying() == exp_u,
                    "case {case_id} {label}: undying mismatch at {hex_str} rust={} py={exp_u}",
                    dur.has_undying()
                );
            }
            if let Some(exp_a) = uval["absorb"].as_u64() {
                ensure!(
                    u64::from(dur.absorb_count()) == exp_a,
                    "case {case_id} {label}: absorb mismatch at {hex_str} rust={} py={exp_a}",
                    dur.absorb_count()
                );
            }
            if let Some(exp_sc) = uval["soul_catcher"].as_u64() {
                ensure!(
                    u64::from(dur.soul_catcher_count()) == exp_sc,
                    "case {case_id} {label}: soul_catcher mismatch at {hex_str} rust={} py={exp_sc}",
                    dur.soul_catcher_count()
                );
            }
            if let Some(exp_d) = uval["impending_doom"].as_u64() {
                ensure!(
                    u64::from(dur.doom_count()) == exp_d,
                    "case {case_id} {label}: impending_doom mismatch at {hex_str} rust={} py={exp_d}",
                    dur.doom_count()
                );
            }
            if let Some(exp_fb) = uval["force_backed"].as_bool() {
                ensure!(
                    state.is_force_backed(cell) == exp_fb,
                    "case {case_id} {label}: force_backed mismatch at {hex_str} rust={} py={exp_fb}",
                    state.is_force_backed(cell)
                );
            }
            if side == state.side {
                let ps = state.pstate[cell as usize];
                if let Some(exp_exh) = uval["exhausted"].as_bool() {
                    ensure!(
                        (ps & EXHAUSTED != 0) == exp_exh,
                        "case {case_id} {label}: exhausted mismatch at {hex_str} rust={} py={exp_exh}",
                        ps & EXHAUSTED != 0
                    );
                }
                if let Some(exp_atk_f) = uval["attacked"].as_bool() {
                    ensure!(
                        (ps & ATTACKED != 0) == exp_atk_f,
                        "case {case_id} {label}: attacked mismatch at {hex_str} rust={} py={exp_atk_f}",
                        ps & ATTACKED != 0
                    );
                }
                if let Some(exp_mov) = uval["moved"].as_bool() {
                    ensure!(
                        (ps & MOVED != 0) == exp_mov,
                        "case {case_id} {label}: moved mismatch at {hex_str} rust={} py={exp_mov}",
                        ps & MOVED != 0
                    );
                }
                if let Some(exp_rem) = uval["flurry_remaining"].as_u64() {
                    let got_rem = state.remaining_attack_capacity(cell, unit);
                    ensure!(
                        u64::from(got_rem) == exp_rem,
                        "case {case_id} {label}: flurry_remaining mismatch at {hex_str} rust={got_rem} py={exp_rem}"
                    );
                }
            }
            seen_cells += 1;
        }
        let rust_units = state.cells.iter().filter(|&&c| c != 0).count();
        ensure!(
            rust_units == seen_cells,
            "case {case_id} {label}: unit count mismatch rust={rust_units} py={seen_cells}"
        );
    }
    if let Some(t_obj) = snap
        .get("terrain")
        .or_else(|| snap.get("terrains"))
        .and_then(JsonValue::as_object)
    {
        for kind in TerrainKind::ALL {
            let exp_cell = match t_obj.get(kind.name()).and_then(JsonValue::as_str) {
                Some(hs) => parse_diff_hex(hs)?,
                None => NO_CELL,
            };
            let got_cell = sp.terrains[kind.index()];
            ensure!(
                got_cell == exp_cell,
                "case {case_id} {label}: terrain[{}] mismatch rust={} py={}",
                kind.name(),
                got_cell,
                exp_cell
            );
        }
    }
    if let Some(b_obj) = snap["blockades"].as_object() {
        for (s_idx, col) in [(0usize, "yellow"), (1usize, "blue")] {
            let mut exp_bb = 0u128;
            if let Some(arr) = b_obj.get(col).and_then(JsonValue::as_array) {
                for hv in arr {
                    let hs = hv
                        .as_str()
                        .ok_or_else(|| anyhow!("case {case_id} {label}: bad blockade hex"))?;
                    exp_bb |= bit(parse_diff_hex(hs)?);
                }
            }
            ensure!(
                sp.blockades[s_idx] == exp_bb,
                "case {case_id} {label}: blockades[{col}] mismatch rust={:#x} py={:#x}",
                sp.blockades[s_idx],
                exp_bb
            );
        }
    }
    if let Some(fb_arr) = snap["force_back"]
        .as_object()
        .and_then(|o| o.get(active_col))
        .and_then(JsonValue::as_array)
        .or_else(|| snap["force_back"].as_array())
    {
        let mut exp_fb = 0u128;
        for hv in fb_arr {
            let hs = hv
                .as_str()
                .ok_or_else(|| anyhow!("case {case_id} {label}: bad force_back hex"))?;
            exp_fb |= bit(parse_diff_hex(hs)?);
        }
        ensure!(
            sp.force_backed == exp_fb,
            "case {case_id} {label}: force_back mismatch rust={:#x} py={:#x}",
            sp.force_backed,
            exp_fb
        );
    }
    Ok(())
}

fn run_spell_diff() -> Result<()> {
    let reader = BufReader::new(stdin().lock());
    let mut total = 0usize;
    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let case: JsonValue = json_from_str(trimmed)
            .map_err(|e| anyhow!("invalid JSON on line {}: {e}", line_idx + 1))?;
        let case_id = case["case_id"].as_u64().unwrap_or(line_idx as u64);
        let (mut state, umeta) = build_diff_state(&case)?;
        verify_diff_snapshot(case_id, "init", &state, &case["init"], &umeta)?;

        let turns = case["turns"]
            .as_array()
            .ok_or_else(|| anyhow!("case {case_id}: missing turns array"))?;
        for (t_idx, tval) in turns.iter().enumerate() {
            let mover = parse_diff_side(
                tval["mover"]
                    .as_str()
                    .ok_or_else(|| anyhow!("case {case_id} turn {t_idx}: missing mover"))?,
            )?;
            ensure!(
                state.side == mover,
                "case {case_id} turn {t_idx}: mover mismatch rust={} py={mover}",
                state.side
            );
            let acts = tval["actions"]
                .as_array()
                .ok_or_else(|| anyhow!("case {case_id} turn {t_idx}: missing actions"))?;
            for (a_idx, aval) in acts.iter().enumerate() {
                let kind = aval["kind"].as_str().unwrap_or("");
                if kind == "reject" {
                    let inner = &aval["action"];
                    let mv = parse_diff_move(case_id, t_idx, a_idx, inner, &umeta)?;
                    ensure!(
                        !Minions::is_legal(&state, &mv),
                        "case {case_id} turn {t_idx} act {a_idx}: Rust ACCEPTED Python-rejected move {mv} (phase={}, mana={})",
                        state.phase,
                        state.spells.as_deref().map_or(0, |s| s.mana),
                    );
                    continue;
                }
                if kind == "spawn" && state.phase == PHASE_ATTACK && !state.spawn_locked {
                    state = Minions::apply(&state, &MinionsMove::EndPhase);
                    debug_assert_eq!(state.phase, PHASE_SPAWN);
                }
                let mv = parse_diff_move(case_id, t_idx, a_idx, aval, &umeta)?;
                ensure!(
                    Minions::is_legal(&state, &mv),
                    "case {case_id} turn {t_idx} act {a_idx}: Rust rejected legal Python move {mv} (phase={}, mana={}, inf_mana={})",
                    state.phase,
                    state.spells.as_deref().map_or(0, |s| s.mana),
                    state.spells.as_deref().is_some_and(|s| s.inf_mana),
                );
                if case["wave"].as_u64().unwrap_or(1) >= 6 {
                    let mv_rot = mv.rotated();
                    ensure!(
                        mv_rot.rotated() == mv,
                        "case {case_id} turn {t_idx} act {a_idx}: move rotated().rotated() != mv for {mv}"
                    );
                    let st_rot = state.rotated();
                    ensure!(
                        Minions::is_legal(&st_rot, &mv_rot),
                        "case {case_id} turn {t_idx} act {a_idx}: rotated state rejected rotated move {mv_rot}"
                    );
                }
                state = Minions::apply(&state, &mv);
                if kind == "cast" || kind == "cast2" || kind == "cast3" {
                    if let Some(exp_m) = aval["mana_after"].as_i64() {
                        let got_m = state.spells.as_deref().map_or(0, |s| s.mana);
                        ensure!(
                            i64::from(got_m) == exp_m,
                            "case {case_id} turn {t_idx} act {a_idx} ({mv}): mana_after mismatch rust={got_m} py={exp_m}"
                        );
                    }
                }
                if let Some(snap) = aval.get("snapshot").filter(|v| v.is_object()) {
                    verify_diff_snapshot(
                        case_id,
                        &format!("turn_{t_idx}_act_{a_idx}"),
                        &state,
                        snap,
                        &umeta,
                    )?;
                }
            }

            // Mirror pre-end_turn shield padding when (-mana) > hand_size.
            if let Some(sp) = state.spells.as_deref_mut() {
                if sp.mana < 0 {
                    let debt = (-i16::from(sp.mana)) as usize;
                    let hsz = sp.cold.hand_size(mover) as usize;
                    if debt > hsz {
                        let pad = (debt - hsz) as u8;
                        let c = sp.cold_mut();
                        c.hands[mover as usize][SpellId::Shield.index()] =
                            c.hands[mover as usize][SpellId::Shield.index()].saturating_add(pad);
                    }
                }
            }

            // Determine exact manaDebtDiscards multiset from pre- vs post-turn mover hand.
            let mover_col = if mover == 0 { "yellow" } else { "blue" };
            let post_snap = &tval["post_turn_snapshot"];
            let exp_mover_post_hand = parse_diff_hand(&post_snap["hands"][mover_col])?;
            let pre_mover_hand = state
                .spells
                .as_deref()
                .expect("spells")
                .cold
                .hands[mover as usize];
            let mut replay_discards: Vec<SpellId> = Vec::new();
            for i in 0..NUM_SPELLS {
                ensure!(
                    pre_mover_hand[i] >= exp_mover_post_hand[i],
                    "case {case_id} turn {t_idx}: mover hand grew during end_turn for spell {i}"
                );
                let diff = pre_mover_hand[i] - exp_mover_post_hand[i];
                if diff > 0 {
                    let sp = SpellId::from_u8(i as u8).expect("valid spell");
                    for _ in 0..diff {
                        replay_discards.push(sp);
                    }
                }
            }
            let py_debt_cnt = tval["manaDebtDiscards"].as_array().map_or(0, Vec::len);
            ensure!(
                replay_discards.len() == py_debt_cnt,
                "case {case_id} turn {t_idx}: manaDebtDiscards count mismatch rust_diff={} py_capture={py_debt_cnt}",
                replay_discards.len()
            );

            let replay_draw = tval["turnSpellDraws"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(|entry| entry["card"]["spellId"].as_str())
                .map(|name| {
                    SpellId::from_name(name).ok_or_else(|| {
                        anyhow!("case {case_id} turn {t_idx}: unknown draw spell '{name}'")
                    })
                })
                .transpose()?;

            if tval["resigned"].as_bool().unwrap_or(false) {
                Minions::resign_board_with_replay(&mut state, Some(&replay_discards), replay_draw)?;
            } else {
                Minions::end_turn_with_replay(&mut state, Some(&replay_discards), replay_draw)?;
            }
            verify_diff_snapshot(
                case_id,
                &format!("post_turn_{t_idx}"),
                &state,
                post_snap,
                &umeta,
            )?;
        }

        verify_diff_snapshot(case_id, "final", &state, &case["final"], &umeta)?;
        if case["wave"].as_u64().unwrap_or(1) >= 5 {
            let enc = state.encode_state_v8();
            let dec = Minions::decode_state(&enc)?;
            ensure!(
                dec == state,
                "case {case_id}: V8 wire roundtrip mismatch on final state"
            );
            ensure!(
                state.rotated().rotated() == state,
                "case {case_id}: rotated().rotated() != state on final state"
            );
        }
        total += 1;
    }
    ensure!(total > 0, "spell-diff received 0 test cases on stdin");
    println!("{total}/{total} PASS (0 mismatches)");
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::thread::Builder;

    use super::*;

    /// Run `Cli::try_parse_from` on an 8 MiB stack (matching Linux's main-thread stack) so
    /// unoptimized debug builds of clap's derived `Cmd::augment_subcommands` never overflow
    /// Rust's default 2 MiB test-thread stack.
    fn parse_cli(args: &[&str]) -> Cli {
        let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
        Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(move || Cli::try_parse_from(owned).unwrap())
            .unwrap()
            .join()
            .unwrap()
    }

    #[test]
    fn resolve_step_eval_skips_value_sparse_for_lattice_players() {
        let ev = resolve_step_eval("/nonexistent/dir/value_sparse.onnx", "trt", 1, true).unwrap();
        let vals = ev.eval(&[]).unwrap();
        assert!(vals.is_empty());
    }

    #[test]
    fn resolve_step_eval_loads_material_for_non_lattice() {
        let ev = resolve_step_eval("material", "cpu", 1, false).unwrap();
        let vals = ev.eval(&[]).unwrap();
        assert!(vals.is_empty());
    }

    #[test]
    fn lattice_gen_cli_parses_phase4_flags_and_defaults() {
        let cli_def = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "/tmp/net",
        ]);
        let Cmd::LatticeGen(lg) = cli_def.cmd else {
            panic!("expected LatticeGen");
        };
        assert_eq!(lg.pick_lcb_c, 0.0);
        assert_eq!(lg.pick_lcb_min_n, 15);
        assert_eq!(lg.decided_min_turn, None);
        assert!(!lg.decided_skip_quota);
        assert_eq!(lg.t1_early_n1, 0);
        assert_eq!(lg.t1_early_turns, 8);

        let cli_on = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "/tmp/net",
            "--pick-lcb-c",
            "0.12",
            "--pick-lcb-min-n",
            "20",
            "--decided-min-turn",
            "14",
            "--decided-skip-quota",
            "--t1-early-n1",
            "1400",
            "--t1-early-turns",
            "6",
        ]);
        let Cmd::LatticeGen(lg) = cli_on.cmd else {
            panic!("expected LatticeGen");
        };
        assert!((lg.pick_lcb_c - 0.12).abs() < 1e-6);
        assert_eq!(lg.pick_lcb_min_n, 20);
        assert_eq!(lg.decided_min_turn, Some(14));
        assert!(lg.decided_skip_quota);
        assert_eq!(lg.t1_early_n1, 1400);
        assert_eq!(lg.t1_early_turns, 6);
    }

    #[test]
    fn lattice_gen_cli_parses_balanced_opening_schedule_and_stage_balance_flags() {
        let cli_def = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "/tmp/net",
        ]);
        let Cmd::LatticeGen(lg) = cli_def.cmd else {
            panic!("expected LatticeGen");
        };
        let phase5 = lg.phase5;
        assert_eq!(phase5.handicap_range, None);
        assert_eq!(phase5.open_even_bid_frac, None);
        assert_eq!(phase5.open_even_bid_turns, 2);
        assert_eq!(phase5.open_even_bid_jitter_frac, None);
        assert_eq!(phase5.temp1_early, 0.0);
        assert_eq!(phase5.temp1_early_turns, 0);
        assert_eq!(phase5.temp1_greedy_turn, 0);
        assert_eq!(phase5.dir1_early_turns, 0);
        assert_eq!(phase5.rooted_stage_balance, None);
        assert_eq!(phase5.decided_min_child_visits, None);

        let cli_on = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "/tmp/net",
            "--handicap-range",
            "2,3",
            "--open-even-bid-frac",
            "0.80",
            "--open-even-bid-turns",
            "2",
            "--open-even-bid-jitter-frac",
            "0.25",
            "--temp1-early",
            "0.9",
            "--temp1-early-turns",
            "4",
            "--temp1-greedy-turn",
            "10",
            "--dir1-early-turns",
            "4",
            "--rooted-stage-balance",
            "--decided-min-child-visits",
            "2",
        ]);
        let Cmd::LatticeGen(lg) = cli_on.cmd else {
            panic!("expected LatticeGen");
        };
        let phase5 = lg.phase5;
        assert_eq!(phase5.handicap_range, Some((2, 3)));
        assert!((phase5.open_even_bid_frac.unwrap() - 0.80).abs() < 1e-9);
        assert_eq!(phase5.open_even_bid_turns, 2);
        assert!((phase5.open_even_bid_jitter_frac.unwrap() - 0.25).abs() < 1e-9);
        assert!((phase5.temp1_early - 0.9).abs() < 1e-9);
        assert_eq!(phase5.temp1_early_turns, 4);
        assert_eq!(phase5.temp1_greedy_turn, 10);
        assert_eq!(phase5.dir1_early_turns, 4);
        assert_eq!(phase5.rooted_stage_balance, Some(true));
        assert_eq!(phase5.decided_min_child_visits, Some(2));

        // Invalid ranges are rejected cleanly.
        assert!(parse_handicap_range("3,2").is_err());
        assert!(parse_handicap_range("bad").is_err());
    }

    #[test]
    fn random_map_cli_flags_default_off_and_parse_cleanly() {
        let cli_lg_def = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "/tmp/net",
        ]);
        let Cmd::LatticeGen(lg_def) = cli_lg_def.cmd else {
            panic!("expected LatticeGen");
        };
        assert_eq!(lg_def.random_map_frac, 0.0);
        assert_eq!(lg_def.water_frac, 0.0);
        assert_eq!(lg_def.std_map_frac, 0.0);

        let cli_lg_on = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "/tmp/net",
            "--random-map-frac",
            "0.75",
            "--water-frac",
            "0.5",
            "--std-map-frac",
            "0.15",
        ]);
        let Cmd::LatticeGen(lg_on) = cli_lg_on.cmd else {
            panic!("expected LatticeGen");
        };
        assert!((lg_on.random_map_frac - 0.75).abs() < 1e-9);
        assert!((lg_on.water_frac - 0.5).abs() < 1e-9);
        assert!((lg_on.std_map_frac - 0.15).abs() < 1e-9);

        let cli_vp = parse_cli(&[
            "minions-engine",
            "var-pool",
            "--in",
            "/tmp/a.mvar",
            "--out",
            "/tmp/pool.bin",
            "--random-map-frac",
            "1.0",
            "--water-frac",
            "1.0",
        ]);
        let Cmd::VarPool {
            random_map_frac,
            water_frac,
            ..
        } = cli_vp.cmd
        else {
            panic!("expected VarPool");
        };
        assert!((random_map_frac - 1.0).abs() < 1e-9);
        assert!((water_frac - 1.0).abs() < 1e-9);

        let cli_sm_def = parse_cli(&[
            "minions-engine",
            "steps-match",
            "--a",
            "/tmp/a",
            "--b",
            "/tmp/b",
        ]);
        let Cmd::StepsMatch {
            random_maps,
            water_maps,
            std_map_frac,
            ..
        } = cli_sm_def.cmd
        else {
            panic!("expected StepsMatch");
        };
        assert!(!random_maps);
        assert!(!water_maps);
        assert_eq!(std_map_frac, 0.0);

        let cli_sm_on = parse_cli(&[
            "minions-engine",
            "steps-match",
            "--a",
            "/tmp/a",
            "--b",
            "/tmp/b",
            "--random-maps",
            "--water-maps",
            "--std-map-frac",
            "0.5",
        ]);
        let Cmd::StepsMatch {
            random_maps,
            water_maps,
            std_map_frac,
            ..
        } = cli_sm_on.cmd
        else {
            panic!("expected StepsMatch");
        };
        assert!(random_maps);
        assert!(water_maps);
        assert!((std_map_frac - 0.5).abs() < 1e-9);
    }

    #[test]
    fn turn_cap_cli_flags_parse_across_subcommands() {
        let cli_lg_def = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "/tmp/net",
        ]);
        let Cmd::LatticeGen(lg_def) = cli_lg_def.cmd else {
            panic!("expected LatticeGen");
        };
        assert_eq!(lg_def.turn_cap, None);
        let (cfg_def, _) = resolve_lattice_gen_config(&lg_def).unwrap();
        assert_eq!(cfg_def.turn_cap, 120);

        for cap in [0u16, 40, 50] {
            let cap_s = cap.to_string();
            let cli_lg = parse_cli(&[
                "minions-engine",
                "lattice-gen",
                "--out",
                "/tmp/out",
                "--onnx",
                "/tmp/net",
                "--turn-cap",
                &cap_s,
            ]);
            let Cmd::LatticeGen(lg) = cli_lg.cmd else {
                panic!("expected LatticeGen");
            };
            assert_eq!(lg.turn_cap, Some(cap));

            let cli_sm = parse_cli(&[
                "minions-engine",
                "steps-match",
                "--a",
                "/tmp/a",
                "--b",
                "/tmp/b",
                "--turn-cap",
                &cap_s,
            ]);
            let Cmd::StepsMatch { turn_cap, .. } = cli_sm.cmd else {
                panic!("expected StepsMatch");
            };
            assert_eq!(turn_cap, Some(cap));

            let cli_vp = parse_cli(&[
                "minions-engine",
                "var-pool",
                "--in",
                "/tmp/v.bin",
                "--out",
                "/tmp/p.bin",
                "--turn-cap",
                &cap_s,
            ]);
            let Cmd::VarPool { turn_cap, .. } = cli_vp.cmd else {
                panic!("expected VarPool");
            };
            assert_eq!(turn_cap, cap);
        }
    }

    #[test]
    fn multipoint_cli_flags_parse_across_latgen_and_steps_match() {
        let cli_lg_def = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "/tmp/net",
        ]);
        let Cmd::LatticeGen(lg_def) = cli_lg_def.cmd else {
            panic!("expected LatticeGen");
        };
        assert_eq!(lg_def.points_to_win, None);
        assert!(lg_def.mp_probs.is_none());
        let (cfg_mp_def, _) = resolve_lattice_gen_config(&lg_def).unwrap();
        assert_eq!(cfg_mp_def.points_to_win, 1);
        assert_eq!(cfg_mp_def.mp_probs, vec![(1, 0.75), (2, 0.20), (3, 0.05)]);

        let cli_lg_mp = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "/tmp/net",
            "--points-to-win",
            "2",
            "--mp-probs",
            "1:0.5,2:0.35,3:0.15",
        ]);
        let Cmd::LatticeGen(lg_mp) = cli_lg_mp.cmd else {
            panic!("expected LatticeGen");
        };
        assert_eq!(lg_mp.points_to_win, Some(2));
        assert_eq!(lg_mp.mp_probs.as_deref(), Some("1:0.5,2:0.35,3:0.15"));

        let cli_lg_alias = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "/tmp/net",
            "--ptw-mix",
            "1:0.5,2:0.5",
        ]);
        let Cmd::LatticeGen(lg_alias) = cli_lg_alias.cmd else {
            panic!("expected LatticeGen");
        };
        assert_eq!(lg_alias.mp_probs.as_deref(), Some("1:0.5,2:0.5"));

        let cli_sm = parse_cli(&[
            "minions-engine",
            "steps-match",
            "--a",
            "/tmp/a",
            "--b",
            "/tmp/b",
            "--points-to-win",
            "3",
        ]);
        let Cmd::StepsMatch { points_to_win, .. } = cli_sm.cmd else {
            panic!("expected StepsMatch");
        };
        assert_eq!(points_to_win, Some(3));
    }

    #[test]
    fn roster_redesign_even_bid_screen_and_rooted_deadline_cli_flags() {
        // 1. Defaults on lattice-gen.
        let cli_def = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "/tmp/net",
        ]);
        let Cmd::LatticeGen(lg_def) = cli_def.cmd else {
            panic!("expected LatticeGen");
        };
        assert_eq!(lg_def.roster_mix, DEFAULT_ROSTER_MIX);
        assert_eq!(lg_def.phase5.open_even_bid_zero_frac, None);
        assert_eq!(lg_def.phase5.open_even_bid_min, None);
        assert_eq!(lg_def.phase5.open_even_bid_max, None);
        assert!((lg_def.phase5.open_even_bid_tol - 0.08).abs() < 1e-6);
        assert_eq!(lg_def.phase5.open_even_bid_tries, 8);
        assert!((lg_def.phase5.rooted_search_max_secs - 20.0).abs() < 1e-9);

        // 2. Explicit flags and `--even-bid-screen-*` aliases on lattice-gen.
        let cli_on = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "/tmp/net",
            "--open-even-bid-frac",
            "1.0",
            "--open-even-bid-zero-frac",
            "0.20",
            "--open-even-bid-min",
            "-4",
            "--even-bid-screen-max",
            "5",
            "--even-bid-screen-tol",
            "0.06",
            "--even-bid-screen-tries",
            "10",
            "--rooted-search-max-secs",
            "15",
            "--gen-concurrent",
            "3",
        ]);
        let Cmd::LatticeGen(lg_on) = cli_on.cmd else {
            panic!("expected LatticeGen");
        };
        assert!((lg_on.phase5.open_even_bid_frac.unwrap() - 1.0).abs() < 1e-9);
        assert!((lg_on.phase5.open_even_bid_zero_frac.unwrap() - 0.20).abs() < 1e-9);
        assert_eq!(lg_on.phase5.open_even_bid_min, Some(-4));
        assert_eq!(lg_on.phase5.open_even_bid_max, Some(5));
        assert!((lg_on.phase5.open_even_bid_tol - 0.06).abs() < 1e-6);
        assert_eq!(lg_on.phase5.open_even_bid_tries, 10);
        assert!((lg_on.phase5.rooted_search_max_secs - 15.0).abs() < 1e-9);
        assert_eq!(lg_on.gen_concurrent, Some(3));

        // 3. Defaults & explicit eval-screen + techline_var flags on steps-match.
        let cli_sm_def = parse_cli(&[
            "minions-engine",
            "steps-match",
            "--a",
            "/tmp/a",
            "--b",
            "/tmp/b",
        ]);
        let Cmd::StepsMatch {
            eval_bid_max,
            eval_bid_tol,
            eval_screen_n1,
            eval_screen_tol,
            eval_screen_tries,
            ..
        } = cli_sm_def.cmd
        else {
            panic!("expected StepsMatch");
        };
        assert_eq!(eval_bid_max, 0);
        assert_eq!(eval_bid_tol, 0.0);
        assert_eq!(eval_screen_n1, 0);
        assert!((eval_screen_tol - 0.15).abs() < 1e-6);
        assert_eq!(eval_screen_tries, 6);

        let cli_sm_on = parse_cli(&[
            "minions-engine",
            "steps-match",
            "--a",
            "/tmp/a",
            "--b",
            "/tmp/b",
            "--eval-rosters",
            "techline_var:2,random:2,classic:1",
            "--eval-bid-max",
            "4",
            "--eval-bid-tol",
            "0.08",
            "--eval-screen-n1",
            "64",
            "--eval-screen-tol",
            "0.15",
            "--eval-screen-tries",
            "6",
        ]);
        let Cmd::StepsMatch {
            eval_rosters,
            eval_bid_max,
            eval_bid_tol,
            eval_screen_n1,
            eval_screen_tol,
            eval_screen_tries,
            ..
        } = cli_sm_on.cmd
        else {
            panic!("expected StepsMatch");
        };
        assert_eq!(
            eval_rosters.as_deref(),
            Some("techline_var:2,random:2,classic:1")
        );
        assert_eq!(eval_bid_max, 4);
        assert!((eval_bid_tol - 0.08).abs() < 1e-6);
        assert_eq!(eval_screen_n1, 64);
        assert!((eval_screen_tol - 0.15).abs() < 1e-6);
        assert_eq!(eval_screen_tries, 6);
    }

    #[test]
    fn necro_variant_cli_flags_parse_across_latgen_and_steps_match() {
        let cli_lg_def = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "/tmp/net",
        ]);
        let Cmd::LatticeGen(lg_def) = cli_lg_def.cmd else {
            panic!("expected LatticeGen");
        };
        assert_eq!(lg_def.necro_mix, DEFAULT_NECRO_MIX);

        let cli_lg_mix = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "/tmp/net",
            "--necro-mix",
            "basic:0.25,arcane:0.15,sym_specialist:0.20,asym:0.40",
        ]);
        let Cmd::LatticeGen(lg_mix) = cli_lg_mix.cmd else {
            panic!("expected LatticeGen");
        };
        assert_eq!(
            lg_mix.necro_mix,
            "basic:0.25,arcane:0.15,sym_specialist:0.20,asym:0.40"
        );

        let cli_sm_mix = parse_cli(&[
            "minions-engine",
            "steps-match",
            "--a",
            "/tmp/a",
            "--b",
            "/tmp/b",
            "--eval-necros",
            "basic:0.25,sym_specialist:0.35,asym:0.40",
        ]);
        let Cmd::StepsMatch {
            eval_necros,
            necro_p0,
            necro_p1,
            ..
        } = cli_sm_mix.cmd
        else {
            panic!("expected StepsMatch");
        };
        assert_eq!(
            eval_necros.as_deref(),
            Some("basic:0.25,sym_specialist:0.35,asym:0.40")
        );
        assert!(necro_p0.is_none());
        assert!(necro_p1.is_none());

        let cli_sm_pair = parse_cli(&[
            "minions-engine",
            "steps-match",
            "--a",
            "/tmp/a",
            "--b",
            "/tmp/b",
            "--necro-p0",
            "deadly",
            "--necro-p1",
            "zombie",
        ]);
        let Cmd::StepsMatch {
            eval_necros,
            necro_p0,
            necro_p1,
            ..
        } = cli_sm_pair.cmd
        else {
            panic!("expected StepsMatch");
        };
        assert!(eval_necros.is_none());
        assert_eq!(necro_p0.as_deref(), Some("deadly"));
        assert_eq!(necro_p1.as_deref(), Some("zombie"));
    }

    #[test]
    fn rooted_cap_fates_and_nodes_max_cli_flags() {
        let cli_def = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/o",
            "--onnx",
            "/tmp/m",
        ]);
        let Cmd::LatticeGen(lg_def) = cli_def.cmd else {
            panic!("expected LatticeGen");
        };
        assert_eq!(lg_def.rooted_cap_fates, None);
        assert_eq!(lg_def.rooted_nodes_max, None);
        let (cfg_def, _) = resolve_lattice_gen_config(&lg_def).unwrap();
        assert_eq!(cfg_def.rooted.cap_fates, 384);
        assert_eq!(cfg_def.rooted.nodes_max, 10240);

        let cli_set = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/o",
            "--onnx",
            "/tmp/m",
            "--rooted-cap-fates",
            "384",
            "--rooted-nodes-max",
            "10240",
        ]);
        let Cmd::LatticeGen(lg_set) = cli_set.cmd else {
            panic!("expected LatticeGen");
        };
        assert_eq!(lg_set.rooted_cap_fates, Some(384));
        assert_eq!(lg_set.rooted_nodes_max, Some(10240));
    }

    #[test]
    fn adv_necro_sel_cli_flags_parse_across_latgen_and_steps_match() {
        let cli_def = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/o",
            "--onnx",
            "/tmp/m",
        ]);
        let Cmd::LatticeGen(lg_def) = cli_def.cmd else {
            panic!("expected LatticeGen");
        };
        assert_eq!(lg_def.adv_necro_sel, None);
        assert_eq!(lg_def.necro_pick_start_prob, 0.0);
        assert!(lg_def.necro_used_sample_prob.is_none());
        let (cfg_adv, _) = resolve_lattice_gen_config(&lg_def).unwrap();
        assert!(cfg_adv.adv_necro_sel);

        let cli_on = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/o",
            "--onnx",
            "/tmp/m",
            "--adv-necro-sel",
            "--necro-pick-start-prob",
            "0.3",
            "--necro-used-sample-prob",
            "0.4",
        ]);
        let Cmd::LatticeGen(lg_on) = cli_on.cmd else {
            panic!("expected LatticeGen");
        };
        assert_eq!(lg_on.adv_necro_sel, Some(true));
        assert_eq!(lg_on.necro_pick_start_prob, 0.3);
        assert_eq!(lg_on.necro_used_sample_prob, Some(0.4));

        let cli_sm = parse_cli(&[
            "minions-engine",
            "steps-match",
            "--a",
            "/tmp/a",
            "--b",
            "/tmp/b",
            "--adv-necro-sel",
        ]);
        let Cmd::StepsMatch { adv_necro_sel, .. } = cli_sm.cmd else {
            panic!("expected StepsMatch");
        };
        assert_eq!(adv_necro_sel, Some(true));
    }

    #[test]
    fn generaling_cli_flags_wire_into_gen_match_and_ui() {
        let cli_lg = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/g",
            "--onnx",
            "dummy",
            "--generaling",
            "--num-boards",
            "3",
            "--gen-net",
            "/tmp/gen_core.onnx",
            "--ebm-net",
            "/tmp/board_ebm.onnx",
            "--ev-mode",
            "boltzmann",
            "--split-global",
            "--greedy-techline",
            "--ply3-ebm",
        ]);
        let Cmd::LatticeGen(lg) = cli_lg.cmd else {
            panic!("expected LatticeGen");
        };
        assert!(lg.gen_cli.generaling);
        assert_eq!(lg.gen_cli.num_boards, 3);
        assert_eq!(lg.gen_cli.ev_mode, "boltzmann");
        assert!(lg.gen_cli.split_global);
        assert!(lg.gen_cli.greedy_techline);
        assert!(lg.gen_cli.ply3_ebm);
        assert_eq!(lg.gen_cli.gen_net, Some(PathBuf::from("/tmp/gen_core.onnx")));
        assert_eq!(lg.gen_cli.ebm_net, Some(PathBuf::from("/tmp/board_ebm.onnx")));

        let cli_lm = parse_cli(&[
            "minions-engine",
            "lattice-match",
            "--a",
            "dummy",
            "--b",
            "dummy",
            "--generaling",
            "--num-boards",
            "2",
            "--ev-mode",
            "comonotone",
            "--split-global",
            "--greedy-techline-b",
            "--ply3-ebm",
        ]);
        let Cmd::StepsMatch {
            gen_cli,
            greedy_techline_b,
            ..
        } = cli_lm.cmd
        else {
            panic!("expected StepsMatch via lattice-match alias");
        };
        assert!(gen_cli.generaling);
        assert_eq!(gen_cli.num_boards, 2);
        assert!(gen_cli.split_global);
        assert!(gen_cli.ply3_ebm);
        assert!(greedy_techline_b);

        let cli_ui = parse_cli(&[
            "minions-engine",
            "lattice-ui",
            "--generaling",
            "--num-boards",
            "5",
            "--ev-mode",
            "comonotone",
            "--split-global",
        ]);
        let Cmd::Serve { gen_cli, .. } = cli_ui.cmd else {
            panic!("expected Serve via lattice-ui alias");
        };
        assert!(gen_cli.generaling);
        assert_eq!(gen_cli.num_boards, 5);
        assert!(gen_cli.split_global);
    }

    #[test]
    fn generaling_match_spec_parses_board10_spells_t1_params() {
        let full_spec = "pw=16/0.5:quickp:t1x=bp=16+rp=0.40+rl=2+take=1+t2pf=0.02+dc=4+cth=1+tsa=0.0008+tsb=0.0001+cpool=1+cpcs=2.5+cpew=0.035+cpburst=16+cpbscreen=4+cpbmin=2+cpdmin=48+cpbcap=0.5+e1n=0.025+e1nc=1+e1nstrict=1+pd=1+kws=1+csplit=1+t2ec=1+t2kr=1+pdc=256+mut=0.5+mf=1+mgt=1.5+vpnoinh=1+mutd=0+c=1.0+ews=1+cch1=2.0+ach1=0.5+cch=1.0+ach2=0.5+chm=1+smut=1+stbc=2+amut=1:vprior=100:/tmp/g0";
        let (path, params, t2temp, t2vtau) = parse_generaling_spec(full_spec).unwrap();
        assert_eq!(path, "/tmp/g0");
        assert!(t2temp.is_none() && t2vtau.is_none());
        assert_eq!(params.pw_c, 16.0);
        assert_eq!(params.pw_alpha, 0.5);
        assert_eq!(params.value_prior_tau, 100.0);
        assert!(params.quick && params.quick_visited_plain);
        assert_eq!(params.backup_p, 16.0);
        assert_eq!(params.pw_c_deep, 4.0);
        assert!(params.core_thompson && params.core_pool);
        assert_eq!(params.core_pool_burst, 16);
        assert_eq!(params.core_pool_burst_screen, 4);
        assert_eq!(params.energy_1n, 0.025);
        assert!(params.energy_1n_core && params.energy_1n_core_strict);
        assert_eq!(params.c_ch1, 2.0);
        assert_eq!(params.c_ch, 1.0);
        assert!(params.chance_merge && params.spell_settle_mutant && params.amut);
        assert_eq!(params.spell_tail_bypass_cap, 2);

        let (dummy_path, dummy_params, _, _) = parse_generaling_spec("dummy").unwrap();
        assert_eq!(dummy_path, "dummy");
        assert_eq!(dummy_params.pw_c, T1Params::s_era_default().pw_c);

        let (leg_path, leg_params, _, _) = parse_generaling_spec("legacy:dummy").unwrap();
        assert_eq!(leg_path, "dummy");
        assert_eq!(leg_params.pw_c, T1Params::default().pw_c);
        assert!(!leg_params.core_pool);
    }

    #[test]
    fn s_era_bare_spec_and_overrides_match_board10_spells_1_to_1() {
        let full_spec = "pw=16/0.5:quickp:t1x=bp=16+rp=0.40+rl=2+take=1+t2pf=0.02+dc=4+cth=1+tsa=0.0008+tsb=0.0001+cpool=1+cpcs=2.5+cpew=0.035+cpburst=16+cpbscreen=4+cpbmin=2+cpdmin=48+cpbcap=0.5+e1n=0.025+e1nc=1+e1nstrict=1+pd=1+kws=1+csplit=1+t2ec=1+t2kr=1+pdc=256+mut=0.5+mf=1+mgt=1.5+vpnoinh=1+mutd=0+c=1.0+ews=1+cch1=2.0+ach1=0.5+cch=1.0+ach2=0.5+chm=1+smut=1+stbc=2+amut=1:vprior=100:/tmp/g1";
        let (p_full, full_p, _, _) = parse_generaling_spec(full_spec).unwrap();
        let (p_bare, bare_p, _, _) = parse_generaling_spec("/tmp/g1").unwrap();
        assert_eq!(p_full, "/tmp/g1");
        assert_eq!(p_bare, "/tmp/g1");

        // Bare path matches EVERY board10_spells/cycle.sh VP parameter 1:1.
        assert_eq!(bare_p.c_puct, full_p.c_puct);
        assert_eq!(bare_p.pw_c, full_p.pw_c);
        assert_eq!(bare_p.pw_alpha, full_p.pw_alpha);
        assert_eq!(bare_p.value_prior_tau, full_p.value_prior_tau);
        assert_eq!(bare_p.quick, full_p.quick);
        assert_eq!(bare_p.quick_visited_plain, full_p.quick_visited_plain);
        assert_eq!(bare_p.reuse_p, full_p.reuse_p);
        assert_eq!(bare_p.reuse_level, full_p.reuse_level);
        assert_eq!(bare_p.t2_take, full_p.t2_take);
        assert_eq!(bare_p.t2_prior_floor, full_p.t2_prior_floor);
        assert_eq!(bare_p.pw_c_deep, full_p.pw_c_deep);
        assert_eq!(bare_p.core_thompson, full_p.core_thompson);
        assert_eq!(bare_p.ts_a, full_p.ts_a);
        assert_eq!(bare_p.ts_b, full_p.ts_b);
        assert_eq!(bare_p.core_pool, full_p.core_pool);
        assert_eq!(bare_p.core_pool_c, full_p.core_pool_c);
        assert_eq!(bare_p.core_pool_ew, full_p.core_pool_ew);
        assert_eq!(bare_p.core_pool_burst, full_p.core_pool_burst);
        assert_eq!(bare_p.core_pool_burst_screen, full_p.core_pool_burst_screen);
        assert_eq!(
            bare_p.core_pool_burst_min_revisits,
            full_p.core_pool_burst_min_revisits
        );
        assert_eq!(bare_p.core_pool_deep_min, full_p.core_pool_deep_min);
        assert_eq!(bare_p.core_pool_burst_cap, full_p.core_pool_burst_cap);
        assert_eq!(bare_p.energy_1n, full_p.energy_1n);
        assert_eq!(bare_p.energy_1n_core, full_p.energy_1n_core);
        assert_eq!(bare_p.energy_1n_core_strict, full_p.energy_1n_core_strict);
        assert_eq!(bare_p.ply_dedup, full_p.ply_dedup);
        assert_eq!(bare_p.kill_reuse_dead, full_p.kill_reuse_dead);
        assert_eq!(bare_p.combat_split, full_p.combat_split);
        assert_eq!(bare_p.t2_exp_credit, full_p.t2_exp_credit);
        assert_eq!(bare_p.t2_keep_taken_returns, full_p.t2_keep_taken_returns);
        assert_eq!(bare_p.pri_denom_cap, full_p.pri_denom_cap);
        assert_eq!(bare_p.mutant_p, full_p.mutant_p);
        assert_eq!(bare_p.mutant_fast, full_p.mutant_fast);
        assert_eq!(bare_p.mutant_guide_temp, full_p.mutant_guide_temp);
        assert_eq!(
            bare_p.var_priors_skip_inherit,
            full_p.var_priors_skip_inherit
        );
        assert_eq!(bare_p.mutant_p_deep, full_p.mutant_p_deep);
        assert_eq!(bare_p.early_widen_stop, full_p.early_widen_stop);
        assert_eq!(bare_p.c_ch1, full_p.c_ch1);
        assert_eq!(bare_p.alpha_ch1, full_p.alpha_ch1);
        assert_eq!(bare_p.c_ch, full_p.c_ch);
        assert_eq!(bare_p.alpha_ch, full_p.alpha_ch);
        assert_eq!(bare_p.chance_merge, full_p.chance_merge);
        assert_eq!(bare_p.spell_settle_mutant, full_p.spell_settle_mutant);
        assert_eq!(bare_p.spell_tail_bypass_cap, full_p.spell_tail_bypass_cap);
        assert_eq!(bare_p.amut, full_p.amut);
        assert_eq!(bare_p.backup_p, full_p.backup_p);

        // Partial spec overrides only specified fields on top of s_era_default().
        let parsed = parse_lattice_spec_params(
            "noquickp:t1x=c=1.5+bp=8+cpool=0:vprior=50:/tmp/g1",
            false,
        )
        .unwrap();
        assert_eq!(parsed.spec, "/tmp/g1");
        assert_eq!(parsed.params.c_puct, 1.5);
        assert_eq!(parsed.params.backup_p, 8.0);
        assert!(!parsed.params.core_pool);
        assert_eq!(parsed.params.value_prior_tau, 50.0);
        assert!(parsed.params.quick);
        assert!(!parsed.params.quick_visited_plain);
        assert_eq!(parsed.params.pw_c, 16.0);
        assert_eq!(parsed.params.c_ch1, 2.0);
        assert!(parsed.params.amut);

        // Match CLI override beats s_era_default() when unset in t1x, but per-seat t1x wins if set.
        let mut p_cli = bare_p.clone();
        apply_match_spell_cli_overrides(
            &mut p_cli,
            &[],
            Some(3.5),
            Some(0.6),
            Some(1.5),
            None,
            false,
            None,
            None,
            false,
            false,
            4,
            false,
        );
        assert_eq!(p_cli.c_ch1, 3.5);
        assert_eq!(p_cli.alpha_ch1, 0.6);
        assert_eq!(p_cli.c_ch, 1.5);
        assert_eq!(p_cli.spell_tail_bypass_cap, 4);

        let parsed_explicit = parse_lattice_spec_params("t1x=cch1=0:/tmp/g1", false).unwrap();
        let mut p_seat = parsed_explicit.params;
        apply_match_spell_cli_overrides(
            &mut p_seat,
            &parsed_explicit.t1x_keys,
            Some(3.5),
            None,
            None,
            None,
            false,
            None,
            None,
            false,
            false,
            0,
            false,
        );
        assert_eq!(p_seat.c_ch1, 0.0);
    }

    #[test]
    fn s_era_lattice_gen_cli_defaults_legacy_opt_out_and_overrides() {
        // Bare lattice-gen --spells-wave 6 resolves to full s*-era defaults.
        let cli_s = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "dummy",
            "--spells-wave",
            "6",
        ]);
        let Cmd::LatticeGen(lg_s) = cli_s.cmd else {
            panic!("expected LatticeGen");
        };
        let (cfg, t2_cache_mb) = resolve_lattice_gen_config(&lg_s).unwrap();
        let (sessions_s, cg_s) = resolve_lattice_gen_runtime(&lg_s);
        let exp = GenConfig::s_era_default();
        assert_eq!(t2_cache_mb, S_ERA_T2_CACHE_MB);
        assert_eq!(sessions_s, 2);
        assert!(cg_s);
        assert_eq!(cfg.workers, 20);
        assert_eq!(cfg.games, 5);
        assert_eq!(cfg.n1, 400);
        assert_eq!(cfg.turn_cap, 120);
        assert!(!cfg.gen_only_data);
        assert_eq!(cfg.menu_visits, None);
        assert_eq!(cfg.mp_probs, vec![(1, 0.75), (2, 0.20), (3, 0.05)]);
        assert!(cfg.adv_necro_sel);
        assert_eq!(cfg.open_even_bid_frac, 1.0);
        assert_eq!(cfg.open_even_bid_zero_frac, 0.20);
        assert_eq!(cfg.open_even_bid_jitter_frac, 0.25);
        assert_eq!(cfg.even_bid_screen_max, 6);
        assert_eq!(cfg.ramp_secs, 2.0);
        assert_eq!(cfg.decided_n1, 120);
        assert_eq!(cfg.decided_margin, 0.247);
        assert_eq!(cfg.decided_spread, 0.012);
        assert_eq!(cfg.decided_min_turn, 14);
        assert_eq!(cfg.decided_rooted_prob, 0.10);
        assert_eq!(cfg.decided_min_child_visits, 2);
        assert_eq!(cfg.inflight1, exp.inflight1);
        assert_eq!(cfg.t2_backfill, exp.t2_backfill);
        assert_eq!(cfg.energy_min_visits, exp.energy_min_visits);
        assert_eq!(cfg.t1_min_visits, exp.t1_min_visits);
        assert_eq!(cfg.keep_tree_protect_top, exp.keep_tree_protect_top);
        assert_eq!(cfg.latgen_core_pool_burst, exp.latgen_core_pool_burst);
        assert_eq!(cfg.rooted_frac, exp.rooted_frac);
        assert_eq!(cfg.rooted_per_t1, exp.rooted_per_t1);
        assert_eq!(cfg.rooted_secs, exp.rooted_secs);
        assert_eq!(cfg.rooted_tasks, exp.rooted_tasks);
        assert_eq!(cfg.rooted_search_max_secs, exp.rooted_search_max_secs);
        assert_eq!(cfg.rooted_stage_balance, exp.rooted_stage_balance);
        assert_eq!(cfg.rooted_prior_floor, exp.rooted_prior_floor);
        assert_eq!(cfg.rooted.n, exp.rooted.n);
        assert_eq!(cfg.rooted.min_per_kid, exp.rooted.min_per_kid);
        assert_eq!(cfg.rooted.budget, exp.rooted.budget);
        assert_eq!(cfg.rooted.inflight, exp.rooted.inflight);
        assert_eq!(cfg.rooted.skip_forced, exp.rooted.skip_forced);
        assert_eq!(cfg.rooted.min_fates, exp.rooted.min_fates);
        assert_eq!(cfg.rooted.min_moves, exp.rooted.min_moves);
        assert_eq!(cfg.rooted.min_spawns, exp.rooted.min_spawns);
        assert_eq!(cfg.rooted.cap_fates, exp.rooted.cap_fates);
        assert_eq!(cfg.rooted.cap_moves, exp.rooted.cap_moves);
        assert_eq!(cfg.rooted.cap_spawns, exp.rooted.cap_spawns);
        assert_eq!(cfg.rooted.nodes_max, exp.rooted.nodes_max);
        assert_eq!(cfg.rooted.spawn_debias, exp.rooted.spawn_debias);
        assert_eq!(cfg.rooted.cap_rotate, exp.rooted.cap_rotate);
        assert_eq!(cfg.t1_ed_to_t2, exp.t1_ed_to_t2);
        assert_eq!(cfg.t1_cs_eb_n0, exp.t1_cs_eb_n0);
        assert_eq!(cfg.spells_det_k, exp.spells_det_k);
        assert_eq!(cfg.t1.pw_c, exp.t1.pw_c);
        assert_eq!(cfg.t1.pw_alpha, exp.t1.pw_alpha);
        assert_eq!(cfg.t1.c_puct, exp.t1.c_puct);
        assert_eq!(cfg.t1.value_prior_tau, exp.t1.value_prior_tau);
        assert_eq!(cfg.t1.backup_p, exp.t1.backup_p);
        assert_eq!(cfg.t1.quick, exp.t1.quick);
        assert_eq!(cfg.t1.quick_visited_plain, exp.t1.quick_visited_plain);
        assert_eq!(cfg.t1.reuse_p, exp.t1.reuse_p);
        assert_eq!(cfg.t1.reuse_level, exp.t1.reuse_level);
        assert_eq!(cfg.t1.t2_take, exp.t1.t2_take);
        assert_eq!(cfg.t1.t2_prior_floor, exp.t1.t2_prior_floor);
        assert_eq!(cfg.t1.pw_c_deep, exp.t1.pw_c_deep);
        assert_eq!(cfg.t1.core_thompson, exp.t1.core_thompson);
        assert_eq!(cfg.t1.ts_a, exp.t1.ts_a);
        assert_eq!(cfg.t1.ts_b, exp.t1.ts_b);
        assert_eq!(cfg.t1.core_pool, exp.t1.core_pool);
        assert_eq!(cfg.t1.core_pool_c, exp.t1.core_pool_c);
        assert_eq!(cfg.t1.core_pool_ew, exp.t1.core_pool_ew);
        assert_eq!(cfg.t1.core_pool_burst, exp.t1.core_pool_burst);
        assert_eq!(cfg.t1.core_pool_burst_screen, exp.t1.core_pool_burst_screen);
        assert_eq!(
            cfg.t1.core_pool_burst_min_revisits,
            exp.t1.core_pool_burst_min_revisits
        );
        assert_eq!(cfg.t1.core_pool_deep_min, exp.t1.core_pool_deep_min);
        assert_eq!(cfg.t1.core_pool_burst_cap, exp.t1.core_pool_burst_cap);
        assert_eq!(cfg.t1.energy_1n, exp.t1.energy_1n);
        assert_eq!(cfg.t1.energy_1n_core, exp.t1.energy_1n_core);
        assert_eq!(cfg.t1.energy_1n_core_strict, exp.t1.energy_1n_core_strict);
        assert_eq!(cfg.t1.ply_dedup, exp.t1.ply_dedup);
        assert_eq!(cfg.t1.kill_reuse_dead, exp.t1.kill_reuse_dead);
        assert_eq!(cfg.t1.combat_split, exp.t1.combat_split);
        assert_eq!(cfg.t1.t2_exp_credit, exp.t1.t2_exp_credit);
        assert_eq!(cfg.t1.t2_keep_taken_returns, exp.t1.t2_keep_taken_returns);
        assert_eq!(cfg.t1.pri_denom_cap, exp.t1.pri_denom_cap);
        assert_eq!(cfg.t1.mutant_p, exp.t1.mutant_p);
        assert_eq!(cfg.t1.mutant_fast, exp.t1.mutant_fast);
        assert_eq!(cfg.t1.mutant_guide_temp, exp.t1.mutant_guide_temp);
        assert_eq!(
            cfg.t1.var_priors_skip_inherit,
            exp.t1.var_priors_skip_inherit
        );
        assert_eq!(cfg.t1.mutant_p_deep, exp.t1.mutant_p_deep);
        assert_eq!(cfg.t1.early_widen_stop, exp.t1.early_widen_stop);
        assert_eq!(cfg.t1.c_ch1, exp.t1.c_ch1);
        assert_eq!(cfg.t1.alpha_ch1, exp.t1.alpha_ch1);
        assert_eq!(cfg.t1.c_ch, exp.t1.c_ch);
        assert_eq!(cfg.t1.alpha_ch, exp.t1.alpha_ch);
        assert_eq!(cfg.t1.chance_merge, exp.t1.chance_merge);
        assert_eq!(cfg.t1.spell_settle_mutant, exp.t1.spell_settle_mutant);
        assert_eq!(cfg.t1.spell_tail_bypass_cap, exp.t1.spell_tail_bypass_cap);
        assert_eq!(cfg.t1.amut, exp.t1.amut);

        // --legacy-defaults restores bare legacy defaults.
        let cli_leg = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "dummy",
            "--legacy-defaults",
        ]);
        let Cmd::LatticeGen(lg_leg) = cli_leg.cmd else {
            panic!("expected LatticeGen");
        };
        let (cfg_leg, cache_leg) = resolve_lattice_gen_config(&lg_leg).unwrap();
        let (sessions_leg, cg_leg) = resolve_lattice_gen_runtime(&lg_leg);
        assert_eq!(cache_leg, 0);
        assert_eq!(sessions_leg, 1);
        assert!(!cg_leg);
        assert_eq!(cfg_leg.workers, 8);
        assert_eq!(cfg_leg.games, 32);
        assert_eq!(cfg_leg.turn_cap, MAX_TURNS);
        assert!(cfg_leg.mp_probs.is_empty());
        assert!(!cfg_leg.adv_necro_sel);
        assert_eq!(cfg_leg.open_even_bid_frac, 0.0);
        assert_eq!(cfg_leg.decided_n1, 0);
        assert_eq!(cfg_leg.t1.pw_c, 1.0);
        assert_eq!(cfg_leg.t1.c_puct, 1.5);
        assert!(!cfg_leg.t1.core_pool);
        assert_eq!(cfg_leg.rooted_frac, 0.0);
        assert!(!cfg_leg.t1_ed_to_t2);

        // Dynamic decided_n1 scaling: N1=200 -> 60, N1=400 -> 120.
        let cli_200 = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "dummy",
            "--n1",
            "200",
        ]);
        let Cmd::LatticeGen(lg_200) = cli_200.cmd else {
            panic!("expected LatticeGen");
        };
        let (cfg_200, _) = resolve_lattice_gen_config(&lg_200).unwrap();
        assert_eq!(cfg_200.decided_n1, 60);

        // Explicit CLI flags (including boolean false and adjacent bare bools) override s*-era defaults.
        let cli_ov = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "dummy",
            "--spells-wave",
            "6",
            "--quick",
            "false",
            "--core-pool=false",
            "--ply-dedup",
            "--pw-c",
            "8",
            "--t2-cache-mb",
            "0",
            "--rooted-frac",
            "0.0",
            "--t1-ed-to-t2",
            "false",
            "--gen-only-data",
            "--menu-visits",
            "32",
        ]);
        let Cmd::LatticeGen(lg_ov) = cli_ov.cmd else {
            panic!("expected LatticeGen");
        };
        let (cfg_ov, cache_ov) = resolve_lattice_gen_config(&lg_ov).unwrap();
        assert!(!cfg_ov.t1.quick);
        assert!(!cfg_ov.t1.core_pool);
        assert!(cfg_ov.t1.ply_dedup);
        assert_eq!(cfg_ov.t1.pw_c, 8.0);
        assert_eq!(cache_ov, 0);
        assert_eq!(cfg_ov.rooted_frac, 0.0);
        assert!(!cfg_ov.t1_ed_to_t2);
        assert!(cfg_ov.gen_only_data);
        assert_eq!(cfg_ov.menu_visits, Some(32));
        // Unspecified fields remain s*-era defaults.
        assert!(cfg_ov.t1.core_thompson);
        assert_eq!(cfg_ov.t1.backup_p, 16.0);
        assert_eq!(cfg_ov.t1.c_ch1, 2.0);

        // Generaling CLI defaults: open_even_bid_min=-8, open_even_bid_max=16,
        // rooted_tasks=12, gen_concurrent_games=3 (and explicit override works).
        let cli_gen = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "dummy",
            "--spells-wave",
            "6",
            "--generaling",
        ]);
        let Cmd::LatticeGen(lg_gen) = cli_gen.cmd else {
            panic!("expected LatticeGen");
        };
        let (cfg_gen, _) = resolve_lattice_gen_config(&lg_gen).unwrap();
        assert_eq!(cfg_gen.open_even_bid_min, -8);
        assert_eq!(cfg_gen.open_even_bid_max, 16);
        assert_eq!(cfg_gen.rooted_tasks, 12);
        assert_eq!(cfg_gen.gen_concurrent_games, 3);
        // Default --secs is 60.0 > 0, so omitted --games resolves to 0 (unlimited) in --generaling.
        assert_eq!(cfg_gen.games, 0);

        let cli_gen_t1 = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "dummy",
            "--generaling",
            "--target-t1",
            "6000",
            "--secs",
            "0",
        ]);
        let Cmd::LatticeGen(lg_gen_t1) = cli_gen_t1.cmd else {
            panic!("expected LatticeGen");
        };
        let (cfg_gen_t1, _) = resolve_lattice_gen_config(&lg_gen_t1).unwrap();
        assert_eq!(cfg_gen_t1.games, 0);

        let cli_gen_no_stop = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "dummy",
            "--generaling",
            "--secs",
            "0",
        ]);
        let Cmd::LatticeGen(lg_gen_no_stop) = cli_gen_no_stop.cmd else {
            panic!("expected LatticeGen");
        };
        let (cfg_gen_no_stop, _) = resolve_lattice_gen_config(&lg_gen_no_stop).unwrap();
        assert_eq!(cfg_gen_no_stop.games, 5);

        let cli_gen_ov = parse_cli(&[
            "minions-engine",
            "lattice-gen",
            "--out",
            "/tmp/out",
            "--onnx",
            "dummy",
            "--spells-wave",
            "6",
            "--generaling",
            "--games",
            "4",
            "--open-even-bid-min",
            "-4",
            "--open-even-bid-max",
            "12",
            "--gen-concurrent",
            "2",
            "--rooted-tasks",
            "10",
        ]);
        let Cmd::LatticeGen(lg_gen_ov) = cli_gen_ov.cmd else {
            panic!("expected LatticeGen");
        };
        let (cfg_gen_ov, _) = resolve_lattice_gen_config(&lg_gen_ov).unwrap();
        assert_eq!(cfg_gen_ov.games, 4);
        assert_eq!(cfg_gen_ov.open_even_bid_min, -4);
        assert_eq!(cfg_gen_ov.open_even_bid_max, 12);
        assert_eq!(cfg_gen_ov.gen_concurrent_games, 2);
        assert_eq!(cfg_gen_ov.rooted_tasks, 10);
    }
}
