//! The lattice player as the UI's "net" seat (`serve --lattice-net`), and its
//! searches as JSON for the web panel (`web/src/games/minions/LatticePanel.tsx`,
//! proxied by Vite under `/latapi`, served on `--lattice-http`).
//!
//! Every search -- the seat's own turns and the panel's analyses -- is kept
//! (the last few) whole, tier-1 tree and lattices, so the panel can open any
//! node of either tier after the fact. Plain HTTP/1.1 GET, JSON answers:
//!
//! - `/last`: the seat's latest search (`{id}`, 0 before the first).
//! - `/analyze?state=<GameState.payload hex>&n1=N`: search that position
//!   (without playing) and return its summary.
//! - `/search?id=S`: a search's summary: `{id, n1, ms, turn, root, chosen}`.
//! - `/t1?id=S&t=T[&k=K]`: tier-1 node T: its board, visits, value and
//!   children (complete turns: label, visits, value, prior, static value,
//!   board, which of T's visits first and last went through it), most
//!   visited first; with `k`, as the tree stood after the search's first K
//!   visits (the summary's `visits` is the total).
//! - `/t1/curves?id=S&t=T`: convergence curves over T's visit log (up to 64
//!   checkpoints) for T and its top children plus the chosen turn.
//! - `/lat?id=S&t=T&node=N`: node N of tier-1 node T's lattice (the search
//!   over T's turn): stage, statistics, its projected board, and its kids
//!   (commitments) with prior, net value, visits, search value and the
//!   complete turns' mean below each.
//!
//! - `/live`: the search in progress (or the last): visits, the root's
//!   turns, the latest visits' paths.
//! - `/config?n1=&secs=&inflight=&<param>=`: the seat's budget (visits, or
//!   secs > 0 per move), tier-1 visits in flight and search parameters
//!   ([`T1Params`]: c_puct, pw_c, pw_alpha, c2, retries, widen_budget,
//!   value_prior_tau, energy_prior, energy_temp, quick, random_order), for the
//!   net's moves and `/analyze`'s defaults; answers them, and the command
//!   line's parameters as `defaults` (`reset=1` goes back to those).
//!   `/analyze` takes the same parameters for one search.
//!
//! - `/deep/list`: the saved deep searches (`lattice-pick --save-trees`) in
//!   `$LATTICE_DEEP_RUN` (default `data/models/minions/lattice537/deep/run32k`,
//!   whose `deep.json` gives the positions, seed, visits in flight and
//!   checkpoints): one row per saved position.
//! - `/deep?i=I`: position I's deep search, re-run exactly as saved (the
//!   seat must be the saved net and spec) and kept like any other (the last
//!   [`DEEP_KEEP`] of them; it refuses to start under [`DEEP_MIN_AVAIL_MB`]
//!   of available memory); its summary has `deep` with whether the root's
//!   turns and visits match the saved tree.
//!
//! Values are win probabilities in [0, 1] for the mover of the node shown.

use std::cmp::Reverse;
use std::collections::{HashMap, VecDeque};
use std::env::var;
use std::fs::{read_to_string, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::str::from_utf8;
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::spawn as thread_spawn;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Result};
use playground_core::Game;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{from_str as json_from_str, json, to_vec, Map as JsonMap, Value};
use zstd::stream::decode_all as zstd_decode_all;

use crate::bitboard::{bit, cells, Bb};
use crate::cgt::EvMode;
#[cfg(test)]
use crate::game::{encode_cell, ADJ_WINDOW};
use crate::game::{
    Minions, MinionsMove, MinionsState, ATTACKED, BID_MAX, BID_MIN, EXHAUSTED, MAX_TURNS, MOVED,
    PHASE_ATTACK, PHASE_SPAWN,
};
use crate::latgen::{apply_generaling_bid_handicap, load_pool, pick_best_generaling_bid};
#[cfg(test)]
use crate::lattice::{ExpandOut, ExpandReq, Pending, ValueOut};
use crate::lattice::{is_turn_sink_parts, necro_kill, Key, Kind, LNode, Lattice, LatticeEval, NONE};
use crate::lattice_ort::OrtLatticeEval;
use crate::lview::{D_UNIT_SPELLS_FULL, NET_SLOTS_ARB_K104, N_GLOBAL_SCALARS_S50};
#[cfg(test)]
use crate::map::idx;
use crate::map::{
    cell_name, cell_x, cell_y, generate_random_map, rot, DEFAULT_GRAVEYARD_BB, N, NO_CELL,
    NUM_CELLS, STANDARD_MAPS,
};
use crate::multiboard::{MatchState, TeamSpellPool, TurnPhase, B_MAX};
use crate::pickbench::salt as pick_salt;
#[cfg(test)]
use crate::spells::DUR_DOOM_SHIFT;
use crate::spells::{
    multiset_total, spell_mask_for_wave, try_spell_mask_for_wave, SpellCat, SpellId,
    SpellTargetKind, UnitDur, DUR_ATK_MOD, DUR_FROZEN_SYM, DUR_LUMBERING, DUR_PERSISTENT,
    DUR_SHACKLE, DUR_WING_CLIP, MAX_SPELLS_WAVE, NUM_SPELLS, SPELL_META, WAVE1_SPELL_MASK,
    WAVE2_SPELL_MASK, WAVE3_SPELL_MASK, WAVE4_SPELL_MASK, WAVE5_SPELL_MASK, WAVE6_SPELL_MASK,
    WILD_CARD_MODE_DAMAGE, WILD_CARD_MODE_UNSUMMON,
};
use crate::steps::{
    turn_actions, Stage, StepState, CS_DONE_CHOICE, END_DUR_DONE_CHOICE, END_DUR_DRAIN_CHOICE,
    PCB_DONE_CHOICE, SETTLE_ALT_CARD_CHOICE, SETTLE_DISCARD_CHOICE, SETTLE_PICK_OFFER_CHOICE,
    SETTLE_USE_WELL_CHOICE, SPELL_PHASE_DONE, SPELL_PHASE_S0_ALT_CARD, SPELL_PHASE_S1_WELL,
    SPELL_PHASE_S2_DEBT, SPELL_PHASE_S3_OFFER,
};
use crate::stepsp::LatticePlay;
use crate::techline::{GeneralingMove, SpecialTech, TechSlot, TechlineConfig, TechlineState};
#[cfg(test)]
use crate::tier1::{
    ORIGIN_BURST, ORIGIN_MUTANT, ORIGIN_RESIGN, ORIGIN_RESET_LETHAL, ORIGIN_REUSE,
};
use crate::tier1::{
    edge_v, effective_menu_visits, eval_generaling_bid_values, origin_str, ChanceKind,
    DummyGenEval, GeneralingEval, SpecialTurn, Stage1StepSummary, T1Node, T1Params, Tier1,
    TwoStageConfig,
};
use crate::tree_save::{board_of, hex, unhex};
use crate::turn::TurnSpec;
use crate::units::{
    sample_roster_for_wave, Attack, NecroSpec, RosterKind, TerrainKind, Unit, UnitStats,
    ADV_NECRO_FULL_NAMES, BUYABLE, NECRO_CATALOG_WAVE3, N_ADV_NECROS_FULL,
};

/// The seat's player, set by `serve --lattice-net`.
static SEAT: Mutex<Option<Arc<LatticePlay>>> = Mutex::new(None);
/// Optional Generaling evaluator (`GenCore` + `BoardEbm`), set by `serve --lattice-net`.
static GEN_EVAL: Mutex<Option<Arc<dyn GeneralingEval>>> = Mutex::new(None);
/// Metadata for the loaded lattice net, set by `serve --lattice-net`.
static NET_META: Mutex<Option<NetMeta>> = Mutex::new(None);
/// Default Spell Era wave (`0..=6`) used by `/config` and `/new`.
static SPELLS_WAVE: AtomicU8 = AtomicU8::new(0);
/// Default PIMC root determinization count (`K >= 1`) for `spells_enabled` turns.
static SPELLS_DET_K: AtomicUsize = AtomicUsize::new(4);
/// Maximum PIMC determinizations allowed from `/config`, `/plan`, or `/analyze`.
const MAX_SPELLS_DET_K: usize = 64;
/// The kept searches, oldest first, and the seat's latest.
static KEPT: Mutex<VecDeque<Arc<Mutex<Search>>>> = Mutex::new(VecDeque::new());
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static LAST_SEAT: AtomicU64 = AtomicU64::new(0);
/// The search in progress (or the last one), as `/live` serves it.
static LIVE: Mutex<Option<Value>> = Mutex::new(None);

/// Capabilities & architecture metadata of the loaded lattice evaluator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetMeta {
    pub dir: String,
    pub n_scalars: usize,
    pub lv_slots: usize,
    pub d_unit: usize,
    pub sparse_planes: usize,
    pub arb_roster: bool,
    pub arb_folded: bool,
    pub per_side_necro: bool,
    pub t1_split_global: bool,
    pub has_gen_core: bool,
    pub has_board_ebm: bool,
}

impl NetMeta {
    pub fn from_ort_eval(dir: &Path, ev: &OrtLatticeEval) -> Self {
        Self {
            dir: dir.to_string_lossy().into_owned(),
            n_scalars: ev.n_scalars(),
            lv_slots: ev.lv_slots(),
            d_unit: ev.d_unit(),
            sparse_planes: ev.sparse_planes(),
            arb_roster: ev.arb_roster(),
            arb_folded: ev.arb_folded(),
            per_side_necro: ev.per_side_necro(),
            t1_split_global: ev.t1_split_global(),
            has_gen_core: ev.has_gen_core(),
            has_board_ebm: ev.has_board_ebm(),
        }
    }

    pub fn spells_capable(&self) -> bool {
        self.n_scalars >= N_GLOBAL_SCALARS_S50
    }

    pub fn full46_capable(&self) -> bool {
        self.spells_capable()
            && self.lv_slots >= NET_SLOTS_ARB_K104
            && self.d_unit >= D_UNIT_SPELLS_FULL
    }

    pub fn to_json(&self) -> Value {
        let dur21 = self.lv_slots >= NET_SLOTS_ARB_K104 && self.d_unit >= D_UNIT_SPELLS_FULL;
        let flags8 = self.d_unit >= D_UNIT_SPELLS_FULL;
        json!({
            "dir": self.dir,
            "n_scalars": self.n_scalars,
            "lv_slots": self.lv_slots,
            "d_unit": self.d_unit,
            "sparse_planes": self.sparse_planes,
            "arb_roster": self.arb_roster,
            "arb_folded": self.arb_folded,
            "per_side_necro": self.per_side_necro,
            "t1_split_global": self.t1_split_global,
            "has_gen_core": self.has_gen_core,
            "has_board_ebm": self.has_board_ebm,
            "spells_capable": self.spells_capable(),
            "full46_capable": self.full46_capable(),
            "dur21": dur21,
            "flags8": flags8,
        })
    }
}

/// Generaling + Multi-Board UI configuration exposed via `/config` and `serve`/`lattice-ui` CLI flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeneralingUiConfig {
    pub generaling: bool,
    pub num_boards: u8,
    pub ev_mode: EvMode,
    pub split_global: bool,
    pub greedy_techline: bool,
    pub ply3_ebm: bool,
    pub gen_net: Option<String>,
    pub ebm_net: Option<String>,
    pub n1_stage1: u32,
    pub menu_visits: u32,
}

impl Default for GeneralingUiConfig {
    fn default() -> Self {
        Self {
            generaling: false,
            num_boards: 1,
            ev_mode: EvMode::ChainComonotone,
            split_global: false,
            greedy_techline: false,
            ply3_ebm: false,
            gen_net: None,
            ebm_net: None,
            n1_stage1: 64,
            menu_visits: 64,
        }
    }
}

static GENERALING_UI_CFG: Mutex<Option<GeneralingUiConfig>> = Mutex::new(None);

pub fn set_generaling_ui_config(cfg: GeneralingUiConfig) {
    *GENERALING_UI_CFG.lock().unwrap() = Some(cfg);
}

pub fn generaling_ui_config() -> GeneralingUiConfig {
    GENERALING_UI_CFG
        .lock()
        .unwrap()
        .clone()
        .unwrap_or_default()
}

pub fn set_spells_wave(wave: u8) {
    SPELLS_WAVE.store(wave.min(MAX_SPELLS_WAVE), Relaxed);
}

pub fn spells_wave() -> u8 {
    SPELLS_WAVE.load(Relaxed).min(MAX_SPELLS_WAVE)
}

pub fn set_spells_det_k(k: usize) {
    SPELLS_DET_K.store(k.clamp(1, MAX_SPELLS_DET_K), Relaxed);
}

pub fn spells_det_k() -> usize {
    SPELLS_DET_K.load(Relaxed).clamp(1, MAX_SPELLS_DET_K)
}

pub fn set_net_meta(meta: Option<NetMeta>) {
    *NET_META.lock().unwrap() = meta;
}

pub fn net_meta() -> Option<NetMeta> {
    NET_META.lock().unwrap().clone()
}

/// How the seat searches, set from the panel (`/config`): visits, or (secs
/// > 0) a time per move, and tier-1 visits in flight. None: the command
/// line's.
#[derive(Clone, Copy)]
pub struct Budget {
    pub n1: u32,
    pub secs: f64,
    pub inflight: usize,
}

static BUDGET: Mutex<Option<Budget>> = Mutex::new(None);
/// The seat's search parameters, set from the panel. None: the command
/// line's.
static PARAMS: Mutex<Option<T1Params>> = Mutex::new(None);

fn params() -> Result<T1Params> {
    if let Some(p) = PARAMS.lock().unwrap().clone() {
        return Ok(p);
    }
    Ok(seat()?.params.clone())
}

fn params_json(p: &T1Params) -> Value {
    json!({
        "c_puct": p.c_puct,
        "pw_c": p.pw_c,
        "pw_alpha": p.pw_alpha,
        "c2": p.c2,
        "retries": p.retries,
        "widen_budget": p.widen_budget,
        "value_prior_tau": p.value_prior_tau,
        "energy_prior": p.energy_prior,
        "energy_temp": p.energy_temp,
        "quick": p.quick,
        "random_order": p.random_order,
        "pri_denom_cap": p.pri_denom_cap,
        "pw_c_deep": p.pw_c_deep,
        "backup_p": p.backup_p,
        "early_widen_stop": p.early_widen_stop,
        "reuse_p": p.reuse_p,
        "reuse_level": p.reuse_level,
        "core_thompson": p.core_thompson,
        "mutant_p": p.mutant_p,
        "mutant_fast": p.mutant_fast,
        "mutant_fast_hybrid": p.mutant_fast_hybrid,
        "mutant_p_deep": p.mutant_p_deep,
        "mutant_guide_temp": p.mutant_guide_temp,
        "fmut_followup": p.fmut_followup,
        "core_pool": p.core_pool,
        "core_pool_c": p.core_pool_c,
        "core_pool_burst": p.core_pool_burst,
        "core_pool_burst_cap": p.core_pool_burst_cap,
        "core_pool_burst_min_revisits": p.core_pool_burst_min_revisits,
        "core_pool_burst_screen": p.core_pool_burst_screen,
        "core_pool_ew": p.core_pool_ew,
        "core_pool_ew_rel": p.core_pool_ew_rel,
        "core_pool_max_park": p.core_pool_max_park,
        "core_pool_revisit_cap": p.core_pool_revisit_cap,
        "core_pool_deep_min": p.core_pool_deep_min,
        "energy_1n": p.energy_1n,
        "energy_1n_core": p.energy_1n_core,
        "energy_1n_core_strict": p.energy_1n_core_strict,
        "c_qspread": p.c_qspread,
        "pw_c_deep_flat": p.pw_c_deep_flat,
        "pw_flat_std": p.pw_flat_std,
        "pick_proven_win": p.pick_proven_win,
    })
}

fn tier1_stats_json(t: &Tier1) -> Value {
    let lat_descents = t
        .nodes
        .first()
        .and_then(|nd| nd.lattice.as_ref())
        .map_or(0, |l| l.stats.descents);
    json!({
        "widen_mutant": t.stats.widen_mutant,
        "widen_reused": t.stats.widen_reused,
        "core_pool_burst": t.stats.core_pool_burst,
        "core_pool_promoted": t.stats.core_pool_promoted,
        "core_pool_parked": t.stats.core_pool_parked,
        "max_depth": t.max_depth(),
        "lat_descents": lat_descents,
    })
}

/// Set the parameters `q` names; whether any was.
fn set_params(p: &mut T1Params, q: &HashMap<String, String>) -> bool {
    let mut set = false;
    let mut f = |k: &str, x: &mut f32| {
        if let Some(v) = q.get(k).and_then(|v| v.parse::<f32>().ok()) {
            if v.is_finite() {
                *x = v;
                set = true;
            }
        }
    };
    f("c_puct", &mut p.c_puct);
    f("pw_c", &mut p.pw_c);
    f("pw_alpha", &mut p.pw_alpha);
    f("c2", &mut p.c2);
    f("value_prior_tau", &mut p.value_prior_tau);
    f("energy_temp", &mut p.energy_temp);
    let mut u = |k: &str, x: &mut u32| {
        if let Some(v) = q.get(k).and_then(|v| v.parse::<u32>().ok()) {
            *x = v.max(1);
            set = true;
        }
    };
    u("retries", &mut p.retries);
    u("widen_budget", &mut p.widen_budget);
    let mut b = |k: &str, x: &mut bool| {
        if let Some(v) = q.get(k) {
            *x = v == "1" || v == "true";
            set = true;
        }
    };
    b("energy_prior", &mut p.energy_prior);
    b("quick", &mut p.quick);
    b("random_order", &mut p.random_order);
    set
}

fn budget() -> Result<Budget> {
    if let Some(b) = *BUDGET.lock().unwrap() {
        return Ok(b);
    }
    let p = seat()?;
    Ok(Budget {
        n1: p.n1,
        secs: 0.0,
        inflight: p.inflight,
    })
}
const KEEP: usize = 8;

pub struct Search {
    pub id: u64,
    pub n1: u32,
    pub ms: u64,
    pub real: MinionsState,
    pub t: Option<Tier1>,
    /// The parameters it searched with.
    pub params: T1Params,
    /// The chosen turn's tier-1 node; or, for a turn that kills the enemy
    /// necromancer (no search), that turn's end.
    pub chosen: Option<u32>,
    pub kill: Option<StepState>,
    /// A deep search's position and its check against the saved tree.
    pub deep: Option<(usize, Value)>,
    /// Number of PIMC root determinizations used (`1` for non-spell or single-world search).
    pub det_k: usize,
    /// Winning aggregated PIMC action when `det_k > 1` on a `spells_enabled` position.
    pub det_chosen: Option<(TurnSpec, Option<SpecialTurn>)>,
    /// Mean root value across all `det_k` determinized worlds when `det_k > 1`.
    pub det_value: Option<f64>,
    /// Top aggregated PIMC turn candidates across all `det_k` worlds when `det_k > 1`.
    pub det_candidates: Option<Vec<Value>>,
    /// Stage-1 Generaling substep summaries for `/gen_plan` and `/gen_analyze` searches.
    pub stage1_steps: Option<Vec<Value>>,
    /// Stage-1 Generaling root value for `/gen_plan` and `/gen_analyze` searches.
    pub stage1_gen_v: Option<f32>,
    /// Cached `refuted_dead_count` per tier-1 node so `?k=K` slider drags
    /// never rescan `l.nodes × taken_sinks` under the search mutex.
    refuted_dead: Mutex<HashMap<u32, u64>>,
}

pub fn configure(play: LatticePlay) {
    *SEAT.lock().unwrap() = Some(Arc::new(play));
}

pub fn configure_with_meta(play: LatticePlay, meta: Option<NetMeta>) {
    *SEAT.lock().unwrap() = Some(Arc::new(play));
    *NET_META.lock().unwrap() = meta;
}

pub fn configure_with_gen_eval(
    play: LatticePlay,
    meta: Option<NetMeta>,
    gen_eval: Option<Arc<dyn GeneralingEval>>,
) {
    *SEAT.lock().unwrap() = Some(Arc::new(play));
    *NET_META.lock().unwrap() = meta;
    *GEN_EVAL.lock().unwrap() = gen_eval;
}

fn gen_eval_or_dummy(ply3_ebm: bool) -> Arc<dyn GeneralingEval> {
    if let Some(ge) = GEN_EVAL.lock().unwrap().clone() {
        return ge;
    }
    Arc::new(DummyGenEval {
        enable_ebm: ply3_ebm,
    })
}

pub fn is_configured() -> bool {
    SEAT.lock().unwrap().is_some()
}

fn seat() -> Result<Arc<LatticePlay>> {
    SEAT.lock()
        .unwrap()
        .clone()
        .ok_or_else(|| anyhow!("no lattice net configured"))
}

/// Search `real` with budget `b` and the seat's parameters, and keep the
/// search.
pub fn search(real: &MinionsState, b: Budget) -> Result<Arc<Mutex<Search>>> {
    search_with(real, b, params()?)
}

fn search_with(real: &MinionsState, b: Budget, params: T1Params) -> Result<Arc<Mutex<Search>>> {
    let k = if real.spells_enabled {
        spells_det_k()
    } else {
        1
    };
    search_with_opts(real, b, params, k, real.spells_enabled)
}

fn search_with_opts(
    real: &MinionsState,
    b: Budget,
    params: T1Params,
    det_k: usize,
    use_det: bool,
) -> Result<Arc<Mutex<Search>>> {
    let play = seat()?;
    let s = run_search_with_eval(play.eval.as_ref(), real, b, params, det_k, use_det, true)?;
    let s = Arc::new(Mutex::new(s));
    let mut kept = KEPT.lock().unwrap();
    kept.push_back(s.clone());
    while kept.len() > KEEP {
        kept.pop_front();
    }
    Ok(s)
}

fn run_search_with_eval(
    eval: &dyn LatticeEval,
    real: &MinionsState,
    b: Budget,
    params: T1Params,
    det_k: usize,
    use_det: bool,
    publish_live: bool,
) -> Result<Search> {
    // A time budget runs until the clock (visits capped high).
    let n1 = if b.secs > 0.0 { 10_000_000 } else { b.n1 };
    let salt = NEXT_ID.load(Relaxed);
    let k = if real.spells_enabled && use_det {
        det_k.clamp(1, MAX_SPELLS_DET_K)
    } else {
        1
    };
    let t0 = Instant::now();
    let mut s = Search {
        id: NEXT_ID.fetch_add(1, Relaxed),
        n1,
        ms: 0,
        real: real.clone(),
        t: None,
        params: params.clone(),
        chosen: None,
        kill: None,
        deep: None,
        det_k: k,
        det_chosen: None,
        det_value: None,
        det_candidates: None,
        stage1_steps: None,
        stage1_gen_v: None,
        refuted_dead: Mutex::new(HashMap::new()),
    };

    let inflight = b.inflight.max(1);
    let deadline = (b.secs > 0.0).then(|| t0 + Duration::from_secs_f64(b.secs));

    let direct_kill = {
        let kill_real = if real.spells_enabled && use_det {
            let det_seed = salt ^ 0x9E37_79B9_7F4A_7C15;
            real.determinize_for_mover(det_seed)
        } else {
            real.clone()
        };
        let st0 = StepState::begin(&kill_real, salt);
        if st0.is_terminal() {
            None
        } else {
            necro_kill(&st0).ok()
        }
    };

    if let Some(end) = direct_kill {
        s.kill = Some(end);
    } else if real.spells_enabled && use_det && (k > 1 || params.c_ch1 > 0.0) {
        // Unified single-tree Tier-1 PW chance search (`W44-G5`), replacing K parallel trees.
        let det_seed = salt ^ 0x9E37_79B9_7F4A_7C15;
        let det_real = real.determinize_for_mover(det_seed);
        let st = StepState::begin(&det_real, det_seed);
        let mut pw_params = params.clone();
        if pw_params.c_ch1 == 0.0 {
            pw_params.c_ch1 = 1.5;
            pw_params.alpha_ch1 = 0.5;
            pw_params.c_ch = 1.0;
            pw_params.alpha_ch = 0.5;
        }
        pw_params.spells_det_k = 1;
        let mut t = Tier1::new(st.clone(), pw_params.clone());
        let mut shown = Instant::now();
        if publish_live {
            *LIVE.lock().unwrap() = Some(live_json(&t, &s, 0, true, t0, b));
        }
        let mut done = t.run_until_cb(eval, n1, inflight, deadline, &mut |t, started| {
            if publish_live && shown.elapsed().as_millis() >= 150 {
                shown = Instant::now();
                *LIVE.lock().unwrap() = Some(live_json(t, &s, started, true, t0, b));
            }
        })?;
        if t.best_child().is_none() {
            let mut p_fb = pw_params.clone();
            p_fb.no_handoff = Some(false);
            t = Tier1::new(st, p_fb);
            t.run_inflight(eval, n1, inflight)?;
            done = t.visits_done;
        }
        let picked = t.best_child();
        let mut root_kids: Vec<(u32, f64, u32)> = t.nodes[0]
            .children
            .iter()
            .copied()
            .map(|c| {
                let cn = &t.nodes[c as usize];
                (c, cn.q_for_parent(), cn.n)
            })
            .collect();
        root_kids.sort_by(|&(ca, qa, na), &(cb, qb, nb)| {
            qb.total_cmp(&qa)
                .then_with(|| (Some(cb) == picked).cmp(&(Some(ca) == picked)))
                .then_with(|| nb.cmp(&na))
        });
        let det_cands: Vec<Value> = root_kids
            .iter()
            .take(12)
            .map(|&(c, q_val, cn_n)| {
                let cn = &t.nodes[c as usize];
                let spec = *cn.state.done();
                let special = cn.special_turn.clone();
                let acts = spec_turn_actions(real, &spec, special.as_ref()).ok();
                let lbl = acts
                    .as_ref()
                    .map_or_else(|| "?".to_string(), |a| format_actions_label(real, a));
                let post_hex = acts.as_ref().map(|a| {
                    let mut cur = real.clone();
                    for m in a {
                        cur = Minions::apply(&cur, m);
                    }
                    board_hex(&cur)
                });
                let worlds = if cn.is_chance {
                    if cn.chance_kind == ChanceKind::MergeProxy && cn.canon_chance != NONE {
                        t.nodes[cn.canon_chance as usize].children.len()
                    } else {
                        cn.children.len()
                    }
                } else {
                    1
                };
                json!({
                    "label": lbl,
                    "n": cn_n,
                    "q": q_val,
                    "worlds": worlds,
                    "chosen": Some(c) == picked,
                    "board": post_hex,
                })
            })
            .collect();
        if let Some(cid) = picked {
            let cn = &t.nodes[cid as usize];
            s.det_chosen = Some((*cn.state.done(), cn.special_turn.clone()));
        }
        s.det_value = Some(t.root_value());
        s.det_candidates = Some(det_cands);
        s.params = pw_params;
        s.n1 = done;
        s.chosen = picked;
        if publish_live {
            *LIVE.lock().unwrap() = Some(live_json(&t, &s, done, false, t0, b));
        }
        s.t = Some(t);
    } else {
        let search_real = if real.spells_enabled && use_det {
            let det_seed = salt ^ 0x9E37_79B9_7F4A_7C15;
            real.determinize_for_mover(det_seed)
        } else {
            real.clone()
        };
        let start = StepState::begin(&search_real, salt);
        let kill = if start.is_terminal() {
            None
        } else {
            necro_kill(&start).ok()
        };
        if let Some(end) = kill {
            s.kill = Some(end);
        } else {
            let mut t = Tier1::new(start, params);
            // One run, publishing the search as it goes (`/live`) from the progress callback (2026-11-08: it ran in chunks
            // of 4 x in flight, which drained the pipeline at every chunk and, with `t1x tail`, dropped each chunk's
            // stragglers).
            let mut shown = Instant::now();
            // A time budget stops starting visits at the deadline (`t1x tail` > 0 then drops the visits in flight; without
            // it they finish).
            if publish_live {
                *LIVE.lock().unwrap() = Some(live_json(&t, &s, 0, true, t0, b));
            }
            let done = t.run_until_cb(eval, n1, inflight, deadline, &mut |t, started| {
                if publish_live && shown.elapsed().as_millis() >= 150 {
                    shown = Instant::now();
                    *LIVE.lock().unwrap() = Some(live_json(t, &s, started, true, t0, b));
                }
            })?;
            s.n1 = done;
            s.chosen = t.best_child();
            if publish_live {
                *LIVE.lock().unwrap() = Some(live_json(&t, &s, done, false, t0, b));
            }
            s.t = Some(t);
        }
    }
    s.ms = t0.elapsed().as_millis() as u64;
    Ok(s)
}

/// Deep searches kept at once (each can take several GB).
pub const DEEP_KEEP: usize = 1;
/// A deep search starts only with this much memory available (MB): one
/// takes up to ~7 GB, and the cycle's self-play peaks near 20 GB beside it.
const DEEP_MIN_AVAIL_MB: u64 = 10_000;

fn mem_available_mb() -> Option<u64> {
    let m = read_to_string("/proc/meminfo").ok()?;
    let l = m.lines().find(|l| l.starts_with("MemAvailable:"))?;
    Some(l.split_whitespace().nth(1)?.parse::<u64>().ok()? / 1024)
}

/// The saved deep run's directory and settings (`deep.json`).
struct DeepRun {
    dir: PathBuf,
    positions: Vec<StepState>,
    seed: u64,
    inflight: usize,
    checkpoints: Vec<u32>,
    meta: Value,
}

fn deep_run() -> Result<&'static DeepRun> {
    static RUN: OnceLock<DeepRun> = OnceLock::new();
    if let Some(r) = RUN.get() {
        return Ok(r);
    }
    let dir = PathBuf::from(
        var("LATTICE_DEEP_RUN")
            .unwrap_or_else(|_| "data/models/minions/lattice537/deep/run32k".into()),
    );
    let meta: Value = json_from_str(&read_to_string(dir.join("deep.json"))?)?;
    let pos = dir.join(meta["positions"].as_str().unwrap_or("../positions.bin"));
    let run = DeepRun {
        positions: load_pool(&pos)?,
        seed: meta["seed"].as_u64().unwrap_or(1),
        inflight: meta["inflight"].as_u64().unwrap_or(256) as usize,
        checkpoints: meta["checkpoints"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64())
                    .map(|x| x as u32)
                    .collect()
            })
            .unwrap_or_default(),
        dir,
        meta,
    };
    ensure!(!run.checkpoints.is_empty(), "deep.json has no checkpoints");
    Ok(RUN.get_or_init(|| run))
}

/// A saved tree's root turns' visits, in the order found
/// (`pickbench::save_tree`'s layout).
fn saved_root_visits(path: &Path) -> Result<(u32, Vec<u32>)> {
    let b = zstd_decode_all(File::open(path)?)?;
    ensure!(b.len() > 32 && &b[..8] == b"T1TREE01", "not a saved tree");
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let nodes = u(8) as usize;
    let sl = u(28) as usize;
    let base = 32 + sl;
    let mut root = Vec::new();
    for i in 1..nodes {
        let o = base + 48 * i;
        if u(o) == 0 {
            root.push(u(o + 16));
        }
    }
    Ok((nodes as u32, root))
}

fn deep_list() -> Result<Value> {
    let run = deep_run()?;
    let mut picks: HashMap<u64, Value> = HashMap::new();
    if let Ok(f) = read_to_string(run.dir.join("pick.jsonl")) {
        for l in f.lines() {
            if let Ok(v) = json_from_str::<Value>(l) {
                if let Some(i) = v["i"].as_u64() {
                    picks.insert(i, v);
                }
            }
        }
    }
    let mut rows = Vec::new();
    for i in 0..run.positions.len() {
        if !run.dir.join(format!("trees/pos_{i:04}.bin.zst")).is_file() {
            continue;
        }
        let p = picks.get(&(i as u64));
        let last = p
            .and_then(|p| p["checkpoints"].as_array())
            .and_then(|a| a.last());
        rows.push(json!({
            "i": i,
            "turn": run.positions[i].real_base().turn,
            "children": last.map(|c| c["children"].clone()),
            "pick_n": last.map(|c| c["n"].clone()),
            "pick_q": last.map(|c| c["q"].clone()),
            "root_q": last.map(|c| c["root_q"].clone()),
            "secs": last.map(|c| c["secs"].clone()),
        }));
    }
    Ok(json!({"dir": run.dir.to_string_lossy(), "meta": run.meta, "positions": rows}))
}

/// Position `i`'s deep search, re-run exactly as `lattice-pick` ran it: its
/// salt, the seat's net and parameters, and the same checkpoints (each one
/// drains the visits in flight, which shapes the tree).
fn deep_search(i: usize) -> Result<Arc<Mutex<Search>>> {
    if let Some(s) = KEPT
        .lock()
        .unwrap()
        .iter()
        .find(|s| s.lock().unwrap().deep.as_ref().map(|d| d.0) == Some(i))
    {
        return Ok(s.clone());
    }
    let run = deep_run()?;
    // Drop the kept deep search first: its memory counts against the next.
    KEPT.lock()
        .unwrap()
        .retain(|s| s.lock().unwrap().deep.is_none());
    if let Some(a) = mem_available_mb() {
        ensure!(
            a >= DEEP_MIN_AVAIL_MB,
            "only {a} MB of memory available (a deep search needs {DEEP_MIN_AVAIL_MB}); try again when the cycle is between phases or paused"
        );
    }
    let s0 = run
        .positions
        .get(i)
        .ok_or_else(|| anyhow!("no position {i}"))?;
    let real = s0.real_base();
    let start = StepState::begin(&real, pick_salt(run.seed, i as u64));
    ensure!(
        !start.is_terminal() && necro_kill(&start).is_err(),
        "position {i} has no search (terminal or a necromancer kill)"
    );
    let play = seat()?;
    let t0 = Instant::now();
    let n1 = *run.checkpoints.iter().max().unwrap();
    let mut s = Search {
        id: NEXT_ID.fetch_add(1, Relaxed),
        n1,
        ms: 0,
        real: real.clone(),
        t: None,
        params: play.params.clone(),
        chosen: None,
        kill: None,
        deep: None,
        det_k: 1,
        det_chosen: None,
        det_value: None,
        det_candidates: None,
        stage1_steps: None,
        stage1_gen_v: None,
        refuted_dead: Mutex::new(HashMap::new()),
    };
    let mut t = Tier1::new(start, play.params.clone());
    let b = Budget {
        n1,
        secs: 0.0,
        inflight: run.inflight,
    };
    let mut done = 0;
    *LIVE.lock().unwrap() = Some(live_json(&t, &s, 0, true, t0, b));
    for &c in &run.checkpoints {
        t.run_inflight(play.eval.as_ref(), c - done, run.inflight)?;
        done = c;
        *LIVE.lock().unwrap() = Some(live_json(&t, &s, done, done < n1, t0, b));
    }
    s.chosen = t.best_child();
    let mine: Vec<u32> = t.nodes[0]
        .children
        .iter()
        .map(|&c| t.nodes[c as usize].n)
        .collect();
    let check = match saved_root_visits(&run.dir.join(format!("trees/pos_{i:04}.bin.zst"))) {
        Ok((nodes, saved)) => json!({
            "match": saved == mine,
            "saved_nodes": nodes,
            "nodes": t.nodes.len(),
            "saved_root_turns": saved.len(),
            "root_turns": mine.len(),
        }),
        Err(e) => json!({"error": e.to_string()}),
    };
    s.deep = Some((i, check));
    s.t = Some(t);
    s.ms = t0.elapsed().as_millis() as u64;
    let s = Arc::new(Mutex::new(s));
    let mut kept = KEPT.lock().unwrap();
    kept.push_back(s.clone());
    // Only the newest DEEP_KEEP deep searches stay.
    let deep: Vec<usize> = (0..kept.len())
        .filter(|&j| kept[j].lock().unwrap().deep.is_some())
        .collect();
    for &j in deep.iter().rev().skip(DEEP_KEEP) {
        kept.remove(j);
    }
    while kept.len() > KEEP {
        kept.pop_front();
    }
    Ok(s)
}

/// The seat's turn from `real`: its actions, and the mover's value in [-1, 1].
pub fn plan(real: &MinionsState, max_visits: Option<u32>) -> Result<(Vec<MinionsMove>, f64)> {
    // The panel's budget when set; else the UI's visits, else the seat's.
    let mut b = budget()?;
    if BUDGET.lock().unwrap().is_none() {
        if let Some(v) = max_visits {
            b.n1 = v;
        }
    }
    let s = search(real, b)?;
    let s = s.lock().unwrap();
    LAST_SEAT.store(s.id, Relaxed);
    if let Some(end) = &s.kill {
        return Ok((turn_actions(real, end.done())?, 1.0));
    }
    if let Some((spec, special)) = &s.det_chosen {
        let actions = spec_turn_actions(real, spec, special.as_ref())?;
        let rv = s
            .det_value
            .unwrap_or_else(|| s.t.as_ref().map_or(0.5, Tier1::root_value));
        return Ok((actions, 2.0 * rv - 1.0));
    }
    let t = s.t.as_ref().expect("searched");
    let c = s
        .chosen
        .ok_or_else(|| anyhow!("no turn found\n{}", real.render()))?;
    let actions = node_turn_actions(real, &t.nodes[c as usize])?;
    Ok((actions, 2.0 * t.root_value() - 1.0))
}

/// A search in progress: visits so far, the root's turns (most visited
/// first) and the latest visits' paths, turn by turn.
fn live_json(
    t: &Tier1,
    s: &Search,
    done: u32,
    running: bool,
    t0: Instant,
    b: Budget,
) -> Value {
    let root = &t.nodes[0];
    let pri = t.priors(0);
    let mut kids: Vec<(usize, u32)> = root.children.iter().copied().enumerate().collect();
    kids.sort_by_key(|&(_, c)| Reverse(t.nodes[c as usize].n));
    let label = |c: u32| {
        let ch = &t.nodes[c as usize];
        if ch.parent == NONE {
            format!("chance:{}", ch.chance_kind.as_str())
        } else {
            turn_label_node(&t.nodes[ch.parent as usize].state, ch)
        }
    };
    let children: Vec<Value> = kids
        .iter()
        .take(24)
        .map(|&(i, c)| {
            let ch = &t.nodes[c as usize];
            json!({
                "t": c,
                "label": label(c),
                "n": ch.n,
                "q": (ch.n > 0).then(|| ch.q_for_parent()),
                "prior": pri.get(i),
                "found": ch.found,
                "found_visit": ch.found_visit,
                "found_at": ch.log.first().map(|e| t.parent_visit_index_under(0, e.0)),
                "last_at": ch.log.last().map(|e| t.parent_visit_index_under(0, e.0)),
                "origin": origin_str(ch.origin),
                "same_side": ch.same_side,
                "is_chance": ch.is_chance,
                "chance_kind": ch.chance_kind.as_str(),
                "merged": matches!(ch.chance_kind, ChanceKind::MergeProxy | ChanceKind::MergedWorld),
            })
        })
        .collect();
    let recent: Vec<Value> = t
        .recent
        .iter()
        .rev()
        .map(|(path, v)| {
            json!({
                "path": path[1..].iter().map(|&c| label(c)).collect::<Vec<_>>(),
                "value": v,
            })
        })
        .collect();
    json!({
        "id": s.id,
        "board_n": N,
        "running": running,
        "visits": done,
        "n1": b.n1,
        "secs": b.secs,
        "inflight": b.inflight,
        "ms": t0.elapsed().as_millis() as u64,
        "turn": s.real.turn,
        "side": s.real.side,
        "spells_enabled": s.real.spells_enabled,
        "spells_wave": state_spells_wave(&s.real),
        "spells_det_k": s.det_k,
        "q": (root.n > 0).then(|| t.root_value()),
        "turns": root.children.len(),
        "t1_nodes": t.nodes.len(),
        "stats": tier1_stats_json(t),
        "children": children,
        "recent": recent,
    })
}

fn find(id: u64) -> Result<Arc<Mutex<Search>>> {
    KEPT.lock()
        .unwrap()
        .iter()
        .find(|s| s.lock().unwrap().id == id)
        .cloned()
        .ok_or_else(|| anyhow!("search {id} is no longer kept"))
}

pub(crate) fn board_hex(s: &MinionsState) -> String {
    hex(&Minions::encode_state(s))
}

fn spec_turn_actions(
    parent_real: &MinionsState,
    spec: &TurnSpec,
    special: Option<&SpecialTurn>,
) -> Result<Vec<MinionsMove>> {
    if let Some(st) = special {
        let raw = match st {
            SpecialTurn::NecroReset(acts) | SpecialTurn::Resign(acts) => acts,
        };
        if parent_real.side == 1 {
            return Ok(raw.iter().map(MinionsMove::rotated).collect());
        }
        return Ok(raw.clone());
    }
    turn_actions(parent_real, spec)
}

/// A complete turn from `from` (a turn start) to `to`, compactly: moves
/// `Zc0→d1`, attacks `d1✕e2`, buys `+Z`, spawns `Z@b1`.
/// The real position after the complete turn from `from` (a turn start) to
/// `to`, played out.
pub(crate) fn node_turn_actions(
    parent_real: &MinionsState,
    ch: &T1Node,
) -> Result<Vec<MinionsMove>> {
    spec_turn_actions(parent_real, ch.state.done(), ch.special_turn.as_ref())
}

pub(crate) fn post_position(from: &StepState, to: &StepState) -> Option<MinionsState> {
    let mut s = from.real_base();
    for m in &turn_actions(&s, to.done()).ok()? {
        s = Minions::apply(&s, m);
    }
    Some(s)
}

pub(crate) fn post_position_node(from: &StepState, ch: &T1Node) -> Option<MinionsState> {
    let mut s = from.real_base();
    for m in &node_turn_actions(&s, ch).ok()? {
        s = Minions::apply(&s, m);
    }
    Some(s)
}

fn format_single_action_label(s: &MinionsState, m: &MinionsMove) -> String {
    let letter = |sd: u8, u: Unit| s.stats_for(sd, u).ch.to_ascii_uppercase();
    let buy_letter = |u: Unit| s.buyable_stats(u).ch.to_ascii_uppercase();
    match *m {
        MinionsMove::Move { from, to } => {
            let u = s.piece_at(from).map_or('?', |(sd, u)| letter(sd, u));
            format!("{u}{}→{}", cell_name(from), cell_name(to))
        }
        MinionsMove::Cycle { .. } => m
            .relocations()
            .map(|(from, to)| {
                let u = s.piece_at(from).map_or('?', |(sd, u)| letter(sd, u));
                format!("{u}{}→{}", cell_name(from), cell_name(to))
            })
            .collect::<Vec<_>>()
            .join(" "),
        MinionsMove::Attack { from, to } => format!("{}✕{}", cell_name(from), cell_name(to)),
        MinionsMove::AttackSplit { from, to, dmg } => {
            format!("{}✕{}({dmg})", cell_name(from), cell_name(to))
        }
        MinionsMove::Buy(u) => format!("+{}", buy_letter(u)),
        MinionsMove::Spawn { unit, at } => format!("{}@{}", buy_letter(unit), cell_name(at)),
        MinionsMove::EndPhase => String::new(),
        MinionsMove::Resign => "resign".to_string(),
        MinionsMove::Exile { at } => {
            let u = s.piece_at(at).map_or('?', |(sd, u)| letter(sd, u));
            format!("✕{u}{}", cell_name(at))
        }
        MinionsMove::PickNecro(slot) => {
            let name = ADV_NECRO_FULL_NAMES.get(slot as usize).copied().unwrap_or("?");
            format!("pick {name}")
        }
        MinionsMove::CastSpell { spell, target } => {
            if target == NO_CELL {
                format!("cast {spell}")
            } else {
                format!("cast {spell}@{}", cell_name(target))
            }
        }
        MinionsMove::CastSpell2 {
            spell,
            target,
            target2,
        } => {
            if spell == SpellId::WildCard && target2 == WILD_CARD_MODE_DAMAGE {
                format!("cast2 {spell}@{}->damage", cell_name(target))
            } else if spell == SpellId::WildCard && target2 == WILD_CARD_MODE_UNSUMMON {
                format!("cast2 {spell}@{}->unsummon", cell_name(target))
            } else {
                format!("cast2 {spell}@{}->{}", cell_name(target), cell_name(target2))
            }
        }
        MinionsMove::SpawnTerrain { unit, terrain, dst } => {
            let tname = TerrainKind::from_u8(terrain).map_or("?", TerrainKind::name);
            format!("terrain {tname}@{}->{}", cell_name(unit), cell_name(dst))
        }
        MinionsMove::CastSpell3 {
            spell,
            target,
            target2,
            arg,
        } => {
            if spell == SpellId::Terraform {
                let tname = TerrainKind::from_u8(arg).map_or("?", TerrainKind::name);
                format!(
                    "cast3 {spell}@{}->{}({tname})",
                    cell_name(target),
                    cell_name(target2)
                )
            } else {
                format!(
                    "cast3 {spell}@{}->{}({arg})",
                    cell_name(target),
                    cell_name(target2)
                )
            }
        }
        MinionsMove::DiscardSpell { spell } => format!("discard {spell}"),
        MinionsMove::PickSpell { idx } => {
            let offered = s.spells.as_deref().and_then(|sp| sp.cold.offered);
            if let Some(picked) = offered.and_then(|pool| pool.get(idx as usize)) {
                format!("pick_spell {picked}")
            } else {
                format!("pick_spell {idx}")
            }
        }
    }
}

fn format_actions_label(real: &MinionsState, actions: &[MinionsMove]) -> String {
    let mut s = real.clone();
    let mut out = Vec::new();
    for m in actions {
        let t = format_single_action_label(&s, m);
        if !t.is_empty() {
            out.push(t);
        }
        s = Minions::apply(&s, m);
    }
    if out.is_empty() {
        "pass".to_string()
    } else {
        out.join("  ")
    }
}

pub(crate) fn turn_label(from: &StepState, to: &StepState) -> String {
    let real = from.real_base();
    let Ok(actions) = turn_actions(&real, to.done()) else {
        return "?".to_string();
    };
    format_actions_label(&real, &actions)
}

pub(crate) fn turn_label_node(from: &StepState, ch: &T1Node) -> String {
    let real = from.real_base();
    let Ok(actions) = node_turn_actions(&real, ch) else {
        return "?".to_string();
    };
    format_actions_label(&real, &actions)
}

fn summary(s: &Search) -> Value {
    json!({
        "id": s.id,
        "board_n": N,
        "n1": s.n1,
        "ms": s.ms,
        "turn": s.real.turn,
        "side": s.real.side,
        "spells_enabled": s.real.spells_enabled,
        "spells_wave": state_spells_wave(&s.real),
        "spells_det_k": s.det_k,
        "board": board_hex(&s.real),
        "kill": s.kill.as_ref().map(|e| turn_label(&StepState::begin(&s.real, 0), e)),
        "root": s.t.as_ref().map(|_| 0),
        "chosen": s.chosen,
        "visits": s.t.as_ref().map_or(0, |t| t.visits_done),
        "params": params_json(&s.params),
        "t1_nodes": s.t.as_ref().map_or(0, |t| t.nodes.len()),
        "stats": s.t.as_ref().map(tier1_stats_json),
        "deep": s.deep.as_ref().map(|(i, v)| json!({"i": i, "check": v})),
        "det_candidates": s.det_candidates,
        "stage1_steps": s.stage1_steps,
        "stage1_gen_v": s.stage1_gen_v,
        "lattice_nodes": s.t.as_ref().map_or(0, |t| t
            .nodes
            .iter()
            .filter_map(|n| n.lattice.as_ref())
            .map(|l| l.nodes.len())
            .sum::<usize>()),
    })
}

// ── Full-46 Spell Catalog, State JSON Serialization, & Game Creation ────────

fn wave_for_spell_mask(mask: u64) -> u8 {
    match mask {
        0 => 0,
        WAVE1_SPELL_MASK => 1,
        WAVE2_SPELL_MASK => 2,
        WAVE3_SPELL_MASK => 3,
        WAVE4_SPELL_MASK => 4,
        WAVE5_SPELL_MASK => 5,
        WAVE6_SPELL_MASK => 6,
        other => {
            for w in 1..=MAX_SPELLS_WAVE {
                if (other & !spell_mask_for_wave(w)) == 0 {
                    return w;
                }
            }
            MAX_SPELLS_WAVE
        }
    }
}

fn state_spells_wave(state: &MinionsState) -> u8 {
    if !state.spells_enabled {
        return 0;
    }
    state
        .spells
        .as_deref()
        .map_or(0, |sp| wave_for_spell_mask(sp.cold.active_mask))
}

fn spell_wave_first(id: SpellId) -> u8 {
    let b = id.bit();
    for w in 1..=MAX_SPELLS_WAVE {
        if (spell_mask_for_wave(w) & b) != 0 {
            return w;
        }
    }
    MAX_SPELLS_WAVE
}

const fn spell_cat_name(cat: SpellCat) -> &'static str {
    match cat {
        SpellCat::Cat1a => "cat1a",
        SpellCat::Cat1b => "cat1b",
        SpellCat::Cat1c => "cat1c",
        SpellCat::Cat2a => "cat2a",
        SpellCat::Cat2b => "cat2b",
        SpellCat::Cat3a => "cat3a",
        SpellCat::Cat3b => "cat3b",
        SpellCat::Cat4a => "cat4a",
        SpellCat::Cat4b => "cat4b",
        SpellCat::Cat4c => "cat4c",
        SpellCat::Cat4d => "cat4d",
    }
}

const fn spell_target_kind_name(k: SpellTargetKind) -> &'static str {
    match k {
        SpellTargetKind::FriendlyMinion => "friendly_minion",
        SpellTargetKind::EnemyMinion => "enemy_minion",
        SpellTargetKind::Global => "global",
        SpellTargetKind::Other => "other",
    }
}

const fn spell_ui_spec(id: SpellId) -> (&'static str, &'static str, u8, &'static str) {
    match id {
        SpellId::Fester => (
            "Fester",
            "enemy_unit",
            1,
            "Deal +1 damage to a damaged enemy minion.",
        ),
        SpellId::Dismember => (
            "Dismember",
            "enemy_unit",
            1,
            "Deal +2 damage to a damaged enemy minion.",
        ),
        SpellId::Unsummon => (
            "Unsummon",
            "enemy_unit",
            1,
            "Unsummon (*) a damaged enemy minion.",
        ),
        SpellId::CriticalHit => (
            "Critical Hit",
            "enemy_unit",
            1,
            "Double the next damage dealt to target enemy minion this turn.",
        ),
        SpellId::Cleave => (
            "Cleave",
            "friendly_to_enemy",
            2,
            "A friendly unit that attacked deals its attack to another enemy in range.",
        ),
        SpellId::Sunder => (
            "Sunder",
            "friendly_to_enemy",
            2,
            "A friendly unit that attacked deals its attack again to its target or another enemy.",
        ),
        SpellId::IntoTheVoid => (
            "Into the Void",
            "friendly_to_enemy",
            2,
            "Unsummon (*) an enemy attacked by a friendly unit this turn.",
        ),
        SpellId::UnholyMight => (
            "Unholy Might",
            "enemy_unit",
            1,
            "Deal additional damage to an enemy minion attacked this turn.",
        ),
        SpellId::Stumble => (
            "Stumble",
            "enemy_to_empty",
            2,
            "Move a damaged enemy minion 1 hex to an adjacent empty hex.",
        ),
        SpellId::DoubleStumble => (
            "Double Stumble",
            "enemy_to_empty",
            2,
            "Move a damaged enemy minion up to 2 hexes to an empty hex.",
        ),
        SpellId::ForceBack => (
            "Force Back",
            "enemy_to_empty",
            2,
            "Cantrip. Push a damaged enemy minion 1 hex; it cannot be attacked again this turn.",
        ),
        SpellId::WildCard => (
            "Wild Card",
            "enemy_and_mode_or_empty",
            2,
            "Choose for a damaged enemy minion: deal +1 damage, unsummon (*), or stumble 1 hex.",
        ),
        SpellId::Trap => (
            "Trap",
            "enemy_or_enemy_to_empty",
            2,
            "Stumble a damaged enemy minion 1 hex and shackle it (or shackle in place if boxed in).",
        ),
        SpellId::ImpendingDoom => (
            "Impending Doom",
            "enemy_unit",
            1,
            "Duration banner. Target enemy minion dies at end of its owner's next turn.",
        ),
        SpellId::Normalize => (
            "Normalize",
            "terrain_hex",
            1,
            "Cantrip. Remove a persistent terrain hex from the board.",
        ),
        SpellId::Firestorm => (
            "Firestorm",
            "anchor_to_empty",
            2,
            "Place Firestorm terrain (requires defense >= 4) adjacent to a ready friendly unit.",
        ),
        SpellId::Earthquake => (
            "Earthquake",
            "anchor_to_empty",
            2,
            "Place Earthquake terrain (requires speed >= 2) adjacent to a ready friendly unit.",
        ),
        SpellId::Flood => (
            "Flood",
            "anchor_to_empty",
            2,
            "Place Flood terrain (requires flying) adjacent to a ready friendly unit.",
        ),
        SpellId::Whirlwind => (
            "Whirlwind",
            "anchor_to_empty",
            2,
            "Place Whirlwind terrain (requires persistent) adjacent to a ready friendly unit.",
        ),
        SpellId::Terraform => (
            "Terraform",
            "anchor_to_empty_and_terrain",
            3,
            "Place any of the 4 terrains adjacent to a ready unit.",
        ),
        SpellId::Reposition => (
            "Reposition",
            "friendly_to_empty",
            2,
            "Move a friendly unit 1 hex to an adjacent empty hex.",
        ),
        SpellId::Portal => (
            "Portal",
            "friendly_pair",
            2,
            "Swap the positions of two friendly units.",
        ),
        SpellId::Retreat => (
            "Retreat",
            "friendly_to_empty",
            2,
            "Cantrip. Move a friendly unit 1 hex to an adjacent empty hex.",
        ),
        SpellId::Spawn => (
            "Spawn",
            "friendly_unit",
            1,
            "Grant a friendly unit Spawn until end of turn.",
        ),
        SpellId::LesserSpawn => (
            "Lesser Spawn",
            "friendly_unit",
            1,
            "Cantrip banner. Grant a ready friendly unit a single-use adjacent spawn.",
        ),
        SpellId::Farspawn => (
            "Farspawn",
            "friendly_unit",
            1,
            "Banner. Grant a ready friendly unit a single-use spawn up to distance 2.",
        ),
        SpellId::RaiseZombie => (
            "Raise Zombie",
            "anchor_to_empty",
            2,
            "Spawn a free Zombie adjacent to a ready friendly unit.",
        ),
        SpellId::Shield => (
            "Shield",
            "friendly_unit",
            1,
            "Duration. Double target friendly minion's defense and grant +1 Ward until next turn.",
        ),
        SpellId::Protection => (
            "Protection",
            "friendly_unit",
            1,
            "Cantrip duration. Grant target friendly minion +3 defense until next turn.",
        ),
        SpellId::Persistent => (
            "Persistent",
            "friendly_unit",
            1,
            "Duration. Grant target friendly minion Persistent until next turn.",
        ),
        SpellId::Weaken => (
            "Weaken",
            "enemy_unit",
            1,
            "Cantrip duration. Reduce target enemy minion's numeric attack by 1 until next turn.",
        ),
        SpellId::Nerf => (
            "Nerf",
            "enemy_unit",
            1,
            "Cantrip duration. Reduce target enemy minion's numeric attack by 2 (min 1).",
        ),
        SpellId::RayOfEnfeeblement => (
            "Ray of Enfeeblement",
            "enemy_unit",
            1,
            "Duration. Set target enemy minion's numeric attack to 1 until next turn.",
        ),
        SpellId::FreezeRay => (
            "Freeze Ray",
            "enemy_unit",
            1,
            "Duration. Reduce target enemy minion's attack (including *) to 0 until next turn.",
        ),
        SpellId::Lumbering => (
            "Lumbering",
            "enemy_unit",
            1,
            "Duration. Target enemy minion gains Lumbering until next turn.",
        ),
        SpellId::Shackle => (
            "Shackle",
            "enemy_unit",
            1,
            "Duration. Clamp target enemy minion's speed and range to 1 until next turn.",
        ),
        SpellId::WingClip => (
            "Wing Clip",
            "enemy_unit",
            1,
            "Cantrip duration. Target enemy minion loses Flying until next turn.",
        ),
        SpellId::Drain => (
            "Drain",
            "global",
            0,
            "Cantrip duration. Opponent starts their next turn with -1 mana.",
        ),
        SpellId::Taunt => (
            "Taunt",
            "friendly_unit",
            1,
            "Duration banner. Adjacent enemies must attack this unit if able.",
        ),
        SpellId::Sticky => (
            "Sticky",
            "friendly_unit",
            1,
            "Duration banner. Enemies adjacent to this unit cannot move away.",
        ),
        SpellId::Absorb => (
            "Absorb",
            "friendly_unit",
            1,
            "Duration banner. Negate the next attack or spell damage targeting this unit.",
        ),
        SpellId::Undying => (
            "Undying",
            "friendly_unit",
            1,
            "Duration banner. If this unit dies before next turn, revive it in place.",
        ),
        SpellId::SoulCatcher => (
            "Soul Catcher",
            "friendly_unit",
            1,
            "Cantrip duration banner. Gain a card/rebate bonus when this unit dies.",
        ),
        SpellId::Blockade => (
            "Blockade",
            "empty_hex",
            1,
            "Duration. Block an empty plain hex adjacent to a ready friendly unit until next turn.",
        ),
        SpellId::ManaWell => (
            "Mana Well",
            "global",
            0,
            "Grant infinite mana for the rest of this turn (clears mana debt).",
        ),
        SpellId::Repeat => (
            "Repeat",
            "global",
            0,
            "Your next non-duration spell cast this turn returns to your hand.",
        ),
    }
}

fn attack_str(a: Attack) -> String {
    match a {
        Attack::Damage(d) => d.to_string(),
        Attack::Unsummon(k) => "*".repeat(usize::from(k.max(1))),
    }
}

fn terrain_spawn_names(mask: u8) -> Vec<&'static str> {
    TerrainKind::ALL
        .iter()
        .filter(|&&k| (mask & k.flag2_bit()) != 0)
        .map(|k| k.name())
        .collect()
}

fn necro_adv_slot(name: &str) -> Option<usize> {
    ADV_NECRO_FULL_NAMES.iter().position(|&n| n == name)
}

fn necro_min_wave(name: &str) -> u8 {
    match name {
        "mana" => 1,
        "terrain" => 3,
        _ => 0,
    }
}

fn necro_json(spec: NecroSpec) -> Value {
    let st = spec.to_unit_stats();
    let name = spec.name();
    json!({
        "name": name,
        "adv_slot": necro_adv_slot(name),
        "min_wave": necro_min_wave(name),
        "base_income": spec.base_income,
        "extra_zombies": spec.extra_zombies,
        "defense": st.defense,
        "attack": attack_str(st.attack),
        "speed": st.speed,
        "range": st.range,
        "ward": st.ward,
        "inf_mana": spec.def.is_inf_mana(),
        "terrain_spawn": terrain_spawn_names(spec.def.terrain_spawn_mask()),
        "flurry": st.flurry,
        "blink": st.blink,
        "flying": st.flying,
        "lumbering": st.lumbering,
        "persistent": st.persistent,
        "spawn": st.spawn,
    })
}

fn unit_stats_json(st: &UnitStats, terrain_mask: u8) -> Value {
    json!({
        "attack": attack_str(st.attack),
        "defense": st.defense,
        "speed": st.speed,
        "range": st.range,
        "ward": st.ward,
        "flying": st.flying,
        "lumbering": st.lumbering,
        "persistent": st.persistent,
        "spawn": st.spawn,
        "flurry": st.flurry,
        "blink": st.blink,
        "terrain_spawn": terrain_spawn_names(terrain_mask),
    })
}

fn unit_dur_json(d: &UnitDur) -> Value {
    json!({
        "def_shift": d.def_shift_val(),
        "def_add": d.def_add,
        "ward_bonus": d.ward_bonus,
        "atk_mod": ((d.flags & DUR_ATK_MOD) != 0).then_some(d.atk_val),
        "frozen_sym": (d.flags & DUR_FROZEN_SYM) != 0,
        "persistent": (d.flags & DUR_PERSISTENT) != 0,
        "lumbering": (d.flags & DUR_LUMBERING) != 0,
        "shackle": (d.flags & DUR_SHACKLE) != 0,
        "wing_clip": (d.flags & DUR_WING_CLIP) != 0,
        "taunt": d.has_taunt(),
        "sticky": d.has_sticky(),
        "undying": d.has_undying(),
        "absorb": d.absorb_count(),
        "soul_catcher": d.soul_catcher_count(),
        "impending_doom": d.doom_count(),
        "banner_count": d.banner_count(),
    })
}

fn hand_entries(counts: &[u8; NUM_SPELLS]) -> Vec<Value> {
    let mut out = Vec::new();
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            if let Some(sp) = SpellId::from_u8(i as u8) {
                out.push(json!({
                    "id": i,
                    "name": sp.name(),
                    "count": c,
                }));
            }
        }
    }
    out
}

fn spell_state_json(state: &MinionsState, reveal: bool) -> Option<Value> {
    if !state.spells_enabled {
        return None;
    }
    let sp = state.spells.as_deref()?;
    let c = &sp.cold;
    let me = state.side as usize;
    let opp = 1 - me;
    let wave = wave_for_spell_mask(c.active_mask);
    let mana_debt = if sp.mana < 0 {
        sp.mana.unsigned_abs()
    } else {
        0
    };
    let inf_mana = sp.inf_mana || state.necros[me].def.is_inf_mana();
    let final_phase = state.phase == PHASE_SPAWN || state.spawn_locked;
    let offer_must_pick = final_phase && c.offered.is_some_and(|p| p.has_distinct());
    let spell_offer = c.offered.map(|pool| {
        let arr: Vec<Value> = pool
            .as_slice()
            .iter()
            .map(|&sp| json!({ "id": sp as u8, "name": sp.name() }))
            .collect();
        Value::Array(arr)
    });

    let mut terrains = Vec::new();
    for (i, &cell) in sp.terrains.iter().enumerate() {
        if cell != NO_CELL && (cell as usize) < NUM_CELLS {
            let kind = TerrainKind::ALL[i];
            terrains.push(json!({
                "kind": kind.name(),
                "kind_id": i,
                "cell": cell,
                "cell_name": cell_name(cell),
                "xy": [cell_x(cell), cell_y(cell)],
                "owner": Value::Null,
            }));
        }
    }

    let mut blockades = Vec::new();
    for owner in 0..2u8 {
        for cell in cells(sp.blockades[owner as usize]) {
            blockades.push(json!({
                "cell": cell,
                "cell_name": cell_name(cell),
                "xy": [cell_x(cell), cell_y(cell)],
                "owner": owner,
            }));
        }
    }

    let mut durations = Vec::new();
    for (i, dur) in sp.unit_durs.iter().enumerate() {
        if !dur.is_empty() {
            let cell = i as u8;
            let mut dj = unit_dur_json(dur);
            if let Some(obj) = dj.as_object_mut() {
                obj.insert("cell".to_string(), json!(cell));
                obj.insert("cell_name".to_string(), json!(cell_name(cell)));
                obj.insert("xy".to_string(), json!([cell_x(cell), cell_y(cell)]));
            }
            durations.push(dj);
        }
    }

    Some(json!({
        "spells_wave": wave,
        "active_mask": format!("0x{:x}", c.active_mask),
        "active_mask_u64": c.active_mask,
        "offer_mode": c.offer_mode,
        "mana": sp.mana,
        "mana_debt": mana_debt,
        "inf_mana": inf_mana,
        "mana_well_used": sp.inf_mana,
        "mana_drains": sp.mana_drains,
        "repeat_spell": sp.repeat_spell,
        "terrain_necro_just_picked": sp.terrain_necro_just_picked,
        "spell_hand": hand_entries(&c.hands[me]),
        "spell_hand_counts": c.hands[me].to_vec(),
        "opp_hand_count": c.hand_size(opp as u8),
        "reveal": reveal,
        "opp_spell_hand": reveal.then(|| hand_entries(&c.hands[opp])),
        "hands": reveal.then(|| vec![c.hands[0].to_vec(), c.hands[1].to_vec()]),
        "deck_total": multiset_total(c.deck_counts_for(state.side)),
        "spell_deck_counts": reveal.then(|| c.deck_counts_for(state.side).to_vec()),
        "spell_discard_counts": c.pub_spent_for(state.side).to_vec(),
        "discard_total": multiset_total(c.pub_spent_for(state.side)),
        "my_passed_counts": c.passed[me].to_vec(),
        "pub_passed_cnt": c.pub_passed_cnt,
        "spell_offer": spell_offer,
        "offer_pending": c.offered.is_some(),
        "offer_must_pick": offer_must_pick,
        "terrains": terrains,
        "blockades": blockades,
        "durations": durations,
    }))
}

fn phase_name(phase: u8) -> &'static str {
    match phase {
        PHASE_ATTACK => "attack",
        PHASE_SPAWN => "spawn",
        _ => "unknown",
    }
}

pub(crate) fn state_json(state: &MinionsState, reveal: bool) -> Value {
    let terminal = Minions::outcome(state).is_terminal();
    let gy_cells: Vec<u8> = cells(state.graveyards).collect();
    let gy_names: Vec<String> = gy_cells.iter().map(|&c| cell_name(c)).collect();
    let water_cells: Vec<u8> = cells(state.water).collect();
    let water_names: Vec<String> = water_cells.iter().map(|&c| cell_name(c)).collect();

    let mut roster = Vec::new();
    for unit in BUYABLE {
        if !state.roster.is_occupied(unit) {
            continue;
        }
        let st = state.buyable_stats(unit);
        let def = state.unit_def_for(0, unit);
        let rslot = unit.reinforcement_slot().expect("buyable slot");
        let avail0 = (state.avail[0] & (1u32 << unit.0)) != 0;
        let avail1 = (state.avail[1] & (1u32 << unit.0)) != 0;
        roster.push(json!({
            "unit_id": unit.0,
            "slot": unit.roster_slot(),
            "name": st.name,
            "ch": st.ch.to_ascii_uppercase().to_string(),
            "cost": st.cost,
            "rebate": st.rebate,
            "attack": attack_str(st.attack),
            "defense": st.defense,
            "speed": st.speed,
            "range": st.range,
            "lumbering": st.lumbering,
            "flying": st.flying,
            "persistent": st.persistent,
            "spawn": st.spawn,
            "flurry": st.flurry,
            "blink": st.blink,
            "ward": st.ward,
            "terrain_spawn": terrain_spawn_names(def.terrain_spawn_mask()),
            "avail": [avail0, avail1],
            "reinforcements": [state.reinforcements[0][rslot], state.reinforcements[1][rslot]],
        }));
    }

    let sp_opt = if state.spells_enabled {
        state.spells.as_deref()
    } else {
        None
    };

    let mut pieces = Vec::new();
    for cell_idx in 0..NUM_CELLS {
        let cell = cell_idx as u8;
        let Some((sd, u)) = state.piece_at(cell) else {
            continue;
        };
        let ps = state.pstate[cell_idx];
        let base_st = state.stats_for(sd, u);
        let eff_st = state.effective_stats_at(cell);
        let def = state.unit_def_for(sd, u);
        let tmask = def.terrain_spawn_mask();
        let dur = sp_opt
            .map(|sp| sp.unit_durs[cell_idx])
            .filter(|d| !d.is_empty());
        let crit = sp_opt.map_or(0, |sp| sp.crit_stacks[cell_idx]);
        let lat = sp_opt
            .map(|sp| sp.last_attack_target[cell_idx])
            .filter(|&c| c != NO_CELL && (c as usize) < NUM_CELLS)
            .map(cell_name);
        let turn_spawn_grant = sp_opt.is_some_and(|sp| (sp.turn_spawn_grant & bit(cell)) != 0);
        let grants: Vec<Value> = sp_opt
            .map(|sp| {
                sp.spawn_grants_slice()
                    .iter()
                    .filter(|g| g.cell == cell)
                    .map(|g| json!({ "reach": g.reach, "order": g.order }))
                    .collect()
            })
            .unwrap_or_default();

        pieces.push(json!({
            "cell": cell,
            "cell_name": cell_name(cell),
            "xy": [cell_x(cell), cell_y(cell)],
            "side": sd,
            "unit_id": u.0,
            "name": base_st.name,
            "ch": base_st.ch.to_ascii_uppercase().to_string(),
            "moved": (ps & MOVED) != 0,
            "attacked": (ps & ATTACKED) != 0,
            "exhausted": (ps & EXHAUSTED) != 0,
            "damage": if sd == state.side { 0 } else { state.damage_on(cell) },
            "base_stats": unit_stats_json(&base_st, tmask),
            "effective_stats": unit_stats_json(&eff_st, tmask),
            "crit_stacks": crit,
            "force_backed": state.is_force_backed(cell),
            "last_attack_target": lat,
            "turn_spawn_grant": turn_spawn_grant,
            "spawn_grants": grants,
            "duration": dur.as_ref().map(unit_dur_json),
        }));
    }

    json!({
        "board_n": N,
        "side": state.side,
        "phase": state.phase,
        "phase_name": phase_name(state.phase),
        "turn": state.turn,
        "ply": state.ply,
        "winner": state.winner,
        "terminal": terminal,
        "money": state.money,
        "scores": state.scores,
        "points_to_win": state.points_to_win,
        "turn_cap": state.turn_cap,
        "spawn_locked": state.spawn_locked,
        "post_reset_same_turn": state.post_reset_same_turn,
        "adv_necro_sel": state.adv_necro_sel,
        "necros_used": state.necros_used,
        "necro_pick_pending": state.necro_pick_pending,
        "necros": [necro_json(state.necros[0]), necro_json(state.necros[1])],
        "graveyards": gy_names,
        "graveyard_cells": gy_cells,
        "water": water_names,
        "water_cells": water_cells,
        "roster": roster,
        "pieces": pieces,
        "spells_enabled": state.spells_enabled,
        "spells_wave": state_spells_wave(state),
        "spells": spell_state_json(state, reveal),
    })
}

pub(crate) fn spell_catalog_json() -> Value {
    let spells: Vec<Value> = SPELL_META
        .iter()
        .map(|m| {
            let (display_name, target_mode, move_arity, description) = spell_ui_spec(m.id);
            json!({
                "id": m.id as u8,
                "name": m.name,
                "display_name": display_name,
                "cost": m.cost,
                "cantrip": m.cantrip,
                "duration": m.duration,
                "banner": m.banner,
                "deck_count": m.copies,
                "category": spell_cat_name(m.cat),
                "wave": spell_wave_first(m.id),
                "target_kind": spell_target_kind_name(m.target_kind),
                "target_mode": target_mode,
                "move_arity": move_arity,
                "description": description,
            })
        })
        .collect();

    let necros: Vec<Value> = NECRO_CATALOG_WAVE3
        .iter()
        .map(|entry| necro_json(entry.spec))
        .collect();

    let terrains: Vec<Value> = TerrainKind::ALL
        .iter()
        .map(|&kind| {
            let rule = match kind {
                TerrainKind::Firestorm => "defense >= 4",
                TerrainKind::Earthquake => "speed >= 2",
                TerrainKind::Flood => "flying",
                TerrainKind::Whirlwind => "persistent",
            };
            json!({
                "id": kind as u8,
                "name": kind.name(),
                "spell_id": SpellId::from_terrain_kind(kind) as u8,
                "rule": rule,
            })
        })
        .collect();

    let mut wave_masks = JsonMap::new();
    for w in 0..=MAX_SPELLS_WAVE {
        wave_masks.insert(w.to_string(), json!(format!("0x{:x}", spell_mask_for_wave(w))));
    }

    json!({
        "board_n": N,
        "num_spells": NUM_SPELLS,
        "max_wave": MAX_SPELLS_WAVE,
        "wave_masks": Value::Object(wave_masks),
        "spells": spells,
        "necros": necros,
        "terrains": terrains,
        "lattice_stages": [
            "fates",
            "combat_spells",
            "moves",
            "spawns",
            "post_combat_board",
            "end_durations",
            "card_settlement",
            "pick_necro",
            "complete",
        ],
        "card_settlement_phases": [
            "s0_alt_card",
            "s1_well",
            "s2_debt",
            "s3_offer",
            "done",
        ],
    })
}

fn parse_bool_param(q: &HashMap<String, String>, key: &str, default: bool) -> bool {
    q.get(key)
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(default)
}

fn parse_necro_spec(name: &str, wave: u8) -> Result<NecroSpec> {
    let lower = name.trim().to_ascii_lowercase();
    let entry = NECRO_CATALOG_WAVE3
        .iter()
        .find(|e| e.name == lower)
        .ok_or_else(|| anyhow!("unknown necromancer {name:?}"))?;
    let min_w = necro_min_wave(entry.name);
    ensure!(
        wave >= min_w,
        "necromancer {:?} requires spells_wave >= {min_w} (got {wave})",
        entry.name
    );
    Ok(entry.spec)
}

fn parse_roster_kind(s: &str) -> Result<RosterKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "classic" => Ok(RosterKind::Classic),
        "asym4" => Ok(RosterKind::Asym4),
        "catalog" | "ordinary" => Ok(RosterKind::Catalog),
        "random" => Ok(RosterKind::Random),
        "techline" | "techline_var" => Ok(RosterKind::TechlineVar),
        _ => bail!("unknown roster kind {s:?}"),
    }
}

fn resolve_map_param(
    q: &HashMap<String, String>,
    rng: &mut ChaCha8Rng,
    default_random: bool,
    default_water: bool,
) -> Result<(Bb, Bb)> {
    let water_opt = q
        .get("water_maps")
        .or_else(|| q.get("water"))
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let with_water = water_opt.unwrap_or(default_water);
    if let Some(m) = q.get("map").map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let lower = m.to_ascii_lowercase();
        if lower == "random" {
            return Ok(generate_random_map(rng, with_water));
        }
        if lower == "random_water" {
            return Ok(generate_random_map(rng, true));
        }
        if lower == "random_no_water" {
            return Ok(generate_random_map(rng, false));
        }
        if lower == "default" {
            return Ok((DEFAULT_GRAVEYARD_BB, 0));
        }
        if let Some(std_map) = STANDARD_MAPS.iter().find(|sm| {
            sm.id.eq_ignore_ascii_case(&lower) || sm.name.eq_ignore_ascii_case(&lower)
        }) {
            return Ok((std_map.graveyards, std_map.water));
        }
        bail!("unknown map {m:?}");
    }
    let random_maps = parse_bool_param(q, "random_maps", default_random);
    if random_maps {
        Ok(generate_random_map(rng, with_water))
    } else {
        Ok((DEFAULT_GRAVEYARD_BB, 0))
    }
}

fn generaling_move_key(mv: GeneralingMove) -> String {
    match mv {
        GeneralingMove::March => "march".to_string(),
        GeneralingMove::Tech(idx) => format!("tech:{idx}"),
        GeneralingMove::BuyExtraCredit => "buy_extra_credit".to_string(),
        GeneralingMove::ActivateMetamagic => "activate_metamagic".to_string(),
        GeneralingMove::ActivateThaumaturgy => "activate_thaumaturgy".to_string(),
        GeneralingMove::EndGeneraling => "end_generaling".to_string(),
    }
}

fn parse_generaling_move_key(raw: &str) -> Result<GeneralingMove> {
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "march" => Ok(GeneralingMove::March),
        "buy_extra_credit" => Ok(GeneralingMove::BuyExtraCredit),
        "activate_metamagic" => Ok(GeneralingMove::ActivateMetamagic),
        "activate_thaumaturgy" => Ok(GeneralingMove::ActivateThaumaturgy),
        "end_generaling" => Ok(GeneralingMove::EndGeneraling),
        _ => {
            if let Some(rest) = s.strip_prefix("tech:") {
                let idx = rest
                    .trim()
                    .parse::<u8>()
                    .map_err(|e| anyhow!("invalid tech index {rest:?}: {e}"))?;
                Ok(GeneralingMove::Tech(idx))
            } else {
                bail!("unknown generaling move {raw:?}")
            }
        }
    }
}

fn match_phase_str(phase: TurnPhase) -> &'static str {
    match phase {
        TurnPhase::Generaling => "generaling",
        TurnPhase::SpellRevealChance => "spell_reveal",
        TurnPhase::BoardPlay => "board_play",
        TurnPhase::BetweenColorChance => "between_color",
    }
}

/// Exact maximum additional `+$1 * num_boards` tech-completion refunds the active
/// side can still earn this turn using ONLY existing `credits_left` (zero extra cash spent).
fn max_free_gen_refund(ms: &MatchState) -> u16 {
    if ms.winner != 0 || ms.phase != TurnPhase::Generaling {
        return 0;
    }
    let Some(tl) = ms.techline else {
        return 0;
    };
    let Some(cfg) = ms.techline_cfg else {
        return 0;
    };
    let c = tl.credits_left;
    if c == 0 {
        return 0;
    }
    let side = ms.side;
    let opp = (1 - side) as usize;
    let has_copycat = tl.has_special(side, SpecialTech::Copycat);
    let k_now = tl.completable_target_count(side);
    let d1 = c.min(k_now);
    let mut k_beyond: u8 = 0;
    let frontier = (tl.march_frontier[side as usize] as usize).min(tl.len as usize);
    for i in frontier..(tl.len as usize) {
        let can_complete = match tl.order[i] {
            TechSlot::Unit(u) => {
                let ubit = 1u32 << u;
                (tl.teched[side as usize] & ubit) == 0
                    && (has_copycat || (tl.teched[opp] & ubit) == 0)
            }
            TechSlot::Special(sp) => !tl.has_special(side, sp),
        };
        if can_complete {
            k_beyond = k_beyond.saturating_add(1);
        }
    }
    let d2 = ((c - d1) / 2).min(k_beyond);
    let refund_slots = d1.saturating_add(d2).saturating_sub(tl.must_complete_count);
    u16::from(refund_slots).saturating_mul(cfg.completion_refund(ms.num_boards))
}

struct InterleavedBoardView {
    board: MinionsState,
    buy_spend: u16,
    doom_collected: u16,
    cash_now: i32,
    debt_now: u16,
    remaining_doom_rebate: u16,
    gen_refund_avail: u16,
    payable_capacity: u16,
    spendable_budget: u16,
    picked_offer: bool,
    last_label: String,
    turn_ended: bool,
}

fn replay_interleaved_board(
    ms: &MatchState,
    board_mvs: &[MinionsMove],
) -> Result<InterleavedBoardView> {
    let me = ms.side as usize;
    let gen_refund_avail = max_free_gen_refund(ms);
    let ui_ceiling = ms.m_eff_rem.saturating_add(gen_refund_avail);
    let mut cur = ms.prepare_board_for_play(0, ui_ceiling)?;
    let mut buy_spend: u16 = 0;
    let mut doom_collected: u16 = 0;
    let mut picked_offer = false;
    let mut last_label = String::new();
    let mut turn_ended = false;

    for (i, mv) in board_mvs.iter().enumerate() {
        ensure!(
            !turn_ended && cur.winner == 0 && !cur.post_reset_same_turn,
            "trailing board move at index {i} after turn end"
        );
        ensure!(Minions::is_legal(&cur, mv), "illegal board move at index {i}");
        let lbl = format_single_action_label(&cur, mv);
        last_label = if lbl.is_empty() {
            "end_phase".to_string()
        } else {
            lbl
        };
        if matches!(mv, MinionsMove::PickSpell { .. }) {
            picked_offer = true;
        }
        let ends_now = matches!(mv, MinionsMove::Resign)
            || (matches!(mv, MinionsMove::EndPhase)
                && (cur.phase == PHASE_SPAWN || cur.spawn_locked));
        let money_before = cur.money[me];
        cur = Minions::apply(&cur, mv);
        let money_after = cur.money[me];
        if !ends_now && cur.winner == 0 && !cur.post_reset_same_turn {
            if money_after < money_before {
                buy_spend = buy_spend.saturating_add(money_before - money_after);
            } else if money_after > money_before {
                doom_collected = doom_collected.saturating_add(money_after - money_before);
            }
        }
        if ends_now || cur.winner != 0 || cur.post_reset_same_turn {
            turn_ended = true;
        }
    }

    let cash_after_gen = i32::from(ms.m_eff_rem) - i32::from(ms.r_doom_board[0]);
    let cash_now = cash_after_gen - i32::from(buy_spend) + i32::from(doom_collected);
    let debt_now = (-cash_now).max(0) as u16;
    let remaining_doom_rebate = if turn_ended || cur.winner != 0 {
        0
    } else {
        cur.max_collectable_doom_rebate(ms.side)
    };
    let payable_capacity = remaining_doom_rebate.saturating_add(gen_refund_avail);
    if !turn_ended && cur.winner == 0 {
        ensure!(
            i32::from(debt_now) <= i32::from(payable_capacity),
            "unpayable turn debt: need ${debt_now}, but max payable capacity is ${payable_capacity} (doom rebate ${remaining_doom_rebate} + tech refund ${gen_refund_avail})"
        );
    }
    let spendable_budget = (cash_now + i32::from(payable_capacity)).max(0) as u16;
    if !turn_ended && cur.winner == 0 {
        cur.money[me] = cash_now.max(0) as u16;
    }

    Ok(InterleavedBoardView {
        board: cur,
        buy_spend,
        doom_collected,
        cash_now,
        debt_now,
        remaining_doom_rebate,
        gen_refund_avail,
        payable_capacity,
        spendable_budget,
        picked_offer,
        last_label,
        turn_ended,
    })
}

fn can_apply_gen_move_with_view(
    ms: &MatchState,
    gmv: GeneralingMove,
    view_opt: Option<&InterleavedBoardView>,
) -> bool {
    if let Some(v) = view_opt {
        if v.picked_offer
            && matches!(
                gmv,
                GeneralingMove::BuyExtraCredit | GeneralingMove::ActivateMetamagic
            )
        {
            return false;
        }
    }
    let mut probe = ms.clone();
    if probe.apply_generaling_move_detailed(gmv).is_err() {
        return false;
    }
    let Some(v) = view_opt else {
        return true;
    };
    if probe.phase == TurnPhase::SpellRevealChance {
        probe.phase = TurnPhase::Generaling;
    }
    let cash_after_gen_next = i32::from(probe.m_eff_rem) - i32::from(probe.r_doom_board[0]);
    let cash_now_next =
        cash_after_gen_next - i32::from(v.buy_spend) + i32::from(v.doom_collected);
    let gen_refund_next = max_free_gen_refund(&probe);
    let payable_next = i32::from(v.remaining_doom_rebate) + i32::from(gen_refund_next);
    cash_now_next + payable_next >= 0
}

fn board_view_for_match(ms: &MatchState) -> Result<MinionsState> {
    let necro_pending_me = ms.boards[0]
        .as_ref()
        .is_some_and(|b| b.necro_pick_pending[ms.side as usize]);
    if ms.winner == 0
        && !necro_pending_me
        && matches!(ms.phase, TurnPhase::Generaling | TurnPhase::BoardPlay)
    {
        let alloc = ms.m_eff_rem.saturating_sub(ms.r_doom_board[0]);
        ms.prepare_board_for_play(0, alloc)
    } else {
        let mut b0 = ms.boards[0]
            .clone()
            .ok_or_else(|| anyhow!("missing board 0 in match state"))?;
        b0.money = ms.money;
        if ms.winner != 0 {
            b0.winner = ms.winner;
        } else if matches!(ms.phase, TurnPhase::Generaling | TurnPhase::SpellRevealChance) {
            b0.money[ms.side as usize] = ms.m_eff_rem.saturating_sub(ms.r_doom_board[0]);
        }
        Ok(b0)
    }
}

fn legal_moves_for_interleaved(view: &InterleavedBoardView) -> Vec<Value> {
    if Minions::outcome(&view.board).is_terminal() {
        return Vec::new();
    }
    let me = view.board.side as usize;
    let mut probe_board = view.board.clone();
    probe_board.money[me] = view.spendable_budget;
    let mut raw_moves = Minions::legal_moves(&probe_board);
    if Minions::is_legal(&probe_board, &MinionsMove::Resign)
        && !raw_moves.contains(&MinionsMove::Resign)
    {
        raw_moves.push(MinionsMove::Resign);
    }
    for at in cells(probe_board.side_bb(probe_board.side)) {
        let exile = MinionsMove::Exile { at };
        if probe_board.can_exile_piece(at)
            && Minions::is_legal(&probe_board, &exile)
            && !raw_moves.contains(&exile)
        {
            raw_moves.push(exile);
        }
    }
    raw_moves
        .into_iter()
        .filter(|mv| {
            if view.debt_now == 0 && !matches!(mv, MinionsMove::Buy(_)) {
                return true;
            }
            let ends_now = matches!(mv, MinionsMove::Resign)
                || (matches!(mv, MinionsMove::EndPhase)
                    && (probe_board.phase == PHASE_SPAWN || probe_board.spawn_locked));
            if ends_now {
                return true;
            }
            let before_m = probe_board.money[me];
            let next_b = Minions::apply(&probe_board, mv);
            if next_b.winner != 0 || next_b.post_reset_same_turn {
                return true;
            }
            let after_m = next_b.money[me];
            let next_cash = if after_m < before_m {
                view.cash_now - i32::from(before_m - after_m)
            } else {
                view.cash_now + i32::from(after_m - before_m)
            };
            let next_doom = next_b.max_collectable_doom_rebate(probe_board.side);
            let next_payable = i32::from(next_doom) + i32::from(view.gen_refund_avail);
            next_cash + next_payable >= 0
        })
        .map(|mv| move_json(&probe_board, &mv))
        .collect()
}

pub(crate) fn match_state_json(ms: &MatchState, reveal: bool) -> Value {
    match_state_json_with_view(ms, None, reveal)
}

fn match_state_json_with_view(
    ms: &MatchState,
    view_opt: Option<&InterleavedBoardView>,
    _reveal: bool,
) -> Value {
    let nb = usize::from(ms.num_boards).min(B_MAX);
    let r_doom_board: Vec<u16> = ms.r_doom_board[..nb].to_vec();
    let alloc_budget = ms.m_eff_rem.saturating_sub(ms.r_doom_board[0]);
    let b0_opt = ms.boards[0].as_ref();
    let necro_pick_pending = b0_opt.map_or([false, false], |b| b.necro_pick_pending);
    let necro_pending_me = ms.winner == 0 && necro_pick_pending[ms.side as usize];

    let (
        cash_now,
        debt_now,
        remaining_doom_rebate,
        gen_refund_avail,
        payable_capacity,
        spendable_budget,
    ) = if let Some(v) = view_opt {
        (
            v.cash_now,
            v.debt_now,
            v.remaining_doom_rebate,
            v.gen_refund_avail,
            v.payable_capacity,
            v.spendable_budget,
        )
    } else {
        let cash = i32::from(ms.m_eff_rem) - i32::from(ms.r_doom_board[0]);
        let debt = (-cash).max(0) as u16;
        let rem_doom = if ms.winner == 0 {
            ms.r_doom_board[0]
        } else {
            0
        };
        let gen_ref = max_free_gen_refund(ms);
        let cap = rem_doom.saturating_add(gen_ref);
        let spend = (cash + i32::from(cap)).max(0) as u16;
        (cash, debt, rem_doom, gen_ref, cap, spend)
    };

    let pick_necro_moves: Vec<Value> = if necro_pending_me {
        if let Some(b0) = b0_opt {
            (0..(N_ADV_NECROS_FULL as u8))
                .filter(|&slot| Minions::is_legal(b0, &MinionsMove::PickNecro(slot)))
                .map(|slot| {
                    let name = ADV_NECRO_FULL_NAMES
                        .get(slot as usize)
                        .copied()
                        .unwrap_or("?");
                    json!({
                        "key": format!("pick_necro:{slot}"),
                        "slot": slot,
                        "name": name,
                        "label": format!("Pick Necro: {name}"),
                    })
                })
                .collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let cfg = ms.techline_cfg.unwrap_or(TechlineConfig::LOCKED);
    let techline_val = if let Some(tl) = ms.techline {
        let len = tl.len as usize;
        let paired = (len / 2) * 2;
        let mut slots = Vec::with_capacity(len);
        for i in 0..len {
            let pile = if i < paired && i % 2 == 0 {
                "top"
            } else {
                "bottom"
            };
            let slot = tl.order[i];
            let can_tech = ms.winner == 0
                && ms.phase == TurnPhase::Generaling
                && !necro_pending_me
                && tl.credits_left > 0
                && tl.is_tech_target(ms.side, i)
                && can_apply_gen_move_with_view(ms, GeneralingMove::Tech(i as u8), view_opt);
            let is_march_next = [
                tl.march_frontier[0] as usize == i,
                tl.march_frontier[1] as usize == i,
            ];
            let credits = [tl.credits[0][i], tl.credits[1][i]];
            match slot {
                TechSlot::Unit(u) => {
                    let ubit = slot.unit_bit();
                    let avail = [
                        (tl.avail_this_turn[0] & ubit) != 0,
                        (tl.avail_this_turn[1] & ubit) != 0,
                    ];
                    let teched = [(tl.teched[0] & ubit) != 0, (tl.teched[1] & ubit) != 0];
                    let pending_unlock = [teched[0] && !avail[0], teched[1] && !avail[1]];
                    let (name, ch, cost) = if let Some(b0) = b0_opt {
                        let st = b0.buyable_stats(Unit(u));
                        (
                            st.name.to_string(),
                            st.ch.to_ascii_uppercase().to_string(),
                            st.cost,
                        )
                    } else {
                        (format!("unit_{u}"), "?".to_string(), 0)
                    };
                    slots.push(json!({
                        "idx": i,
                        "pile": pile,
                        "kind": "unit",
                        "unit_id": u,
                        "special": Value::Null,
                        "name": name,
                        "ch": ch,
                        "cost": cost,
                        "credits": credits,
                        "avail": avail,
                        "teched": teched,
                        "pending_unlock": pending_unlock,
                        "can_tech": can_tech,
                        "is_march_next": is_march_next,
                    }));
                }
                TechSlot::Special(sp) => {
                    let owned = [tl.has_special(0, sp), tl.has_special(1, sp)];
                    let ch = match sp {
                        SpecialTech::Copycat => "C",
                        SpecialTech::Metamagic => "M",
                        SpecialTech::Thaumaturgy => "T",
                    };
                    slots.push(json!({
                        "idx": i,
                        "pile": pile,
                        "kind": "special",
                        "unit_id": Value::Null,
                        "special": sp.id(),
                        "name": sp.id(),
                        "ch": ch,
                        "cost": 0,
                        "credits": credits,
                        "avail": owned,
                        "teched": owned,
                        "pending_unlock": [false, false],
                        "can_tech": can_tech,
                        "is_march_next": is_march_next,
                    }));
                }
            }
        }

        let legal_moves: Vec<Value> = if necro_pending_me {
            Vec::new()
        } else {
            ms.legal_generaling_moves()
                .into_iter()
                .filter(|&mv| can_apply_gen_move_with_view(ms, mv, view_opt))
                .map(|mv| {
                    let label = ms.format_generaling_move_label(mv);
                    match mv {
                        GeneralingMove::March => json!({
                            "key": "march",
                            "kind": "march",
                            "label": label,
                        }),
                        GeneralingMove::Tech(idx) => {
                            let refund = if tl.must_complete_count > 0 {
                                0
                            } else {
                                cfg.completion_refund(ms.num_boards)
                            };
                            json!({
                                "key": format!("tech:{idx}"),
                                "kind": "tech",
                                "idx": idx,
                                "label": label,
                                "refund": refund,
                            })
                        }
                        GeneralingMove::BuyExtraCredit => {
                            let (_, discounted) = tl.buy_extra_credit_eligibility(
                                cfg,
                                ms.side,
                                ms.num_boards,
                                ms.m_eff_rem,
                                ms.can_draw_extra_credit_spell(),
                            );
                            let cost = if discounted {
                                cfg.discounted_credit_cost(ms.num_boards)
                            } else {
                                cfg.extra_credit_cost(ms.num_boards)
                            };
                            let draws_spell =
                                cfg.extra_credit_draws_spell && ms.spell_pool.is_some();
                            json!({
                                "key": "buy_extra_credit",
                                "kind": "buy_extra_credit",
                                "cost": cost,
                                "discounted": discounted,
                                "draws_spell": draws_spell,
                                "label": label,
                            })
                        }
                        GeneralingMove::ActivateMetamagic => json!({
                            "key": "activate_metamagic",
                            "kind": "activate_metamagic",
                            "label": label,
                        }),
                        GeneralingMove::ActivateThaumaturgy => json!({
                            "key": "activate_thaumaturgy",
                            "kind": "activate_thaumaturgy",
                            "label": label,
                        }),
                        GeneralingMove::EndGeneraling => json!({
                            "key": "end_generaling",
                            "kind": "end_generaling",
                            "label": label,
                        }),
                    }
                })
                .collect()
        };

        json!({
            "len": tl.len,
            "march_frontier": tl.march_frontier,
            "avail_this_turn": tl.avail_this_turn,
            "teched": tl.teched,
            "special_owned": tl.special_owned,
            "special_used_this_turn": tl.special_used_this_turn,
            "thaumaturgy_active": tl.thaumaturgy_active,
            "free_credit_left": tl.free_credit_left,
            "extra_credits_bought": tl.extra_credits_bought,
            "completions_this_turn": tl.completions_this_turn,
            "credits_left": tl.credits_left,
            "must_complete_count": tl.must_complete_count,
            "extra_credit_cost": cfg.extra_credit_cost(ms.num_boards),
            "discounted_credit_cost": cfg.discounted_credit_cost(ms.num_boards),
            "completion_refund": cfg.completion_refund(ms.num_boards),
            "slots": slots,
            "legal_moves": legal_moves,
        })
    } else {
        Value::Null
    };

    let spell_pool_val = if let Some(ref pool) = ms.spell_pool {
        let offer_row: Vec<Value> = pool
            .offer_row
            .as_slice()
            .iter()
            .enumerate()
            .map(|(idx, &sid)| {
                let meta = sid.meta();
                let (display_name, _, _, _) = spell_ui_spec(sid);
                json!({
                    "idx": idx,
                    "id": sid as u8,
                    "name": meta.name,
                    "display_name": display_name,
                    "cost": meta.cost,
                })
            })
            .collect();
        json!({
            "active_mask": format!("0x{:x}", pool.active_mask),
            "deck_remaining": [pool.total_in_deck(0), pool.total_in_deck(1)],
            "pub_spent_count": [
                multiset_total(&pool.pub_spent[0]),
                multiset_total(&pool.pub_spent[1]),
            ],
            "pub_passed_count": pool.pub_passed_cnt,
            "offer_row": offer_row,
        })
    } else {
        json!({
            "active_mask": "0x0",
            "deck_remaining": [0, 0],
            "pub_spent_count": [0, 0],
            "pub_passed_count": [0, 0],
            "offer_row": [],
        })
    };

    let end_turn_blocker: Option<String> = if ms.winner != 0 {
        None
    } else if necro_pending_me {
        Some("Pick your Necromancer first".to_string())
    } else if ms.phase == TurnPhase::Generaling {
        let mut probe = ms.clone();
        if let Some(tl) = ms.techline {
            if tl.must_complete_count > 0 {
                Some(format!(
                    "Complete {} pre-credited tech before ending turn",
                    tl.must_complete_count
                ))
            } else if probe
                .apply_generaling_move_detailed(GeneralingMove::EndGeneraling)
                .is_err()
            {
                Some("Spend remaining tech credit (March or Tech) before ending turn".to_string())
            } else if i32::from(debt_now) > i32::from(remaining_doom_rebate) {
                Some(format!("Pay ${debt_now} turn debt before ending turn"))
            } else {
                None
            }
        } else {
            None
        }
    } else if i32::from(debt_now) > i32::from(remaining_doom_rebate) {
        Some(format!("Pay ${debt_now} turn debt before ending turn"))
    } else {
        None
    };

    json!({
        "num_boards": ms.num_boards,
        "side": ms.side,
        "turn": ms.turn,
        "turn_cap": ms.turn_cap,
        "phase": match_phase_str(ms.phase),
        "winner": ms.winner,
        "terminal": ms.winner != 0,
        "money": ms.money,
        "scores": ms.scores,
        "points_to_win": ms.points_to_win,
        "r_doom_board": r_doom_board,
        "r_doom_total": ms.r_doom_total,
        "m_eff_rem": ms.m_eff_rem,
        "alloc_budget": alloc_budget,
        "cash_now": cash_now,
        "debt_now": debt_now,
        "remaining_doom_rebate": remaining_doom_rebate,
        "gen_refund_avail": gen_refund_avail,
        "payable_capacity": payable_capacity,
        "spendable_budget": spendable_budget,
        "can_end_turn": end_turn_blocker.is_none(),
        "end_turn_blocker": end_turn_blocker,
        "thaumaturgy_penalty": ms.current_thaumaturgy_penalty_per_board(),
        "necro_pick_pending": necro_pick_pending,
        "pick_necro_moves": pick_necro_moves,
        "techline": techline_val,
        "spell_pool": spell_pool_val,
    })
}

fn stage1_steps_to_json(steps: &[Stage1StepSummary]) -> Vec<Value> {
    steps
        .iter()
        .map(|st| {
            let cands: Vec<Value> = st
                .candidates
                .iter()
                .map(|c| {
                    let key = generaling_move_key(c.mv);
                    json!({
                        "mv": key,
                        "key": key,
                        "label": c.label,
                        "n": c.n,
                        "q": c.q,
                        "prior": c.prior,
                        "chosen": c.chosen,
                    })
                })
                .collect();
            json!({
                "candidates": cands,
                "chosen": generaling_move_key(st.chosen),
                "chosen_label": st.chosen_label,
                "root_q": st.root_q,
                "root_v_g1": st.root_v_g1,
                "root_n": st.root_n,
                "revealed_cards": st.revealed_cards,
            })
        })
        .collect()
}

fn new_game_from_query(q: &HashMap<String, String>) -> Result<Value> {
    let quick = parse_bool_param(q, "quick", false);
    let generaling = parse_bool_param(q, "generaling", quick);
    let seed = match q.get("seed") {
        Some(v) if !v.trim().is_empty() => v.trim().parse::<u64>().map_err(|e| anyhow!("seed: {e}"))?,
        _ => ChaCha8Rng::from_entropy().gen::<u64>(),
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let points_to_win = match q.get("points_to_win") {
        Some(v) => {
            let p = v.parse::<u8>().map_err(|e| anyhow!("points_to_win: {e}"))?;
            ensure!((1..=5).contains(&p), "points_to_win must be in 1..=5");
            p
        }
        None => 1,
    };
    let reveal = parse_bool_param(q, "reveal", false);

    if generaling {
        let wave = match q.get("spells_wave") {
            Some(v) => {
                let w = v.parse::<u8>().map_err(|e| anyhow!("spells_wave: {e}"))?;
                ensure!(
                    try_spell_mask_for_wave(w).is_some(),
                    "spells_wave must be in 0..={MAX_SPELLS_WAVE}, got {w}"
                );
                w
            }
            None => MAX_SPELLS_WAVE,
        };
        let turn_cap = match q.get("turn_cap") {
            Some(v) => v.parse::<u16>().map_err(|e| anyhow!("turn_cap: {e}"))?,
            None => 120u16.saturating_mul(u16::from(points_to_win)),
        };
        let num_boards = match q.get("num_boards") {
            Some(v) => {
                let nb = v.parse::<u8>().map_err(|e| anyhow!("num_boards: {e}"))?;
                ensure!(
                    (1..=(B_MAX as u8)).contains(&nb),
                    "num_boards must be in 1..={B_MAX}, got {nb}"
                );
                nb
            }
            None => 1,
        };
        let adv_necro_sel = parse_bool_param(q, "adv_necro_sel", true);
        let (roster, techline) = TechlineState::new_ordinary_shuffled(wave, &mut rng);
        let spell_mask = if wave >= 1 {
            spell_mask_for_wave(wave)
        } else {
            0
        };
        let mut boards = Vec::with_capacity(usize::from(num_boards));
        for _ in 0..num_boards {
            let (gy, water) = resolve_map_param(q, &mut rng, true, true)?;
            let mut b = MinionsState::with_map(gy, water)
                .with_roster(roster, techline.avail_this_turn)
                .with_points_to_win(points_to_win)
                .with_adv_necro_sel(adv_necro_sel)
                .with_turn_cap(turn_cap);
            if wave >= 1 {
                b = b.with_spells_empty_hands(spell_mask, true, rng.gen());
            }
            boards.push(b);
        }
        let spell_pool = if wave >= 1 {
            Some(TeamSpellPool::new(spell_mask, [rng.gen(), rng.gen()]))
        } else {
            None
        };
        let mut ms = MatchState::new(
            boards,
            Some(TechlineConfig::LOCKED),
            Some(techline),
            [0, 3],
            points_to_win,
            turn_cap,
            0,
            spell_pool,
        )?;

        let explicit_bid = match q.get("bid") {
            Some(v) if !v.trim().is_empty() => {
                let b = v.trim().parse::<i16>().map_err(|e| anyhow!("bid: {e}"))?;
                ensure!(
                    (GEN_BID_MIN..=GEN_BID_MAX).contains(&b),
                    "bid ({b}) must be within [{GEN_BID_MIN}, {GEN_BID_MAX}]"
                );
                Some(b)
            }
            _ => None,
        };
        let want_even_bid = if explicit_bid.is_some() {
            false
        } else {
            parse_bool_param(q, "even_bid", quick || is_configured())
        };

        let bid_info = if let Some(b) = explicit_bid {
            apply_generaling_bid_handicap(&mut ms, b);
            Value::Null
        } else if want_even_bid && is_configured() {
            let t0 = Instant::now();
            let play = seat()?;
            let gcfg = generaling_ui_config();
            let ge = gen_eval_or_dummy(gcfg.ply3_ebm);
            let bid_min: i16 = GEN_BID_DEFAULT_MIN;
            let bid_max: i16 = GEN_BID_DEFAULT_MAX;
            let bids: Vec<i16> = (bid_min..=bid_max).collect();
            let vals = eval_generaling_bid_values(
                &ms,
                bid_min,
                bid_max,
                play.eval.as_ref(),
                ge.as_ref(),
                seed,
            )?;
            let (raw_bid, curve_even, clamped) =
                compute_bid_from_curve(&bids, &vals, DEFAULT_BID_TARGET)?;
            let (best_h, best_v) = pick_best_generaling_bid(&vals, bid_min, DEFAULT_BID_TARGET);
            let chosen_even = if clamped.is_some() {
                best_h
            } else {
                curve_even
            };
            let yellow_wp_at_even = vals
                .get((chosen_even - bid_min) as usize)
                .copied()
                .unwrap_or(best_v);
            apply_generaling_bid_handicap(&mut ms, chosen_even);
            let b0_bid = board_view_for_match(&ms)?;
            let curve: Vec<Value> = bids
                .iter()
                .zip(vals.iter())
                .map(|(&b, &wp)| json!({ "bid": b, "yellow_wp": wp }))
                .collect();
            json!({
                "board_n": N,
                "bid_min": bid_min,
                "bid_max": bid_max,
                "target": DEFAULT_BID_TARGET,
                "raw_bid": raw_bid,
                "even_bid": chosen_even,
                "clamped": clamped,
                "yellow_wp_at_even": yellow_wp_at_even,
                "approx_horizon": ms.turn_cap == 0 || ms.turn_cap > MAX_TURNS,
                "ms": t0.elapsed().as_millis() as u64,
                "curve": curve,
                "state": board_hex(&b0_bid),
                "money": ms.money,
                "auction": Value::Null,
            })
        } else {
            apply_generaling_bid_handicap(&mut ms, 3);
            Value::Null
        };

        let necro_pending_me = ms.boards[0]
            .as_ref()
            .is_some_and(|b| b.necro_pick_pending[ms.side as usize]);
        let (b0, mj, board_legal_moves) = if ms.winner == 0
            && !necro_pending_me
            && matches!(ms.phase, TurnPhase::Generaling | TurnPhase::BoardPlay)
        {
            let view = replay_interleaved_board(&ms, &[])?;
            let blm = legal_moves_for_interleaved(&view);
            let mj = match_state_json_with_view(&ms, Some(&view), reveal);
            (view.board, mj, blm)
        } else {
            let b0 = board_view_for_match(&ms)?;
            let mj = match_state_json(&ms, reveal);
            (b0, mj, Vec::new())
        };
        return Ok(json!({
            "board_n": N,
            "seed": seed,
            "generaling": true,
            "spells_wave": wave,
            "match_state": ms.encode_match_token()?,
            "match_json": mj,
            "state": board_hex(&b0),
            "state_json": state_json(&b0, reveal),
            "bid_info": bid_info,
            "board_legal_moves": board_legal_moves,
        }));
    }

    let wave = match q.get("spells_wave") {
        Some(v) => {
            let w = v.parse::<u8>().map_err(|e| anyhow!("spells_wave: {e}"))?;
            ensure!(
                try_spell_mask_for_wave(w).is_some(),
                "spells_wave must be in 0..={MAX_SPELLS_WAVE}, got {w}"
            );
            w
        }
        None => spells_wave(),
    };
    let bid = match q.get("bid") {
        Some(v) if !v.trim().is_empty() => {
            let b = v.trim().parse::<i16>().map_err(|e| anyhow!("bid: {e}"))?;
            ensure!(
                (BID_MIN..=BID_MAX).contains(&b),
                "bid ({b}) must be within [{BID_MIN}, {BID_MAX}]"
            );
            b
        }
        _ => 3,
    };
    let turn_cap = match q.get("turn_cap") {
        Some(v) => v.parse::<u16>().map_err(|e| anyhow!("turn_cap: {e}"))?,
        None => MAX_TURNS,
    };
    let roster_kind = match q.get("roster") {
        Some(v) => parse_roster_kind(v)?,
        None => RosterKind::Classic,
    };
    let necro0 = match q.get("necro0") {
        Some(v) => parse_necro_spec(v, wave)?,
        None => NECRO_CATALOG_WAVE3[0].spec,
    };
    let necro1 = match q.get("necro1") {
        Some(v) => parse_necro_spec(v, wave)?,
        None => NECRO_CATALOG_WAVE3[0].spec,
    };
    let adv_necro_sel = parse_bool_param(q, "adv_necro_sel", false);
    let offer_mode = parse_bool_param(q, "offer_mode", true);

    let (roster, avail) = sample_roster_for_wave(&mut rng, roster_kind, wave);
    let base = if q.contains_key("map")
        || q.contains_key("random_maps")
        || q.contains_key("water_maps")
        || q.contains_key("water")
    {
        let (gy, water) = resolve_map_param(q, &mut rng, false, false)?;
        MinionsState::with_map(gy, water)
    } else {
        MinionsState::default()
    };
    let mut state = base
        .with_roster(roster, avail)
        .with_necros([necro0, necro1])
        .with_points_to_win(points_to_win)
        .with_turn_cap(turn_cap)
        .with_adv_necro_sel(adv_necro_sel)
        .with_starting_bid(bid);

    if wave > 0 {
        let mask = spell_mask_for_wave(wave);
        let sp_seed = seed ^ 0x51A7_5EED_0000_0001u64;
        if offer_mode {
            state = state.with_spells_wave(wave, sp_seed);
        } else {
            state = state.with_spells(mask, false, sp_seed);
        }
    }

    Ok(json!({
        "board_n": N,
        "seed": seed,
        "spells_wave": wave,
        "state": board_hex(&state),
        "state_json": state_json(&state, reveal),
    }))
}

fn is_sink_node(l: &Lattice, nd: &LNode) -> bool {
    nd.kind == Kind::Sink
        || is_turn_sink_parts(l.start.stage, l.start.flipped, nd.stage, nd.flipped)
}

fn taken_sink_keys(l: &Lattice) -> Vec<Key> {
    if !l.taken_any() {
        return Vec::new();
    }
    l.nodes
        .iter()
        .filter(|nd| nd.kind == Kind::Dead && is_sink_node(l, nd))
        .map(|nd| nd.key)
        .collect()
}

fn is_taken_node(l: &Lattice, taken_sinks: &[Key], id: u32) -> bool {
    let nd = &l.nodes[id as usize];
    if nd.kind != Kind::Dead {
        return false;
    }
    if is_sink_node(l, nd) {
        return true;
    }
    (id == 0 && l.taken_any()) || taken_sinks.iter().any(|sk| sk.includes(&nd.key))
}

fn refuted_dead_count(l: &Lattice) -> u64 {
    if !l.taken_any() || l.stats.taken == 0 {
        return l.stats.dead;
    }
    if l.stats.dead <= l.stats.taken {
        return 0;
    }
    let taken_sinks = taken_sink_keys(l);
    l.nodes
        .iter()
        .enumerate()
        .filter(|&(i, nd)| {
            nd.kind == Kind::Dead
                && !is_sink_node(l, nd)
                && !is_taken_node(l, &taken_sinks, i as u32)
        })
        .count() as u64
}

fn cached_refuted_dead(s: &Search, tn: u32, l: &Lattice) -> u64 {
    if let Some(&cnt) = s.refuted_dead.lock().unwrap().get(&tn) {
        return cnt;
    }
    let cnt = refuted_dead_count(l);
    s.refuted_dead.lock().unwrap().insert(tn, cnt);
    cnt
}

const CURVE_MAX_POINTS: usize = 64;
const CURVE_TOP_CHILDREN: usize = 10;

fn sample_checkpoints(total: u32, max_pts: usize) -> Vec<u32> {
    if total == 0 || max_pts == 0 {
        return Vec::new();
    }
    if (total as usize) <= max_pts {
        return (1..=total).collect();
    }
    if max_pts == 1 {
        return vec![total];
    }
    let span = u64::from(total - 1);
    let denom = (max_pts - 1) as u64;
    (0..max_pts)
        .map(|i| 1 + ((span * i as u64) / denom) as u32)
        .collect()
}

fn t1_curves_from_tier1(t: &Tier1, tn: u32, chosen: Option<u32>) -> Result<Value> {
    let nd = t
        .nodes
        .get(tn as usize)
        .ok_or_else(|| anyhow!("no tier-1 node {tn}"))?;
    let log_len = nd.log.len() as u32;
    let xs = sample_checkpoints(log_len, CURVE_MAX_POINTS);

    let mut node_q: Vec<Option<f64>> = Vec::with_capacity(xs.len());
    let mut gs: Vec<u32> = Vec::with_capacity(xs.len());
    let mut cur = 0usize;
    let mut w_sum = 0.0f64;
    for &x in &xs {
        let target = x as usize;
        while cur < target {
            w_sum += f64::from(nd.log[cur].1);
            cur += 1;
        }
        gs.push(nd.log[target - 1].0);
        let q = if x == log_len && log_len == nd.n {
            nd.q()
        } else {
            w_sum / f64::from(x)
        };
        node_q.push(Some(q));
    }

    let mut ordered: Vec<u32> = nd.children.clone();
    ordered.sort_by_key(|&c| Reverse(t.nodes[c as usize].n));
    let mut pick_kids: Vec<u32> = ordered.into_iter().take(CURVE_TOP_CHILDREN).collect();
    if tn == 0 {
        if let Some(ch_id) = chosen {
            if nd.children.contains(&ch_id) && !pick_kids.contains(&ch_id) {
                pick_kids.push(ch_id);
            }
        }
    }

    let children: Vec<Value> = pick_kids
        .into_iter()
        .map(|c| {
            let ch = &t.nodes[c as usize];
            let mut cn_vec: Vec<u32> = Vec::with_capacity(gs.len());
            let mut cq_vec: Vec<Option<f64>> = Vec::with_capacity(gs.len());
            let mut j = 0usize;
            let mut cw = 0.0f64;
            for &g in &gs {
                while j < ch.log.len() && ch.log[j].0 <= g {
                    cw += f64::from(ch.log[j].1);
                    j += 1;
                }
                let cn = j as u32;
                cn_vec.push(cn);
                let cq = (cn > 0).then(|| {
                    if cn == ch.n {
                        ch.q_for_parent()
                    } else {
                        edge_v(ch.same_side, cw / f64::from(cn))
                    }
                });
                cq_vec.push(cq);
            }
            json!({
                "t": c,
                "label": turn_label_node(&nd.state, ch),
                "total_n": ch.n,
                "final_q": (ch.n > 0).then(|| ch.q_for_parent()),
                "n": cn_vec,
                "q": cq_vec,
            })
        })
        .collect();

    Ok(json!({
        "t": tn,
        "total_visits": nd.n,
        "xs": xs,
        "node_q": node_q,
        "children": children,
    }))
}

/// Tier-1 node `tn` and its turns, as the tree stood after the search's
/// first `k` visits (all: `u32::MAX`). `found_at` / `last_at`: which of this
/// node's visits (0-based, completed ones) first and last went through the
/// turn, by then.
#[cfg(test)]
fn t1_node(s: &Search, tn: u32, k: u32) -> Result<Value> {
    t1_node_opts(s, tn, k, false)
}

fn t1_node_opts(s: &Search, tn: u32, k: u32, reveal: bool) -> Result<Value> {
    let t = s.t.as_ref().ok_or_else(|| anyhow!("no tier-1 search"))?;
    let nd = t
        .nodes
        .get(tn as usize)
        .ok_or_else(|| anyhow!("no tier-1 node {tn}"))?;
    let eff_tn = if nd.chance_kind == ChanceKind::MergeProxy && nd.canon_chance != NONE {
        nd.canon_chance
    } else {
        tn
    };
    let eff_nd = &t.nodes[eff_tn as usize];
    let pri = t.priors(eff_tn);
    let lat = eff_nd.lattice.as_ref();
    let found_by = |c: u32| t.nodes[c as usize].log.first().is_some_and(|e| e.0 <= k);
    let mut kids: Vec<Value> = eff_nd
        .children
        .iter()
        .enumerate()
        .filter(|&(_, &c)| found_by(c))
        .map(|(i, &c)| {
            let ch = &t.nodes[c as usize];
            let (n, w) = t.visits_upto(c, k);
            let at = |g: u32| t.parent_visit_index_under(eff_tn, g);
            let sv = lat
                .and_then(|l| (ch.sink != NONE).then(|| l.nodes.get(ch.sink as usize)).flatten())
                .and_then(|sn| sn.value);
            let ch_merged = matches!(
                ch.chance_kind,
                ChanceKind::MergeProxy | ChanceKind::MergedWorld
            );
            let ch_expanded = if ch.chance_kind == ChanceKind::MergeProxy && ch.canon_chance != NONE
            {
                t.nodes[ch.canon_chance as usize]
                    .children
                    .iter()
                    .any(|&g| found_by(g))
            } else {
                ch.children.iter().any(|&g| found_by(g))
            };
            json!({
                "t": c,
                "label": turn_label_node(&eff_nd.state, ch),
                "n": n,
                // (2026-11-10, user) the value the search backs up and selects by (the power mean under bp=p, else
                // the mean); a snapshot before the search's end (k) has only the mean
                "q": (n > 0).then(|| if n == ch.n { ch.q_for_parent() } else { edge_v(ch.same_side, w / f64::from(n)) }),
                "mean": (n > 0).then(|| edge_v(ch.same_side, w / f64::from(n))),
                "prior": pri.get(i),
                "found": ch.found,
                "found_visit": ch.found_visit,
                "found_at": at(ch.log[0].0),
                "last_at": at(ch.log[n as usize - 1].0),
                "sv": sv,
                "terminal": ch.terminal.is_some() || ch.state.is_terminal(),
                "expanded": ch_expanded,
                "origin": origin_str(ch.origin),
                "same_side": ch.same_side,
                "is_chance": ch.is_chance,
                "chance_kind": ch.chance_kind.as_str(),
                "merged": ch_merged,
                "board": board_hex(&ch.state.real_base()),
            })
        })
        .collect();
    kids.sort_by(|a, b| b["n"].as_u64().cmp(&a["n"].as_u64()));
    let (n, w) = t.visits_upto(eff_tn, k);
    let rb = eff_nd.state.real_base();
    let is_merged = matches!(
        nd.chance_kind,
        ChanceKind::MergeProxy | ChanceKind::MergedWorld
    );
    Ok(json!({
        "t": tn,
        "board_n": N,
        "n": n,
        "q": (n > 0).then(|| if n < eff_nd.n { w / f64::from(n) } else { eff_nd.q() }),
        "mean": (n > 0).then(|| w / f64::from(n)),
        "side": rb.side,
        "turn": rb.turn,
        "scores": rb.scores,
        "points_to_win": rb.points_to_win,
        "spawn_locked": rb.spawn_locked,
        "post_reset_same_turn": rb.post_reset_same_turn,
        "adv_necro_sel": rb.adv_necro_sel,
        "necros_used": rb.necros_used,
        "necro_pick_pending": rb.necro_pick_pending,
        "spells_enabled": rb.spells_enabled,
        "spells_wave": state_spells_wave(&rb),
        "spells_det_k": s.det_k,
        "is_chance": nd.is_chance,
        "chance_kind": nd.chance_kind.as_str(),
        "merged": is_merged,
        "spells": spell_state_json(&rb, reveal),
        "board": board_hex(&rb),
        "terminal": eff_nd.terminal,
        "chosen": (tn == 0).then_some(s.chosen).flatten(),
        "lattice": lat.map(|l| json!({
            "nodes": l.nodes.len(),
            "expansions": l.stats.expansions,
            "sinks": l.stats.sinks,
            "descents": l.stats.descents,
            "taken": l.stats.taken,
            "dead": cached_refuted_dead(s, eff_tn, l),
        })),
        "stats": tier1_stats_json(t),
        "children": kids,
    }))
}

fn stage_name(s: Stage) -> &'static str {
    match s {
        Stage::Fates => "fates",
        Stage::Moves => "moves",
        Stage::Spawns => "spawns",
        Stage::Terminal => "complete",
        Stage::PickNecro => "pick_necro",
        Stage::EndDurations => "end_durations",
        Stage::CardSettlement => "card_settlement",
        Stage::PostCombatBoard => "post_combat_board",
        Stage::CombatSpells => "combat_spells",
        Stage::PostMoves => "post_moves",
        Stage::PostPortal => "post_portal",
    }
}

fn spell_phase_name(stage: Stage, spell_phase: u8) -> Option<&'static str> {
    if stage != Stage::CardSettlement {
        return None;
    }
    match spell_phase {
        SPELL_PHASE_S0_ALT_CARD => Some("s0_alt_card"),
        SPELL_PHASE_S1_WELL => Some("s1_well"),
        SPELL_PHASE_S2_DEBT => Some("s2_debt"),
        SPELL_PHASE_S3_OFFER => Some("s3_offer"),
        SPELL_PHASE_DONE => Some("done"),
        _ => None,
    }
}

fn lat_node(s: &mut Search, tn: u32, n: u32) -> Result<Value> {
    let t = s.t.as_mut().ok_or_else(|| anyhow!("no tier-1 search"))?;
    ensure!((tn as usize) < t.nodes.len(), "no tier-1 node {tn}");
    let turns = t.turns(tn);
    let nd = &mut t.nodes[tn as usize];
    let l = nd
        .lattice
        .as_mut()
        .ok_or_else(|| anyhow!("tier-1 node {tn} has no lattice (never searched)"))?;
    ensure!((n as usize) < l.nodes.len(), "no lattice node {n}");
    l.ensure_state(n);
    let inner = l.nodes[n as usize].kind == Kind::Inner && l.nodes[n as usize].expanded;
    let st = inner.then(|| l.stats(n));
    let taken_sinks = taken_sink_keys(l);
    let is_sink = is_sink_node(l, &l.nodes[n as usize]);
    let node_taken = is_taken_node(l, &taken_sinks, n);
    let node = &l.nodes[n as usize];
    let state = node.state();
    let is_spell_stage = matches!(
        state.stage,
        Stage::EndDurations
            | Stage::CardSettlement
            | Stage::PostCombatBoard
            | Stage::CombatSpells
    );
    // "turns": the tier-1 turns through each commitment, as generation
    // computes them (Lattice::turn_marginals).
    let ((mn, mw), marg) = l.turn_marginals(n, &turns);
    let kids: Vec<Value> = node
        .kids
        .iter()
        .enumerate()
        .map(|(k, kid)| {
            let (kn, kw) = st.as_ref().map_or((0.0, 0.0), |s| s.kids[k]);
            let (sn, sw) = marg[k];
            let kid_taken = if !kid.dead {
                false
            } else if kid.node != NONE {
                is_taken_node(l, &taken_sinks, kid.node)
            } else {
                let kk = node.key.with(kid.var as usize, kid.choice);
                taken_sinks.iter().any(|sk| sk.includes(&kk))
            };
            let kid_dead = kid.dead && !kid_taken;

            let (cell_val, kid_spell_id, kid_spell) = if state.stage == Stage::CardSettlement {
                let sp_opt = match kid.choice {
                    SETTLE_DISCARD_CHOICE | SETTLE_PICK_OFFER_CHOICE | SETTLE_ALT_CARD_CHOICE => {
                        SpellId::from_u8(kid.cell)
                    }
                    SETTLE_USE_WELL_CHOICE => Some(SpellId::ManaWell),
                    _ => None,
                };
                (
                    Value::Null,
                    sp_opt.map(|sp| sp as u8),
                    sp_opt.map(SpellId::name),
                )
            } else if (state.stage == Stage::EndDurations
                && matches!(kid.choice, END_DUR_DONE_CHOICE | END_DUR_DRAIN_CHOICE))
                || (state.stage == Stage::PostCombatBoard && kid.choice == PCB_DONE_CHOICE)
                || (state.stage == Stage::CombatSpells && kid.choice == CS_DONE_CHOICE)
                || (kid.cell as usize) >= NUM_CELLS
            {
                let sp_opt = if state.stage == Stage::EndDurations
                    && kid.choice == END_DUR_DRAIN_CHOICE
                {
                    Some(SpellId::Drain)
                } else {
                    None
                };
                (
                    Value::Null,
                    sp_opt.map(|sp| sp as u8),
                    sp_opt.map(SpellId::name),
                )
            } else {
                let disp_cell = if state.flipped {
                    rot(kid.cell as usize) as u8
                } else {
                    kid.cell
                };
                (json!(cell_name(disp_cell)), None, None)
            };

            let label = if is_spell_stage {
                state.spell_step_label(kid.choice, kid.cell)
            } else {
                state.with_next(kid.cell).step_label(kid.choice)
            };

            json!({
                "k": k,
                "var": kid.var,
                "cell": cell_val,
                "spell_id": kid_spell_id,
                "spell": kid_spell,
                "label": label,
                "prior": node.expanded.then(|| f64::from(kid.logp).exp()),
                "v": node.expanded.then_some(kid.v),
                "n": kn,
                "q": (kn > 0.0).then(|| kw / kn),
                "sn": sn,
                "sq": (sn > 0.0).then(|| sw / sn),
                "taken": kid_taken,
                "dead": kid_dead,
                "child": (kid.node != NONE).then_some(kid.node),
            })
        })
        .collect();
    let kind_str = if is_sink {
        "sink"
    } else if node.kind == Kind::Inner || node_taken {
        "inner"
    } else {
        "dead"
    };
    let proj_board = board_of(state, false);
    Ok(json!({
        "node": n,
        "kind": kind_str,
        "taken": node_taken,
        "stage": stage_name(state.stage),
        "spell_phase": spell_phase_name(state.stage, state.spell_phase),
        "spells_enabled": proj_board.spells_enabled,
        "spells_wave": state_spells_wave(&proj_board),
        "expanded": node.expanded,
        "decided": node.key.mask.count_ones(),
        "n": st.as_ref().map(|s| s.n),
        "q": st.as_ref().and_then(|s| (s.n > 0.0).then(|| s.w / s.n)),
        "sn": mn,
        "sq": (mn > 0.0).then(|| mw / mn),
        "own_v": (node.expanded && node.own_v.is_finite()).then_some(node.own_v),
        "value": node.value,
        "energy": node.energy.filter(|e| e.is_finite()),
        "ret_n": is_sink.then_some(node.ret_n),
        "board": board_hex(&proj_board),
        "kids": kids,
    }))
}

fn unit_letter(state: &MinionsState, u: Unit) -> String {
    state.stats_for(state.side, u).ch.to_ascii_uppercase().to_string()
}

fn cell_xy_opt(c: u8) -> Option<[i32; 2]> {
    if c == NO_CELL || (c as usize) >= NUM_CELLS {
        None
    } else {
        Some([cell_x(c), cell_y(c)])
    }
}

fn cell_name_opt(c: u8) -> Option<String> {
    if c == NO_CELL || (c as usize) >= NUM_CELLS {
        None
    } else {
        Some(cell_name(c))
    }
}

fn move_json(state: &MinionsState, mv: &MinionsMove) -> Value {
    let mv_hex = hex(&Minions::encode_move(mv));
    let label = {
        let l = format_single_action_label(state, mv);
        if l.is_empty() {
            "end_phase".to_string()
        } else {
            l
        }
    };
    match *mv {
        MinionsMove::Move { from, to } => {
            let unit = state.piece_at(from).map(|(_, u)| unit_letter(state, u));
            json!({
                "type": "move",
                "from": cell_name(from),
                "to": cell_name(to),
                "from_xy": [cell_x(from), cell_y(from)],
                "to_xy": [cell_x(to), cell_y(to)],
                "unit": unit,
                "label": label,
                "mv_hex": mv_hex,
            })
        }
        MinionsMove::Cycle { .. } => {
            let cells: Vec<String> = mv.cycle_cells().iter().map(|&c| cell_name(c)).collect();
            let cells_xy: Vec<[i32; 2]> = mv
                .cycle_cells()
                .iter()
                .map(|&c| [cell_x(c), cell_y(c)])
                .collect();
            json!({
                "type": "cycle",
                "cells": cells,
                "cells_xy": cells_xy,
                "label": label,
                "mv_hex": mv_hex,
            })
        }
        MinionsMove::Attack { from, to } => {
            let unit = state.piece_at(from).map(|(_, u)| unit_letter(state, u));
            json!({
                "type": "attack",
                "from": cell_name(from),
                "to": cell_name(to),
                "from_xy": [cell_x(from), cell_y(from)],
                "to_xy": [cell_x(to), cell_y(to)],
                "unit": unit,
                "label": label,
                "mv_hex": mv_hex,
            })
        }
        MinionsMove::AttackSplit { from, to, dmg } => {
            let unit = state.piece_at(from).map(|(_, u)| unit_letter(state, u));
            json!({
                "type": "attack_split",
                "from": cell_name(from),
                "to": cell_name(to),
                "from_xy": [cell_x(from), cell_y(from)],
                "to_xy": [cell_x(to), cell_y(to)],
                "dmg": dmg,
                "unit": unit,
                "label": label,
                "mv_hex": mv_hex,
            })
        }
        MinionsMove::Buy(u) => json!({
            "type": "buy",
            "unit": unit_letter(state, u),
            "unit_id": u.0,
            "label": label,
            "mv_hex": mv_hex,
        }),
        MinionsMove::Spawn { unit, at } => json!({
            "type": "spawn",
            "unit": unit_letter(state, unit),
            "unit_id": unit.0,
            "at": cell_name(at),
            "at_xy": [cell_x(at), cell_y(at)],
            "label": label,
            "mv_hex": mv_hex,
        }),
        MinionsMove::EndPhase => json!({
            "type": "end_phase",
            "label": label,
            "mv_hex": mv_hex,
        }),
        MinionsMove::Resign => json!({
            "type": "resign",
            "label": label,
            "mv_hex": mv_hex,
        }),
        MinionsMove::Exile { at } => {
            let unit = state.piece_at(at).map(|(_, u)| unit_letter(state, u));
            json!({
                "type": "exile",
                "at": cell_name(at),
                "at_xy": [cell_x(at), cell_y(at)],
                "unit": unit,
                "label": label,
                "mv_hex": mv_hex,
            })
        }
        MinionsMove::PickNecro(slot) => {
            let name = ADV_NECRO_FULL_NAMES.get(slot as usize).copied().unwrap_or("?");
            json!({
                "type": "pick_necro",
                "slot": slot,
                "necro": name,
                "label": label,
                "mv_hex": mv_hex,
            })
        }
        MinionsMove::CastSpell { spell, target } => json!({
            "type": "cast_spell",
            "spell": spell.name(),
            "spell_id": spell as u8,
            "target": cell_name_opt(target),
            "target_xy": cell_xy_opt(target),
            "label": label,
            "mv_hex": mv_hex,
        }),
        MinionsMove::CastSpell2 {
            spell,
            target,
            target2,
        } => {
            let (target2_json, target2_xy, mode) = if target2 == NO_CELL {
                (None, None, None)
            } else if spell == SpellId::WildCard && target2 == WILD_CARD_MODE_DAMAGE {
                (Some("damage".to_string()), None, Some("damage"))
            } else if spell == SpellId::WildCard && target2 == WILD_CARD_MODE_UNSUMMON {
                (Some("unsummon".to_string()), None, Some("unsummon"))
            } else {
                (cell_name_opt(target2), cell_xy_opt(target2), None)
            };
            json!({
                "type": "cast_spell2",
                "spell": spell.name(),
                "spell_id": spell as u8,
                "target": cell_name_opt(target),
                "target_xy": cell_xy_opt(target),
                "target2": target2_json,
                "target2_xy": target2_xy,
                "mode": mode,
                "label": label,
                "mv_hex": mv_hex,
            })
        }
        MinionsMove::SpawnTerrain { unit, terrain, dst } => json!({
            "type": "spawn_terrain",
            "unit": cell_name_opt(unit),
            "unit_xy": cell_xy_opt(unit),
            "terrain": TerrainKind::from_u8(terrain).map(TerrainKind::name),
            "terrain_id": terrain,
            "dst": cell_name_opt(dst),
            "dst_xy": cell_xy_opt(dst),
            "label": label,
            "mv_hex": mv_hex,
        }),
        MinionsMove::CastSpell3 {
            spell,
            target,
            target2,
            arg,
        } => json!({
            "type": "cast_spell3",
            "spell": spell.name(),
            "spell_id": spell as u8,
            "target": cell_name_opt(target),
            "target_xy": cell_xy_opt(target),
            "target2": cell_name_opt(target2),
            "target2_xy": cell_xy_opt(target2),
            "arg": arg,
            "terrain": (spell == SpellId::Terraform)
                .then(|| TerrainKind::from_u8(arg).map(TerrainKind::name))
                .flatten(),
            "label": label,
            "mv_hex": mv_hex,
        }),
        MinionsMove::DiscardSpell { spell } => json!({
            "type": "discard_spell",
            "spell": spell.name(),
            "spell_id": spell as u8,
            "label": label,
            "mv_hex": mv_hex,
        }),
        MinionsMove::PickSpell { idx } => {
            let offered_sp = state
                .spells
                .as_deref()
                .and_then(|sp| sp.cold.offered)
                .and_then(|pool| pool.get(idx as usize));
            json!({
                "type": "pick_spell",
                "idx": idx,
                "spell": offered_sp.map(SpellId::name),
                "spell_id": offered_sp.map(|sp| sp as u8),
                "label": label,
                "mv_hex": mv_hex,
            })
        }
    }
}

#[cfg(test)]
fn plan_json(s: &Search) -> Result<Value> {
    plan_json_with_eval_opts(s, None, false)
}

#[cfg(test)]
fn plan_json_with_eval(s: &Search, eval_opt: Option<&dyn LatticeEval>) -> Result<Value> {
    plan_json_with_eval_opts(s, eval_opt, false)
}

fn plan_json_with_eval_opts(
    s: &Search,
    eval_opt: Option<&dyn LatticeEval>,
    reveal: bool,
) -> Result<Value> {
    let (raw_actions, label, value, candidates) = if let Some(end) = &s.kill {
        let actions = turn_actions(&s.real, end.done())?;
        let label = turn_label(&StepState::begin(&s.real, 0), end);
        (actions, label, 1.0f64, Vec::new())
    } else {
        let t = s.t.as_ref().ok_or_else(|| anyhow!("no tier-1 search"))?;
        let (mut actions, mut label, mut cur_in_t) = if let Some((spec, special)) = &s.det_chosen {
            let acts = spec_turn_actions(&s.real, spec, special.as_ref())?;
            let lbl = format_actions_label(&s.real, &acts);
            (acts, lbl, s.chosen)
        } else {
            let c = s.chosen.ok_or_else(|| anyhow!("no turn found"))?;
            let ch_pick = &t.nodes[c as usize];
            let acts = node_turn_actions(&s.real, ch_pick)?;
            let lbl = format_actions_label(&s.real, &acts);
            (acts, lbl, Some(c))
        };
        let fallback_step = |st: &MinionsState| -> (Vec<MinionsMove>, String) {
            if st.necro_pick_pending[st.side as usize] {
                let slot = st.first_avail_adv_necro(st.side);
                let name = ADV_NECRO_FULL_NAMES.get(slot as usize).copied().unwrap_or("?");
                (vec![MinionsMove::PickNecro(slot)], format!("pick {name}"))
            } else if st.spells_enabled
                && (st.phase == PHASE_SPAWN || st.spawn_locked)
                && st
                    .spells
                    .as_deref()
                    .is_some_and(|sp| sp.cold.offered.is_some_and(|p| p.has_distinct()))
            {
                let mv = MinionsMove::PickSpell { idx: 0 };
                let lbl = format_single_action_label(st, &mv);
                (vec![mv], lbl)
            } else {
                (vec![MinionsMove::EndPhase], "pass".to_string())
            }
        };
        let mut s_fresh = s.real.clone();
        for mv in &actions {
            s_fresh = Minions::apply(&s_fresh, mv);
        }
        let mut hops = 0u8;
        while !Minions::outcome(&s_fresh).is_terminal()
            && s_fresh.side == s.real.side
            && hops < 4
        {
            hops += 1;
            let (hop_acts, hop_lbl, next_in_t) = if let Some(cid) = cur_in_t {
                if let Some(&c2) = t.nodes[cid as usize].children.iter().max_by(|&&a, &&b| {
                    let (na, nb) = (&t.nodes[a as usize], &t.nodes[b as usize]);
                    na.n.cmp(&nb.n)
                        .then_with(|| na.q_for_parent().total_cmp(&nb.q_for_parent()))
                }) {
                    let b_acts = node_turn_actions(&s_fresh, &t.nodes[c2 as usize])?;
                    let b_lbl = format_actions_label(&s_fresh, &b_acts);
                    (b_acts, b_lbl, Some(c2))
                } else if let Some(ev) = eval_opt {
                    let st_b = StepState::begin(&s_fresh, 0);
                    let mut tb = Tier1::new(st_b, s.params.clone());
                    let b_n1 = s.n1.clamp(4, 64);
                    tb.run_inflight(ev, b_n1, 1)?;
                    if let Some(c2) = tb.best_child() {
                        let b_acts = node_turn_actions(&s_fresh, &tb.nodes[c2 as usize])?;
                        let b_lbl = format_actions_label(&s_fresh, &b_acts);
                        (b_acts, b_lbl, None)
                    } else {
                        let (fb_a, fb_l) = fallback_step(&s_fresh);
                        (fb_a, fb_l, None)
                    }
                } else if is_configured() {
                    let b_budget = Budget {
                        n1: s.n1.clamp(4, 64),
                        secs: 0.0,
                        inflight: 1,
                    };
                    let sb = search_with(&s_fresh, b_budget, s.params.clone())?;
                    let sb = sb.lock().unwrap();
                    if let Some((spec2, special2)) = &sb.det_chosen {
                        let b_acts = spec_turn_actions(&s_fresh, spec2, special2.as_ref())?;
                        let b_lbl = format_actions_label(&s_fresh, &b_acts);
                        (b_acts, b_lbl, None)
                    } else if let (Some(tb), Some(c2)) = (sb.t.as_ref(), sb.chosen) {
                        let b_acts = node_turn_actions(&s_fresh, &tb.nodes[c2 as usize])?;
                        let b_lbl = format_actions_label(&s_fresh, &b_acts);
                        (b_acts, b_lbl, None)
                    } else {
                        let (fb_a, fb_l) = fallback_step(&s_fresh);
                        (fb_a, fb_l, None)
                    }
                } else {
                    let (fb_a, fb_l) = fallback_step(&s_fresh);
                    (fb_a, fb_l, None)
                }
            } else if let Some(ev) = eval_opt {
                let st_b = StepState::begin(&s_fresh, 0);
                let mut tb = Tier1::new(st_b, s.params.clone());
                let b_n1 = s.n1.clamp(4, 64);
                tb.run_inflight(ev, b_n1, 1)?;
                if let Some(c2) = tb.best_child() {
                    let b_acts = node_turn_actions(&s_fresh, &tb.nodes[c2 as usize])?;
                    let b_lbl = format_actions_label(&s_fresh, &b_acts);
                    (b_acts, b_lbl, None)
                } else {
                    let (fb_a, fb_l) = fallback_step(&s_fresh);
                    (fb_a, fb_l, None)
                }
            } else if is_configured() {
                let b_budget = Budget {
                    n1: s.n1.clamp(4, 64),
                    secs: 0.0,
                    inflight: 1,
                };
                let sb = search_with(&s_fresh, b_budget, s.params.clone())?;
                let sb = sb.lock().unwrap();
                if let Some((spec2, special2)) = &sb.det_chosen {
                    let b_acts = spec_turn_actions(&s_fresh, spec2, special2.as_ref())?;
                    let b_lbl = format_actions_label(&s_fresh, &b_acts);
                    (b_acts, b_lbl, None)
                } else if let (Some(tb), Some(c2)) = (sb.t.as_ref(), sb.chosen) {
                    let b_acts = node_turn_actions(&s_fresh, &tb.nodes[c2 as usize])?;
                    let b_lbl = format_actions_label(&s_fresh, &b_acts);
                    (b_acts, b_lbl, None)
                } else {
                    let (fb_a, fb_l) = fallback_step(&s_fresh);
                    (fb_a, fb_l, None)
                }
            } else {
                let (fb_a, fb_l) = fallback_step(&s_fresh);
                (fb_a, fb_l, None)
            };
            for mv in &hop_acts {
                s_fresh = Minions::apply(&s_fresh, mv);
            }
            actions.extend(hop_acts);
            label = format!("{label}  |  {hop_lbl}");
            cur_in_t = next_in_t;
        }
        let value = s.det_value.unwrap_or_else(|| t.root_value());
        let root = &t.nodes[0];
        let lat = root.lattice.as_ref();
        let pri = t.priors(0);
        let mut kids: Vec<(usize, u32)> = root.children.iter().copied().enumerate().collect();
        kids.sort_by_key(|&(_, cid)| Reverse(t.nodes[cid as usize].n));
        let candidates: Vec<Value> = kids
            .into_iter()
            .take(12)
            .map(|(idx, cid)| {
                let ch = &t.nodes[cid as usize];
                let q = (ch.n > 0).then(|| ch.q_for_parent());
                let sv = lat
                    .and_then(|l| (ch.sink != NONE).then(|| l.nodes.get(ch.sink as usize)).flatten())
                    .and_then(|nd| nd.value);
                let post = post_position_node(&root.state, ch).map(|st| board_hex(&st));
                json!({
                    "t": cid,
                    "label": turn_label_node(&root.state, ch),
                    "n": ch.n,
                    "q": q,
                    "prior": pri.get(idx).copied(),
                    "sv": sv,
                    "terminal": ch.terminal.is_some() || ch.state.is_terminal(),
                    "chosen": s.chosen == Some(cid),
                    "origin": origin_str(ch.origin),
                    "same_side": ch.same_side,
                    "board": post,
                })
            })
            .collect();
        (actions, label, value, candidates)
    };

    let mut cur = s.real.clone();
    let mut action_vals = Vec::with_capacity(raw_actions.len());
    for mv in &raw_actions {
        action_vals.push(move_json(&cur, mv));
        cur = Minions::apply(&cur, mv);
    }

    let mut out = summary(s);
    if let Some(obj) = out.as_object_mut() {
        obj.insert("value".to_string(), json!(value));
        obj.insert("label".to_string(), json!(label));
        obj.insert("actions".to_string(), Value::Array(action_vals));
        obj.insert("post_board".to_string(), json!(board_hex(&cur)));
        obj.insert("post_state_json".to_string(), state_json(&cur, reveal));
        obj.insert("post_winner".to_string(), json!(cur.winner));
        obj.insert("post_side".to_string(), json!(cur.side));
        obj.insert("post_turn".to_string(), json!(cur.turn));
        obj.insert("candidates".to_string(), Value::Array(candidates));
    }
    Ok(out)
}

const DEFAULT_BID_TARGET: f32 = 0.5;
const BID_TARGET_MIN: f32 = 0.05;
const BID_TARGET_MAX: f32 = 0.95;
const BID_TIE_EPS: f64 = 1e-6;
const GEN_BID_MIN: i16 = -16;
const GEN_BID_MAX: i16 = 16;
const GEN_BID_DEFAULT_MIN: i16 = -8;
const GEN_BID_DEFAULT_MAX: i16 = 16;

#[cfg(test)]
fn config_json(b: Budget, p: &T1Params, defaults: &T1Params, can_bid: bool) -> Value {
    config_json_with_stats(b, p, defaults, can_bid, None)
}

fn config_json_with_stats(
    b: Budget,
    p: &T1Params,
    defaults: &T1Params,
    can_bid: bool,
    stats: Option<Value>,
) -> Value {
    let gcfg = generaling_ui_config();
    let ev_mode_str = match gcfg.ev_mode {
        EvMode::ChainComonotone => "comonotone",
        EvMode::FeasBoltzmann => "boltzmann",
    };
    let meta = net_meta();
    let has_gen_core = meta.as_ref().is_some_and(|m| m.has_gen_core)
        || GEN_EVAL
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|g| g.has_gen_core());
    let can_generaling = has_gen_core || gcfg.greedy_techline || gcfg.generaling;
    let default_generaling = gcfg.generaling || has_gen_core;
    json!({
        "board_n": N,
        "n1": b.n1,
        "secs": b.secs,
        "inflight": b.inflight,
        "can_bid": can_bid,
        "bid_min": BID_MIN,
        "bid_max": BID_MAX,
        "bid_target": DEFAULT_BID_TARGET,
        "spells_wave": spells_wave(),
        "max_spells_wave": MAX_SPELLS_WAVE,
        "spells_det_k": spells_det_k(),
        "generaling": gcfg.generaling,
        "can_generaling": can_generaling,
        "default_generaling": default_generaling,
        "n1_stage1": gcfg.n1_stage1,
        "menu_visits": gcfg.menu_visits,
        "num_boards": gcfg.num_boards,
        "ev_mode": ev_mode_str,
        "split_global": gcfg.split_global,
        "greedy_techline": gcfg.greedy_techline,
        "ply3_ebm": gcfg.ply3_ebm,
        "gen_net": gcfg.gen_net,
        "ebm_net": gcfg.ebm_net,
        "net": meta.map(|m| m.to_json()),
        "params": params_json(p),
        "defaults": params_json(defaults),
        "stats": stats,
    })
}

/// Interpolate the continuous fair bid and rounded integer bid from a curve of
/// Yellow win probabilities `vals` evaluated at ascending integer bids `bids`.
fn compute_bid_from_curve(
    bids: &[i16],
    vals: &[f32],
    target: f32,
) -> Result<(f64, i16, Option<&'static str>)> {
    ensure!(
        !bids.is_empty() && bids.len() == vals.len(),
        "empty or mismatched bid curve"
    );
    ensure!(target.is_finite(), "non-finite bid target");
    ensure!(
        vals.iter().all(|v| v.is_finite()),
        "non-finite value in bid curve"
    );
    let b_min = bids[0];
    let b_max = bids[bids.len() - 1];
    let mut crossings = Vec::new();
    for i in 0..vals.len().saturating_sub(1) {
        if vals[i] >= target && vals[i + 1] < target {
            crossings.push(i);
        }
    }
    let (raw_bid, clamped) = if !crossings.is_empty() {
        let i = crossings[crossings.len() / 2];
        let v0 = f64::from(vals[i]);
        let v1 = f64::from(vals[i + 1]);
        let t = f64::from(target);
        let b0 = f64::from(bids[i]);
        let b1 = f64::from(bids[i + 1]);
        let frac = ((v0 - t) / (v0 - v1)).clamp(0.0, 1.0);
        let raw = (b0 + frac * (b1 - b0)).clamp(b0.min(b1), b0.max(b1));
        (raw, None)
    } else if vals.iter().all(|&v| v < target) {
        (f64::from(b_min), Some("min"))
    } else if vals.iter().all(|&v| v >= target) {
        (f64::from(b_max), Some("max"))
    } else {
        let mut best_i = 0usize;
        let mut best_dist = f64::INFINITY;
        let t = f64::from(target);
        for (i, &v) in vals.iter().enumerate() {
            let d = (f64::from(v) - t).abs();
            if d < best_dist {
                best_dist = d;
                best_i = i;
            }
        }
        (f64::from(bids[best_i]), None)
    };
    let even_bid = (raw_bid.round() as i16).clamp(b_min, b_max);
    Ok((raw_bid, even_bid, clamped))
}

/// Settle a sealed-bid auction between `a_bid` and `b_bid`.
///
/// Returns `(settled_bid, a_is_yellow, tie_broken, mean)` using unbiased
/// probabilistic rounding of `mean = 0.5 * (a_bid + b_bid)` and a fair 50/50
/// coin flip on ties within `1e-6`.
fn settle_auction<R: Rng + ?Sized>(
    a_bid: f64,
    b_bid: f64,
    min: i16,
    max: i16,
    rng: &mut R,
) -> (i16, bool, bool, f64) {
    let mean = 0.5 * (a_bid + b_bid);
    let floor = mean.floor();
    let up = rng.gen::<f64>() < (mean - floor);
    let settled_bid = ((floor as i16) + i16::from(up)).clamp(min, max);
    let (a_is_yellow, tie_broken) = if (a_bid - b_bid).abs() <= BID_TIE_EPS {
        (rng.gen::<bool>(), true)
    } else {
        (a_bid > b_bid, false)
    };
    (settled_bid, a_is_yellow, tie_broken, mean)
}

/// Evaluate an untouched Turn-0 position across `min..=max` starting bids in
/// one batched forward pass and settle `even`, `auction`, or `eve_auction`.
fn eval_bid(eval: &dyn LatticeEval, params: &HashMap<String, String>) -> Result<Value> {
    let t0 = Instant::now();
    let raw = params.get("state").ok_or_else(|| anyhow!("missing state"))?;
    let real = Minions::decode_state(&unhex(raw)?)?;
    ensure!(
        !Minions::outcome(&real).is_terminal(),
        "position is already terminal"
    );
    ensure!(
        real.turn == 0
            && real.scores == [0, 0]
            && !real.post_reset_same_turn
            && real.side == 0
            && real.ply == 0
            && real.phase == PHASE_ATTACK
            && real.pstate.iter().all(|&p| p == 0),
        "bid requires an untouched Turn-0 position"
    );

    let bid_min = match params.get("min") {
        Some(s) => s
            .parse::<i16>()
            .map_err(|e| anyhow!("min: {e}"))?
            .clamp(BID_MIN, BID_MAX),
        None => BID_MIN,
    };
    let bid_max = match params.get("max") {
        Some(s) => s
            .parse::<i16>()
            .map_err(|e| anyhow!("max: {e}"))?
            .clamp(BID_MIN, BID_MAX),
        None => BID_MAX,
    };
    ensure!(
        bid_min <= bid_max,
        "min ({bid_min}) must be <= max ({bid_max})"
    );

    let target = match params.get("target") {
        Some(s) => {
            let t = s.parse::<f32>().map_err(|e| anyhow!("target: {e}"))?;
            ensure!(t.is_finite(), "target must be finite");
            t.clamp(BID_TARGET_MIN, BID_TARGET_MAX)
        }
        None => DEFAULT_BID_TARGET,
    };

    let mode = match params.get("mode").map(String::as_str) {
        Some(m) => m,
        None if params.contains_key("human_bid") => "auction",
        None => "even",
    };
    ensure!(
        matches!(mode, "even" | "auction" | "eve_auction"),
        "unknown bid mode {mode:?}"
    );

    let human_bid = if mode == "auction" {
        let raw_hb = params
            .get("human_bid")
            .ok_or_else(|| anyhow!("missing human_bid for auction mode"))?;
        let hb = raw_hb
            .parse::<f64>()
            .map_err(|e| anyhow!("human_bid: {e}"))?;
        ensure!(hb.is_finite(), "human_bid must be finite");
        ensure!(
            hb >= f64::from(bid_min) && hb <= f64::from(bid_max),
            "human_bid ({hb}) must be within [{bid_min}, {bid_max}]"
        );
        Some(hb)
    } else {
        None
    };

    let mut rng = match params.get("seed") {
        Some(s) => {
            let seed = s.parse::<u64>().map_err(|e| anyhow!("seed: {e}"))?;
            ChaCha8Rng::seed_from_u64(seed)
        }
        None => ChaCha8Rng::from_entropy(),
    };

    let bids: Vec<i16> = (bid_min..=bid_max).collect();
    let step_states: Vec<StepState> = bids
        .iter()
        .map(|&b| StepState::begin(&real.with_starting_bid(b), 0))
        .collect();
    let refs: Vec<&StepState> = step_states.iter().collect();
    let trunks = vec![false; refs.len()];
    let (_, outs) = eval.submit_with_trunks(&[], &refs, &trunks)?.wait()?;
    ensure!(
        outs.len() == bids.len(),
        "evaluator returned {} values for {} bid states",
        outs.len(),
        bids.len()
    );
    let yellow_wps: Vec<f32> = step_states
        .iter()
        .zip(outs.iter())
        .map(|(s, o)| {
            if !s.flipped && s.base.side == 0 {
                o.v
            } else {
                1.0 - o.v
            }
        })
        .collect();

    let (raw_bid, even_bid, clamped) = compute_bid_from_curve(&bids, &yellow_wps, target)?;
    let yellow_wp_at_even = yellow_wps[(even_bid - bid_min) as usize];

    let (settled_bid, auction) = match mode {
        "even" => (even_bid, Value::Null),
        "auction" => {
            let hb = human_bid.expect("validated human_bid");
            let (settled, human_is_yellow, tie_broken, mean) =
                settle_auction(hb, raw_bid, bid_min, bid_max, &mut rng);
            let (human_side, engine_side) = if human_is_yellow {
                ("yellow", "blue")
            } else {
                ("blue", "yellow")
            };
            (
                settled,
                json!({
                    "mode": "auction",
                    "human_bid": hb,
                    "engine_bid": raw_bid,
                    "mean": mean,
                    "settled_bid": settled,
                    "human_side": human_side,
                    "engine_side": engine_side,
                    "tie_broken": tie_broken,
                }),
            )
        }
        "eve_auction" => {
            let (settled, a_is_yellow, tie_broken, mean) =
                settle_auction(raw_bid, raw_bid, bid_min, bid_max, &mut rng);
            let (yellow_engine, blue_engine) = if a_is_yellow {
                ("a", "b")
            } else {
                ("b", "a")
            };
            (
                settled,
                json!({
                    "mode": "eve_auction",
                    "engine_a_bid": raw_bid,
                    "engine_b_bid": raw_bid,
                    "mean": mean,
                    "settled_bid": settled,
                    "yellow_engine": yellow_engine,
                    "blue_engine": blue_engine,
                    "tie_broken": tie_broken,
                }),
            )
        }
        _ => unreachable!("mode validated above"),
    };

    let settled_state = real.with_starting_bid(settled_bid);
    let curve: Vec<Value> = bids
        .iter()
        .zip(yellow_wps.iter())
        .map(|(&b, &wp)| json!({ "bid": b, "yellow_wp": wp }))
        .collect();

    Ok(json!({
        "board_n": N,
        "bid_min": bid_min,
        "bid_max": bid_max,
        "target": target,
        "raw_bid": raw_bid,
        "even_bid": even_bid,
        "clamped": clamped,
        "yellow_wp_at_even": yellow_wp_at_even,
        "approx_horizon": real.turn_cap == 0 || real.turn_cap > MAX_TURNS,
        "ms": t0.elapsed().as_millis() as u64,
        "curve": curve,
        "state": board_hex(&settled_state),
        "money": settled_state.money,
        "auction": auction,
    }))
}

fn parse_board_mvs_param(raw: Option<&String>) -> Result<(Vec<MinionsMove>, Vec<String>)> {
    let mut mvs = Vec::new();
    let mut mvs_hex = Vec::new();
    if let Some(s) = raw {
        for piece in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let mv = Minions::decode_move(&unhex(piece)?)?;
            mvs.push(mv);
            mvs_hex.push(hex(&Minions::encode_move(&mv)));
        }
    }
    Ok((mvs, mvs_hex))
}

fn handle_gen_state(q: &HashMap<String, String>) -> Result<Value> {
    let tok = q
        .get("match_state")
        .ok_or_else(|| anyhow!("missing match_state"))?;
    let ms = MatchState::decode_match_token(tok)?;
    let reveal = parse_bool_param(q, "reveal", false);
    let (board_mvs, board_mvs_hex) = parse_board_mvs_param(q.get("board_mvs"))?;
    let necro_pending_me = ms.boards[0]
        .as_ref()
        .is_some_and(|b| b.necro_pick_pending[ms.side as usize]);
    let (b0, mj, legal_moves) = if ms.winner == 0
        && !necro_pending_me
        && matches!(ms.phase, TurnPhase::Generaling | TurnPhase::BoardPlay)
    {
        let view = replay_interleaved_board(&ms, &board_mvs)?;
        let lm = legal_moves_for_interleaved(&view);
        let mj = match_state_json_with_view(&ms, Some(&view), reveal);
        (view.board, mj, lm)
    } else {
        let b0 = board_view_for_match(&ms)?;
        let mj = match_state_json(&ms, reveal);
        (b0, mj, Vec::new())
    };
    Ok(json!({
        "board_n": N,
        "match_state": ms.encode_match_token()?,
        "match_json": mj,
        "board_mvs": board_mvs_hex,
        "state": board_hex(&b0),
        "state_json": state_json(&b0, reveal),
        "legal_moves": legal_moves,
    }))
}

fn handle_gen_move(q: &HashMap<String, String>) -> Result<Value> {
    let tok = q
        .get("match_state")
        .ok_or_else(|| anyhow!("missing match_state"))?;
    let mv_raw = q
        .get("move")
        .or_else(|| q.get("mv"))
        .ok_or_else(|| anyhow!("missing move"))?;
    let reveal = parse_bool_param(q, "reveal", false);
    let (board_mvs, board_mvs_hex) = parse_board_mvs_param(q.get("board_mvs"))?;
    let mut ms = MatchState::decode_match_token(tok)?;
    ensure!(ms.winner == 0, "match is already terminal");

    let mv_norm = mv_raw.trim().to_ascii_lowercase();
    let step_result = if let Some(rest) = mv_norm.strip_prefix("pick_necro:") {
        let slot = rest
            .trim()
            .parse::<u8>()
            .map_err(|e| anyhow!("invalid pick_necro slot {rest:?}: {e}"))?;
        let b0 = ms.boards[0]
            .as_mut()
            .ok_or_else(|| anyhow!("missing board 0"))?;
        ensure!(
            b0.necro_pick_pending[ms.side as usize],
            "no necro pick pending for side {}",
            ms.side
        );
        let pmv = MinionsMove::PickNecro(slot);
        ensure!(Minions::is_legal(b0, &pmv), "illegal pick_necro slot {slot}");
        b0.apply_in_place(&pmv);
        ms.sync_boards_public_view();
        let name = ADV_NECRO_FULL_NAMES
            .get(slot as usize)
            .copied()
            .unwrap_or("?");
        json!({
            "move": format!("pick_necro:{slot}"),
            "label": format!("Pick Necro: {name}"),
            "cost_paid": 0,
            "refund_gained": 0,
            "used_precredit_discount": false,
            "completed_slot": Value::Null,
            "revealed_cards": [],
            "ends_generaling": false,
        })
    } else {
        let necro_pending_me = ms.boards[0]
            .as_ref()
            .is_some_and(|b| b.necro_pick_pending[ms.side as usize]);
        ensure!(
            !necro_pending_me,
            "must resolve pick_necro before generaling moves"
        );
        let gmv = parse_generaling_move_key(&mv_norm)?;
        if !board_mvs.is_empty() {
            let pre_view = replay_interleaved_board(&ms, &board_mvs)?;
            ensure!(
                !(pre_view.picked_offer
                    && matches!(
                        gmv,
                        GeneralingMove::BuyExtraCredit | GeneralingMove::ActivateMetamagic
                    )),
                "cannot add spell offers after already picking a spell this turn"
            );
        }
        let label = ms.format_generaling_move_label(gmv);
        let step = ms.apply_generaling_move_detailed(gmv)?;
        let revealed_cards: Vec<String> = if ms.phase == TurnPhase::SpellRevealChance {
            ms.resolve_spell_reveal_random()?
                .into_iter()
                .map(|c| c.meta().name.to_string())
                .collect()
        } else {
            Vec::new()
        };
        let completed_slot: Option<u8> = match (gmv, step.completed_slot) {
            (GeneralingMove::Tech(idx), Some(_)) => Some(idx),
            _ => None,
        };
        json!({
            "move": generaling_move_key(gmv),
            "label": label,
            "cost_paid": step.cost_paid,
            "refund_gained": step.refund_gained,
            "used_precredit_discount": step.used_precredit_discount,
            "completed_slot": completed_slot,
            "revealed_cards": revealed_cards,
            "ends_generaling": step.ends_generaling,
        })
    };

    let necro_pending_me = ms.boards[0]
        .as_ref()
        .is_some_and(|b| b.necro_pick_pending[ms.side as usize]);
    let (b0, mj, board_legal_moves) = if ms.winner == 0
        && !necro_pending_me
        && matches!(ms.phase, TurnPhase::Generaling | TurnPhase::BoardPlay)
    {
        let view = replay_interleaved_board(&ms, &board_mvs)?;
        let blm = legal_moves_for_interleaved(&view);
        let mj = match_state_json_with_view(&ms, Some(&view), reveal);
        (view.board, mj, blm)
    } else {
        let b0 = board_view_for_match(&ms)?;
        let mj = match_state_json(&ms, reveal);
        (b0, mj, Vec::new())
    };
    Ok(json!({
        "board_n": N,
        "match_state": ms.encode_match_token()?,
        "match_json": mj,
        "board_mvs": board_mvs_hex,
        "state": board_hex(&b0),
        "state_json": state_json(&b0, reveal),
        "step_result": step_result,
        "board_legal_moves": board_legal_moves,
    }))
}

fn handle_gen_board_apply(q: &HashMap<String, String>) -> Result<Value> {
    let tok = q
        .get("match_state")
        .ok_or_else(|| anyhow!("missing match_state"))?;
    let reveal = parse_bool_param(q, "reveal", false);
    let mut ms = MatchState::decode_match_token(tok)?;
    ensure!(ms.winner == 0, "match is already terminal");
    ensure!(
        matches!(ms.phase, TurnPhase::Generaling | TurnPhase::BoardPlay),
        "gen_board_apply requires generaling or board_play phase (got {})",
        match_phase_str(ms.phase)
    );
    let necro_pending_me = ms.boards[0]
        .as_ref()
        .is_some_and(|b| b.necro_pick_pending[ms.side as usize]);
    ensure!(
        !necro_pending_me,
        "must resolve pick_necro before playing board moves"
    );
    ensure!(
        ms.num_boards == 1,
        "gen_board_apply currently supports single-board matches (num_boards={})",
        ms.num_boards
    );

    let (mut all_mvs, mut all_mvs_hex) = parse_board_mvs_param(q.get("board_mvs"))?;
    let (extra_mvs, extra_hex) = parse_board_mvs_param(q.get("mvs"))?;
    all_mvs.extend(extra_mvs);
    all_mvs_hex.extend(extra_hex);
    if let Some(mv_raw) = q.get("mv") {
        let trimmed = mv_raw.trim();
        if !trimmed.is_empty() {
            let mv = Minions::decode_move(&unhex(trimmed)?)?;
            all_mvs.push(mv);
            all_mvs_hex.push(hex(&Minions::encode_move(&mv)));
        }
    }

    let view = replay_interleaved_board(&ms, &all_mvs)?;
    if !view.turn_ended {
        let alloc = ms.m_eff_rem.saturating_sub(ms.r_doom_board[0]);
        let doom_req = view.debt_now;
        let mj = match_state_json_with_view(&ms, Some(&view), reveal);
        return Ok(json!({
            "board_n": N,
            "turn_ended": false,
            "match_state": tok,
            "match_json": mj,
            "board_mvs": all_mvs_hex,
            "move_label": view.last_label,
            "state": board_hex(&view.board),
            "state_json": state_json(&view.board, reveal),
            "legal_moves": legal_moves_for_interleaved(&view),
            "alloc_budget": alloc,
            "doom_rebate_required": doom_req,
        }));
    }

    if ms.phase == TurnPhase::Generaling {
        if let Some(tl) = ms.techline {
            ensure!(
                tl.must_complete_count == 0,
                "cannot end turn: complete {} pre-credited tech before ending turn",
                tl.must_complete_count
            );
        }
        ms.apply_generaling_move_detailed(GeneralingMove::EndGeneraling)
            .map_err(|e| {
                anyhow!("cannot end turn: spend remaining tech credit (March or Tech) first: {e}")
            })?;
    }

    let doom_req = ms.r_doom_board[0].saturating_sub(ms.m_eff_rem);
    let deltas = ms
        .execute_board_turn(&[ms.m_eff_rem], &[&all_mvs])
        .map_err(|e| {
            if doom_req > 0 || view.debt_now > 0 {
                let need = doom_req.max(view.debt_now);
                anyhow!(
                    "cannot end turn: unpaid turn debt (${need} needed from doom rebate or tech refund): {e}"
                )
            } else {
                e
            }
        })?;
    let d = &deltas[0];
    if ms.winner == 0 && ms.phase == TurnPhase::BetweenColorChance {
        ms.begin_next_turn_random()?;
    }
    let next_necro_pending = ms.boards[0]
        .as_ref()
        .is_some_and(|b| b.necro_pick_pending[ms.side as usize]);
    let (next_b0, next_mj, board_legal_moves) = if ms.winner == 0
        && !next_necro_pending
        && matches!(ms.phase, TurnPhase::Generaling | TurnPhase::BoardPlay)
    {
        let next_view = replay_interleaved_board(&ms, &[])?;
        let blm = legal_moves_for_interleaved(&next_view);
        let mj = match_state_json_with_view(&ms, Some(&next_view), reveal);
        (next_view.board, mj, blm)
    } else {
        let next_b0 = board_view_for_match(&ms)?;
        let mj = match_state_json(&ms, reveal);
        (next_b0, mj, Vec::new())
    };
    Ok(json!({
        "board_n": N,
        "turn_ended": true,
        "match_state": ms.encode_match_token()?,
        "match_json": next_mj,
        "move_label": view.last_label,
        "state": board_hex(&next_b0),
        "state_json": state_json(&next_b0, reveal),
        "board_legal_moves": board_legal_moves,
        "delta": {
            "buy_spend": d.buy_spend,
            "doom_rebate_collected": d.doom_rebate_collected,
            "max_doom_rebate": d.max_doom_rebate,
            "adjusted_spend_me": d.adjusted_spend_me,
            "eot_income_me": d.eot_income_me,
            "rebate_opp": d.rebate_opp,
            "d_points_me": d.d_points_me,
            "d_points_opp": d.d_points_opp,
            "offer_pick_slot": d.offer_pick_slot,
        },
    }))
}

fn handle_gen_plan_or_analyze(q: &HashMap<String, String>, update_last_seat: bool) -> Result<Value> {
    let t0 = Instant::now();
    let tok = q
        .get("match_state")
        .ok_or_else(|| anyhow!("missing match_state"))?;
    let reveal = parse_bool_param(q, "reveal", false);
    let mut ms = MatchState::decode_match_token(tok)?;
    ensure!(ms.winner == 0, "match is already terminal");

    let play = seat()?;
    let mut b = budget()?;
    if let Some(v) = q.get("n1").and_then(|v| v.parse::<u32>().ok()) {
        b.n1 = v.clamp(1, 65_536);
    }
    if let Some(v) = q.get("secs").and_then(|v| v.parse::<f64>().ok()) {
        if v.is_finite() {
            b.secs = v.clamp(0.0, 60.0);
        }
    }
    if let Some(v) = q.get("inflight").and_then(|v| v.parse::<usize>().ok()) {
        b.inflight = v.clamp(1, 256);
    }
    let mut p = params()?;
    set_params(&mut p, q);

    let gcfg = generaling_ui_config();
    let n1_stage1 = q
        .get("n1_stage1")
        .and_then(|v| v.parse::<u32>().ok())
        .map_or(gcfg.n1_stage1, |v| v.clamp(1, 4096));
    let menu_visits = q
        .get("menu_visits")
        .and_then(|v| v.parse::<u32>().ok())
        .map_or_else(
            || effective_menu_visits(b.n1, Some(gcfg.menu_visits)),
            |v| v.clamp(8, 512),
        );
    let greedy_techline = parse_bool_param(q, "greedy_techline", gcfg.greedy_techline);
    let ply3_ebm = parse_bool_param(q, "ply3_ebm", gcfg.ply3_ebm);
    let ev_mode = match q.get("ev_mode").map(|s| s.to_ascii_lowercase()) {
        Some(ref s) if s == "comonotone" => EvMode::ChainComonotone,
        Some(ref s) if s == "boltzmann" => EvMode::FeasBoltzmann,
        Some(ref s) => bail!("ev_mode must be comonotone or boltzmann, got {s}"),
        None => gcfg.ev_mode,
    };
    let stage1_only = parse_bool_param(q, "stage1_only", false);
    let seed = q
        .get("seed")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or_else(|| {
            NEXT_ID.load(Relaxed) ^ (u64::from(ms.turn).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        });

    let ge = gen_eval_or_dummy(ply3_ebm);
    let pre_board = board_view_for_match(&ms)?;
    let ts_cfg = TwoStageConfig {
        t1_params: p.clone(),
        n1_stage1,
        n1_stage2: b.n1,
        menu_visits,
        inflight: b.inflight.max(1),
        ev_mode,
        ply3_ebm,
        greedy_techline,
        stage1_only,
        self_play: false,
        seed,
        ..TwoStageConfig::default()
    };

    let mut out = Tier1::run_two_stage(&mut ms, play.eval.as_ref(), ge.as_ref(), &ts_cfg)?;
    let total_ms = t0.elapsed().as_millis() as u64;
    let stage1_ms = out.stage1_ns / 1_000_000;
    let stage2_ms = out.stage2_ns / 1_000_000;

    let pick_necro: Option<String> = out.pick_necro_trees.first().map(|pn| {
        ADV_NECRO_FULL_NAMES
            .get(pn.chosen_slot as usize)
            .copied()
            .unwrap_or("?")
            .to_string()
    });
    let stage1_steps_json = stage1_steps_to_json(&out.stage1_steps);
    let generaling_moves: Vec<String> = if out.stage1_steps.len() == out.generaling_moves.len() {
        out.stage1_steps
            .iter()
            .map(|st| st.chosen_label.clone())
            .collect()
    } else {
        out.generaling_moves
            .iter()
            .map(|&mv| generaling_move_key(mv))
            .collect()
    };

    let stage2_tree = out.board_t1_trees.drain(..).next();
    let stage2_start_board = stage2_tree
        .as_ref()
        .map(|t| t.nodes[0].state.real_base())
        .unwrap_or(pre_board);
    let raw_board_acts: Vec<MinionsMove> = out.board_actions.first().cloned().unwrap_or_default();
    let board_label = if stage1_only && raw_board_acts.is_empty() {
        String::new()
    } else {
        format_actions_label(&stage2_start_board, &raw_board_acts)
    };
    let board_actions_hex: Vec<String> = raw_board_acts
        .iter()
        .map(|mv| hex(&Minions::encode_move(mv)))
        .collect();

    let chosen_cid = stage2_tree.as_ref().and_then(Tier1::best_child);
    let board_candidates: Vec<Value> = if let Some(ref t) = stage2_tree {
        let root = &t.nodes[0];
        let lat = root.lattice.as_ref();
        let pri = t.priors(0);
        let mut kids: Vec<(usize, u32)> = root.children.iter().copied().enumerate().collect();
        kids.sort_by_key(|&(_, cid)| Reverse(t.nodes[cid as usize].n));
        kids.into_iter()
            .take(12)
            .map(|(idx, cid)| {
                let ch = &t.nodes[cid as usize];
                let q_val = (ch.n > 0).then(|| ch.q_for_parent());
                let sv = lat
                    .and_then(|l| (ch.sink != NONE).then(|| l.nodes.get(ch.sink as usize)).flatten())
                    .and_then(|nd| nd.value);
                let post = post_position_node(&root.state, ch).map(|st| board_hex(&st));
                json!({
                    "t": cid,
                    "label": turn_label_node(&root.state, ch),
                    "n": ch.n,
                    "q": q_val,
                    "prior": pri.get(idx).copied(),
                    "sv": sv,
                    "terminal": ch.terminal.is_some() || ch.state.is_terminal(),
                    "chosen": chosen_cid == Some(cid),
                    "origin": origin_str(ch.origin),
                    "same_side": ch.same_side,
                    "board": post,
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    let search_id = NEXT_ID.fetch_add(1, Relaxed);
    let kept_n1 = stage2_tree
        .as_ref()
        .map_or(n1_stage1, |t| t.visits_done);
    let s = Search {
        id: search_id,
        n1: kept_n1,
        ms: total_ms,
        real: stage2_start_board,
        t: stage2_tree,
        params: p,
        chosen: chosen_cid,
        kill: None,
        deep: None,
        det_k: 1,
        det_chosen: None,
        det_value: Some(f64::from(out.stage2_board_v)),
        det_candidates: None,
        stage1_steps: Some(stage1_steps_json.clone()),
        stage1_gen_v: Some(out.stage1_gen_v),
        refuted_dead: Mutex::new(HashMap::new()),
    };
    {
        let arc = Arc::new(Mutex::new(s));
        let mut kept = KEPT.lock().unwrap();
        kept.push_back(arc);
        while kept.len() > KEEP {
            kept.pop_front();
        }
    }
    if update_last_seat {
        LAST_SEAT.store(search_id, Relaxed);
    }

    let post_b0 = board_view_for_match(&ms)?;
    let stage2_board_v: Option<f32> = if stage1_only {
        None
    } else {
        Some(out.stage2_board_v)
    };

    Ok(json!({
        "id": search_id,
        "board_n": N,
        "ms": total_ms,
        "stage1_ms": stage1_ms,
        "stage2_ms": stage2_ms,
        "stage1_gen_v": out.stage1_gen_v,
        "stage2_board_v": stage2_board_v,
        "pick_necro": pick_necro,
        "generaling_moves": generaling_moves,
        "stage1_steps": stage1_steps_json,
        "board_label": board_label,
        "board_actions": board_actions_hex,
        "board_candidates": board_candidates,
        "post_match_state": ms.encode_match_token()?,
        "post_match_json": match_state_json(&ms, reveal),
        "post_board": board_hex(&post_b0),
        "post_state_json": state_json(&post_b0, reveal),
    }))
}

fn handle_gen_bid(q: &HashMap<String, String>) -> Result<Value> {
    let t0 = Instant::now();
    let tok = q
        .get("match_state")
        .ok_or_else(|| anyhow!("missing match_state"))?;
    let reveal = parse_bool_param(q, "reveal", false);
    let mut ms = MatchState::decode_match_token(tok)?;
    ensure!(ms.winner == 0, "match is already terminal");
    ensure!(
        ms.turn == 0 && ms.scores == [0, 0] && ms.side == 0,
        "gen_bid requires an untouched Turn-0 position"
    );

    let bid_min = match q.get("min") {
        Some(s) => s
            .parse::<i16>()
            .map_err(|e| anyhow!("min: {e}"))?
            .clamp(GEN_BID_MIN, GEN_BID_MAX),
        None => GEN_BID_DEFAULT_MIN,
    };
    let bid_max = match q.get("max") {
        Some(s) => s
            .parse::<i16>()
            .map_err(|e| anyhow!("max: {e}"))?
            .clamp(GEN_BID_MIN, GEN_BID_MAX),
        None => GEN_BID_DEFAULT_MAX,
    };
    ensure!(
        bid_min <= bid_max,
        "min ({bid_min}) must be <= max ({bid_max})"
    );
    let target = match q.get("target") {
        Some(s) => {
            let t = s.parse::<f32>().map_err(|e| anyhow!("target: {e}"))?;
            ensure!(t.is_finite(), "target must be finite");
            t.clamp(BID_TARGET_MIN, BID_TARGET_MAX)
        }
        None => DEFAULT_BID_TARGET,
    };
    let mode = match q.get("mode").map(String::as_str) {
        Some(m) => m,
        None if q.contains_key("human_bid") => "auction",
        None => "even",
    };
    ensure!(
        matches!(mode, "even" | "auction" | "eve_auction"),
        "unknown bid mode {mode:?}"
    );
    let human_bid = if mode == "auction" {
        let raw_hb = q
            .get("human_bid")
            .ok_or_else(|| anyhow!("missing human_bid for auction mode"))?;
        let hb = raw_hb
            .parse::<f64>()
            .map_err(|e| anyhow!("human_bid: {e}"))?;
        ensure!(hb.is_finite(), "human_bid must be finite");
        ensure!(
            hb >= f64::from(bid_min) && hb <= f64::from(bid_max),
            "human_bid ({hb}) must be within [{bid_min}, {bid_max}]"
        );
        Some(hb)
    } else {
        None
    };

    let seed = match q.get("seed") {
        Some(s) if !s.trim().is_empty() => s.trim().parse::<u64>().map_err(|e| anyhow!("seed: {e}"))?,
        _ => ChaCha8Rng::from_entropy().gen::<u64>(),
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let play = seat()?;
    let gcfg = generaling_ui_config();
    let ge = gen_eval_or_dummy(gcfg.ply3_ebm);
    let bids: Vec<i16> = (bid_min..=bid_max).collect();
    let yellow_wps = eval_generaling_bid_values(
        &ms,
        bid_min,
        bid_max,
        play.eval.as_ref(),
        ge.as_ref(),
        seed,
    )?;
    ensure!(
        yellow_wps.len() == bids.len(),
        "evaluator returned {} values for {} bid states",
        yellow_wps.len(),
        bids.len()
    );

    let (raw_bid, even_bid, clamped) = compute_bid_from_curve(&bids, &yellow_wps, target)?;
    let yellow_wp_at_even = yellow_wps[(even_bid - bid_min) as usize];

    let (settled_bid, auction) = match mode {
        "even" => (even_bid, Value::Null),
        "auction" => {
            let hb = human_bid.expect("validated human_bid");
            let (settled, human_is_yellow, tie_broken, mean) =
                settle_auction(hb, raw_bid, bid_min, bid_max, &mut rng);
            let (human_side, engine_side) = if human_is_yellow {
                ("yellow", "blue")
            } else {
                ("blue", "yellow")
            };
            (
                settled,
                json!({
                    "mode": "auction",
                    "human_bid": hb,
                    "engine_bid": raw_bid,
                    "mean": mean,
                    "settled_bid": settled,
                    "human_side": human_side,
                    "engine_side": engine_side,
                    "tie_broken": tie_broken,
                }),
            )
        }
        "eve_auction" => {
            let (settled, a_is_yellow, tie_broken, mean) =
                settle_auction(raw_bid, raw_bid, bid_min, bid_max, &mut rng);
            let (yellow_engine, blue_engine) = if a_is_yellow {
                ("a", "b")
            } else {
                ("b", "a")
            };
            (
                settled,
                json!({
                    "mode": "eve_auction",
                    "engine_a_bid": raw_bid,
                    "engine_b_bid": raw_bid,
                    "mean": mean,
                    "settled_bid": settled,
                    "yellow_engine": yellow_engine,
                    "blue_engine": blue_engine,
                    "tie_broken": tie_broken,
                }),
            )
        }
        _ => unreachable!("mode validated above"),
    };

    apply_generaling_bid_handicap(&mut ms, settled_bid);
    let b0 = board_view_for_match(&ms)?;
    let curve: Vec<Value> = bids
        .iter()
        .zip(yellow_wps.iter())
        .map(|(&b, &wp)| json!({ "bid": b, "yellow_wp": wp }))
        .collect();

    Ok(json!({
        "board_n": N,
        "bid_min": bid_min,
        "bid_max": bid_max,
        "target": target,
        "raw_bid": raw_bid,
        "even_bid": even_bid,
        "clamped": clamped,
        "yellow_wp_at_even": yellow_wp_at_even,
        "approx_horizon": ms.turn_cap == 0 || ms.turn_cap > MAX_TURNS,
        "ms": t0.elapsed().as_millis() as u64,
        "curve": curve,
        "auction": auction,
        "match_state": ms.encode_match_token()?,
        "match_json": match_state_json(&ms, reveal),
        "state": board_hex(&b0),
        "state_json": state_json(&b0, reveal),
        "money": ms.money,
    }))
}

fn handle(path: &str, q: &HashMap<String, String>) -> Result<Value> {
    let num = |k: &str| -> Result<u64> {
        q.get(k)
            .ok_or_else(|| anyhow!("missing {k}"))?
            .parse::<u64>()
            .map_err(|e| anyhow!("{k}: {e}"))
    };
    match path {
        "/last" => Ok(json!({ "id": LAST_SEAT.load(Relaxed), "board_n": N })),
        "/live" => Ok(LIVE.lock().unwrap().clone().unwrap_or(Value::Null)),
        "/spells/catalog" | "/catalog" => Ok(spell_catalog_json()),
        "/new" => new_game_from_query(q),
        "/gen_state" => handle_gen_state(q),
        "/gen_move" => handle_gen_move(q),
        "/gen_board_apply" => handle_gen_board_apply(q),
        "/gen_plan" => handle_gen_plan_or_analyze(q, true),
        "/gen_analyze" => handle_gen_plan_or_analyze(q, false),
        "/gen_bid" => handle_gen_bid(q),
        "/state" => {
            let raw = q.get("state").ok_or_else(|| anyhow!("missing state"))?;
            let real = Minions::decode_state(&unhex(raw)?)?;
            let reveal = parse_bool_param(q, "reveal", false);
            Ok(state_json(&real, reveal))
        }
        "/legal" => {
            let raw = q.get("state").ok_or_else(|| anyhow!("missing state"))?;
            let real = Minions::decode_state(&unhex(raw)?)?;
            let terminal = Minions::outcome(&real).is_terminal();
            let include_state = parse_bool_param(q, "include_state", false);
            let reveal = parse_bool_param(q, "reveal", false);
            let moves: Vec<Value> = if terminal {
                Vec::new()
            } else {
                let mut raw_moves = Minions::legal_moves(&real);
                if Minions::is_legal(&real, &MinionsMove::Resign)
                    && !raw_moves.contains(&MinionsMove::Resign)
                {
                    raw_moves.push(MinionsMove::Resign);
                }
                for at in cells(real.side_bb(real.side)) {
                    let exile = MinionsMove::Exile { at };
                    if real.can_exile_piece(at)
                        && Minions::is_legal(&real, &exile)
                        && !raw_moves.contains(&exile)
                    {
                        raw_moves.push(exile);
                    }
                }
                raw_moves
                    .iter()
                    .map(|mv| move_json(&real, mv))
                    .collect()
            };
            let offer_pending = real
                .spells
                .as_deref()
                .is_some_and(|sp| real.spells_enabled && sp.cold.offered.is_some());
            let offer_must_pick = real.spells_enabled
                && (real.phase == PHASE_SPAWN || real.spawn_locked)
                && real
                    .spells
                    .as_deref()
                    .is_some_and(|sp| sp.cold.offered.is_some_and(|p| p.has_distinct()));
            let mut resp = json!({
                "board_n": N,
                "terminal": terminal,
                "winner": real.winner,
                "side": real.side,
                "phase": real.phase,
                "turn": real.turn,
                "ply": real.ply,
                "spells_enabled": real.spells_enabled,
                "spells_wave": state_spells_wave(&real),
                "necro_pick_pending": real.necro_pick_pending,
                "offer_pending": offer_pending,
                "offer_must_pick": offer_must_pick,
                "moves": moves,
            });
            if include_state {
                if let Some(obj) = resp.as_object_mut() {
                    obj.insert("state_json".to_string(), state_json(&real, reveal));
                }
            }
            Ok(resp)
        }
        "/apply" => {
            let raw = q.get("state").ok_or_else(|| anyhow!("missing state"))?;
            let mv_raw = q.get("mv").ok_or_else(|| anyhow!("missing mv"))?;
            let real = Minions::decode_state(&unhex(raw)?)?;
            let mv = Minions::decode_move(&unhex(mv_raw)?)?;
            ensure!(Minions::is_legal(&real, &mv), "illegal move");
            let move_label = {
                let l = format_single_action_label(&real, &mv);
                if l.is_empty() {
                    "end_phase".to_string()
                } else {
                    l
                }
            };
            let next = Minions::apply(&real, &mv);
            let reveal = parse_bool_param(q, "reveal", false);
            Ok(json!({
                "board_n": N,
                "state": board_hex(&next),
                "move_label": move_label,
                "terminal": Minions::outcome(&next).is_terminal(),
                "winner": next.winner,
                "side": next.side,
                "phase": next.phase,
                "turn": next.turn,
                "ply": next.ply,
                "state_json": state_json(&next, reveal),
            }))
        }
        "/apply_seq" => {
            let raw = q.get("state").ok_or_else(|| anyhow!("missing state"))?;
            let mvs_raw = q.get("mvs").ok_or_else(|| anyhow!("missing mvs"))?;
            let mut cur = Minions::decode_state(&unhex(raw)?)?;
            let mut move_labels = Vec::new();
            for (i, tok) in mvs_raw.split(',').filter(|s| !s.is_empty()).enumerate() {
                let mv = Minions::decode_move(&unhex(tok)?)?;
                ensure!(Minions::is_legal(&cur, &mv), "illegal move at index {i}");
                let lbl = format_single_action_label(&cur, &mv);
                move_labels.push(if lbl.is_empty() {
                    "end_phase".to_string()
                } else {
                    lbl
                });
                cur = Minions::apply(&cur, &mv);
            }
            let reveal = parse_bool_param(q, "reveal", false);
            Ok(json!({
                "board_n": N,
                "state": board_hex(&cur),
                "applied": move_labels.len(),
                "move_labels": move_labels,
                "move_label": move_labels.last().cloned().unwrap_or_default(),
                "terminal": Minions::outcome(&cur).is_terminal(),
                "winner": cur.winner,
                "side": cur.side,
                "phase": cur.phase,
                "turn": cur.turn,
                "ply": cur.ply,
                "state_json": state_json(&cur, reveal),
            }))
        }
        "/plan" => {
            let raw = q.get("state").ok_or_else(|| anyhow!("missing state"))?;
            let real = Minions::decode_state(&unhex(raw)?)?;
            ensure!(
                !Minions::outcome(&real).is_terminal(),
                "position is already terminal"
            );
            ensure!(
                real.phase == PHASE_ATTACK && real.pstate.iter().all(|&p| p == 0),
                "plan requires a turn-start position"
            );
            let mut b = budget()?;
            if let Some(v) = q.get("n1").and_then(|v| v.parse::<u32>().ok()) {
                b.n1 = v.clamp(1, 65_536);
            }
            if let Some(v) = q.get("secs").and_then(|v| v.parse::<f64>().ok()) {
                if v.is_finite() {
                    b.secs = v.clamp(0.0, 60.0);
                }
            }
            if let Some(v) = q.get("inflight").and_then(|v| v.parse::<usize>().ok()) {
                b.inflight = v.clamp(1, 256);
            }
            let det_k = q
                .get("spells_det_k")
                .and_then(|v| v.parse::<usize>().ok())
                .map_or_else(spells_det_k, |k| k.clamp(1, MAX_SPELLS_DET_K));
            let use_det = parse_bool_param(q, "det", real.spells_enabled);
            let reveal = parse_bool_param(q, "reveal", false);
            let mut p = params()?;
            set_params(&mut p, q);
            let s = search_with_opts(&real, b, p, det_k, use_det)?;
            let s = s.lock().unwrap();
            LAST_SEAT.store(s.id, Relaxed);
            plan_json_with_eval_opts(&s, None, reveal)
        }
        "/config" => {
            // Set any of n1, secs (0: visits), inflight, spells_wave, spells_det_k; answer the budget.
            let mut b = budget()?;
            let mut set = false;
            if let Some(v) = q.get("n1").and_then(|v| v.parse::<u32>().ok()) {
                b.n1 = v.max(1);
                set = true;
            }
            if let Some(v) = q.get("secs").and_then(|v| v.parse::<f64>().ok()) {
                b.secs = v.max(0.0);
                set = true;
            }
            if let Some(v) = q.get("inflight").and_then(|v| v.parse::<usize>().ok()) {
                b.inflight = v.clamp(1, 256);
                set = true;
            }
            if let Some(v) = q.get("spells_wave") {
                let w = v.parse::<u8>().map_err(|e| anyhow!("spells_wave: {e}"))?;
                ensure!(
                    try_spell_mask_for_wave(w).is_some(),
                    "spells_wave must be in 0..={MAX_SPELLS_WAVE}, got {w}"
                );
                set_spells_wave(w);
            }
            if let Some(v) = q.get("spells_det_k") {
                let k = v
                    .parse::<usize>()
                    .map_err(|e| anyhow!("spells_det_k: {e}"))?;
                ensure!(
                    (1..=MAX_SPELLS_DET_K).contains(&k),
                    "spells_det_k must be in 1..={MAX_SPELLS_DET_K}, got {k}"
                );
                set_spells_det_k(k);
            }
            if q.contains_key("generaling")
                || q.contains_key("num_boards")
                || q.contains_key("ev_mode")
                || q.contains_key("split_global")
                || q.contains_key("greedy_techline")
                || q.contains_key("ply3_ebm")
                || q.contains_key("n1_stage1")
                || q.contains_key("menu_visits")
            {
                let mut gcfg = generaling_ui_config();
                if let Some(v) = q.get("generaling") {
                    gcfg.generaling = v == "1" || v.eq_ignore_ascii_case("true");
                }
                if let Some(v) = q.get("num_boards") {
                    let nb = v.parse::<u8>().map_err(|e| anyhow!("num_boards: {e}"))?;
                    ensure!(
                        (1..=(B_MAX as u8)).contains(&nb),
                        "num_boards must be in 1..={B_MAX}, got {nb}"
                    );
                    gcfg.num_boards = nb;
                }
                if let Some(v) = q.get("ev_mode") {
                    gcfg.ev_mode = match v.to_ascii_lowercase().as_str() {
                        "comonotone" => EvMode::ChainComonotone,
                        "boltzmann" => EvMode::FeasBoltzmann,
                        _ => bail!("ev_mode must be comonotone or boltzmann, got {v}"),
                    };
                }
                if let Some(v) = q.get("split_global") {
                    gcfg.split_global = v == "1" || v.eq_ignore_ascii_case("true");
                }
                if let Some(v) = q.get("greedy_techline") {
                    gcfg.greedy_techline = v == "1" || v.eq_ignore_ascii_case("true");
                }
                if let Some(v) = q.get("ply3_ebm") {
                    gcfg.ply3_ebm = v == "1" || v.eq_ignore_ascii_case("true");
                }
                if let Some(v) = q.get("n1_stage1").and_then(|v| v.parse::<u32>().ok()) {
                    gcfg.n1_stage1 = v.clamp(1, 4096);
                }
                if let Some(v) = q.get("menu_visits").and_then(|v| v.parse::<u32>().ok()) {
                    gcfg.menu_visits = v.clamp(8, 512);
                }
                set_generaling_ui_config(gcfg);
            }
            if set {
                *BUDGET.lock().unwrap() = Some(b);
            }
            if q.contains_key("reset") {
                *PARAMS.lock().unwrap() = None;
            }
            let mut p = params()?;
            if set_params(&mut p, q) {
                *PARAMS.lock().unwrap() = Some(p.clone());
            }
            let last_stats = KEPT
                .lock()
                .unwrap()
                .back()
                .cloned()
                .and_then(|s| s.lock().unwrap().t.as_ref().map(tier1_stats_json));
            Ok(config_json_with_stats(
                b,
                &p,
                &seat()?.params,
                is_configured(),
                last_stats,
            ))
        }
        "/bid" => {
            let play = seat()?;
            eval_bid(play.eval.as_ref(), q)
        }
        "/analyze" => {
            let real = Minions::decode_state(&unhex(q.get("state").map_or("", |s| s.as_str()))?)?;
            ensure!(
                !Minions::outcome(&real).is_terminal(),
                "position is already terminal"
            );
            ensure!(
                real.phase == PHASE_ATTACK && real.pstate.iter().all(|&p| p == 0),
                "analyze requires a turn-start position"
            );
            let mut b = budget()?;
            if let Some(v) = q.get("n1").and_then(|v| v.parse::<u32>().ok()) {
                b.n1 = v.max(1);
            }
            if let Some(v) = q.get("secs").and_then(|v| v.parse::<f64>().ok()) {
                if v.is_finite() {
                    b.secs = v.max(0.0);
                }
            }
            if let Some(v) = q.get("inflight").and_then(|v| v.parse::<usize>().ok()) {
                b.inflight = v.clamp(1, 256);
            }
            let det_k = q
                .get("spells_det_k")
                .and_then(|v| v.parse::<usize>().ok())
                .map_or_else(spells_det_k, |k| k.clamp(1, MAX_SPELLS_DET_K));
            let use_det = parse_bool_param(q, "det", real.spells_enabled);
            let mut p = params()?;
            set_params(&mut p, q);
            let s = search_with_opts(&real, b, p, det_k, use_det)?;
            let s = s.lock().unwrap();
            Ok(summary(&s))
        }
        "/search" => Ok(summary(&find(num("id")?)?.lock().unwrap())),
        "/deep/list" => deep_list(),
        "/deep" => {
            let s = deep_search(num("i")? as usize)?;
            let s = s.lock().unwrap();
            Ok(summary(&s))
        }
        "/t1" => t1_node_opts(
            &find(num("id")?)?.lock().unwrap(),
            num("t")? as u32,
            num("k").map_or(u32::MAX, |k| k.min(u64::from(u32::MAX)) as u32),
            parse_bool_param(q, "reveal", false),
        ),
        "/t1/curves" => {
            let s = find(num("id")?)?;
            let s = s.lock().unwrap();
            let t = s.t.as_ref().ok_or_else(|| anyhow!("no tier-1 search"))?;
            let tn = q
                .get("t")
                .map_or(Ok(0u32), |v| v.parse::<u32>().map_err(|e| anyhow!("t: {e}")))?;
            t1_curves_from_tier1(t, tn, s.chosen)
        }
        "/lat" => lat_node(
            &mut find(num("id")?)?.lock().unwrap(),
            num("t")? as u32,
            num("node")? as u32,
        ),
        _ => bail!("unknown path {path}"),
    }
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hex_val = |c: u8| match c {
                b'0'..=b'9' => Some(c - b'0'),
                b'a'..=b'f' => Some(c - b'a' + 10),
                b'A'..=b'F' => Some(c - b'A' + 10),
                _ => None,
            };
            if let (Some(hi), Some(lo)) = (hex_val(b[i + 1]), hex_val(b[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        } else if b[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_query(query: &str) -> HashMap<String, String> {
    query
        .split('&')
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (percent_decode(k), percent_decode(v)))
        .collect()
}

const MAX_HTTP_BODY_BYTES: usize = 4 * 1024 * 1024;

fn read_chunked_body<R: BufRead>(r: &mut R) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = r.read_line(&mut size_line)?;
        if n == 0 {
            break;
        }
        let hex_part = size_line.trim().split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|e| anyhow!("invalid chunk size {hex_part:?}: {e}"))?;
        if chunk_len == 0 {
            loop {
                let mut trail = String::new();
                match r.read_line(&mut trail) {
                    Ok(0) | Err(_) => break,
                    Ok(_) if trail == "\r\n" || trail == "\n" => break,
                    Ok(_) => {}
                }
            }
            break;
        }
        ensure!(
            out.len().saturating_add(chunk_len) <= MAX_HTTP_BODY_BYTES,
            "HTTP request body exceeds limit"
        );
        let start = out.len();
        out.resize(start + chunk_len, 0);
        r.read_exact(&mut out[start..])?;
        let mut crlf = String::new();
        let _ = r.read_line(&mut crlf);
    }
    Ok(out)
}

fn merge_json_body_into_query(body: &[u8], q: &mut HashMap<String, String>) -> Result<()> {
    let text = from_utf8(body).map_err(|e| anyhow!("invalid UTF-8 body: {e}"))?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let val: Value = json_from_str(trimmed).map_err(|e| anyhow!("invalid JSON body: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| anyhow!("JSON body must be a JSON object"))?;
    for (k, v) in obj {
        match v {
            Value::Null => {}
            Value::String(s) => {
                q.insert(k.clone(), s.clone());
            }
            Value::Bool(b) => {
                q.insert(k.clone(), if *b { "1" } else { "0" }.to_string());
            }
            Value::Number(n) => {
                q.insert(k.clone(), n.to_string());
            }
            Value::Array(arr) => {
                let mut parts = Vec::with_capacity(arr.len());
                for item in arr {
                    match item {
                        Value::String(s) => parts.push(s.clone()),
                        Value::Number(n) => parts.push(n.to_string()),
                        Value::Bool(b) => {
                            parts.push(if *b { "1" } else { "0" }.to_string());
                        }
                        _ => {}
                    }
                }
                q.insert(k.clone(), parts.join(","));
            }
            Value::Object(_) => {
                q.insert(k.clone(), v.to_string());
            }
        }
    }
    Ok(())
}

fn respond(mut s: TcpStream, status: &str, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(body);
}

fn respond_cors_preflight(mut s: TcpStream) {
    let head = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    let _ = s.write_all(head.as_bytes());
}

fn serve_one(s: TcpStream) {
    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
    let mut r = BufReader::new(match s.try_clone() {
        Ok(c) => c,
        Err(_) => return,
    });
    let mut line = String::new();
    if r.read_line(&mut line).is_err() {
        return;
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let target = parts.next().unwrap_or("/");

    let mut content_length: Option<usize> = None;
    let mut content_type = String::new();
    let mut is_chunked = false;
    loop {
        let mut h = String::new();
        match r.read_line(&mut h) {
            Ok(0) | Err(_) => break,
            Ok(_) if h == "\r\n" || h == "\n" => break,
            Ok(_) => {
                if let Some((k, v)) = h.split_once(':') {
                    let key = k.trim().to_ascii_lowercase();
                    let val = v.trim();
                    if key == "content-length" {
                        content_length = val.parse::<usize>().ok();
                    } else if key == "content-type" {
                        content_type = val.to_ascii_lowercase();
                    } else if key == "transfer-encoding"
                        && val.to_ascii_lowercase().contains("chunked")
                    {
                        is_chunked = true;
                    }
                }
            }
        }
    }

    if method.eq_ignore_ascii_case("OPTIONS") {
        respond_cors_preflight(s);
        return;
    }

    let target = target.strip_prefix("/latapi").unwrap_or(target);
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let mut q = parse_query(query);

    if method.eq_ignore_ascii_case("POST") {
        let body_res: Result<Vec<u8>> = if is_chunked {
            read_chunked_body(&mut r)
        } else if let Some(len) = content_length {
            if len > MAX_HTTP_BODY_BYTES {
                Err(anyhow!("HTTP request body exceeds limit"))
            } else {
                let mut buf = vec![0u8; len];
                r.read_exact(&mut buf)
                    .map(|_| buf)
                    .map_err(|e| anyhow!("failed reading POST body: {e}"))
            }
        } else {
            Ok(Vec::new())
        };
        let body = match body_res {
            Ok(b) => b,
            Err(e) => {
                respond(
                    s,
                    "400 Bad Request",
                    &to_vec(&json!({ "error": e.to_string() })).unwrap_or_default(),
                );
                return;
            }
        };
        if !body.is_empty() {
            let parse_res = if content_type.contains("application/x-www-form-urlencoded") {
                from_utf8(&body)
                    .map_err(|e| anyhow!("invalid UTF-8 body: {e}"))
                    .map(|text| {
                        for (k, v) in parse_query(text) {
                            q.insert(k, v);
                        }
                    })
            } else {
                merge_json_body_into_query(&body, &mut q)
            };
            if let Err(e) = parse_res {
                respond(
                    s,
                    "400 Bad Request",
                    &to_vec(&json!({ "error": e.to_string() })).unwrap_or_default(),
                );
                return;
            }
        }
    }

    match handle(path, &q) {
        Ok(v) => respond(s, "200 OK", &to_vec(&v).unwrap_or_default()),
        Err(e) => respond(
            s,
            "400 Bad Request",
            &to_vec(&json!({ "error": e.to_string() })).unwrap_or_default(),
        ),
    }
}

/// Serve the panel's JSON on `addr` (blocks; run it on its own thread).
pub fn serve_http(addr: &str) -> Result<()> {
    let listener = TcpListener::bind(addr)?;
    eprintln!("lattice panel: http on {addr}");
    for s in listener.incoming() {
        let Ok(s) = s else { continue };
        thread_spawn(move || serve_one(s));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) struct DummyEval;

    impl LatticeEval for DummyEval {
        fn both(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let exps = reqs
                .iter()
                .map(|r| ExpandOut {
                    logits: (0..r.slots.len()).map(|i| -(i as f32) * 0.1).collect(),
                    values: vec![0.55; r.slots.len()],
                    value: 0.52,
                    energy: 0.75,
                    trunk: None,
                })
                .collect();
            let vals = states
                .iter()
                .enumerate()
                .map(|(i, _)| ValueOut {
                    v: 0.4 + (i % 5) as f32 * 0.05,
                    trunk: None,
                })
                .collect();
            Ok((exps, vals))
        }
    }

    struct MoneyBidEval {
        center: f32,
        slope: f32,
        calls: AtomicUsize,
        last_trunks: Mutex<Vec<bool>>,
    }

    impl MoneyBidEval {
        fn new(center: f32, slope: f32) -> Self {
            Self {
                center,
                slope,
                calls: AtomicUsize::new(0),
                last_trunks: Mutex::new(Vec::new()),
            }
        }
    }

    impl Default for MoneyBidEval {
        fn default() -> Self {
            Self::new(3.4, 0.04)
        }
    }

    impl LatticeEval for MoneyBidEval {
        fn both(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let exps = reqs
                .iter()
                .map(|r| ExpandOut {
                    logits: (0..r.slots.len()).map(|i| -(i as f32) * 0.1).collect(),
                    values: vec![0.55; r.slots.len()],
                    value: 0.52,
                    energy: 0.75,
                    trunk: None,
                })
                .collect();
            let vals = states
                .iter()
                .map(|s| {
                    let diff = s.base.money[1] as f32 - s.base.money[0] as f32;
                    let v = (0.5 + self.slope * (self.center - diff)).clamp(0.02, 0.98);
                    ValueOut { v, trunk: None }
                })
                .collect();
            Ok((exps, vals))
        }

        fn submit_with_trunks(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
            state_trunks: &[bool],
        ) -> Result<Pending> {
            self.calls.fetch_add(1, Relaxed);
            *self.last_trunks.lock().unwrap() = state_trunks.to_vec();
            Ok(Pending::ready(self.both(reqs, states)))
        }
    }

    struct NanBidEval;

    impl LatticeEval for NanBidEval {
        fn both(
            &self,
            _reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let vals = states
                .iter()
                .enumerate()
                .map(|(i, _)| ValueOut {
                    v: if i == 3 { f32::NAN } else { 0.5 },
                    trunk: None,
                })
                .collect();
            Ok((Vec::new(), vals))
        }
    }

    #[test]
    fn bid_curve_interpolation_clamping_wiggle_and_nan() {
        // Exact downward crossing interpolation.
        let bids = [-2, -1, 0, 1, 2];
        let vals = [0.75, 0.65, 0.56, 0.46, 0.35];
        let (raw, even, clamped) = compute_bid_from_curve(&bids, &vals, 0.5).unwrap();
        assert!((raw - 0.6).abs() < 1e-5, "got raw={raw}");
        assert_eq!(even, 1);
        assert_eq!(clamped, None);

        // Exact hit on target at bids[1] with downward step after.
        let vals_exact = [0.70, 0.50, 0.40, 0.30, 0.20];
        let (raw, even, clamped) = compute_bid_from_curve(&bids, &vals_exact, 0.5).unwrap();
        assert!((raw - (-1.0)).abs() < 1e-6);
        assert_eq!(even, -1);
        assert_eq!(clamped, None);

        // Multiple downward crossings from NN wiggle -> picks median crossing index.
        let bids_w = [-3, -2, -1, 0, 1, 2, 3];
        let vals_w = [0.60, 0.48, 0.54, 0.44, 0.52, 0.40, 0.30];
        // Crossings at indices 0, 2, 4 -> median index is 2 (bids -1..0, 0.54 -> 0.44 => -0.6).
        let (raw, even, clamped) = compute_bid_from_curve(&bids_w, &vals_w, 0.5).unwrap();
        assert!((raw - (-0.6)).abs() < 1e-5, "got raw={raw}");
        assert_eq!(even, -1);
        assert_eq!(clamped, None);

        // Low-end wiggle (v[0] < target, then rises above and crosses downward) must NOT clamp to "min".
        // 0.625 and 0.375 are exact binary floats -> raw_bid = -0.5 exactly -> rounds to -1.
        let vals_edge_wiggle = [0.48, 0.625, 0.375, 0.30, 0.20];
        let (raw, even, clamped) = compute_bid_from_curve(&bids, &vals_edge_wiggle, 0.5).unwrap();
        assert!((raw - (-0.5)).abs() < 1e-12, "got raw={raw}");
        assert_eq!(even, -1);
        assert_eq!(clamped, None);

        // All < target -> clamp to "min".
        let vals_low = [0.45, 0.40, 0.35, 0.30, 0.25];
        let (raw, even, clamped) = compute_bid_from_curve(&bids, &vals_low, 0.5).unwrap();
        assert_eq!(raw, -2.0);
        assert_eq!(even, -2);
        assert_eq!(clamped, Some("min"));

        // All >= target -> clamp to "max".
        let vals_high = [0.80, 0.70, 0.60, 0.55, 0.50];
        let (raw, even, clamped) = compute_bid_from_curve(&bids, &vals_high, 0.5).unwrap();
        assert_eq!(raw, 2.0);
        assert_eq!(even, 2);
        assert_eq!(clamped, Some("max"));

        // Zero downward crossings with mixed values (upward-only) -> argmin |v[i] - target|.
        let vals_up = [0.20, 0.48, 0.65, 0.75, 0.90];
        let (raw, even, clamped) = compute_bid_from_curve(&bids, &vals_up, 0.5).unwrap();
        assert_eq!(raw, -1.0);
        assert_eq!(even, -1);
        assert_eq!(clamped, None);

        // Single-element range works cleanly.
        let (raw, even, clamped) = compute_bid_from_curve(&[4], &[0.42], 0.5).unwrap();
        assert_eq!((raw, even, clamped), (4.0, 4, Some("min")));
        let (raw, even, clamped) = compute_bid_from_curve(&[4], &[0.58], 0.5).unwrap();
        assert_eq!((raw, even, clamped), (4.0, 4, Some("max")));

        // Non-finite values rejected.
        assert!(compute_bid_from_curve(&bids, &[0.6, f32::NAN, 0.5, 0.4, 0.3], 0.5).is_err());
        assert!(compute_bid_from_curve(&bids, &[0.6, f32::INFINITY, 0.5, 0.4, 0.3], 0.5).is_err());
        assert!(compute_bid_from_curve(&bids, &[0.6, 0.5, 0.4, 0.3, f32::NEG_INFINITY], 0.5).is_err());
        assert!(compute_bid_from_curve(&[], &[], 0.5).is_err());
    }

    #[test]
    fn bid_settle_auction_rounding_frequencies_ties_and_clamping() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let n = 10_000usize;

        // Higher bidder (a_bid > b_bid) always gets Yellow; mean = 3.7 rounds up ~70% to 4.
        let mut up_count = 0usize;
        for _ in 0..n {
            let (settled, a_yellow, tie, mean) = settle_auction(4.0, 3.4, BID_MIN, BID_MAX, &mut rng);
            assert!(a_yellow);
            assert!(!tie);
            assert!((mean - 3.7).abs() < 1e-12);
            assert!(settled == 3 || settled == 4);
            if settled == 4 {
                up_count += 1;
            }
        }
        let up_rate = up_count as f64 / n as f64;
        assert!(
            (up_rate - 0.70).abs() < 0.025,
            "expected ~0.70 round-up rate for mean=3.7, got {up_rate}"
        );

        // Lower bidder (a_bid < b_bid) takes Blue; negative mean = -2.3 rounds up to -2 ~70% of the time.
        let mut neg_up = 0usize;
        for _ in 0..n {
            let (settled, a_yellow, tie, mean) =
                settle_auction(-3.0, -1.6, BID_MIN, BID_MAX, &mut rng);
            assert!(!a_yellow);
            assert!(!tie);
            assert!((mean - (-2.3)).abs() < 1e-12);
            assert!(settled == -3 || settled == -2);
            if settled == -2 {
                neg_up += 1;
            }
        }
        let neg_up_rate = neg_up as f64 / n as f64;
        assert!(
            (neg_up_rate - 0.70).abs() < 0.025,
            "expected ~0.70 round-up rate for mean=-2.3, got {neg_up_rate}"
        );

        // Exact tie (and near-tie within 1e-6) uses fair 50/50 coin flip.
        let mut a_yellow_ties = 0usize;
        for _ in 0..n {
            let (settled, a_yellow, tie, mean) =
                settle_auction(2.0, 2.0 + 5e-7, BID_MIN, BID_MAX, &mut rng);
            assert!(tie);
            assert!((mean - 2.0).abs() < 1e-6);
            assert!(settled == 2 || settled == 3);
            if a_yellow {
                a_yellow_ties += 1;
            }
        }
        let tie_rate = a_yellow_ties as f64 / n as f64;
        assert!(
            (tie_rate - 0.50).abs() < 0.025,
            "expected ~0.50 tie-break rate, got {tie_rate}"
        );

        // Clamping to [min, max].
        let mut rng_clamp = ChaCha8Rng::seed_from_u64(7);
        let (lo, _, _, _) = settle_auction(-10.0, -8.0, BID_MIN, BID_MAX, &mut rng_clamp);
        assert_eq!(lo, BID_MIN);
        let (hi, _, _, _) = settle_auction(15.0, 12.0, BID_MIN, BID_MAX, &mut rng_clamp);
        assert_eq!(hi, BID_MAX);
    }

    #[test]
    fn bid_eval_modes_custom_map_horizon_and_validation() {
        let eval = MoneyBidEval::default();
        let def = MinionsState::default();
        let def_hex = board_hex(&def);

        // 1. Default mode ("even"): single batched call, trunks all false, raw_bid ~ 3.4, even_bid = 3.
        let even_res = eval_bid(
            &eval,
            &HashMap::from([("state".to_string(), def_hex.clone())]),
        )
        .unwrap();
        assert_eq!(eval.calls.load(Relaxed), 1);
        assert_eq!(*eval.last_trunks.lock().unwrap(), vec![false; 16]);
        assert_eq!(even_res["board_n"], json!(N));
        assert_eq!(even_res["bid_min"], json!(BID_MIN));
        assert_eq!(even_res["bid_max"], json!(BID_MAX));
        assert_eq!(even_res["target"], json!(0.5));
        assert!((even_res["raw_bid"].as_f64().unwrap() - 3.4).abs() < 1e-4);
        assert_eq!(even_res["even_bid"], json!(3));
        assert!(even_res["clamped"].is_null());
        assert_eq!(even_res["approx_horizon"], json!(false));
        assert_eq!(even_res["money"], json!([0, 3]));
        assert!(even_res["auction"].is_null());
        assert_eq!(even_res["curve"].as_array().unwrap().len(), 16);
        let decoded_even =
            Minions::decode_state(&unhex(even_res["state"].as_str().unwrap()).unwrap()).unwrap();
        assert_eq!(decoded_even, def.with_starting_bid(3));

        // 2. Auction mode (auto-inferred from human_bid): human wins Yellow (4.0 > 3.4), deterministic with seed.
        let auc_win_params = HashMap::from([
            ("state".to_string(), def_hex.clone()),
            ("human_bid".to_string(), "4.0".to_string()),
            ("seed".to_string(), "12345".to_string()),
        ]);
        let auc_win = eval_bid(&eval, &auc_win_params).unwrap();
        let auc_win_repeat = eval_bid(&eval, &auc_win_params).unwrap();
        assert_eq!(auc_win["auction"], auc_win_repeat["auction"]);
        assert_eq!(auc_win["state"], auc_win_repeat["state"]);
        assert_eq!(auc_win["auction"]["mode"], json!("auction"));
        assert_eq!(auc_win["auction"]["human_side"], json!("yellow"));
        assert_eq!(auc_win["auction"]["engine_side"], json!("blue"));
        assert_eq!(auc_win["auction"]["tie_broken"], json!(false));
        assert!((auc_win["auction"]["mean"].as_f64().unwrap() - 3.7).abs() < 1e-4);
        let settled_win = auc_win["auction"]["settled_bid"].as_i64().unwrap() as i16;
        assert!(settled_win == 3 || settled_win == 4);
        let decoded_auc =
            Minions::decode_state(&unhex(auc_win["state"].as_str().unwrap()).unwrap()).unwrap();
        assert_eq!(decoded_auc, def.with_starting_bid(settled_win));
        assert_eq!(auc_win["money"], json!(decoded_auc.money));

        // 3. Auction mode: human loses (1.5 < 3.4) -> human plays Blue, engine plays Yellow.
        let auc_lose = eval_bid(
            &eval,
            &HashMap::from([
                ("state".to_string(), def_hex.clone()),
                ("mode".to_string(), "auction".to_string()),
                ("human_bid".to_string(), "1.5".to_string()),
                ("seed".to_string(), "99".to_string()),
            ]),
        )
        .unwrap();
        assert_eq!(auc_lose["auction"]["human_side"], json!("blue"));
        assert_eq!(auc_lose["auction"]["engine_side"], json!("yellow"));
        assert_eq!(auc_lose["auction"]["tie_broken"], json!(false));

        // 4. Auction mode: exact tie (human_bid == raw_bid) -> tie_broken = true.
        let exact_raw = format!("{:.9}", even_res["raw_bid"].as_f64().unwrap());
        let auc_tie = eval_bid(
            &eval,
            &HashMap::from([
                ("state".to_string(), def_hex.clone()),
                ("mode".to_string(), "auction".to_string()),
                ("human_bid".to_string(), exact_raw),
                ("seed".to_string(), "7".to_string()),
            ]),
        )
        .unwrap();
        assert_eq!(auc_tie["auction"]["tie_broken"], json!(true));

        // 5. EvE auction mode.
        let eve = eval_bid(
            &eval,
            &HashMap::from([
                ("state".to_string(), def_hex.clone()),
                ("mode".to_string(), "eve_auction".to_string()),
                ("seed".to_string(), "77".to_string()),
            ]),
        )
        .unwrap();
        assert_eq!(eve["auction"]["mode"], json!("eve_auction"));
        assert_eq!(eve["auction"]["engine_a_bid"], eve["raw_bid"]);
        assert_eq!(eve["auction"]["engine_b_bid"], eve["raw_bid"]);
        assert_eq!(eve["auction"]["tie_broken"], json!(true));
        let ye = eve["auction"]["yellow_engine"].as_str().unwrap();
        let be = eve["auction"]["blue_engine"].as_str().unwrap();
        assert!((ye == "a" && be == "b") || (ye == "b" && be == "a"));
        let settled_eve = eve["auction"]["settled_bid"].as_i64().unwrap() as i16;
        let decoded_eve =
            Minions::decode_state(&unhex(eve["state"].as_str().unwrap()).unwrap()).unwrap();
        assert_eq!(decoded_eve, def.with_starting_bid(settled_eve));

        // 6. Custom map + water + turn_cap=0 (approx_horizon=true) and negative settled bid.
        let neg_eval = MoneyBidEval::new(-2.4, 0.04);
        let custom_gy = bit(idx(0, 5)) | bit(idx(3, 4)) | bit(idx(5, 0));
        let custom_water = bit(idx(0, 6)) | bit(idx(6, 0));
        let custom = MinionsState::with_map(custom_gy, custom_water).with_turn_cap(0);
        let custom_res = eval_bid(
            &neg_eval,
            &HashMap::from([("state".to_string(), board_hex(&custom))]),
        )
        .unwrap();
        assert_eq!(custom_res["approx_horizon"], json!(true));
        assert_eq!(custom_res["even_bid"], json!(-2));
        assert_eq!(custom_res["money"], json!([2, 0]));
        let decoded_custom =
            Minions::decode_state(&unhex(custom_res["state"].as_str().unwrap()).unwrap()).unwrap();
        assert_eq!(decoded_custom.graveyards, custom_gy);
        assert_eq!(decoded_custom.water, custom_water);
        assert_eq!(decoded_custom.turn_cap, 0);
        assert_eq!(decoded_custom.money, [2, 0]);
        assert_eq!(decoded_custom.nw_hist, [2; ADJ_WINDOW]);

        // turn_cap > MAX_TURNS also sets approx_horizon = true.
        let high_cap = MinionsState::default().with_turn_cap(MAX_TURNS + 10);
        let high_cap_res = eval_bid(
            &eval,
            &HashMap::from([("state".to_string(), board_hex(&high_cap))]),
        )
        .unwrap();
        assert_eq!(high_cap_res["approx_horizon"], json!(true));

        // 7. Clamped curves ("min" and "max") and custom target override.
        let eval_min = MoneyBidEval::new(-30.0, 0.04);
        let res_min = eval_bid(
            &eval_min,
            &HashMap::from([("state".to_string(), def_hex.clone())]),
        )
        .unwrap();
        assert_eq!(res_min["clamped"], json!("min"));
        assert_eq!(res_min["even_bid"], json!(BID_MIN));

        let eval_max = MoneyBidEval::new(30.0, 0.04);
        let res_max = eval_bid(
            &eval_max,
            &HashMap::from([("state".to_string(), def_hex.clone())]),
        )
        .unwrap();
        assert_eq!(res_max["clamped"], json!("max"));
        assert_eq!(res_max["even_bid"], json!(BID_MAX));

        // Target clamped to [0.05, 0.95].
        let res_target = eval_bid(
            &eval,
            &HashMap::from([
                ("state".to_string(), def_hex.clone()),
                ("target".to_string(), "0.01".to_string()),
            ]),
        )
        .unwrap();
        assert!((res_target["target"].as_f64().unwrap() - 0.05).abs() < 1e-6);

        // 8. Validation errors.
        assert!(eval_bid(&eval, &HashMap::new()).is_err());
        assert!(eval_bid(&eval, &HashMap::from([("state".to_string(), "deadbeef".to_string())])).is_err());

        let mut bad_term = def.clone();
        bad_term.winner = 1;
        assert!(eval_bid(&eval, &HashMap::from([("state".to_string(), board_hex(&bad_term))])).is_err());

        let mut bad_turn = def.clone();
        bad_turn.turn = 1;
        assert!(eval_bid(&eval, &HashMap::from([("state".to_string(), board_hex(&bad_turn))])).is_err());

        let mut bad_side = def.clone();
        bad_side.side = 1;
        assert!(eval_bid(&eval, &HashMap::from([("state".to_string(), board_hex(&bad_side))])).is_err());

        let mut bad_ply = def.clone();
        bad_ply.ply = 1;
        assert!(eval_bid(&eval, &HashMap::from([("state".to_string(), board_hex(&bad_ply))])).is_err());

        let mut bad_phase = def.clone();
        bad_phase.phase = PHASE_SPAWN;
        assert!(eval_bid(&eval, &HashMap::from([("state".to_string(), board_hex(&bad_phase))])).is_err());

        let mut bad_pstate = def.clone();
        bad_pstate.pstate[0] = 1;
        assert!(eval_bid(&eval, &HashMap::from([("state".to_string(), board_hex(&bad_pstate))])).is_err());

        // Bad query parameters.
        assert!(eval_bid(
            &eval,
            &HashMap::from([
                ("state".to_string(), def_hex.clone()),
                ("min".to_string(), "5".to_string()),
                ("max".to_string(), "2".to_string()),
            ]),
        )
        .is_err());
        assert!(eval_bid(
            &eval,
            &HashMap::from([
                ("state".to_string(), def_hex.clone()),
                ("mode".to_string(), "bogus".to_string()),
            ]),
        )
        .is_err());
        assert!(eval_bid(
            &eval,
            &HashMap::from([
                ("state".to_string(), def_hex.clone()),
                ("mode".to_string(), "auction".to_string()),
            ]),
        )
        .is_err());
        assert!(eval_bid(
            &eval,
            &HashMap::from([
                ("state".to_string(), def_hex.clone()),
                ("mode".to_string(), "auction".to_string()),
                ("human_bid".to_string(), "11.0".to_string()),
            ]),
        )
        .is_err());
        assert!(eval_bid(
            &eval,
            &HashMap::from([
                ("state".to_string(), def_hex.clone()),
                ("mode".to_string(), "auction".to_string()),
                ("human_bid".to_string(), "NaN".to_string()),
            ]),
        )
        .is_err());
        assert!(eval_bid(
            &eval,
            &HashMap::from([
                ("state".to_string(), def_hex.clone()),
                ("target".to_string(), "NaN".to_string()),
            ]),
        )
        .is_err());

        // NaN from evaluator is rejected cleanly.
        assert!(eval_bid(
            &NanBidEval,
            &HashMap::from([("state".to_string(), def_hex)]),
        )
        .is_err());
    }

    #[test]
    fn bid_config_metadata_and_no_store_header() {
        let p = T1Params::default();
        let b = Budget {
            n1: 64,
            secs: 0.0,
            inflight: 4,
        };
        let cfg = config_json(b, &p, &p, true);
        assert_eq!(cfg["board_n"], json!(N));
        assert_eq!(cfg["can_bid"], json!(true));
        assert_eq!(cfg["bid_min"], json!(BID_MIN));
        assert_eq!(cfg["bid_max"], json!(BID_MAX));
        assert_eq!(cfg["bid_target"], json!(0.5));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread_spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            respond(stream, "200 OK", b"{\"ok\":true}");
        });
        let mut client = TcpStream::connect(addr).unwrap();
        let mut raw = String::new();
        client.read_to_string(&mut raw).unwrap();
        handle.join().unwrap();
        assert!(
            raw.contains("Cache-Control: no-store\r\n"),
            "missing Cache-Control header in response: {raw:?}"
        );
    }

    #[test]
    fn percent_decode_and_query_parsing() {
        assert_eq!(percent_decode("1%2C2%2c3"), "1,2,3");
        assert_eq!(percent_decode("hello+world%21"), "hello world!");
        assert_eq!(percent_decode("Zc0%E2%86%92d1"), "Zc0→d1");
        assert_eq!(percent_decode("bad%ZZ%2"), "bad%ZZ%2");

        let q = parse_query("id=42&state=0a%2Cb1&label=a+b%2fc");
        assert_eq!(q.get("id").map(String::as_str), Some("42"));
        assert_eq!(q.get("state").map(String::as_str), Some("0a,b1"));
        assert_eq!(q.get("label").map(String::as_str), Some("a b/c"));
    }

    #[test]
    fn curve_checkpoint_sampling_properties() {
        assert!(sample_checkpoints(0, 64).is_empty());
        assert_eq!(sample_checkpoints(1, 64), vec![1]);
        assert_eq!(sample_checkpoints(5, 64), vec![1, 2, 3, 4, 5]);

        let exact64 = sample_checkpoints(64, 64);
        assert_eq!(exact64.len(), 64);
        assert_eq!(exact64[0], 1);
        assert_eq!(exact64[63], 64);

        for total in [65u32, 128, 801, 32_000] {
            let xs = sample_checkpoints(total, 64);
            assert_eq!(xs.len(), 64);
            assert_eq!(*xs.first().unwrap(), 1);
            assert_eq!(*xs.last().unwrap(), total);
            for w in xs.windows(2) {
                assert!(w[0] < w[1], "not strictly monotonic at total={total}: {xs:?}");
            }
        }
    }

    #[test]
    fn t1_q_null_before_visit_curves_and_taken_vs_dead() {
        let real = Minions::initial_state();
        let start = StepState::begin(&real, 7);
        let mut params = T1Params::default();
        params.pw_c = 4.0;
        params.t2_take = true;
        let mut t = Tier1::new(start, params.clone());
        let eval = DummyEval;
        t.run_inflight(&eval, 28, 4).unwrap();
        let chosen = t.best_child();
        assert!(chosen.is_some());
        assert!(!t.nodes[0].children.is_empty());

        let first_child = t.nodes[0].children[0];
        let first_sink = t.nodes[first_child as usize].sink;
        t.lattice_mut(0).feed_energy(first_sink, 1.75);

        let mut s = Search {
            id: 99,
            n1: 28,
            ms: 5,
            real,
            t: Some(t),
            params,
            chosen,
            kill: None,
            deep: None,
            det_k: 1,
            det_chosen: None,
            det_value: None,
            det_candidates: None,
            stage1_steps: None,
            stage1_gen_v: None,
            refuted_dead: Mutex::new(HashMap::new()),
        };

        let sum = summary(&s);
        assert_eq!(sum["board_n"], json!(N));
        let last = handle("/last", &HashMap::new()).unwrap();
        assert_eq!(last["board_n"], json!(N));

        // Before `first_child` was ever visited (`k = 0`, while root visit 0 is its own eval),
        // `t1_node` on `first_child` has `n == 0` and must return `q: null`, NOT `nd.q()`.
        let child_first_g = s.t.as_ref().unwrap().nodes[first_child as usize].log[0].0;
        assert!(child_first_g >= 1);
        let before = t1_node(&s, first_child, child_first_g - 1).unwrap();
        assert_eq!(before["n"], json!(0));
        assert!(before["q"].is_null(), "expected null q at n=0, got {before}");
        assert!(before["mean"].is_null());

        // Root `t1_node` exposes `board_n` and `lattice.{taken, dead}` without conflating taken sinks as dead,
        // and caches `refuted_dead` per `tn` across `?k=K` slider queries.
        assert!(s.refuted_dead.lock().unwrap().get(&0).is_none());
        let root_t1 = t1_node(&s, 0, u32::MAX).unwrap();
        assert_eq!(root_t1["board_n"], json!(N));
        let lat_summary = &root_t1["lattice"];
        let taken_cnt = lat_summary["taken"].as_u64().unwrap();
        let dead_cnt = lat_summary["dead"].as_u64().unwrap();
        assert!(taken_cnt > 0, "expected taken sinks under t2_take=true");
        assert_eq!(dead_cnt, 0, "taken sinks must not be counted as refuted dead");
        assert_eq!(s.refuted_dead.lock().unwrap().get(&0).copied(), Some(dead_cnt));
        let slider_t1 = t1_node(&s, 0, 5).unwrap();
        assert_eq!(slider_t1["lattice"]["dead"].as_u64(), Some(dead_cnt));

        // Convergence curves match final state and report null before child discovery.
        let curves = t1_curves_from_tier1(s.t.as_ref().unwrap(), 0, s.chosen).unwrap();
        let xs = curves["xs"].as_array().unwrap();
        let node_q = curves["node_q"].as_array().unwrap();
        assert_eq!(xs.len(), node_q.len());
        assert_eq!(xs.first().and_then(Value::as_u64), Some(1));
        assert_eq!(
            xs.last().and_then(Value::as_u64),
            Some(u64::from(s.t.as_ref().unwrap().nodes[0].n))
        );
        let curve_kids = curves["children"].as_array().unwrap();
        assert!(!curve_kids.is_empty());
        for ck in curve_kids {
            let ns = ck["n"].as_array().unwrap();
            let qs = ck["q"].as_array().unwrap();
            assert_eq!(ns.len(), xs.len());
            assert_eq!(qs.len(), xs.len());
            // At x=1 (root's own initial value at g=0), no child has visits yet.
            assert_eq!(ns[0].as_u64(), Some(0));
            assert!(qs[0].is_null());
            assert_eq!(ns.last(), Some(&ck["total_n"]));
            assert_eq!(qs.last(), Some(&ck["final_q"]));
        }

        // `lat_node` on the taken sink preserves `kind: "sink"`, sets `taken: true`, and exposes `energy` & `ret_n`.
        let sink_json = lat_node(&mut s, 0, first_sink).unwrap();
        assert_eq!(sink_json["kind"], json!("sink"));
        assert_eq!(sink_json["taken"], json!(true));
        assert!((sink_json["energy"].as_f64().unwrap() - 1.75).abs() < 1e-5);
        assert!(sink_json["ret_n"].as_u64().is_some());

        // `lat_node` on root is inner/untaken, and an expanded inner node exposes `own_v`
        // (note: Turn 0's all-forced Stage::Fates root may be CPU auto-stepped without GPU expand).
        let root_lat = lat_node(&mut s, 0, 0).unwrap();
        assert_eq!(root_lat["kind"], json!("inner"));
        assert_eq!(root_lat["taken"], json!(false));
        let exp_id = {
            let l = s.t.as_ref().unwrap().lattice(0);
            (0..l.nodes.len() as u32)
                .find(|&i| l.nodes[i as usize].kind == Kind::Inner && l.nodes[i as usize].expanded)
                .expect("at least one expanded inner lattice node")
        };
        let exp_lat = lat_node(&mut s, 0, exp_id).unwrap();
        assert!(exp_lat["own_v"].as_f64().is_some());

        // Find a parent in the lattice that links directly to `first_sink` and check its `LatKid` flags.
        let parent_id = {
            let l = s.t.as_ref().unwrap().lattice(0);
            (0..l.nodes.len() as u32)
                .find(|&i| l.nodes[i as usize].kids.iter().any(|k| k.node == first_sink))
                .expect("parent of taken sink")
        };
        let parent_lat = lat_node(&mut s, 0, parent_id).unwrap();
        let sink_kid = parent_lat["kids"]
            .as_array()
            .unwrap()
            .iter()
            .find(|k| k["child"] == json!(first_sink))
            .expect("kid pointing to taken sink");
        assert_eq!(sink_kid["taken"], json!(true));
        assert_eq!(sink_kid["dead"], json!(false));

        // `plan_json` on normal Tier-1 search produces valid structured actions and matching `post_board`.
        let planned = plan_json(&s).unwrap();
        assert_eq!(planned["board_n"], json!(N));
        assert!(planned["actions"].as_array().map_or(false, |a| !a.is_empty()));
        assert!(planned["post_board"].as_str().is_some());
        assert!(planned["candidates"].as_array().map_or(false, |c| !c.is_empty()));

        // Replay `actions` via `/legal` and `/apply` to verify exact wire parity.
        let mut cur_hex = board_hex(&s.real);
        for act in planned["actions"].as_array().unwrap() {
            let mv_hex = act["mv_hex"].as_str().unwrap();
            let legal_res = handle(
                "/legal",
                &HashMap::from([("state".to_string(), cur_hex.clone())]),
            )
            .unwrap();
            let legal_hexes: Vec<&str> = legal_res["moves"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|m| m["mv_hex"].as_str())
                .collect();
            if act["type"] != "cycle" {
                assert!(legal_hexes.contains(&mv_hex), "move {act} not in /legal");
            }
            let applied = handle(
                "/apply",
                &HashMap::from([
                    ("state".to_string(), cur_hex.clone()),
                    ("mv".to_string(), mv_hex.to_string()),
                ]),
            )
            .unwrap();
            cur_hex = applied["state"].as_str().unwrap().to_string();
        }
        assert_eq!(cur_hex, planned["post_board"].as_str().unwrap());

        // Reject wrong-length / bad-hex / terminal states cleanly without panicking.
        assert!(handle("/legal", &HashMap::from([("state".to_string(), "deadbeef".to_string())])).is_err());
        assert!(handle("/plan", &HashMap::from([("state".to_string(), "deadbeef".to_string())])).is_err());
        let mut term = Minions::initial_state();
        term.winner = 1;
        assert!(handle("/plan", &HashMap::from([("state".to_string(), board_hex(&term))])).is_err());
        assert!(handle("/analyze", &HashMap::from([("state".to_string(), board_hex(&term))])).is_err());
        let mut mid = Minions::initial_state();
        mid.turn = 1;
        mid.phase = 1;
        assert!(handle("/plan", &HashMap::from([("state".to_string(), board_hex(&mid))])).is_err());
        assert!(handle("/analyze", &HashMap::from([("state".to_string(), board_hex(&mid))])).is_err());

        // `plan_json` on a necromancer-kill Search (`s.kill = Some(end)`, `s.t = None`) must not panic.
        let mut kill_state = MinionsState::default();
        kill_state.cells.fill(0);
        let y_necro = idx(1, 1);
        let b_necro = idx(2, 2);
        let y_skel1 = idx(1, 2);
        let y_skel2 = idx(2, 1);
        // Unit::NECROMANCER = 0, Unit::SKELETON = 2; cell = 1 + unit + NUM_UNITS*side
        kill_state.cells[y_necro as usize] = encode_cell(0, Unit::NECROMANCER);
        kill_state.cells[b_necro as usize] = encode_cell(1, Unit::NECROMANCER);
        kill_state.cells[y_skel1 as usize] = encode_cell(0, Unit::SKELETON);
        kill_state.cells[y_skel2 as usize] = encode_cell(0, Unit::SKELETON);
        let kill_start = StepState::begin(&kill_state, 1);
        let kill_end = necro_kill(&kill_start).expect("expected lethal skeleton kill");
        let kill_search = Search {
            id: 100,
            n1: 1,
            ms: 1,
            real: kill_state,
            t: None,
            params: T1Params::default(),
            chosen: None,
            kill: Some(kill_end),
            deep: None,
            det_k: 1,
            det_chosen: None,
            det_value: None,
            det_candidates: None,
            stage1_steps: None,
            stage1_gen_v: None,
            refuted_dead: Mutex::new(HashMap::new()),
        };
        let kill_planned = plan_json(&kill_search).unwrap();
        assert_eq!(kill_planned["value"], json!(1.0));
        assert_eq!(kill_planned["post_winner"], json!(1));
        assert_eq!(kill_planned["candidates"].as_array().unwrap().len(), 0);
        assert!(kill_planned["actions"].as_array().unwrap().iter().all(|a| a["type"] != "end_phase"));
    }

    #[test]
    fn stage2_t1_origin_stats_and_config_flags() {
        let state = Minions::initial_state();
        let params = T1Params {
            c_puct: 0.75,
            pw_c: 12.0,
            pw_alpha: 0.5,
            pw_c_deep: 4.0,
            pri_denom_cap: 256.0,
            mutant_p: 0.5,
            mutant_fast: true,
            mutant_fast_hybrid: true,
            core_pool: true,
            core_pool_burst: 16,
            core_pool_burst_cap: 0.5,
            c_qspread: 1.0,
            pw_c_deep_flat: 2.0,
            pw_flat_std: 0.008,
            pick_proven_win: true,
            ..T1Params::default()
        };
        let mut t = Tier1::new(StepState::begin(&state, 1), params.clone());
        t.run(&DummyEval, 24).unwrap();
        assert!(t.nodes[0].children.len() >= 3);
        // Tag three root children with distinct origins to verify `/t1` JSON mapping.
        let c0 = t.nodes[0].children[0];
        let c1 = t.nodes[0].children[1];
        let c2 = t.nodes[0].children[2];
        t.nodes[c0 as usize].origin = ORIGIN_MUTANT;
        t.nodes[c1 as usize].origin = ORIGIN_BURST;
        t.nodes[c2 as usize].origin = ORIGIN_REUSE;

        let stats_val = tier1_stats_json(&t);
        let search = Search {
            id: 200,
            n1: 24,
            ms: 5,
            real: state,
            t: Some(t),
            params: params.clone(),
            chosen: Some(c0),
            kill: None,
            deep: None,
            det_k: 1,
            det_chosen: None,
            det_value: None,
            det_candidates: None,
            stage1_steps: None,
            stage1_gen_v: None,
            refuted_dead: Mutex::new(HashMap::new()),
        };

        let root_t1 = t1_node(&search, 0, u32::MAX).unwrap();
        let kids = root_t1["children"].as_array().unwrap();
        let find_origin = |cid: u32| -> &str {
            kids.iter()
                .find(|k| k["t"] == json!(cid))
                .and_then(|k| k["origin"].as_str())
                .expect("origin string")
        };
        assert_eq!(find_origin(c0), "mut");
        assert_eq!(find_origin(c1), "burst");
        assert_eq!(find_origin(c2), "reuse");

        let st = &root_t1["stats"];
        for key in [
            "widen_mutant",
            "widen_reused",
            "core_pool_burst",
            "core_pool_promoted",
            "core_pool_parked",
            "max_depth",
            "lat_descents",
        ] {
            assert!(
                st.get(key).and_then(|v| v.as_u64()).is_some(),
                "/t1 stats missing numeric key {key}"
            );
        }

        let cfg = config_json_with_stats(
            Budget {
                n1: 800,
                secs: 0.0,
                inflight: 16,
            },
            &params,
            &T1Params::default(),
            true,
            Some(stats_val),
        );
        let p_json = &cfg["params"];
        assert_eq!(p_json["c_puct"], json!(0.75));
        assert_eq!(p_json["pri_denom_cap"], json!(256.0));
        assert_eq!(p_json["pw_c_deep"], json!(4.0));
        assert_eq!(p_json["mutant_p"], json!(0.5));
        assert_eq!(p_json["mutant_fast_hybrid"], json!(true));
        assert_eq!(p_json["core_pool"], json!(true));
        assert_eq!(p_json["core_pool_burst"], json!(16));
        assert_eq!(p_json["core_pool_burst_cap"], json!(0.5));
        assert_eq!(p_json["c_qspread"], json!(1.0));
        assert_eq!(p_json["pw_c_deep_flat"], json!(2.0));
        assert!((p_json["pw_flat_std"].as_f64().unwrap() - 0.008).abs() < 1e-6);
        assert_eq!(p_json["pick_proven_win"], json!(true));
        assert!(cfg["stats"]["lat_descents"].as_u64().is_some());
    }

    /// Launch a pure-CPU `lattice_ui::serve_http` instance for CPU-only E2E and differential tests
    /// (and `scripts/minions-ui.sh --cpu`). Uses `OrtLatticeEval` with the CPU EP when
    /// `MINIONS_CPU_SERVE_NET` points to a lattice net dir, or `DummyEval` otherwise.
    #[test]
    #[ignore = "long-running local CPU HTTP server invoked by tests / scripts/minions-ui.sh --cpu"]
    fn serve_cpu_for_test() {
        let addr = var("MINIONS_CPU_SERVE_ADDR").unwrap_or_else(|_| "127.0.0.1:7107".to_string());
        let n1 = var("MINIONS_CPU_SERVE_N1")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(64);
        let inflight = var("MINIONS_CPU_SERVE_INFLIGHT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4);
        if let Ok(w) = var("MINIONS_CPU_SERVE_SPELLS_WAVE") {
            if let Ok(wave) = w.parse::<u8>() {
                set_spells_wave(wave);
            }
        }
        if let Ok(k) = var("MINIONS_CPU_SERVE_SPELLS_DET_K") {
            if let Ok(det_k) = k.parse::<usize>() {
                set_spells_det_k(det_k);
            }
        }
        let (eval, meta, gen_eval): (
            Arc<dyn LatticeEval>,
            Option<NetMeta>,
            Option<Arc<dyn GeneralingEval>>,
        ) = match var("MINIONS_CPU_SERVE_NET") {
            Ok(dir) if !dir.trim().is_empty() => {
                let p = Path::new(dir.trim());
                let ort = OrtLatticeEval::load(p, "cpu", false, 1)
                    .expect("load CPU OrtLatticeEval");
                let m = NetMeta::from_ort_eval(p, &ort);
                let has_gc = m.has_gen_core;
                let ort_arc = Arc::new(ort);
                let ge: Option<Arc<dyn GeneralingEval>> = if has_gc {
                    Some(ort_arc.clone())
                } else {
                    None
                };
                (ort_arc, Some(m), ge)
            }
            _ if var("MINIONS_TEST_BID_MOCK")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false) =>
            {
                (Arc::new(MoneyBidEval::default()), None, None)
            }
            _ => (Arc::new(DummyEval), None, None),
        };
        if var("MINIONS_CPU_SERVE_GENERALING")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
        {
            set_generaling_ui_config(GeneralingUiConfig {
                generaling: true,
                split_global: meta.as_ref().is_some_and(|m| m.t1_split_global),
                ..GeneralingUiConfig::default()
            });
        }
        let mut params = T1Params::default();
        params.pw_c = 16.0;
        params.pw_alpha = 0.5;
        params.value_prior_tau = 100.0;
        configure_with_gen_eval(
            LatticePlay {
                eval,
                n1,
                inflight,
                params,
                secs: 0.0,
                cheap: None,
            },
            meta,
            gen_eval,
        );
        serve_http(&addr).expect("serve_http failed");
    }

    #[test]
    fn legal_endpoint_appends_resign_and_blocks_in_phase_b() {
        let mut s = MinionsState::default().with_points_to_win(2);
        let q = HashMap::from([("state".to_string(), board_hex(&s))]);
        let res = handle("/legal", &q).expect("/legal ok");
        let moves = res["moves"].as_array().expect("moves array");
        assert!(
            moves
                .iter()
                .any(|m| m["type"] == "resign" && m["mv_hex"] == "06"),
            "expected resign move in /legal"
        );

        // In Phase B (`post_reset_same_turn == true`), Resign must be omitted.
        s.post_reset_same_turn = true;
        let q_b = HashMap::from([("state".to_string(), board_hex(&s))]);
        let res_b = handle("/legal", &q_b).expect("/legal phase B ok");
        let moves_b = res_b["moves"].as_array().expect("moves array");
        assert!(
            !moves_b.iter().any(|m| m["type"] == "resign"),
            "resign must not appear in /legal during Phase B"
        );
    }

    #[test]
    fn plan_json_stitches_phase_a_and_phase_b_and_t1_node_handles_synthetic() {
        let mut real = MinionsState::default().with_points_to_win(2);
        real.cells = [0; NUM_CELLS];
        real.pstate = [0; NUM_CELLS];
        real.turn = 2;
        real.spawn_locked = false;
        real.money = [6, 6];
        real.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        real.cells[idx(3, 3) as usize] = encode_cell(1, Unit::NECROMANCER);
        real.cells[idx(3, 2) as usize] = encode_cell(0, Unit::SKELETON);
        real.cells[idx(2, 3) as usize] = encode_cell(0, Unit::SERPENT);

        let st = StepState::begin(&real, 0);
        let mut p = T1Params::default();
        p.pw_c = 8.0;
        p.pw_alpha = 0.5;
        let mut t = Tier1::new(st, p.clone());
        t.run_inflight(&DummyEval, 16, 2).expect("tier1 run");

        let reset_cid = t.nodes[0]
            .children
            .iter()
            .copied()
            .find(|&c| t.nodes[c as usize].origin == ORIGIN_RESET_LETHAL)
            .expect("ORIGIN_RESET_LETHAL child present");
        let resign_cid = t.nodes[0]
            .children
            .iter()
            .copied()
            .find(|&c| t.nodes[c as usize].origin == ORIGIN_RESIGN)
            .expect("ORIGIN_RESIGN child present");

        let search = Search {
            id: 999,
            n1: 16,
            ms: 1,
            real: real.clone(),
            t: Some(t),
            params: p,
            chosen: Some(reset_cid),
            kill: None,
            deep: None,
            det_k: 1,
            det_chosen: None,
            det_value: None,
            det_candidates: None,
            stage1_steps: None,
            stage1_gen_v: None,
            refuted_dead: Mutex::new(HashMap::new()),
        };

        // 1. t1_node renders synthetic children and exposes multi-point fields without panic.
        let node_v = t1_node(&search, 0, u32::MAX).expect("t1_node");
        assert_eq!(node_v["scores"], json!([0, 0]));
        assert_eq!(node_v["points_to_win"], json!(2));
        assert_eq!(node_v["spawn_locked"], json!(false));
        assert_eq!(node_v["post_reset_same_turn"], json!(false));
        let kids = node_v["children"].as_array().expect("kids");
        let reset_k = kids
            .iter()
            .find(|k| k["t"] == json!(reset_cid))
            .expect("reset kid");
        assert_eq!(reset_k["origin"], json!("reset_lethal"));
        assert_eq!(reset_k["same_side"], json!(true));
        let resign_k = kids
            .iter()
            .find(|k| k["t"] == json!(resign_cid))
            .expect("resign kid");
        assert_eq!(resign_k["origin"], json!("resign"));
        assert_eq!(resign_k["same_side"], json!(false));

        // 2. plan_json_with_eval stitches Phase A + Phase B into a complete turn ending at side 1!
        let plan_v = plan_json_with_eval(&search, Some(&DummyEval)).expect("plan_json stitched");
        assert_eq!(plan_v["post_side"], json!(1));
        assert_eq!(plan_v["post_turn"], json!(real.turn + 1));
        let actions = plan_v["actions"].as_array().expect("actions");
        assert!(actions.len() >= 3, "expected Phase A + Phase B actions");
        let mut cur = real;
        for a in actions {
            let mv_bytes = unhex(a["mv_hex"].as_str().unwrap()).unwrap();
            let mv = Minions::decode_move(&mv_bytes).unwrap();
            assert!(Minions::is_legal(&cur, &mv), "illegal stitched move {mv}");
            cur = Minions::apply(&cur, &mv);
        }
        assert_eq!(cur.side, 1);
        assert_eq!(cur.scores, [1, 0]);
        assert!(!cur.post_reset_same_turn);
        assert!(!cur.spawn_locked);
    }

    static TEST_GEN_SEAT_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn generaling_new_quick_and_backwards_compat() {
        let _guard = TEST_GEN_SEAT_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // 1. Backwards-compatible non-generaling `/new` omits generaling fields.
        let classic = handle(
            "/new",
            &HashMap::from([
                ("generaling".to_string(), "0".to_string()),
                ("spells_wave".to_string(), "0".to_string()),
                ("seed".to_string(), "42".to_string()),
            ]),
        )
        .expect("classic /new ok");
        assert_eq!(classic["board_n"], json!(N));
        assert!(classic.get("match_state").is_none());
        assert!(classic.get("state").and_then(Value::as_str).is_some());

        // 2. Generaling `/new?generaling=1&quick=1` builds 22-slot shuffled techline + random map+water + Wave 6.
        let gen_resp = handle(
            "/new",
            &HashMap::from([
                ("generaling".to_string(), "1".to_string()),
                ("quick".to_string(), "1".to_string()),
                ("even_bid".to_string(), "0".to_string()),
                ("bid".to_string(), "-6".to_string()),
                ("seed".to_string(), "20261224".to_string()),
            ]),
        )
        .expect("generaling /new ok");
        assert_eq!(gen_resp["generaling"], json!(true));
        assert_eq!(gen_resp["spells_wave"], json!(6));
        let tok = gen_resp["match_state"]
            .as_str()
            .expect("match_state token");
        assert!(tok.starts_with("m1:"));
        let mj = &gen_resp["match_json"];
        assert_eq!(mj["phase"], json!("generaling"));
        assert_eq!(mj["turn_cap"], json!(120));
        assert_eq!(mj["money"], json!([6, 0]));
        assert_eq!(mj["techline"]["len"], json!(22));
        let slots = mj["techline"]["slots"].as_array().expect("slots array");
        assert_eq!(slots.len(), 22);
        assert_eq!(slots[0]["name"], json!("skeleton"));
        assert_eq!(slots[0]["pile"], json!("top"));
        assert_eq!(slots[1]["name"], json!("serpent"));
        assert_eq!(slots[1]["pile"], json!("bottom"));
        assert_eq!(
            mj["spell_pool"]["offer_row"].as_array().unwrap().len(),
            2,
            "B=1 starts with B+1=2 offer cards"
        );
        // Quick mode enables random maps + water.
        let ms_dec = MatchState::decode_match_token(tok).expect("decode match token");
        let b0 = ms_dec.boards[0].as_ref().unwrap();
        assert!(b0.adv_necro_sel);
        assert_ne!(b0.water, 0, "quick=1 enables water maps");

        // `/gen_state` decodes and mirrors `match_json` cleanly (with interleaved board moves live).
        let st_resp = handle(
            "/gen_state",
            &HashMap::from([("match_state".to_string(), tok.to_string())]),
        )
        .expect("/gen_state ok");
        assert_eq!(st_resp["match_json"]["techline"]["len"], json!(22));
        assert!(!st_resp["legal_moves"].as_array().unwrap().is_empty());
    }

    #[test]
    fn generaling_human_turn_gen_move_and_gen_board_apply_with_doom_rebate_guard() {
        let _guard = TEST_GEN_SEAT_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Start with $6 for Yellow (`bid=-6`) so Yellow can March, BuyExtraCredit ($5, revealing a spell),
        // Tech #0 (+$1 refund), and EndGeneraling into BoardPlay.
        let new_resp = handle(
            "/new",
            &HashMap::from([
                ("generaling".to_string(), "1".to_string()),
                ("spells_wave".to_string(), "6".to_string()),
                ("bid".to_string(), "-6".to_string()),
                ("map".to_string(), "default".to_string()),
                ("seed".to_string(), "1337".to_string()),
            ]),
        )
        .expect("new generaling ok");
        let tok0 = new_resp["match_state"].as_str().unwrap().to_string();

        // 1. March #0 Skeleton
        let r_march = handle(
            "/gen_move",
            &HashMap::from([
                ("match_state".to_string(), tok0),
                ("move".to_string(), "march".to_string()),
            ]),
        )
        .expect("march ok");
        assert_eq!(r_march["step_result"]["move"], json!("march"));
        assert_eq!(r_march["match_json"]["techline"]["march_frontier"], json!([1, 0]));
        assert_eq!(r_march["match_json"]["techline"]["credits_left"], json!(0));
        let tok1 = r_march["match_state"].as_str().unwrap().to_string();

        // 2. BuyExtraCredit ($5 -> auto-resolves SpellRevealChance and appends +1 offer card!)
        let r_buy = handle(
            "/gen_move",
            &HashMap::from([
                ("match_state".to_string(), tok1),
                ("move".to_string(), "buy_extra_credit".to_string()),
            ]),
        )
        .expect("buy_extra_credit ok");
        assert_eq!(r_buy["step_result"]["cost_paid"], json!(5));
        assert_eq!(r_buy["step_result"]["revealed_cards"].as_array().unwrap().len(), 1);
        assert_eq!(r_buy["match_json"]["phase"], json!("generaling"));
        assert_eq!(r_buy["match_json"]["spell_pool"]["offer_row"].as_array().unwrap().len(), 3);
        assert_eq!(
            r_buy["state_json"]["money"][0],
            json!(1),
            "EconomyHud money reflects BuyExtraCredit -$5 live during Generaling"
        );
        let tok2 = r_buy["match_state"].as_str().unwrap().to_string();

        // 3. Tech #0 (+$1 refund, completed_slot = 0)
        let r_tech = handle(
            "/gen_move",
            &HashMap::from([
                ("match_state".to_string(), tok2),
                ("move".to_string(), "tech:0".to_string()),
            ]),
        )
        .expect("tech:0 ok");
        assert_eq!(r_tech["step_result"]["refund_gained"], json!(1));
        assert_eq!(r_tech["step_result"]["completed_slot"], json!(0));
        assert_eq!(r_tech["match_json"]["m_eff_rem"], json!(2));
        assert_eq!(
            r_tech["state_json"]["money"][0],
            json!(2),
            "EconomyHud money reflects Tech +$1 refund live during Generaling"
        );
        let tok3 = r_tech["match_state"].as_str().unwrap().to_string();

        // 4. EndGeneraling -> enters BoardPlay with populated board_legal_moves
        let r_end = handle(
            "/gen_move",
            &HashMap::from([
                ("match_state".to_string(), tok3),
                ("move".to_string(), "end_generaling".to_string()),
            ]),
        )
        .expect("end_generaling ok");
        assert_eq!(r_end["step_result"]["ends_generaling"], json!(true));
        assert_eq!(r_end["match_json"]["phase"], json!("board_play"));
        let blm = r_end["board_legal_moves"].as_array().unwrap();
        assert!(!blm.is_empty());
        let bp_tok = r_end["match_state"].as_str().unwrap().to_string();

        // 5. Mid-turn `/gen_board_apply`: on Turn 0 (`spawn_locked == true`), pick offer slot 0 first!
        let ep_hex = hex(&Minions::encode_move(&MinionsMove::EndPhase));
        let pick_hex = hex(&Minions::encode_move(&MinionsMove::PickSpell { idx: 0 }));
        let mid = handle(
            "/gen_board_apply",
            &HashMap::from([
                ("match_state".to_string(), bp_tok.clone()),
                ("mv".to_string(), pick_hex.clone()),
            ]),
        )
        .expect("mid-turn PickSpell ok");
        assert_eq!(mid["turn_ended"], json!(false));
        assert_eq!(mid["board_mvs"].as_array().unwrap().len(), 1);
        assert_eq!(mid["state_json"]["spells"]["offer_pending"], json!(false));

        // 6. EndPhase on Turn 0 (`spawn_locked == true`) ends Yellow's turn -> Blue's Generaling!
        let end_resp = handle(
            "/gen_board_apply",
            &HashMap::from([
                ("match_state".to_string(), bp_tok),
                ("board_mvs".to_string(), pick_hex.clone()),
                ("mv".to_string(), ep_hex.clone()),
            ]),
        )
        .expect("turn-ending EndPhase ok");
        assert_eq!(end_resp["turn_ended"], json!(true));
        assert_eq!(end_resp["match_json"]["side"], json!(1));
        assert_eq!(end_resp["match_json"]["turn"], json!(1));
        assert_eq!(end_resp["match_json"]["phase"], json!("generaling"));
        assert_eq!(end_resp["delta"]["offer_pick_slot"], json!(0));
        // Side-1 PerTeamDeck reports Side 1's own deck_total (not Side 0's!).
        assert_eq!(
            end_resp["state_json"]["spells"]["deck_total"],
            end_resp["match_json"]["spell_pool"]["deck_remaining"][1]
        );
        assert_ne!(
            end_resp["match_json"]["spell_pool"]["deck_remaining"][0],
            end_resp["match_json"]["spell_pool"]["deck_remaining"][1]
        );

        // Turn-cap adjudication propagates `ms.winner` into `board_view_for_match` / `state` / `state_json`.
        let mut ms_cap = MatchState::decode_match_token(
            end_resp["match_state"].as_str().unwrap(),
        )
        .unwrap();
        ms_cap.winner = 1;
        ms_cap.boards[0].as_mut().unwrap().winner = 0;
        let cap_tok = ms_cap.encode_match_token().unwrap();
        let cap_st = handle(
            "/gen_state",
            &HashMap::from([("match_state".to_string(), cap_tok)]),
        )
        .expect("/gen_state on turn-cap terminal ok");
        assert_eq!(cap_st["state_json"]["winner"], json!(1));
        let cap_b0 = Minions::decode_state(&unhex(cap_st["state"].as_str().unwrap()).unwrap())
            .expect("decode cap board");
        assert_eq!(cap_b0.winner, 1);

        // 7. Doom rebate budget guard: construct a BoardPlay MatchState where `r_doom_board[0] > m_eff_rem`
        //    so ending turn without collecting the doomed unit's rebate returns HTTP 400 error!
        let mut ms_doom = MatchState::decode_match_token(
            r_end["match_state"].as_str().unwrap(),
        )
        .unwrap();
        let z_cell = cells(ms_doom.boards[0].as_ref().unwrap().side_bb(0))
            .find(|&c| ms_doom.boards[0].as_ref().unwrap().piece_at(c) == Some((0, Unit::ZOMBIE)))
            .expect("yellow starting zombie");
        {
            let b0 = ms_doom.boards[0].as_mut().unwrap();
            b0.cells[z_cell as usize] = encode_cell(0, Unit::SKELETON);
            let sp = b0.spells.as_deref_mut().unwrap();
            sp.unit_durs[z_cell as usize].flags |= 1u8 << DUR_DOOM_SHIFT;
            sp.has_any_dur = true;
        }
        ms_doom.refresh_turn_doom_baseline();
        assert!(ms_doom.r_doom_board[0] > 0);
        // Simulate having spent down to `m_eff_rem = 0` during Generaling -> requires doom rebate!
        ms_doom.m_eff_rem = 0;
        let doom_tok = ms_doom.encode_match_token().unwrap();
        let err = handle(
            "/gen_board_apply",
            &HashMap::from([
                ("match_state".to_string(), doom_tok),
                ("mvs".to_string(), format!("{pick_hex},{ep_hex}")),
            ]),
        )
        .expect_err("ending turn without required doom rebate must fail");
        let msg = err.to_string().to_lowercase();
        assert!(
            msg.contains("doom") || msg.contains("m_eff_rem"),
            "unexpected error message: {msg}"
        );

        // 8. PickNecro flow via `/gen_move`: when `necro_pick_pending[side]` is true,
        //    techline moves are blocked until `pick_necro:<slot>` resolves Stage 0!
        let mut ms_pn = MatchState::decode_match_token(
            end_resp["match_state"].as_str().unwrap(),
        )
        .unwrap();
        ms_pn.boards[0].as_mut().unwrap().necro_pick_pending[1] = true;
        let pn_tok = ms_pn.encode_match_token().unwrap();
        let pn_st = handle(
            "/gen_state",
            &HashMap::from([("match_state".to_string(), pn_tok.clone())]),
        )
        .unwrap();
        assert!(!pn_st["match_json"]["pick_necro_moves"].as_array().unwrap().is_empty());
        assert!(pn_st["match_json"]["techline"]["legal_moves"].as_array().unwrap().is_empty());
        assert!(handle(
            "/gen_move",
            &HashMap::from([
                ("match_state".to_string(), pn_tok.clone()),
                ("move".to_string(), "march".to_string()),
            ]),
        )
        .is_err());
        let pn_ok = handle(
            "/gen_move",
            &HashMap::from([
                ("match_state".to_string(), pn_tok),
                ("move".to_string(), "pick_necro:0".to_string()),
            ]),
        )
        .expect("pick_necro:0 ok");
        assert_eq!(pn_ok["match_json"]["necro_pick_pending"][1], json!(false));
        assert!(!pn_ok["match_json"]["techline"]["legal_moves"].as_array().unwrap().is_empty());
    }

    #[test]
    fn generaling_interleaved_actions_and_payable_debt_reconciliation() {
        let _guard = TEST_GEN_SEAT_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let r_new = handle(
            "/new",
            &HashMap::from([
                ("generaling".to_string(), "1".to_string()),
                ("spells_wave".to_string(), "6".to_string()),
                ("bid".to_string(), "0".to_string()),
                ("seed".to_string(), "707".to_string()),
            ]),
        )
        .expect("/new interleaved ok");
        let tok0 = r_new["match_state"].as_str().unwrap().to_string();

        // Setup: give Yellow $1 cash, March slot 0 pre-credited (so slot 0 is completable for +$1 refund),
        // and leave 1 free credit remaining. Spendable = $1 cash + $1 free tech refund = $2 (can buy Zombie!).
        let mut ms = MatchState::decode_match_token(&tok0).unwrap();
        ms.money[0] = 1;
        ms.m_eff_rem = 1;
        {
            let tl = ms.techline.as_mut().unwrap();
            tl.march_frontier[0] = 1;
            tl.credits[0][0] = 1;
            tl.credits_left = 1;
            tl.free_credit_left = true;
        }
        let tok_setup = ms.encode_match_token().unwrap();

        // 1. Interleave Board move FIRST (Buy Zombie for $2) while still in `Generaling` phase!
        let buy_zombie_hex = hex(&Minions::encode_move(&MinionsMove::Buy(Unit::ZOMBIE)));
        let mid_buy = handle(
            "/gen_board_apply",
            &HashMap::from([
                ("match_state".to_string(), tok_setup),
                ("mv".to_string(), buy_zombie_hex.clone()),
            ]),
        )
        .expect("buying $2 Zombie with $1 cash + $1 free tech refund must be allowed mid-turn");
        assert_eq!(mid_buy["turn_ended"], json!(false));
        assert_eq!(mid_buy["match_json"]["phase"], json!("generaling"));
        assert_eq!(mid_buy["match_json"]["cash_now"], json!(-1));
        assert_eq!(mid_buy["match_json"]["debt_now"], json!(1));
        assert_eq!(mid_buy["match_json"]["gen_refund_avail"], json!(1));
        assert_eq!(mid_buy["match_json"]["payable_capacity"], json!(1));
        assert_eq!(mid_buy["match_json"]["can_end_turn"], json!(false));
        // `march` must NOT be offered in legal_moves because spending the last credit on March
        // would drop `gen_refund_avail` to 0 and leave $1 unpayable debt!
        let legal_keys: Vec<&str> = mid_buy["match_json"]["techline"]["legal_moves"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["key"].as_str())
            .collect();
        assert!(!legal_keys.contains(&"march"), "march must be filtered out when debt needs tech refund");
        assert!(legal_keys.contains(&"tech:0"), "tech:0 (+1 refund) must remain legal");

        // Attempting `march` directly with `board_mvs` must fail with HTTP 400 (unpayable debt).
        let tok_mid = mid_buy["match_state"].as_str().unwrap().to_string();
        assert!(
            handle(
                "/gen_move",
                &HashMap::from([
                    ("match_state".to_string(), tok_mid.clone()),
                    ("board_mvs".to_string(), buy_zombie_hex.clone()),
                    ("move".to_string(), "march".to_string()),
                ]),
            )
            .is_err(),
            "march must be rejected when it makes turn debt unpayable"
        );

        // Attempting to end turn BEFORE paying the $1 debt / spending tech credit must fail.
        let pick_hex = hex(&Minions::encode_move(&MinionsMove::PickSpell { idx: 0 }));
        let ep_hex = hex(&Minions::encode_move(&MinionsMove::EndPhase));
        assert!(
            handle(
                "/gen_board_apply",
                &HashMap::from([
                    ("match_state".to_string(), tok_mid.clone()),
                    ("board_mvs".to_string(), buy_zombie_hex.clone()),
                    ("mvs".to_string(), format!("{pick_hex},{ep_hex}")),
                ]),
            )
            .is_err(),
            "ending turn with unpaid debt & unspent tech credit must fail"
        );

        // 2. Now interleave `tech:0` (+$1 refund) while preserving `board_mvs` -> pays off the $1 debt!
        let r_tech = handle(
            "/gen_move",
            &HashMap::from([
                ("match_state".to_string(), tok_mid),
                ("board_mvs".to_string(), buy_zombie_hex.clone()),
                ("move".to_string(), "tech:0".to_string()),
            ]),
        )
        .expect("tech:0 with interleaved board_mvs ok");
        assert_eq!(r_tech["match_json"]["cash_now"], json!(0));
        assert_eq!(r_tech["match_json"]["debt_now"], json!(0));
        assert_eq!(r_tech["match_json"]["can_end_turn"], json!(true));
        assert_eq!(r_tech["board_mvs"], json!([buy_zombie_hex]));

        // 3. End turn directly from `Generaling` (without ever manually clicking EndGeneraling!):
        //    auto-finalizes Generaling and reconciles debt cleanly!
        let r_end = handle(
            "/gen_board_apply",
            &HashMap::from([
                ("match_state".to_string(), r_tech["match_state"].as_str().unwrap().to_string()),
                ("board_mvs".to_string(), buy_zombie_hex),
                ("mvs".to_string(), format!("{pick_hex},{ep_hex}")),
            ]),
        )
        .expect("end turn auto-finalizes generaling and reconciles debt");
        assert_eq!(r_end["turn_ended"], json!(true));
        assert_eq!(r_end["match_json"]["side"], json!(1));
        assert_eq!(r_end["delta"]["buy_spend"], json!(2));

        // 4. Doomed Skeleton debt reconciliation: with $2 debt backed solely by a doomed Skeleton ($2 rebate),
        //    buying another $2 Zombie (debt $4 > $2 payable) is rejected immediately, while exiling
        //    the doomed Skeleton collects its $2 doom rebate (`destroy_doomed_leaving_unit`), paying the debt!
        let mut ms_d = MatchState::decode_match_token(&tok0).unwrap();
        let z_cell = cells(ms_d.boards[0].as_ref().unwrap().side_bb(0))
            .find(|&c| ms_d.boards[0].as_ref().unwrap().piece_at(c) == Some((0, Unit::ZOMBIE)))
            .expect("yellow starting zombie");
        {
            let b0 = ms_d.boards[0].as_mut().unwrap();
            b0.cells[z_cell as usize] = encode_cell(0, Unit::SKELETON);
            let sp = b0.spells.as_deref_mut().unwrap();
            sp.unit_durs[z_cell as usize].flags |= 1u8 << DUR_DOOM_SHIFT;
            sp.has_any_dur = true;
        }
        ms_d.refresh_turn_doom_baseline();
        ms_d.m_eff_rem = 0; // $2 debt backed solely by the doomed Skeleton's $2 rebate
        {
            let tl = ms_d.techline.as_mut().unwrap();
            tl.credits_left = 0;
            tl.free_credit_left = false;
        }
        let d_tok = ms_d.encode_match_token().unwrap();
        let buy_z_hex = hex(&Minions::encode_move(&MinionsMove::Buy(Unit::ZOMBIE)));
        assert!(
            handle(
                "/gen_board_apply",
                &HashMap::from([
                    ("match_state".to_string(), d_tok.clone()),
                    ("mv".to_string(), buy_z_hex),
                ]),
            )
            .is_err(),
            "buying past payable doom-rebate capacity must be rejected immediately"
        );
        let exile_hex = hex(&Minions::encode_move(&MinionsMove::Exile { at: z_cell }));
        let r_exile = handle(
            "/gen_board_apply",
            &HashMap::from([
                ("match_state".to_string(), d_tok.clone()),
                ("mv".to_string(), exile_hex.clone()),
            ]),
        )
        .expect("exiling doomed Skeleton collects $2 doom rebate and clears $2 debt");
        assert_eq!(r_exile["match_json"]["cash_now"], json!(0));
        assert_eq!(r_exile["match_json"]["debt_now"], json!(0));
        assert_eq!(r_exile["match_json"]["can_end_turn"], json!(true));
        let r_doom_end = handle(
            "/gen_board_apply",
            &HashMap::from([
                ("match_state".to_string(), d_tok),
                ("board_mvs".to_string(), exile_hex),
                ("mvs".to_string(), format!("{pick_hex},{ep_hex}")),
            ]),
        )
        .expect("ending turn after collecting doom rebate reconciles debt cleanly");
        assert_eq!(r_doom_end["turn_ended"], json!(true));
        assert_eq!(r_doom_end["delta"]["doom_rebate_collected"], json!(2));
    }

    #[test]
    fn generaling_plan_analyze_kept_search_and_bid() {
        let _guard = TEST_GEN_SEAT_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        configure_with_gen_eval(
            LatticePlay {
                eval: Arc::new(MoneyBidEval::new(2.0, 0.04)),
                n1: 8,
                inflight: 2,
                params: T1Params::s_era_default(),
                secs: 0.0,
                cheap: None,
            },
            None,
            Some(Arc::new(DummyGenEval { enable_ebm: false })),
        );
        set_generaling_ui_config(GeneralingUiConfig {
            generaling: true,
            n1_stage1: 8,
            menu_visits: 8,
            ..GeneralingUiConfig::default()
        });

        // `/config` exposes new generaling metadata fields.
        let cfg_v = handle("/config", &HashMap::new()).expect("/config ok");
        assert_eq!(cfg_v["can_generaling"], json!(true));
        assert_eq!(cfg_v["default_generaling"], json!(true));
        assert_eq!(cfg_v["n1_stage1"], json!(8));
        assert_eq!(cfg_v["menu_visits"], json!(8));

        // Create a fresh Generaling match (no bid yet) and run `/gen_bid` in `even` & `auction` modes.
        let new_v = handle(
            "/new",
            &HashMap::from([
                ("generaling".to_string(), "1".to_string()),
                ("even_bid".to_string(), "0".to_string()),
                ("bid".to_string(), "0".to_string()),
                ("map".to_string(), "default".to_string()),
                ("seed".to_string(), "9001".to_string()),
            ]),
        )
        .expect("new ok");
        let base_tok = new_v["match_state"].as_str().unwrap().to_string();

        let bid_even = handle(
            "/gen_bid",
            &HashMap::from([
                ("match_state".to_string(), base_tok.clone()),
                ("mode".to_string(), "even".to_string()),
                ("min".to_string(), "-4".to_string()),
                ("max".to_string(), "8".to_string()),
                ("seed".to_string(), "7".to_string()),
            ]),
        )
        .expect("/gen_bid even ok");
        assert_eq!(bid_even["curve"].as_array().unwrap().len(), 13);
        assert!(bid_even["match_state"].as_str().unwrap().starts_with("m1:"));
        assert!(bid_even["auction"].is_null());

        let bid_auc = handle(
            "/gen_bid",
            &HashMap::from([
                ("match_state".to_string(), base_tok.clone()),
                ("mode".to_string(), "auction".to_string()),
                ("human_bid".to_string(), "5".to_string()),
                ("min".to_string(), "-4".to_string()),
                ("max".to_string(), "8".to_string()),
                ("seed".to_string(), "7".to_string()),
            ]),
        )
        .expect("/gen_bid auction ok");
        assert_eq!(bid_auc["auction"]["mode"], json!("auction"));
        assert_eq!(bid_auc["auction"]["human_side"], json!("yellow"));

        // `/gen_analyze?stage1_only=1` runs Stage 1 only and records `stage1_steps` in `KEPT`.
        let an_s1 = handle(
            "/gen_analyze",
            &HashMap::from([
                ("match_state".to_string(), base_tok.clone()),
                ("stage1_only".to_string(), "1".to_string()),
                ("n1_stage1".to_string(), "8".to_string()),
                ("menu_visits".to_string(), "8".to_string()),
                ("seed".to_string(), "101".to_string()),
            ]),
        )
        .expect("/gen_analyze stage1_only ok");
        assert!(an_s1["stage2_board_v"].is_null());
        assert!(!an_s1["stage1_steps"].as_array().unwrap().is_empty());
        assert_eq!(an_s1["post_match_json"]["phase"], json!("board_play"));
        let an_id = an_s1["id"].as_u64().unwrap();
        let an_search = handle(
            "/search",
            &HashMap::from([("id".to_string(), an_id.to_string())]),
        )
        .expect("/search on stage1_only ok");
        assert!(!an_search["stage1_steps"].as_array().unwrap().is_empty());
        assert!(an_search["stage1_gen_v"].as_f64().is_some());

        // `/gen_plan` executes full Stage 1 + Stage 2, updates `LAST_SEAT`, stores Stage-2 `Tier1`
        // + `stage1_steps` in `KEPT`, and advances to side 1's turn!
        let plan_v = handle(
            "/gen_plan",
            &HashMap::from([
                ("match_state".to_string(), base_tok),
                ("n1".to_string(), "6".to_string()),
                ("n1_stage1".to_string(), "8".to_string()),
                ("menu_visits".to_string(), "8".to_string()),
                ("inflight".to_string(), "2".to_string()),
                ("seed".to_string(), "202".to_string()),
            ]),
        )
        .expect("/gen_plan ok");
        let pid = plan_v["id"].as_u64().unwrap();
        assert_eq!(LAST_SEAT.load(Relaxed), pid);
        assert!(!plan_v["stage1_steps"].as_array().unwrap().is_empty());
        assert!(!plan_v["board_actions"].as_array().unwrap().is_empty());
        assert!(plan_v["stage2_board_v"].as_f64().is_some());
        assert_eq!(plan_v["post_match_json"]["side"], json!(1));
        assert_eq!(plan_v["post_match_json"]["turn"], json!(1));
        assert_eq!(plan_v["post_match_json"]["phase"], json!("generaling"));

        let srch = handle(
            "/search",
            &HashMap::from([("id".to_string(), pid.to_string())]),
        )
        .expect("/search on gen_plan ok");
        assert_eq!(srch["root"], json!(0));
        assert!(!srch["stage1_steps"].as_array().unwrap().is_empty());
        assert!(srch["stage1_gen_v"].as_f64().is_some());
        let t1_root = handle(
            "/t1",
            &HashMap::from([
                ("id".to_string(), pid.to_string()),
                ("t".to_string(), "0".to_string()),
            ]),
        )
        .expect("/t1 on gen_plan Stage-2 tree ok");
        assert!(t1_root["n"].as_u64().unwrap() >= 1);
    }

    #[test]
    fn serve_one_supports_options_cors_post_json_chunked_and_get() {
        let _guard = TEST_GEN_SEAT_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let send_raw = |req: &str| -> String {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let jh = thread_spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                serve_one(stream);
            });
            let mut client = TcpStream::connect(addr).unwrap();
            client.write_all(req.as_bytes()).unwrap();
            client.flush().unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            jh.join().unwrap();
            resp
        };

        // 1. OPTIONS CORS preflight
        let opt_resp = send_raw(
            "OPTIONS /latapi/gen_move HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1:5173\r\n\r\n",
        );
        assert!(opt_resp.starts_with("HTTP/1.1 204 No Content\r\n"), "{opt_resp}");
        assert!(opt_resp.contains("Access-Control-Allow-Origin: *"));
        assert!(opt_resp.contains("Access-Control-Allow-Methods: GET, POST, OPTIONS"));
        assert!(opt_resp.contains("Access-Control-Allow-Headers: Content-Type"));

        // 2. POST application/json with Content-Length
        let body = r#"{"generaling":true,"quick":true,"even_bid":false,"bid":-5,"seed":555}"#;
        let post_req = format!(
            "POST /latapi/new HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let post_resp = send_raw(&post_req);
        assert!(post_resp.starts_with("HTTP/1.1 200 OK\r\n"), "{post_resp}");
        assert!(post_resp.contains("Access-Control-Allow-Origin: *"));
        let (_, json_str) = post_resp.split_once("\r\n\r\n").unwrap();
        let parsed: Value = json_from_str(json_str).unwrap();
        assert_eq!(parsed["generaling"], json!(true));
        let tok = parsed["match_state"].as_str().unwrap().to_string();

        // 3. POST with Transfer-Encoding: chunked
        let move_body = json!({ "match_state": tok, "move": "march" }).to_string();
        let chunked_req = format!(
            "POST /latapi/gen_move HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
            move_body.len(),
            move_body
        );
        let chunked_resp = send_raw(&chunked_req);
        assert!(chunked_resp.starts_with("HTTP/1.1 200 OK\r\n"), "{chunked_resp}");
        let (_, chunked_json) = chunked_resp.split_once("\r\n\r\n").unwrap();
        let moved: Value = json_from_str(chunked_json).unwrap();
        assert_eq!(moved["step_result"]["move"], json!("march"));

        // 4. GET backwards-compatibility
        let get_resp = send_raw("GET /latapi/last HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert!(get_resp.starts_with("HTTP/1.1 200 OK\r\n"), "{get_resp}");
        assert!(get_resp.contains("Access-Control-Allow-Origin: *"));
    }
}

#[cfg(test)]
mod exile_tests {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use playground_core::Game;
    use serde_json::json;

    use super::tests::DummyEval;
    use super::{format_actions_label, handle, hex, move_json, plan_json_with_eval, Search};
    use crate::game::{Minions, MinionsMove, MinionsState, PHASE_ATTACK, PHASE_SPAWN};
    use crate::map::{cell_name, idx, N, NEIGHBORS};
    use crate::spells::{
        SpellId, SpellState, FULL_46_SPELL_MASK, WILD_CARD_MODE_DAMAGE, WILD_CARD_MODE_UNSUMMON,
    };
    use crate::steps::StepState;
    use crate::tier1::{T1Params, Tier1};
    use crate::units::{Unit, NUM_UNITS};

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = 1 + u.0 + NUM_UNITS as u8 * side;
    }

    #[test]
    fn exile_move_json_label_and_legal_endpoint() {
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;

        let c_n0 = idx(0, 0);
        let c_z0 = idx(1, 0);
        let c_r0 = idx(2, 0);
        let c_n1 = idx((N - 1) as u8, (N - 1) as u8);
        let c_z1 = idx((N - 2) as u8, (N - 1) as u8);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_z0, 0, Unit::ZOMBIE);
        put(&mut s, c_r0, 0, Unit::SERPENT);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);
        put(&mut s, c_z1, 1, Unit::ZOMBIE);

        let mv = MinionsMove::Exile { at: c_r0 };
        let mj = move_json(&s, &mv);
        assert_eq!(mj["type"], json!("exile"));
        assert_eq!(mj["at"], json!(cell_name(c_r0)));
        assert_eq!(mj["at_xy"], json!([2, 0]));
        assert_eq!(mj["unit"], json!("R"));
        assert_eq!(mj["mv_hex"], json!(hex(&[7, c_r0])));

        let label = format_actions_label(&s, &[mv, MinionsMove::EndPhase]);
        assert_eq!(label, format!("✕R{}", cell_name(c_r0)));

        // `/legal` exposes all legal friendly non-Necromancer exiles in BOTH phases.
        for phase in [PHASE_ATTACK, PHASE_SPAWN] {
            let mut st = s.clone();
            st.phase = phase;
            let mut q = HashMap::new();
            q.insert("state".to_string(), hex(&Minions::encode_state(&st)));
            let resp = handle("/legal", &q).expect("/legal response");
            let exiles: Vec<String> = resp["moves"]
                .as_array()
                .expect("moves array")
                .iter()
                .filter(|m| m["type"] == json!("exile"))
                .map(|m| m["at"].as_str().unwrap().to_string())
                .collect();
            assert_eq!(exiles, vec![cell_name(c_z0), cell_name(c_r0)]);
        }
    }

    #[test]
    fn pick_necro_move_json_label_and_plan_fallback() {
        let mut s = MinionsState::with_bid(0)
            .with_points_to_win(2)
            .with_adv_necro_sel(true)
            .with_necro_pick_pending([true, true])
            .with_necros_used([0b00_0011, 0]); // slots 0, 1 used -> first avail is slot 2 ("deadly")
        s.scores = [1, 0];
        s.prime_nw_hist();

        let mv = MinionsMove::PickNecro(2);
        let mj = move_json(&s, &mv);
        assert_eq!(mj["type"], json!("pick_necro"));
        assert_eq!(mj["slot"], json!(2));
        assert_eq!(mj["necro"], json!("deadly"));
        assert_eq!(mj["mv_hex"], json!(hex(&[9, 2])));
        assert_eq!(format_actions_label(&s, &[mv]), "pick deadly");

        // Unconfigured fallback on pending state must chain PickNecro(first_avail) -> Phase B (EndPhase),
        // never emitting illegal EndPhase while necro_pick_pending is true.
        // Build a real Tier1 search on a Stage::PickNecro root, and verify:
        // (a) plan_json_with_eval with eval_opt=None emits a legal PickNecro + Phase B EndPhase;
        // (b) a Resign-triggered reset whose child has necro_pick_pending=true and no expanded children
        //     falls back to PickNecro(first_avail=2) instead of illegal EndPhase.
        let mut t = Tier1::new(StepState::begin(&s, 0), T1Params::default());
        t.run(&DummyEval, 4).unwrap();
        let chosen = t.best_child().expect("best pick_necro child");
        let search = Search {
            id: 1,
            real: s.clone(),
            t: Some(t),
            chosen: Some(chosen),
            kill: None,
            n1: 4,
            ms: 1,
            params: T1Params::default(),
            deep: None,
            det_k: 1,
            det_chosen: None,
            det_value: None,
            det_candidates: None,
            stage1_steps: None,
            stage1_gen_v: None,
            refuted_dead: Mutex::new(HashMap::new()),
        };
        let plan = plan_json_with_eval(&search, None).expect("plan_json_with_eval");
        let acts = plan["actions"].as_array().expect("actions array");
        assert_eq!(acts[0]["type"], json!("pick_necro"));
        assert!(
            acts.len() >= 2 && acts.last().unwrap()["type"] == json!("end_phase"),
            "PickNecro plan must chain through Phase B to EndPhase: {acts:?}"
        );

        // Now verify the unconfigured fallback directly on a same-side post-reset state
        // (Necromancer kill in multi-point adv_necro_sel match) where the chosen child
        // has no expanded sub-children yet and `s_fresh.necro_pick_pending[side] == true`.
        let mut s_pre_kill = MinionsState::with_bid(0)
            .with_points_to_win(2)
            .with_adv_necro_sel(true)
            .with_necros_used([0b00_0011, 0]);
        s_pre_kill.cells.fill(0);
        s_pre_kill.pstate.fill(0);
        s_pre_kill.turn = 2;
        s_pre_kill.side = 0;
        s_pre_kill.phase = PHASE_ATTACK;
        s_pre_kill.spawn_locked = false;
        put(&mut s_pre_kill, idx(0, 0), 0, Unit::NECROMANCER);
        let enemy_nc = idx(3, 4);
        put(&mut s_pre_kill, enemy_nc, 1, Unit::NECROMANCER);
        for &nb in NEIGHBORS[enemy_nc as usize].iter().take(2) {
            put(&mut s_pre_kill, nb, 0, Unit::SKELETON);
        }
        s_pre_kill.prime_nw_hist();
        let mut t_kill = Tier1::new(StepState::begin(&s_pre_kill, 0), T1Params::default());
        t_kill.run(&DummyEval, 4).unwrap();
        let kill_cid = t_kill.nodes[0]
            .children
            .iter()
            .copied()
            .find(|&c| {
                let cn = &t_kill.nodes[c as usize];
                cn.same_side && cn.state.base.necro_pick_pending[0]
            })
            .expect("NecroReset child must trigger same-side board reset with necro_pick_pending");
        t_kill.nodes[kill_cid as usize].children.clear();
        let search_kill = Search {
            id: 2,
            real: s_pre_kill,
            t: Some(t_kill),
            chosen: Some(kill_cid),
            kill: None,
            n1: 4,
            ms: 1,
            params: T1Params::default(),
            deep: None,
            det_k: 1,
            det_chosen: None,
            det_value: None,
            det_candidates: None,
            stage1_steps: None,
            stage1_gen_v: None,
            refuted_dead: Mutex::new(HashMap::new()),
        };
        let plan2 = plan_json_with_eval(&search_kill, None).expect("necro-kill fallback plan");
        let acts2 = plan2["actions"].as_array().expect("actions2 array");
        assert!(
            acts2
                .iter()
                .any(|a| a["type"] == json!("pick_necro") && a["slot"] == json!(2)),
            "unconfigured fallback after same-side reset must emit PickNecro(first_avail=2), got {acts2:?}"
        );
        assert_eq!(
            acts2.last().unwrap()["type"],
            json!("end_phase"),
            "fallback must chain PickNecro(2) -> Phase B EndPhase, got {acts2:?}"
        );
    }

    #[test]
    fn w6_wild_card_mode_sentinels_format_and_json_no_panic() {
        let mut base = MinionsState::with_map_and_bid(0, 0, 0);
        let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, false, 909);
        sp.mana = 4;
        sp.cold_mut().hands[0][SpellId::WildCard.index()] = 2;
        base.spells_enabled = true;
        base.spells = Some(Box::new(sp));
        let tgt = idx(2, 2);
        put(&mut base, tgt, 1, Unit::GHOST);
        base.pstate[tgt as usize] = 1;
        let mv_dmg = MinionsMove::CastSpell2 {
            spell: SpellId::WildCard,
            target: tgt,
            target2: WILD_CARD_MODE_DAMAGE,
        };
        let mv_uns = MinionsMove::CastSpell2 {
            spell: SpellId::WildCard,
            target: tgt,
            target2: WILD_CARD_MODE_UNSUMMON,
        };
        let lbl = format_actions_label(&base, &[mv_dmg, mv_uns]);
        assert!(lbl.contains("damage"), "format_actions_label must show damage: {lbl}");
        assert!(lbl.contains("unsummon"), "format_actions_label must show unsummon: {lbl}");
        let j_dmg = move_json(&base, &mv_dmg);
        let j_uns = move_json(&base, &mv_uns);
        assert_eq!(j_dmg["type"], json!("cast_spell2"));
        assert_eq!(j_dmg["target2"], json!("damage"));
        assert_eq!(j_dmg["mode"], json!("damage"));
        assert_eq!(j_uns["type"], json!("cast_spell2"));
        assert_eq!(j_uns["target2"], json!("unsummon"));
        assert_eq!(j_uns["mode"], json!("unsummon"));
    }
}

#[cfg(test)]
mod spell_ui_tests {
    use std::collections::{HashMap, HashSet};

    use playground_core::Game;
    use serde_json::{json, Value};

    use super::tests::DummyEval;
    use super::{
        board_hex, handle, lat_node, plan_json_with_eval_opts, run_search_with_eval, t1_node_opts,
        Budget, NetMeta,
    };
    use crate::bitboard::bit;
    use crate::game::{encode_cell, Minions, MinionsMove, MinionsState, PHASE_ATTACK, PHASE_SPAWN};
    use crate::map::{cell_name, idx, N, NUM_CELLS};
    use crate::spells::{
        OfferPool, SpellId, SpellState, FULL_46_SPELL_MASK, MAX_SPELLS_WAVE, NUM_SPELLS,
        SPELL_META,
    };
    use crate::tier1::{ChanceKind, T1Params};
    use crate::tree_save::{hex, unhex};
    use crate::units::{
        TerrainKind, Unit, NECRO_CATALOG_WAVE3, NECRO_MANA, NECRO_TERRAIN, NUM_TERRAINS,
    };

    #[test]
    fn spell_catalog_endpoint_covers_all_46_spells_9_necros_and_4_terrains() {
        let cat = handle("/spells/catalog", &HashMap::new()).expect("/spells/catalog ok");
        let alias = handle("/catalog", &HashMap::new()).expect("/catalog alias ok");
        assert_eq!(cat, alias);
        assert_eq!(cat["board_n"], json!(N));
        assert_eq!(cat["num_spells"], json!(NUM_SPELLS));
        assert_eq!(cat["max_wave"], json!(MAX_SPELLS_WAVE));
        assert_eq!(cat["wave_masks"]["0"], json!("0x0"));
        assert_eq!(cat["wave_masks"]["6"], json!("0x3fffffffffff"));

        let spells = cat["spells"].as_array().expect("spells array");
        assert_eq!(spells.len(), NUM_SPELLS);
        let mut seen_ids = HashSet::new();
        for (i, item) in spells.iter().enumerate() {
            let meta = &SPELL_META[i];
            assert_eq!(item["id"], json!(i));
            assert_eq!(item["name"], json!(meta.name));
            assert_eq!(item["cost"], json!(meta.cost));
            assert_eq!(item["cantrip"], json!(meta.cantrip));
            assert_eq!(item["duration"], json!(meta.duration));
            assert_eq!(item["banner"], json!(meta.banner));
            assert_eq!(item["deck_count"], json!(meta.copies));
            assert!(!item["display_name"].as_str().unwrap_or("").is_empty());
            assert!(!item["target_mode"].as_str().unwrap_or("").is_empty());
            assert!(!item["description"].as_str().unwrap_or("").is_empty());
            let wave = item["wave"].as_u64().expect("wave u64");
            assert!((1..=u64::from(MAX_SPELLS_WAVE)).contains(&wave));
            assert!(seen_ids.insert(i));
        }

        let necros = cat["necros"].as_array().expect("necros array");
        assert_eq!(necros.len(), NECRO_CATALOG_WAVE3.len());
        let necro_names: Vec<&str> = necros
            .iter()
            .filter_map(|n| n["name"].as_str())
            .collect();
        assert!(necro_names.contains(&"mana"));
        assert!(necro_names.contains(&"terrain"));
        let mana_necro = necros.iter().find(|n| n["name"] == json!("mana")).unwrap();
        assert_eq!(mana_necro["inf_mana"], json!(true));
        assert_eq!(mana_necro["min_wave"], json!(1));
        let terrain_necro = necros
            .iter()
            .find(|n| n["name"] == json!("terrain"))
            .unwrap();
        assert_eq!(terrain_necro["min_wave"], json!(3));
        assert_eq!(
            terrain_necro["terrain_spawn"].as_array().unwrap().len(),
            NUM_TERRAINS
        );

        let terrains = cat["terrains"].as_array().expect("terrains array");
        assert_eq!(terrains.len(), NUM_TERRAINS);

        let stages = cat["lattice_stages"].as_array().expect("lattice_stages");
        for expected in [
            "fates",
            "combat_spells",
            "moves",
            "spawns",
            "post_combat_board",
            "end_durations",
            "card_settlement",
            "pick_necro",
            "complete",
        ] {
            assert!(
                stages.iter().any(|s| s == &json!(expected)),
                "missing stage {expected}"
            );
        }
    }

    #[test]
    fn new_game_wave6_with_wave3_roster_and_9_necros_and_validation() {
        let q = HashMap::from([
            ("spells_wave".to_string(), "6".to_string()),
            ("seed".to_string(), "4242".to_string()),
            ("bid".to_string(), "2".to_string()),
            ("points_to_win".to_string(), "2".to_string()),
            ("roster".to_string(), "classic".to_string()),
            ("necro0".to_string(), "mana".to_string()),
            ("necro1".to_string(), "terrain".to_string()),
            ("adv_necro_sel".to_string(), "1".to_string()),
        ]);
        let resp = handle("/new", &q).expect("/new wave 6 ok");
        assert_eq!(resp["board_n"], json!(N));
        assert_eq!(resp["spells_wave"], json!(6));
        assert_eq!(resp["seed"], json!(4242));

        let hex_state = resp["state"].as_str().expect("state hex");
        let decoded = Minions::decode_state(&unhex(hex_state).unwrap()).expect("decode V8 state");
        assert!(decoded.spells_enabled);
        assert_eq!(decoded.necros[0], NECRO_MANA);
        assert_eq!(decoded.necros[1], NECRO_TERRAIN);
        assert_eq!(decoded.money, [0, 2]);
        assert_eq!(decoded.points_to_win, 2);
        assert!(decoded.adv_necro_sel);

        let sj = &resp["state_json"];
        assert_eq!(sj["spells_enabled"], json!(true));
        assert_eq!(sj["spells_wave"], json!(6));
        assert_eq!(sj["necros"][0]["name"], json!("mana"));
        assert_eq!(sj["necros"][0]["inf_mana"], json!(true));
        assert_eq!(sj["necros"][1]["name"], json!("terrain"));
        assert_eq!(
            sj["necros"][1]["terrain_spawn"].as_array().unwrap().len(),
            NUM_TERRAINS
        );

        // Wave-3+ classic roster upgrades Ghost with ward + Flood terrain_spawn.
        let ghost = sj["roster"]
            .as_array()
            .unwrap()
            .iter()
            .find(|u| u["unit_id"] == json!(Unit::GHOST.0))
            .expect("ghost in roster");
        assert_eq!(ghost["ward"], json!(1));
        assert_eq!(ghost["terrain_spawn"], json!(["flood"]));

        // Zero-leak by default (`reveal=false`).
        let sp = &sj["spells"];
        assert_eq!(sp["active_mask"], json!("0x3fffffffffff"));
        assert_eq!(sp["offer_pending"], json!(true));
        assert_eq!(sp["reveal"], json!(false));
        assert!(sp["opp_spell_hand"].is_null());
        assert!(sp["hands"].is_null());
        assert!(sp["spell_deck_counts"].is_null());
        assert_eq!(sp["spell_hand"].as_array().unwrap().len(), 0);
        assert_eq!(sp["spell_offer"].as_array().unwrap().len(), 2);

        // Reveal=1 exposes omniscient deck/hand counts for analysis.
        let st_rev = handle(
            "/state",
            &HashMap::from([
                ("state".to_string(), hex_state.to_string()),
                ("reveal".to_string(), "1".to_string()),
            ]),
        )
        .expect("/state reveal=1 ok");
        assert_eq!(st_rev["spells"]["reveal"], json!(true));
        assert!(st_rev["spells"]["opp_spell_hand"].is_array());
        assert!(st_rev["spells"]["hands"].is_array());
        assert_eq!(
            st_rev["spells"]["spell_deck_counts"]
                .as_array()
                .unwrap()
                .len(),
            NUM_SPELLS
        );

        // Validation guards: bad wave and wave-gated necros fail cleanly.
        assert!(handle(
            "/new",
            &HashMap::from([("spells_wave".to_string(), "7".to_string())])
        )
        .is_err());
        assert!(handle(
            "/new",
            &HashMap::from([
                ("spells_wave".to_string(), "2".to_string()),
                ("necro0".to_string(), "terrain".to_string()),
            ])
        )
        .is_err());
        assert!(handle(
            "/new",
            &HashMap::from([
                ("spells_wave".to_string(), "0".to_string()),
                ("necro1".to_string(), "mana".to_string()),
            ])
        )
        .is_err());
    }

    #[test]
    fn full46_state_json_serializes_terrains_blockades_durations_and_mana_debt() {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_TERRAIN, NECRO_MANA]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.turn = 3;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;

        let c_n0 = idx(1, 1);
        let c_g0 = idx(2, 1);
        let c_n1 = idx(5, 5);
        let c_e1 = idx(3, 2);
        s.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[c_g0 as usize] = encode_cell(0, Unit::GHOST);
        s.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[c_e1 as usize] = encode_cell(1, Unit::SERPENT);

        let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, true, 777);
        sp.mana = -2;
        sp.mana_drains = [1, 2];
        sp.repeat_spell = true;
        sp.terrains[TerrainKind::Firestorm.index()] = idx(0, 2);
        sp.terrains[TerrainKind::Earthquake.index()] = idx(4, 3);
        sp.blockades[0] |= bit(idx(1, 2));
        sp.blockades[1] |= bit(idx(4, 4));
        sp.turn_spawn_grant |= bit(c_g0);
        sp.push_spawn_grant(c_g0, 2);
        sp.crit_stacks[c_e1 as usize] = 2;
        sp.force_backed |= bit(c_e1);

        let g0_base = s.stats_for(0, Unit::GHOST);
        sp.unit_durs[c_g0 as usize].apply_spell(&g0_base, SpellId::Protection);
        sp.unit_durs[c_g0 as usize].apply_spell(&g0_base, SpellId::Shield);
        sp.unit_durs[c_g0 as usize].apply_spell(&g0_base, SpellId::Persistent);
        sp.unit_durs[c_g0 as usize].apply_spell(&g0_base, SpellId::Taunt);
        sp.unit_durs[c_g0 as usize].apply_spell(&g0_base, SpellId::Sticky);
        sp.unit_durs[c_g0 as usize].apply_spell(&g0_base, SpellId::Absorb);
        sp.unit_durs[c_g0 as usize].apply_spell(&g0_base, SpellId::Undying);
        sp.unit_durs[c_g0 as usize].apply_spell(&g0_base, SpellId::SoulCatcher);

        let e1_base = s.stats_for(1, Unit::SERPENT);
        sp.unit_durs[c_e1 as usize].apply_spell(&e1_base, SpellId::Weaken);
        sp.unit_durs[c_e1 as usize].apply_spell(&e1_base, SpellId::Lumbering);
        sp.unit_durs[c_e1 as usize].apply_spell(&e1_base, SpellId::Shackle);
        sp.unit_durs[c_e1 as usize].apply_spell(&e1_base, SpellId::WingClip);
        sp.unit_durs[c_e1 as usize].apply_spell(&e1_base, SpellId::ImpendingDoom);
        sp.refresh_has_any_dur();

        {
            let cold = sp.cold_mut();
            cold.hands[0][SpellId::ManaWell.index()] = 1;
            cold.hands[1][SpellId::Fester.index()] = 2;
            cold.pub_spent[SpellId::Shield.index()] = 3;
            cold.offered = Some(OfferPool::from_pair(SpellId::Shield, SpellId::Stumble));
        }
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));
        s = s.with_necros([NECRO_TERRAIN, NECRO_MANA]);

        let resp = handle(
            "/state",
            &HashMap::from([("state".to_string(), board_hex(&s))]),
        )
        .expect("/state ok");

        let spj = &resp["spells"];
        assert_eq!(spj["mana"], json!(-2));
        assert_eq!(spj["mana_debt"], json!(2));
        assert_eq!(spj["mana_drains"], json!([1, 2]));
        assert_eq!(spj["opp_hand_count"], json!(2));
        assert_eq!(spj["discard_total"], json!(3));
        assert_eq!(spj["offer_pending"], json!(true));
        assert_eq!(spj["offer_must_pick"], json!(false));
        assert_eq!(spj["terrains"].as_array().unwrap().len(), 2);
        assert_eq!(spj["blockades"].as_array().unwrap().len(), 2);
        assert_eq!(spj["durations"].as_array().unwrap().len(), 2);

        let pieces = resp["pieces"].as_array().unwrap();
        let g0_piece = pieces
            .iter()
            .find(|p| p["cell"] == json!(c_g0))
            .expect("g0 piece");
        let g0_dur = &g0_piece["duration"];
        assert_eq!(g0_dur["def_shift"], json!(1));
        assert_eq!(g0_dur["ward_bonus"], json!(1));
        assert_eq!(g0_dur["persistent"], json!(true));
        assert_eq!(g0_dur["taunt"], json!(true));
        assert_eq!(g0_dur["sticky"], json!(true));
        assert_eq!(g0_dur["undying"], json!(true));
        assert_eq!(g0_dur["absorb"], json!(1));
        assert_eq!(g0_dur["soul_catcher"], json!(1));
        assert_eq!(g0_dur["banner_count"], json!(5));

        let e1_piece = pieces
            .iter()
            .find(|p| p["cell"] == json!(c_e1))
            .expect("e1 piece");
        let e1_dur = &e1_piece["duration"];
        assert_eq!(e1_dur["lumbering"], json!(true));
        assert_eq!(e1_dur["shackle"], json!(true));
        assert_eq!(e1_dur["wing_clip"], json!(true));
        assert_eq!(e1_dur["impending_doom"], json!(1));
        assert_eq!(e1_piece["effective_stats"]["flying"], json!(false));
        assert_eq!(e1_piece["effective_stats"]["speed"], json!(1));
        assert_eq!(e1_piece["effective_stats"]["lumbering"], json!(true));
    }

    #[test]
    fn interactive_spell_legal_and_apply_flow() {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_TERRAIN, NECRO_MANA]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;

        let c_n0 = idx(1, 1);
        let c_z0 = idx(2, 1);
        let c_n1 = idx(5, 5);
        s.cells[c_n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[c_z0 as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[c_n1 as usize] = encode_cell(1, Unit::NECROMANCER);

        let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, true, 555);
        sp.mana = 2;
        {
            let cold = sp.cold_mut();
            cold.hands[0][SpellId::ManaWell.index()] = 1;
            cold.hands[0][SpellId::Shield.index()] = 1;
            cold.hands[0][SpellId::Firestorm.index()] = 1;
            cold.hands[0][SpellId::Terraform.index()] = 1;
            cold.offered = Some(OfferPool::from_pair(SpellId::Shield, SpellId::Stumble));
        }
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));
        s = s.with_necros([NECRO_TERRAIN, NECRO_MANA]);

        let mut cur_hex = board_hex(&s);
        let legal0 = handle(
            "/legal",
            &HashMap::from([
                ("state".to_string(), cur_hex.clone()),
                ("include_state".to_string(), "1".to_string()),
            ]),
        )
        .expect("/legal ok");
        assert_eq!(legal0["spells_enabled"], json!(true));
        assert_eq!(legal0["offer_pending"], json!(true));
        assert!(legal0["state_json"].is_object());
        let moves0 = legal0["moves"].as_array().unwrap();

        // Cast ManaWell -> sets mana_well_used=true.
        let mv_well = moves0
            .iter()
            .find(|m| m["type"] == json!("cast_spell") && m["spell"] == json!("mana_well"))
            .expect("mana_well legal");
        assert_eq!(mv_well["spell_id"], json!(SpellId::ManaWell as u8));
        assert!(mv_well["target"].is_null());
        let app1 = handle(
            "/apply",
            &HashMap::from([
                ("state".to_string(), cur_hex),
                ("mv".to_string(), mv_well["mv_hex"].as_str().unwrap().to_string()),
            ]),
        )
        .expect("/apply mana_well ok");
        assert_eq!(app1["state_json"]["spells"]["mana_well_used"], json!(true));
        assert_eq!(app1["state_json"]["spells"]["inf_mana"], json!(true));
        cur_hex = app1["state"].as_str().unwrap().to_string();

        // Cast Shield on friendly Zombie -> duration appears in state_json.
        let legal1 = handle("/legal", &HashMap::from([("state".to_string(), cur_hex.clone())]))
            .expect("/legal 1 ok");
        let mv_shield = legal1["moves"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| {
                m["type"] == json!("cast_spell")
                    && m["spell"] == json!("shield")
                    && m["target"] == json!(cell_name(c_z0))
            })
            .expect("shield@z0 legal");
        let app2 = handle(
            "/apply",
            &HashMap::from([
                ("state".to_string(), cur_hex),
                (
                    "mv".to_string(),
                    mv_shield["mv_hex"].as_str().unwrap().to_string(),
                ),
            ]),
        )
        .expect("/apply shield ok");
        assert_eq!(
            app2["state_json"]["spells"]["durations"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        cur_hex = app2["state"].as_str().unwrap().to_string();

        // Cast Terraform (3-arg spell) and verify terrain appears + label shows terrain name.
        let legal2 = handle("/legal", &HashMap::from([("state".to_string(), cur_hex.clone())]))
            .expect("/legal 2 ok");
        let mv_tf = legal2["moves"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["type"] == json!("cast_spell3") && m["spell"] == json!("terraform"))
            .expect("terraform legal");
        assert!(mv_tf["terrain"].as_str().is_some());
        let app3 = handle(
            "/apply",
            &HashMap::from([
                ("state".to_string(), cur_hex),
                ("mv".to_string(), mv_tf["mv_hex"].as_str().unwrap().to_string()),
            ]),
        )
        .expect("/apply terraform ok");
        assert_eq!(
            app3["state_json"]["spells"]["terrains"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        cur_hex = app3["state"].as_str().unwrap().to_string();

        // Advance to PHASE_SPAWN: distinct offer blocks EndPhase until PickSpell is chosen.
        let legal3 = handle("/legal", &HashMap::from([("state".to_string(), cur_hex.clone())]))
            .expect("/legal 3 ok");
        let mv_end = legal3["moves"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["type"] == json!("end_phase"))
            .expect("end_phase to spawn");
        let app4 = handle(
            "/apply",
            &HashMap::from([
                ("state".to_string(), cur_hex),
                ("mv".to_string(), mv_end["mv_hex"].as_str().unwrap().to_string()),
            ]),
        )
        .expect("/apply end_phase ok");
        assert_eq!(app4["phase"], json!(PHASE_SPAWN));
        cur_hex = app4["state"].as_str().unwrap().to_string();

        let legal4 = handle("/legal", &HashMap::from([("state".to_string(), cur_hex.clone())]))
            .expect("/legal spawn ok");
        assert_eq!(legal4["offer_must_pick"], json!(true));
        let moves4 = legal4["moves"].as_array().unwrap();
        assert!(
            !moves4.iter().any(|m| m["type"] == json!("end_phase")),
            "end_phase must be omitted while distinct offer is pending"
        );
        let mv_pick = moves4
            .iter()
            .find(|m| m["type"] == json!("pick_spell") && m["idx"] == json!(1))
            .expect("pick_spell idx=1");
        assert_eq!(mv_pick["spell"], json!("stumble"));
        assert_eq!(mv_pick["spell_id"], json!(SpellId::Stumble as u8));
        let app5 = handle(
            "/apply",
            &HashMap::from([
                ("state".to_string(), cur_hex),
                (
                    "mv".to_string(),
                    mv_pick["mv_hex"].as_str().unwrap().to_string(),
                ),
            ]),
        )
        .expect("/apply pick_spell ok");
        assert_eq!(app5["state_json"]["spells"]["offer_pending"], json!(false));
        assert_eq!(
            app5["state_json"]["spells"]["spell_hand_counts"][SpellId::Stumble.index()],
            json!(1)
        );
    }

    #[test]
    fn pimc_spells_det_k_search_and_lat_node_spell_stages_no_panic() {
        let mut s = MinionsState::with_bid(0).with_spells_wave(6, 0xFACE_0006);
        let mut params = T1Params::default();
        params.pw_c = 4.0;
        params.pw_alpha = 0.5;
        let b = Budget {
            n1: 12,
            secs: 0.0,
            inflight: 2,
        };
        let mut search =
            run_search_with_eval(&DummyEval, &s, b, params, 2, true, false).expect("pimc search");
        assert_eq!(search.det_k, 2);
        assert!(search.det_chosen.is_some());
        assert!(search.det_value.is_some());
        let det_cands = search
            .det_candidates
            .as_ref()
            .expect("det_candidates present");
        assert!(!det_cands.is_empty());
        assert_eq!(
            det_cands[0]["chosen"],
            json!(true),
            "highest unweighted mean-Q candidate must be chosen"
        );
        for w in det_cands.windows(2) {
            let qa = w[0]["q"].as_f64().expect("finite q");
            let qb = w[1]["q"].as_f64().expect("finite q");
            assert!(qa >= qb - 1e-12, "det_candidates must be sorted by unweighted mean_q: {qa} < {qb}");
        }

        // `t1_node_opts` exposes spells_enabled, spells_wave, and mover-observable spell state.
        let t1_v = t1_node_opts(&search, 0, u32::MAX, false).expect("t1_node_opts");
        assert_eq!(t1_v["spells_enabled"], json!(true));
        assert_eq!(t1_v["spells_wave"], json!(6));
        assert_eq!(t1_v["spells_det_k"], json!(2));
        assert!(t1_v["spells"]["opp_spell_hand"].is_null());

        // Inspect EVERY lattice node in root's lattice: no panics on any spell stage or NO_CELL/SpellId!
        let n_lat_nodes = search
            .t
            .as_ref()
            .unwrap()
            .nodes[0]
            .lattice
            .as_ref()
            .map_or(0, |l| l.nodes.len());
        assert!(n_lat_nodes > 0, "expected root lattice nodes");
        for nid in 0..n_lat_nodes as u32 {
            let lv = lat_node(&mut search, 0, nid).expect("lat_node ok");
            assert_eq!(lv["spells_enabled"], json!(true));
            assert_eq!(lv["spells_wave"], json!(6));
            if lv["stage"] == json!("card_settlement") {
                for kid in lv["kids"].as_array().unwrap() {
                    assert!(
                        kid["cell"].is_null(),
                        "card_settlement kid cell must be null: {kid}"
                    );
                }
            }
        }

        // `plan_json_with_eval_opts` realizes the PIMC turn legally onto ground-truth `s`.
        let planned =
            plan_json_with_eval_opts(&search, Some(&DummyEval), false).expect("plan_json pimc");
        assert_eq!(planned["spells_det_k"], json!(2));
        assert!(planned["post_state_json"]["spells_enabled"] == json!(true));
        let acts = planned["actions"].as_array().unwrap();
        assert!(!acts.is_empty());
        for a in acts {
            let mv = Minions::decode_move(&unhex(a["mv_hex"].as_str().unwrap()).unwrap()).unwrap();
            assert!(Minions::is_legal(&s, &mv), "illegal PIMC move {mv}");
            s = Minions::apply(&s, &mv);
        }
        assert_eq!(board_hex(&s), planned["post_board"].as_str().unwrap());
    }

    #[test]
    fn net_meta_detects_legacy_wave1_and_full46_capabilities() {
        let legacy = NetMeta {
            dir: "nets/legacy".to_string(),
            n_scalars: 22,
            lv_slots: 67,
            d_unit: 15,
            sparse_planes: 26,
            arb_roster: true,
            arb_folded: true,
            per_side_necro: true,
            t1_split_global: false,
            has_gen_core: false,
            has_board_ebm: false,
        }
        .to_json();
        assert_eq!(legacy["spells_capable"], json!(false));
        assert_eq!(legacy["full46_capable"], json!(false));
        assert_eq!(legacy["dur21"], json!(false));
        assert_eq!(legacy["flags8"], json!(false));

        let wave1 = NetMeta {
            dir: "nets/w1".to_string(),
            n_scalars: 50,
            lv_slots: 98,
            d_unit: 16,
            sparse_planes: 26,
            arb_roster: true,
            arb_folded: true,
            per_side_necro: true,
            t1_split_global: false,
            has_gen_core: false,
            has_board_ebm: false,
        }
        .to_json();
        assert_eq!(wave1["spells_capable"], json!(true));
        assert_eq!(wave1["full46_capable"], json!(false));
        assert_eq!(wave1["dur21"], json!(false));
        assert_eq!(wave1["flags8"], json!(false));

        let full46 = NetMeta {
            dir: "nets/gens0".to_string(),
            n_scalars: 50,
            lv_slots: 104,
            d_unit: 20,
            sparse_planes: 26,
            arb_roster: true,
            arb_folded: true,
            per_side_necro: true,
            t1_split_global: false,
            has_gen_core: false,
            has_board_ebm: false,
        }
        .to_json();
        assert_eq!(full46["spells_capable"], json!(true));
        assert_eq!(full46["full46_capable"], json!(true));
        assert_eq!(full46["dur21"], json!(true));
        assert_eq!(full46["flags8"], json!(true));
    }

    #[test]
    fn legal_endpoint_omits_resign_and_exile_when_necro_pick_pending() {
        let s = MinionsState::with_bid(0)
            .with_points_to_win(2)
            .with_adv_necro_sel(true)
            .with_necro_pick_pending([true, true]);
        let resp = handle(
            "/legal",
            &HashMap::from([("state".to_string(), board_hex(&s))]),
        )
        .expect("/legal necro_pick_pending ok");
        let moves = resp["moves"].as_array().unwrap();
        assert!(!moves.is_empty());
        assert!(
            moves.iter().all(|m| m["type"] == json!("pick_necro")),
            "only pick_necro moves must be emitted when necro_pick_pending: {moves:?}"
        );
        let _: Value = resp;
    }

    #[test]
    fn search_handles_spell_enabled_ptw1_necro_kill_for_det_k4_and_k1() {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0)
            .with_points_to_win(1)
            .with_spells_wave(6, 0xDEAD_BEEF_0105);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.side = 0;
        s.cells[idx(3, 3) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(3, 4) as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[idx(4, 3) as usize] = encode_cell(0, Unit::WARG);
        s.set_damage_on(idx(3, 4), 5);

        let budget = Budget {
            n1: 16,
            secs: 0.0,
            inflight: 1,
        };
        let params = T1Params::default();
        for &(det_k, use_det) in &[(4usize, true), (1usize, true), (1usize, false)] {
            let srch = run_search_with_eval(
                &DummyEval,
                &s,
                budget,
                params.clone(),
                det_k,
                use_det,
                false,
            )
            .expect("spell-enabled ptw=1 necro_kill search must succeed");
            assert!(
                srch.kill.is_some(),
                "det_k={det_k} use_det={use_det}: immediate ptw=1 spell necro_kill must populate Search::kill"
            );
            assert_eq!(srch.kill.as_ref().unwrap().real_base().winner, 1);
        }
    }

    #[test]
    fn apply_seq_preserves_midturn_crit_and_lesser_spawn() {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0)
            .with_points_to_win(1)
            .with_spells_wave(6, 0xCAFE_BABE_0042);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.spawn_locked = false;
        s.side = 0;
        s.money = [10, 10];
        s.reinforcements[0][0] = 1; // 1 Zombie
        s.cells[idx(2, 2) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(7, 7) as usize] = encode_cell(1, Unit::NECROMANCER);
        // Yellow Warg (1 atk, non-spawner) at (4,4) adjacent to Blue Ghost (4 def, persistent) at (5,4).
        let warg = idx(4, 4);
        let ghost = idx(5, 4);
        let spawn_dst = idx(4, 5);
        s.cells[warg as usize] = encode_cell(0, Unit::WARG);
        s.cells[ghost as usize] = encode_cell(1, Unit::GHOST);
        {
            let sp = s.spells.as_deref_mut().expect("spells enabled");
            let c = sp.cold_mut();
            c.hands[0] = [0; NUM_SPELLS];
            c.hands[0][SpellId::CriticalHit.index()] = 1;
            c.hands[0][SpellId::Fester.index()] = 1;
            c.hands[0][SpellId::LesserSpawn.index()] = 1;
            c.hands[0][SpellId::Shield.index()] = 1;
            c.offered = None;
            c.offer_mode = false;
        }
        // Sequence: CriticalHit@ghost -> Warg attacks ghost (1*2 = 2 dmg!) -> Fester@ghost (+1 = 3 dmg!)
        // -> EndPhase -> LesserSpawn@warg -> Spawn Zombie@(4,5) using LesserSpawn grant!
        let mvs = [
            MinionsMove::CastSpell {
                spell: SpellId::CriticalHit,
                target: ghost,
            },
            MinionsMove::Attack {
                from: warg,
                to: ghost,
            },
            MinionsMove::CastSpell {
                spell: SpellId::Fester,
                target: ghost,
            },
            MinionsMove::EndPhase,
            MinionsMove::CastSpell {
                spell: SpellId::LesserSpawn,
                target: warg,
            },
            MinionsMove::Spawn {
                unit: Unit::ZOMBIE,
                at: spawn_dst,
            },
        ];
        let mvs_csv = mvs
            .iter()
            .map(|m| hex(&Minions::encode_move(m)))
            .collect::<Vec<_>>()
            .join(",");
        let resp = handle(
            "/apply_seq",
            &HashMap::from([
                ("state".to_string(), board_hex(&s)),
                ("mvs".to_string(), mvs_csv),
                ("reveal".to_string(), "1".to_string()),
            ]),
        )
        .expect("/apply_seq must preserve mid-turn crit_stacks and spawn_grants");
        assert_eq!(resp["applied"], json!(6));
        let pieces = resp["state_json"]["pieces"].as_array().unwrap();
        let g_piece = pieces
            .iter()
            .find(|p| p["cell"] == json!(ghost))
            .expect("ghost survives with 3/4 damage");
        assert_eq!(
            g_piece["damage"],
            json!(3),
            "CriticalHit(1*2) + Fester(1) must deal 3 total damage"
        );
        assert!(
            pieces.iter().any(|p| p["cell"] == json!(spawn_dst) && p["unit_id"] == json!(1)),
            "Zombie must be spawned at LesserSpawn destination (4,5)"
        );
    }

    #[test]
    fn w44_lattice_ui_unified_pw_chance_search_and_metadata() {
        let s = MinionsState::with_bid(0).with_spells_wave(6, 0x4408_0001);
        let mut params = T1Params::default();
        params.pw_c = 1.5;
        params.pw_alpha = 0.5;
        params.c_ch1 = 1.5;
        params.alpha_ch1 = 0.5;
        params.c_ch = 1.0;
        params.alpha_ch = 0.5;
        params.chance_merge = true;
        let b = Budget {
            n1: 32,
            secs: 0.0,
            inflight: 4,
        };
        let search =
            run_search_with_eval(&DummyEval, &s, b, params, 4, true, false).expect("pw ui search");
        let t1 = search.t.as_ref().expect("unified Tier1 present");
        assert!(!t1.nodes[0].children.is_empty());
        let root_v = t1_node_opts(&search, 0, u32::MAX, false).expect("root t1_node_opts");
        assert_eq!(root_v["is_chance"], json!(false));
        assert_eq!(root_v["chance_kind"], json!("none"));
        assert_eq!(root_v["merged"], json!(false));
        let kids = root_v["children"].as_array().unwrap();
        assert!(!kids.is_empty());
        assert_eq!(kids[0]["is_chance"], json!(true));
        assert_eq!(kids[0]["chance_kind"], json!("root_world"));
        assert_eq!(kids[0]["merged"], json!(false));

        // Inspect a RootWorld child node via `t1_node_opts` (and any MergeProxy node if created).
        let c0 = kids[0]["t"].as_u64().unwrap() as u32;
        let c0_v = t1_node_opts(&search, c0, u32::MAX, false).expect("chance child opts");
        assert_eq!(c0_v["is_chance"], json!(true));
        assert_eq!(c0_v["chance_kind"], json!("root_world"));
        for (idx, nd) in t1.nodes.iter().enumerate() {
            if nd.chance_kind == ChanceKind::MergeProxy {
                let pv = t1_node_opts(&search, idx as u32, u32::MAX, false)
                    .expect("merge proxy t1_node_opts");
                assert_eq!(pv["is_chance"], json!(true));
                assert_eq!(pv["chance_kind"], json!("merge_proxy"));
                assert_eq!(pv["merged"], json!(true));
            }
        }
    }
}
