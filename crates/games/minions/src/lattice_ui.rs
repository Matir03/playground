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

#[cfg(test)]
use std::env::var;
#[cfg(test)]
use std::path::Path;
use std::cmp::Reverse;
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
#[cfg(test)]
use std::io::Read;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Result};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, to_vec, Value};

#[cfg(test)]
use crate::bitboard::bit;
use crate::bitboard::cells;
#[cfg(test)]
use crate::game::{encode_cell, ADJ_WINDOW, PHASE_SPAWN};
use crate::game::{Minions, MinionsMove, MinionsState, BID_MAX, BID_MIN, MAX_TURNS, PHASE_ATTACK};
#[cfg(test)]
use crate::lattice::{necro_kill, ExpandOut, ExpandReq, Pending, ValueOut};
use crate::lattice::{is_turn_sink_parts, Key, Kind, LNode, Lattice, LatticeEval, NONE};
#[cfg(test)]
use crate::lattice_ort::OrtLatticeEval;
#[cfg(test)]
use crate::map::{idx, NUM_CELLS};
use crate::map::{cell_name, cell_x, cell_y, rot, N, NO_CELL};
use crate::spells::{SpellId, WILD_CARD_MODE_DAMAGE, WILD_CARD_MODE_UNSUMMON};
use crate::steps::{turn_actions, Stage, StepState};
use crate::stepsp::LatticePlay;
#[cfg(test)]
use crate::tier1::{
    ORIGIN_BURST, ORIGIN_MUTANT, ORIGIN_RESIGN, ORIGIN_RESET_LETHAL, ORIGIN_REUSE,
};
use crate::tier1::{edge_v, origin_str, SpecialTurn, T1Node, T1Params, Tier1};
use crate::tree_save::{board_of, hex, unhex};
use crate::units::{TerrainKind, Unit, ADV_NECRO_FULL_NAMES};
use playground_core::Game;

/// The seat's player, set by `serve --lattice-net`.
static SEAT: Mutex<Option<Arc<LatticePlay>>> = Mutex::new(None);
/// The kept searches, oldest first, and the seat's latest.
static KEPT: Mutex<VecDeque<Arc<Mutex<Search>>>> = Mutex::new(VecDeque::new());
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static LAST_SEAT: AtomicU64 = AtomicU64::new(0);
/// The search in progress (or the last one), as `/live` serves it.
static LIVE: Mutex<Option<Value>> = Mutex::new(None);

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

fn params() -> anyhow::Result<T1Params> {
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

fn budget() -> anyhow::Result<Budget> {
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
    /// Cached `refuted_dead_count` per tier-1 node so `?k=K` slider drags
    /// never rescan `l.nodes × taken_sinks` under the search mutex.
    refuted_dead: Mutex<HashMap<u32, u64>>,
}

pub fn configure(play: LatticePlay) {
    *SEAT.lock().unwrap() = Some(Arc::new(play));
}

pub fn is_configured() -> bool {
    SEAT.lock().unwrap().is_some()
}

fn seat() -> anyhow::Result<Arc<LatticePlay>> {
    SEAT.lock()
        .unwrap()
        .clone()
        .ok_or_else(|| anyhow::anyhow!("no lattice net configured"))
}

/// Search `real` with budget `b` and the seat's parameters, and keep the
/// search.
pub fn search(real: &MinionsState, b: Budget) -> anyhow::Result<Arc<Mutex<Search>>> {
    search_with(real, b, params()?)
}

fn search_with(
    real: &MinionsState,
    b: Budget,
    params: T1Params,
) -> anyhow::Result<Arc<Mutex<Search>>> {
    // A time budget runs until the clock (visits capped high).
    let n1 = if b.secs > 0.0 { 10_000_000 } else { b.n1 };
    let play = seat()?;
    let salt = NEXT_ID.load(Relaxed);
    let start = StepState::begin(real, salt);
    let t0 = std::time::Instant::now();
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
        refuted_dead: Mutex::new(HashMap::new()),
    };
    let kill = if start.is_terminal() {
        None
    } else {
        crate::lattice::necro_kill(&start).ok()
    };
    if let Some(end) = kill {
        s.kill = Some(end);
    } else {
        let mut t = Tier1::new(start, params);
        // One run, publishing the search as it goes (`/live`) from the progress callback (2026-11-08: it ran in chunks
        // of 4 x in flight, which drained the pipeline at every chunk and, with `t1x tail`, dropped each chunk's
        // stragglers).
        let inflight = b.inflight.max(1);
        let mut shown = std::time::Instant::now();
        // A time budget stops starting visits at the deadline (`t1x tail` > 0 then drops the visits in flight; without
        // it they finish).
        let deadline = (b.secs > 0.0).then(|| t0 + std::time::Duration::from_secs_f64(b.secs));
        *LIVE.lock().unwrap() = Some(live_json(&t, &s, 0, true, t0, b));
        let done = t.run_until_cb(play.eval.as_ref(), n1, inflight, deadline, &mut |t, started| {
            if shown.elapsed().as_millis() >= 150 {
                shown = std::time::Instant::now();
                *LIVE.lock().unwrap() = Some(live_json(t, &s, started, true, t0, b));
            }
        })?;
        s.n1 = done;
        s.chosen = t.best_child();
        *LIVE.lock().unwrap() = Some(live_json(&t, &s, done, false, t0, b));
        s.t = Some(t);
    }
    s.ms = t0.elapsed().as_millis() as u64;
    let s = Arc::new(Mutex::new(s));
    let mut kept = KEPT.lock().unwrap();
    kept.push_back(s.clone());
    while kept.len() > KEEP {
        kept.pop_front();
    }
    Ok(s)
}

/// Deep searches kept at once (each can take several GB).
pub const DEEP_KEEP: usize = 1;
/// A deep search starts only with this much memory available (MB): one
/// takes up to ~7 GB, and the cycle's self-play peaks near 20 GB beside it.
const DEEP_MIN_AVAIL_MB: u64 = 10_000;

fn mem_available_mb() -> Option<u64> {
    let m = std::fs::read_to_string("/proc/meminfo").ok()?;
    let l = m.lines().find(|l| l.starts_with("MemAvailable:"))?;
    Some(l.split_whitespace().nth(1)?.parse::<u64>().ok()? / 1024)
}

/// The saved deep run's directory and settings (`deep.json`).
struct DeepRun {
    dir: std::path::PathBuf,
    positions: Vec<StepState>,
    seed: u64,
    inflight: usize,
    checkpoints: Vec<u32>,
    meta: Value,
}

fn deep_run() -> anyhow::Result<&'static DeepRun> {
    static RUN: std::sync::OnceLock<DeepRun> = std::sync::OnceLock::new();
    if let Some(r) = RUN.get() {
        return Ok(r);
    }
    let dir = std::path::PathBuf::from(
        std::env::var("LATTICE_DEEP_RUN")
            .unwrap_or_else(|_| "data/models/minions/lattice537/deep/run32k".into()),
    );
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("deep.json"))?)?;
    let pos = dir.join(meta["positions"].as_str().unwrap_or("../positions.bin"));
    let run = DeepRun {
        positions: crate::latgen::load_pool(&pos)?,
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
    anyhow::ensure!(!run.checkpoints.is_empty(), "deep.json has no checkpoints");
    Ok(RUN.get_or_init(|| run))
}

/// A saved tree's root turns' visits, in the order found
/// (`pickbench::save_tree`'s layout).
fn saved_root_visits(path: &std::path::Path) -> anyhow::Result<(u32, Vec<u32>)> {
    let b = zstd::stream::decode_all(std::fs::File::open(path)?)?;
    anyhow::ensure!(b.len() > 32 && &b[..8] == b"T1TREE01", "not a saved tree");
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

fn deep_list() -> anyhow::Result<Value> {
    let run = deep_run()?;
    let mut picks: HashMap<u64, Value> = HashMap::new();
    if let Ok(f) = std::fs::read_to_string(run.dir.join("pick.jsonl")) {
        for l in f.lines() {
            if let Ok(v) = serde_json::from_str::<Value>(l) {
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
fn deep_search(i: usize) -> anyhow::Result<Arc<Mutex<Search>>> {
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
        anyhow::ensure!(
            a >= DEEP_MIN_AVAIL_MB,
            "only {a} MB of memory available (a deep search needs {DEEP_MIN_AVAIL_MB}); try again when the cycle is between phases or paused"
        );
    }
    let s0 = run
        .positions
        .get(i)
        .ok_or_else(|| anyhow::anyhow!("no position {i}"))?;
    let real = s0.real_base();
    let start = StepState::begin(&real, crate::pickbench::salt(run.seed, i as u64));
    anyhow::ensure!(
        !start.is_terminal() && crate::lattice::necro_kill(&start).is_err(),
        "position {i} has no search (terminal or a necromancer kill)"
    );
    let play = seat()?;
    let t0 = std::time::Instant::now();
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
pub fn plan(
    real: &MinionsState,
    max_visits: Option<u32>,
) -> anyhow::Result<(Vec<MinionsMove>, f64)> {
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
        return Ok((crate::steps::turn_actions(real, end.done())?, 1.0));
    }
    let t = s.t.as_ref().expect("searched");
    let c = s
        .chosen
        .ok_or_else(|| anyhow::anyhow!("no turn found\n{}", real.render()))?;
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
    t0: std::time::Instant,
    b: Budget,
) -> Value {
    let root = &t.nodes[0];
    let pri = t.priors(0);
    let mut kids: Vec<(usize, u32)> = root.children.iter().copied().enumerate().collect();
    kids.sort_by_key(|&(_, c)| Reverse(t.nodes[c as usize].n));
    let label = |c: u32| {
        let ch = &t.nodes[c as usize];
        turn_label_node(&t.nodes[ch.parent as usize].state, ch)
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
                "found_at": ch.log.first().map(|e| t.parent_visit_index(c, e.0)),
                "last_at": ch.log.last().map(|e| t.parent_visit_index(c, e.0)),
                "origin": origin_str(ch.origin),
                "same_side": ch.same_side,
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
        "q": (root.n > 0).then(|| t.root_value()),
        "turns": root.children.len(),
        "t1_nodes": t.nodes.len(),
        "stats": tier1_stats_json(t),
        "children": children,
        "recent": recent,
    })
}

fn find(id: u64) -> anyhow::Result<Arc<Mutex<Search>>> {
    KEPT.lock()
        .unwrap()
        .iter()
        .find(|s| s.lock().unwrap().id == id)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("search {id} is no longer kept"))
}

pub(crate) fn board_hex(s: &MinionsState) -> String {
    hex(&Minions::encode_state(s))
}

/// A complete turn from `from` (a turn start) to `to`, compactly: moves
/// `Zc0→d1`, attacks `d1✕e2`, buys `+Z`, spawns `Z@b1`.
/// The real position after the complete turn from `from` (a turn start) to
/// `to`, played out.
pub(crate) fn node_turn_actions(
    parent_real: &MinionsState,
    ch: &T1Node,
) -> Result<Vec<MinionsMove>> {
    if let Some(st) = &ch.special_turn {
        let raw = match st {
            SpecialTurn::NecroReset(acts) | SpecialTurn::Resign(acts) => acts,
        };
        if parent_real.side == 1 {
            return Ok(raw.iter().map(MinionsMove::rotated).collect());
        }
        return Ok(raw.clone());
    }
    turn_actions(parent_real, ch.state.done())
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

fn format_actions_label(real: &MinionsState, actions: &[MinionsMove]) -> String {
    let letter = |sd: u8, u: Unit| real.stats_for(sd, u).ch.to_ascii_uppercase();
    let buy_letter = |u: Unit| real.buyable_stats(u).ch.to_ascii_uppercase();
    let mut s = real.clone();
    let mut out = Vec::new();
    for m in actions {
        let t = match *m {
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
            } => format!(
                "cast3 {spell}@{}->{}({arg})",
                cell_name(target),
                cell_name(target2)
            ),
            MinionsMove::DiscardSpell { spell } => format!("discard {spell}"),
            MinionsMove::PickSpell { idx } => format!("pick_spell {idx}"),
        };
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
        "board": board_hex(&s.real),
        "kill": s.kill.as_ref().map(|e| turn_label(&StepState::begin(&s.real, 0), e)),
        "root": s.t.as_ref().map(|_| 0),
        "chosen": s.chosen,
        "visits": s.t.as_ref().map_or(0, |t| t.visits_done),
        "params": params_json(&s.params),
        "t1_nodes": s.t.as_ref().map_or(0, |t| t.nodes.len()),
        "stats": s.t.as_ref().map(tier1_stats_json),
        "deep": s.deep.as_ref().map(|(i, v)| json!({"i": i, "check": v})),
        "lattice_nodes": s.t.as_ref().map_or(0, |t| t
            .nodes
            .iter()
            .filter_map(|n| n.lattice.as_ref())
            .map(|l| l.nodes.len())
            .sum::<usize>()),
    })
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
fn t1_node(s: &Search, tn: u32, k: u32) -> Result<Value> {
    let t = s.t.as_ref().ok_or_else(|| anyhow!("no tier-1 search"))?;
    let nd = t
        .nodes
        .get(tn as usize)
        .ok_or_else(|| anyhow!("no tier-1 node {tn}"))?;
    let pri = t.priors(tn);
    let lat = nd.lattice.as_ref();
    let found_by = |c: u32| t.nodes[c as usize].log.first().is_some_and(|e| e.0 <= k);
    let mut kids: Vec<Value> = nd
        .children
        .iter()
        .enumerate()
        .filter(|&(_, &c)| found_by(c))
        .map(|(i, &c)| {
            let ch = &t.nodes[c as usize];
            let (n, w) = t.visits_upto(c, k);
            let at = |g: u32| t.parent_visit_index(c, g);
            let sv = lat
                .and_then(|l| (ch.sink != NONE).then(|| l.nodes.get(ch.sink as usize)).flatten())
                .and_then(|sn| sn.value);
            json!({
                "t": c,
                "label": turn_label_node(&nd.state, ch),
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
                "expanded": ch.children.iter().any(|&g| found_by(g)),
                "origin": origin_str(ch.origin),
                "same_side": ch.same_side,
                "board": board_hex(&ch.state.real_base()),
            })
        })
        .collect();
    kids.sort_by(|a, b| b["n"].as_u64().cmp(&a["n"].as_u64()));
    let (n, w) = t.visits_upto(tn, k);
    let rb = nd.state.real_base();
    Ok(json!({
        "t": tn,
        "board_n": N,
        "n": n,
        "q": (n > 0).then(|| if n < nd.n { w / f64::from(n) } else { nd.q() }),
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
        "board": board_hex(&rb),
        "terminal": nd.terminal,
        "chosen": (tn == 0).then_some(s.chosen).flatten(),
        "lattice": lat.map(|l| json!({
            "nodes": l.nodes.len(),
            "expansions": l.stats.expansions,
            "sinks": l.stats.sinks,
            "descents": l.stats.descents,
            "taken": l.stats.taken,
            "dead": cached_refuted_dead(s, tn, l),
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
            json!({
                "k": k,
                "var": kid.var,
                "cell": cell_name(if state.flipped {
                    rot(kid.cell as usize) as u8
                } else {
                    kid.cell
                }),
                "label": state.with_next(kid.cell).step_label(kid.choice),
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
    Ok(json!({
        "node": n,
        "kind": kind_str,
        "taken": node_taken,
        "stage": stage_name(state.stage),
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
        "board": board_hex(&board_of(state, false)),
        "kids": kids,
    }))
}

fn unit_letter(state: &MinionsState, u: Unit) -> String {
    state.stats_for(state.side, u).ch.to_ascii_uppercase().to_string()
}

fn move_json(state: &MinionsState, mv: &MinionsMove) -> Value {
    let mv_hex = hex(&Minions::encode_move(mv));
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
                "mv_hex": mv_hex,
            })
        }
        MinionsMove::Buy(u) => json!({
            "type": "buy",
            "unit": unit_letter(state, u),
            "mv_hex": mv_hex,
        }),
        MinionsMove::Spawn { unit, at } => json!({
            "type": "spawn",
            "unit": unit_letter(state, unit),
            "at": cell_name(at),
            "at_xy": [cell_x(at), cell_y(at)],
            "mv_hex": mv_hex,
        }),
        MinionsMove::EndPhase => json!({
            "type": "end_phase",
            "mv_hex": mv_hex,
        }),
        MinionsMove::Resign => json!({
            "type": "resign",
            "mv_hex": mv_hex,
        }),
        MinionsMove::Exile { at } => {
            let unit = state.piece_at(at).map(|(_, u)| unit_letter(state, u));
            json!({
                "type": "exile",
                "at": cell_name(at),
                "at_xy": [cell_x(at), cell_y(at)],
                "unit": unit,
                "mv_hex": mv_hex,
            })
        }
        MinionsMove::PickNecro(slot) => {
            let name = ADV_NECRO_FULL_NAMES.get(slot as usize).copied().unwrap_or("?");
            json!({
                "type": "pick_necro",
                "slot": slot,
                "necro": name,
                "mv_hex": mv_hex,
            })
        }
        MinionsMove::CastSpell { spell, target } => json!({
            "type": "cast_spell",
            "spell": spell.name(),
            "target": if target == NO_CELL { None } else { Some(cell_name(target)) },
            "mv_hex": mv_hex,
        }),
        MinionsMove::CastSpell2 {
            spell,
            target,
            target2,
        } => {
            let target2_json = if target2 == NO_CELL {
                None
            } else if spell == SpellId::WildCard && target2 == WILD_CARD_MODE_DAMAGE {
                Some("damage".to_string())
            } else if spell == SpellId::WildCard && target2 == WILD_CARD_MODE_UNSUMMON {
                Some("unsummon".to_string())
            } else {
                Some(cell_name(target2))
            };
            json!({
                "type": "cast_spell2",
                "spell": spell.name(),
                "target": if target == NO_CELL { None } else { Some(cell_name(target)) },
                "target2": target2_json,
                "mv_hex": mv_hex,
            })
        }
        MinionsMove::SpawnTerrain { unit, terrain, dst } => json!({
            "type": "spawn_terrain",
            "unit": if unit == NO_CELL { None } else { Some(cell_name(unit)) },
            "terrain": TerrainKind::from_u8(terrain).map(TerrainKind::name),
            "dst": if dst == NO_CELL { None } else { Some(cell_name(dst)) },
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
            "target": if target == NO_CELL { None } else { Some(cell_name(target)) },
            "target2": if target2 == NO_CELL { None } else { Some(cell_name(target2)) },
            "arg": arg,
            "mv_hex": mv_hex,
        }),
        MinionsMove::DiscardSpell { spell } => json!({
            "type": "discard_spell",
            "spell": spell.name(),
            "mv_hex": mv_hex,
        }),
        MinionsMove::PickSpell { idx } => json!({
            "type": "pick_spell",
            "idx": idx,
            "mv_hex": mv_hex,
        }),
    }
}

fn plan_json(s: &Search) -> Result<Value> {
    plan_json_with_eval(s, None)
}

fn plan_json_with_eval(s: &Search, eval_opt: Option<&dyn LatticeEval>) -> Result<Value> {
    let (raw_actions, label, value, candidates) = if let Some(end) = &s.kill {
        let actions = turn_actions(&s.real, end.done())?;
        let label = turn_label(&StepState::begin(&s.real, 0), end);
        (actions, label, 1.0f64, Vec::new())
    } else {
        let t = s.t.as_ref().ok_or_else(|| anyhow!("no tier-1 search"))?;
        let c = s.chosen.ok_or_else(|| anyhow!("no turn found"))?;
        let ch_pick = &t.nodes[c as usize];
        let mut actions = node_turn_actions(&s.real, ch_pick)?;
        let mut label = turn_label_node(&t.nodes[0].state, ch_pick);
        let fallback_step = |st: &MinionsState| -> (Vec<MinionsMove>, String) {
            if st.necro_pick_pending[st.side as usize] {
                let slot = st.first_avail_adv_necro(st.side);
                let name = ADV_NECRO_FULL_NAMES.get(slot as usize).copied().unwrap_or("?");
                (vec![MinionsMove::PickNecro(slot)], format!("pick {name}"))
            } else {
                (vec![MinionsMove::EndPhase], "pass".to_string())
            }
        };
        let mut s_fresh = s.real.clone();
        for mv in &actions {
            s_fresh = Minions::apply(&s_fresh, mv);
        }
        let mut cur_in_t: Option<u32> = Some(c);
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
                    if let (Some(tb), Some(c2)) = (sb.t.as_ref(), sb.chosen) {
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
                if let (Some(tb), Some(c2)) = (sb.t.as_ref(), sb.chosen) {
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
        let value = t.root_value();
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
    json!({
        "board_n": N,
        "n1": b.n1,
        "secs": b.secs,
        "inflight": b.inflight,
        "can_bid": can_bid,
        "bid_min": BID_MIN,
        "bid_max": BID_MAX,
        "bid_target": DEFAULT_BID_TARGET,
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
        "/legal" => {
            let raw = q.get("state").ok_or_else(|| anyhow!("missing state"))?;
            let real = Minions::decode_state(&unhex(raw)?)?;
            let terminal = Minions::outcome(&real).is_terminal();
            let moves: Vec<Value> = if terminal {
                Vec::new()
            } else {
                let mut ms: Vec<Value> = Minions::legal_moves(&real)
                    .iter()
                    .map(|mv| move_json(&real, mv))
                    .collect();
                if !real.post_reset_same_turn {
                    ms.push(move_json(&real, &MinionsMove::Resign));
                }
                for at in cells(real.side_bb(real.side)) {
                    if real.can_exile_piece(at) {
                        ms.push(move_json(&real, &MinionsMove::Exile { at }));
                    }
                }
                ms
            };
            Ok(json!({
                "board_n": N,
                "terminal": terminal,
                "winner": real.winner,
                "side": real.side,
                "phase": real.phase,
                "turn": real.turn,
                "ply": real.ply,
                "moves": moves,
            }))
        }
        "/apply" => {
            let raw = q.get("state").ok_or_else(|| anyhow!("missing state"))?;
            let mv_raw = q.get("mv").ok_or_else(|| anyhow!("missing mv"))?;
            let real = Minions::decode_state(&unhex(raw)?)?;
            let mv = Minions::decode_move(&unhex(mv_raw)?)?;
            ensure!(Minions::is_legal(&real, &mv), "illegal move");
            let next = Minions::apply(&real, &mv);
            Ok(json!({
                "board_n": N,
                "state": board_hex(&next),
                "terminal": Minions::outcome(&next).is_terminal(),
                "winner": next.winner,
                "side": next.side,
                "phase": next.phase,
                "turn": next.turn,
                "ply": next.ply,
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
            let mut p = params()?;
            set_params(&mut p, q);
            let s = search_with(&real, b, p)?;
            let s = s.lock().unwrap();
            LAST_SEAT.store(s.id, Relaxed);
            plan_json(&s)
        }
        "/config" => {
            // Set any of n1, secs (0: visits), inflight; answer the budget.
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
            let mut p = params()?;
            set_params(&mut p, q);
            let s = search_with(&real, b, p)?;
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
        "/t1" => t1_node(
            &find(num("id")?)?.lock().unwrap(),
            num("t")? as u32,
            num("k").map_or(u32::MAX, |k| k.min(u64::from(u32::MAX)) as u32),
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

fn respond(mut s: TcpStream, status: &str, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(body);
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
    loop {
        let mut h = String::new();
        match r.read_line(&mut h) {
            Ok(0) | Err(_) => break,
            Ok(_) if h == "\r\n" || h == "\n" => break,
            Ok(_) => {}
        }
    }
    let target = line.split_whitespace().nth(1).unwrap_or("/");
    let target = target.strip_prefix("/latapi").unwrap_or(target);
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let q = parse_query(query);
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
        thread::spawn(move || serve_one(s));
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
        let handle = thread::spawn(move || {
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
        let eval: Arc<dyn LatticeEval> = match var("MINIONS_CPU_SERVE_NET") {
            Ok(dir) if !dir.trim().is_empty() => Arc::new(
                OrtLatticeEval::load(Path::new(dir.trim()), "cpu", false, 1)
                    .expect("load CPU OrtLatticeEval"),
            ),
            _ if var("MINIONS_TEST_BID_MOCK")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false) =>
            {
                Arc::new(MoneyBidEval::default())
            }
            _ => Arc::new(DummyEval),
        };
        let mut params = T1Params::default();
        params.pw_c = 16.0;
        params.pw_alpha = 0.5;
        params.value_prior_tau = 100.0;
        configure(LatticePlay {
            eval,
            n1,
            inflight,
            params,
            secs: 0.0,
            cheap: None,
        });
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
        assert_eq!(j_uns["type"], json!("cast_spell2"));
        assert_eq!(j_uns["target2"], json!("unsummon"));
    }
}
