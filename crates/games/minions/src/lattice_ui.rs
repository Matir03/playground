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
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use anyhow::{anyhow, bail, ensure, Result};
use serde_json::{json, to_vec, Value};

use crate::game::{Minions, MinionsMove, MinionsState, PHASE_ATTACK};
#[cfg(test)]
use crate::lattice::{necro_kill, ExpandOut, ExpandReq, LatticeEval, ValueOut};
use crate::lattice::{Key, Kind, LNode, Lattice, NONE};
#[cfg(test)]
use crate::lattice_ort::OrtLatticeEval;
#[cfg(test)]
use crate::map::idx;
use crate::map::{cell_name, cell_x, cell_y, rot, N};
use crate::steps::{turn_actions, Stage, StepState};
use crate::stepsp::LatticePlay;
use crate::tier1::{T1Params, Tier1};
use crate::tree_save::{board_of, hex, unhex};
use crate::units::Unit;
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
    let actions = crate::steps::turn_actions(real, t.nodes[c as usize].state.done())?;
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
    kids.sort_by_key(|&(_, c)| std::cmp::Reverse(t.nodes[c as usize].n));
    let label = |c: u32| {
        let ch = &t.nodes[c as usize];
        turn_label(&t.nodes[ch.parent as usize].state, &ch.state)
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
                "q": (ch.n > 0).then(|| 1.0 - ch.q()),
                "prior": pri.get(i),
                "found": ch.found,
                "found_visit": ch.found_visit,
                "found_at": ch.log.first().map(|e| t.parent_visit_index(c, e.0)),
                "last_at": ch.log.last().map(|e| t.parent_visit_index(c, e.0)),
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
pub(crate) fn post_position(from: &StepState, to: &StepState) -> Option<MinionsState> {
    let mut s = from.real_base();
    for m in &crate::steps::turn_actions(&s, to.done()).ok()? {
        s = Minions::apply(&s, m);
    }
    Some(s)
}

pub(crate) fn turn_label(from: &StepState, to: &StepState) -> String {
    use crate::map::cell_name;
    let real = from.real_base();
    let Ok(actions) = crate::steps::turn_actions(&real, to.done()) else {
        return "?".to_string();
    };
    let letter = |u: crate::units::Unit| u.stats().ch.to_ascii_uppercase();
    let mut s = real.clone();
    let mut out = Vec::new();
    for m in &actions {
        let t = match *m {
            MinionsMove::Move { from, to } => {
                let u = s.piece_at(from).map_or('?', |(_, u)| letter(u));
                format!("{u}{}→{}", cell_name(from), cell_name(to))
            }
            MinionsMove::Cycle { .. } => m
                .relocations()
                .map(|(from, to)| {
                    let u = s.piece_at(from).map_or('?', |(_, u)| letter(u));
                    format!("{u}{}→{}", cell_name(from), cell_name(to))
                })
                .collect::<Vec<_>>()
                .join(" "),
            MinionsMove::Attack { from, to } => format!("{}✕{}", cell_name(from), cell_name(to)),
            MinionsMove::Buy(u) => format!("+{}", letter(u)),
            MinionsMove::Spawn { unit, at } => format!("{}@{}", letter(unit), cell_name(at)),
            MinionsMove::EndPhase => String::new(),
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
    nd.kind == Kind::Sink || nd.stage == Stage::Terminal || nd.flipped != l.start.flipped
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
                        1.0 - ch.q()
                    } else {
                        1.0 - cw / f64::from(cn)
                    }
                });
                cq_vec.push(cq);
            }
            json!({
                "t": c,
                "label": turn_label(&nd.state, &ch.state),
                "total_n": ch.n,
                "final_q": (ch.n > 0).then(|| 1.0 - ch.q()),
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
            // Children's values are their own mover's: flip for this node's.
            let sv = lat.and_then(|l| l.nodes[ch.sink as usize].value);
            json!({
                "t": c,
                "label": turn_label(&nd.state, &ch.state),
                "n": n,
                // (2026-11-10, user) the value the search backs up and selects by (the power mean under bp=p, else
                // the mean); a snapshot before the search's end (k) has only the mean
                "q": (n > 0).then(|| if n == ch.n { 1.0 - ch.q() } else { 1.0 - w / f64::from(n) }),
                "mean": (n > 0).then(|| 1.0 - w / f64::from(n)),
                "prior": pri.get(i),
                "found": ch.found,
                "found_visit": ch.found_visit,
                "found_at": at(ch.log[0].0),
                "last_at": at(ch.log[n as usize - 1].0),
                "sv": sv,
                "terminal": ch.terminal.is_some() || ch.state.is_terminal(),
                "expanded": ch.children.iter().any(|&g| found_by(g)),
                "board": board_hex(&ch.state.real_base()),
            })
        })
        .collect();
    kids.sort_by(|a, b| b["n"].as_u64().cmp(&a["n"].as_u64()));
    let (n, w) = t.visits_upto(tn, k);
    Ok(json!({
        "t": tn,
        "board_n": N,
        "n": n,
        "q": (n > 0).then(|| if n < nd.n { w / f64::from(n) } else { nd.q() }),
        "mean": (n > 0).then(|| w / f64::from(n)),
        "side": nd.state.real_base().side,
        "turn": nd.state.real_base().turn,
        "board": board_hex(&nd.state.real_base()),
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
        "children": kids,
    }))
}

fn stage_name(s: Stage) -> &'static str {
    match s {
        Stage::Fates => "fates",
        Stage::Moves => "moves",
        Stage::Spawns => "spawns",
        Stage::Terminal => "complete",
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

fn unit_letter(u: Unit) -> String {
    u.stats().ch.to_ascii_uppercase().to_string()
}

fn move_json(state: &MinionsState, mv: &MinionsMove) -> Value {
    let mv_hex = hex(&Minions::encode_move(mv));
    match *mv {
        MinionsMove::Move { from, to } => {
            let unit = state.piece_at(from).map(|(_, u)| unit_letter(u));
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
            let unit = state.piece_at(from).map(|(_, u)| unit_letter(u));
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
        MinionsMove::Buy(u) => json!({
            "type": "buy",
            "unit": unit_letter(u),
            "mv_hex": mv_hex,
        }),
        MinionsMove::Spawn { unit, at } => json!({
            "type": "spawn",
            "unit": unit_letter(unit),
            "at": cell_name(at),
            "at_xy": [cell_x(at), cell_y(at)],
            "mv_hex": mv_hex,
        }),
        MinionsMove::EndPhase => json!({
            "type": "end_phase",
            "mv_hex": mv_hex,
        }),
    }
}

fn plan_json(s: &Search) -> Result<Value> {
    let (raw_actions, label, value, candidates) = if let Some(end) = &s.kill {
        let actions = turn_actions(&s.real, end.done())?;
        let label = turn_label(&StepState::begin(&s.real, 0), end);
        (actions, label, 1.0f64, Vec::new())
    } else {
        let t = s.t.as_ref().ok_or_else(|| anyhow!("no tier-1 search"))?;
        let c = s.chosen.ok_or_else(|| anyhow!("no turn found"))?;
        let actions = turn_actions(&s.real, t.nodes[c as usize].state.done())?;
        let label = turn_label(&t.nodes[0].state, &t.nodes[c as usize].state);
        let value = f64::from(t.root_value());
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
                let q = (ch.n > 0).then(|| 1.0 - f64::from(ch.q()));
                let sv = lat
                    .and_then(|l| l.nodes.get(ch.sink as usize))
                    .and_then(|nd| nd.value);
                let post = post_position(&root.state, &ch.state).map(|st| board_hex(&st));
                json!({
                    "t": cid,
                    "label": turn_label(&root.state, &ch.state),
                    "n": ch.n,
                    "q": q,
                    "prior": pri.get(idx).copied(),
                    "sv": sv,
                    "terminal": ch.terminal.is_some() || ch.state.is_terminal(),
                    "chosen": s.chosen == Some(cid),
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
                Minions::legal_moves(&real)
                    .iter()
                    .map(|mv| move_json(&real, mv))
                    .collect()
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
            Ok(json!({
                "board_n": N,
                "n1": b.n1,
                "secs": b.secs,
                "inflight": b.inflight,
                "params": params_json(&p),
                "defaults": params_json(&seat()?.params),
            }))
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
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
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

    struct DummyEval;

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

        // `lat_node` on root exposes `own_v`, and any taken kid has `taken: true, dead: false`.
        let root_lat = lat_node(&mut s, 0, 0).unwrap();
        assert_eq!(root_lat["kind"], json!("inner"));
        assert_eq!(root_lat["taken"], json!(false));
        assert!(root_lat["own_v"].as_f64().is_some());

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
        // Unit::Necromancer = 0, Unit::Skeleton = 2; cell = 1 + unit + 6*side
        kill_state.cells[y_necro as usize] = 1;
        kill_state.cells[b_necro as usize] = 7;
        kill_state.cells[y_skel1 as usize] = 3;
        kill_state.cells[y_skel2 as usize] = 3;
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
}
