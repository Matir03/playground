//! `lattice-sweep`: how the values of a position's turns are distributed
//! (2026-10-28, user). Each root position gets a tier-1 search of
//! `n_root` visits; then every turn it found gets its own fresh search of
//! `n_child` visits from the position the turn leads to. One JSON line per
//! turn: its discovery index under the root (1-based, as [`T1Node::found`]),
//! its static value and its visits and value in the root's search, and its
//! own search's root value after each checkpoint -- all for the ROOT's
//! mover. A root with lines already in `out` is skipped, so a killed run
//! resumes (whole roots: a root's search is not exactly repeatable, as
//! evaluations are batched across threads, so its turns could differ).
//!
//! [`T1Node::found`]: crate::tier1::T1Node::found

use crate::pickbench::{salt, state_key};
use crate::steps::StepState;
use crate::stepsp::LatticePlay;
use crate::tier1::Tier1;
use anyhow::Result;
use serde_json::json;
use std::collections::HashSet;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

pub struct SweepCfg {
    pub n_root: u32,
    /// Visit counts at which each turn's own search is read; the last is its
    /// budget.
    pub checkpoints: Vec<u32>,
    pub threads: usize,
    pub first: usize,
    pub count: usize,
    /// Roots are positions first, first + stride, ...
    pub stride: usize,
    pub seed: u64,
}

/// One turn to search: root index, discovery index, the position it leads
/// to, and its line so far.
struct Job {
    root: usize,
    found: u32,
    state: StepState,
    line: serde_json::Value,
}

/// A position's turn-start state for a fresh search, or its known value for
/// the side to move (the game is over, or the mover kills the enemy
/// necromancer).
fn start_of(s: &StepState, seed: u64, i: u64) -> std::result::Result<StepState, f64> {
    let real = s.real_base();
    let start = StepState::begin(&real, salt(seed, i));
    if start.is_terminal() {
        return Err(f64::from(start.terminal_value()));
    }
    if let Ok(end) = crate::lattice::necro_kill(&start) {
        return Err(f64::from(end.terminal_value()));
    }
    Ok(start)
}

pub fn sweep(positions: &[StepState], lp: &LatticePlay, cfg: &SweepCfg, out: &Path) -> Result<()> {
    let have: HashSet<usize> = std::fs::read_to_string(out)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter_map(|v| v["root"].as_u64().map(|r| r as usize))
        .collect();
    let f = Mutex::new(std::io::BufWriter::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(out)?,
    ));
    let roots: Vec<usize> = (0..cfg.count)
        .map(|j| cfg.first + j * cfg.stride.max(1))
        .filter(|&i| i < positions.len() && !have.contains(&i))
        .collect();
    let n_child = *cfg.checkpoints.iter().max().unwrap_or(&200);
    let t0 = Instant::now();

    // Phase 1: the root searches (in parallel), each turn found becomes a job.
    let jobs: Mutex<Vec<Job>> = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| -> Result<()> {
        let hs: Vec<_> = (0..cfg.threads.max(1))
            .map(|_| {
                sc.spawn(|| -> Result<()> {
                    loop {
                        let j = next.fetch_add(1, Relaxed);
                        if j >= roots.len() {
                            return Ok(());
                        }
                        let i = roots[j];
                        let Ok(start) = start_of(&positions[i], cfg.seed, i as u64) else {
                            continue;
                        };
                        let mut t = Tier1::new(start, lp.params.clone());
                        t.run_inflight(lp.eval.as_ref(), cfg.n_root, lp.inflight)?;
                        let root_q = t.root_value();
                        let kids = t.nodes[0].children.clone();
                        let mut mine = Vec::new();
                        for &c in &kids {
                            let nd = &t.nodes[c as usize];
                            let k = nd.found;
                            // The turn's values for its own mover (the
                            // opponent), as the root's mover sees them.
                            let line = json!({
                                "root": i,
                                "k": k,
                                "turn": positions[i].real_base().turn,
                                "key": format!("{:016x}", state_key(&nd.state)),
                                "static": nd.log.first().map(|x| 1.0 - f64::from(x.1)),
                                "root_n": nd.n,
                                "root_q": 1.0 - nd.q(),
                                "root_found_visit": nd.found_visit,
                                "root_value": root_q,
                                "root_turns": kids.len(),
                                "terminal": nd.terminal.map(|v| 1.0 - f64::from(v)),
                            });
                            mine.push(Job {
                                root: i,
                                found: k,
                                state: nd.state.clone(),
                                line,
                            });
                        }
                        eprintln!(
                            "  root {i}: {} turns at {} visits (value {root_q:.3}), {:.0}s",
                            kids.len(),
                            cfg.n_root,
                            t0.elapsed().as_secs_f64()
                        );
                        jobs.lock().unwrap().extend(mine);
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().expect("root thread")?;
        }
        Ok(())
    })?;
    let mut jobs = jobs.into_inner().unwrap();
    jobs.sort_by_key(|j| (j.root, j.found));
    eprintln!(
        "lattice-sweep: {} turns of {} roots to search at {n_child} visits",
        jobs.len(),
        roots.len()
    );

    // Phase 2: every turn's own search, read at each checkpoint.
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| -> Result<()> {
        let hs: Vec<_> = (0..cfg.threads.max(1))
            .map(|_| {
                sc.spawn(|| -> Result<()> {
                    loop {
                        let j = next.fetch_add(1, Relaxed);
                        if j >= jobs.len() {
                            return Ok(());
                        }
                        let job = &jobs[j];
                        let mut line = job.line.clone();
                        let sid = (job.root as u64) << 20 | u64::from(job.found);
                        match start_of(&job.state, cfg.seed ^ 0x5eed, sid) {
                            // Known for the turn's mover: the root's mover
                            // sees the complement.
                            Err(v) => line["known"] = json!(1.0 - v),
                            Ok(start) => {
                                let mut t = Tier1::new(start, lp.params.clone());
                                let (mut done, mut traj) = (0u32, Vec::new());
                                for &c in &cfg.checkpoints {
                                    if c > done {
                                        t.run_inflight(lp.eval.as_ref(), c - done, lp.inflight)?;
                                        done = c;
                                    }
                                    traj.push(json!([
                                        c,
                                        1.0 - t.root_value(),
                                        t.nodes[0].children.len()
                                    ]));
                                }
                                line["traj"] = json!(traj);
                            }
                        }
                        let mut f = f.lock().unwrap();
                        writeln!(f, "{line}")?;
                        if (j + 1) % 200 == 0 {
                            f.flush()?;
                            eprintln!(
                                "  {} of {} turns, {:.0}s",
                                j + 1,
                                jobs.len(),
                                t0.elapsed().as_secs_f64()
                            );
                        }
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().expect("turn thread")?;
        }
        Ok(())
    })?;
    f.into_inner().unwrap().flush()?;
    eprintln!("lattice-sweep: done in {:.0}s", t0.elapsed().as_secs_f64());
    Ok(())
}
